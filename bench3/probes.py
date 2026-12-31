"""WP-07 paired capability probes on frozen checkpoints.

All tensors are time-major ``[T,B]`` with independent lanes.  The probes only
read or adapt runtime state; no gradients are taken and no weights are modified.
"""
from __future__ import annotations

from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import statistics
import tempfile
import time

import numpy as np
import torch
from torch import nn

from tron3.interfaces import Progress, Run, Tron3
from bench3 import tasks
from mindbench import context12, state12


SEEDS = (11, 29)
ROW_KEYS = ("task", "metric", "unit", "higher", "tron", "transformer",
            "n", "seed", "notes")


# ---------------------------------------------------------------------------
# shared validation, persistence and progress helpers


def _finite_number(value, name="value"):
    if torch.is_tensor(value):
        if value.numel() != 1:
            raise ValueError(f"{name} is not scalar")
        value = value.detach().cpu().item()
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    value = float(value) if isinstance(value, float) else int(value)
    if not math.isfinite(float(value)):
        raise FloatingPointError(f"nonfinite {name}")
    return value


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if torch.is_tensor(value):
        if value.numel() == 1:
            return _jsonable(value.detach().cpu().item())
        return _jsonable(value.detach().cpu().tolist())
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        raise FloatingPointError("nonfinite progress metric")
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    raise TypeError(f"not JSON safe: {type(value)!r}")


def validate_row(row):
    if set(row) != set(ROW_KEYS):
        raise ValueError(f"row keys differ: {sorted(row)}")
    for key in ("task", "metric", "unit", "notes"):
        if not isinstance(row[key], str):
            raise TypeError(f"{key} must be a string")
    if not row["task"] or not row["metric"] or not row["unit"]:
        raise ValueError("empty row label")
    if not isinstance(row["higher"], bool):
        raise TypeError("higher must be bool")
    for key in ("tron", "transformer"):
        value = row[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{key} must be a finite number")
        if not math.isfinite(float(value)):
            raise FloatingPointError(f"nonfinite {key}")
    for key in ("n", "seed"):
        if isinstance(row[key], bool) or not isinstance(row[key], int):
            raise TypeError(f"{key} must be an int")
    if row["n"] <= 0:
        raise ValueError("n must be positive")


def _make_row(task, metric, unit, higher, tron, transformer, n, seed, notes):
    row = dict(
        task=str(task), metric=str(metric), unit=str(unit),
        higher=bool(higher), tron=_finite_number(tron, "tron"),
        transformer=_finite_number(transformer, "transformer"),
        n=int(n), seed=int(seed), notes=str(notes),
    )
    validate_row(row)
    return row


class _Tally:
    """Atomic probes.json writer and monotonic progress adapter."""

    def __init__(self, run, tron, control, codec, progress):
        self.run = run
        self.tron = tron
        self.control = control
        self.codec = codec
        self.progress = progress
        self.rows = []
        self._stages = {}
        self.output = Path(run.out) / "probes.json"

    def check(self):
        if time.monotonic() > float(self.run.deadline):
            raise TimeoutError("probe deadline exceeded")

    def tick(self, stage, done, total, metrics=None):
        self.check()
        if torch.is_tensor(done) or torch.is_tensor(total):
            done = done.item() if torch.is_tensor(done) else done
            total = total.item() if torch.is_tensor(total) else total
        done, total = int(done), int(total)
        if total <= 0 or done < 0 or done > total:
            raise ValueError(f"bad progress {stage} {done}/{total}")
        previous = self._stages.get(stage)
        if previous is not None:
            old_total, old_done = previous
            if total != old_total:
                raise ValueError(f"progress total changed for {stage}")
            if done < old_done:
                raise ValueError(f"progress went backwards for {stage}")
        self._stages[stage] = (total, done)
        safe = _jsonable(dict(metrics or {}))
        json.dumps(safe, allow_nan=False)
        self.progress(stage, done, total, safe)

    def emit(self, rows):
        for row in rows:
            validate_row(row)
        self.rows.extend(rows)
        for row in self.rows:
            validate_row(row)
        out = Path(self.run.out)
        out.mkdir(parents=True, exist_ok=True)
        fd, temp = tempfile.mkstemp(dir=out, prefix=".probes.", suffix=".tmp")
        try:
            with os.fdopen(fd, "w") as handle:
                json.dump({"rows": self.rows}, handle, indent=2, allow_nan=False)
                handle.write("\n")
            os.replace(temp, self.output)
        except BaseException:
            try:
                os.unlink(temp)
            except FileNotFoundError:
                pass
            raise

    @property
    def device(self):
        return self.tron.embedding.weight.device


def _tolerance(model):
    weight = getattr(getattr(model, "embedding", None), "weight", None)
    if torch.is_tensor(weight) and weight.dtype == torch.bfloat16:
        return 0.02
    try:
        device = next(model.parameters()).device
    except StopIteration:
        device = torch.device("cpu")
    return 0.02 if device.type == "cuda" else 2e-5


@contextmanager
def _eval_modes(*models):
    # Preserve mixed per-module modes as well as each root's mode.
    flags = [(module, module.training) for model in models
             for module in model.modules()]
    try:
        for model in models:
            model.eval()
        yield
    finally:
        for module, flag in flags:
            module.training = flag


@contextmanager
def _cfg_override(model, **changes):
    cfg = model.cfg
    old = {}
    try:
        for name, value in changes.items():
            old[name] = getattr(cfg, name)
            setattr(cfg, name, value)
        yield
    finally:
        for name, value in old.items():
            setattr(cfg, name, value)


@contextmanager
def _attr_override(obj, name, value):
    had = hasattr(obj, name)
    old = getattr(obj, name) if had else None
    setattr(obj, name, value)
    try:
        yield
    finally:
        if had:
            setattr(obj, name, old)
        else:
            try:
                delattr(obj, name)
            except AttributeError:
                pass


@contextmanager
def _logic_bypass(model):
    logic = getattr(model, "logic", None)
    if logic is None or not hasattr(logic, "register_forward_hook"):
        yield False
        return
    handle = logic.register_forward_hook(lambda _module, args, _out: args[0])
    try:
        yield True
    finally:
        handle.remove()


@contextmanager
def _autocast(device):
    with torch.autocast(device.type, dtype=torch.bfloat16,
                        enabled=device.type == "cuda"):
        yield


# ---------------------------------------------------------------------------
# fixed symbol mapping and paired model streaming


def _symbol_mapping(tron, control, codec):
    """Fixed 32-symbol -> token-ID map valid for both models, excluding end."""
    vocab = min(int(tron.cfg.vocab), int(control.cfg.vocab))
    end = int(getattr(codec, "end", 256))
    for start in (1, 0):
        ids = list(range(start, start + 32))
        if max(ids) < vocab and end not in ids:
            return ids
    ids = [i for i in range(vocab) if i != end]
    if len(ids) < 32:
        raise ValueError("model vocabulary too small for 32 symbol tokens")
    return ids[:32]


def _mapping_note(mapping, codec):
    end = int(getattr(codec, "end", 256))
    return (f"symbol mapping 0..31 -> {list(mapping)} "
            f"(fixed distinct in-vocab tokens excluding end={end})")


def _map_ids(x, mapping, device):
    map_t = torch.as_tensor(mapping, dtype=torch.long, device=device)
    return map_t[x.to(device=device, dtype=torch.long)]


def _finite_logits(out, what):
    out = out.float()
    if out.numel() == 0 or not bool(out.isfinite().all()):
        raise FloatingPointError(f"nonfinite {what} logits")
    return out


def _chunk_size(model):
    cap = int(getattr(getattr(model, "cfg", None), "context", 512) or 512)
    return max(1, min(cap, 512))


@torch.inference_mode()
def _tron_stream(model, ids, state=None, reward=None, all_logits=False):
    """Stream a time-major tape through Tron in carried chunks."""
    if ids.ndim != 2:
        raise ValueError("ids must be [T,B]")
    if len(ids) == 0:
        raise ValueError("empty tape")
    if reward is not None and tuple(reward.shape) != tuple(ids.shape):
        raise ValueError("reward must be [T,B] matching ids")
    step = _chunk_size(model)
    parts = []
    last = None
    for start in range(0, len(ids), step):
        stop = min(len(ids), start + step)
        part = ids[start:stop]
        r = None if reward is None else reward[start:stop]
        with _autocast(part.device):
            if r is None:
                out, state = model(part, state)
            else:
                out, state = model(part, state, reward=r)
        out = _finite_logits(out, "Tron")
        last = out[-1]
        if all_logits:
            parts.append(out)
    if all_logits:
        return torch.cat(parts, 0), state
    return last, state


@torch.inference_mode()
def _control_call(model, window):
    with _autocast(window.device):
        logits, _ = model(window, None)
    return _finite_logits(logits, "Transformer")


def _combined_state(state, ids):
    if state is None:
        return ids
    if not torch.is_tensor(state):
        raise TypeError("Transformer state must be an exact token tensor")
    if state.numel() == 0:
        return ids
    if state.ndim != 2 or state.shape[1] != ids.shape[1]:
        raise ValueError("Transformer state must be [H,B]")
    state = state.to(device=ids.device, dtype=torch.long)
    return torch.cat((state, ids), 0)


@torch.inference_mode()
def _control_final(model, ids, state=None):
    """Exact reindexed last-context logits at the final input token."""
    combined = _combined_state(state, ids)
    limit = max(1, int(model.cfg.context))
    window = combined[-limit:]
    return _control_call(model, window)[-1]


@torch.inference_mode()
def _control_stream(model, ids, state=None, all_logits=False):
    """Exact sliding-window Transformer stream, never feeding > context."""
    if ids.ndim != 2:
        raise ValueError("ids must be [T,B]")
    if len(ids) == 0:
        raise ValueError("empty tape")
    combined = _combined_state(state, ids)
    limit = max(1, int(model.cfg.context))
    new_state = combined[-limit:].detach().clone()
    if not all_logits:
        window = combined[-limit:]
        return _control_call(model, window)[-1], new_state
    h = len(combined) - len(ids)
    total = len(combined)
    if total <= limit:
        out = _control_call(model, combined)[h:]
        if len(out) != len(ids):
            raise RuntimeError("incomplete Transformer logits")
        return out, new_state
    pieces = []
    pos = h
    if pos < limit:
        early = _control_call(model, combined[:limit])
        end = min(total, limit)
        pieces.append(early[pos:end])
        pos = end
    batch = ids.shape[1]
    group_max = max(1, min(64, 262144 // max(1, limit * batch)))
    unfolded = None
    while pos < total:
        group = min(group_max, total - pos)
        if unfolded is None:
            unfolded = combined.unfold(0, limit, 1)
        start = pos - limit + 1
        windows = unfolded[start:start + group]
        # unfold produces [windows, lanes, time]; preserve each window/lane
        # when combining them into independent Transformer batch lanes.
        inp = windows.permute(2, 0, 1).contiguous().view(limit, group * batch)
        out = _control_call(model, inp)[-1].view(group, batch, -1)
        pieces.append(out)
        pos += group
    out = torch.cat(pieces, 0)
    if len(out) != len(ids):
        raise RuntimeError("incomplete Transformer logits")
    return out, new_state


def _tron_final(model, ids, state=None, reward=None):
    return _tron_stream(model, ids, state, reward, all_logits=False)[0]


def _resume_logits(model, state, suffix):
    if isinstance(model, Tron3):
        return _tron_stream(model, suffix, state, all_logits=True)[0]
    return _control_stream(model, suffix, state, all_logits=True)[0]


def _phase_state(model, state, ids):
    if isinstance(model, Tron3):
        return _tron_stream(model, ids, state, all_logits=False)[1]
    return _control_stream(model, ids, state, all_logits=False)[1]


def _score_tokens(logits, labels, mapping, allowed, device):
    """Constrained symbol choice accuracy and unrestricted token accuracy."""
    if logits.ndim == 3:
        if logits.shape[0] != 1:
            raise ValueError("expected one scoring tick")
        logits = logits[0]
    map_t = torch.as_tensor(mapping, dtype=torch.long, device=device)
    labels = labels.to(device=device, dtype=torch.long)
    valid = labels != -100
    if not bool(valid.any()):
        raise ValueError("no scored labels")
    targets = map_t[labels[valid]]
    scores = logits[valid]
    unrestricted = scores.argmax(-1)
    if allowed is None:
        constrained = unrestricted
    else:
        allowed_tokens = map_t[torch.as_tensor(
            list(allowed), dtype=torch.long, device=device)]
        subset = scores.index_select(1, allowed_tokens)
        constrained = allowed_tokens[subset.argmax(-1)]
    return dict(
        constrained=(constrained == targets).float().mean().item(),
        unrestricted=(unrestricted == targets).float().mean().item(),
        constrained_pred=constrained.detach().cpu(),
        unrestricted_pred=unrestricted.detach().cpu(),
        target_tokens=targets.detach().cpu(),
    )


def _clone_state(state):
    if torch.is_tensor(state):
        return state.detach().clone()
    if isinstance(state, dict):
        return {key: _clone_state(value) for key, value in state.items()}
    if isinstance(state, tuple):
        return tuple(_clone_state(v) for v in state)
    if isinstance(state, list):
        return [_clone_state(v) for v in state]
    return state


def _state_bytes(state):
    if torch.is_tensor(state):
        return int(state.numel() * state.element_size())
    if isinstance(state, dict):
        return sum(_state_bytes(v) for v in state.values())
    if isinstance(state, (tuple, list)):
        return sum(_state_bytes(v) for v in state)
    return 0


def _backing_bytes(state):
    storages = {}

    def visit(part):
        if torch.is_tensor(part):
            storage = part.untyped_storage()
            storages[storage.data_ptr()] = int(storage.nbytes())
        elif isinstance(part, dict):
            for child in part.values():
                visit(child)
        elif isinstance(part, (tuple, list)):
            for child in part:
                visit(child)

    visit(state)
    return int(sum(storages.values()))


def _clear_registers(state):
    if (state is None or not isinstance(state, (tuple, list))
            or len(state) != 2):
        return _clone_state(state)
    planes, memory = state
    new_planes = []
    for pair in planes:
        if isinstance(pair, (tuple, list)) and len(pair) == 2:
            lag, register = pair
            zero = (torch.zeros_like(register) if torch.is_tensor(register)
                    else register)
            new_planes.append((_clone_state(lag), zero))
        else:
            new_planes.append(_clone_state(pair))
    return (new_planes, _clone_state(memory))


def _clear_fast(state):
    if (state is None or not isinstance(state, (tuple, list))
            or len(state) != 2):
        return None if state is None else _clone_state(state)
    planes, memory = state
    if not isinstance(memory, dict):
        return (_clone_state(planes), _clone_state(memory))
    cleared = {}
    for key, value in memory.items():
        lowered = str(key).lower()
        if lowered in ("fast", "delta") or "fast" in lowered:
            continue
        cleared[key] = _clone_state(value)
    return (_clone_state(planes), cleared)


# ---------------------------------------------------------------------------
# family 1: synthetic tasks, twins, register cuts, logic bypass, mixed cues


def _old_values_before_revision(x):
    keys = x[:8:2]
    values = x[1:8:2]
    query = x[-1]
    idx = (keys == query[None]).long().argmax(0)
    return values[idx, torch.arange(x.shape[1])]


def _revision_error_stats(pred_tokens, target_tokens, old_tokens):
    target = target_tokens.cpu()
    old = old_tokens.cpu()
    pred = pred_tokens.cpu()
    wrong = pred != target
    old_err = (wrong & (pred == old)).float().mean().item()
    other = (wrong & (pred != old)).float().mean().item()
    return old_err, other


def _mixed_cases(length, batch, seed, device="cpu"):
    if length < 14:
        raise ValueError("mixed cue length too short")
    rng = np.random.default_rng([int(seed), int(length), int(batch), 8807])
    x = np.empty((length, batch), dtype=np.int64)
    a = rng.integers(2, size=batch)
    b = rng.integers(2, size=batch)
    for tick in range(8):
        # Both switches must be initialized by observed events: otherwise a
        # lane that never receives one kind of update has an unknowable label.
        choice = (np.full(batch, tick, dtype=np.int64) if tick < 2
                  else rng.integers(2, size=batch))
        value = rng.integers(2, size=batch)
        x[tick] = np.where(choice == 0, 2 + value, 4 + value)
        a = np.where(choice == 0, value, a)
        b = np.where(choice == 0, b, value)
    x[8:length - 1] = rng.integers(8, 32, size=(length - 9, batch))
    query_switch = rng.integers(2, size=batch)
    x[-1] = 6 + query_switch
    y = np.where(query_switch == 0, a, b).astype(np.int64)
    return (torch.from_numpy(x).to(device),
            torch.from_numpy(y).to(device))


def _eval_task_pair(tally, task, length, batch, seed, mapping, allowed):
    x, y = tasks.cases(task, length, batch, seed)
    device = tally.device
    ids = _map_ids(x, mapping, device)
    labels = y[-1]
    if bool((labels == -100).any()):
        raise RuntimeError("final task label is unscored")
    tally.check()
    tron_logits = _tron_final(tally.tron, ids)
    tron_s = _score_tokens(tron_logits, labels, mapping, allowed, device)
    tally.check()
    control_logits = _control_final(tally.control, ids)
    control_s = _score_tokens(control_logits, labels, mapping, allowed, device)
    bypass_s = None
    bypass_used = False
    with _logic_bypass(tally.tron) as bypass_used:
        if bypass_used:
            tally.check()
            hook_logits = _tron_final(tally.tron, ids)
            bypass_s = _score_tokens(hook_logits, labels, mapping, allowed, device)
    result = dict(tron_s=tron_s, control_s=control_s,
                  bypass_s=bypass_s, bypass_used=bypass_used)
    if task == "revision":
        old = _old_values_before_revision(x)
        map_cpu = torch.as_tensor(mapping, dtype=torch.long)
        old_tokens = map_cpu[old.cpu()]
        target_tokens = map_cpu[labels.cpu()]
        old_t, other_t = _revision_error_stats(
            tron_s["constrained_pred"], target_tokens, old_tokens)
        old_c, other_c = _revision_error_stats(
            control_s["constrained_pred"], target_tokens, old_tokens)
        result.update(old_tron=old_t, other_tron=other_t,
                      old_control=old_c, other_control=other_c)
    return result


def _twin_specs(toy):
    if toy:
        return [("latch", 32, False), ("latch", 64, False),
                ("noisy_latch", 32, False), ("recall", 32, False),
                ("recall", 64, False), ("recall", 64, True)]
    return [("latch", 256, False), ("latch", 1024, False),
            ("noisy_latch", 256, False), ("noisy_latch", 1024, False),
            ("recall", 64, False), ("recall", 256, False),
            ("recall", 1024, False), ("recall", 64, True),
            ("recall", 1024, True)]


def _family_synthetic_tasks(tally, mapping):
    rows = []
    device = tally.device
    toy = bool(tally.run.toy)
    lengths = (32, 64) if toy else (64, 256, 1024)
    batch = 2 if toy else 64
    allowed_map = {name: ([0, 1] if name in ("latch", "noisy_latch")
                          else list(range(8))) for name in tasks.TASKS}
    stage = "synthetic tasks"
    total = len(SEEDS) * len(tasks.TASKS) * len(lengths)
    done = 0
    for seed in SEEDS:
        for task in tasks.TASKS:
            allowed = allowed_map[task]
            for length in lengths:
                tally.check()
                res = _eval_task_pair(tally, task, length, batch, seed,
                                      mapping, allowed)
                tron_s, control_s = res["tron_s"], res["control_s"]
                note = (f"final tick; paired frozen checkpoint; n={batch} cases; "
                        f"seed={seed}; {_mapping_note(mapping, tally.codec)}")
                if task in ("latch", "noisy_latch"):
                    note += "; constrained choices {0,1}"
                elif task == "recall":
                    note += "; constrained choices 0..7"
                elif task == "revision":
                    note += ("; query key updated with distinct value at ticks "
                             "12,13; final label changed; old-value errors separate")
                else:
                    note += ("; different key revised at ticks 12,13; query/label "
                             "unchanged")
                rows.append(_make_row(
                    task, f"final_accuracy_constrained_L{length}", "accuracy",
                    True, tron_s["constrained"], control_s["constrained"],
                    batch, seed, note))
                rows.append(_make_row(
                    task, f"final_accuracy_unrestricted_L{length}", "accuracy",
                    True, tron_s["unrestricted"], control_s["unrestricted"],
                    batch, seed, note + "; raw full-vocab argmax"))
                if task == "revision":
                    rows.append(_make_row(
                        task, f"old_value_error_fraction_L{length}", "fraction",
                        False, res["old_tron"], res["old_control"], batch, seed,
                        note + "; fraction predicting stale old value"))
                    rows.append(_make_row(
                        task, f"other_error_fraction_L{length}", "fraction",
                        False, res["other_tron"], res["other_control"], batch,
                        seed, note + "; fraction of other incorrect predictions"))
                if res["bypass_s"] is not None:
                    tag = "available" if res["bypass_used"] else "unavailable"
                    by_tron = res["bypass_s"]["constrained"]
                    by_trans = control_s["constrained"]
                else:
                    tag = "unavailable"
                    by_tron = tron_s["constrained"]
                    by_trans = control_s["constrained"]
                rows.append(_make_row(
                    task, f"logic_bypass_accuracy_constrained_L{length}",
                    "accuracy", True, by_tron, by_trans, batch, seed,
                    note + f"; temporary identity forward hook on model.logic "
                    f"({tag}); transformer unchanged baseline"))
                done += 1
                tally.tick(stage, done, total, {"task": task, "length": length})
    tally.emit(rows)


def _family_synthetic_twins(tally, mapping):
    rows = []
    device = tally.device
    toy = bool(tally.run.toy)
    specs = _twin_specs(toy)
    pairs = 1 if toy else 32
    stage = "synthetic twins"
    total = len(SEEDS) * len(specs)
    done = 0
    map_cpu = torch.as_tensor(mapping, dtype=torch.long)
    for seed in SEEDS:
        for task, length, revise in specs:
            tally.check()
            x, gold = state12.twins(task, length, pairs, seed, revise)
            x = x.cpu()
            gold = gold.cpu().long()
            ids = _map_ids(x, mapping, device)
            allowed = [0, 1] if task in ("latch", "noisy_latch") else list(range(8))
            pre, suffix = ids[:16], ids[16:]
            _, state_pre = _tron_stream(tally.tron, pre, all_logits=False)
            t_base = _tron_stream(tally.tron, suffix,
                                  _clone_state(state_pre), all_logits=False)[0]
            t_reset = _tron_stream(tally.tron, suffix, None,
                                   all_logits=False)[0]
            t_cut = _tron_stream(tally.tron, suffix,
                                 _clear_registers(state_pre),
                                 all_logits=False)[0]
            tally.check()
            c_base = _control_final(tally.control, ids)
            c_reset = _control_final(tally.control, suffix)
            t_s = _score_tokens(t_base, gold, mapping, allowed, device)
            t_u = _score_tokens(t_base, gold, mapping, None, device)
            c_s = _score_tokens(c_base, gold, mapping, allowed, device)
            c_u = _score_tokens(c_base, gold, mapping, None, device)
            tr = _score_tokens(t_reset, gold, mapping, allowed, device)
            cr = _score_tokens(c_reset, gold, mapping, allowed, device)
            tc = _score_tokens(t_cut, gold, mapping, allowed, device)
            cc = c_s
            n2 = 2 * pairs
            targets_cpu = map_cpu[gold]

            def both_correct(pred):
                left = pred[:pairs] == targets_cpu[:pairs]
                right = pred[pairs:] == targets_cpu[pairs:]
                return (left & right).float().mean().item()

            tag = "revised" if revise else "private"
            base_task = f"{task}_twins"
            note = (f"state12.twins opposite histories with common tail from "
                    f"tick 16; {pairs} pairs={n2} cases; "
                    f"{_mapping_note(mapping, tally.codec)}")
            rows.append(_make_row(
                base_task, f"accuracy_constrained_L{length}_{tag}", "accuracy",
                True, t_s["constrained"], c_s["constrained"], n2, seed, note))
            rows.append(_make_row(
                base_task, f"accuracy_unrestricted_L{length}_{tag}", "accuracy",
                True, t_u["unrestricted"], c_u["unrestricted"], n2, seed, note))
            rows.append(_make_row(
                base_task, f"both_twins_correct_L{length}_{tag}", "fraction",
                True, both_correct(t_s["constrained_pred"]),
                both_correct(c_s["constrained_pred"]), pairs, seed,
                note + "; both lanes of every pair correct"))
            rows.append(_make_row(
                base_task, f"reset_accuracy_L{length}_{tag}", "accuracy",
                True, tr["constrained"], cr["constrained"], n2, seed,
                note + "; state reset at tick 16"))
            rows.append(_make_row(
                base_task, f"register_cut_accuracy_L{length}_{tag}", "accuracy",
                True, tc["constrained"], cc["constrained"], n2, seed,
                note + "; zero plane register keep lag; transformer has no "
                "register (unchanged baseline)"))
            if task == "recall" and revise:
                old = _old_values_before_revision(x)
                old_tokens = map_cpu[old.cpu()]
                ot, oth_t = _revision_error_stats(
                    t_s["constrained_pred"], targets_cpu, old_tokens)
                oc, oth_c = _revision_error_stats(
                    c_s["constrained_pred"], targets_cpu, old_tokens)
                rows.append(_make_row(
                    base_task, f"old_value_error_fraction_L{length}_{tag}",
                    "fraction", False, ot, oc, n2, seed,
                    note + "; stale old-value prediction rate"))
                rows.append(_make_row(
                    base_task, f"other_error_fraction_L{length}_{tag}",
                    "fraction", False, oth_t, oth_c, n2, seed,
                    note + "; other wrong prediction rate"))
            done += 1
            tally.tick(stage, done, total, {"task": task, "length": length,
                                            "revised": bool(revise)})
    tally.emit(rows)


def _family_mixed(tally, mapping):
    rows = []
    device = tally.device
    toy = bool(tally.run.toy)
    lengths = (32, 64) if toy else (64, 1024)
    batch = 2 if toy else 64
    stage = "mixed cues"
    total = len(SEEDS) * len(lengths) * 2
    done = 0
    for seed in SEEDS:
        for length in lengths:
            x, labels = _mixed_cases(length, batch, seed, device)
            ids = _map_ids(x, mapping, device)
            tally.check()
            c_logits = _control_final(tally.control, ids)
            c_s = _score_tokens(c_logits, labels, mapping, [0, 1], device)
            c_u = _score_tokens(c_logits, labels, mapping, None, device)
            for workspace in (True, False):
                tally.check()
                label_ws = "on" if workspace else "off"
                if hasattr(tally.tron.cfg, "workspace"):
                    with _cfg_override(tally.tron, workspace=workspace):
                        t_logits = _tron_final(tally.tron, ids)
                    ws_note = "temporary cfg.workspace override"
                else:
                    t_logits = _tron_final(tally.tron, ids)
                    ws_note = "unavailable workspace switch; row baseline"
                t_s = _score_tokens(t_logits, labels, mapping, [0, 1], device)
                t_u = _score_tokens(t_logits, labels, mapping, None, device)
                note = (f"mixed cues query one of two independently updated "
                        f"binary switches after delay; workspace={label_ws}; "
                        f"{ws_note}; transformer has no workspace switch "
                        f"(unchanged baseline); {_mapping_note(mapping, tally.codec)}")
                for metric, tv, cv in (
                        (f"accuracy_constrained_workspace_{label_ws}_L{length}",
                         t_s["constrained"], c_s["constrained"]),
                        (f"accuracy_unrestricted_workspace_{label_ws}_L{length}",
                         t_u["unrestricted"], c_u["unrestricted"])):
                    rows.append(_make_row("mixed_cues", metric, "accuracy",
                                          True, tv, cv, batch, seed, note))
                done += 1
                tally.tick(stage, done, total, {"length": length,
                                                "workspace": workspace})
    tally.emit(rows)


def _family_synthetic(tally, mapping):
    _family_synthetic_tasks(tally, mapping)
    _family_synthetic_twins(tally, mapping)
    _family_mixed(tally, mapping)


# ---------------------------------------------------------------------------
# family 2: isolated user profiles


def _profile_sequences(toy, users, seed):
    prefix = 8 if toy else 64
    suffix = 8 if toy else 64
    rows = []
    answers = []
    for user in range(users):
        rng = np.random.default_rng([int(seed), 7702, int(user)])
        answer = user % 8
        seq = np.empty(prefix + suffix, dtype=np.int64)
        seq[0] = 8
        seq[1] = answer
        seq[2:prefix] = rng.integers(16, 32, size=prefix - 2)
        seq[prefix:prefix + suffix - 1] = rng.integers(
            16, 32, size=suffix - 1)
        seq[-1] = 8
        rows.append(seq)
        answers.append(answer)
    return np.stack(rows, axis=1), answers


def _drift_stats(left, right, tolerance):
    max_drift = 0.0
    bad = 0
    total = 0
    for user in left:
        diff = (left[user] - right[user]).abs()
        max_drift = max(max_drift, float(diff.max().item()))
        bad += int((diff > tolerance).sum().item())
        total += diff.numel()
    return max_drift, float(bad / max(1, total))


def _profile_family(tally, seed, mapping):
    from tron3.chat import Profiles

    device = tally.device
    toy = bool(tally.run.toy)
    users = 4 if toy else 100
    prefix = 8 if toy else 64
    symbols, answers = _profile_sequences(toy, users, seed)
    answers = torch.tensor(answers, dtype=torch.long)
    map_t = torch.as_tensor(mapping, dtype=torch.long, device=device)
    map_cpu = torch.as_tensor(mapping, dtype=torch.long)
    stage = f"profiles {seed}"
    total_units = 6 * users
    done = 0
    collected = {}
    for arm, model in (("tron", tally.tron), ("transformer", tally.control)):
        tolerance = _tolerance(model)
        with tempfile.TemporaryDirectory(prefix="wp07-profiles-") as root:
            profiles = Profiles(root)
            order = np.random.default_rng(
                [int(seed), 7710, 0 if arm == "tron" else 1]
            ).permutation(users)
            ids = _map_ids(torch.from_numpy(symbols), mapping, device)
            uninterrupted = {}
            for user in order:
                tally.check()
                x = ids[:, user:user + 1]
                if arm == "tron":
                    full = _tron_stream(model, x, all_logits=True)[0][prefix:]
                    _, prefix_state = _tron_stream(
                        model, x[:prefix], all_logits=False)
                    saved = _clone_state(prefix_state)
                else:
                    full = _control_stream(
                        model, x, None, all_logits=True)[0][prefix:]
                    limit = max(1, int(model.cfg.context))
                    saved = x[max(0, prefix - limit):prefix].detach().clone()
                uninterrupted[user] = full.detach().clone()
                profiles.save(f"user-{user}", saved)
                done += 1
                tally.tick(stage, done, total_units,
                           {"arm": arm, "user": int(user), "phase": "save"})
            own, exchange, reset = {}, {}, {}
            for user in order:
                tally.check()
                x = ids[:, user:user + 1]
                own_state = profiles.load(f"user-{user}", device)
                if own_state is None:
                    raise RuntimeError("saved profile could not be loaded")
                other = int((user + 1) % users)
                other_state = profiles.load(f"user-{other}", device)
                suffix = x[prefix:]
                own[user] = _resume_logits(model, own_state, suffix)
                exchange[user] = _resume_logits(model, other_state, suffix)
                reset[user] = _resume_logits(model, None, suffix)
                done += 1
                tally.tick(stage, done, total_units,
                           {"arm": arm, "user": int(user),
                            "phase": "resume"})
            deleted = {}
            for user in order:
                tally.check()
                name = f"user-{user}"
                profiles.delete(name)
                if profiles.load(name, device) is not None:
                    raise RuntimeError("profiles delete failed")
                x = ids[:, user:user + 1]
                deleted_state = profiles.load(name, device)
                deleted[user] = _resume_logits(model, deleted_state,
                                               x[prefix:])
                done += 1
                tally.tick(stage, done, total_units,
                           {"arm": arm, "user": int(user),
                            "phase": "delete"})
        own_d, own_c = _drift_stats(own, uninterrupted, tolerance)
        ex_d, ex_c = _drift_stats(exchange, uninterrupted, tolerance)
        re_d, re_c = _drift_stats(reset, uninterrupted, tolerance)
        de_d, de_c = _drift_stats(deleted, uninterrupted, tolerance)
        dr_d, dr_c = _drift_stats(deleted, reset, tolerance)
        wrong = 0
        own_right = 0
        count = 0
        for user in range(users):
            other = (user + 1) % users
            allowed_tokens = map_t[:8]
            ex_logits = exchange[user][-1, 0]
            ex_pred = allowed_tokens[
                ex_logits.index_select(0, allowed_tokens).argmax().item()]
            wrong += int(ex_pred.item() == map_t[answers[other]].item())
            own_logits = own[user][-1, 0]
            own_pred = allowed_tokens[
                own_logits.index_select(0, allowed_tokens).argmax().item()]
            own_right += int(own_pred.item() == map_t[answers[user]].item())
            count += 1
        collected[arm] = dict(
            tolerance=tolerance, own_drift=own_d, own_contam=own_c,
            exchange_drift=ex_d, exchange_contam=ex_c,
            reset_drift=re_d, reset_contam=re_c,
            deleted_drift=de_d, deleted_contam=de_c,
            deleted_reset_drift=dr_d,
            wrong_user=wrong / max(1, count),
            own_right=own_right / max(1, count),
        )
    tol_note = (f"resume tolerance fp32={_tolerance_from_text(collected['transformer']['tolerance'])} "
                f"tron={collected['tron']['tolerance']:g} "
                f"transformer={collected['transformer']['tolerance']:g}")
    notes_common = ("own resumed state vs uninterrupted stream; exchanged histories "
                    "and reset/deleted controls; control persisted exact suffix token "
                    "IDs, not features; user string used only as profile path key, "
                    "never as a model feature; " + tol_note)
    rows = []
    specs = [
        ("own_resume_max_drift", "own_drift", "logit", False,
         "max |resumed-own uninterrupted| logits"),
        ("own_resume_contamination_fraction", "own_contam", "fraction", False,
         "fraction of logits differing beyond tolerance"),
        ("exchange_max_drift", "exchange_drift", "logit", False,
         "max drift of exchanged-history logits from own uninterrupted"),
        ("exchange_contamination_fraction", "exchange_contam", "fraction",
         False, "fraction of exchanged logits beyond tolerance"),
        ("reset_max_drift", "reset_drift", "logit", False,
         "max drift of reset logits from own uninterrupted"),
        ("reset_contamination_fraction", "reset_contam", "fraction", False,
         "fraction of reset logits beyond tolerance"),
        ("deleted_max_drift", "deleted_drift", "logit", False,
         "max drift after delete/load-none from own uninterrupted"),
        ("deleted_contamination_fraction", "deleted_contam", "fraction", False,
         "fraction after delete beyond tolerance"),
        ("deleted_vs_reset_max_drift", "deleted_reset_drift", "logit", False,
         "delete must behave like reset"),
        ("wrong_user_answer_rate", "wrong_user", "fraction", False,
         "exchanged-history final predictions equal other user's answer"),
        ("own_answer_accuracy", "own_right", "accuracy", True,
         "own resumed final constrained-answer accuracy"),
    ]
    for metric, key, unit, higher, detail in specs:
        rows.append(_make_row(
            "profiles", metric, unit, higher,
            collected["tron"][key], collected["transformer"][key],
            users, seed, detail + "; " + notes_common))
    return rows


def _tolerance_from_text(value):
    return "2e-5" if float(value) <= 2e-5 else "0.02"


# ---------------------------------------------------------------------------
# family 3: A/B/A dictionaries and optional interventions


def _dictionary_batch(batch, seed):
    rng = np.random.default_rng([int(seed), 9101, int(batch)])
    keys = np.empty((batch, 4), dtype=np.int64)
    keys_disjoint = np.empty((batch, 4), dtype=np.int64)
    vals_a = np.empty((batch, 4), dtype=np.int64)
    vals_conflict = np.empty((batch, 4), dtype=np.int64)
    vals_disjoint = np.empty((batch, 4), dtype=np.int64)
    for lane in range(batch):
        order = rng.permutation(8) + 8
        keys[lane] = order[:4]
        keys_disjoint[lane] = order[4:]
        a = rng.integers(0, 8, size=4)
        vals_a[lane] = a
        vals_conflict[lane] = (a + rng.integers(1, 8, size=4)) % 8
        vals_disjoint[lane] = (a + rng.integers(1, 8, size=4)) % 8
    return keys, keys_disjoint, vals_a, vals_conflict, vals_disjoint


def _binding_tape(keys, vals, passes):
    batch = keys.shape[0]
    out = np.empty((passes * 8, batch), dtype=np.int64)
    for p in range(passes):
        for i in range(4):
            out[p * 8 + 2 * i] = keys[:, i]
            out[p * 8 + 2 * i + 1] = vals[:, i]
    return out


@contextmanager
def _zero_numeric_attr(module, name):
    if module is None or not hasattr(module, name):
        yield False, None
        return
    old = getattr(module, name)
    if torch.is_tensor(old):
        setattr(module, name, torch.zeros_like(old))
        try:
            yield True, old
        finally:
            setattr(module, name, old)
        return
    if isinstance(old, (int, float)) and not isinstance(old, bool):
        setattr(module, name, 0.0)
        try:
            yield True, old
        finally:
            setattr(module, name, old)
        return
    yield False, None


@contextmanager
def _optional_intervention(model, kind):
    """Temporarily apply prototype hooks when present; label unavailable."""
    if kind == "sleep_off":
        cfg = getattr(model, "cfg", None)
        if cfg is not None and hasattr(cfg, "sleep"):
            with _cfg_override(model, sleep=False):
                yield True, "cfg.sleep=False"
            return
        yield False, "unavailable hook: cfg.sleep / columns.sleep missing"
        return
    columns = getattr(model, "columns", None)
    if kind == "protection_zero":
        module = getattr(columns, "sleep", None) if columns is not None else None
        with _zero_numeric_attr(module, "protection") as (ok, _old):
            if ok:
                yield True, "model.columns.sleep.protection=0"
            else:
                yield False, "unavailable hook: model.columns.sleep.protection missing"
        return
    if kind == "link_scale_zero":
        module = getattr(columns, "episodes", None) if columns is not None else None
        with _zero_numeric_attr(module, "link_scale") as (ok, _old):
            if ok:
                yield True, "model.columns.episodes.link_scale=0"
            else:
                yield False, "unavailable hook: model.columns.episodes.link_scale missing"
        return
    raise ValueError(kind)


def _query_state(model, state, query_keys, target_vals, mapping, device):
    """Query four keys per lane on cloned state; never feed gold answers."""
    map_t = torch.as_tensor(mapping, dtype=torch.long, device=device)
    allowed_tokens = map_t[torch.arange(8, dtype=torch.long, device=device)]
    batch = query_keys.shape[0]
    c_hits = []
    u_hits = []
    for j in range(4):
        q = torch.as_tensor(query_keys[:, j], dtype=torch.long, device=device)
        ids = map_t[q].view(1, batch)
        target = map_t[torch.as_tensor(
            target_vals[:, j], dtype=torch.long, device=device)]
        clone = _clone_state(state)
        if isinstance(model, Tron3):
            logits = _tron_final(model, ids, clone)
        else:
            logits = _control_final(model, ids, clone)
        subset = logits.index_select(1, allowed_tokens)
        pred_c = allowed_tokens[subset.argmax(-1)]
        c_hits.append(pred_c == target)
        u_hits.append(logits.argmax(-1) == target)
    return (torch.stack(c_hits).float().mean().item(),
            torch.stack(u_hits).float().mean().item())


def _isolated_drift(model, state, query_keys, mapping, device):
    if not isinstance(model, Tron3) or state is None:
        return 0.0
    if not isinstance(state, tuple) or len(state) != 2:
        return 0.0
    map_t = torch.as_tensor(mapping, dtype=torch.long, device=device)
    batch = query_keys.shape[0]
    lane = 0

    def pick(part):
        if torch.is_tensor(part):
            if part.ndim >= 1 and part.shape[0] == batch:
                return part[lane:lane + 1].clone()
            return part.clone()
        if isinstance(part, dict):
            return {k: pick(v) for k, v in part.items()}
        if isinstance(part, (tuple, list)):
            return type(part)(pick(v) for v in part)
        return part

    drift = 0.0
    for key_index in range(2):
        token = map_t[torch.as_tensor(
            query_keys[lane, key_index], dtype=torch.long, device=device)]
        batched_ids = token.view(1, 1).expand(1, batch)
        isolated_ids = token.view(1, 1)
        batched = _tron_final(model, batched_ids, _clone_state(state))
        isolated = _tron_final(model, isolated_ids, pick(state))
        drift = max(drift, float((batched[lane:lane + 1] - isolated)
                                 .abs().max().item()))
    return drift

def _run_aba_arm(tally, model, mapping, seed, passes, keys, keys_b,
                 vals_a, vals_b):
    device = tally.device
    map_t = torch.as_tensor(mapping, dtype=torch.long, device=device)

    def enc(array):
        return map_t[torch.as_tensor(array, dtype=torch.long, device=device)]

    a_tape = enc(_binding_tape(keys, vals_a, passes))
    b_tape = enc(_binding_tape(keys_b, vals_b, passes))
    tally.check()
    state_a = _phase_state(model, None, a_tape)
    pre_c, pre_u = _query_state(model, state_a, keys, vals_a, mapping, device)
    tally.check()
    state_b = _phase_state(model, _clone_state(state_a), b_tape)
    post_c, post_u = _query_state(model, state_b, keys, vals_a, mapping, device)
    tally.check()
    state_aba = _phase_state(model, _clone_state(state_b), a_tape)
    relearn_c, relearn_u = _query_state(
        model, state_aba, keys, vals_a, mapping, device)
    fresh_c, fresh_u = _query_state(
        model, None, keys, vals_a, mapping, device)
    # Unrelated prefix dictionary drawn from a different seed.
    unrel_keys, _, unrel_vals, _, _ = _dictionary_batch(
        keys.shape[0], seed + 17)
    unrel_tape = enc(_binding_tape(unrel_keys, unrel_vals, passes))
    state_unrel = _phase_state(model, None, unrel_tape)
    tally.check()
    unrelated_c, unrelated_u = _query_state(
        model, state_unrel, keys, vals_a, mapping, device)
    if isinstance(model, Tron3):
        cleared_state = _clear_fast(state_a)
        cleared_c, cleared_u = _query_state(
            model, cleared_state, keys, vals_a, mapping, device)
        iso = _isolated_drift(model, state_a, keys, mapping, device)
    else:
        # Clearing the exact context state of the control gives fresh behavior.
        cleared_c, cleared_u = fresh_c, fresh_u
        iso = 0.0
    return dict(pre_c=pre_c, pre_u=pre_u, post_c=post_c, post_u=post_u,
                relearn_c=relearn_c, relearn_u=relearn_u,
                fresh_c=fresh_c, fresh_u=fresh_u,
                unrelated_c=unrelated_c, unrelated_u=unrelated_u,
                cleared_c=cleared_c, cleared_u=cleared_u,
                isolated_drift=iso)


def _emit_aba_rows(rows, tally, tron_m, trans_m, notes, n, seed, tag):
    metric_specs = (
        ("pre_accuracy_constrained", "pre_c", True),
        ("post_accuracy_constrained", "post_c", True),
        ("relearn_accuracy_constrained", "relearn_c", True),
        ("pre_accuracy_unrestricted", "pre_u", True),
        ("post_accuracy_unrestricted", "post_u", True),
        ("relearn_accuracy_unrestricted", "relearn_u", True),
        ("fresh_accuracy_constrained", "fresh_c", True),
        ("fresh_accuracy_unrestricted", "fresh_u", True),
        ("unrelated_prefix_accuracy_constrained", "unrelated_c", True),
        ("unrelated_prefix_accuracy_unrestricted", "unrelated_u", True),
        ("cleared_fast_accuracy_constrained", "cleared_c", True),
        ("cleared_fast_accuracy_unrestricted", "cleared_u", True),
    )
    for metric, key, higher in metric_specs:
        unit = ("accuracy" if "accuracy" in metric else "fraction")
        rows.append(_make_row(
            "aba", f"{metric} {tag}", unit, higher,
            tron_m[key], trans_m[key], n, seed, notes))
    rows.append(_make_row(
        "aba", f"forgetting_pre_minus_post {tag}", "accuracy", False,
        tron_m["pre_c"] - tron_m["post_c"],
        trans_m["pre_c"] - trans_m["post_c"], n, seed,
        notes + "; forgetting=pre-post, positive means more forgetting"))
    rows.append(_make_row(
        "aba", f"isolated_state_max_drift {tag}", "logit", False,
        tron_m["isolated_drift"], trans_m["isolated_drift"], n, seed,
        notes + "; batched lane vs isolated lane output drift; transformer "
        "lanes are independent by construction"))


def _aba_family(tally, seed, mapping):
    rows = []
    toy = bool(tally.run.toy)
    batch = 2 if toy else 64
    passes_list = (1, 2, 4, 8)
    b_types = (False, True)
    keys, keys_disjoint, vals_a, vals_conf, vals_disj = _dictionary_batch(
        batch, seed)
    interventions = [
        ("main", None),
        ("sleep_off", "sleep_off"),
        ("protection_zero", "protection_zero"),
        ("link_scale_zero", "link_scale_zero"),
    ]
    stage = f"aba {seed}"
    total = len(passes_list) * len(b_types) * len(interventions)
    done = 0
    for passes in passes_list:
        for disjoint in b_types:
            keys_b = keys_disjoint if disjoint else keys
            vals_b = vals_disj if disjoint else vals_conf
            label_b = "disjoint" if disjoint else "conflicting"
            base_tag = f"passes={passes} B={label_b}"
            tally.check()
            main_tron = _run_aba_arm(
                tally, tally.tron, mapping, seed, passes, keys, keys_b,
                vals_a, vals_b)
            main_trans = _run_aba_arm(
                tally, tally.control, mapping, seed, passes, keys, keys_b,
                vals_a, vals_b)
            notes = (f"{base_tag}; four-binding random key dictionary; A/B/A; "
                     f"queries on cloned state without feeding gold answers "
                     f"into measured history; {_mapping_note(mapping, tally.codec)}")
            _emit_aba_rows(rows, tally, main_tron, main_trans, notes,
                           batch * 4, seed, f"{base_tag} main")
            done += 1
            tally.tick(stage, done, total, {"passes": passes,
                                            "disjoint": bool(disjoint),
                                            "intervention": "main"})
            for label, kind in interventions[1:]:
                tally.check()
                with _optional_intervention(tally.tron, kind) as (ok, detail):
                    if ok:
                        tron_m = _run_aba_arm(
                            tally, tally.tron, mapping, seed, passes, keys,
                            keys_b, vals_a, vals_b)
                        tag_note = detail
                    else:
                        tron_m = main_tron
                        tag_note = detail
                note = (f"{base_tag}; intervention={label} "
                        f"({'available' if ok else 'unavailable'}): {tag_note}; "
                        f"compared with unchanged transformer baseline; "
                        f"queries on cloned state without gold answers; "
                        f"{_mapping_note(mapping, tally.codec)}")
                _emit_aba_rows(rows, tally, tron_m, main_trans, note,
                               batch * 4, seed, f"{base_tag} {label}")
                done += 1
                tally.tick(stage, done, total, {"passes": passes,
                                                "disjoint": bool(disjoint),
                                                "intervention": label})
    return rows


# ---------------------------------------------------------------------------
# family 4: delayed binary reward, reversal and scalar controls


def _reward_environment(batch, seed):
    trials = 16
    rng = np.random.default_rng([int(seed), 4401, int(batch)])
    flip = rng.integers(2, size=batch).astype(np.int64)
    cues = rng.integers(0, 2, size=(trials, batch)).astype(np.int64)
    distractors = rng.integers(7, 32, size=(4, trials, batch)).astype(np.int64)
    delays = (1, 4, 16)
    fillers = []
    trial_delays = []
    for trial in range(trials):
        delay = delays[trial % len(delays)]
        trial_delays.append(delay)
        fillers.append(rng.integers(7, 32, size=(delay, batch)).astype(np.int64))
    return dict(trials=trials, flip=flip, cues=cues,
                distractors=distractors, delays=trial_delays,
                fillers=fillers)


def _reward_rollout(tally, model, mapping, env, mode, stage,
                    done_base, total_units):
    device = tally.device
    batch = env["flip"].shape[0]
    map_t = torch.as_tensor(mapping, dtype=torch.long, device=device)
    action_tokens = map_t[torch.tensor([2, 3], dtype=torch.long, device=device)]
    cue_tokens = map_t[torch.as_tensor(env["cues"], dtype=torch.long,
                                       device=device)]
    distractor_tokens = map_t[torch.as_tensor(
        env["distractors"], dtype=torch.long, device=device)]
    fillers = [map_t[torch.as_tensor(f, dtype=torch.long, device=device)]
               for f in env["fillers"]]
    choice = map_t[6].view(1, 1).expand(1, batch)
    flip = torch.as_tensor(env["flip"], dtype=torch.long, device=device)
    tron = isinstance(model, Tron3)
    state = None
    correct_log = []
    action_log = []
    rewards_at = []
    for trial in range(env["trials"]):
        tally.check()
        prefix = torch.cat((cue_tokens[trial:trial + 1],
                            distractor_tokens[:, trial, :], choice), 0)
        if tron:
            zeros = torch.zeros((len(prefix), batch), dtype=torch.float32,
                                device=device)
            logits, state = _tron_stream(
                model, prefix, state, reward=zeros, all_logits=False)
        else:
            logits, state = _control_stream(
                model, prefix, state, all_logits=False)
        choice_logits = logits.index_select(1, action_tokens)
        action = choice_logits.argmax(-1)  # 0/1 on device
        target_flip = flip if trial < 8 else (flip ^ 1)
        target_action = torch.as_tensor(
            env["cues"][trial], dtype=torch.long, device=device) ^ target_flip
        correct = action == target_action
        reward_scalar = correct.float() * 2.0 - 1.0
        action_token = map_t[action + 2].view(1, batch)
        reward_symbol = torch.where(
            correct, torch.full_like(action, 4), torch.full_like(action, 5))
        reward_token = map_t[reward_symbol].view(1, batch)
        tail = torch.cat((action_token, fillers[trial], reward_token), 0)
        if tron:
            reward_vec = torch.zeros((len(tail), batch), dtype=torch.float32,
                                     device=device)
            if mode == "matching":
                reward_vec[-1] = reward_scalar
            elif mode == "shuffled":
                reward_vec[-1] = reward_scalar.roll(1, 0)
            elif mode == "off":
                pass
            else:
                raise ValueError(mode)
            _, state = _tron_stream(
                model, tail, state, reward=reward_vec, all_logits=False)
        else:
            _, state = _control_stream(model, tail, state, all_logits=False)
        correct_log.append(correct.detach().cpu())
        action_log.append(action.detach().cpu())
        rewards_at.append(len(tail) - 1)
        done = done_base + trial + 1
        tally.tick(stage, min(done, total_units), total_units,
                   {"mode": str(mode), "trial": trial + 1})
    correct = torch.stack(correct_log, 0)
    actions = torch.stack(action_log, 0)
    return correct, actions, rewards_at


def _first_two_after_reversal(correct):
    values = []
    for lane in range(correct.shape[1]):
        found = 9
        for i in range(8, 15):
            if bool(correct[i, lane]) and bool(correct[i + 1, lane]):
                found = i - 8 + 1
                break
        values.append(found)
    return float(np.mean(values)) if values else 9.0


def _return_stats(correct, actions, delays):
    returns = correct.float() * 2.0 - 1.0
    result = dict(
        trial_return=returns.mean().item(),
        before=returns[:8].mean().item(),
        after=returns[8:].mean().item(),
        first_two=_first_two_after_reversal(correct),
        distinct=int(len({
            tuple(actions[:, lane].tolist())
            for lane in range(actions.shape[1])
        })),
    )
    for delay in (1, 4, 16):
        idx = [i for i, value in enumerate(delays) if value == delay]
        result[f"delay_{delay}"] = returns[idx].mean().item()
    return result


def _reward_family(tally, seed, mapping):
    rows = []
    toy = bool(tally.run.toy)
    batch = 2 if toy else 64
    env = _reward_environment(batch, seed)
    stage = f"reward {seed}"
    total = 4 * env["trials"]
    arms = (
        ("tron", tally.tron, "matching"),
        ("transformer", tally.control, None),
        ("tron_feedback_off", tally.tron, "off"),
        ("tron_lane_shuffled", tally.tron, "shuffled"),
    )
    results = {}
    for index, (arm, model, mode) in enumerate(arms):
        tally.check()
        correct, actions, rewards_at = _reward_rollout(
            tally, model, mapping, env, mode, stage,
            index * env["trials"], total)
        stats = _return_stats(correct, actions, env["delays"])
        stats["rewards_at"] = rewards_at
        results[arm] = stats
    n = batch * env["trials"]
    env_note = (
        f"identical environment seed={seed} and tapes for all arms; "
        "per-lane randomized binary cue-action map; no feedback before choice; "
        "Tron scalar reward is +/-1 only at final feedback tick via [T,B] "
        "tensor with zeros elsewhere; observed action token and delay "
        "1/4/16 precede signed reward token for both models; action=argmax "
        f"over action tokens on device; {_mapping_note(mapping, tally.codec)}")
    main_t = results["tron"]
    main_c = results["transformer"]
    for key, metric, higher, unit in (
            ("trial_return", "trial_return", True, "return 2*correct-1"),
            ("before", "trial_return_before_reversal", True,
             "return 2*correct-1"),
            ("after", "trial_return_after_reversal", True,
             "return 2*correct-1"),
            ("first_two", "first_two_correct_after_reversal", False,
             "reversed trial index"),
            ("distinct", "distinct_action_trajectories", True, "count"),
            ("delay_1", "trial_return_delay_1", True, "return 2*correct-1"),
            ("delay_4", "trial_return_delay_4", True, "return 2*correct-1"),
            ("delay_16", "trial_return_delay_16", True, "return 2*correct-1")):
        note = env_note
        if metric == "first_two_correct_after_reversal":
            note += "; first reversed-trial index of two consecutive correct, 9 if absent"
        rows.append(_make_row("reward", metric, unit, higher,
                              main_t[key], main_c[key], n, seed, note))
    for arm, label in (("tron_feedback_off", "feedback_off"),
                       ("tron_lane_shuffled", "lane_shuffled")):
        stats = results[arm]
        for key, metric, higher in (
                ("trial_return", "trial_return", True),
                ("before", "trial_return_before_reversal", True),
                ("after", "trial_return_after_reversal", True),
                ("first_two", "first_two_correct_after_reversal", False),
                ("distinct", "distinct_action_trajectories", True),
                ("delay_1", "trial_return_delay_1", True),
                ("delay_4", "trial_return_delay_4", True),
                ("delay_16", "trial_return_delay_16", True)):
            unit = ("reversed trial index" if "first_two" in metric else
                    ("count" if metric == "distinct_action_trajectories"
                     else "return 2*correct-1"))
            note = (env_note + f"; Tron control={label}; transformer column "
                    "is unchanged baseline")
            if "first_two" in metric:
                note += "; 9 if absent"
            rows.append(_make_row(
                "reward", f"{metric}_{label}", unit, higher,
                stats[key], main_c[key], n, seed, note))
    return rows


# ---------------------------------------------------------------------------
# family 5: frozen long-context BPB by position


def _context_bounds(length):
    if length <= 0:
        return []
    starts = [0]
    pos = 512
    while pos < length:
        starts.append(pos)
        pos *= 2
    bounds = []
    for start in starts:
        end = min(length, 512 if start == 0 else start * 2)
        if start < end:
            bounds.append((start, end))
    return bounds


def _context_bits(tally, model, prefix, targets, stage):
    total = len(targets)
    if total <= 0:
        return torch.empty(0, dtype=torch.double)
    if isinstance(model, Tron3):
        seen = {"tokens": 0}
        total_inputs = max(1, len(prefix) + total - 1)

        def hook(_module, args, _output):
            ids = args[0]
            seen["tokens"] += int(ids.numel())
            done = min(total, int(seen["tokens"] * total / total_inputs))
            tally.tick(stage, max(0, done), total,
                       {"tokens_seen": min(seen["tokens"], total_inputs)})

        handle = model.register_forward_hook(hook)
        try:
            values = context12.bits(model, prefix, targets)
        finally:
            handle.remove()
        tally.tick(stage, total, total, {"tokens_seen": total_inputs})
        if len(values) != total:
            raise RuntimeError("incomplete rolling bits")
        return values.double()

    def tick(done, _total):
        done = max(0, min(total, int(done)))
        tally.tick(stage, done, total, {"tokens_seen": done})

    values = context12.bits(model, prefix, targets, tick=tick)
    tally.tick(stage, total, total, {"tokens_seen": total})
    if len(values) != total:
        raise RuntimeError("incomplete rolling bits")
    return values.double()


def _bpb(values, sizes):
    denom = sizes.double().sum()
    if float(denom) <= 0:
        raise ZeroDivisionError("zero byte denominator")
    return float(values.double().sum() / denom)


def _context_family(tally, mapping):
    rows = []
    boundary = [int(tally.codec.end)]
    limit = 1024 if bool(tally.run.toy) else 16384
    streams = {}
    for name, text in context12.corpora(bool(tally.run.toy)):
        ids = list(tally.codec.encode(text))[:limit]
        if len(ids) < 2:
            raise RuntimeError(f"short context stream {name}")
        streams[name] = ids
    details = {}
    for name, ids in streams.items():
        tally.check()
        sizes = context12.byte_counts(
            tally.codec, ids).cpu().double()
        other_name = "python" if name == "web" else "web"
        other = streams[other_name]
        unrelated = (other * (1 + len(ids) // max(1, len(other)) + 1))[:len(ids)]
        bounds = _context_bounds(len(ids))
        per_model = {}
        for arm, model in (("tron", tally.tron),
                           ("transformer", tally.control)):
            tally.check()
            first = _context_bits(
                tally, model, boundary, ids,
                f"context {name} {arm} first")
            if isinstance(model, Tron3):
                reread = _context_bits(
                    tally, model, boundary + ids + boundary, ids,
                    f"context {name} {arm} reread")
                unrel = _context_bits(
                    tally, model, boundary + unrelated + boundary, ids,
                    f"context {name} {arm} unrelated")
            else:
                ctx = max(1, int(model.cfg.context))
                n_head = min(ctx, len(ids))
                rep_head = _context_bits(
                    tally, model, boundary + ids + boundary, ids[:n_head],
                    f"context {name} {arm} reread")
                reread = torch.cat((rep_head, first[n_head:]))
                unrel_head = _context_bits(
                    tally, model, boundary + unrelated + boundary, ids[:n_head],
                    f"context {name} {arm} unrelated")
                unrel = torch.cat((unrel_head, first[n_head:]))
            reset_parts = []
            for start, end in bounds:
                tally.check()
                bin_ids = ids[start:end]
                if isinstance(model, Tron3):
                    piece = _context_bits(
                        tally, model, boundary, bin_ids,
                        f"context {name} {arm} reset {start}")
                else:
                    ctx = max(1, int(model.cfg.context))
                    n_head = min(ctx, len(bin_ids))
                    piece = _context_bits(
                        tally, model, boundary, bin_ids[:n_head],
                        f"context {name} {arm} reset {start}")
                    if n_head < len(bin_ids):
                        piece = torch.cat((
                            piece, first[start + n_head:end]))
                reset_parts.append(piece)
            reset = (torch.cat(reset_parts) if reset_parts
                     else first.clone())
            if len(reset) != len(ids):
                raise RuntimeError("reset bits length mismatch")
            for tensor in (first, reread, unrel, reset):
                if len(tensor) != len(ids) or not bool(
                        tensor.isfinite().all()):
                    raise RuntimeError("incomplete context scores")
            per_model[arm] = dict(first=first, reread=reread,
                                  unrelated=unrel, reset=reset)
        details[name] = (sizes, bounds, per_model)
    for name, (sizes, bounds, per_model) in details.items():
        for seed in SEEDS:
            for start, end in bounds:
                tally.check()
                bin_sizes = sizes[start:end]
                byte_total = int(bin_sizes.sum().item())
                values = {}
                for arm in ("tron", "transformer"):
                    values[arm] = {}
                    for condition in ("first", "reread", "unrelated", "reset"):
                        values[arm][condition] = _bpb(
                            per_model[arm][condition][start:end], bin_sizes)
                base_note = (
                    f"{name} positions {start}..{end - 1}; exact original "
                    f"byte denominator={byte_total} over {end - start} targets; "
                    "sum NLL/(ln(2)*original bytes), same targets for every "
                    "condition; doubling bins start at 512; deterministic "
                    f"corpora, seed {seed} labels the same frozen tape")
                for condition in ("first", "reread", "unrelated", "reset"):
                    rows.append(_make_row(
                        f"context {name}", f"BPB {start}:{end} {condition}",
                        "bits per original byte", False,
                        values["tron"][condition],
                        values["transformer"][condition], end - start, seed,
                        base_note + f"; {condition} condition"))
                for metric, tron_v, trans_v in (
                        ("reread_gain",
                         values["tron"]["first"] - values["tron"]["reread"],
                         values["transformer"]["first"] -
                         values["transformer"]["reread"]),
                        ("reread_vs_unrelated_gain",
                         values["tron"]["unrelated"] - values["tron"]["reread"],
                         values["transformer"]["unrelated"] -
                         values["transformer"]["reread"]),
                        ("reset_gain_continuous_vs_reset",
                         values["tron"]["reset"] - values["tron"]["first"],
                         values["transformer"]["reset"] -
                         values["transformer"]["first"])):
                    rows.append(_make_row(
                        f"context {name}", f"{metric} {start}:{end}",
                        "bits per original byte", True, tron_v, trans_v,
                        end - start, seed,
                        base_note + "; positive gain means fewer bits"))
    return rows


# ---------------------------------------------------------------------------
# family 6: batch-one decode latency, carry bytes, routing stats and MAC proxy


def _read_stats(model):
    raw = getattr(model, "stats", None)
    if raw is None:
        return {}
    out = {}
    for key in ("visits", "repeats", "active_sites", "route_tokens"):
        if isinstance(raw, dict):
            if key not in raw:
                continue
            value = raw[key]
        else:
            value = getattr(raw, key, None)
            if value is None:
                continue
        if torch.is_tensor(value):
            number = float(value.detach().float().sum().item())
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            number = float(value)
        else:
            continue
        if math.isfinite(number):
            out[key] = number
    return out


def _mac_proxy(model):
    flops = getattr(model, "flops", None)
    if callable(flops):
        value = flops()
        value = float(value.detach().cpu().item()) if torch.is_tensor(value) else float(value)
        return value / 6.0
    total = 0

    def visit(module):
        nonlocal total
        for child in module.children():
            visit(child)
        if isinstance(module, nn.Linear):
            total += int(module.weight.numel())

    visit(model)
    return float(total)


@contextmanager
def _router_variant(model, variant):
    if variant == "dense":
        with _cfg_override(model, sparse=False, adaptive=False):
            yield True, "dense: cfg.sparse=False cfg.adaptive=False"
    elif variant == "sparse":
        with _cfg_override(model, sparse=True, adaptive=True):
            yield True, "sparse: cfg.sparse=True cfg.adaptive=True"
    elif variant == "adaptive_off":
        with _cfg_override(model, sparse=True, adaptive=False):
            yield True, "adaptive_off: cfg.sparse=True cfg.adaptive=False"
    elif variant == "forced_repeats":
        router = getattr(model, "router", None)
        if router is not None and hasattr(router, "force_repeat"):
            with _cfg_override(model, sparse=True, adaptive=True):
                with _attr_override(router, "force_repeat", True):
                    yield True, "forced_repeats: router.force_repeat=True"
        else:
            with _cfg_override(model, sparse=True, adaptive=True):
                yield False, ("unavailable hook: router.force_repeat missing; "
                              "using sparse adaptive baseline")
    else:
        raise ValueError(variant)


def _prefill(tally, model, ids, stage):
    if not isinstance(model, Tron3):
        limit = max(1, int(model.cfg.context))
        window = ids[-limit:].detach().clone()
        out = _control_call(model, window)
        if not bool(out.isfinite().all()):
            raise FloatingPointError("nonfinite prefill")
        tally.tick(stage, 1, 1, {"prefill_chunks": 1})
        return window
    step = _chunk_size(model)
    chunks = (len(ids) + step - 1) // step
    state = None
    for index, start in enumerate(range(0, len(ids), step)):
        tally.check()
        part = ids[start:start + step]
        with torch.inference_mode():
            with _autocast(part.device):
                out, state = model(part, state)
        if not bool(out.float().isfinite().all()):
            raise FloatingPointError("nonfinite prefill")
        tally.tick(stage, index + 1, chunks,
                   {"prefill_chunks": index + 1})
    return state


def _idle_decode_tokens(prefix_cpu, vocab, samples, idle, seed):
    total = samples + 2
    rng = np.random.default_rng([
        int(seed), int(len(prefix_cpu)), int(round(float(idle) * 100)), 6601])
    random_values = rng.integers(0, vocab, size=total, dtype=np.int64)
    n_repeat = int(round(float(idle) * samples))
    repeat_positions = set(
        (rng.permutation(samples)[:n_repeat] + 2).tolist())
    values = np.empty(total, dtype=np.int64)
    previous = int(prefix_cpu[-1, 0])
    for i in range(total):
        value = int(random_values[i]) if i not in repeat_positions else previous
        values[i] = value
        previous = value
    return torch.from_numpy(values).view(total, 1)


def _decode_step(model, state, token):
    if isinstance(model, Tron3):
        with _autocast(token.device):
            out, new_state = model(token, state)
        return out[-1], new_state
    limit = max(1, int(model.cfg.context))
    combined = _combined_state(state, token)
    window = combined[-limit:]
    with _autocast(token.device):
        out, _ = model(window, None)
    return out[-1], window.detach().clone()


def _measure_decode(tally, model, prefix_state, prefix_cpu, vocab, samples,
                    idle, seed, stage):
    device = tally.device
    tokens_cpu = _idle_decode_tokens(prefix_cpu, vocab, samples, idle, seed)
    tokens = tokens_cpu.to(device=device, dtype=torch.long)
    state = _clone_state(prefix_state)
    with torch.inference_mode():
        for i in range(2):
            tally.check()
            logits, state = _decode_step(model, state, tokens[i:i + 1])
            if not bool(logits.float().isfinite().all()):
                raise FloatingPointError("nonfinite decode warmup")
        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base_mem = torch.cuda.memory_allocated()
        else:
            base_mem = None
        times = []
        stats_total = {}
        last_state = state
        for i in range(samples):
            tally.check()
            token = tokens[2 + i:3 + i]
            if device.type == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            logits, last_state = _decode_step(model, state, token)
            if device.type == "cuda":
                torch.cuda.synchronize()
            end = time.perf_counter()
            if not bool(logits.float().isfinite().all()):
                raise FloatingPointError("nonfinite decode logits")
            times.append((end - start) * 1000.0)
            state = last_state
            step_stats = _read_stats(model)
            for key, value in step_stats.items():
                stats_total[key] = stats_total.get(key, 0.0) + value
            tally.tick(stage, i + 1, samples, {"sample": i + 1})
        if device.type == "cuda":
            torch.cuda.synchronize()
            peak = float(torch.cuda.max_memory_allocated() - base_mem)
        else:
            peak = None
    return dict(
        times=times, peak=peak,
        logical=_state_bytes(last_state),
        backing=_backing_bytes(last_state),
        stats=stats_total,
    )


def _p95(times):
    ordered = sorted(times)
    index = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return float(ordered[index])


def _efficiency_family(tally, mapping):
    rows = []
    toy = bool(tally.run.toy)
    prefixes = (32, 64) if toy else (512, 4096)
    idles = (0.0, 0.5, 0.95)
    samples = 3 if toy else 21
    vocab = min(int(tally.tron.cfg.vocab), int(tally.control.cfg.vocab))
    variants = ("dense", "sparse", "adaptive_off", "forced_repeats")
    device = tally.device
    for seed in SEEDS:
        tally.check()
        prefix_cpu = {}
        for length in prefixes:
            generator = torch.Generator().manual_seed(int(seed) + length * 13)
            prefix_cpu[length] = torch.randint(
                0, vocab, (length, 1), generator=generator, dtype=torch.long)
        control_cache = {}
        for length in prefixes:
            ids = prefix_cpu[length].to(device=device, dtype=torch.long)
            state = _prefill(
                tally, tally.control, ids,
                f"decode prefill transformer {length} seed{seed}")
            for idle in idles:
                stage = f"decode transformer {length} {idle:.2f} seed{seed}"
                control_cache[(length, idle)] = _measure_decode(
                    tally, tally.control, state, prefix_cpu[length], vocab,
                    samples, idle, seed, stage)
        for variant in variants:
            tally.check()
            with _router_variant(tally.tron, variant) as (available, detail):
                proxy_t = _mac_proxy(tally.tron)
                proxy_c = _mac_proxy(tally.control)
                variant_results = {}
                all_stats = []
                for length in prefixes:
                    ids = prefix_cpu[length].to(device=device, dtype=torch.long)
                    prefill_state = _prefill(
                        tally, tally.tron, ids,
                        f"decode prefill {variant} {length} seed{seed}")
                    for idle in idles:
                        stage = f"decode {variant} {length} {idle:.2f} seed{seed}"
                        result = _measure_decode(
                            tally, tally.tron, prefill_state, prefix_cpu[length],
                            vocab, samples, idle, seed, stage)
                        variant_results[(length, idle)] = result
                        if result["stats"]:
                            all_stats.append(result["stats"])
                for length in prefixes:
                    for idle in idles:
                        tv = variant_results[(length, idle)]
                        cv = control_cache[(length, idle)]
                        task = f"decode {variant}"
                        note = (
                            f"batch-one synchronized decode after 2 warmup "
                            f"steps; prefix={length}; idle repeated-input "
                            f"fraction={idle:.0%}; {samples} samples; "
                            f"variant={detail}; available={available}; "
                            "transformer column is unchanged actual "
                            "implementation; latency/carry bytes only, "
                            "inference cost kept separate from matched "
                            "training; energy not measured")
                        tag = f"prefix={length} idle={idle:.2f}"
                        rows.append(_make_row(
                            task, f"median_ms {tag}", "ms", False,
                            statistics.median(tv["times"]),
                            statistics.median(cv["times"]),
                            samples, seed, note))
                        rows.append(_make_row(
                            task, f"p95_ms {tag}", "ms", False,
                            _p95(tv["times"]), _p95(cv["times"]),
                            samples, seed, note + "; nearest-rank p95"))
                        rows.append(_make_row(
                            task, f"logical_carry_bytes {tag}", "bytes", False,
                            tv["logical"], cv["logical"], samples, seed,
                            note + "; logical tensor carry bytes"))
                        rows.append(_make_row(
                            task, f"backing_carry_bytes {tag}", "bytes", False,
                            tv["backing"], cv["backing"], samples, seed,
                            note + "; unique backing storage bytes"))
                        peak_t = 0.0 if tv["peak"] is None else tv["peak"]
                        peak_c = 0.0 if cv["peak"] is None else cv["peak"]
                        peak_note = note + (
                            "; CUDA peak available" if device.type == "cuda"
                            else "; CUDA peak unavailable on CPU (0)")
                        rows.append(_make_row(
                            task, f"cuda_peak_bytes {tag}", "bytes", False,
                            peak_t, peak_c, samples, seed, peak_note))
                stat_keys = ("visits", "repeats", "active_sites")
                if all_stats:
                    means = {}
                    for key in stat_keys:
                        vals = []
                        for stats in all_stats:
                            route = stats.get("route_tokens", 0.0)
                            if key in stats:
                                vals.append(stats[key] / max(1.0, route))
                        means[key] = (sum(vals) / len(vals)) if vals else 0.0
                    stats_note = (
                        "visits/repeats/active_sites per token read from "
                        "model.stats; route_tokens denominator from "
                        "model.stats, average over measured conditions; "
                        "aggregate work reported honestly")
                else:
                    means = {key: 0.0 for key in stat_keys}
                    stats_note = (
                        "unavailable hook: model.stats routing counters "
                        "missing; baseline 0")
                for key in stat_keys:
                    rows.append(_make_row(
                        f"decode {variant}", f"{key}_per_token",
                        "sites/token", False, means[key], 0.0,
                        len(prefixes) * len(idles) * samples, seed,
                        f"prefixes={prefixes} idle fractions={idles}; "
                        f"{stats_note}; transformer has no routing stats "
                        f"(unavailable, 0); variant={detail}; "
                        f"available={available}; energy not measured"))
                rows.append(_make_row(
                    f"decode {variant}", "inference_mac_proxy_per_token",
                    "MAC/token", False, proxy_t, proxy_c, 1, seed,
                    f"inference matmul MAC proxy from model.flops()/6 for "
                    f"{variant}: {detail}; available={available}; "
                    "transformer actual implementation; excludes scan, "
                    "attention and pointwise work where not counted by "
                    "wrapper; latency and MAC proxies are separate from "
                    "energy (not measured) and from matched training cost"))
    tally.emit(rows)
    return rows


# ---------------------------------------------------------------------------
# suite entry point


def suite(run: Run, tron: Tron3, control: nn.Module, codec: object,
          progress: Progress) -> dict:
    if float(run.deadline) <= time.monotonic():
        raise TimeoutError("probe deadline already expired")
    tally = _Tally(run, tron, control, codec, progress)
    tally.check()
    mapping = _symbol_mapping(tron, control, codec)
    with _eval_modes(tron, control), torch.inference_mode():
        _family_synthetic(tally, mapping)
        for seed in SEEDS:
            tally.emit(_profile_family(tally, seed, mapping))
        for seed in SEEDS:
            tally.emit(_aba_family(tally, seed, mapping))
        for seed in SEEDS:
            tally.emit(_reward_family(tally, seed, mapping))
        tally.emit(_context_family(tally, mapping))
        _efficiency_family(tally, mapping)
    tally.check()
    return {"rows": tally.rows}
