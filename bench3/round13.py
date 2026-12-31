"""Round 13: equal-compute Tron v3 training, screening, evaluation and CLI.

Only this module, ``bench3.ledger`` and ``bench3.report`` are owned by WP-08.
Partner modules (tasks, probes, chat generation, streams) are imported lazily so
standalone tests can mock the boundaries while other tickets are in flight.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import importlib
import json
import math
import os
import random
import signal
import tempfile
import threading
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from . import ledger
from .ledger import budgets, nearest_div


STAGE_FLAGS = ("delta", "episodes", "modulation", "sleep", "adaptive", "sparse",
               "workspace")
REQUIRED_STATS = ("delta_mass", "admissions", "modulation_abs", "plastic_change",
                  "replays", "slow_change", "visits", "repeats", "active_sites",
                  "route_tokens")
SCREEN_TASKS = ("latch", "noisy_latch", "recall", "revision", "untouched")
SCREEN_LENGTHS = (64, 256, 1024)
SCREEN_LIMIT_SECONDS = 3600.0
GLOBAL_LIMIT_SECONDS = 21540.0
SNAPSHOT_TARGET_SECONDS = 240.0
SNAPSHOT_WATCHDOG_SECONDS = 300.0
TOY_WARNING = ("TOY SMOKE ONLY: tiny dimensions and local batches verify the "
               "pipeline; no toy result is a claim about Tron v3.")


# ---------------------------------------------------------------------------
# JSON, atomic persistence, deadlines, progress


def _jsonable(value, *, path="metrics"):
    if isinstance(value, dict):
        return {str(k): _jsonable(v, path=f"{path}.{k}") for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v, path=f"{path}[{i}]") for i, v in enumerate(value)]
    if isinstance(value, torch.Tensor):
        if value.numel() == 1:
            return _jsonable(value.detach().cpu().item(), path=path)
        return _jsonable(value.detach().cpu().tolist(), path=path)
    if hasattr(value, "item") and not isinstance(value, (str, bytes)):
        try:
            return _jsonable(value.item(), path=path)
        except Exception:
            pass
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise FloatingPointError(f"nonfinite value at {path}: {value!r}")
        return value
    raise TypeError(f"not JSON-safe at {path}: {type(value).__name__}")


def _atomic_write_text(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", errors="backslashreplace", dir=path.parent,
            prefix=f".{path.name}.", suffix=".tmp", delete=False
        ) as handle:
            temp = Path(handle.name)
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
        temp = None
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def _atomic_write_json(path: Path, payload) -> None:
    cleaned = _jsonable(payload, path=str(path))
    _atomic_write_text(path, json.dumps(cleaned, indent=2, sort_keys=False,
                                        allow_nan=False) + "\n")


def _atomic_torch_save(path: Path, payload) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp",
            delete=False
        ) as handle:
            temp = Path(handle.name)
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
        temp = None
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def _now() -> float:
    return time.monotonic()


def _check_deadline(deadline: float, what: str = "operation") -> float:
    now = _now()
    if now >= float(deadline):
        raise TimeoutError(f"{what} exceeded deadline (now={now:.3f}, "
                           f"deadline={float(deadline):.3f})")
    return now


def _synchronize(device) -> None:
    device = str(device)
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize(device)


@contextlib.contextmanager
def _autocast(device):
    enabled = str(device).startswith("cuda")
    with torch.autocast(device_type="cuda" if enabled else "cpu",
                        dtype=torch.bfloat16, enabled=enabled):
        yield


@contextlib.contextmanager
def _screen_deadline_timer(deadline: float):
    """Separate wall-clock deadline, including blocked Python/C calls."""
    remaining = float(deadline) - _now()
    if remaining <= 0:
        raise TimeoutError("screen deadline already exhausted")
    armed = False
    previous = None
    old_delay = None
    if (hasattr(signal, "setitimer") and hasattr(signal, "SIGALRM")
            and threading.current_thread() is threading.main_thread()):
        try:
            previous = signal.getsignal(signal.SIGALRM)
            old_delay = signal.getitimer(signal.ITIMER_REAL)

            def _fire(signum, frame):
                raise TimeoutError("screen hard deadline fired")

            signal.signal(signal.SIGALRM, _fire)
            signal.setitimer(signal.ITIMER_REAL, max(0.001, remaining))
            armed = True
        except (ValueError, OSError):
            armed = False
    try:
        yield
    finally:
        if armed:
            try:
                signal.setitimer(signal.ITIMER_REAL, 0)
                signal.signal(signal.SIGALRM, previous)
                if old_delay and old_delay[0] > 0:
                    signal.setitimer(signal.ITIMER_REAL, old_delay[0], old_delay[1])
            except (ValueError, OSError):
                pass


def _initial_status(run, *, phase="starting", old=None) -> dict:
    return {
        "complete": False,
        "phase": phase,
        "toy": bool(run.toy),
        "seed": int(run.seed),
        "device": str(run.device),
        "old": str(old) if old is not None else None,
        "started_wall": time.time(),
        "started_monotonic": _now(),
        "deadline": float(run.deadline),
        "warning": TOY_WARNING if run.toy else None,
    }


def _prepare_run_dir(run, *, exclusive: bool = False) -> None:
    out = Path(run.out)
    if out.exists():
        if exclusive:
            raise FileExistsError(f"output directory already exists: {out}")
        if not out.is_dir():
            raise FileExistsError(f"output path is not a directory: {out}")
        entries = list(out.iterdir())
        if entries:
            status_path = out / "status.json"
            if not status_path.exists():
                raise FileExistsError(
                    f"refusing to overwrite nonempty output directory: {out}"
                )
            try:
                status = json.loads(status_path.read_text())
            except Exception as error:
                raise FileExistsError(
                    f"refusing to overwrite output with invalid status: {out}"
                ) from error
            if status.get("complete") is True:
                raise FileExistsError(f"output run is already complete: {out}")
        return
    out.mkdir(parents=True, exist_ok=False)


class _ProgressAdapter:
    """Validated progress calls, atomic status/metrics persistence and ETA logs."""

    def __init__(self, user_progress, run, *, phase="train", deadline=None,
                 partial=None, reserve_seconds=0.0, device=None):
        self.user = user_progress
        self.run = run
        self.out = Path(run.out)
        self.phase = phase
        self.deadline = float(run.deadline if deadline is None else deadline)
        self.partial = partial if partial is not None else {}
        self.reserve_seconds = float(reserve_seconds)
        self.device = device if device is not None else getattr(run, "device", "cpu")
        self.last_done = {}
        self.stage_start = {}
        self.stage_rate = {}
        self.last_print = 0.0
        self.last_stage = None
        self.calls = 0

    def check_deadline(self, what="progress"):
        return _check_deadline(self.deadline, what)

    def _write(self, stage, done, total, metrics, now):
        remaining = max(0, int(total) - int(done))
        elapsed = max(0.0, now - self.stage_start.get(stage, now))
        rate = self.stage_rate.get(stage, 0.0)
        if elapsed > 0 and self.stage_start.get(stage) is not None:
            # Smoothly observed rate for the current stage from its beginning.
            rate = float(done) / elapsed if elapsed > 0 else rate
            self.stage_rate[stage] = rate
        stage_remaining_sec = (remaining / rate) if rate > 0 else None
        overall_eta = (stage_remaining_sec + self.reserve_seconds
                       if stage_remaining_sec is not None else None)
        status = {}
        status_path = self.out / "status.json"
        if status_path.exists():
            try:
                status = json.loads(status_path.read_text())
            except Exception:
                status = {}
        if not status:
            status = _initial_status(self.run, phase=self.phase)
        status.update({
            "complete": False,
            "phase": self.phase,
            "stage": stage,
            "progress": {
                "stage": stage,
                "done": int(done),
                "total": int(total),
                "fraction": (float(done) / float(total)) if total else 1.0,
                "observed_units_per_second": rate,
                "remaining_units": remaining,
                "stage_eta_seconds": stage_remaining_sec,
                "overall_eta_seconds": overall_eta,
                "reserve_seconds": self.reserve_seconds,
            },
            "progress_metrics": metrics,
            "toy": bool(self.run.toy),
            "updated_monotonic": now,
        })
        if self.run.toy:
            status["warning"] = TOY_WARNING
        _atomic_write_json(status_path, status)
        partial = dict(self.partial)
        partial.update({
            "complete": False,
            "phase": self.phase,
            "toy": bool(self.run.toy),
            "progress": status["progress"],
            "progress_metrics": metrics,
        })
        if self.run.toy:
            partial["warning"] = TOY_WARNING
        _atomic_write_json(self.out / "metrics.json", partial)

        keep_rate = status["progress"]["observed_units_per_second"]
        rem_text = str(stage_remaining_sec if stage_remaining_sec is not None else "unknown")
        overall_text = str(overall_eta if overall_eta is not None else "unknown")
        assumptions = (f"stage rate from {done}/{total} units over "
                       f"{elapsed:.2f}s; linear projection; remaining reward/eval "
                       f"reserve={self.reserve_seconds:.1f}s; overall ETA includes "
                       f"the reserve and excludes future stages not yet sized")
        print(f"{self.phase} stage={stage} done={done} total={total} "
              f"observed={keep_rate:.3f} units/s remaining={remaining} "
              f"stage_ETA={rem_text}s overall_ETA={overall_text}s "
              f"assumptions=({assumptions})", flush=True)

    def __call__(self, stage, done, total, metrics=None):
        now = self.check_deadline("progress update")
        if isinstance(done, bool) or isinstance(total, bool):
            raise TypeError("progress units must be integers, not bools")
        if not isinstance(done, int) or not isinstance(total, int):
            if float(done) != int(done) or float(total) != int(total):
                raise TypeError("progress units must be integers")
            done, total = int(done), int(total)
        if done < 0 or total < 0 or total < done:
            raise ValueError(f"progress units out of range: {done}/{total}")
        last = self.last_done.get(stage)
        if last is not None and done < last:
            raise ValueError(f"nonmonotonic progress for {stage}: {done} < {last}")
        self.last_done[stage] = done
        if stage not in self.stage_start:
            self.stage_start[stage] = now
        clean = _jsonable(metrics or {}, path=f"progress.{stage}")
        if not isinstance(clean, dict):
            raise TypeError("progress metrics must be a dict")
        self.user(stage, done, total, clean)
        self._write(stage, done, total, clean, now)
        self.calls += 1
        self.last_print = now
        self.last_stage = stage
        return clean

    def update_partial(self, **changes):
        self.partial.update(changes)


def _stage_progress(adapter, stage, done, total, metrics=None, *,
                    force=False, min_interval=12.0):
    now = _now()
    last = getattr(adapter, "_last_call_time", {}).get(stage)
    if (force or last is None or done >= total or now - last >= min_interval):
        # The adapter writes atomically; throttling is done by the caller's
        # progress cadence, which is <= 30 seconds.
        adapter(stage, int(done), int(total), metrics or {})
        if not hasattr(adapter, "_last_call_time"):
            adapter._last_call_time = {}
        adapter._last_call_time[stage] = now


# ---------------------------------------------------------------------------
# Model construction and feature contracts


def _tron_module():
    return importlib.import_module("tron3.model")


def _mind_model_module():
    return importlib.import_module("mind.model")


def _switches():
    return tuple(_tron_module().SWITCHES)


def _assert_all_on(cfg, *, where="config"):
    switches = _switches()
    disabled = [name for name in switches if not bool(getattr(cfg, name, False))]
    if disabled:
        raise ValueError(f"{where}: all seven switches must be on; disabled: "
                         + ", ".join(disabled))


def _cfg_dict(model) -> dict:
    cfg = model.cfg
    if hasattr(cfg, "__dataclass_fields__"):
        from dataclasses import asdict
        return asdict(cfg)
    return dict(vars(cfg))


def _device_of(model) -> torch.device:
    for parameter in model.parameters():
        return parameter.device
    for buffer in model.buffers():
        return buffer.device
    return torch.device("cpu")


def _make_tron(vocab, *, width, layers, context, device, seed,
               switches=None, extra_settings=None):
    tm = _tron_module()
    kwargs = dict(vocab=int(vocab), width=int(width), layers=int(layers),
                  context=int(context))
    if switches:
        kwargs.update(switches)
    if extra_settings:
        kwargs.update(extra_settings)
    torch.manual_seed(int(seed))
    cfg = tm.Settings(**kwargs)
    _assert_all_on(cfg, where="Settings") if not switches else None
    model = tm.Tron3(cfg)
    return model.to(device)


def _control_config(vocab, *, width, layers, context, inner=None):
    mm = _mind_model_module()
    kwargs = dict(vocab=int(vocab), width=int(width), layers=int(layers),
                  context=int(context))
    if inner is not None:
        kwargs["inner"] = int(inner)
    return mm.Config(**kwargs)


def _make_control(vocab, *, width, layers, context, inner=None, device, seed):
    mm = _mind_model_module()
    torch.manual_seed(int(seed))
    model = mm.Transformer(_control_config(
        vocab, width=width, layers=layers, context=context, inner=inner))
    return model.to(device)


def _control_flops_for_inner(vocab, width, layers, context, inner):
    d, L, V, C = int(width), int(layers), int(vocab), int(context)
    macs = d * V + d * d + L * (4 * d * d + 2 * d * int(inner) + (C + 1) * d)
    return 6 * macs


def _nearest_control_inner(target_flops, vocab, width, layers, context):
    """Search nonnegative multiples of 8 for the nearest control FLOPs."""
    base = _control_flops_for_inner(vocab, width, layers, context, 0)
    slope = 6 * int(layers) * 2 * int(width)
    approx = (int(target_flops) - base) / float(slope)
    centre = int(round(approx / 8.0)) * 8
    candidates = sorted({max(8, centre + 8 * k) for k in range(-6, 7)})
    search = []
    for inner in candidates:
        value = _control_flops_for_inner(vocab, width, layers, context, inner)
        search.append({
            "inner": int(inner),
            "flops_per_token": int(value),
            "residual_vs_tron": int(value - int(target_flops)),
            "parameters": None,
        })
    best_row = min(search, key=lambda row: (abs(row["residual_vs_tron"]),
                                             row["flops_per_token"], row["inner"]))
    return int(best_row["inner"]), int(best_row["flops_per_token"]), search


# ---------------------------------------------------------------------------
# Additive fast-tail intervention


def _additive_hook(module, args, kwargs, output):
    """Replace Delta's Read with an additive (non-corrective) fast update.

    F' = 0.9999 F + rate * write outer normalize(value), with the same prior
    read (pre-update) as the corrective Delta mechanism.
    """
    features = args[0] if args else kwargs.get("features", kwargs.get("f"))
    state = args[1] if len(args) > 1 else kwargs.get("state")
    if features is None:
        raise ValueError("additive hook needs features as first input")
    if state is None or not isinstance(state, dict):
        initial_state = {}
    else:
        initial_state = state
    address = features.address.float()
    write = features.write.float()
    rate = features.rate.float()
    value = features.value.float()
    t, b, k = address.shape
    vdim = value.shape[-1]
    if "fast" in initial_state and initial_state["fast"] is not None:
        initial = initial_state["fast"].to(dtype=torch.float32)
    else:
        initial = value.new_zeros((b, k, vdim), dtype=torch.float32)
    from mind.model import advance, previous

    normalized = F.normalize(value, dim=-1, eps=1e-6)
    gain = (rate.clamp(0.0, 1.0) * write).unsqueeze(-1)
    add = gain * normalized.unsqueeze(-2)
    keep = torch.full_like(add, 0.9999)
    history = advance(keep, add, initial)
    prior = previous(initial, history)
    read_value = (address.unsqueeze(-1) * prior).sum(-2)
    tail_fast = history[-1].detach().clone()
    tail = dict(getattr(output, "tail", {}) or {})
    tail["fast"] = tail_fast
    stats = dict(getattr(output, "stats", {}) or {})
    stats["delta_mass"] = gain.sum().detach()
    before = torch.cat((initial[None], history[:-1]), 0)
    stats["delta_change"] = (history - before).abs().sum().detach()
    if hasattr(output, "_replace"):
        return output._replace(value=read_value, tail=tail, stats=stats)
    from tron3.interfaces import Read
    return Read(value=read_value, tail=tail, stats=stats,
                bank=getattr(output, "bank", None))


@contextlib.contextmanager
def _additive_delta(model):
    columns = getattr(model, "columns", None)
    delta = getattr(columns, "delta", None)
    if delta is None:
        raise RuntimeError("additive arm requires integrated columns.delta")
    handle = delta.register_forward_hook(_additive_hook, with_kwargs=True)
    try:
        yield delta
    finally:
        handle.remove()


# ---------------------------------------------------------------------------
# Task helpers


def _cases(task, length, batch, seed):
    # Lazy partner boundary: mocks can replace bench3.tasks.cases.
    tasks = importlib.import_module("bench3.tasks")
    result = tasks.cases(task, length, batch, seed)
    x, y = result
    if not torch.is_tensor(x) or not torch.is_tensor(y):
        raise TypeError("tasks.cases must return two tensors")
    if x.shape != (length, batch) or y.shape != (length, batch):
        raise ValueError(f"tasks.cases returned wrong shape for {task}: "
                         f"{tuple(x.shape)}/{tuple(y.shape)}")
    return x.long().cpu(), y.long().cpu()


def _mix_tasks_batch(length, batch, seed, order=None):
    order = tuple(order or ("revision", "latch", "noisy_latch", "recall", "untouched"))
    if batch <= 0 or length <= 0:
        raise ValueError("batch and length must be positive")
    # Assign lanes to tasks, cycling through all task families.  For small
    # toy batches this still includes revision as the first task family.
    counts = [0] * len(order)
    for lane in range(batch):
        counts[lane % len(order)] += 1
    xs, ys = [], []
    for index, (task, count) in enumerate(zip(order, counts)):
        if count <= 0:
            continue
        x, y = _cases(task, length, count, seed + index * 1009)
        xs.append(x)
        ys.append(y)
    x = torch.cat(xs, dim=1)
    y = torch.cat(ys, dim=1)
    if x.shape != (length, batch):
        raise RuntimeError("mixed batch has wrong shape")
    return x, y


def _eval_logits(model, x, context):
    """Return causal logits [T,B,V] for a Tron or reindexed Transformer."""
    blocks = getattr(model, "blocks", None)
    is_transformer = blocks is not None and hasattr(model, "position")
    if not is_transformer:
        state = None
        parts = []
        chunk = max(1, min(int(getattr(model.cfg, "context", x.shape[0])),
                           int(x.shape[0])))
        for part in x.split(chunk, dim=0):
            out, state = model(part, state)
            parts.append(out.float())
        return torch.cat(parts, dim=0)
    context = int(getattr(model.cfg, "context", context))
    t = x.shape[0]
    if t <= context:
        out, _ = model(x)
        return out.float()
    first, _ = model(x[:context])
    out = [first.float()]
    width = max(1, min(16, t - context))
    for start in range(context, t, width):
        stop = min(t, start + width)
        times = list(range(start, stop))
        windows = torch.stack([x[t_ - context + 1:t_ + 1] for t_ in times], dim=1)
        # [context, W*B] treats every window as an independent lane.
        flat = windows.reshape(context, -1)
        logits, _ = model(flat)
        last = logits[-1].float().reshape(len(times), x.shape[1], -1)
        out.append(last)
    return torch.cat(out, dim=0)


def _old_value_fields(task, x, y, pred):
    """Compute stale/old-value and wrong-update errors when derivable."""
    result = {"old_value_error": None, "wrong_update_error": None}
    if task not in ("revision", "untouched") or x.shape[0] < 15:
        return result
    try:
        keys = x[:8:2]       # [4,B]
        values = x[1:8:2]    # [4,B]
        query = x[-1]        # [B]
        matches = keys == query.unsqueeze(0)
        any_match = matches.any(dim=0)
        idx = matches.float().argmax(dim=0)
        query_old = values.gather(0, idx.unsqueeze(0)).squeeze(0)
        if task == "revision":
            stale = (pred == query_old) & any_match
            result["old_value_error"] = float(stale.float().mean().item())
        else:
            # The untouched query keeps its old value; a model that applies
            # the unrelated revision to the query is wrong.
            revised_key = x[12]
            revised_new = x[13]
            matches_other = keys == revised_key.unsqueeze(0)
            idx_other = matches_other.float().argmax(dim=0)
            other_old = values.gather(0, idx_other.unsqueeze(0)).squeeze(0)
            wrong = ((pred != y[-1]) &
                     ((pred == revised_new) |
                      ((pred == other_old) & (revised_key != query))))
            result["wrong_update_error"] = float(wrong.float().mean().item())
            result["old_value_error"] = float((pred == query_old).float().mean().item())
    except Exception:
        pass
    return result


@torch.inference_mode()
def _evaluate_task(model, device, task, length, batch, seed):
    x_cpu, y_cpu = _cases(task, length, batch, seed)
    x = x_cpu.to(device)
    y = y_cpu.to(device)
    logits = _eval_logits(model, x, int(getattr(model.cfg, "context", length)))
    if not torch.isfinite(logits).all():
        raise FloatingPointError(f"nonfinite logits in screen eval {task}/{length}")
    valid = y != -100
    count = int(valid.sum().item())
    if count:
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1),
                               ignore_index=-100, reduction="sum").item() / count
        if not math.isfinite(loss):
            raise FloatingPointError(f"nonfinite CE in screen eval {task}/{length}")
    else:
        loss = 0.0
    final_pred = logits[-1].argmax(-1)
    accuracy = float((final_pred == y[-1]).float().mean().item())
    old_fields = _old_value_fields(task, x_cpu, y_cpu, final_pred.detach().cpu())
    out = {"accuracy": accuracy, "loss": float(loss), "n": int(batch)}
    out.update(old_fields)
    return out


# ---------------------------------------------------------------------------
# Cheap screen


def _screen_plan(common_budget, per_token, length, batch, cap):
    """Return token/update plan matching a common compute budget by F."""
    target_tokens = nearest_div(int(common_budget), int(per_token))
    update_tokens = int(length) * int(batch)
    full, rem = divmod(int(target_tokens), update_tokens)
    lanes = rem // int(length)
    steps = full + (1 if lanes > 0 else 0)
    final_lanes = lanes if lanes > 0 else int(batch)
    if steps == 0:
        # Too small a budget for a full lane; keep a one-lane intervention and
        # record the resulting residual honestly.
        steps, final_lanes = 1, 1
    if steps > cap:
        raise RuntimeError(f"screen plan exceeds cap: {steps}>{cap}")
    actual_tokens = (full * update_tokens + lanes * int(length)) if full or lanes else int(length)
    if steps == 1 and full == 0 and lanes == 0:
        actual_tokens = int(length)
    actual_flops = actual_tokens * int(per_token)
    residual = actual_flops - int(common_budget)
    lane_cost = int(length) * int(per_token)
    return {
        "target_tokens": int(target_tokens),
        "steps": int(steps),
        "last_batch_lanes": int(final_lanes),
        "actual_tokens": int(actual_tokens),
        "actual_flops": int(actual_flops),
        "residual_flops": int(residual),
        "residual_lanes": residual / float(lane_cost),
        "residual_within_one_lane": bool(abs(residual) <= lane_cost),
        "lane_cost_flops": int(lane_cost),
        "matched_examples": int(actual_tokens // int(length)),
    }


def _screen_update(model, opt, x, y, device):
    opt.zero_grad(set_to_none=True)
    with _autocast(device):
        result = model(x)
        logits = result[0] if isinstance(result, (tuple, list)) else result
        logits = logits.float()
        valid = y != -100
        count = int(valid.sum().item())
        if count <= 0:
            return 0.0, False
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                               y.reshape(-1), ignore_index=-100)
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite screen loss")
        loss.backward()
    opt.step()
    return float(loss.detach().item()), True


def screen(run, progress):
    """Cheap retrained ablation screen on a fresh 64x2 model."""
    start = _now()
    screen_deadline = min(float(run.deadline), start + SCREEN_LIMIT_SECONDS)
    _prepare_run_dir(run)
    _check_deadline(screen_deadline, "screen start")
    device = str(run.device)
    if run.toy and torch.device(device).type != "cpu":
        # Toy screening is offline CPU only.
        device = "cpu"
    tm = _tron_module()
    switches = tuple(tm.SWITCHES)
    if tuple(switches) != STAGE_FLAGS:
        raise RuntimeError(f"SWITCHES changed unexpectedly: {switches}")
    vocab, width, layers, context = 32, 64, 2, 64
    batch = 2 if run.toy else 64
    length = 32 if run.toy else 64
    cap = 1 if run.toy else 600

    adapter = _ProgressAdapter(progress, run, phase="screen",
                               deadline=screen_deadline, partial={
                                   "toy": bool(run.toy),
                                   "phase": "screen",
                                   "screen_started": start,
                               }, device=device)
    if run.toy:
        adapter.update_partial(warning=TOY_WARNING)

    with _screen_deadline_timer(screen_deadline):
        # Costs are computed from freshly constructed controls/models.  The
        # all-on model determines the FLOP target for the additive arm and
        # transformer shape search.
        specs = [("all_on", {}, False)]
        for flag in switches:
            specs.append((f"{flag}_off", {flag: False}, False))
        specs.append(("additive", {}, True))

        arm_cfgs = {}
        arm_costs = {}
        for name, off, _ in specs:
            kwargs = dict(vocab=vocab, width=width, layers=layers, context=context)
            kwargs.update(off)
            cfg = tm.Settings(**kwargs)
            if name == "all_on" or name == "additive":
                _assert_all_on(cfg, where="screen all-on config")
            arm_cfgs[name] = cfg
            # Compute the ledger cost without keeping a model yet; the target
            # configuration is deterministically constructed below as well.
            torch.manual_seed(run.seed)
            probe_model = tm.Tron3(cfg)
            arm_costs[name] = int(ledger.cost(probe_model))
            del probe_model
        target_flops = arm_costs["all_on"]
        inner, inner_flops, search = _nearest_control_inner(
            target_flops, vocab, width, layers, context)
        control_cfg = _control_config(vocab, width=width, layers=layers,
                                      context=context, inner=inner)
        torch.manual_seed(run.seed)
        mm = _mind_model_module()
        probe_control = mm.Transformer(control_cfg)
        control_cost = int(ledger.cost(probe_control))
        control_params = int(sum(p.numel() for p in probe_control.parameters()))
        del probe_control
        arm_costs["transformer"] = control_cost
        for row in search:
            if row["inner"] == inner:
                row["parameters"] = control_params
        sizes = {
            "width": width, "layers": layers, "context": context, "vocab": vocab,
            "inner": inner, "parameters": control_params,
            "flops_per_token": control_cost,
            "residual_vs_tron_flops": int(control_cost - target_flops),
            "search_step": 8,
            "search": search,
        }

        # Construct one fresh model per arm.  The additive arm gets a
        # temporary hook on columns.delta for both training and evaluation.
        models = {}
        for name, off, additive in specs:
            torch.manual_seed(run.seed)
            model = tm.Tron3(arm_cfgs[name]).to(device)
            models[name] = model
        torch.manual_seed(run.seed)
        models["transformer"] = mm.Transformer(control_cfg).to(device)

        # Common compute budget selection: timed warmup before choosing up to
        # 600 updates per arm in non-toy mode.  Toy is fixed at one update.
        warmup = {}
        f_min = min(arm_costs.values())
        update_tokens = length * batch
        sample_rate_summary = {}
        if run.toy:
            common_budget = update_tokens * f_min
            updates_selected = 1
            plans = {}
            for name, cost in arm_costs.items():
                actual_tokens = update_tokens
                residual = actual_tokens * cost - common_budget
                lane_cost = length * cost
                plans[name] = {
                    "target_tokens": nearest_div(common_budget, cost),
                    "steps": 1,
                    "last_batch_lanes": batch,
                    "actual_tokens": actual_tokens,
                    "actual_flops": actual_tokens * cost,
                    "residual_flops": int(residual),
                    "residual_lanes": residual / float(lane_cost),
                    "residual_within_one_lane": bool(abs(residual) <= lane_cost),
                    "lane_cost_flops": int(lane_cost),
                    "matched_examples": int(actual_tokens // length),
                }
        else:
            warm_x, warm_y = _mix_tasks_batch(length, batch, run.seed + 777)
            warm_x = warm_x.to(device)
            warm_y = warm_y.to(device)
            rates = {}
            for name in (*[s[0] for s in specs], "transformer"):
                model = models[name]
                model.train()
                temp_opt = torch.optim.AdamW(
                    model.parameters(), lr=.003,
                    fused=(torch.device(device).type == "cuda"))
                initial = {k: v.detach().clone() for k, v in model.state_dict().items()}
                _synchronize(device)
                t0 = _now()
                if name == "additive":
                    with _additive_delta(model):
                        loss, stepped = _screen_update(model, temp_opt, warm_x, warm_y,
                                                       device)
                else:
                    loss, stepped = _screen_update(model, temp_opt, warm_x, warm_y,
                                                   device)
                _synchronize(device)
                update_seconds = max(1e-9, _now() - t0)
                model.load_state_dict(initial)
                model.train()
                # A forward-only timed pass estimates evaluation sample rate.
                t1 = _now()
                with torch.inference_mode():
                    if name == "additive":
                        with _additive_delta(model):
                            _ = model(warm_x)
                    else:
                        _ = model(warm_x)
                _synchronize(device)
                forward_seconds = max(1e-9, _now() - t1)
                rate = float(update_tokens) / forward_seconds
                rates[name] = rate
                warmup[name] = {
                    "update_seconds": update_seconds,
                    "forward_seconds": forward_seconds,
                    "tokens": int(update_tokens),
                    "loss": float(loss),
                    "stepped": bool(stepped),
                    "sample_rate_tokens_per_second": rate,
                }
                sample_rate_summary[name] = rate
                _check_deadline(screen_deadline, "screen warmup")
            eval_batch = 64
            eval_tokens_per_arm = (len(SCREEN_TASKS) * eval_batch
                                   * sum(SCREEN_LENGTHS))
            rates_positive = [r for r in rates.values() if r > 0]
            if not rates_positive:
                raise RuntimeError("no measured forward sample rate")
            slow_rate = min(rates_positive)
            estimated_eval = (len(arm_costs) * eval_tokens_per_arm
                              / slow_rate) * 1.20 + 30.0
            available = screen_deadline - _now()
            margin = max(5.0, 0.05 * available)
            budget_for_train = available - estimated_eval - margin
            if budget_for_train <= 0:
                raise TimeoutError(
                    "infeasible screen time: no time for training after reserving "
                    f"evaluation ({estimated_eval:.1f}s of {available:.1f}s)")

            def steps_for(name, n):
                b = n * update_tokens * f_min
                return _screen_plan(b, arm_costs[name], length, batch, cap)["steps"]

            def estimated_train(n):
                total = 0.0
                for name in (*[s[0] for s in specs], "transformer"):
                    steps = steps_for(name, n)
                    total += warmup[name]["update_seconds"] * steps
                return total

            if estimated_train(1) > budget_for_train:
                raise TimeoutError(
                    "infeasible screen time: even one matched update per arm does "
                    f"not fit (need {estimated_train(1):.1f}s of "
                    f"{budget_for_train:.1f}s after eval reserve)")
            lo, hi = 1, cap
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if estimated_train(mid) <= budget_for_train:
                    lo = mid
                else:
                    hi = mid - 1
            updates_selected = int(lo)
            common_budget = updates_selected * update_tokens * f_min
            plans = {}
            for name, cost in arm_costs.items():
                plan = _screen_plan(common_budget, cost, length, batch, cap)
                if not plan["residual_within_one_lane"]:
                    raise RuntimeError(
                        f"screen residual exceeds one lane for {name}: {plan}")
                plans[name] = plan
            adapter.reserve_seconds = float(estimated_eval)

        # Evaluation cases are generated once and shared identically by every
        # arm, including held-out seeds distinct from training streams.
        eval_batch = 2 if run.toy else 64
        eval_cases = {}
        for task in SCREEN_TASKS:
            for eval_length in SCREEN_LENGTHS:
                seed = run.seed + 10000 + SCREEN_TASKS.index(task) * 97
                eval_cases[(task, eval_length)] = (seed, eval_batch)
        total_train_units = int(sum(plan["steps"] for plan in plans.values()))
        done_train = 0
        arm_results = {}
        try:
            # Attach additive hook for the full training+evaluation lifetime.
            hook_cm = None
            if True:
                # Use an explicit context stack for cleanup on every error.
                with contextlib.ExitStack() as stack:
                    stack.enter_context(_additive_delta(models["additive"]))
                    for name in (*[s[0] for s in specs], "transformer"):
                        plan = plans[name]
                        model = models[name]
                        cost = arm_costs[name]
                        opt = torch.optim.AdamW(
                            model.parameters(), lr=.003,
                            fused=(torch.device(device).type == "cuda"))
                        model.train()
                        arm_start = _now()
                        step_losses = []
                        for step in range(plan["steps"]):
                            _check_deadline(screen_deadline, f"screen {name} train")
                            lanes = (plan["last_batch_lanes"]
                                     if step == plan["steps"] - 1 else batch)
                            seed = run.seed + 1000 + step * 17
                            x, y = _mix_tasks_batch(length, lanes, seed)
                            x = x.to(device)
                            y = y.to(device)
                            loss, stepped = _screen_update(model, opt, x, y, device)
                            step_losses.append(loss)
                            done_train += 1
                            # Screen edits are confined to the screen run.
                            _synchronize(device)
                            _stage_progress(
                                adapter, "screen_train", done_train,
                                total_train_units,
                                {"arm": name, "step": step + 1,
                                 "steps": plan["steps"], "tokens": plan["actual_tokens"],
                                 "loss": loss if math.isfinite(loss) else 0.0,
                                 "learning_rate": .003},
                                force=run.toy or step == plan["steps"] - 1
                                or step == 0)
                        model.eval()
                        wall = max(0.0, _now() - arm_start)
                        if not math.isfinite(wall):
                            raise FloatingPointError("nonfinite screen wall time")
                        train_stats = {
                            **plan,
                            "wall_seconds": float(wall),
                            "last_loss": float(step_losses[-1]) if step_losses else 0.0,
                            "losses": [float(v) for v in step_losses],
                            "optimizer": "AdamW",
                            "learning_rate": .003,
                            "batch": int(batch),
                            "length": int(length),
                            "seed": int(run.seed),
                            "toy_fixed_update": bool(run.toy),
                        }
                        arm_results[name] = {
                            "name": name,
                            "cost": {
                                "parameters": int(sum(p.numel() for p in model.parameters())),
                                "flops_per_token": int(cost),
                            },
                            "train": train_stats,
                            "evaluation": {},
                        }
                        if name == "additive":
                            arm_results[name]["additive_rule"] = (
                                "F'=0.9999F+rate*write outer normalize(value); "
                                "same prior read, no correction")
                        if name != "transformer":
                            arm_results[name]["switches"] = {
                                flag: bool(getattr(arm_cfgs[name], flag))
                                for flag in switches
                            }

                    # Evaluation: all five tasks at 64/256/1024 for every arm.
                    total_eval_units = (len(arm_results) * len(SCREEN_TASKS)
                                        * len(SCREEN_LENGTHS))
                    done_eval = 0
                    for name in arm_results:
                        model = models[name]
                        model.eval()
                        if name == "transformer":
                            arm_results[name]["transformer_sizes"] = sizes
                            arm_results[name]["inner"] = inner
                        for task in SCREEN_TASKS:
                            task_results = {}
                            for eval_length in SCREEN_LENGTHS:
                                _check_deadline(screen_deadline,
                                                f"screen eval {name}/{task}")
                                seed = (run.seed + 10000
                                        + SCREEN_TASKS.index(task) * 97)
                                result = _evaluate_task(
                                    model, device, task, eval_length, eval_batch, seed)
                                task_results[str(eval_length)] = result
                                done_eval += 1
                                _stage_progress(
                                    adapter, "screen_eval", done_eval,
                                    total_eval_units,
                                    {"arm": name, "task": task,
                                     "length": eval_length,
                                     "accuracy": result["accuracy"],
                                     "loss": result["loss"]},
                                    force=True)
                            arm_results[name]["evaluation"][task] = task_results
                        vals = [result["accuracy"]
                                for task in arm_results[name]["evaluation"].values()
                                for result in task.values()]
                        arm_results[name]["mean_final_accuracy"] = (
                            float(sum(vals) / len(vals)) if vals else 0.0)
        except BaseException:
            # Ensure the temporary hook is gone even if evaluation failed.
            raise

        # Verify no additive hooks remain on any model.
        hooks_remaining = {}
        for name, model in models.items():
            cols = getattr(model, "columns", None)
            delta = getattr(cols, "delta", None) if cols is not None else None
            if delta is not None and hasattr(delta, "_forward_hooks"):
                n_hooks = len(delta._forward_hooks)
                if n_hooks:
                    hooks_remaining[name] = n_hooks
        if hooks_remaining:
            raise RuntimeError(f"additive hook not removed: {hooks_remaining}")

        result = {
            "kind": "screen",
            "toy": bool(run.toy),
            "warning": TOY_WARNING if run.toy else None,
            "seed": int(run.seed),
            "device": device,
            "config": {
                "vocab": vocab, "width": width, "layers": layers,
                "context": context, "batch": batch, "length": length,
            },
            "switches": list(switches),
            "common_compute_budget_flops": int(common_budget),
            "updates_selected": int(updates_selected),
            "updates_cap": int(cap),
            "batch": int(batch),
            "length": int(length),
            "plans": plans,
            "warmup": warmup,
            "sample_rate": {
                "per_arm_tokens_per_second": sample_rate_summary,
                "estimated_eval_seconds": (float(adapter.reserve_seconds)
                                           if not run.toy else None),
            },
            "transformer_search": {
                "target_flops": int(target_flops),
                "inner": int(inner),
                "flops_per_token": int(inner_flops),
                "sizes": sizes,
            },
            "arms": arm_results,
            "notes": (
                "Toy screen: one update, batch 2, length 32 on CPU; smoke only, "
                "not a performance claim."
                if run.toy else
                "Retrained fresh 64x2 screen; additive arm uses a temporary "
                "forward hook replacing Read.value and fast tail. No screen "
                "weights, edits or winner selection enter full training."
            ),
            "elapsed_seconds": float(max(0.0, _now() - start)),
        }
        _check_deadline(screen_deadline, "screen finish")
        _atomic_write_json(Path(run.out) / "screen.json", result)
        return _jsonable(result, path="screen")


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Training primitives


def _learning_rate(stage, step, stage_tokens, target_tokens):
    if stage not in ("web", "chat"):
        raise ValueError(f"unknown training stage: {stage}")
    if step < 0 or target_tokens <= 0 or not 0 <= stage_tokens <= target_tokens:
        raise ValueError("invalid learning-rate schedule position")
    base = 0.0006 if stage == "web" else 0.00015
    fraction = stage_tokens / target_tokens
    return base * min(1.0, (step + 1) / 100) * (
        0.6 + 0.4 * math.cos(math.pi * fraction))


def _optimizer(model, device):
    return torch.optim.AdamW(model.parameters(), betas=(0.9, 0.95),
                             weight_decay=0.05,
                             fused=torch.device(device).type == "cuda")


def _check_stage_activity(stats):
    missing = [key for key in REQUIRED_STATS if key not in stats]
    if missing:
        raise ValueError("missing stage activity: " + ", ".join(missing))
    inactive = [key for key in REQUIRED_STATS
                if not math.isfinite(float(stats[key])) or float(stats[key]) <= 0]
    if inactive:
        raise ValueError("inactive or nonfinite stage activity: " + ", ".join(inactive))


def _train_update(model, optimizer, segments, device, learning_rate, *, tron=True):
    """Train independent stream segments as one token-weighted update.

    Count labels before forwarding so even a segment containing only masked
    targets contributes its auxiliary losses without producing a NaN CE.
    An entirely masked group must be combined with another batch by the caller.
    """
    segments = list(segments)
    if not segments:
        raise ValueError("empty training update")
    tokens = sum(x.numel() for x, _ in segments)
    targets = sum(int((y != -100).sum()) for _, y in segments)
    if tokens <= 0 or targets <= 0:
        raise ValueError("training update has no valid targets")
    for x, y in segments:
        if x.shape != y.shape or x.ndim != 2 or x.numel() == 0:
            raise ValueError("training segments must be nonempty [T,B] pairs")
    for group in optimizer.param_groups:
        group["lr"] = float(learning_rate)
    optimizer.zero_grad(set_to_none=True)
    totals = {}
    loss_sum = torch.zeros((), device=device)
    for inputs, labels in segments:
        x = inputs.to(device=device, dtype=torch.long)
        y = labels.to(device=device, dtype=torch.long)
        with _autocast(device):
            logits, _ = model(x)
            ce = F.cross_entropy(logits.float().flatten(0, 1), y.flatten(),
                                 ignore_index=-100, reduction="sum")
            loss = ce / targets
            if tron:
                if not hasattr(model, "cost") or not hasattr(model, "forecast_loss"):
                    raise ValueError("integrated model is missing auxiliary losses")
                loss = loss + (x.numel() / tokens) * (
                    0.001 * model.cost.float() + 0.01 * model.forecast_loss.float())
                stats = getattr(model, "stats", None)
                if not isinstance(stats, dict) or any(k not in stats for k in REQUIRED_STATS):
                    raise ValueError("integrated model is missing required activity statistics")
                for key in REQUIRED_STATS:
                    value = stats[key].detach()
                    totals[key] = totals.get(key, torch.zeros_like(value)) + value
        loss_sum = loss_sum + loss.detach()
        loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    if not bool(torch.isfinite(loss_sum)) or not bool(norm > 0):
        raise FloatingPointError("nonfinite loss or inactive gradients")
    if any(not bool(torch.isfinite(value)) for value in totals.values()):
        raise FloatingPointError("nonfinite activity statistic")
    optimizer.step()
    return {"tokens": int(tokens), "targets": int(targets),
            "loss": float(loss_sum), "gradient_norm": float(norm),
            "stats": {k: float(v) for k, v in totals.items()}}


# ---------------------------------------------------------------------------
# Old control inputs and stream preflight


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _hash_docs(docs) -> str:
    digest = hashlib.sha256()
    for doc in docs:
        raw = doc if isinstance(doc, (bytes, bytearray)) else str(doc).encode()
        raw = bytes(raw)
        digest.update(len(raw).to_bytes(8, "big"))
        digest.update(raw)
    return digest.hexdigest()


def _hash_replies(held_chat) -> str:
    digest = hashlib.sha256()
    for prompt, reply, size in held_chat:
        for part in (prompt, reply):
            arr = [int(v) for v in part]
            digest.update(len(arr).to_bytes(8, "big"))
            for value in arr:
                digest.update(int(value).to_bytes(8, "big", signed=True))
        digest.update(int(size).to_bytes(8, "big", signed=False))
    return digest.hexdigest()


def _hash_int_seq(seq) -> str:
    digest = hashlib.sha256()
    arr = [int(v) for v in seq]
    digest.update(len(arr).to_bytes(8, "big"))
    for value in arr:
        digest.update(int(value).to_bytes(8, "big", signed=True))
    return digest.hexdigest()


def _as_exact_int(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if isinstance(value, int):
        return value
    if not math.isfinite(value):
        raise ValueError(f"{name} is not finite: {value!r}")
    rounded = int(round(float(value)))
    if abs(float(value) - rounded) > 1e-6:
        raise ValueError(f"{name} is not an exact integer: {value!r}")
    return rounded


def _validate_old(old, run):
    old = Path(old)
    metrics_path = old / "metrics_eqflops.json"
    web_path = old / "transformer-web-eqflops.pt"
    final_path = old / "transformer-eqflops.pt"
    for path in (metrics_path, web_path, final_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing old control artifact: {path}")
    try:
        metrics = json.loads(metrics_path.read_text())
    except Exception as error:
        raise ValueError(f"Malformed old metrics JSON: {metrics_path}") from error
    if not isinstance(metrics, dict):
        raise ValueError("old metrics must be a JSON object")
    required_true = ("complete", "budget_matched")
    for key in required_true:
        if metrics.get(key) is not True:
            raise ValueError(f"old control metrics require {key}=true")
    if metrics.get("flops_method") != ledger.FLOPS_METHOD:
        raise ValueError("old control flops_method does not match the required "
                         "matmul estimate method")
    if int(metrics.get("seed", -1)) != int(run.seed) or int(run.seed) != 11:
        raise ValueError(f"old control seed mismatch: metrics={metrics.get('seed')!r}, "
                         f"run={run.seed!r}; expected 11")
    if int(metrics.get("batch", -1)) != 8:
        raise ValueError(f"old control batch mismatch: {metrics.get('batch')!r}, expected 8")
    if metrics.get("toy") is True:
        raise ValueError("old control metrics are from a toy run")

    # Lazy imports so tests can replace mind.chat.load and mind.model.Transformer.
    chat_mod = importlib.import_module("mind.chat")
    mind_model = importlib.import_module("mind.model")
    try:
        final_model, final_codec = chat_mod.load(final_path, run.device)
    except Exception as error:
        raise ValueError(f"Failed to load old final control: {final_path}") from error
    try:
        web_model, web_codec = chat_mod.load(web_path, run.device)
    except Exception as error:
        raise ValueError(f"Failed to load old web control: {web_path}") from error
    if not isinstance(final_model, mind_model.Transformer):
        raise ValueError("old final checkpoint is not a Transformer control")
    if not isinstance(web_model, mind_model.Transformer):
        raise ValueError("old web checkpoint is not a Transformer control")
    if not (getattr(final_codec, "spec", None) == getattr(web_codec, "spec", None)):
        raise ValueError("old checkpoints use different tokenizer specs")
    final_cfg = _cfg_dict(final_model)
    web_cfg = _cfg_dict(web_model)
    recorded_cfg = metrics.get("config")
    if not isinstance(recorded_cfg, dict):
        raise ValueError("old metrics config must be a dict")
    if final_cfg != recorded_cfg:
        raise ValueError("old final checkpoint config differs from metrics config")
    if web_cfg != recorded_cfg:
        raise ValueError("old web checkpoint config differs from metrics config")
    if final_cfg != web_cfg:
        raise ValueError("old web and final checkpoint configs differ")
    if final_cfg.get("width") != 512 or final_cfg.get("layers") != 8 \
            or final_cfg.get("context") != 512:
        raise ValueError("old control config is not the expected R11 512x8x512 shape")
    if int(getattr(final_codec, "end", -1)) + 1 != int(final_cfg.get("vocab", -1)):
        raise ValueError("old tokenizer vocabulary does not match control config")
    if getattr(final_codec, "spec", None) is None:
        raise ValueError("old control must use a serialized tokenizer spec")

    f_model = int(ledger.cost(final_model))
    if f_model != ledger.FULL_TRON_FLOPS:
        raise ValueError(f"old control F={f_model} does not equal target "
                         f"{ledger.FULL_TRON_FLOPS}")
    trans = metrics.get("transformer")
    if not isinstance(trans, dict):
        raise ValueError("old metrics missing transformer stats")
    recorded_f = trans.get("flops_per_token")
    if recorded_f is None or abs(float(recorded_f) - f_model) > 1e-9:
        raise ValueError(f"old transformer flops_per_token={recorded_f!r} "
                         f"does not match checkpoint F={f_model}")
    stage_info = {}
    for stage in ("web", "chat"):
        stage_stats = trans.get(stage)
        if not isinstance(stage_stats, dict):
            raise ValueError(f"old transformer metrics missing {stage} stage")
        if stage_stats.get("replay_steps", 0) != 0:
            raise ValueError(f"old transformer {stage} stage used replay data")
        tokens = _as_exact_int(stage_stats.get("tokens"), f"{stage}.tokens")
        if tokens <= 0:
            raise ValueError(f"old transformer {stage} tokens must be positive")
        flops = _as_exact_int(stage_stats.get("training_flops"),
                              f"{stage}.training_flops")
        expected = tokens * f_model
        if abs(flops - expected) > max(1, int(f_model * 1e-9)):
            raise ValueError(f"old {stage} training_flops {flops} is inconsistent "
                             f"with tokens*F={expected}")
        stage_info[stage] = {
            "tokens": int(tokens),
            "training_flops": int(flops),
            "steps": stage_stats.get("steps"),
            "targets": stage_stats.get("targets"),
            "wall_seconds": stage_stats.get("wall_seconds"),
        }
        # If the old TronChat record is present, equal-token matching implies
        # identical stage token counts.
        tron_metrics = metrics.get("tronChat")
        if isinstance(tron_metrics, dict) and isinstance(tron_metrics.get(stage), dict):
            tron_tokens = tron_metrics[stage].get("tokens")
            if tron_tokens is not None and int(tron_tokens) != tokens:
                raise ValueError(f"old transformer {stage} tokens differ from "
                                 "old TronChat tokens")
    total_tokens = _as_exact_int(trans.get("tokens", -1), "transformer.tokens")
    total_flops = _as_exact_int(trans.get("training_flops", -1),
                                "transformer.training_flops")
    web_tokens = stage_info["web"]["tokens"]
    chat_tokens = stage_info["chat"]["tokens"]
    web_flops = stage_info["web"]["training_flops"]
    chat_flops = stage_info["chat"]["training_flops"]
    tol = max(1, int(f_model * 1e-9))
    if total_tokens != web_tokens + chat_tokens:
        raise ValueError("old transformer total tokens inconsistent with stages")
    if abs(total_flops - (web_flops + chat_flops)) > tol:
        raise ValueError("old transformer total FLOPs inconsistent with stages")
    if abs(total_flops - ledger.TOTAL_FLOPS) > ledger.STAGE_TOLERANCE + f_model:
        raise ValueError("old transformer total FLOPs are not consistent with the "
                         "stated target precision")
    # Drift/legacy note: older records may omit tape/prefix hashes.
    tron_metrics = metrics.get("tronChat")
    prefix_expected = {}
    if isinstance(tron_metrics, dict):
        for stage in ("web", "chat"):
            block = tron_metrics.get(stage)
            if isinstance(block, dict) and block.get("prefix_sha256"):
                prefix_expected[stage] = {
                    "batches": int(block.get("prefix_batches", 16)),
                    "sha256": str(block["prefix_sha256"]),
                }
    held_reference = {}
    if isinstance(tron_metrics, dict):
        for key in ("held_web", "held_chat"):
            if isinstance(tron_metrics.get(key), dict):
                held_reference[key] = dict(tron_metrics[key])
    historical = {
        "web_tokens": int(web_tokens),
        "chat_tokens": int(chat_tokens),
        "total_tokens": int(total_tokens),
        "web_flops": int(web_flops),
        "chat_flops": int(chat_flops),
        "total_flops": int(total_flops),
        "tokens": int(total_tokens),
        "flops": int(total_flops),
    }
    old_info = {
        "path": str(old),
        "metrics_path": str(metrics_path),
        "web_checkpoint": str(web_path),
        "final_checkpoint": str(final_path),
        "historical": historical,
        "seed": int(metrics["seed"]),
        "batch": int(metrics["batch"]),
        "config": final_cfg,
        "flops_per_token": int(f_model),
        "flops_method": metrics.get("flops_method"),
        "tokenizer_sha256": _sha256_bytes((final_codec.spec or "").encode()),
        "checkpoint_sha256": {
            "metrics": _file_sha256(metrics_path),
            "web": _file_sha256(web_path),
            "final": _file_sha256(final_path),
        },
        "held_reference": held_reference,
        "prefix_expected": prefix_expected,
        "stats": {
            "transformer": {
                "parameters": int(sum(p.numel() for p in final_model.parameters())),
                "flops_per_token": int(f_model),
                "tokens": int(total_flops // f_model),
                "training_flops": int(total_flops),
                "targets": int(trans.get("targets", 0) or 0),
                "wall_seconds": (float(trans.get("wall_seconds", 0.0) or 0.0)),
                "web": stage_info["web"],
                "chat": stage_info["chat"],
            }
        },
        "metrics": {
            "complete": True, "budget_matched": True,
            "seed": int(metrics["seed"]), "batch": int(metrics["batch"]),
            "flops_method": metrics.get("flops_method"),
            "config": recorded_cfg,
            "held_web": trans.get("held_web"),
            "held_chat": trans.get("held_chat"),
        },
    }
    return old_info, final_model, web_model, final_codec


def _build_inputs(run, old_codec=None):
    """Preflight inputs, held sets, noise and streams exactly like mindbench.run."""
    streams = importlib.import_module("mindbench.streams")
    if run.toy:
        run_mod = importlib.import_module("mindbench.run")
        web, chat = run_mod.toy_sources()
        from mind.filters import Codec  # noqa: delayed import
        codec = Codec()
        batch, seed = 2, int(run.seed)
        context = 128
        held_count = 1
    else:
        web, chat = streams.sources()
        codec = old_codec
        if codec is None:
            raise ValueError("full training requires the old control tokenizer")
        batch, seed = 8, int(run.seed)
        context = 512
        held_count = 256
    codec, held, sample, docs = streams.prepare(
        web, bool(run.toy), bpe=False, codec=codec)
    length = context
    held_chat, chat = streams.split_chat(codec, iter(chat), length, held_count)
    if not held_chat:
        raise ValueError("no held chat replies")
    noise = codec.encode("\n".join(d.decode() for d in sample[:32]))
    test_noise = codec.encode("\n".join(d.decode() for d in held))

    def long_enough(tokens):
        if len(tokens) <= 0:
            raise ValueError("noise sequence is empty")
        return tokens * (1 + (length * 3 + 128) // len(tokens))

    web_data = streams.web_batches(codec, docs, length, batch)
    chat_data = streams.chat_batches(
        codec, chat, long_enough(noise), length, batch, seed)
    first_chat = next(chat_data)
    from itertools import chain
    chat_data = chain([first_chat], chat_data)

    # Counts used by mindbench.evaluate.bpb for the held web texts.
    held_web_bytes = 0
    held_web_tokens = 0
    for doc in held:
        text = doc[:8192].decode(errors="ignore")
        toks = codec.encode(text)
        held_web_bytes += len(text.encode())
        held_web_tokens += len([codec.end] + toks[:-1])
    held_chat_bytes = int(sum(size for _, _, size in held_chat))
    held_chat_tokens = int(sum(len(reply) for _, reply, _ in held_chat))
    holdout = {
        "held_web_docs": len(held),
        "held_web_bytes": held_web_bytes,
        "held_web_tokens": held_web_tokens,
        "held_web_sha256": _hash_docs(held),
        "held_chat_replies": len(held_chat),
        "held_chat_bytes": held_chat_bytes,
        "held_chat_tokens": held_chat_tokens,
        "held_chat_sha256": _hash_replies(held_chat),
    }
    hashes = {
        "held_web_sha256": holdout["held_web_sha256"],
        "held_chat_sha256": holdout["held_chat_sha256"],
        "sample_sha256": _hash_docs(sample),
        "noise_sha256": _hash_int_seq(noise),
        "test_noise_length": len(test_noise),
        "test_noise_sha256": _hash_int_seq(test_noise),
        "codec_spec_sha256": _sha256_bytes((codec.spec or "").encode()),
        "codec_end": int(codec.end),
    }
    return {
        "codec": codec, "held": held, "held_chat": held_chat, "sample": sample,
        "noise": noise, "test_noise": test_noise, "long_enough": long_enough,
        "web_data": web_data, "chat_data": chat_data,
        "batch": batch, "length": length, "seed": seed,
        "holdout": holdout, "hashes": hashes,
    }


class _TokenCursor:
    """Consume the lane-major prefix of a batch stream without discarding data.

    A partial batch yields whole lanes ``[T, q]`` followed by at most one
    shorter lane ``[r, 1]``.  Both segments together execute exactly the
    requested number of tokens; no padding is fed to the model.
    """

    def __init__(self, batches, length, batch, *, on_raw=None, stage=""):
        self.iterator = iter(batches)
        self.length = int(length)
        self.batch = int(batch)
        self.x = None
        self.y = None
        self.pos = 0
        self.raw_batches = 0
        self.tokens_loaded = 0
        self.digest = hashlib.sha256()
        self.prefix_digest = hashlib.sha256()
        self.raw_hashes = {}
        self.on_raw = on_raw
        self.stage = stage
        self.exhausted = False

    def _load(self):
        try:
            pair = next(self.iterator)
        except StopIteration as error:
            self.exhausted = True
            raise RuntimeError(
                f"data exhaustion in {self.stage} stream after "
                f"{self.raw_batches} batches / {self.tokens_loaded} input tokens"
            ) from error
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError("batch stream must yield (inputs, labels)")
        raw_x, raw_y = pair
        if not torch.is_tensor(raw_x) or not torch.is_tensor(raw_y):
            raise TypeError("batch stream yielded non-tensors")
        if tuple(raw_x.shape) != (self.length, self.batch) or \
                tuple(raw_y.shape) != (self.length, self.batch):
            raise ValueError(
                f"stream batch shape {tuple(raw_x.shape)}/{tuple(raw_y.shape)} "
                f"does not match ({self.length},{self.batch})")
        # Hash the raw int32 pair exactly like mindbench.run.record_pair.
        try:
            data = torch.stack((raw_x, raw_y)).numpy().tobytes()
        except Exception:
            data = raw_x.detach().cpu().numpy().tobytes() + \
                   raw_y.detach().cpu().numpy().tobytes()
        self.digest.update(data)
        self.raw_batches += 1
        self.tokens_loaded += self.length * self.batch
        if self.on_raw is not None:
            self.on_raw(self, raw_x, raw_y)
        self.x = raw_x.detach().long()
        self.y = raw_y.detach().long()
        self.pos = 0

    def take(self, n):
        n = int(n)
        if n < 0:
            raise ValueError("cannot take negative tokens")
        segments = []
        left = n
        total = self.length * self.batch
        while left > 0:
            if self.x is None or self.pos >= total:
                self._load()
            lane = self.pos // self.length
            tick = self.pos % self.length
            if tick == 0:
                q = min(left // self.length, self.batch - lane)
                if q > 0:
                    segments.append((self.x[:, lane:lane + q],
                                     self.y[:, lane:lane + q]))
                    taken = q * self.length
                    self.pos += taken
                    left -= taken
                    lane += q
                if left > 0 and lane < self.batch:
                    # A short lane can only be consumed if we are at its start
                    # (tick is still zero for the new lane, or our position is
                    # already aligned).
                    available = self.length
                    if self.pos % self.length != 0:
                        # We only reach here after consuming whole lanes; the
                        # position is lane-aligned, so this is defensive.
                        available = self.length - (self.pos % self.length)
                    r = min(left, available)
                    if r > 0:
                        segments.append((self.x[:r, lane:lane + 1],
                                         self.y[:r, lane:lane + 1]))
                        self.pos += r
                        left -= r
            else:
                r = min(left, self.length - tick)
                segments.append((self.x[tick:tick + r, lane:lane + 1],
                                 self.y[tick:tick + r, lane:lane + 1]))
                self.pos += r
                left -= r
        tokens = sum(int(x.numel()) for x, _ in segments)
        if tokens != n:
            raise RuntimeError(f"cursor executed {tokens} tokens, expected {n}")
        return segments



def _bundle(model, codec):
    return {"config": _cfg_dict(model), "weights": model.state_dict(),
            "codec": codec.spec}


def _with_ppl(result):
    result = dict(result)
    result["ppl"] = math.exp(result["bpb"] * math.log(2) * result["bytes"] / result["tokens"])
    return result


def _samples(tron, control, codec, toy):
    from mindbench.data import probes
    from tron3.chat import generate as tron_generate
    from mind.chat import generate as control_generate
    rows = []
    for i, dialog in enumerate(probes(), 1):
        states = [None, None]
        for j, prompt in enumerate(dialog, 1):
            answers = []
            for k, (model, generate) in enumerate(((tron, tron_generate), (control, control_generate))):
                torch.manual_seed(100 * i + j)
                answer, states[k] = generate(model, codec, codec.prompt(prompt), states[k],
                                              3 if toy else 96)
                answers.append(answer)
            rows.append(dict(dialog=i, turn=j, user=prompt, tron=answers[0], transformer=answers[1]))
    return {"rows": rows}


def train(run, old, progress):
    """Run preflight, fresh screening, training and paired evaluation."""
    from tron3.chat import load as load_tron
    from mindbench import evaluate
    from . import report
    from .probes import suite

    out = Path(run.out)
    _prepare_run_dir(run, exclusive=True)
    _atomic_write_json(out / "status.json", _initial_status(run, old=old))
    started = _now()
    torch.manual_seed(run.seed)
    random.seed(run.seed)
    old_info = control = control_web = old_codec = None
    try:
        if old is not None:
            old_info, control, control_web, old_codec = _validate_old(old, run)
        elif not run.toy:
            raise ValueError("full training requires --old")
        inputs = _build_inputs(run, old_codec)
        codec = inputs["codec"]
        if old_info:
            reference = old_info["held_reference"]
            for name, prefix in (("held_web", "held_web"), ("held_chat", "held_chat")):
                for key in ("bytes", "tokens", "replies"):
                    expected = reference.get(name, {}).get(key)
                    actual = inputs["holdout"].get(prefix + "_" + key)
                    if expected is not None and actual is not None and expected != actual:
                        raise ValueError(f"holdout drift: {name}.{key}: {actual} != {expected}")
        results = {"toy": bool(run.toy), "complete": False,
                   "warning": TOY_WARNING if run.toy else None,
                   "preflight": {"holdout": inputs["holdout"], "hashes": inputs["hashes"],
                                 "drift_limits": {"holdout_counts": "exact", "available_hashes": "exact"}},
                   "old": old_info}
        if old_info:
            for key in ("held_web_sha256", "held_chat_sha256"):
                source = (old_info["held_reference"].get(key.removesuffix("_sha256"), {}).get("sha256")
                          or old_info["metrics"].get(key))
                if source is not None and source != inputs["hashes"][key]:
                    raise ValueError(f"holdout hash mismatch: {key}")
        results["screen"] = screen(run, progress)
        _check_deadline(run.deadline, "training start")
        model = _make_tron(codec.end + 1, width=32 if run.toy else 512,
                           layers=2 if run.toy else 8, context=inputs["length"],
                           device=run.device, seed=run.seed,
                           extra_settings={"inner": old_info["config"]["inner"]} if not run.toy else None)
        _assert_all_on(model.cfg, where="training")
        per_token = ledger.cost(model)
        if not run.toy and per_token != ledger.FULL_TRON_FLOPS:
            raise ValueError(f"full model FLOPs mismatch: {per_token}")
        history = old_info["historical"] if old_info else None
        targets = ((2 * inputs["length"] * inputs["batch"],) * 2 if run.toy else
                   ledger.stage_budgets(per_token, history["web_flops"]))
        if control is None:
            control = _make_control(codec.end + 1, width=32, layers=2, context=inputs["length"],
                                    device=run.device, seed=run.seed)
            control_opt = _optimizer(control, run.device)
        else:
            control_opt = None
        if history and targets[0] != history["web_tokens"]:
            raise ValueError("historical web stage cannot be matched at this per-token cost")
        if run.toy and old is None:
            results["control_note"] = "Historical control unavailable; trained local toy control on identical batches."
        opt = _optimizer(model, run.device)
        adapter = _ProgressAdapter(progress, run, phase="training", partial=results)
        totals = {}
        language = {"web_stage": {}, "final": {}, "reply": {}, "recall": {}}
        matched_checkpoint = None
        matched_extra = 0
        snapshot_time = _now()
        eval_reserve = 1080.0 if not run.toy else 0.0
        current_stage = "web"
        stop_requested = [False]
        previous_handler = None
        def request_stop(signum, frame):
            stop_requested[0] = True
        if threading.current_thread() is threading.main_thread():
            previous_handler = signal.signal(signal.SIGTERM, request_stop)
        def snapshot():
            nonlocal snapshot_time
            _atomic_torch_save(out / "latest.pt", {**_bundle(model, codec),
                "optimizer": opt.state_dict(), "stages": totals,
                "stage": current_stage, "rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                "python_rng": random.getstate()})
            snapshot_time = _now()
        try:
            for stage, target in zip(("web", "chat"), targets):
                current_stage = stage
                expected_prefix = (old_info or {}).get("prefix_expected", {}).get(stage)
                def check_prefix(cursor, x, y):
                    if expected_prefix and cursor.raw_batches == expected_prefix["batches"]:
                        if cursor.digest.hexdigest() != expected_prefix["sha256"]:
                            raise ValueError(f"{stage} training prefix hash mismatch")
                cursor = _TokenCursor(inputs[stage + "_data"], inputs["length"], inputs["batch"],
                                      stage=stage, on_raw=check_prefix)
                stats = {"tokens": 0, "targets": 0, "steps": 0,
                         "activity": {key: 0.0 for key in REQUIRED_STATS}}
                totals[stage] = stats
                stage_start = _now()
                while stats["tokens"] < target:
                    _check_deadline(run.deadline, stage)
                    boundary = target - stats["tokens"]
                    if stage == "chat" and history and matched_checkpoint is None:
                        until_match = history["chat_tokens"] - stats["tokens"]
                        if 0 < until_match < boundary:
                            boundary = until_match
                    batch_tokens = inputs["length"] * inputs["batch"]
                    # Include a short final tail in the preceding update, so a
                    # padding-only tail shares the preceding valid CE denominator.
                    amount = boundary if boundary <= 2 * batch_tokens else batch_tokens
                    segments = cursor.take(amount)
                    # Entirely masked tails must be accumulated with a labeled batch.
                    while not any(bool((y != -100).any()) for _, y in segments):
                        remaining = target - stats["tokens"] - sum(x.numel() for x, _ in segments)
                        if remaining <= 0:
                            raise ValueError(f"{stage} ends with an entirely masked update")
                        segments += cursor.take(min(inputs["length"] * inputs["batch"], remaining))
                    rate = _learning_rate(stage, stats["steps"], stats["tokens"], target)
                    model.train()
                    update = _train_update(model, opt, segments, run.device, rate)
                    if control_opt is not None:
                        control.train()
                        _train_update(control, control_opt, segments, run.device, rate, tron=False)
                    stats["tokens"] += update["tokens"]
                    stats["targets"] += update["targets"]
                    stats["steps"] += 1
                    stats["loss"] = update["loss"]
                    stats["gradient_norm"] = update["gradient_norm"]
                    stats["learning_rate"] = rate
                    if stats["steps"] == 1:
                        groups = ("embedding", "planes", "logic", "columns.project",
                                  "columns.read", "router.route", "router.tick", "workspace", "output")
                        gradient_mass = {}
                        for group in groups:
                            values = [p.grad.detach().abs().sum() for name, p in model.named_parameters()
                                      if name.startswith(group + ".") and p.grad is not None]
                            mass = float(torch.stack(values).sum()) if values else 0.0
                            if not math.isfinite(mass) or mass <= 0:
                                raise ValueError(f"inactive gradient path: {group}")
                            gradient_mass[group] = mass
                        stats["gradient_mass"] = gradient_mass
                    if stage == "chat" and history and stats["tokens"] == history["chat_tokens"]:
                        matched_checkpoint = out / "historical-total.pt"
                        _atomic_torch_save(matched_checkpoint, _bundle(model, codec))
                    for key, value in update["stats"].items():
                        stats["activity"][key] += value
                    _stage_progress(adapter, stage, stats["tokens"], target, stats,
                                    force=run.toy or stats["tokens"] == target)
                    if _now() - snapshot_time >= SNAPSHOT_TARGET_SECONDS or stop_requested[0]:
                        snapshot()
                    if stop_requested[0]:
                        raise InterruptedError("SIGTERM received; training snapshot saved")
                    elapsed = _now() - stage_start
                    if not run.toy and stats["steps"] >= 4:
                        rate_observed = stats["tokens"] / elapsed
                        remaining = sum(targets) - sum(v["tokens"] for v in totals.values())
                        if _now() + remaining / rate_observed + eval_reserve >= run.deadline:
                            raise TimeoutError("training target infeasible with evaluation reserve")
                _check_stage_activity(stats["activity"])
                stats["wall_seconds"] = _now() - stage_start
                stats["training_flops"] = stats["tokens"] * per_token
                stats["activity_per_token"] = {k: v / stats["tokens"] for k, v in stats["activity"].items()}
                stats["stream_sha256"] = cursor.digest.hexdigest()
                _atomic_torch_save(out / (stage + ".pt"), _bundle(model, codec))
                if stage == "chat" and history and history["chat_tokens"] > target:
                    # Continue a clone only after the equal-compute checkpoint has been saved.
                    continuation, _ = load_tron(out / "chat.pt", run.device)
                    continuation.train()
                    continuation_opt = _optimizer(continuation, run.device)
                    continuation_opt.load_state_dict(copy.deepcopy(opt.state_dict()))
                    matched_extra = history["chat_tokens"] - target
                    extra_done = 0
                    while extra_done < matched_extra:
                        _check_deadline(run.deadline, "historical continuation")
                        n = min(inputs["length"] * inputs["batch"], matched_extra - extra_done)
                        extra_segments = cursor.take(n)
                        _train_update(continuation, continuation_opt, extra_segments, run.device,
                                      _learning_rate("chat", stats["steps"], target, target))
                        extra_done += n
                    matched_checkpoint = out / "historical-total.pt"
                    _atomic_torch_save(matched_checkpoint, _bundle(continuation, codec))
                    del continuation, continuation_opt
                if stage == "web":
                    evaluation_start = _now()
                    language["web_stage"]["tron"] = _with_ppl(evaluate.bpb(model, codec, inputs["held"]))
                    evaluation_seconds = max(_now() - evaluation_start, 1e-9)
                    observed_rate = language["web_stage"]["tron"]["tokens"] / evaluation_seconds
                    # Several held-set passes, recall and probes remain. Keep a fixed
                    # floor for work whose sample count is not represented by BPB.
                    if not run.toy:
                        eval_reserve = max(eval_reserve, 1080.0 + 4 *
                                           language["web_stage"]["tron"]["tokens"] / observed_rate)
                    language["web_stage"]["observed_tokens_per_second"] = observed_rate
                    adapter.reserve_seconds = eval_reserve
                    if control_web is None:
                        control_web = copy.deepcopy(control).eval()
                    language["web_stage"]["transformer"] = _with_ppl(evaluate.bpb(control_web, codec, inputs["held"]))
            snapshot()
        finally:
            if previous_handler is not None:
                signal.signal(signal.SIGTERM, previous_handler)
        model, reloaded_codec = load_tron(out / "chat.pt", run.device)
        if reloaded_codec.spec != codec.spec:
            raise ValueError("checkpoint codec mismatch")
        model.eval(); control.eval()
        for name, arm in (("tron", model), ("transformer", control)):
            _check_deadline(run.deadline, "language evaluation")
            language["final"][name] = _with_ppl(evaluate.bpb(arm, codec, inputs["held"]))
            language["reply"][name] = _with_ppl(evaluate.reply_metrics(arm, inputs["held_chat"]))
            language["recall"][name] = evaluate.recall(arm, codec, inputs["long_enough"](inputs["test_noise"]), 1 if run.toy else 32)
        if history:
            if matched_checkpoint is None:
                raise RuntimeError("missing historical token comparison checkpoint")
            matched, _ = load_tron(matched_checkpoint, run.device)
            language["comparison_final"] = {
                "tron": _with_ppl(evaluate.bpb(matched, codec, inputs["held"])),
                "transformer": language["final"]["transformer"],
                "web_tokens": history["web_tokens"], "chat_tokens": history["chat_tokens"],
                "continuation_tokens": matched_extra,
                "continuation_flops": matched_extra * per_token,
                "note": "Exact historical stage mix; continuation cost is outside the primary ledger."}
        results["language"] = language
        subset = inputs["held"][:1 if run.toy else 4]
        baseline = evaluate.bpb(model, codec, subset)["bpb"]
        interventions = []
        for flag in STAGE_FLAGS:
            _check_deadline(run.deadline, "checkpoint interventions")
            try:
                setattr(model.cfg, flag, False)
                disabled = evaluate.bpb(model, codec, subset)["bpb"]
            finally:
                setattr(model.cfg, flag, True)
            interventions.append({"switch": flag, "baseline": baseline, "disabled": disabled,
                                  "delta": disabled - baseline, "restored": getattr(model.cfg, flag)})
        results["interventions"] = {"rows": interventions, "restored": all(getattr(model.cfg, f) for f in STAGE_FLAGS)}
        results["samples"] = _samples(model, control, codec, run.toy)
        probe_progress = _ProgressAdapter(progress, run, phase="probes", partial=results)
        def probe_tick(stage, done, total, metrics):
            _stage_progress(probe_progress, stage, done, total, metrics, force=done == total)
        results["suite"] = suite(run, model, control, codec, probe_tick)
        rows = results["suite"].get("rows")
        if not isinstance(rows, list) or not rows:
            raise ValueError("capability suite returned no rows")
        from .probes import validate_row
        for row in rows:
            validate_row(row)
        results["training"] = {"tron": {"parameters": ledger.parameter_count(model),
            "flops_per_token": per_token, "tokens": sum(v["tokens"] for v in totals.values()),
            "training_flops": sum(v["training_flops"] for v in totals.values()),
            "wall_seconds": sum(v["wall_seconds"] for v in totals.values()),
            "stage_mix": {"web_tokens": totals["web"]["tokens"], "chat_tokens": totals["chat"]["tokens"],
                          "total_tokens": sum(v["tokens"] for v in totals.values())}, **totals},
            "control": old_info["stats"]["transformer"] if old_info else {
                "parameters": ledger.parameter_count(control), "flops_per_token": ledger.cost(control),
                "tokens": sum(targets), "training_flops": sum(targets) * ledger.cost(control),
                "note": "toy smoke control trained on identical batches"}}
        results["ledger"] = ledger.ledger_record(per_token, totals["web"]["tokens"],
            totals["chat"]["tokens"], history, requested=targets, enforce=not run.toy)
        results["elapsed_seconds"] = _now() - started
        results["complete"] = True
        _atomic_write_text(out / "TRON3_RESULTS.md", report.render(results))
        _atomic_write_json(out / "metrics.json", results)
        _atomic_write_json(out / "status.json", {"complete": True, "phase": "complete",
                                                   "toy": bool(run.toy), "elapsed_seconds": results["elapsed_seconds"]})
        return results
    except BaseException as error:
        _atomic_write_json(out / "status.json", {"complete": False, "phase": "failed",
            "toy": bool(run.toy), "error": f"{type(error).__name__}: {error}"})
        raise


def main():
    from tron3.interfaces import Run
    parser = argparse.ArgumentParser(description="Round 13 equal-compute training")
    parser.add_argument("--out", type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--toy", action="store_true")
    group.add_argument("--old", type=Path)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    device = args.device or ("cpu" if args.toy else "cuda")
    if args.toy and device != "cpu":
        parser.error("--toy requires CPU")
    if args.toy:
        torch.set_num_threads(1)
    run = Run(args.out, device, args.toy, _now() + GLOBAL_LIMIT_SECONDS)
    train(run, args.old, lambda *args: None)


if __name__ == "__main__":
    main()
