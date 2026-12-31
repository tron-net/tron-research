"""Reproducible Stage 0 driver. Resume at a training checkpoint or completed cell."""
import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from .learn19 import Controller, TEXTS, batch, encode, sizes
from .plain19 import Plain, endpoints
from .events19 import generate
from .proof19 import emit, estimates, evaluate, failures
from .report19 import report


def atomic(path, obj):
    tmp = path.with_suffix(".tmp")
    if path.suffix == ".pt":
        torch.save(obj, tmp)
    else:
        tmp.write_text(json.dumps(obj, allow_nan=False, indent=2))
    tmp.replace(path)


@torch.inference_mode()
def dev(frozen, seed, n):
    # Same one-unit generator as training, with dev paraphrases.
    ids, x, bits, gold = batch(np.random.default_rng(seed+1000), torch.arange(8), n)
    hits = {}
    for name, (actions, table) in zip(("tron", "transformer"), frozen):
        choices = torch.tensor([actions[TEXTS[8+i%4]] for i in ids.tolist()])
        colors = x[torch.arange(n), :, choices].argmax(-1)
        correct = torch.tensor(table)[bits[:, None], colors] == gold
        hits[name] = correct.float().mean(1).tolist()
    plain = frozen[2]
    device = plain.pos.device
    words = encode(TEXTS, device)[(8+ids%4).to(device)]
    logits = plain.probes(words, x.to(device), bits.to(device), endpoints(seed+1000, 0, n, device))
    hits["plain"] = (logits.argmax(-1).cpu() == gold).float().mean(1).tolist()
    rows = [dict(zip(hits, row)) for row in zip(*hits.values())]
    means, bounds = estimates(rows, seed+1000)
    return dict(n=n, mean=means, ci95=bounds)


def train(folder, cfg, seed, log):
    device = cfg["device"]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tokens = encode(TEXTS, device)
    models = [Controller(attention).to(device) for attention in (False, True)] + [Plain().to(device)]
    opts = [torch.optim.AdamW(m.parameters(), lr=.003, weight_decay=.01) for m in models]
    ckpt = folder/"checkpoint.pt"
    step = 0
    if ckpt.exists():
        saved = torch.load(ckpt, map_location="cpu", weights_only=True)
        step = saved["step"]
        rng.bit_generator.state = saved["rng"]
        for m, opt, weights, state in zip(models, opts, saved["models"], saved["opts"]):
            m.load_state_dict(weights)
            opt.load_state_dict(state)
    started = last = monotonic()
    while step < cfg["steps"]:
        data = batch(rng, tokens)
        losses = []
        for model, opt in zip(models, opts):
            opt.zero_grad(set_to_none=True)
            if isinstance(model, Plain):
                loss = model.loss(*data, endpoints(seed, step, len(data[0]), device))
            else:
                loss = model.loss(*data)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            losses.append(loss.item())
        step += 1
        emit(log, kind="train", seed=seed, step=step, tron=losses[0], transformer=losses[1], plain=losses[2])
        if step == 100 and seed == 19:
            train_seconds = monotonic()-started
            # A separate pilot stream, never used for model selection.
            start = monotonic()
            pilot = np.random.default_rng(3019)
            copies = []
            for attention, model in zip((False, True), models):
                clone = Controller(attention)
                clone.load_state_dict(model.state_dict())
                copies.append(clone.freeze())
            copies.append(models[2].eval())
            evaluate([generate(pilot, 16) for _ in range(16)], copies, "dev", seed,
                     folder/"pilot", draws=100)
            models[2].train()
            sample = monotonic()-start
            forecast = dict(kind="forecast", steps100_s=train_seconds, episodes16_s=sample,
                            full_seconds=60*train_seconds + 3*4608*sample/16)
            emit(log, **forecast)
            print(forecast, flush=True)
        if step == cfg["steps"] or step % 500 == 0 or monotonic()-last >= 1740:
            log.flush()
            atomic(ckpt, dict(step=step, rng=rng.bit_generator.state,
                              models=[m.state_dict() for m in models],
                              opts=[o.state_dict() for o in opts]))
            last = monotonic()
    frozen = [m.freeze() for m in models[:2]]
    atomic(folder/"decisions.json", frozen)
    return frozen + [models[2].eval().requires_grad_(False)]


def traces(dest, failed):
    labels = ("main", "gold", "train") if failed else ("main",)
    return {f"{label}/{name}.jsonl": (dest/label/f"{name}.jsonl").stat().st_size
            for label in labels for name in ("events", "queries", "episodes")}


def previous(path, seed, f, count):
    if not path.exists():
        return None
    try:
        cell = json.loads(path.read_text())
        failed = failures(cell["mean"])
        files = traces(path.parent, failed)
        if ((cell["seed"], cell["f"], cell["n"]) == (seed, f, count)
                and cell["failures"] == failed and files == cell["trace_bytes"]
                and min(files.values()) > 0
                and len(cell["diagnostics"]) == (2 if failed else 0)):
            return cell
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def run(out, smoke, resume, device):
    torch.set_num_threads(1)
    if device == "cuda":
        if torch.cuda.device_count() != 1 or "L4" not in torch.cuda.get_device_name(0).split():
            raise RuntimeError("expected one visible L4")
    out.mkdir(exist_ok=True, parents=True)
    cfg = dict(version=3, device=device, smoke=smoke, steps=100 if smoke else 2000,
               seeds=[19] if smoke else [19,119,219], fans=[1,4,16], dev_offset=1000,
               test_offset=2000, episodes=4 if smoke else 512, dev=16 if smoke else 256,
               draws=100 if smoke else 10000, sizes=sizes(), batch=128, lr=.003,
               decay=.01, clip=1, torch=str(torch.__version__), numpy=np.__version__)
    cfg["sizes"]["plain"] = dict(parameters=sum(p.numel() for p in Plain().parameters()),
                                 train_matrix_flops_per_example=6*(12*2*(4*12**2+2*12*28+2*12*12)+2*12*8))
    manifest = out/"manifest.json"
    if manifest.exists():
        if not resume or cfg != json.loads(manifest.read_text()):
            raise ValueError("existing run requires --resume and identical config")
    elif any(p.name.startswith("seed-") for p in out.iterdir()):
        raise ValueError("missing manifest")
    atomic(manifest, cfg)
    cells = []
    report(out, cfg, cells)
    with (out/"metrics.jsonl").open("a", buffering=1) as log:
        emit(log, kind="config", **cfg)
        for seed in cfg["seeds"]:
            folder = out/f"seed-{seed}"
            folder.mkdir(exist_ok=True)
            had_checkpoint = (folder/"checkpoint.pt").exists()
            frozen = train(folder, cfg, seed, log)
            validation = dev(frozen, seed, cfg["dev"])
            emit(log, kind="dev", seed=seed, **validation)
            rng = np.random.default_rng(seed+2000)
            for f in cfg["fans"]:
                dest = folder/f"F{f}"
                path = dest/"summary.json"
                episodes = [generate(rng, f) for _ in range(cfg["episodes"])]
                cell = previous(path, seed, f, len(episodes)) if had_checkpoint else None
                if cell is None:
                    def test(label, split="test", gold=False):
                        return evaluate(episodes, frozen, split, seed+f, dest/label,
                                        gold, cfg["draws"])
                    cell = test("main")
                    diagnostics = {}
                    if cell["failures"]:
                        diagnostics["train wording"] = test("train", "train")
                        diagnostics["gold actions"] = test("gold", gold=True)
                    cell.update(seed=seed, f=f, dev=validation, diagnostics=diagnostics)
                    cell["trace_bytes"] = traces(dest, cell["failures"])
                    atomic(path, cell)
                cells.append(cell)
                emit(log, kind="cell", **cell)
                report(out, cfg, cells)
                print(seed, f, cell["failures"], flush=True)
        verdict = report(out, cfg, cells, done=True)
        emit(log, kind="verdict", verdict=verdict)
        print(verdict)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", choices=["cpu","cuda"], default="cpu")
    run(**vars(parser.parse_args()))
