"""Warm, synthetic packed step trace. No corpus, checkpoints or LR search."""

import argparse

import torch
from torch.profiler import ProfilerActivity, profile, record_function as recordFunction

from .data import unpack
from .experiments import grid, modelName
from .objective import FieldObjective
from .preflight import preflight
from .train import buildModel, hostMetrics, makeOptimizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tiny", action="store_true")
    parser.add_argument("--arm", required=True, choices=["transformer", "transformerLiteral",
                                                        "fixed", "pulseBlocks", "pulseFixed", "pulseClasp"])
    parser.add_argument("--trace", required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    device = "cpu" if args.tiny else "cuda"
    preflight(device)
    torch.manual_seed(101)
    cfg = grid("tiny" if args.tiny else "proxy")[args.arm]
    length = 128 if args.tiny else 2048
    # Repeats exercise the verified span path. Exclude BOS from the source.
    pattern = torch.randint(0, 256, (length//8,)).tolist()
    record = (pattern*8, [length//2]*2, length)
    name = modelName(args.arm)
    model = buildModel(name, cfg, device, False)
    optimizer = makeOptimizer(model, not args.tiny)
    options = dict(deferLoss=True) if name == "v4" else {}

    def step():
        optimizer.zero_grad(set_to_none=True)
        x, y, layout = unpack(record, cfg.stride, device)
        with recordFunction("packedForward"), torch.autocast(device, dtype=torch.bfloat16, enabled=not args.tiny):
            scores, _, aux, stats = model(x, targets=y, layout=layout, targetOnly=True, **options)
            loss = -scores.mean()
        with recordFunction("adjoints"):
            if isinstance(aux, FieldObjective):
                aux = aux.backward(loss, 1., stats)
            else:
                (loss+aux).backward()
        with recordFunction("clipAndTransfer"):
            stats.update(loss=loss, auxiliary=aux, gradNorm=torch.nn.utils.clip_grad_norm_(model.parameters(), 1.))
            hostMetrics({k: v.detach() for k, v in stats.items() if k != "candidate"})
        with recordFunction("adamW"):
            optimizer.step()
            if not args.tiny:
                torch.cuda.synchronize()

    for _ in range(5):
        step()
    activities = [ProfilerActivity.CPU]
    if not args.tiny:
        activities.append(ProfilerActivity.CUDA)
    with profile(activities=activities, record_shapes=True) as trace:
        for _ in range(3):
            step()
    trace.export_chrome_trace(args.trace)
    key = "self_cpu_time_total" if args.tiny else "self_cuda_time_total"
    print(trace.key_averages(group_by_input_shape=True).table(sort_by=key, row_limit=60))


if __name__ == "__main__":
    main()
