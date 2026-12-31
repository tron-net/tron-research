"""Equal-update CPU interventions on the tiny event plane, not production arms."""

import argparse
import json
import math
import tempfile
from pathlib import Path

import torch
from torch import nn

from .data import unpack
from .experiments import grid
from .fields import bridgeRead, coefficients, delayMix
from .kernels import scan
from .memory import rms
from .planar import EventPlane, SlateV4
from .pulse import pulseLinear
from .screen import measureHeld, prepare
from .train import makeOptimizer


class ProbePlane(EventPlane):
    def __init__(self, original, width, routing, delay):
        super().__init__(original.cfg)
        self.load_state_dict(original.state_dict())
        self.routing, self.delay = routing, delay
        if width != 10:
            # Preserve the first ten lanes of each projection and fan-in scaling.
            drive = torch.empty(4, 3, width, 32).uniform_(-32**-.5, 32**-.5)
            out = torch.empty(4, 32, width).uniform_(-10**-.5, 10**-.5)
            drive[:, :, :10] = self.drive.detach().view(4, 3, 10, 32)
            out[:, :, :10] = self.out.detach()
            self.drive = nn.Parameter(drive.flatten(1, 2))
            self.out = nn.Parameter(out*(10/width)**.5)
        if delay == "content":
            taps = torch.zeros(16, width)
            lanes = torch.arange(width)
            taps[lanes % 4, lanes] = 1.
            self.contentTaps = nn.Parameter(taps)

    def forward(self, x, previous, memory, reset, pos):
        # Always route on the original lagged input. Change only the projection path.
        clean = rms(x)
        context = torch.cat((previous, clean))
        u = clean + delayMix(context, self.taps, pos)
        scores = self.router(u)
        peak, routes = scores.max(1)
        if self.routing == "shared":
            routes = torch.zeros_like(routes)
        choices = [routes]
        if self.routing == "two":
            choices.append(scores.topk(2).indices[:, 1])

        def project(source, weights):
            return sum(pulseLinear(source, weights, route) for route in choices)/len(choices)**.5

        value, gate, trigger = project(u if self.delay == "input" else clean, self.drive).chunk(3, -1)
        keep, add = coefficients(value, trigger, reset, self.cfg.mode, register=True)
        history = scan(keep, add, memory.new_zeros(1, value.size(1)))
        prior = torch.cat((torch.zeros_like(value[:1]), history[:-1, 0]))
        if self.delay == "content":
            value = value + delayMix(torch.cat((torch.zeros_like(self.contentTaps), value)),
                                     self.contentTaps, pos)
        response = bridgeRead(value, prior, gate, None, reset)
        update = project(response*peak.sigmoid()[:, None], self.out)
        return x+update, context[-16:].detach(), history[-1].detach(), routes.bincount(minlength=4), scores


def runProbe(seed, codec, splits, routing, width, delay, arm):
    torch.manual_seed(seed)
    cfg = grid("tiny")[arm]
    model = SlateV4(cfg)
    if arm == "pulseBlocks":
        model.planes[0] = ProbePlane(model.planes[0], width, routing, delay)
    optimizer = makeOptimizer(model, False)
    steps = len(splits["train"])
    warmup = max(1, round(.03*steps))
    for index, record in enumerate(splits["train"]):
        phase = (index+1-warmup)/(steps-warmup)
        scale = (index+1)/warmup if index < warmup else .55+.45*math.cos(math.pi*phase)
        for group in optimizer.param_groups:
            group["lr"] = .04*scale
        x, y, layout = unpack(record, cfg.stride, "cpu")
        optimizer.zero_grad(set_to_none=True)
        scores, _, aux, stats = model(x, targets=y, layout=layout, targetOnly=True, deferLoss=True)
        if cfg.loss == "fixed":
            aux.backward(-scores.mean(), 1., stats)
        else:
            (-scores.mean()).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
    return measureHeld(model, splits["test"], cfg.stride, "cpu", remap=True)["answerBpb"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp:
        codec, splits = prepare(Path(tmp), True, 128, 900, 32, "longRemap")
    cells = [(route, width, delay, "pulseBlocks") for width in (10, 40)
             for delay in ("input", "content") for route in ("one", "shared")]
    cells.extend([("one", 10, "clean", "pulseBlocks"), ("two", 10, "input", "pulseBlocks"),
                  ("one", 10, "input", "pulseFixed"), ("one", 10, "input", "pulseResonance")])
    for cell in cells:
        answer = runProbe(args.seed, codec, splits, *cell)
        print(json.dumps(dict(seed=args.seed, cell=cell, answer=answer)), flush=True)


if __name__ == "__main__":
    main()
