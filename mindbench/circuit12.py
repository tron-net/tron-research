"""Frozen interventions on the same held web and shifted code inputs."""
from contextlib import ExitStack
from time import monotonic

import torch

from slate.planar import selectSites
from .context12 import bits, byte_counts, corpora


def audit(model, codec, ids):
    size = int(byte_counts(codec, ids).sum())
    def score():
        return float(bits(model, [codec.end], ids).sum())/size

    passes, sites = [], []
    def halt(module, args, output):
        passes.append(output.flatten() < 0)

    def observe(plane, counts):
        def record(module, args, output):
            c = plane.cfg
            z = output.chunk(3, -1)[0].float().reshape(-1, *plane.charge.shape)
            logits = (plane.charge*z).sum(-1)+plane.bias[0]
            selected = selectSites(logits, logits, c)[0]
            counts.scatter_add_(0, selected.flatten(), torch.ones_like(selected.flatten()))
        return record

    with ExitStack() as hooks:
        hooks.callback(model.halt.register_forward_hook(halt).remove)
        for plane in model.planes:
            c = plane.cfg
            counts = plane.bias.new_zeros(c.rows*c.cols, dtype=torch.long)
            sites.append(counts)
            hooks.callback(plane.drive.register_forward_hook(observe(plane, counts)).remove)
        base = score()
    more = torch.cat(passes)
    if more.numel() != len(ids):
        raise RuntimeError('Unexpected logic routing count')
    costs = {}
    def test(name, module, hook):
        with module.register_forward_hook(hook):
            costs[name] = score()-base

    test('one_pass', model.halt, lambda m, args, out: torch.ones_like(out))
    test('two_passes', model.halt, lambda m, args, out: -torch.ones_like(out))
    original = model.columns.inhibition
    try:
        model.columns.inhibition = 0.
        costs['no_inhibition'] = score()-base
    finally:
        model.columns.inhibition = original
    test('no_columns', model.columns, lambda m, args, out: (args[0], out[1]))
    test('no_logic', model.logic, lambda m, args, out: args[0])
    for i, plane in enumerate(model.planes):
        test(f'bypass_{i}', plane, lambda m, args, out: (args[0], out[1]))
    return dict(tokens=len(ids), base_bpb=base, second_pass_fraction=more.float().mean().item(),
                selection_fraction=(torch.stack(sites)/len(ids)).tolist(), cost_bpb=costs)


@torch.inference_mode()
def run(ctx):
    model, _, codec = ctx.pair('web')
    start = monotonic()
    data = {}
    for name, text in corpora(ctx.toy):
        ids = codec.encode(text)[:4*model.cfg.context]
        data[name] = audit(model, codec, ids)
        ctx.emit('circuit', [], data)
        ctx.progress('Tron interventions', len(data), 2, start)
