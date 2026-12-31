"""Batch-one decode cost of the actual r11 streaming APIs."""
from statistics import median, stdev
from time import monotonic

import torch


def state_bytes(state):
    if isinstance(state, torch.Tensor):
        return state.numel()*state.element_size()
    return sum(state_bytes(part) for part in state)


def backing_bytes(state):
    # A window can be a view of a longer token tensor. Charge storage once.
    storages = {}
    def visit(part):
        if isinstance(part, torch.Tensor):
            storage = part.untyped_storage()
            storages[storage.data_ptr()] = storage.nbytes()
        else:
            for child in part:
                visit(child)
    visit(state)
    return sum(storages.values())


def measure(model, prefix, toy):
    gpu = prefix.is_cuda
    state = None
    for chunk in prefix.split(model.cfg.context):
        state = model(chunk, state)[1]
    token = prefix[-1:]
    for _ in range(2):
        model(token, state)
    if gpu:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
    times = []
    for _ in range(3 if toy else 21):
        start = monotonic()
        logits, tail = model(token, state)
        if gpu:
            torch.cuda.synchronize()
        times.append((monotonic()-start)*1000)
        if not logits.isfinite().all().item():
            raise FloatingPointError('Decode failed')
        retained = backing_bytes(tail)
        del logits, tail
    return dict(median_ms=median(times), sd_ms=stdev(times), samples_ms=times,
                state_bytes=state_bytes(state), retained_bytes=retained,
                extra_peak_bytes=torch.cuda.max_memory_allocated()-base if gpu else None,
                parameter_bytes=state_bytes(list(model.parameters())))


@torch.inference_mode()
def run(ctx):
    a, b, _ = ctx.pair('chat')
    sizes = (32, 128) if ctx.toy else (512, 1024, 2048, 4096, 8192, 16384)
    ids = torch.randint(a.cfg.vocab, (sizes[-1], 1), generator=torch.Generator().manual_seed(11))
    rows, results = [], {}
    for device in (['cpu'] if ctx.toy else ['cuda', 'cpu']):
        a.to(device)
        b.to(device)
        data = ids.to(device)
        start = monotonic()
        records = results[device] = {}
        for n in sizes:
            with torch.autocast(device, dtype=torch.bfloat16, enabled=device == 'cuda'):
                pair = records[n] = [measure(model, data[:n], ctx.toy) for model in (a, b)]
            x, y = pair
            for metric, note in [('median_ms', f'SD {x["sd_ms"]:.3f}/{y["sd_ms"]:.3f} ms'),
                                 ('state_bytes', 'logical carry, control retains token IDs'),
                                 ('retained_bytes', 'storage behind returned state views'),
                                 ('extra_peak_bytes', 'CUDA allocation above warm baseline')]:
                if x[metric] is not None:
                    rows.append(dict(probe=f'{device} decode {n} {metric}', higher=False,
                                     tron=x[metric], transformer=y[metric],
                                     notes=note+', r11 window recomputation'))
            ctx.emit('efficiency', rows, results)
            ctx.progress(device+' decode measurements', len(records), len(sizes), start)

