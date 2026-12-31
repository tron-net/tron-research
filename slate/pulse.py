"""Four-way token-routed linear projections."""

import torch
from torch.nn import functional as F

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


def paddedRows(tokens):
    """Maximum sum of per-route row counts rounded up to multiples of 32."""
    if tokens < 0:
        raise ValueError("tokens must be nonnegative")
    # Each group's first tile costs one token; each additional tile costs 32.
    groups = min(tokens, 4)
    return 32 * (groups + (tokens - groups) // 32)


def pulseTile(inputs, outputs, fast):
    return 32 if fast and inputs % 128 == outputs % 128 == 0 else 1


def pulseOrder(routes):
    keys, order = routes.sort(stable=True)
    torch._assert_async((keys[0] >= 0) & (keys[-1] < 4), "invalid pulse route")
    bounds = torch.searchsorted(keys, torch.arange(5, device=routes.device), out_int32=True)
    return order, bounds


def pulseLinear(x, weight, routes, fast=True, layout=None):
    """Project each row of x with weight[routes[row]]."""
    if x.ndim != 2 or weight.ndim != 3 or weight.shape[0] != 4 or weight.shape[2] != x.shape[1]:
        raise ValueError("expected x [T,I] and weight [4,O,I]")
    if routes.shape != (x.shape[0],) or routes.dtype != torch.long:
        raise ValueError("expected routes [T] of dtype long")
    if x.device != weight.device or x.device != routes.device:
        raise ValueError("all inputs must be on the same device")
    if (x.is_cuda and x.shape[0] and x.shape[1] and weight.shape[1]
            and pulseTile(x.shape[1], weight.shape[1], fast) == 32):
        if triton is None:
            raise RuntimeError("fast CUDA pulse requires Triton")
        if torch.is_autocast_enabled("cuda"):
            dtype = torch.get_autocast_dtype("cuda")
            x, weight = x.to(dtype), weight.to(dtype)
        if x.dtype != weight.dtype or x.dtype not in (torch.bfloat16, torch.float32, torch.float16):
            raise TypeError("fast pulse requires matching fp32, bf16 or fp16 inputs")
        order, bounds = pulseOrder(routes) if layout is None else layout
        return Pulse.apply(x.contiguous(), weight.contiguous(), order, bounds)
    if torch.any((routes < 0) | (routes >= 4)):
        raise ValueError("routes must be in [0, 4)")
    result = None
    for group in range(4):
        rows = (routes == group).nonzero(as_tuple=True)[0]
        values = F.linear(x.index_select(0, rows), weight[group])
        if result is None:
            result = values.new_empty((x.shape[0], weight.shape[1]))
        result.index_copy_(0, rows, values)
    return result


if triton is not None:
    @triton.jit
    def projectTiles(source, weight, order, bounds, target,
                     inner: tl.constexpr, width: tl.constexpr, backward: tl.constexpr):
        group = tl.program_id(2)
        start = tl.load(bounds + group) + 32 * tl.program_id(0)
        end = tl.load(bounds + group + 1)
        if start >= end:
            return
        slots = start + tl.arange(0, 32)
        rows = tl.load(order + slots, slots < end, 0)
        cols = 128 * tl.program_id(1) + tl.arange(0, 128)
        base = weight + group * inner * width
        acc = tl.full((32, 128), 0., tl.float32)
        for tile in range(0, inner // 32):
            k = 32 * tile + tl.arange(0, 32)
            a = tl.load(source + rows[:, None] * inner + k[None, :],
                        slots[:, None] < end, 0.)
            if backward:
                b = tl.load(base + k[:, None] * width + cols[None, :])
            else:
                b = tl.load(base + cols[None, :] * inner + k[:, None])
            acc = tl.dot(a, b, acc, input_precision="ieee")
        tl.store(target + rows[:, None] * width + cols[None, :], acc, slots[:, None] < end)

    @triton.jit
    def weightTiles(x, grad, order, bounds, dWeight, inputs: tl.constexpr, outputs: tl.constexpr):
        group = tl.program_id(2)
        start = tl.load(bounds + group)
        end = tl.load(bounds + group + 1)
        i = 64 * tl.program_id(0) + tl.arange(0, 64)
        o = 64 * tl.program_id(1) + tl.arange(0, 64)
        acc = tl.full((64, 64), 0., tl.float32)
        # Empty routes execute no dots but still write their zero gradient.
        for offset in range(start, end, 32):
            slots = offset + tl.arange(0, 32)
            rows = tl.load(order + slots, slots < end, 0)
            a = tl.load(grad + rows[None, :] * outputs + o[:, None], slots[None, :] < end, 0.)
            b = tl.load(x + rows[:, None] * inputs + i[None, :], slots[:, None] < end, 0.)
            acc = tl.dot(a, b, acc, input_precision="ieee")
        tl.store(dWeight + (group * outputs + o[:, None]) * inputs + i[None, :], acc)


class Pulse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, order, bounds):
        tokens, inputs = x.shape
        outputs = weight.shape[1]
        with torch.cuda.device(x.device):
            result = x.new_empty((tokens, outputs))
            grid = (triton.cdiv(tokens, 32), outputs // 128, 4)
            projectTiles[grid](x, weight, order, bounds, result, inputs, outputs, False)
        ctx.save_for_backward(x, weight, order, bounds)
        return result

    @staticmethod
    def backward(ctx, grad):
        x, weight, order, bounds = ctx.saved_tensors
        tokens, inputs = x.shape
        outputs = weight.shape[1]
        dx = dWeight = None
        with torch.cuda.device(x.device):
            grad = grad.contiguous()
            if ctx.needs_input_grad[0]:
                dx = torch.empty_like(x)
                grid = (triton.cdiv(tokens, 32), inputs // 128, 4)
                projectTiles[grid](grad, weight, order, bounds, dx, outputs, inputs, True)
            if ctx.needs_input_grad[1]:
                dWeight = torch.empty_like(weight)
                grid = (inputs // 64, outputs // 64, 4)
                weightTiles[grid](x, grad, order, bounds, dWeight, inputs, outputs)
        return dx, dWeight, None, None


def checkPulse(device):
    """Compare output and both adjoints against a seeded CPU reference."""
    device = torch.device(device)
    generator = torch.Generator().manual_seed(71)
    for dtype in (torch.float32, torch.bfloat16):
        for counts in ((1, 31, 32, 33), (65, 0, 3, 0)):
            routes = torch.tensor([g for g, count in enumerate(counts) for _ in range(count)])
            tokens = len(routes)
            routes = routes[torch.randperm(tokens, generator=generator)]
            x = torch.randn(tokens, 128, generator=generator).to(dtype)
            weight = (torch.randn(4, 256, 128, generator=generator) / 12).to(dtype)
            grad = torch.randn(tokens, 256, generator=generator).to(dtype)
            results = []
            for fast, target in ((False, torch.device("cpu")), (True, device)):
                drive = x.to(target).requires_grad_()
                blocks = weight.to(target).requires_grad_()
                out = pulseLinear(drive, blocks, routes.to(target), fast)
                if fast and device.type == "cuda" and not isinstance(out.grad_fn, Pulse._backward_cls):
                    raise RuntimeError("pulse kernel silently fell back")
                dx, dw = torch.autograd.grad(out, (drive, blocks), grad.to(target))
                results.append((out.detach().cpu(), dx.cpu(), dw.cpu()))
            tol = .008 if dtype == torch.bfloat16 else 2e-5
            torch.testing.assert_close(*results, atol=tol, rtol=tol)
