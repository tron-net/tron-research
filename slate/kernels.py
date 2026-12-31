"""Optional CUDA paths. The reference needs neither a CUDA driver nor Triton."""

import torch

from prototype.flux import affineScan

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


def available(tensor):
    return tensor.is_cuda and triton is not None


if triton is not None:
    @triton.jit
    def compose(a, b, c, d):
        return c*a, c*b+d

    @triton.jit
    def scanTiles(keep, add, start, history, grad, dKeep, dAdd, dStart,
                  length, width: tl.constexpr, reverse: tl.constexpr,
                  rows: tl.constexpr, cols: tl.constexpr):
        lane = tl.program_id(0)*cols + tl.arange(0, cols)
        initial = tl.load(start+lane, lane < width, 0.).to(tl.float32)
        carry = tl.full((cols,), 0., tl.float32) if reverse else initial
        for block in range(0, tl.cdiv(length, rows)):
            t = block*rows + tl.arange(0, rows)
            if reverse:
                t = length-1-t
            index = t[:, None]*width + lane[None, :]
            mask = (t[:, None] >= 0) & (t[:, None] < length) & (lane[None, :] < width)
            if reverse:
                # Adjoint h'[t] = upstream[t] + keep[t+1] h'[t+1].
                a = tl.load(keep+index+width, mask & (t[:, None]+1 < length), 1.)
                b = tl.load(grad+index, mask, 0.)
            else:
                a = tl.load(keep+index, mask, 1.)
                b = tl.load(add+index, mask, 0.)
            k, v = tl.associative_scan((a, b), 0, compose)
            result = k*carry[None, :] + v
            if reverse:
                prior = tl.load(history+index-width, mask & (t[:, None] > 0), 0.)
                prior = tl.where(t[:, None] == 0, initial[None, :], prior)
                tl.store(dKeep+index, result*prior, mask)
                tl.store(dAdd+index, result, mask)
            else:
                tl.store(history+index, result, mask)
            last = tl.arange(0, rows) == rows-1
            carry = tl.sum(tl.where(last[:, None], result, 0.), 0)
        if reverse:
            first = tl.load(keep+lane, lane < width, 0.)
            tl.store(dStart+lane, carry*first, lane < width)

    @triton.jit
    def settlePoint(field, static, dynamic, trace, gain, spin, total,
                    grad, dField, dStatic, dDynamic, dTrace, dGain,
                    count, perPanel: tl.constexpr, lanes: tl.constexpr,
                    reverse: tl.constexpr, block: tl.constexpr):
        i = tl.program_id(0)*block + tl.arange(0, block)
        mask = i < count
        slot = i//perPanel*lanes + i%lanes
        g = tl.load(gain+slot, mask, 0.)
        t = tl.load(trace+i, mask, 0.)
        br = tl.load(dynamic+4*i, mask, 0.).to(tl.float32)
        bi = tl.load(dynamic+4*i+1, mask, 0.).to(tl.float32)
        wr = tl.load(dynamic+4*i+2, mask, 0.).to(tl.float32)
        wi = tl.load(dynamic+4*i+3, mask, 0.).to(tl.float32)
        r = tl.load(static+2*i, mask, 0.).to(tl.float32) - (bi*t-wi)
        s = tl.load(static+2*i+1, mask, 0.).to(tl.float32) + (br*t-wr)
        x = tl.load(field+2*i, mask, 0.) + g*r
        y = tl.load(field+2*i+1, mask, 0.) + g*s
        inv = tl.rsqrt(x*x+y*y+.0625)
        if reverse:
            dx = tl.load(grad+2*i, mask, 0.)
            dy = tl.load(grad+2*i+1, mask, 0.)
            dot = (dx*x+dy*y)*inv*inv
            u = (dx-dot*x)*inv
            v = (dy-dot*y)*inv
            tl.store(dField+2*i, u, mask)
            tl.store(dField+2*i+1, v, mask)
            tl.store(dStatic+2*i, g*u, mask)
            tl.store(dStatic+2*i+1, g*v, mask)
            tl.store(dDynamic+4*i, g*v*t, mask)
            tl.store(dDynamic+4*i+1, -g*u*t, mask)
            tl.store(dDynamic+4*i+2, -g*v, mask)
            tl.store(dDynamic+4*i+3, g*u, mask)
            tl.store(dTrace+i, g*(v*br-u*bi), mask)
            tl.store(dGain+i, u*r+v*s, mask)
        else:
            tl.store(total+2*i, x, mask)
            tl.store(total+2*i+1, y, mask)
            tl.store(spin+2*i, x*inv, mask)
            tl.store(spin+2*i+1, y*inv, mask)

    @triton.jit
    def tapeRead(ring, ids, pos, start, size: tl.constexpr, mask):
        old = tl.load(ring + pos%size, mask & (pos < start), 0).to(tl.int64)
        new = tl.load(ids + pos-start, mask & (pos >= start), 0)
        return tl.where(pos < start, old, new)

    @triton.jit
    def verifySpans(history, ring, ids, output, positions, start, n, size: tl.constexpr,
                    block: tl.constexpr):
        # One lane per (token, age), reducing over verified continuations.
        token = tl.program_id(0)*block + tl.arange(0, block)
        age = tl.arange(0, 16)
        now = token[:, None]+start
        j = tl.load(history+token[:, None]+15-age[None, :], token[:, None] < n, -1)
        ok = (j >= 4) & (now-j < size) & (j+age[None, :] <= now)
        if positions is not None:
            pos = tl.load(positions+token, token < n, 0)
            ok = ok & (age[None, :] <= pos[:, None])
        for offset in range(15):
            active = ok & (offset < age[None, :])
            a = tapeRead(ring, ids, j+offset, start, size, active)
            b = tapeRead(ring, ids, now-age[None, :]+1+offset, start, size, active)
            ok = ok & (a == b)
        best = tl.min(tl.where(ok, age[None, :], 16), 1)
        idx = tl.load(history+token+15-best, (token < n) & (best < 16), -1)
        value = tapeRead(ring, ids, idx+best, start, size, (token < n) & (best < 16))
        tl.store(output+token, tl.where(best < 16, value, -1), token < n)


class Scan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, keep, add, start):
        result = torch.empty_like(add)
        width = start.numel()
        scanTiles[(triton.cdiv(width, 32),)](keep, add, start, result, None, None, None, None,
                                             len(add), width, False, 32, 32)
        ctx.save_for_backward(keep, start, result)
        return result

    @staticmethod
    def backward(ctx, grad):
        keep, start, result = ctx.saved_tensors
        width = start.numel()
        grads = tuple(torch.empty_like(x) for x in (keep, result, start))
        scanTiles[(triton.cdiv(width, 32),)](keep, None, start, result, grad.contiguous(), *grads,
                                             len(result), width, True, 32, 32)
        return grads


def scan(keep, add, start, fast=True):
    if fast and available(keep) and keep.dtype == add.dtype == start.dtype == torch.float32:
        return Scan.apply(keep.contiguous(), add.contiguous(), start.contiguous())
    return affineScan(keep[None], add[None], start[None])[0]


class Settlement(torch.autograd.Function):
    """Fuse the two batched GEMM outputs, trace difference, gate and disk projection."""

    @staticmethod
    def forward(ctx, field, static, dynamic, trace, gain):
        args = tuple(x.contiguous() for x in (field, static, dynamic, trace, gain))
        ctx.save_for_backward(*args)
        spin, total = torch.empty_like(args[0]), torch.empty_like(args[0])
        ctx.mark_non_differentiable(total)  # logging only
        ctx.shape = (trace.numel(), trace[0].numel(), trace.shape[-1])
        settlePoint[(triton.cdiv(trace.numel(), 256),)](
            *args, spin, total, None, None, None, None, None, None, *ctx.shape, False, 256)
        return spin, total

    @staticmethod
    def backward(ctx, grad, unused):
        args = ctx.saved_tensors
        grads = tuple(torch.empty_like(x) for x in args[:-1])
        dGain = torch.empty_like(args[3])
        settlePoint[(triton.cdiv(ctx.shape[0], 256),)](
            *args, None, None, grad.contiguous(), *grads, dGain, *ctx.shape, True, 256)
        return *grads, dGain.sum((1, 2), keepdim=True).unsqueeze(-1)


def spans(history, ring, ids, start, size, positions):
    result = torch.empty_like(ids, memory_format=torch.contiguous_format)
    verifySpans[(triton.cdiv(len(ids), 16),)](
        history, ring, ids.contiguous(), result, positions, start, len(ids), size, 16)
    return result
