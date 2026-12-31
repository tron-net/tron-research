"""Two persistent opposite-key registers per channel."""

import torch

from . import kernels
from .kernels import scan, triton


if triton is not None:
    import triton.language as tl
    from .kernels import compose

    @triton.jit
    def tileScan(a, b, carry, rows: tl.constexpr):
        k, v = tl.associative_scan((a, b), 0, compose)
        states = k*carry[None, :]+v
        last = tl.arange(0, rows) == rows-1
        return states, tl.sum(tl.where(last[:, None], states, 0.), 0)

    @triton.jit
    def duetTiles(drive, start, pos, history, out, grad, dDrive, dStart, length,
                  width: tl.constexpr, prior: tl.constexpr, mix: tl.constexpr,
                  reverse: tl.constexpr, rows: tl.constexpr, cols: tl.constexpr):
        lane = tl.program_id(0)*cols+tl.arange(0, cols)
        initA = tl.load(start+lane, lane < width, 0.)
        initB = tl.load(start+width+lane, lane < width, 0.)
        ca = tl.full((cols,), 0., tl.float32) if reverse else initA
        cb = tl.full((cols,), 0., tl.float32) if reverse else initB
        # Virtual t=-1 is the incoming state. Prior reads use query t+1.
        for block in range(0, tl.cdiv(length+1, rows)):
            step = block*rows+tl.arange(0, rows)
            t = length-1-step if reverse else step-1
            u = t+1 if prior else t
            valid = (t >= 0) & (t < length)
            mask = valid[:, None] & (lane[None, :] < width)
            readMask = ((u >= 0) & (u < length))[:, None] & (lane[None, :] < width)
            x = t[:, None]*(3*width)+lane[None, :]
            h = t[:, None]*(2*width)+lane[None, :]
            y = u[:, None]*width+lane[None, :]
            qIndex = u[:, None]*(3*width)+2*width+lane[None, :]
            v = tl.load(drive+x, mask, 0.).to(tl.float32)
            k = tl.load(drive+x+width, mask, 0.).to(tl.float32)
            q = tl.load(drive+qIndex, readMask, 0.).to(tl.float32)
            r = tl.sigmoid(q)
            wa = tl.sigmoid(k+1.)
            wb = tl.sigmoid(-k-3.)
            reset = tl.load(pos+t, valid, 1) == 0
            mute = (tl.load(pos+u, (u >= 0) & (u < length), 1) == 0) if prior else (u < 0)
            if reverse:
                # dS[t] = direct[t] + keep[t+1] * dS[t+1].
                hasNext = (t >= -1) & (t+1 < length)
                nk = tl.load(drive+x+4*width, hasNext[:, None] & (lane[None, :] < width), 0.).to(tl.float32)
                cut = tl.load(pos+t+1, hasNext, 1) == 0
                ka = tl.where(hasNext[:, None], tl.where(cut[:, None], 0., 1.-tl.sigmoid(nk+1.)), 1.)
                kb = tl.where(hasNext[:, None], tl.where(cut[:, None], 0., 1.-tl.sigmoid(-nk-3.)), 1.)
                g = tl.load(grad+y, readMask & ~mute[:, None], 0.).to(tl.float32)
                da, ca = tileScan(ka, g*r, ca, rows)
                db, cb = tileScan(kb, g*(1.-r), cb, rows)
                pa = tl.load(history+h-2*width, mask & (t[:, None] > 0), 0.)
                pb = tl.load(history+h-width, mask & (t[:, None] > 0), 0.)
                pa = tl.where(reset[:, None], 0., tl.where(t[:, None] == 0, initA[None, :], pa))
                pb = tl.where(reset[:, None], 0., tl.where(t[:, None] == 0, initB[None, :], pb))
                a = tl.where(t[:, None] == -1, initA[None, :], pa+wa*(v-pa))
                b = tl.where(t[:, None] == -1, initB[None, :], pb+wb*(v-pb))
                dk = da*(v-pa)*wa*(1.-wa)-db*(v-pb)*wb*(1.-wb)
                dv = da*wa+db*wb
                dq = g*r*(1.-r)*(a-b)
                if mix:
                    dv += g*r*q
                    dq += g*v*r*(1.+q*(1.-r))
                tl.store(dDrive+x, dv, mask)
                tl.store(dDrive+x+width, dk, mask)
                tl.store(dDrive+qIndex, dq, readMask)
            else:
                ka = tl.where(mask, tl.where(reset[:, None], 0., 1.-wa), 1.)
                kb = tl.where(mask, tl.where(reset[:, None], 0., 1.-wb), 1.)
                a, ca = tileScan(ka, wa*v, ca, rows)
                b, cb = tileScan(kb, wb*v, cb, rows)
                tl.store(history+h, a, mask)
                tl.store(history+h+width, b, mask)
                result = b+r*(a-b)
                if mix:
                    result += r*q*v
                tl.store(out+y, tl.where(mute[:, None], 0., result), readMask)
        if reverse:
            tl.store(dStart+lane, ca, lane < width)
            tl.store(dStart+width+lane, cb, lane < width)


class Duet(torch.autograd.Function):
    @staticmethod
    def forward(ctx, drive, start, pos, mode):
        width = start.size(1)
        history = start.new_empty(len(drive), 2, width)
        out = drive.new_empty(len(drive), width)
        ctx.shape = (len(drive), width, mode == "duetPrior", mode == "duet")
        ctx.grid = (triton.cdiv(width, 16),)
        duetTiles[ctx.grid](drive, start, pos, history, out, None, None, None,
                            *ctx.shape, False, 32, 16, num_warps=2)
        ctx.save_for_backward(drive, start, pos, history)
        carry = history[-1].clone()
        ctx.mark_non_differentiable(carry)
        return out, carry

    @staticmethod
    def backward(ctx, grad, unused):
        drive, start, pos, history = ctx.saved_tensors
        dDrive, dStart = torch.empty_like(drive), torch.empty_like(start)
        duetTiles[ctx.grid](drive, start, pos, history, None, grad.contiguous(), dDrive, dStart,
                            *ctx.shape, True, 32, 16, num_warps=2)
        return dDrive, dStart, None, None


def duetRead(drive, start, pos, mode, fast=True):
    if (fast and kernels.available(drive) and start.dtype == torch.float32
            and drive.dtype in (torch.float32, torch.bfloat16)):
        if pos is None:
            pos = torch.ones(len(drive), device=drive.device, dtype=torch.int32)
        return Duet.apply(drive.contiguous(), start.contiguous(), pos.contiguous(), mode)
    value, key, query = drive.float().chunk(3, -1)
    write = torch.stack((key+1, -key-3), 1).sigmoid()
    keep = 1-write
    if pos is not None:
        keep = keep.masked_fill((pos == 0)[:, None, None], 0.)
    history = scan(keep, write*value[:, None], start, False)
    states = history
    if mode == "duetPrior":
        states = torch.cat((start[None], history[:-1]))
        if pos is not None:
            states = states.masked_fill((pos == 0)[:, None, None], 0.)
    near, far = states.unbind(1)
    read = query.sigmoid()
    out = far+read*(near-far)
    if mode == "duet":
        out = out+read*query*value
    return out.to(drive.dtype), history[-1].detach().clone()
