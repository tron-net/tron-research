"""Signed connections with a hard eight-step refractory period."""

import numpy as np
import torch

from .kernels import triton


def asArray(tensor):
    return tensor.detach().float().cpu().numpy()


class RootReference(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, gate, trigger, memory, reset):
        local, signal, score = map(asArray, (value, gate, trigger))
        state = asArray(memory).copy()
        connection, clock = state
        cuts = reset.cpu().numpy()
        signs = np.sign(local)
        prior = np.empty_like(local)
        free = np.empty_like(local, dtype=bool)
        writes = score > .5
        for t in range(len(local)):
            if cuts[t]:
                state.fill(0)
            prior[t] = connection
            free[t] = clock == 0
            writes[t] &= free[t]
            np.copyto(connection, signs[t], where=writes[t])
            np.maximum(clock - 1, 0, out=clock)
            clock[writes[t]] = 8
        ctx.save_for_backward(value, gate, trigger, reset)
        ctx.history = prior, free, writes, signs
        carry = torch.from_numpy(state).to(memory.device)
        ctx.mark_non_differentiable(carry)
        return torch.from_numpy(local + prior * signal).to(value), carry

    @staticmethod
    def backward(ctx, grad, unused):
        value, gate, trigger, reset = ctx.saved_tensors
        prior, free, writes, signs = ctx.history
        cuts = reset.cpu().numpy()
        upstream = asArray(grad)
        direct = upstream * asArray(gate)
        dValue = upstream.copy()
        dTrigger = np.empty_like(upstream)
        future = np.zeros(value.size(1), dtype=np.float32)
        for t in reversed(range(len(value))):
            dValue[t] += writes[t] * future
            dTrigger[t] = free[t] * future * (signs[t] - prior[t])
            future[writes[t]] = 0
            future += direct[t]
            if cuts[t]:
                future.fill(0)
        return (torch.from_numpy(dValue).to(value), torch.from_numpy(upstream * prior).to(gate),
                torch.from_numpy(dTrigger).to(trigger), None, None)


def rootRead(value, gate, trigger, memory, reset, fast=True):
    """Read value + gate * prior before writing sign(value) on a free trigger > .5.

    Reset clears both rows before reading. Carry is detached float32. The sign
    and free threshold have identity STEs, but clock decisions are constant.
    """
    length, width = value.shape
    if gate.shape != value.shape or trigger.shape != value.shape or memory.shape != (2, width):
        raise ValueError("expected three [T,H] inputs and [2,H] memory")
    if memory.dtype != torch.float32 or any(
            x.dtype not in (torch.float32, torch.bfloat16) for x in (value, gate, trigger)):
        raise TypeError("expected fp32 memory and fp32 or bf16 signals")
    if reset is None:
        reset = torch.zeros(length, dtype=torch.bool, device=value.device)
    if reset.shape != (length,) or reset.dtype != torch.bool:
        raise ValueError("reset must be a bool vector of length T")
    if any(x.device != value.device for x in (gate, trigger, memory, reset)):
        raise ValueError("root inputs must share a device")
    if fast and value.is_cuda:
        if triton is None:
            raise RuntimeError("CUDA rootRead requires Triton")
        return RootFused.apply(*(x.contiguous() for x in (value, gate, trigger, memory, reset)))
    return RootReference.apply(value, gate, trigger, memory, reset)


if triton is not None:
    import triton.language as tl

    @triton.jit
    def rootForward(value, gate, trigger, memory, reset, output, carry, prior, status,
                    length, width: tl.constexpr, cols: tl.constexpr):
        lane = tl.program_id(0) * cols + tl.arange(0, cols)
        valid = lane < width
        connection = tl.load(memory + lane, valid, 0.)
        clock = tl.load(memory + width + lane, valid, 0.)
        for t in range(length):
            offset = t * width + lane
            cut = tl.load(reset + t) != 0
            connection = tl.where(cut, 0., connection)
            clock = tl.where(cut, 0., clock)
            local = tl.load(value + offset, valid, 0.).to(tl.float32)
            signal = tl.load(gate + offset, valid, 0.).to(tl.float32)
            score = tl.load(trigger + offset, valid, 0.).to(tl.float32)
            free = clock == 0.
            write = free & (score > .5)
            tl.store(output + offset, local + signal * connection, valid)
            tl.store(prior + offset, connection, valid)
            # 0 locked, 1 free but skipped, 2 written.
            tl.store(status + offset, free.to(tl.int32) + write.to(tl.int32), valid)
            sign = tl.where(local > 0., 1., tl.where(local < 0., -1., 0.))
            connection = tl.where(write, sign, connection)
            clock = tl.where(write, 8., tl.maximum(clock - 1., 0.))
        tl.store(carry + lane, connection, valid)
        tl.store(carry + width + lane, clock, valid)

    @triton.jit
    def rootBackward(value, gate, reset, prior, status, grad, dValue, dGate, dTrigger,
                     length, width: tl.constexpr, cols: tl.constexpr):
        lane = tl.program_id(0) * cols + tl.arange(0, cols)
        valid = lane < width
        future = tl.full((cols,), 0., tl.float32)
        for step in range(length):
            t = length - 1 - step
            offset = t * width + lane
            cut = tl.load(reset + t) != 0
            local = tl.load(value + offset, valid, 0.).to(tl.float32)
            signal = tl.load(gate + offset, valid, 0.).to(tl.float32)
            connection = tl.load(prior + offset, valid, 0.)
            action = tl.load(status + offset, valid, 0)
            upstream = tl.load(grad + offset, valid, 0.).to(tl.float32)
            sign = tl.where(local > 0., 1., tl.where(local < 0., -1., 0.))
            tl.store(dValue + offset, upstream + tl.where(action == 2, future, 0.), valid)
            tl.store(dGate + offset, upstream * connection, valid)
            tl.store(dTrigger + offset, tl.where(action != 0, future * (sign - connection), 0.), valid)
            future = tl.where(cut, 0., upstream * signal + tl.where(action == 2, 0., future))


class RootFused(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, gate, trigger, memory, reset):
        output = torch.empty_like(value)
        carry = torch.empty_like(memory)
        prior = torch.empty_like(value, dtype=torch.float32)
        status = torch.empty_like(value, dtype=torch.uint8)
        ctx.grid = (triton.cdiv(value.size(1), 32),)
        ctx.triggerType = trigger.dtype
        rootForward[ctx.grid](value, gate, trigger, memory, reset, output, carry, prior, status,
                              *value.shape, 32, num_warps=1, enable_fp_fusion=False)
        ctx.save_for_backward(value, gate, reset, prior, status)
        ctx.mark_non_differentiable(carry)
        return output, carry

    @staticmethod
    def backward(ctx, grad, unused):
        value, gate, reset, prior, status = ctx.saved_tensors
        dValue, dGate = torch.empty_like(value), torch.empty_like(gate)
        dTrigger = torch.empty_like(value, dtype=ctx.triggerType)
        rootBackward[ctx.grid](value, gate, reset, prior, status, grad.contiguous(),
                               dValue, dGate, dTrigger, *value.shape, 32,
                               num_warps=1, enable_fp_fusion=False)
        return dValue, dGate, dTrigger, None, None


@torch.enable_grad()
def checkRoot(device):
    """Require exact CPU parity, including the reverse scan and both carry rows."""
    device = torch.device(device)
    rng = torch.Generator().manual_seed(812)
    shape = (73, 47)
    memory = torch.stack((torch.randint(-1, 2, (47,), generator=rng),
                          torch.randint(0, 9, (47,), generator=rng))).float()
    cuts = torch.zeros(shape[0], dtype=torch.bool)
    cuts[[15, 16, 51]] = True
    for dtype in (torch.float32, torch.bfloat16):
        samples = torch.randn(4, *shape, generator=rng).to(dtype)
        samples[0, ::9, ::3] = 0
        samples[2, ::5] = .5
        for reset in (None, cuts):
            results = []
            for target, fast in ((torch.device("cpu"), False), (device, True)):
                inputs = [x.to(target).requires_grad_() for x in samples[:3]]
                output, carry = rootRead(*inputs, memory.to(target),
                                         None if reset is None else reset.to(target), fast)
                if target.type == "cuda" and not isinstance(output.grad_fn, RootFused._backward_cls):
                    raise AssertionError("rootRead did not dispatch to Triton")
                if carry.requires_grad:
                    raise AssertionError("carry must be detached")
                grads = torch.autograd.grad(output, inputs, samples[3].to(target))
                results.append(tuple(x.detach().cpu() for x in (output, carry, *grads)))
            torch.testing.assert_close(*results, atol=0, rtol=0)
