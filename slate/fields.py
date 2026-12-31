"""Source-block sparse planar transmission. The reference never builds N by N."""

import torch

from . import kernels


def delayMix(context, taps, pos=None, fast=True):
    """taps[0] sees t-1. Last row of context is never a source in this tile."""
    k = len(taps)
    if (fast and kernels.available(context) and k <= 16
            and context.dtype == taps.dtype == torch.float32):
        return DelayMix.apply(context.contiguous(), taps.contiguous(), None if pos is None else pos.contiguous())
    windows = context[:-1].unfold(0, k, 1).transpose(1, 2)
    if pos is not None:
        delay = torch.arange(k, 0, -1, device=context.device)
        windows = windows.masked_fill((pos[:, None] < delay)[:, :, None], 0.)
    return (windows*taps.flip(0)).sum(1)


if kernels.triton is not None:
    import triton
    import triton.language as tl

    @triton.jit
    def readTiles(field, prior, gate, bridge, reset, output, grad, df, dp, dg,
                  count, width: tl.constexpr, stride: tl.constexpr,
                  reverse: tl.constexpr, block: tl.constexpr):
        i = tl.program_id(0)*block + tl.arange(0, block)
        valid = i < count
        row = i // width
        active = valid
        if reset is not None:
            active = valid & (tl.load(reset+row, valid, 0) == 0)
        value = tl.load(field+i, valid, 0.) + tl.load(prior+i, active, 0.)
        if bridge is not None:
            value += tl.load(bridge+i, valid, 0.)
        g = tl.load(gate+row*stride+i%width, valid, 0.)
        s = tl.sigmoid(g)
        if reverse:
            dy = tl.load(grad+i, valid, 0.)
            dv = dy*g*s
            tl.store(df+i, dv, valid)
            tl.store(dp+i, tl.where(active, dv, 0.), valid)
            tl.store(dg+i, dy*value*s*(1.+g*(1.-s)), valid)
        else:
            tl.store(output+i, g*s*value, valid)

    @triton.jit
    def delayTiles(context, taps, pos, output, grad, partial,
                   length, width: tl.constexpr, depth: tl.constexpr, reverse: tl.constexpr,
                   rows: tl.constexpr, cols: tl.constexpr):
        # Forward owns a tile of destinations. Reverse owns a tile of sources,
        # so overlapping windows need neither atomics nor a T x K x D buffer.
        block = tl.program_id(0)
        t = block*rows + tl.arange(0, rows)
        c = tl.program_id(1)*cols + tl.arange(0, cols)
        index = t[:, None]*width + c[None, :]
        count = length+depth if reverse else length
        valid = (t[:, None] < count) & (c[None, :] < width)
        if reverse:
            source = tl.load(context+index, valid, 0.)
        total = tl.full((rows, cols), 0., tl.float32)
        for i in tl.static_range(depth):
            age = i+1
            dst = t-depth+age if reverse else t
            inside = (dst >= 0) & (dst < length)
            if pos is not None:
                inside = inside & (tl.load(pos+dst, inside, 0) >= age)
            mask = inside[:, None] & (c[None, :] < width)
            weight = tl.load(taps+i*width+c, c < width, 0.)
            if reverse:
                value = tl.load(grad+dst[:, None]*width+c[None, :], mask, 0.)
                dw = tl.sum(source*value, 0)
                tl.store(partial+(block*depth+i)*width+c, dw, c < width)
            else:
                value = tl.load(context+index+(depth-age)*width, mask, 0.)
            total += value*weight[None, :]
        tl.store(output+index, total, valid)

    @triton.jit
    def clockPoint(field, decay, reset, keep, add, dKeep, dAdd, dField, dDecay,
                   count, sourceStride, stride, width: tl.constexpr, event: tl.constexpr,
                   register: tl.constexpr,
                   reverse: tl.constexpr, block: tl.constexpr):
        i = tl.program_id(0)*block+tl.arange(0, block)
        mask = i < count
        t = i//width
        j = tl.load(field+t*sourceStride+i%width, mask, 0.)
        logit = tl.load(decay+t*stride+i%width, mask, 0.)
        if register:
            logit -= 1.
        r = tl.sigmoid(logit)
        if event:
            inv = 1./(j*j+.01)
            amplitude = j*j*inv
        else:
            amplitude = 1.
        rate = r*amplitude
        if reverse:
            dk = tl.load(dKeep+i, mask, 0.)
            if reset is not None:
                dk = tl.where(tl.load(reset+t, mask, 0), 0., dk)
            da = tl.load(dAdd+i, mask, 0.)
            dr = da*j-dk
            dj = da*rate
            if event:
                dj += dr*r*.02*j*inv*inv
            tl.store(dField+i, dj, mask)
            tl.store(dDecay+i, dr*rate*(1.-r), mask)
        else:
            carry = 1.-rate
            if reset is not None:
                carry = tl.where(tl.load(reset+t, mask, 0), 0., carry)
            tl.store(keep+i, carry, mask)
            tl.store(add+i, rate*j, mask)

    @triton.jit
    def fieldBlocks(z, sites, pulse, gain, result, grad, dz, dp, dg,
                    stride, n: tl.constexpr, k: tl.constexpr, cols: tl.constexpr,
                    channels: tl.constexpr, block: tl.constexpr,
                    signed: tl.constexpr, reverse: tl.constexpr):
        slot = tl.program_id(0)
        t = slot // k
        i = tl.load(sites+slot).to(tl.int32)
        lane = tl.arange(0, block)
        mask = lane < channels
        src = (t*n+i)*channels + lane
        raw = tl.load(z+t*stride+i*channels+lane, mask, 0.)
        q = 2.*tl.sigmoid(2.*raw)-1.
        p = tl.load(pulse+slot)
        g = tl.load(gain+slot)
        if reverse:
            direct = tl.load(grad+src, mask, 0.)
            lateral = tl.full((block,), 0., tl.float32)
        else:
            tl.atomic_add(result+src, p*q, mask)
        for edge in tl.static_range(4):
            if edge == 0:
                offset = -cols
                valid = i >= cols
            elif edge == 1:
                offset = -1
                valid = i % cols != 0
            elif edge == 2:
                offset = 1
                valid = i % cols != cols-1
            else:
                offset = cols
                valid = i < n-cols
            dst = src+offset*channels
            factor = -.25 if signed and edge < 2 else .25
            if reverse:
                lateral += factor*tl.load(grad+dst, valid & mask, 0.)
            else:
                tl.atomic_add(result+dst, factor*g*q, valid & mask)
        if reverse:
            # Unique top-k indices make the adjoint a gather, with no races.
            tl.store(dz+src, (p*direct+g*lateral)*(1.-q*q), mask)
            tl.store(dp+slot, tl.sum(q*direct, 0))
            tl.store(dg+slot, tl.sum(q*lateral, 0))


class BridgeRead(torch.autograd.Function):
    @staticmethod
    def forward(ctx, field, prior, gate, bridge, reset):
        ctx.save_for_backward(field, prior, gate, bridge, reset)
        ctx.shape = (field.numel(), field.size(1), gate.stride(0))
        result = torch.empty_like(field)
        readTiles[(triton.cdiv(field.numel(), 256),)](
            field, prior, gate, bridge, reset, result, None, None, None, None, *ctx.shape, False, 256)
        return result

    @staticmethod
    def backward(ctx, grad):
        df, dp, dg = (torch.empty_like(grad, memory_format=torch.contiguous_format) for _ in range(3))
        readTiles[(triton.cdiv(grad.numel(), 256),)](
            *ctx.saved_tensors, None, grad.contiguous(), df, dp, dg, *ctx.shape, True, 256)
        return df, dp, dg, df if ctx.saved_tensors[3] is not None else None, None


def bridgeRead(field, prior, gate, bridge, reset, fast=True):
    if (fast and kernels.available(field) and gate.stride(1) == 1
            and all(t.dtype == torch.float32 for t in (field, prior, gate))
            and field.is_contiguous() and prior.is_contiguous()
            and (bridge is None or (bridge.dtype == torch.float32 and bridge.is_contiguous()))
            and (reset is None or reset.is_contiguous())):
        return BridgeRead.apply(field, prior, gate, bridge, reset)
    if reset is not None:
        prior = prior.masked_fill(reset[:, None], 0.)
    value = field+prior
    return torch.nn.functional.silu(gate)*(value if bridge is None else value+bridge)


class DelayMix(torch.autograd.Function):
    @staticmethod
    def forward(ctx, context, taps, pos):
        ctx.save_for_backward(context, taps, pos)
        length = len(context)-len(taps)
        width = context.size(1)
        result = context.new_empty(length, width)
        delayTiles[(triton.cdiv(length, 32), triton.cdiv(width, 32))](
            context, taps, pos, result, None, None, length, width, len(taps), False, 32, 32)
        return result

    @staticmethod
    def backward(ctx, grad):
        context, taps, pos = ctx.saved_tensors
        width = context.size(1)
        blocks = triton.cdiv(len(context), 32)
        partial = taps.new_empty(blocks, *taps.shape)
        dx = torch.empty_like(context)
        delayTiles[(blocks, triton.cdiv(width, 32))](
            context, taps, pos, dx, grad.contiguous(), partial, len(grad), width, len(taps), True, 32, 32)
        return dx, partial.sum(0), None


class Clock(torch.autograd.Function):
    @staticmethod
    def forward(ctx, field, decay, reset, event, register):
        ctx.save_for_backward(field, decay, reset)
        ctx.shape = (field.numel(), field.stride(0), decay.stride(0), field.size(1), event, register)
        keep, add = field.new_empty(field.shape), field.new_empty(field.shape)
        clockPoint[(triton.cdiv(field.numel(), 256),)](
            field, decay, reset, keep, add, None, None, None, None, *ctx.shape, False, 256)
        return keep, add

    @staticmethod
    def backward(ctx, dKeep, dAdd):
        field, decay, reset = ctx.saved_tensors
        dj, dd = field.new_empty(field.shape), field.new_empty(field.shape)
        clockPoint[(triton.cdiv(field.numel(), 256),)](
            field, decay, reset, None, None, dKeep.contiguous(), dAdd.contiguous(), dj, dd,
            *ctx.shape, True, 256)
        return dj, dd, None, None, None


def coefficients(field, decay, reset, mode, fast=True, register=False):
    if (fast and kernels.available(field) and mode != "dual" and field.stride(1) == 1
            and field.dtype == decay.dtype == torch.float32 and decay.stride(1) == 1):
        keep, add = Clock.apply(field, decay, None if reset is None else reset.contiguous(),
                                mode == "event", register)
        return keep[:, None], add[:, None]
    rate = (decay-1. if register else decay).sigmoid()
    if mode == "event":
        power = field.square()
        rate = rate*(power/(power+.01))
    rates = torch.stack((rate, rate/64), 1) if mode == "dual" else rate[:, None]
    keep = 1-rates
    if reset is not None:
        keep = keep.masked_fill(reset[:, None, None], 0.)
    return keep, rates*field[:, None]


class FieldBlocks(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z, sites, pulse, gain, cols, signed):
        ctx.save_for_backward(z, sites, pulse, gain)
        ctx.shape = (z.stride(0), z.size(1), sites.size(1), cols, z.size(2),
                     triton.next_power_of_2(z.size(2)), signed)
        result = torch.zeros_like(z, memory_format=torch.contiguous_format)
        fieldBlocks[(sites.numel(),)](z, sites, pulse, gain, result, None, None, None, None,
                                      *ctx.shape, False, num_warps=1)
        return result

    @staticmethod
    def backward(ctx, grad):
        z, sites, pulse, gain = ctx.saved_tensors
        dz = torch.zeros_like(z, memory_format=torch.contiguous_format)
        dp, dg = torch.empty_like(pulse), torch.empty_like(gain)
        fieldBlocks[(sites.numel(),)](z, sites, pulse, gain, None, grad.contiguous(), dz, dp, dg,
                                      *ctx.shape, True, num_warps=1)
        return dz, None, dp, dg, None, None


def transmit(z, sites, pulse, gain, rows, cols, mode, fast=True):
    if (fast and kernels.available(z) and mode != "isolated"
            and z.dtype == pulse.dtype == gain.dtype == torch.float32
            and z.stride(2) == 1 and z.stride(1) == z.size(2)):
        return FieldBlocks.apply(z, sites.contiguous(), pulse.contiguous(), gain.contiguous(),
                                 cols, mode == "transport")
    indices = sites[..., None].expand(-1, -1, z.size(-1))
    q = z.gather(1, indices).tanh()
    result = torch.zeros_like(z, memory_format=torch.contiguous_format)
    result.scatter_add_(1, indices, q*pulse[..., None])
    if mode == "isolated":
        return result
    flow = q*gain[..., None]*.25
    if fast and rows == cols == 2 and mode != "transport" and not z.is_cuda:
        # Every corner has one vertical and one horizontal neighbor.
        for bit in (2, 1):
            result.scatter_add_(1, (sites ^ bit)[..., None].expand_as(q), flow)
        return result
    for offset, valid in ((-cols, sites >= cols), (cols, sites < (rows-1)*cols),
                          (-1, sites % cols != 0), (1, sites % cols != cols-1)):
        dest = (indices+offset).clamp(0, rows*cols-1)
        signed = -flow if mode == "transport" and offset < 0 else flow
        result.scatter_add_(1, dest, signed*valid[..., None])
    return result
