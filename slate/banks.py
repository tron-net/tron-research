"""Strictly past, bounded content routing. One source owns each K/V adjoint."""

import torch

from . import kernels


if kernels.triton is not None:
    import triton
    import triton.language as tl

    @triton.jit
    def readBank(q, cache, bias, pos, output, probabilities, grad, dq, ds,
                 heads: tl.constexpr, span: tl.constexpr, width: tl.constexpr,
                 lanes: tl.constexpr, reverse: tl.constexpr):
        row = tl.program_id(0)
        t, h = row//heads, row%heads
        j = tl.arange(0, span)
        c = tl.arange(0, lanes)
        qi = t*3*heads*width+h*width+c
        ci = ((t+j[:, None])*2*heads+h)*width+c[None, :]
        ok = c < width
        query = tl.load(q+qi, ok, 0.).to(tl.float32)
        key = tl.load(cache+ci, ok[None, :], 0.).to(tl.float32)
        value = tl.load(cache+ci+heads*width, ok[None, :], 0.).to(tl.float32)
        if reverse:
            dy = tl.load(grad+row*width+c, ok, 0.).to(tl.float32)
            p = tl.load(probabilities+row*span+j)
            dp = tl.sum(value*dy[None, :], 1)
            delta = p*(dp-tl.sum(dp*p, 0))
            tl.store(ds+row*span+j, delta)
            tl.store(dq+row*width+c, tl.sum(delta[:, None]*key, 0)*(width**-0.5), ok)
        else:
            scores = tl.sum(key*query[None, :], 1)*(width**-0.5)+tl.load(bias+h*span+j)
            valid = span-j <= tl.load(pos+t)
            scores = tl.where(valid, scores, -float("inf"))
            top = tl.where(tl.load(pos+t) > 0, tl.max(scores, 0), 0.)
            weights = tl.exp(scores-top)
            p = weights/tl.maximum(1., tl.sum(weights, 0))
            tl.store(probabilities+row*span+j, p)
            tl.store(output+row*width+c, tl.sum(p[:, None]*value, 0), ok)

    @triton.jit
    def scatterBank(q, probabilities, grad, ds, dc, length,
                    heads: tl.constexpr, span: tl.constexpr, width: tl.constexpr,
                    lanes: tl.constexpr):
        row = tl.program_id(0)
        h = row%heads
        j = tl.arange(0, span)
        t = row//heads-j
        valid = (t >= 0) & (t < length)
        c = tl.arange(0, lanes)
        mask = valid[:, None] & (c[None, :] < width)
        slot = (t*heads+h)*span+j
        p = tl.load(probabilities+slot, valid, 0.)
        delta = tl.load(ds+slot, valid, 0.)
        query = tl.load(q+(t[:, None]*3*heads+h)*width+c[None, :], mask, 0.).to(tl.float32)
        dy = tl.load(grad+(t[:, None]*heads+h)*width+c[None, :], mask, 0.).to(tl.float32)
        dest = (row*2-h)*width+c
        tl.store(dc+dest, tl.sum(query*delta[:, None], 0)*(width**-0.5), c < width)
        tl.store(dc+dest+heads*width, tl.sum(dy*p[:, None], 0), c < width)


class BankRead(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, cache, bias, pos):
        heads, span = bias.shape
        width = query.size(1)//heads
        ctx.shape = heads, span, width, triton.next_power_of_2(width)
        output = query.new_empty(query.shape)
        probs = bias.new_empty(len(query), heads, span)
        readBank[(len(query)*heads,)](query, cache, bias, pos, output, probs,
                                      None, None, None, *ctx.shape, False)
        ctx.save_for_backward(query, cache, probs)
        return output

    @staticmethod
    def backward(ctx, grad):
        query, cache, probs = ctx.saved_tensors
        grad = grad.contiguous()
        dq = torch.empty_like(grad)
        ds = torch.empty_like(probs)
        dc = torch.empty_like(cache)
        heads = ctx.shape[0]
        readBank[(len(query)*heads,)](query, cache, None, None, None, probs,
                                      grad, dq, ds, *ctx.shape, True)
        scatterBank[(len(cache)*heads,)](query, probs, grad, ds, dc, len(query), *ctx.shape)
        return dq, dc, ds.sum(0), None


def bankRead(query, context, bias, pos, fast):
    heads, span = bias.shape
    width = query.size(1)//heads
    if (fast and kernels.available(query) and query.stride() == (3*query.size(1), 1)
            and context.is_contiguous() and bias.is_contiguous() and not span & (span-1)):
        return BankRead.apply(query, context, bias, pos.contiguous())
    keys, values = context[:-1].view(len(context)-1, 2, heads, width).unbind(1)
    mask = pos[:, None] >= torch.arange(span, 0, -1, device=query.device)
    scores = bias.masked_fill(~mask[:, None], -torch.inf)

    def windows(tensor):
        return tensor.unfold(0, span, 1).transpose(-1, -2)

    return torch.nn.functional.scaled_dot_product_attention(
        query.reshape(len(query), heads, 1, width), windows(keys), windows(values),
        scores[:, :, None].to(query.dtype)).reshape_as(query)
