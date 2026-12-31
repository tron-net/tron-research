"""Exact integer matrix-MAC ledger for the Round 20 default execution path."""
from fractions import Fraction


def macs(d, layers, context, vocab, inner, arm, side=None):
    common = d * vocab + d * d
    if arm == 'T3':
        return Fraction(common) + Fraction(60*layers + 31, 4)*d*d + 136*d
    if isinstance(inner, int):
        inner = [inner]*layers
    if len(inner) != layers:
        raise ValueError('one feed-forward width required per layer')
    result = Fraction(common + sum(4*d*d + 2*d*i + d*(context+1) for i in inner))
    if arm == 'H':
        if side is None:
            raise ValueError('side width required')
        s = side
        result += 2*d*s + Fraction(153, 4)*s*s + 152*s + Fraction(196*s + 2*(2*64**2 + 64*32), 32)
    elif arm != 'P':
        raise ValueError(arm)
    return result


def audit(stage):
    d, layers, context, side = (stage[k] for k in ('d', 'layers', 'context', 'side'))
    values = {arm: 6*macs(d, layers, context, stage['vocab'], stage['p_inner'] if arm == 'P' else stage['h_inner'], arm, side) for arm in ('P','H','T3')}
    spread = (max(values.values())-min(values.values()))/min(values.values())
    if spread > Fraction(1, 10000):
        raise ValueError(f'Round 20 FLOP spread exceeds 0.01%: {float(spread):.8%}')
    return values
