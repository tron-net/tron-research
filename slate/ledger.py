"""python -m slate.ledger: analytic totals and meta-tensor cross-check."""

import torch

from .model import Slate, sizes


def ledger(config):
    d, l, b, e = config.width, config.layers, config.shore, config.routes
    v, a, h, s = config.vocab, config.codes, config.value, config.stride
    weights = dict(lexicon=v*d, write=l*d*d, clocks=12*l*d, router=l*d*e, laws=l*e*d*b,
                   address=4*a*d, payload=h*d, copy=d+1, monitor=(d+1)*(e+1),
                   readout=d*d if config.readout else 0)
    state = dict(literal=24*config.slots+2*config.ring+120,
                 semantic=a*a*(2*h+65)+4*d, traces=24*l*d)
    # Unpadded forward, v2 scalar allowances plus replay and monitor MACs.
    plane = 2*d*d+2*d*e+12*config.sweeps*d*b+188*d+5*e
    core = l*plane+2*d*(2*a+h)*(1+1/s)+d+6*32+10
    forward = core+2*d*v+5*v+2*d+2*weights["readout"]
    extra = 2*d*h/s+2*d*(e+1)
    return dict(weights=weights, params=sum(weights.values()), state=state,
                stateBytes=sum(state.values()), stateMiB=sum(state.values())/2**20,
                coreMF=core/1e6, forwardMF=forward/1e6, trainMF=3*(forward+extra)/1e6,
                hashBytes=48*v)


if __name__ == "__main__":
    for name, config in sizes.items():
        result = ledger(config)
        with torch.device("meta"):
            model = Slate(config)
            assert sum(p.numel() for p in model.parameters()) == result["params"]
        print(name, result)
    for length in (262144, 1048576, 2097152):
        p = (1-2**-22)**length
        print(length, "ideal 3-bank survival (before expiry)", 1-(1-p)**3,
              "semantic", (1-2**-18)**(length//16))
