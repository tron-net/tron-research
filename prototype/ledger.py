"""Reproduce the design tables without dependencies, data, or model allocation."""

from dataclasses import dataclass
from math import exp, log1p


@dataclass(frozen=True)
class Shape:
    width: int
    layers: int
    shore: int
    routes: int


sizes = {
    "proxy": Shape(512, 8, 128, 64),
    "small": Shape(1024, 16, 256, 88),
    "large": Shape(2048, 24, 256, 148),
}
vocab, clocks, address, value = 16384, 6, 512, 128
copySlots, stride, mib = 2**22, 16, 2**20
lengths = (2**18, 2**20)
hourCost = {"L4": 0.70 * 95, "G7e": 2.80 * 95}


def layerCounts(shape):
    d, n, b, e = shape.width, shape.layers, shape.shore, shape.routes
    assert d % (2 * b) == 0
    return dict(write=n*d*d, gateMix=n*2*clocks*d, router=n*d*e, laws=n*e*d*b)


def counts(shape):
    d = shape.width
    return dict(lexicon=vocab*d, **layerCounts(shape), keys=4*address*d,
                payload=value*d, copy=d+1)


def estimate(shape, sweeps=2):
    d, n, b, e = shape.width, shape.layers, shape.shore, shape.routes
    parts = counts(shape)
    active = sum(parts.values()) - parts["laws"] + n*d*b
    scan = 2*d*d + 2*d*e
    bonds = 12*sweeps*d*b
    other = (20*clocks+32+18*sweeps)*d + 5*e
    memory = 2*d*(2*address+value)*(1+1/stride)
    prefill = n*(scan+bonds+other)+memory
    forward = prefill+2*d*vocab+5*vocab+2*d
    # Reuse payload projection in transpose. Keep all controllers in fp16.
    packed = parts["lexicon"]+parts["write"]+parts["laws"]+parts["payload"]
    controls = sum(parts.values())-packed
    resident = packed*9/16 + 2*controls
    state = (2*copySlots*16+address**2*(value*2+1/8)
             +4*n*clocks*d+4*d+32)
    # One read per direction per sweep, six real matvecs fused in a direction.
    traffic = (parts["lexicon"]+parts["write"]+2*sweeps*n*d*b
               +parts["payload"]*(1+1/stride))*9/16
    traffic += 2*(controls-parts["keys"]+parts["keys"]/2*(1+1/stride))
    traffic += 8*n*clocks*d + 64*n*d + 4096
    return dict(active=active, prefill=prefill, forward=forward, train=3*forward,
                weightsMiB=resident/mib, stateMiB=state/mib,
                appMiB=(resident+state)/mib+512, trafficMB=traffic/1e6)


def speed(shape, bandwidth, prefillRate, overhead):
    stats = estimate(shape)
    return (1000/(stats["trafficMB"]/bandwidth+overhead),
            *(t*stats["prefill"]/(prefillRate*1e12) for t in lengths))


def survival(writes, slots):
    return exp(writes*log1p(-1/slots))


def budget(l4=0, g7=0):
    return round(l4*hourCost["L4"]+g7*hourCost["G7e"], 2)


def showTables():
    for name, shape in sizes.items():
        parts = counts(shape)
        print(name, parts, sum(parts.values()))
        print({key: round(val, 4) for key, val in estimate(shape).items()})
        for label, device in [("Mac", (20, .25, 2)), ("L4", (90, 3, 1))]:
            print(label, "tok/s, seconds:", *(round(v, 2) for v in speed(shape, *device)))
        print("R1,R2,R4 forward MF", [estimate(shape, r)["forward"]/1e6 for r in (1,2,4)])
        print("GQA KV GiB", [4*shape.layers*(shape.width//4)*t/2**30 for t in lengths])
        print("1B tokens at 5 effective TF/s: hours, INR",
              estimate(shape)["train"]*1e9/5e12/3600,
              budget(estimate(shape)["train"]*1e9/5e12/3600))
    for t in lengths:
        p = survival(t, copySlots)
        print(t, "one, either, semantic, slow retention", p, 1-(1-p)**2,
              survival(t//stride, address**2), survival(t, 2**20))
    for hours in (2, 4, 6, 8, 10, 12, 16, 18, 20, 24, 30, 36, 40, 48, 60, 72, 80, 90):
        print(hours, "L4 h:", budget(hours))
    print("19 months", 19*70*95, "balance", (7900-19*70)*95)


if __name__ == "__main__":
    showTables()
