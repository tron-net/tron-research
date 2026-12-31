"""Offline CPU check of proxy-size planes on two generated documents."""

import torch

from .data import unpack
from .experiments import grid
from .objective import FieldObjective
from .planar import SlateV4, eventModes


def check(name, cfg):
    torch.manual_seed(17)
    model = SlateV4(cfg)
    x, y, layout = unpack((list(range(96)), [41, 55], 96), cfg.stride, "cpu")
    with torch.no_grad():
        full = model(x, layout=layout)[0]
    out, _, aux, stats = model(x, targets=y, layout=layout, targetOnly=True, deferLoss=True)
    torch.testing.assert_close(out, full.gather(1, y[:, None]).flatten())
    loss = -out.mean()
    if isinstance(aux, FieldObjective):
        aux.backward(loss, 1., stats)
    else:
        (loss+aux).backward()
    if not all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()):
        raise RuntimeError(f"{name}: missing or nonfinite gradient")
    print(name, sum(p.numel() for p in model.parameters()), round(loss.item(), 5),
          {k: round(v.item(), 7) for k, v in stats.items()
           if k.endswith(("Norm", "Weight", "Cos"))}, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    for name, cfg in grid("proxy").items():
        if name in ("default", "fixed", "logicStack", "memColumns", "register", "registerAdaptive", "registerFixed",
                    "latch", *eventModes) or name.startswith(("bank", "duet", "pulse", "fixedNo")):
            check(name, cfg)
