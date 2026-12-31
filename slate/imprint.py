"""Finite impulse response over ID counts, with query-independent writes."""

import torch
from torch import nn
from torch.nn import functional as fn


class Imprint(nn.Module):
    def __init__(self, width, mode, span=16):
        super().__init__()
        if mode not in ("uniform", "rhythm", "imprint") or span < 2:
            raise ValueError("invalid impulse filter")
        self.span = span
        # A small fixed slice is sufficient for scalar gates on both controls and Slate.
        self.project = nn.Linear(min(16, width), 2 if mode == "imprint" else 1, bias=False)
        nn.init.zeros_(self.project.weight)
        self.bias = nn.Parameter(torch.tensor(-3.))
        if mode != "uniform":
            self.profile = nn.Parameter(torch.zeros(span))
        else:
            self.register_buffer("profile", torch.zeros(span))

    def forward(self, logP, ids, features, carry, pos, targets):
        """Convolve one-hot input impulses, normalizing only nonempty histories."""
        k = self.span
        gates = self.project(features[:, :self.project.in_features]).float()
        mix = gates[:, 0]+self.bias
        write = gates[:, 1] if gates.size(1) == 2 else torch.zeros_like(mix)
        if carry is None:
            carry = (ids.new_full((k-1,), -1), write.new_zeros(k-1))
        history = torch.cat((carry[0], ids))
        strength = torch.cat((carry[1], write))
        state = None if pos is not None else (
            history[1-k:].detach().clone(), strength[1-k:].detach().clone())
        # lastOnly still writes every input to the delay line.
        count = len(logP)
        recent = history.unfold(0, k, 1)[-count:]
        valid = (recent >= 0) & (recent != 256)
        if pos is not None:
            age = torch.arange(k-1, -1, -1, device=ids.device)
            valid &= age <= pos[-count:, None]
        active = valid.any(1)
        scores = strength.unfold(0, k, 1)[-count:]+self.profile
        weights = scores.masked_fill(~valid, torch.finfo(scores.dtype).min).softmax(1)*valid
        mix = mix[-count:]
        retain = fn.logsigmoid(-mix).masked_fill(~active, 0.)
        inject = fn.logsigmoid(mix)
        if targets is not None:
            mass = (weights*(recent == targets[:, None])).sum(1)
        else:
            mass = torch.zeros_like(logP).scatter_add(1, recent.masked_fill(~valid, 0), weights)
            retain, inject = retain[:, None], inject[:, None]
        logMass = mass.clamp_min(torch.finfo(mass.dtype).tiny).log().masked_fill(mass == 0, -torch.inf)
        result = torch.logaddexp(logP+retain, inject+logMass)
        return result, state, (mix.detach().sigmoid()*active).mean()
