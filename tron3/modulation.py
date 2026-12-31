"""Reward-modulated eligibility trace and plastic read channel."""
import torch

from .interfaces import Features, Memory, Mechanism, Bank, Read, Settings
from mind.model import advance, previous


class Modulation(Mechanism):
    def __init__(self, c: Settings):
        super().__init__()
        self.c = c

    def forward(self, f: Features, state: Memory, bank: Bank | None = None) -> Read:
        value = f.value.float()
        t, b, d = value.shape
        state = {} if state is None else state
        initial_e = state.get("eligibility")
        initial_e = (
            value.new_zeros(b, d)
            if initial_e is None
            else initial_e.to(device=value.device, dtype=torch.float32)
        )
        initial_p = state.get("plastic")
        initial_p = (
            value.new_zeros(b, d)
            if initial_p is None
            else initial_p.to(device=value.device, dtype=torch.float32)
        )
        if t == 0:
            tail = {
                "eligibility": initial_e.detach().clone().contiguous(),
                "plastic": initial_p.detach().clone().contiguous(),
            }
            stats = {
                "trace_abs": value.new_zeros(()).detach(),
                "modulation_abs": value.new_zeros(()).detach(),
                "plastic_change": value.new_zeros(()).detach(),
            }
            return Read(value.new_empty((0, b, d)), tail, stats)

        lag = f.lag.float().repeat(1, 1, 2)
        key = f.key.float().repeat(1, 1, 2)
        u = lag * value

        trace = advance(torch.full_like(u, 0.9), 0.1 * u, initial_e)
        prior_trace = previous(initial_e, trace)
        if f.reward is not None:
            modulation = torch.tanh(f.reward[..., None].float())
        else:
            modulation = torch.tanh(f.error.float())

        plastic = advance(
            torch.full_like(u, 0.995),
            0.005 * modulation * prior_trace,
            initial_p,
        )
        prior_plastic = previous(initial_p, plastic)
        out = key * prior_plastic
        tail = {
            "eligibility": trace[-1].detach().clone().contiguous(),
            "plastic": plastic[-1].detach().clone().contiguous(),
        }
        stats = {
            "trace_abs": trace.abs().sum().detach(),
            "modulation_abs": modulation.abs().sum().detach(),
            "plastic_change": (plastic - prior_plastic).abs().sum().detach(),
        }
        return Read(out, tail, stats)
