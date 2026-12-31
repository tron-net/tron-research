"""Round 13 contracts. Time first, independent batch lanes, no mutable globals."""
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, NamedTuple, Protocol

from torch import Tensor, nn

from .model import SWITCHES, Settings, Tron3

Memory = dict[str, Tensor]
State = tuple[list[tuple[Tensor, Tensor]], Memory]
Stats = dict[str, Tensor]  # detached scalar sums on the input device
REGISTRY = {
    "delta": "tron3.delta.Delta",
    "episodes": "tron3.episodes.Episodes",
    "modulation": "tron3.modulation.Modulation",
    "sleep": "tron3.sleep.Sleep",
    "adaptive": "tron3.routing.Router",
    "sparse": "tron3.routing.Router",
    "workspace": "tron3.routing.Workspace",
}
assert tuple(REGISTRY) == SWITCHES


class Features(NamedTuple):
    """Float32 [T,B,N] unless noted. Lagged features initially zero."""
    address: Tensor  # 16, straight-through one-hot
    write: Tensor  # 16, previous address
    key: Tensor  # 8, unit
    lag: Tensor  # 8, previous key
    value: Tensor  # 16, tanh
    error: Tensor  # 16, value minus previous forecast
    rate: Tensor  # 1, sigmoid
    salience: Tensor  # 1, sigmoid
    reward: Tensor | None  # [T,B], available at end of tick


class Bank(NamedTuple):
    """Pre-write snapshots used only inside a forward pass."""
    slots: Tensor  # [T,B,16,41] key/value/link/salience
    stamp: Tensor  # [T,B,16] int64, zero means vacant
    now: Tensor  # [T,B,1] int64, starts at one


class Read(NamedTuple):
    value: Tensor  # [T,B,16] pre-update
    tail: Memory  # owned keys only, batch first, detached compact clones
    stats: Stats
    bank: Bank | None = None


class Mechanism(nn.Module):
    def forward(self, f: Features, state: Memory, bank: Bank | None = None) -> Read:
        raise NotImplementedError


class Route(NamedTuple):
    value: Tensor  # [T,B,D]
    cost: Tensor  # differentiable scalar
    stats: Stats


@dataclass(frozen=True)
class Run:
    out: Path  # existing run directory
    device: str
    toy: bool
    deadline: float  # absolute time.monotonic()
    seed: int = 11


class Progress(Protocol):
    def __call__(self, stage: str, done: int, total: int, metrics: dict) -> None: ...


class Suite(Protocol):
    def __call__(self, run: Run, tron: Tron3, control: nn.Module, codec: object,
                 progress: Progress) -> dict: ...


Factory = Callable[[Settings], Mechanism]
