"""Seeded streams of (sensor, observed symbol/action, signed feedback)."""
import torch
from torch import nn
from torch.nn import functional as F

TASKS = ("binding", "correction", "reversal")
ARMS = ("tron", "additive", "window", "full", "gru")


def episodes(task, seed, batch, device, gap=None):
    """Four protected keys among eight. Query all four in independent order.

    Training mixes recent and remote evidence. Evaluation inserts exactly
    gap interfering events between the final evidence block and the queries.
    """
    g = torch.Generator(device=device).manual_seed(seed)

    def draw(n, length):
        return torch.randint(n, (length, batch), generator=g, device=device)

    def shuffle(n):
        return torch.rand(n, batch, generator=g, device=device).argsort(0)

    keys = shuffle(8)
    focus, others = keys.chunk(2)
    n = 28 if gap is None else 12 + gap
    k = others.gather(0, draw(4, n))
    classes = 2 if task == "reversal" else 8
    labels = draw(classes, n)
    truth = draw(classes, 4)
    stale = (truth + 1 + draw(classes - 1, 4)) % classes
    if task == "reversal":
        # Independent switches prevent predicting the new preference simply
        # by inverting the old one. Both histories occur in train and test.
        stale = torch.where(draw(2, 4).bool(), truth, stale)
    lanes = torch.arange(batch, device=device)
    end = torch.full_like(lanes, 12)
    if gap is None:
        end += 16 * draw(2, 1)[0]
    # Randomize observation order independently on each pass.
    for i in range(3):
        if i < 2 and task == "binding":
            continue
        order = shuffle(4)
        tick = end + torch.arange(4, device=device)[:, None] - 12 + i * 4
        k[tick, lanes] = focus.gather(0, order)
        labels[tick, lanes] = (truth if i == 2 else stale).gather(0, order)
    order = shuffle(4)
    query = focus.gather(0, order)
    target = truth.gather(0, order)
    if task == "reversal":
        actions = draw(2, n)
        reward = 2 * (actions == labels).float() - 1
    else:
        actions, reward = labels, torch.zeros_like(labels)
    observations = torch.cat((F.one_hot(actions, 8), reward[..., None]), -1)
    x = torch.cat((F.one_hot(torch.cat((k, query)), 8),
                   F.pad(observations, (0, 0, 0, 0, 0, 4))), -1).float()
    return x, target


class Transformer(nn.Module):
    def __init__(self, window):
        super().__init__()
        self.window = window
        self.project = nn.Linear(17, 32, bias=False)
        self.block = nn.TransformerEncoderLayer(
            32, 4, 121, dropout=0., bias=False, norm_first=True)
        self.head = nn.Linear(32, 8, bias=False)

    def forward(self, x):
        if self.window:
            # Observation policy for four simultaneous decisions. Keep the
            # complete source record in the suite.
            x = x[-16:]
        t = len(x)
        p = torch.arange(1-t, 1, device=x.device)[:, None]
        angle = p * (10000. ** (-torch.arange(16, device=x.device) / 16))
        z = self.project(x) + .15 * torch.cat((angle.sin(), angle.cos()), -1)[:, None]
        mask = torch.ones(t, t, dtype=torch.bool, device=x.device).triu(1)
        return self.head(self.block(z, src_mask=mask, is_causal=True)), None


class GRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.core = nn.GRU(17, 56, bias=False)
        self.head = nn.Linear(56, 8, bias=False)

    def forward(self, x):
        z, state = self.core(x)
        return self.head(z), state


def model_for(arm):
    from tron3.event15 import EventTron
    if arm in ("tron", "additive"):
        return EventTron()
    if arm == "gru":
        return GRU()
    return Transformer(arm == "window")
