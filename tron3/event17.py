"""Round 17. Exactly paired parameter counts and final-position attention."""

import torch
from torch import nn
from torch.nn import functional as F

from .event16 import Tron as BaseTron
from .event16 import features as base_features

SIZES = (200000, 400000, 1000000, 4000000, 16000000)
VOCABS = (256, 4096)
# (Tron hidden, transformer width, FF hidden) per vocabulary. Choose
# nearby integer widths satisfying both parameter equations exactly.
LAYOUT = (
    ((664, 96, 770), (624, 96, 761)),
    ((1092, 176, 704), (1040, 168, 767)),
    ((2360, 328, 787), (2272, 288, 1075)),
    ((5856, 640, 1760), (5724, 656, 1650)),
    ((13300, 1296, 3494), (13132, 1296, 3494)),
)


def features(tokens, mute=False):
    x, k = base_features(tokens[..., :8], mute)
    if tokens.size(-1) == 9:
        high = tokens[..., 8]
        x = torch.cat((x, F.one_hot(high, 16).float()), -1)
        k = k + 256 * high
    return x, k


class Tron(BaseTron):
    features = staticmethod(features)
    block_size = 4096

    def __init__(self, size, vocab):
        nn.Module.__init__(self)
        i, j = SIZES.index(size), VOCABS.index(vocab)
        self.rows = 128 << i
        self.width = (64, 96, 128, 256, 512)[i]
        self.dim = 152 + 16 * j
        self.layers(self.dim, LAYOUT[i][j][0])

    def cost(self, n, queries=1):
        assert queries == 1
        w = self.width
        return n * (4 * self.dim + 12 * w) * self.encode[0].out_features + 6 * w * (
            self.dim + w + 8
        )


class Transformer(nn.Module):
    """One pre-norm causal layer. Each probe sees all events and itself."""

    feature_fn = staticmethod(features)
    position_scale = 0.15

    def __init__(self, size, vocab):
        super().__init__()
        j = VOCABS.index(vocab)
        _, w, h = LAYOUT[SIZES.index(size)][j]
        self.width = w
        self.dim = 152 + 16 * j
        self.project = nn.Linear(self.dim, w, False)
        self.core = nn.TransformerEncoderLayer(
            w, 4, h, dropout=0, batch_first=True, norm_first=True, bias=False
        )
        self.head = nn.Linear(w, 8, False)

    def cost(self, n, queries=1):
        w = self.width
        total = n + queries
        return 4 * self.dim * w * total + 6 * (
            2 * total * w * w
            + queries
            * (
                2 * w * w
                + 2 * w * self.core.linear1.out_features
                + 8 * w
                + 2 * total * w
            )
        )

    def feed(self, tokens, state=None):
        return tokens.clone() if state is None else torch.cat((state, tokens), 1)

    def ask(self, state, query):
        return self(state, query)

    def output(self, x):
        return self.head(x)

    def forward(self, tokens, query):
        n, q, w = tokens.size(1), query.size(1), self.width
        block = self.core
        z = self.project(self.feature_fn(torch.cat((tokens, query), 1))[0])
        pos = torch.arange(-n, q, device=z.device).clamp_max_(0)[:, None]
        angle = pos * 10000.0 ** (-torch.arange(w // 2, device=z.device) * 2 / w)
        z = z + (self.position_scale * torch.cat((angle.sin(), angle.cos()), -1)).to(
            z.dtype
        )
        last = z[:, n:]
        normalized = block.norm1(z)
        mask = None
        if q > 1:
            mask = F.pad(~torch.eye(q, dtype=torch.bool, device=z.device), (n, 0))
        u = (
            last
            + block.self_attn(
                normalized[:, n:],
                normalized,
                normalized,
                attn_mask=mask,
                need_weights=False,
            )[0]
        )
        return self.output(
            u + block.linear2(block.activation(block.linear1(block.norm2(u))))
        )
