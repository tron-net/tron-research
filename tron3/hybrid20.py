"""Round 20 causal windowed transformer and its Tron side path."""
from __future__ import annotations
from dataclasses import dataclass, replace
import math
import torch
from torch import nn
from torch.nn import functional as F
from mind.model import Config, LanguageModel, Plane, Plastic, rms
from slate.logic import LogicStack
from slate.planar import FieldConfig
from .model import Settings, Synapses
from .routing import Router, Workspace
from .graph20 import Graph20


@dataclass
class HybridConfig(Config):
    side: int = 128
    widths: tuple[int, ...] = ()


@dataclass
class Switches:
    graph: bool = True
    planes: bool = True
    plastic: bool = True
    delta: bool = True
    episodes: bool = True
    modulation: bool = True
    sleep: bool = True
    logic: bool = True
    router: bool = True
    workspace: bool = True
    adaptive: bool = True
    sparse: bool = True
    graph_copies: bool = False
    slots: bool = True


class IncrementalBlock(nn.Module):
    """TransformerEncoderLayer's pre-LN weights with incremental attention."""
    def __init__(self, d, inner):
        super().__init__()
        self.layer = nn.TransformerEncoderLayer(d, d//64, inner, dropout=0., activation='gelu', norm_first=True)
        self.heads = d//64

    def forward(self, x, cache=None):
        layer = self.layer
        t, b, d = x.shape
        n = layer.norm1(x)
        q, k, v = F.linear(n, layer.self_attn.in_proj_weight, layer.self_attn.in_proj_bias).chunk(3, -1)
        def heads(z):
            return z.permute(1, 0, 2).reshape(b, t, self.heads, d//self.heads).transpose(1, 2)
        q, k, v = map(heads, (q, k, v))
        old = 0 if cache is None else cache[0].size(2)
        if cache is not None:
            k = torch.cat((cache[0], k), dim=2)
            v = torch.cat((cache[1], v), dim=2)
        mask = torch.arange(k.size(2), device=x.device)[None, :] <= (old + torch.arange(t, device=x.device))[:, None]
        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        attended = attended.transpose(1, 2).reshape(b, t, d).transpose(0, 1)
        x = x + layer.self_attn.out_proj(attended)
        x = x + layer.linear2(F.gelu(layer.linear1(layer.norm2(x))))
        return x, (k, v)


class SidePath(nn.Module):
    def __init__(self, d, s):
        super().__init__()
        c = FieldConfig(width=s, layers=2, hidden=2*s, rank=s//2, rows=4, cols=4, k=8)
        self.down, self.up = nn.Linear(d, s, bias=False), nn.Linear(s, d, bias=False)
        self.gate = nn.Parameter(torch.tensor(-2.))
        self.planes = nn.ModuleList([Plane(c), Plane(c)])
        self.plastic = Plastic(c)
        self.settings = Settings(width=s, layers=2)
        self.synapses = Synapses(self.settings)
        self.graph = Graph20(s)
        self.logic, self.router, self.workspace = LogicStack(c), Router(s), Workspace(s)
        self.stats = {}

    def forward(self, x, state=None, reward=None, switches=None):
        sw = switches or Switches()
        state = {} if state is None else state
        z = self.down(rms(x))
        # Existing field/scatter kernels require float32 sources, including under autocast.
        with torch.autocast(device_type=x.device.type, enabled=False):
            z = z.float()
            p1, p2 = state.get('plane1'), state.get('plane2')
            plastic = state.get('plastic')
            if sw.planes:
                z, p1 = self.planes[0](z, p1)
            if sw.plastic:
                z, plastic = self.plastic(z, plastic)
            c = self.settings
            c.delta, c.episodes, c.modulation = sw.delta, sw.episodes and sw.slots, sw.modulation
            c.sleep, c.adaptive, c.sparse, c.workspace = sw.sleep and sw.slots, sw.adaptive, sw.sparse, sw.workspace
            z, syn = self.synapses(z, state.get('synapses'), reward)
            z, graph = self.graph(z, state.get('graph'), enabled=sw.graph, force_copies=sw.graph_copies)
            if sw.logic:
                z = self.logic(z.flatten(0, 1)).view_as(z)
            route_stats = {}
            if sw.router:
                route = self.router(z, c)
                z, route_stats = route.value, route.stats
            if sw.workspace:
                z = z + self.workspace(rms(z)).float()/math.sqrt(2)
            if sw.planes:
                z, p2 = self.planes[1](z, p2)
        self.stats = {**self.synapses.stats, **route_stats, **{'graph_'+k: v for k, v in self.graph.stats.items()}}
        return x + self.gate.sigmoid()*self.up(rms(z)), {'plane1': p1, 'plane2': p2, 'plastic': plastic, 'synapses': syn, 'graph': graph}


class WindowTransformer(LanguageModel):
    def __init__(self, cfg, hybrid=False):
        super().__init__(cfg)
        if cfg.width % 64 or cfg.layers < 1 or cfg.context < 1:
            raise ValueError('invalid transformer geometry')
        widths = cfg.widths or (cfg.inner,)*cfg.layers
        if len(widths) != cfg.layers or min(widths) <= 0:
            raise ValueError('one positive FFN width required per layer')
        self.position = nn.Embedding(cfg.context, cfg.width)
        self.blocks = nn.ModuleList(IncrementalBlock(cfg.width, i) for i in widths)
        self.side = SidePath(cfg.width, cfg.side) if hybrid else None

    def forward(self, ids, state=None, reward=None, switches=None):
        if ids.ndim != 2 or not ids.shape[0]:
            raise ValueError('expected nonempty [time,batch] IDs')
        state = {} if state is None else state
        pos, cache, side = state.get('position', 0), state.get('kv', [None]*len(self.blocks)), state.get('side')
        outputs = []
        offset = 0
        while offset < len(ids):
            n = min(len(ids)-offset, self.cfg.context-pos)
            x = self.embedding(ids[offset:offset+n])*self.cfg.width**.5 + self.position.weight[pos:pos+n, None]
            new = []
            for i, block in enumerate(self.blocks):
                x, kv = block(x, cache[i])
                new.append(kv)
                if self.side is not None and i == (len(self.blocks)-1)//2:
                    r = None if reward is None else reward[offset:offset+n]
                    x, side = self.side(x, side, r, switches)
            outputs.append(self.logits(x))
            pos += n
            offset += n
            cache = new
            if pos == self.cfg.context:
                pos, cache = 0, [None]*len(self.blocks)
        return torch.cat(outputs), {'position': pos, 'kv': cache, 'side': side}


def close_session(state):
    """Drop attention history at an explicit boundary; keep the recurrent side."""
    if state is None:
        return None
    return {**state, 'position': 0, 'kv': [None]*len(state['kv'])}
