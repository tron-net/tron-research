"""Round 20 local model smoke. Production orchestration is not implemented."""
import argparse
import json
import time
import torch
from torch.nn import functional as F
from mind.filters import Codec
from tron3.hybrid20 import HybridConfig, WindowTransformer
from tron3.model import Settings, Tron3


def smoke():
    torch.set_num_threads(1)
    codec = Codec()
    sentences = ['Ba uses A. What does Ba use?', 'De uses B. What does De use?']
    lanes = []
    for text in sentences:
        data = codec.prompt(text) + [ord('A' if 'Ba' in text else 'B'), codec.end]
        lanes.append((data*((257+len(data)-1)//len(data)))[:257])
    ids = torch.tensor(lanes).T.contiguous()
    result = {}
    for arm in ('P', 'H', 'T3'):
        torch.manual_seed(20)
        c = HybridConfig(vocab=257,width=64,layers=2,context=256,inner=128,side=64)
        m = Tron3(Settings(vocab=257,width=64,layers=2,context=256)) if arm == 'T3' else WindowTransformer(c,arm=='H')
        opt = torch.optim.AdamW(m.parameters(),lr=.0006,betas=(.9,.95))
        start = time.perf_counter()
        losses = []
        for _ in range(4):
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cpu',dtype=torch.bfloat16):
                y, _ = m(ids[:-1])
                loss = F.cross_entropy(y.float().reshape(-1,257),ids[1:].reshape(-1))
            if not torch.isfinite(loss):
                raise FloatingPointError(arm)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
            opt.step()
            losses.append(float(loss.detach()))
        result[arm] = {'losses_nats':losses,'seconds':time.perf_counter()-start,'params':sum(p.numel() for p in m.parameters()),'tokens':4*256*2}
    print(json.dumps(result,indent=2))
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--stage-b',action='store_true')
    args=parser.parse_args()
    if args.smoke:
        smoke()
        return
    raise SystemExit('INCOMPLETE: Round 20 production data, evaluation, budget and resume orchestration are not implemented; refusing to launch training.')


if __name__ == '__main__':
    main()
