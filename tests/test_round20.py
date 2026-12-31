import json
from pathlib import Path
import pytest
import torch
from bench3.ledger20 import audit
from tron3.hybrid20 import HybridConfig, SidePath, WindowTransformer, close_session
from tron3.model import Settings, Tron3
from tron3.profile20 import Profiles


torch.set_num_threads(1)


def test_production_ledger():
    config = json.loads(Path('plans/r20/config.json').read_text())
    for key, target in (('stage_a',24801408),('stage_b',228092928)):
        costs = audit(config[key])
        assert costs['P'] == costs['T3'] == target
        assert max(costs.values())/min(costs.values()) < 1.0001
        c=config[key]
        tron = Tron3(Settings(width=c['d'],layers=c['layers'],vocab=c['vocab'],context=c['context']))
        assert tron.flops() == costs['T3']


@pytest.mark.parametrize('arm', ['P','H','T3'])
@pytest.mark.parametrize('amp', [False,True])
def test_forward_backward(arm,amp):
    torch.manual_seed(7)
    c=HybridConfig(vocab=257,width=64,layers=2,context=32,inner=128,side=64)
    m = Tron3(Settings(vocab=257,width=64,layers=2,context=32)) if arm == 'T3' else WindowTransformer(c,arm=='H')
    ids=torch.randint(0,257,(33,2))
    with torch.autocast('cpu',dtype=torch.bfloat16,enabled=amp):
        logits, state = m(ids)
        loss=logits.float().square().mean()
    loss.backward()
    assert torch.isfinite(logits).all()
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
    assert sum(p.grad is not None for p in m.parameters()) > 20


def test_incremental_causality_and_boundaries():
    torch.manual_seed(8)
    c=HybridConfig(vocab=257,width=64,layers=2,context=8,inner=128,side=64)
    m=WindowTransformer(c).eval()
    ids=torch.randint(0,257,(19,2))
    with torch.no_grad():
        full,s=m(ids)
        state=None; parts=[]
        for a,b in ((0,3),(3,7),(7,13),(13,19)):
            out,state=m(ids[a:b],state); parts.append(out)
        torch.testing.assert_close(full,torch.cat(parts),atol=2e-6,rtol=2e-5)
        altered=ids.clone(); altered[6:] = torch.randint(0,257,altered[6:].shape)
        torch.testing.assert_close(full[:6],m(altered)[0][:6])
        assert close_session(state)['position']==0
        assert all(x is None for x in close_session(state)['kv'])


def test_profiles(tmp_path):
    store=Profiles(tmp_path,'model','codec')
    store.save('alice',{'kv':[torch.tensor([1.],requires_grad=True)]})
    store.save('bob',{'kv':[torch.tensor([2.])]})
    assert store.load('alice')['kv'][0].item()==1
    assert store.load('bob')['kv'][0].item()==2
    assert not store.load('alice')['kv'][0].requires_grad
    with pytest.raises(ValueError):
        Profiles(tmp_path,'other','codec').load('alice')
    store.delete('alice')
    assert store.load('alice') is None
    assert store.load('bob')['kv'][0].item()==2


def test_data_splits_packing_and_no_lost_web_targets():
    from bench3.data20 import split_web, split_chat, pack_chat, web_windows
    from mind.filters import Codec
    codec=Codec()
    held, training=split_web([b'a',b'a',b'b',b'a',b'c'],2)
    assert held==[b'a',b'b'] and list(training)==[b'c']
    def dialog(q,a): return [{'role':'user','content':q},{'role':'assistant','content':a}]
    held, training=split_chat([dialog('q','a'),dialog('q','a'),dialog('z','b')],1)
    assert list(training)==[dialog('z','b')]
    windows=list(web_windows(codec,[b'abcdefgh',b'ijklmno'],4))
    targets=torch.cat([y for _,y in windows]).tolist()
    assert targets[:9] == list(b'abcdefgh')+[codec.end]
    counts={}
    rows=list(pack_chat(codec,[('x','A'),('z'*100,'B'),('y','C')],24,counts))
    assert counts=={'accepted':2,'dropped':1}
    assert all(len(x)==len(y)==24 for x,y in rows)
    answers=[n for _,y in rows for n in y.tolist() if n!=-100]
    assert answers==list(b' A C')


def test_hybrid_chunking_and_reward_causality():
    torch.manual_seed(20)
    c=HybridConfig(vocab=257,width=64,layers=2,context=32,inner=128,side=64)
    m=WindowTransformer(c,True).eval()
    ids=torch.randint(257,(40,1))
    reward=torch.zeros(40,1)
    with torch.no_grad():
        y,state=m(ids,reward=reward)
        pieces=[]; s=None
        for left,right in ((0,7),(7,19),(19,33),(33,40)):
            p,s=m(ids[left:right],s,reward[left:right]); pieces.append(p)
        torch.testing.assert_close(y,torch.cat(pieces),atol=2e-5,rtol=2e-4)
        torch.testing.assert_close(state['side']['graph']['adjacency'],s['side']['graph']['adjacency'])
        reward[30:]=1
        torch.testing.assert_close(y[:30],m(ids,reward=reward)[0][:30],atol=2e-5,rtol=2e-4)


def test_checkpoint_resume_and_rejection(tmp_path):
    from bench3.checkpoint20 import save,load
    import random
    torch.manual_seed(99); random.seed(99)
    model=torch.nn.Linear(4,3)
    opt=torch.optim.AdamW(model.parameters())
    def update(model,opt):
        opt.zero_grad()
        loss=model(torch.randn(2,4)).square().mean()*random.random()
        loss.backward(); opt.step()
    update(model,opt)
    path=tmp_path/'checkpoint.pt'
    save(path,model=model,optimizer=opt,manifest='v1',progress={'step':1})
    update(model,opt)
    expected={k:v.clone() for k,v in model.state_dict().items()}
    other=torch.nn.Linear(4,3); other_opt=torch.optim.AdamW(other.parameters())
    with pytest.raises(ValueError):
        load(path,model=other,optimizer=other_opt,manifest='v2')
    assert load(path,model=other,optimizer=other_opt,manifest='v1')=={'step':1}
    update(other,other_opt)
    for name,value in other.state_dict().items():
        torch.testing.assert_close(value,expected[name],rtol=0,atol=0)
    path.write_bytes(b'bad data')
    with pytest.raises(Exception):
        load(path,model=other,optimizer=other_opt,manifest='v1')


def test_intervals_and_budget():
    from bench3.eval20 import bpb,interval,paired_interval
    from bench3.budget20 import remaining,require_projection
    import math
    assert bpb(math.log(2)*20,10)==2
    assert interval([1,2])['low'] is None
    paired=paired_interval({20:2,120:3,220:4},{20:1,120:2,220:3})
    assert paired['mean']==paired['low']==paired['high']==1
    seconds=remaining(used_seconds=0,spent_dollars=0,hours_cap=5.5,dollars_cap=4.68,actual_hourly_rate=.85)
    assert seconds==5.5*3600-120
    require_projection(seconds,1)
    with pytest.raises(TimeoutError): require_projection(seconds,seconds)
