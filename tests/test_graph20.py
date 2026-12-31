import torch
from torch.nn import functional as F
import pytest
from tron3.graph20 import Graph20, graph_step, initial_graph


def one(n, size):
    return F.one_hot(torch.tensor([n]), size).float()


def edit(a, v, q, p, op, value=0.):
    return graph_step(a, v, one(q,64), one(p,64), one(op,4), torch.full((1,32),value))


def test_edits_cycles_and_restored_adjacency():
    state = initial_graph(1, 'cpu')
    a, v = state['adjacency'], state['values']
    _, a, v = edit(a,v,0,0,1,1)
    _, a, v = edit(a,v,1,0,2)
    _, a, v = edit(a,v,2,0,3)
    old_a = a.clone()
    _, a, v = edit(a,v,0,0,1,2)
    assert edit(a,v,1,1,0)[0][0,0] == 2
    assert edit(a,v,2,2,0)[0][0,0] == 1
    # Redirect then restore just the adjacency.
    _, a, v = edit(a,v,3,3,1,3)
    _, a, v = edit(a,v,1,3,2)
    assert edit(a,v,1,1,0)[0][0,0] == 3
    assert edit(old_a,v,1,1,0)[0][0,0] == 2
    _, a, v = edit(a,v,0,1,2)
    _, a, v = edit(a,v,1,0,2)
    assert torch.isfinite(edit(a,v,0,0,0)[0]).all()


@pytest.mark.parametrize('amp', [False, True])
def test_graph_autocast_and_chunking(amp):
    torch.manual_seed(1)
    m = Graph20(64)
    x = torch.randn(65,2,64,requires_grad=True)
    with torch.autocast('cpu', dtype=torch.bfloat16, enabled=amp):
        y, s = m(x)
        loss = y.square().mean()
    loss.backward()
    assert torch.isfinite(x.grad).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16, enabled=amp):
        y1, s1 = m(x[:13]); y2, s2 = m(x[13:51],s1); y3,s3=m(x[51:],s2)
    torch.testing.assert_close(y,torch.cat((y1,y2,y3)),atol=1e-5,rtol=1e-5)
    torch.testing.assert_close(s['adjacency'],s3['adjacency'])
    torch.testing.assert_close(s['values'],s3['values'])
