import unittest
from dataclasses import replace

import torch

from prototype.flux import affineScan
from slate.model import Slate, scoreTargets, settle, sizes
from slate import kernels


class KernelTests(unittest.TestCase):
    def compare(self, device):
        torch.manual_seed(31)
        keep = torch.rand(79, 6, 19, device=device)
        keep[29] = 0
        args = [x.requires_grad_() for x in
                (keep, torch.randn_like(keep), torch.randn_like(keep[0]))]
        expected = affineScan(*(x[None] for x in args))[0]
        actual = kernels.scan(*args)
        upstream = torch.randn_like(actual)
        torch.testing.assert_close(actual, expected)
        for a, b in zip(torch.autograd.grad(actual, args, upstream),
                        torch.autograd.grad(expected, args, upstream)):
            torch.testing.assert_close(a, b, atol=2e-5, rtol=2e-5)

        ids = torch.randint(0, 32, (177,), device=device)
        ids[25:49] = ids[:24].clone()
        cfg = sizes["tiny"]
        fast = Slate(cfg).to(device)
        ref = Slate(replace(cfg, fastScan=False, fastSettle=False, fastMemory=False)).to(device)
        ref.load_state_dict(fast.state_dict())
        results = []
        for model in (ref, fast):
            state = None
            rows = []
            for part in ids.split(59):
                out, state, aux, stats = model(part, state, targets=part.roll(-1))
                rows.append((out, aux, stats["candidate"], stats["energy"]))
                (out.mean()+aux).backward()
            results.append((rows, state, [p.grad for p in model.parameters()]))
        torch.testing.assert_close(*results, atol=2e-4, rtol=2e-4)

    def testCpuFallback(self):
        torch.set_num_threads(1)
        self.assertFalse(kernels.available(torch.empty(1)))
        self.compare("cpu")

    def testCompiledHeadGraph(self):
        self.compareHead("cpu", "eager")

    def compareHead(self, device, backend):
        torch.manual_seed(19)
        compiled = torch.compile(scoreTargets, backend=backend, dynamic=True, fullgraph=True)
        for length in (63, 95):
            dtype = torch.bfloat16 if device == "cuda" else torch.float32
            logits = torch.randn(length, 320, device=device, dtype=dtype, requires_grad=True)
            gate = torch.randn(length, 1, device=device, requires_grad=True)
            targets = torch.arange(length, device=device)
            candidates = targets.clone()
            candidates[::3] = -1
            candidates[1::3] += 1
            rows = []
            for score in (scoreTargets, compiled):
                out, winner = score(logits, targets, gate, candidates)
                rows.append((out, winner, torch.autograd.grad(out.mean(), (logits, gate))))
            torch.testing.assert_close(*rows, atol=2e-5, rtol=1e-2)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def testCuda(self):
        self.compare("cuda")

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def testCudaBf16(self):
        if not kernels.available(torch.empty(1, device="cuda")):
            self.skipTest("Triton not installed")
        self.compareHead("cuda", "inductor")
        # Isolate the proxy-width epilogue from discrete routing near ties.
        def sample(*shape):
            return torch.randn(*shape, device="cuda", requires_grad=True)

        field = sample(3, 2, 128, 8, 2)
        a, b = [sample(3, 2, 128, 128) / 128**.5 for _ in range(2)]
        args = (field, a, b, sample(3, 2, 128, 8), sample(3, 2, 128, 8),
                sample(*field.shape), sample(3, 1, 1, 8, 1).sigmoid())
        results = []
        for fast in (False, True):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                spin, total = settle(*args, fast)
            grads = torch.autograd.grad(spin.square().mean(), args)
            self.assertTrue(all(torch.isfinite(g).all() for g in grads))
            results.append((spin, total, grads))
        torch.testing.assert_close(*results, atol=2e-6, rtol=1e-2)
