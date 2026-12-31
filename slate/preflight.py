"""Fail closed before opening a corpus. No benchmark or download here."""

import math
from dataclasses import replace

import torch

from . import kernels
from .controls import Control, bandAttention, bandMask
from .data import unpack
from .fields import BridgeRead, Clock, DelayMix, FieldBlocks, bridgeRead, coefficients, delayMix, transmit
from .objective import FieldObjective
from .planar import EventPlane, SlateV4, eventModes, fieldConfig


def checkEventPlanes(device):
    """Exercise both projections around the state machine, including packed resets."""
    rng = torch.Generator().manual_seed(613)
    sample = torch.randint(0, 2, (73, 128), generator=rng).float()*2-1
    routes = torch.arange(73) % 3
    sample[:, :4] = -1
    sample[torch.arange(73), routes] = 1
    grad = torch.randn(sample.shape, generator=rng)/32
    pos = torch.arange(73) % 37
    for mode in eventModes:
        cfg = fieldConfig("proxy", width=128, hidden=512, layers=1, taps=4,
                          mode=mode, loss="ce", fastField=False, fastScan=False)
        ref = EventPlane(cfg)
        with torch.no_grad():
            # Keep discrete decisions away from numerical tie boundaries.
            ref.taps.mul_(.125)
            if ref.sparse:
                ref.router.weight.copy_(torch.eye(4, 128))
            else:
                ref.drive.weight.copy_(torch.eye(128).repeat(12, 1))
        fast = EventPlane(replace(cfg, fastField=True, fastScan=True)).to(device)
        fast.load_state_dict(ref.state_dict())
        for dtype in (torch.float32, torch.bfloat16):
            results = []
            for plane in (ref, fast):
                target = plane.taps.device
                x = sample.to(target).requires_grad_()
                buses = 4 if mode == "pulseResonance" else 1
                memory = x.new_zeros((buses, 128) if plane.sparse else (2, 512))
                with torch.autocast(target.type, dtype=torch.bfloat16, enabled=dtype == torch.bfloat16):
                    out, lag, carry, counts, _ = plane(x, x.new_zeros(4, 128), memory,
                                                       (pos == 0).to(target), pos.to(target))
                if plane.sparse:
                    torch.testing.assert_close(counts.cpu(), routes.bincount(minlength=4))
                grads = torch.autograd.grad(out, (x, *plane.parameters()), grad.to(target))
                results.append(tuple(t.detach().cpu() for t in (out, lag, carry, *grads)))
            tol = .008 if dtype == torch.bfloat16 else 3e-5
            torch.testing.assert_close(*results, atol=tol, rtol=tol)


def checkLiteralControl(cfg, x, y, layout, device, bf16):
    model = Control("transformerLiteral", cfg).to(device)
    oracle = Control("transformerLiteral", replace(cfg, fastMemory=False)).to(device)
    oracle.load_state_dict(model.state_dict())
    results = []
    for arm in (model, oracle):
        with torch.autocast(device, dtype=torch.bfloat16, enabled=bf16):
            scores, _, _, stats = arm(x, targets=y, layout=layout, targetOnly=arm is model)
            if arm is oracle:
                scores = scores.gather(1, y[:, None]).flatten()
        (-scores.mean()).backward()
        results.append((scores, stats["candidate"], [p.grad for p in arm.parameters()]))
    if not (results[0][1] >= 0).any():
        raise RuntimeError("literal fixture never copied")
    torch.testing.assert_close(*results, atol=.002 if bf16 else 1e-5, rtol=.02 if bf16 else 1e-4)


def checkFields(device):
    cases = 0
    for width, bypass in ((40, True), (3072, True), (3072, False)):
        gate = torch.randn(33, 3, width, device=device)[:, 1]
        inputs = tuple(t.requires_grad_() for t in (
            torch.randn_like(gate), torch.randn_like(gate), gate, torch.randn_like(gate)))
        upstream = torch.randn_like(gate)
        for reset in (None, torch.arange(33, device=device) % 8 == 0):
            values = []
            for fast in (False, True):
                result = bridgeRead(*inputs[:3], inputs[3] if bypass else None, reset, fast)
                if fast and device == "cuda" and not isinstance(result.grad_fn, BridgeRead._backward_cls):
                    raise RuntimeError("bridge kernel silently fell back")
                values.append((result, torch.autograd.grad(result, inputs if bypass else inputs[:3], upstream)))
            torch.testing.assert_close(*values, atol=2e-5, rtol=2e-5)
            cases += 1
    for length, width, depth in ((1, 7, 10), (33, 37, 10), (79, 512, 10), (35, 2048, 4), (81, 20, 16)):
        context = torch.randn(length+depth, width, device=device, requires_grad=True)
        taps = torch.randn(depth, width, device=device, requires_grad=True)
        upstream = torch.randn(length, width, device=device)
        for pos in (None, torch.arange(length, device=device) % 17):
            values = []
            for fast in (False, True):
                result = delayMix(context, taps, pos, fast)
                if fast and device == "cuda" and not isinstance(result.grad_fn, DelayMix._backward_cls):
                    raise RuntimeError("delay kernel silently fell back")
                values.append((result, torch.autograd.grad(result, (context, taps), upstream)))
            torch.testing.assert_close(*values, atol=2e-5, rtol=2e-5)
            cases += 1
    for width in (37, 2048, 3072):
        register = width == 3072
        field = torch.randn(33, 3, width, device=device)[:, 0] if register else torch.randn(33, width, device=device)
        field[1] = 0.
        decay = torch.randn(33, 3, width, device=device)[:, 2]
        inputs = (field.requires_grad_(), decay.requires_grad_())
        grads = tuple(torch.randn_like(field)[:, None] for _ in inputs)
        for reset in (None, torch.arange(33, device=device) % 8 == 0):
            for mode in ("diffuse", "event"):
                values = []
                for fast in (False, True):
                    result = coefficients(*inputs, reset, mode, fast, register)
                    if fast and device == "cuda" and not isinstance(result[0]._base.grad_fn, Clock._backward_cls):
                        raise RuntimeError("clock kernel silently fell back")
                    values.append((result, torch.autograd.grad(result, inputs, grads)))
                torch.testing.assert_close(*values, atol=1e-5, rtol=2e-5)
                cases += 1
    for rows, cols, channels in ((2, 2, 10), (2, 3, 7), (4, 4, 128), (4, 8, 64), (4, 8, 96), (8, 8, 32)):
        n = rows*cols
        for k in (1, n//2, n):
            sites = torch.rand(35, n, device=device).argsort(1)[:, :k]
            z = torch.randn(35, 3, n, channels, device=device)[:, 0].requires_grad_()
            p = torch.rand(35, k, device=device)
            p[0] = 0
            g = p*torch.rand_like(p)
            args = (z, p.requires_grad_(), g.requires_grad_())
            upstream = torch.randn_like(z)
            for mode in ("diffuse", "transport"):
                actual = transmit(z, sites, p, g, rows, cols, mode)
                if device == "cuda" and not isinstance(actual.grad_fn, FieldBlocks._backward_cls):
                    raise RuntimeError("field kernel silently fell back")
                ref = transmit(z, sites, p, g, rows, cols, mode, False)
                torch.testing.assert_close(actual, ref, atol=2e-6, rtol=2e-5)
                torch.testing.assert_close(torch.autograd.grad(actual, args, upstream),
                                           torch.autograd.grad(ref, args, upstream),
                                           atol=3e-5, rtol=3e-5)
                cases += 1
    return cases


def checkBank(device):
    from .banks import BankRead, bankRead

    for span, width in ((8, 9), (32, 64)):
        for dtype in ([torch.float32, torch.bfloat16] if device == "cuda" else [torch.float32]):
            drive = torch.randn(73, 6*width, device=device, dtype=dtype, requires_grad=True)
            cache = torch.randn(73+span, 4*width, device=device, dtype=dtype, requires_grad=True)
            bias = torch.randn(2, span, device=device, requires_grad=True)
            pos = torch.arange(73, device=device) % 41
            query = drive[:, :2*width]
            grad = torch.randn_like(query)
            results = []
            for fast in (True, False):
                out = bankRead(query, cache, bias, pos, fast)
                if fast and device == "cuda" and not isinstance(out.grad_fn, BankRead._backward_cls):
                    raise RuntimeError("bank kernel silently fell back")
                results.append((out, torch.autograd.grad(out, (drive, cache, bias), grad)))
            tol = .06 if dtype == torch.bfloat16 else 5e-5
            torch.testing.assert_close(*results, atol=tol, rtol=tol)


def checkDuet(device):
    from .duet import Duet, duetRead
    from .planar import duetModes

    for mode in duetModes:
        for dtype in (torch.float32, torch.bfloat16):
            drive = torch.randn(73, 3*37, device=device, dtype=dtype, requires_grad=True)
            start = torch.randn(2, 37, device=device, requires_grad=True)
            pos = (torch.arange(73, device=device)+4) % 35
            grad = torch.randn(73, 37, device=device, dtype=dtype)
            results = []
            for fast in (True, False):
                out, carry = duetRead(drive, start, pos, mode, fast)
                if fast and device == "cuda" and not isinstance(out.grad_fn, Duet._backward_cls):
                    raise RuntimeError("duet kernel silently fell back")
                results.append((out, carry, torch.autograd.grad(out, (drive, start), grad)))
            tol = .01 if dtype == torch.bfloat16 else 5e-5
            torch.testing.assert_close(*results, atol=tol, rtol=tol)


def preflight(device):
    from .experiments import grid
    from .pulse import checkPulse
    from .rootLock import checkRoot

    gpu = device == "cuda"
    if gpu and (kernels.triton is None or not torch.cuda.is_available()
                or not torch.cuda.is_bf16_supported() or torch.cuda.get_device_name().split()[-1] != "L4"):
        raise RuntimeError("expected BF16 L4 and Triton")
    torch.manual_seed(71)
    cases = checkFields(device)
    checkBank(device)
    checkDuet(device)
    checkPulse(device)
    checkRoot(device)
    checkEventPlanes(device)
    # Cross the scan tile boundary with carry, a reset and a partial final tile.
    keep = torch.rand(79, 2, 37, device=device)
    keep[35] = 0.
    args = [t.requires_grad_() for t in (keep, torch.randn_like(keep), torch.randn_like(keep[0]))]
    upstream = torch.randn_like(keep)
    results = []
    for fast in (False, True):
        history = kernels.scan(*args, fast=fast)
        if fast and gpu and not isinstance(history.grad_fn, kernels.Scan._backward_cls):
            raise RuntimeError("scan kernel silently fell back")
        results.append((history, torch.autograd.grad(history, args, upstream)))
    torch.testing.assert_close(*results, atol=2e-5, rtol=2e-5)

    labels = list(range(9))*9
    x, y, layout = unpack((labels, [36, 45], len(labels)), 4, device)
    configs = grid("tiny")
    roundSeven = ["pulseFixed", "pulseResonance", "pulseResonantFixed", "ceNoTape",
                  *(name for name in configs if name.startswith("fixedNo"))]
    for name in roundSeven:
        for bf16 in (False, True):
            checkPacked(configs[name], x, y, layout, device, bf16)
    for bf16 in (False, True):
        checkLiteralControl(configs["transformerLiteral"], x, y, layout, device, bf16)
        checkPacked(configs["pulseClasp"], x, y, layout, device, bf16)
    roundSeven.append("transformerLiteral")
    checkPacked(fieldConfig("tiny", mode="dual", activation="threshold"), x, y, layout, device)
    checkPacked(fieldConfig("tiny", taps=10, hidden=20, relay=True), x, y, layout, device)
    checkPacked(fieldConfig("tiny", imprint="imprint"), x, y, layout, device)
    checkPacked(fieldConfig("tiny", taps=16, hidden=20, phase=True, imprint="imprint"), x, y, layout, device)
    checkPacked(fieldConfig("tiny", taps=16, hidden=40, layers=1, phase=True, bridge="delay",
                            imprint="imprint"), x, y, layout, device)
    checkPacked(fieldConfig("tiny", taps=16, hidden=40, layers=1, phase=True, register=True,
                            imprint="imprint"), x, y, layout, device)
    # Compare the proxy's overlapping key tiles to dense masked attention on
    # a partial block, including the gradients of reused keys and values.
    pos = torch.arange(173, device=device) % 149
    delta = torch.arange(len(pos), device=device)
    age = delta[:, None]-delta
    allowed = (age >= 0) & (age < 128) & (age <= pos[:, None])
    tensors = [torch.randn(2, len(pos), 64, device=device, requires_grad=True) for _ in range(3)]
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=gpu):
        ref = torch.nn.functional.scaled_dot_product_attention(*tensors, allowed)
        ref = ref.transpose(0, 1).reshape(len(pos), -1)
        actual = bandAttention(*tensors, bandMask(pos, 128, 32))
    grad = torch.randn_like(ref)
    torch.testing.assert_close((ref, torch.autograd.grad(ref, tensors, grad)),
                               (actual, torch.autograd.grad(actual, tensors, grad)),
                               atol=.02 if gpu else 1e-5, rtol=.03 if gpu else 1e-4)
    with torch.no_grad():
        initial = fieldConfig("proxy" if gpu else "tiny")
        # A copy prior can genuinely predict a 256-ID subset of a 16K vocabulary.
        # Check calibration under independent full-vocabulary draws instead.
        ids = torch.randint(initial.vocab-1, (257,), device=device)
        ids += (ids >= 256).long()

        def calibrate(cfg):
            calibration = SlateV4(cfg).to(device)
            nll = -calibration(ids[:-1], targets=ids[1:], targetOnly=True)[0].mean().item()
            if not math.isfinite(nll) or abs(nll-math.log(cfg.vocab)) > .25:
                raise RuntimeError(f"uncalibrated initial NLL {nll}")
            return nll

        nll = calibrate(initial)
        delayNll = calibrate(replace(initial, taps=10, hidden=2048 if gpu else 20, relay=True))
        imprintNll = calibrate(replace(initial, imprint="imprint"))
    for mode in ("logicStack", "memColumns"):
        for bf16 in (False, True):
            checkPacked(configs[mode], x, y, layout, device, bf16)
    return dict(cases=cases, triton=gpu, round6=["pulseBlocks", "rootLock"], round7=roundSeven,
                round8=["pulseClasp"], round9=["logicStack", "memColumns"],
                initialNll=nll, delayNll=delayNll, imprintNll=imprintNll,
                torch=str(torch.__version__),
                device=torch.cuda.get_device_name() if gpu else "cpu")


def checkPacked(cfg, x, y, layout, device, bf16=None):
    gpu = device == "cuda"
    model = SlateV4(cfg).to(device)
    oracle = SlateV4(replace(cfg, fastField=False, fastScan=False, fastMemory=False)).to(device)
    oracle.load_state_dict(model.state_dict())
    results = []
    for arm in (model, oracle):
        with torch.autocast(device, dtype=torch.bfloat16, enabled=gpu if bf16 is None else bf16):
            out, _, aux, stats = arm(x, layout=layout, targets=y, targetOnly=True, deferLoss=arm is model)
        if isinstance(aux, FieldObjective):
            aux = aux.backward(-out.mean(), 1., stats)
        else:
            (aux-out.mean()).backward()
        results.append((out, aux, stats.get("candidate"), [p.grad for p in arm.parameters()]))
    torch.testing.assert_close(*results, atol=2e-3 if gpu or bf16 else 1e-6, rtol=.02 if gpu or bf16 else 1e-5)
    with torch.no_grad():
        out = model(x, layout=layout)[0]
        selected = model(x, layout=layout, targets=y, targetOnly=True)[0]
        torch.testing.assert_close(selected, out.gather(1, y[:, None]).flatten(), rtol=1e-4, atol=1e-4)
        changed = x.clone()
        changed[18:] = 90
        torch.testing.assert_close(out[:18], model(changed, layout=layout)[0][:18])
        torch.testing.assert_close(out[36:], model(x[36:])[0], rtol=1e-4, atol=1e-4)
