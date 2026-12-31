import unittest

import torch
from torch import nn

from slate.memory import rms
from tron3.model import Router as PrototypeRouter
from tron3.model import Settings, Tron3
from tron3.routing import Router, Workspace


def scalar_router(router, x, c, force_repeat=None):
    """Straightforward per-token, per-site reference for Router semantics."""
    t, b, d = x.shape
    site = d // 8
    with torch.no_grad():
        logits = router.route(rms(x.float())).float()
        event, more = logits.chunk(2, -1)
        out = x.float().clone()
        costs = []
        repeats = 0
        k = 4 if c.sparse else 8
        for ti in range(t):
            for bi in range(b):
                field = x[ti, bi].float().view(8, site).clone()
                ev = event[ti, bi]
                mo = more[ti, bi]
                order = ev.argsort(descending=True, stable=True)
                top = order[:k].tolist()
                for s in top:
                    z = field[s]
                    field[s] = z + torch.sigmoid(ev[s]) * router.tick(rms(z))
                if c.adaptive:
                    chosen = sorted(
                        top, key=lambda s: mo[s].item(), reverse=True
                    )[:2]
                    if c.sparse:
                        alternatives = order[k:k + 2].tolist()
                        for j in range(2):
                            s = chosen[j]
                            a = alternatives[j]
                            p = torch.sigmoid(mo[s] - ev[a])
                            repeat = bool(p >= 0.5)
                            if force_repeat is not None:
                                repeat = force_repeat
                            target = s if repeat else a
                            scale = p if repeat else 1.0 - p
                            z = field[target].clone()
                            field[target] = z + scale * router.tick(rms(z))
                            repeats += int(repeat)
                            costs.append(p)
                    else:
                        for s in chosen:
                            p = torch.sigmoid(mo[s])
                            z = field[s].clone()
                            field[s] = z + p * router.tick(rms(z))
                            repeats += 1
                            costs.append(p)
                out[ti, bi] = field.flatten()
        cost = (
            torch.stack(costs).mean()
            if costs
            else torch.zeros((), dtype=torch.float32, device=x.device)
        )
        return out, cost, repeats, k


class RouterTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(11)

    def biased_router(self, event_bias, more_bias):
        router = Router(32)
        router.route.weight.data.zero_()
        bias = torch.cat((torch.tensor(event_bias), torch.tensor(more_bias)))
        router.route.bias.data.copy_(bias.float())
        return router

    def test_all_four_switch_pairs_and_hooks(self):
        x = torch.randn(2, 3, 32)
        for adaptive in (False, True):
            for sparse in (False, True):
                torch.manual_seed(101 + 10 * adaptive + sparse)
                router = Router(32)
                c = Settings(adaptive=adaptive, sparse=sparse)
                seen = []
                handle = router.tick.register_forward_pre_hook(
                    lambda mod, args: seen.append(tuple(args[0].shape))
                )
                route = router(x, c)
                handle.remove()

                k = 4 if sparse else 8
                expected = [(2, 3, k, 4)]
                if adaptive:
                    expected.append((2, 3, 2, 4))
                self.assertEqual(seen, expected)
                self.assertEqual(route.value.shape, x.shape)
                self.assertEqual(route.value.dtype, x.dtype)
                self.assertEqual(route.cost.ndim, 0)
                self.assertTrue(torch.isfinite(route.value).all())

                ref, ref_cost, ref_repeats, _ = scalar_router(
                    router, x, c
                )
                torch.testing.assert_close(
                    route.value, ref, atol=2e-5, rtol=2e-5
                )
                torch.testing.assert_close(
                    route.cost, ref_cost, atol=2e-5, rtol=2e-5
                )

                visits = 2 * 3 * (k + 2 * int(adaptive))
                self.assertEqual(route.stats["visits"].item(), visits)
                self.assertEqual(route.stats["repeats"].item(), ref_repeats)
                self.assertEqual(
                    route.stats["active_sites"].item(),
                    visits - ref_repeats,
                )
                self.assertEqual(route.stats["route_tokens"].item(), 6)
                for value in route.stats.values():
                    self.assertEqual(value.ndim, 0)
                    self.assertEqual(value.device, x.device)
                    self.assertFalse(value.requires_grad)
                if adaptive:
                    self.assertTrue(route.cost.requires_grad)
                else:
                    self.assertEqual(route.cost.item(), 0.0)
                    self.assertFalse(route.cost.requires_grad)

    def test_biases_force_fresh_and_repeat(self):
        x = torch.randn(3, 2, 32)
        event_bias = [4, 3, 2, 1, 0, -1, -2, -3]
        repeat_bias = [5, 4, -20, -20, -20, -20, -20, -20]
        fresh_bias = [-5, -4, -20, -20, -20, -20, -20, -20]
        c = Settings(adaptive=True, sparse=True)

        base = Router(32)
        repeat_router = self.biased_router(event_bias, repeat_bias)
        repeat_router.tick.load_state_dict(base.tick.state_dict())
        fresh_router = self.biased_router(event_bias, fresh_bias)
        fresh_router.tick.load_state_dict(base.tick.state_dict())

        seen = []
        handle = repeat_router.tick.register_forward_pre_hook(
            lambda mod, args: seen.append(tuple(args[0].shape))
        )
        repeated = repeat_router(x, c)
        handle.remove()
        self.assertEqual(seen, [(3, 2, 4, 4), (3, 2, 2, 4)])

        seen = []
        handle = fresh_router.tick.register_forward_pre_hook(
            lambda mod, args: seen.append(tuple(args[0].shape))
        )
        fresh = fresh_router(x, c)
        handle.remove()
        self.assertEqual(seen, [(3, 2, 4, 4), (3, 2, 2, 4)])

        # Repeat deepens the two selected sites; fresh visits the next two.
        self.assertEqual(repeated.stats["repeats"].item(), 2 * 3 * 2)
        self.assertEqual(repeated.stats["visits"].item(), 6 * 3 * 2)
        self.assertEqual(repeated.stats["active_sites"].item(), 4 * 3 * 2)
        self.assertEqual(fresh.stats["repeats"].item(), 0)
        self.assertEqual(fresh.stats["visits"].item(), 6 * 3 * 2)
        self.assertEqual(fresh.stats["active_sites"].item(), 6 * 3 * 2)

        ref_rep, cost_rep, _, _ = scalar_router(repeat_router, x, c)
        ref_fresh, cost_fresh, _, _ = scalar_router(fresh_router, x, c)
        torch.testing.assert_close(
            repeated.value, ref_rep, atol=2e-5, rtol=2e-5
        )
        torch.testing.assert_close(
            fresh.value, ref_fresh, atol=2e-5, rtol=2e-5
        )
        torch.testing.assert_close(
            repeated.cost, cost_rep, atol=2e-5, rtol=2e-5
        )
        torch.testing.assert_close(
            fresh.cost, cost_fresh, atol=2e-5, rtol=2e-5
        )
        self.assertGreater((repeated.value - fresh.value).abs().max(), 0)

        # Sites outside the gathered set are bitwise untouched.
        for ti in range(3):
            for bi in range(2):
                before = x[ti, bi].view(8, 4)
                rep_field = repeated.value[ti, bi].view(8, 4)
                fresh_field = fresh.value[ti, bi].view(8, 4)
                for s in (4, 5, 6, 7):
                    self.assertTrue(torch.equal(rep_field[s], before[s]))
                for s in (6, 7):
                    self.assertTrue(torch.equal(fresh_field[s], before[s]))

    def test_force_repeat_attribute_overrides(self):
        x = torch.randn(2, 2, 32)
        event_bias = [4, 3, 2, 1, 0, -1, -2, -3]
        high = self.biased_router(
            event_bias, [5, 4, -20, -20, -20, -20, -20, -20]
        )
        low = self.biased_router(
            event_bias, [-5, -4, -20, -20, -20, -20, -20, -20]
        )
        c = Settings(adaptive=True, sparse=True)
        self.assertIsNone(high.force_repeat)
        self.assertNotIn("force_repeat", high.state_dict())

        normal_high = high(x, c)
        high.force_repeat = False
        forced_fresh = high(x, c)
        self.assertEqual(normal_high.stats["repeats"].item(), 2 * 2 * 2)
        self.assertEqual(forced_fresh.stats["repeats"].item(), 0)
        self.assertGreater(
            (normal_high.value - forced_fresh.value).abs().max(), 0
        )
        ref, ref_cost, repeats, _ = scalar_router(
            high, x, c, force_repeat=False
        )
        torch.testing.assert_close(forced_fresh.value, ref, atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(forced_fresh.cost, ref_cost, atol=2e-5, rtol=2e-5)
        self.assertEqual(repeats, 0)
        for ti in range(2):
            for bi in range(2):
                for s in (6, 7):
                    self.assertTrue(
                        torch.equal(
                            forced_fresh.value[ti, bi].view(8, 4)[s],
                            x[ti, bi].view(8, 4)[s],
                        )
                    )

        normal_low = low(x, c)
        low.force_repeat = True
        forced_repeat = low(x, c)
        self.assertEqual(normal_low.stats["repeats"].item(), 0)
        self.assertEqual(forced_repeat.stats["repeats"].item(), 2 * 2 * 2)
        ref, ref_cost, repeats, _ = scalar_router(
            low, x, c, force_repeat=True
        )
        torch.testing.assert_close(forced_repeat.value, ref, atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(forced_repeat.cost, ref_cost, atol=2e-5, rtol=2e-5)
        self.assertEqual(repeats, 2 * 2 * 2)
        for ti in range(2):
            for bi in range(2):
                for s in (4, 5, 6, 7):
                    self.assertTrue(
                        torch.equal(
                            forced_repeat.value[ti, bi].view(8, 4)[s],
                            x[ti, bi].view(8, 4)[s],
                        )
                    )

    def test_no_future_or_batch_coupling(self):
        t, b, d = 4, 3, 32
        x = torch.randn(t, b, d)
        for sparse in (False, True):
            torch.manual_seed(202 + sparse)
            router = Router(d)
            c = Settings(adaptive=True, sparse=sparse)
            full = router(x, c)
            y = full.value

            future = x.clone()
            future[2:] = torch.randn_like(future[2:])
            y_future = router(future, c).value
            torch.testing.assert_close(y_future[:2], y[:2], atol=2e-5, rtol=2e-5)
            self.assertGreater((y_future[2:] - y[2:]).abs().max(), 0)

            past = x.clone()
            past[:2] = torch.randn_like(past[:2])
            y_past = router(past, c).value
            torch.testing.assert_close(y_past[2:], y[2:], atol=2e-5, rtol=2e-5)

            changed = x.clone()
            changed[:, 1] = torch.randn_like(changed[:, 1])
            y_batch = router(changed, c).value
            for lane in (0, 2):
                torch.testing.assert_close(
                    y_batch[:, lane], y[:, lane], atol=2e-5, rtol=2e-5
                )
            self.assertGreater((y_batch[:, 1] - y[:, 1]).abs().max(), 0)

            lane_costs = []
            for lane in range(b):
                lane_route = router(x[:, lane:lane + 1], c)
                torch.testing.assert_close(
                    lane_route.value[:, 0], y[:, lane], atol=2e-5, rtol=2e-5
                )
                lane_costs.append(lane_route.cost)
            torch.testing.assert_close(
                torch.stack(lane_costs).mean(),
                full.cost,
                atol=5e-5,
                rtol=2e-5,
            )

    def test_cost_has_nonzero_gradients(self):
        for sparse in (False, True):
            torch.manual_seed(303 + sparse)
            router = Router(32)
            x = torch.randn(2, 2, 32, requires_grad=True)
            route = router(x, Settings(adaptive=True, sparse=sparse))
            self.assertTrue(route.cost.requires_grad)
            route.cost.backward()
            self.assertIsNotNone(router.route.weight.grad)
            self.assertIsNotNone(router.route.bias.grad)
            self.assertTrue(torch.isfinite(router.route.weight.grad).all())
            self.assertTrue(torch.isfinite(router.route.bias.grad).all())
            self.assertGreater(router.route.weight.grad.abs().sum(), 0)
            self.assertGreater(router.route.bias.grad.abs().sum(), 0)
            self.assertIsNotNone(x.grad)
            self.assertTrue(torch.isfinite(x.grad).all())
            self.assertGreater(x.grad.abs().sum(), 0)

    def test_bf16_autocast_backward_finite(self):
        for sparse in (False, True):
            torch.manual_seed(404 + sparse)
            router = Router(32)
            x = torch.randn(2, 2, 32, requires_grad=True)
            with torch.autocast("cpu", dtype=torch.bfloat16):
                route = router(x, Settings(adaptive=True, sparse=sparse))
                loss = route.value.square().mean() + route.cost
            loss.backward()
            self.assertTrue(torch.isfinite(route.value).all())
            self.assertTrue(torch.isfinite(route.cost))
            self.assertTrue(torch.isfinite(x.grad).all())
            for name, param in router.named_parameters():
                if param.grad is not None:
                    self.assertTrue(
                        torch.isfinite(param.grad).all(), name
                    )

    def test_state_dict_and_initialization_compatibility(self):
        torch.manual_seed(505)
        reference = PrototypeRouter(32)
        torch.manual_seed(505)
        router = Router(32)
        self.assertEqual(
            list(reference.state_dict().keys()),
            list(router.state_dict().keys()),
        )
        for key, value in reference.state_dict().items():
            self.assertEqual(router.state_dict()[key].shape, value.shape)
            self.assertTrue(torch.equal(router.state_dict()[key], value))
        router.load_state_dict(reference.state_dict(), strict=True)
        self.assertEqual(
            list(router.named_parameters()),
            [
                ("route.weight", router.route.weight),
                ("route.bias", router.route.bias),
                ("tick.0.weight", router.tick[0].weight),
                ("tick.0.bias", router.tick[0].bias),
                ("tick.2.weight", router.tick[2].weight),
                ("tick.2.bias", router.tick[2].bias),
            ],
        )
        self.assertEqual(router.route.in_features, 32)
        self.assertEqual(router.route.out_features, 16)
        self.assertEqual(router.tick[0].in_features, 4)
        self.assertEqual(router.tick[0].out_features, 16)
        self.assertEqual(router.tick[2].in_features, 16)
        self.assertEqual(router.tick[2].out_features, 4)
        self.assertTrue(router.route.bias is not None)
        self.assertTrue(router.tick[0].bias is not None)
        self.assertTrue(router.tick[2].bias is not None)
        self.assertEqual(list(router.buffers()), [])


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(11)

    @staticmethod
    def reference(x):
        z = x.float().unflatten(-1, (8, -1))
        score = z.square().mean(-1)
        weight = score.softmax(-1)
        pool = (weight.unsqueeze(-1) * z).sum(-2)
        return (z + pool.unsqueeze(-2)).flatten(-2)

    def test_structure_and_state_dict_compatibility(self):
        workspace = Workspace(32)
        self.assertIsInstance(workspace, nn.Sequential)
        self.assertEqual(len(workspace), 3)
        self.assertIsInstance(workspace[0], nn.Linear)
        self.assertIsInstance(workspace[1], nn.SiLU)
        self.assertIsInstance(workspace[2], nn.Linear)
        self.assertEqual(workspace[0].in_features, 32)
        self.assertEqual(workspace[0].out_features, 13 * 32 // 4)
        self.assertEqual(workspace[2].in_features, 13 * 32 // 4)
        self.assertEqual(workspace[2].out_features, 32)

        torch.manual_seed(606)
        reference = nn.Sequential(
            nn.Linear(32, 13 * 32 // 4),
            nn.SiLU(),
            nn.Linear(13 * 32 // 4, 32),
        )
        torch.manual_seed(606)
        seeded = Workspace(32)
        self.assertEqual(
            list(reference.state_dict().keys()),
            list(seeded.state_dict().keys()),
        )
        for key, value in reference.state_dict().items():
            self.assertTrue(torch.equal(seeded.state_dict()[key], value))

        model = Tron3(Settings(width=32, vocab=32, layers=2))
        model_workspace = {
            key[len("workspace."):]: value
            for key, value in model.state_dict().items()
            if key.startswith("workspace.")
        }
        self.assertEqual(
            set(model_workspace),
            set(seeded.state_dict()),
        )
        for key, value in model_workspace.items():
            self.assertEqual(seeded.state_dict()[key].shape, value.shape)
        seeded.load_state_dict(model_workspace, strict=True)
        self.assertEqual(
            [name for name, _ in seeded.named_parameters()],
            [
                "0.weight",
                "0.bias",
                "2.weight",
                "2.bias",
            ],
        )
        self.assertEqual(list(seeded.buffers()), [])

    def test_reference_mlp_and_cross_site_broadcast(self):
        x = torch.randn(2, 3, 32)
        workspace = Workspace(32)
        captured = []
        handle = workspace[0].register_forward_pre_hook(
            lambda mod, args: captured.append(args[0].detach().clone())
        )
        out = workspace(x)
        handle.remove()
        self.assertEqual(out.shape, x.shape)
        self.assertTrue(torch.isfinite(out).all())
        mixed = captured[0]
        expected = self.reference(x)
        torch.testing.assert_close(mixed, expected, atol=1e-6, rtol=1e-5)

        # Loop reference: pool each token's eight sites and broadcast it.
        for ti in range(2):
            for bi in range(3):
                zz = x[ti, bi].float().view(8, 4)
                scores = torch.stack(
                    [zz[s].square().mean() for s in range(8)]
                )
                weight = scores.softmax(0)
                pool = sum(weight[s] * zz[s] for s in range(8))
                torch.testing.assert_close(
                    mixed[ti, bi].view(8, 4),
                    zz + pool,
                    atol=1e-6,
                    rtol=1e-5,
                )

        manual_out = workspace[2](workspace[1](workspace[0](mixed)))
        torch.testing.assert_close(out, manual_out, atol=1e-6, rtol=1e-5)

        # Changing site seven must alter the broadcast proposal at site zero.
        changed = x.clone()
        changed[..., 28:] = changed[..., 28:] + 0.5
        captured2 = []
        handle = workspace[0].register_forward_pre_hook(
            lambda mod, args: captured2.append(args[0].detach().clone())
        )
        out2 = workspace(changed)
        handle.remove()
        before_site0 = mixed.view(2, 3, 8, 4)[..., 0, :]
        after_site0 = captured2[0].view(2, 3, 8, 4)[..., 0, :]
        self.assertGreater(
            (after_site0 - before_site0).abs().max(), 0
        )
        torch.testing.assert_close(
            captured2[0], self.reference(changed), atol=1e-6, rtol=1e-5
        )
        self.assertGreater((out2 - out).abs().max(), 0)

    def test_no_future_or_batch_coupling_and_bf16_backward(self):
        x = torch.randn(3, 2, 32)
        workspace = Workspace(32)
        y = workspace(x)

        future = x.clone()
        future[1:] = torch.randn_like(future[1:])
        torch.testing.assert_close(
            workspace(future)[:1], y[:1], atol=2e-5, rtol=2e-5
        )

        changed = x.clone()
        changed[:, 1] = torch.randn_like(changed[:, 1])
        y_changed = workspace(changed)
        torch.testing.assert_close(
            y_changed[:, 0], y[:, 0], atol=2e-5, rtol=2e-5
        )
        self.assertGreater(
            (y_changed[:, 1] - y[:, 1]).abs().max(), 0
        )
        for lane in range(2):
            torch.testing.assert_close(
                workspace(x[:, lane:lane + 1])[:, 0],
                y[:, lane],
                atol=2e-5,
                rtol=2e-5,
            )

        torch.manual_seed(707)
        workspace = Workspace(32)
        grad_x = torch.randn(2, 2, 32, requires_grad=True)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            out = workspace(grad_x)
            loss = out.square().mean()
        loss.backward()
        self.assertTrue(torch.isfinite(out).all())
        self.assertTrue(torch.isfinite(grad_x.grad).all())
        for name, param in workspace.named_parameters():
            if param.grad is not None:
                self.assertTrue(torch.isfinite(param.grad).all(), name)


if __name__ == "__main__":
    unittest.main()
