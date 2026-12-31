import unittest

import torch

from slate.rootLock import checkRoot, rootRead


def serialRead(value, gate, trigger, memory, reset):
    connection, clock = memory.detach()
    rows = []
    for t in range(len(value)):
        if reset is not None and reset[t]:
            connection, clock = torch.zeros_like(memory)
        local, signal, score = value[t].float(), gate[t].float(), trigger[t].float()
        rows.append(local + signal * connection)
        sign = local.sign() + (local - local.detach())
        threshold = (score > .5).float() + (score - score.detach())
        write = (clock == 0) * threshold
        connection = connection + write * (sign - connection)
        clock = torch.where(write.detach().bool(), 8., (clock - 1).clamp_min(0))
    return torch.stack(rows).to(value.dtype), torch.stack((connection, clock)).detach()


class RootLockTests(unittest.TestCase):
    def testSerialGradients(self):
        rng = torch.Generator().manual_seed(14)
        for dtype in (torch.float32, torch.bfloat16):
            inputs = [torch.randn(13, 61, generator=rng).T.to(dtype).requires_grad_()
                      for _ in range(3)]
            memory = torch.zeros(2, 13)
            memory[0] = -1
            memory[1] = torch.arange(13) % 9
            memory.requires_grad_()
            reset = torch.arange(61) % 23 == 7
            grad = torch.randn(61, 13, generator=rng).to(dtype)
            results = []
            for read in (serialRead, rootRead):
                out, carry = read(*inputs, memory, reset)
                self.assertFalse(carry.requires_grad)
                self.assertEqual(carry.dtype, torch.float32)
                grads = torch.autograd.grad(out, [*inputs, memory], grad, allow_unused=True)
                self.assertIsNone(grads[-1])
                results.append((out, carry, *grads[:3]))
            torch.testing.assert_close(*results, atol=0, rtol=0)

    def testNoWriteDistractors(self):
        value = -torch.ones(64, 1)
        value[0] = 2
        trigger = torch.full_like(value, .5)
        trigger[0] = .51
        gate = torch.arange(64).float()[:, None] - 32
        memory = torch.zeros(2, 1)
        out, carry = rootRead(value, gate, trigger, memory, None)
        self.assertEqual(out[0].item(), 2)
        torch.testing.assert_close(out[1:], value[1:] + gate[1:])
        torch.testing.assert_close(carry, torch.tensor([[1.], [0.]]))
        self.assertEqual(memory.count_nonzero().item(), 0)

    def testRefractoryAcrossChunks(self):
        value = -torch.ones(11, 1)
        value[0] = 1
        ones = torch.ones_like(value)
        memory = torch.zeros(2, 1)
        for t, remaining in enumerate([8, 7, 6, 5, 4, 3, 2, 1, 0, 8, 7]):
            out, memory = rootRead(value[t:t+1], ones[:1], ones[:1], memory, None)
            self.assertEqual(out.item(), 1 if t == 0 else 0 if t <= 9 else -2)
            self.assertEqual(memory[0].item(), 1 if t < 9 else -1)
            self.assertEqual(memory[1].item(), remaining)

    def testDocumentReset(self):
        value = torch.tensor([[1.], [-1.], [-1.], [1.]], requires_grad=True)
        gate = torch.ones_like(value, requires_grad=True)
        trigger = torch.ones_like(value, requires_grad=True)
        reset = torch.tensor([False, False, True, False])
        out, carry = rootRead(value, gate, trigger, torch.zeros(2, 1), reset)
        torch.testing.assert_close(out[:, 0], torch.tensor([1., 0., -1., 0.]))
        torch.testing.assert_close(carry, torch.tensor([[-1.], [7.]]))
        out[2:].sum().backward()
        for x in (value, gate, trigger):
            self.assertEqual(x.grad[:2].count_nonzero().item(), 0)
        self.assertEqual(trigger.grad[2].item(), -1.)

    def testCheckRoot(self):
        checkRoot("cpu")
