import json
import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

from delps.data import protocol, support
from delps.model import Prompt, project, teacher_logits, update


class Core(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.initial = torch.randn(8, 16)
        self.initial[:4] = 0
        self.module = Prompt(self.initial, hidden=4)
        self.words = torch.randn(3, 16)

    def test_svd_and_formula(self):
        m = self.module
        basis = torch.cat((m.sem, m.sty))
        torch.testing.assert_close(
            basis, torch.linalg.svd(self.initial, full_matrices=False).Vh[:5]
        )
        torch.testing.assert_close(basis @ basis.T, torch.eye(5), atol=1e-6, rtol=1e-5)
        down, _, up = m.generator
        hidden = (self.words @ down.weight.T + down.bias).relu()
        expected = (hidden @ up.weight.T + up.bias).reshape(3, 8, 5) @ basis
        torch.testing.assert_close(m(self.words), expected)
        self.assertEqual(m(torch.randn(7, 16)).shape, (7, 8, 16))

    def test_kl_path(self):
        m = self.module
        output = m(self.words, distill=True)
        torch.testing.assert_close(output, m(self.words))
        output.square().sum().backward()
        self.assertGreater(m.sem.grad.norm().item(), 0)
        self.assertIsNone(m.sty.grad)
        self.assertTrue(all(p.grad is None for p in m.generator.parameters()))

    def test_projector(self):
        g = torch.randn(2, 16)
        b = torch.randn(3, 16)
        expected = g @ (torch.eye(16) - b.T @ torch.linalg.inv(b @ b.T) @ b)
        torch.testing.assert_close(project(g, b), expected)
        b[1] = b[0]
        self.assertLess((project(g, b) @ b.T).abs().max().item(), 1e-5)

    def test_teacher_image_conditioning(self):
        f = torch.eye(2)
        bank = torch.stack((f, -f))
        expected = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
        torch.testing.assert_close(
            teacher_logits(f, bank, 0.01, 1.0), expected, atol=1e-5, rtol=1e-5
        )

    def test_step(self):
        class Student(nn.Module):
            scale = 1.0

            def forward(inner, x, distill=False):
                return x @ inner.prompt(self.words, distill).mean(1).T

        model = Student()
        model.prompt = self.module
        old = self.module.sty.detach().clone()
        sem = self.module.sem.detach().clone()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        losses = update(
            model,
            optimizer,
            torch.eye(16)[:3],
            torch.arange(3),
            torch.randn(3, 4, 16),
            0.1,
            1,
            0,
            0,
        )
        self.assertTrue(losses.isfinite().all())
        delta = self.module.sty.detach() - old
        self.assertGreater(delta.norm().item(), 0)
        self.assertLess((delta @ sem.T).abs().max().item(), 1e-6)

    def test_shared_context_and_reload(self):
        m = Prompt(self.initial, shared=True)
        m.register_buffer("shared_word", self.words.mean(0, keepdim=True))
        source = m(self.words)
        target = m(torch.randn(5, 16))
        torch.testing.assert_close(source[0], target[4])
        restored = Prompt(self.initial, shared=True)
        restored.register_buffer("shared_word", torch.zeros(1, 16))
        restored.load_state_dict(m.state_dict())
        torch.testing.assert_close(source, restored(self.words))

    def test_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "test"
            folder.mkdir()
            data = {
                part: [
                    [f"{part}/{i}/{j}", i, str(i)]
                    for i in reversed(range(5))
                    for j in range(5)
                ]
                for part in ("train", "test")
            }
            (folder / "split_test.json").write_text(json.dumps(data))
            train, tests = protocol(root, "base", "test")
            self.assertEqual(list(train), ["0", "1", "2"])
            self.assertTrue(set(train).isdisjoint(tests["novel"]))
            self.assertEqual(support(train, 2, 1), support(train, 2, 1))
            with self.assertRaises(ValueError):
                support(train, 6, 1)
            data["test"][0] = data["train"][0]
            (folder / "split_test.json").write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "overlap"):
                protocol(root, "base", "test")


if __name__ == "__main__":
    unittest.main()
