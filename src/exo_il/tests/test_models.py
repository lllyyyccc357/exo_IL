import unittest
import tempfile
from pathlib import Path
import _support
import torch
from torch import nn
from exo_il.models.fast_tcn import FastGaitTCN
from exo_il.models.tiny_student import TinyIMUStudent
from exo_il.models.imu_teacher import IMUDINOTeacherAdapter
from exo_il.models.vision import LightweightVisionEncoder, HandheldEncoder
from exo_il.models.fusion import CausalMultimodalFusion
from exo_il.models.heads import ApplicabilityHeads
from exo_il.models.flow import ConditionalFlowMatchingHead

torch.set_num_threads(1)


class TeacherBackend(nn.Module):
    def __init__(self):
        super().__init__(); self.linear = nn.Linear(96, 12)

    def forward(self, imu, patch_mask):
        return self.linear(imu.reshape(-1, 8, 96)).masked_fill(~patch_mask[..., None], 0)


class ModelTests(unittest.TestCase):
    def setUp(self): torch.manual_seed(1)

    def test_tcn_shapes_parameter_budget_and_unit_phase(self):
        m = FastGaitTCN().eval()
        self.assertLess(sum(p.numel() for p in m.parameters()), 300_000)
        out = m(torch.randn(2, 2, 32, 6))
        self.assertEqual(out['phase_unit'].shape, (2, 2, 2))
        self.assertEqual(out['toe_off_probability'].shape, (2, 2))
        self.assertEqual(out['motion_logits'].shape, (2, 5))
        torch.testing.assert_close(out['phase_unit'].norm(dim=-1), torch.ones(2, 2))

    def test_tcn_exact_causality(self):
        m = FastGaitTCN().eval(); x = torch.randn(2, 2, 32, 6)
        mask = torch.ones(2, 2, 32, dtype=torch.bool); age = torch.zeros(2, 2, 32)
        before = m.forward_sequence(x, mask, age)
        x[:, :, 17:] = torch.randn_like(x[:, :, 17:])*100
        mask[:, :, 17:] = False; age[:, :, 17:] = 100
        after = m.forward_sequence(x, mask, age)
        for key in before:
            a, b = (before[key][:, :17], after[key][:, :17]) if key == 'motion_logits' else (before[key][:, :, :17], after[key][:, :, :17])
            self.assertTrue(torch.equal(a, b), key)

    def test_tcn_missing_nan_sanitized(self):
        out = FastGaitTCN()(torch.full((1, 2, 32, 6), float('nan')), torch.zeros(1, 2, 32, dtype=torch.bool))
        self.assertTrue(all(torch.isfinite(x).all() for x in out.values()))

    def test_student_missing_and_all_missing(self):
        m = TinyIMUStudent().eval(); x = torch.randn(2, 2, 128, 6)
        mask = torch.rand(2, 2, 128) > .3; mask[0] = False; mask[1, 0, :16] = False
        first = m(x, mask); x[~mask] = float('nan'); second = m(x, mask)
        self.assertEqual(second['tokens'].shape, (2, 2, 8, 192))
        self.assertEqual(second['projected'].shape, (2, 2, 8, 128))
        self.assertTrue(torch.equal(first['tokens'], second['tokens']))
        self.assertTrue(torch.isfinite(second['tokens']).all())
        self.assertEqual(second['projected'][0].abs().sum(), 0)
        self.assertEqual(second['tokens'][1, 0, 0].abs().sum(), 0)

    def test_student_leg_weight_sharing(self):
        x = torch.randn(1, 1, 128, 6).expand(-1, 2, -1, -1)
        out = TinyIMUStudent().eval()(x, torch.ones(1, 2, 128, dtype=torch.bool))
        self.assertTrue(torch.equal(out['tokens'][:, 0], out['tokens'][:, 1]))

    def test_teacher_missing_weights_fail(self):
        with self.assertRaises(NotImplementedError): IMUDINOTeacherAdapter()
        with self.assertRaises(FileNotFoundError): IMUDINOTeacherAdapter(weights_path='/no/such/weights.pt')

    def test_teacher_explicit_backend_mask_contract(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'weights.pt'; torch.save(TeacherBackend().state_dict(), path)
            m = IMUDINOTeacherAdapter(TeacherBackend(), path, 12)
            mask = torch.ones(1, 2, 128, dtype=torch.bool); mask[:, 0] = False; mask[:, 1, :16] = False
            x = torch.randn(1, 2, 128, 6); x[~mask] = float('nan')
            out = m(x, mask)
            self.assertTrue(torch.isfinite(out['tokens']).all())
            self.assertEqual(out['tokens'][:, 0].abs().sum(), 0)
            self.assertEqual(out['tokens'][:, 1, 0].abs().sum(), 0)
            m.train(); self.assertFalse(m.backend.training)

    def test_fusion_block_causality_exact(self):
        m = CausalMultimodalFusion().eval(); x = torch.randn(2, 4, 19, 128)
        before = m(x); x[:, 2:] *= 100
        after = m(x)
        self.assertTrue(torch.equal(before[:, :2], after[:, :2]))

    def test_fusion_missing_prefix_and_all_missing(self):
        m = CausalMultimodalFusion().eval(); x = torch.randn(2, 4, 19, 128)
        mask = torch.ones(2, 4, 19, dtype=torch.bool); mask[0] = False; mask[1, :2] = False
        out = m(x, mask); x[~mask] = float('nan'); again = m(x, mask)
        self.assertTrue(torch.isfinite(out).all()); self.assertTrue(torch.equal(out, again))
        self.assertEqual(out[~mask].abs().sum(), 0)

    def test_complete_neural_slow_path(self):
        student = TinyIMUStudent()(torch.randn(2, 2, 128, 6), torch.ones(2, 2, 128, dtype=torch.bool))
        vision = LightweightVisionEncoder()(torch.rand(2, 3, 32, 32))
        handheld = HandheldEncoder()(torch.rand(2, 4))
        tokens = torch.cat((student['projected'].reshape(2, 16, 128), vision, handheld), 1)
        fused = CausalMultimodalFusion()(tokens[:, None].expand(-1, 4, -1, -1))
        out = ApplicabilityHeads()(fused[:, -1].mean(1))
        self.assertEqual(out['candidates'].shape, (2, 2, 4, 2, 4))
        out['candidates'].sum().backward()

    def test_flow_path_euler_and_gradient(self):
        m = ConditionalFlowMatchingHead(steps=4)
        x0, x1 = torch.zeros(2, 64), torch.ones(2, 64)
        xs, v = m.path(x0, x1, torch.tensor([0., 1.]))
        self.assertTrue(torch.equal(xs[0], x0[0])); self.assertTrue(torch.equal(xs[1], x1[1]))
        self.assertTrue(torch.equal(v, x1))
        condition = torch.randn(2, 128, requires_grad=True)
        y = m.sample(condition, x0); y.sum().backward()
        self.assertTrue(torch.isfinite(condition.grad).all())
        with self.assertRaises(ValueError): m.sample(condition, steps=0)
        # Constant velocity integrates exactly, independent of step count.
        for p in m.parameters(): nn.init.zeros_(p)
        nn.init.ones_(m.net[-1].bias)
        for steps in (1, 4, 8): torch.testing.assert_close(m.sample(condition, x0, steps), x1)

    def test_all_missing_student_fusion_backward_finite(self):
        student, fusion = TinyIMUStudent(), CausalMultimodalFusion()
        x = torch.full((1, 2, 128, 6), float('nan'), requires_grad=True)
        student(x, torch.zeros(1, 2, 128, dtype=torch.bool))['projected'].sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        tokens = torch.full((1, 4, 19, 128), float('nan'), requires_grad=True)
        fusion(tokens, torch.zeros(1, 4, 19, dtype=torch.bool)).sum().backward()
        self.assertTrue(torch.isfinite(tokens.grad).all())

    def test_vision_missing_nan_is_zero(self):
        out = LightweightVisionEncoder()(torch.full((2, 3, 32, 32), float('nan')), torch.zeros(2, dtype=torch.bool))
        self.assertTrue(torch.equal(out, torch.zeros_like(out)))
