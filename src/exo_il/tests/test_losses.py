import unittest
import _support
import torch
from exo_il.training.losses import *
from exo_il.models.flow import ConditionalFlowMatchingHead


class LossTests(unittest.TestCase):
    def test_stage_one_backprop_and_mask(self):
        phase = torch.randn(2, 2, 2, requires_grad=True)
        logits = torch.randn(2, 5, requires_grad=True)
        toe = torch.rand(2, 2, requires_grad=True)
        mask = torch.tensor([[True, False], [True, True]])
        target_phase = torch.randn(2, 2, 2); target_phase[~mask] = float('nan')
        target_toe = torch.ones(2, 2); target_toe[~mask] = float('nan')
        loss = L_fast({'phase_unit': phase, 'toe_off_probability': toe, 'motion_logits': logits},
                      {'phase_unit': target_phase, 'toe_off_probability': target_toe, 'motion_class': torch.tensor([1, -100])},
                      mask, torch.tensor([True, False]))
        loss.backward()
        for p in (phase, logits, toe): self.assertTrue(torch.isfinite(p.grad).all())
        self.assertEqual(toe.grad[0, 1], 0)

    def test_kd_all_terms_and_teacher_detached(self):
        student = torch.randn(2, 8, 128, requires_grad=True)
        teacher = torch.randn_like(student, requires_grad=True)
        task = torch.randn(2, 2, requires_grad=True)
        loss = L_KD(student, teacher, task, torch.ones_like(task), torque_scale=10)
        loss.backward()
        self.assertIsNone(teacher.grad)
        self.assertGreater(student.grad.abs().sum(), 0); self.assertGreater(task.grad.abs().sum(), 0)

    def test_fusion_and_flow_differentiable(self):
        p = torch.tensor([.4, .6], requires_grad=True)
        actions = torch.randn(2, 2, 4, 2, 4, requires_grad=True)
        loss = L_fusion({'p_prepare': p, 'p_applicable': p, 'candidates': actions},
                        {'p_prepare': torch.ones(2), 'p_applicable': torch.zeros(2), 'candidates': torch.ones_like(actions)},
                        torque_scale=torch.tensor([1., 10., 1., 1.]))
        head = ConditionalFlowMatchingHead(); condition = torch.randn(2, 128, requires_grad=True)
        loss = loss + L_FM(head, torch.zeros(2, 64), torch.ones(2, 64), torch.tensor([.2, .8]), condition)
        loss.backward()
        for value in (p, actions, condition): self.assertTrue(torch.isfinite(value.grad).all())
        self.assertTrue(all(p.grad is not None for p in head.parameters()))

    def test_all_missing_zero_loss_finite_zero_gradient(self):
        x = torch.randn(2, 3, requires_grad=True); target = torch.full_like(x, float('nan'))
        loss = regression(x, target, torch.zeros(2, dtype=torch.bool))
        self.assertEqual(loss.item(), 0); loss.backward()
        self.assertTrue(torch.equal(x.grad, torch.zeros_like(x)))

    def test_torque_normalization_exact(self):
        self.assertAlmostEqual(regression(torch.tensor([10.]), torch.tensor([0.]), scale=10).item(), 1.)
        with self.assertRaises(ValueError): regression(torch.ones(1), torch.ones(1), scale=0)
