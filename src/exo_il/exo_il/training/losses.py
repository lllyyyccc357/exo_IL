"""Differentiable stages 1/2/3. Masks are True for valid labels.
All-missing losses are graph-connected zero. Missing NaN targets are sanitized
before arithmetic, not multiplied by zero after producing NaNs.
"""
import torch
from torch.nn import functional as F


def masked_mean(value, mask=None):
    if mask is None:
        return value.mean()
    mask = mask.bool()
    while mask.ndim < value.ndim:
        mask = mask.unsqueeze(-1)
    mask = mask.expand_as(value)
    return torch.where(mask, value, torch.zeros_like(value)).sum()/mask.sum().clamp_min(1)


def clean_pair(pred, target, mask):
    if mask is None:
        return pred, target
    while mask.ndim < pred.ndim:
        mask = mask.unsqueeze(-1)
    return torch.where(mask.bool(), pred, 0.), torch.where(mask.bool(), target, 0.)


def regression(pred, target, mask=None, scale=1.):
    scale = torch.as_tensor(scale, device=pred.device, dtype=pred.dtype)
    if not torch.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("positive finite torque scales required")
    pred, target = clean_pair(pred, target, mask)
    return masked_mean(((pred-target)/scale).square(), mask)


def binary(pred, target, mask=None):
    pred, target = clean_pair(pred, target, mask)
    return masked_mean(F.binary_cross_entropy(pred.clamp(1e-6, 1-1e-6), target, reduction='none'), mask)


def fast_loss(output, target, valid=None, motion_valid=None):
    p, t = clean_pair(output['phase_unit'], target['phase_unit'], valid)
    phase = masked_mean(1-F.cosine_similarity(p, t, dim=-1), valid)
    toe = binary(output['toe_off_probability'], target['toe_off_probability'], valid)
    logits, labels = output['motion_logits'], target['motion_class']
    if motion_valid is not None:
        logits = torch.where(motion_valid[..., None].bool(), logits, 0.)
        labels = torch.where(motion_valid.bool(), labels, 0)
    motion = masked_mean(F.cross_entropy(logits.reshape(-1, 5), labels.reshape(-1).long(), reduction='none').reshape_as(labels), motion_valid)
    return phase+toe+motion


def kd_loss(student, teacher, student_task, teacher_task, valid=None, task_valid=None, torque_scale=1.,
            w_cosine=1., w_feature=1., w_task=1.):
    s, t = clean_pair(student, teacher.detach(), valid)
    cosine = masked_mean(1-F.cosine_similarity(s, t, dim=-1), valid)
    feature = regression(s, t, valid)
    task = regression(student_task, teacher_task.detach(), task_valid, torque_scale)
    return w_cosine*cosine + w_feature*feature + w_task*task


def fusion_loss(output, target, valid=None, candidate_valid=None, torque_scale=1.):
    return (binary(output['p_prepare'], target['p_prepare'], valid) +
            binary(output['p_applicable'], target['p_applicable'], valid) +
            regression(output['candidates'], target['candidates'], candidate_valid, torque_scale))


def flow_matching_loss(head, x0, x1, s, condition, valid=None, torque_scale=1.):
    x0, x1 = clean_pair(x0, x1, valid)
    xs, velocity = head.path(x0, x1, s)
    return regression(head(xs, s, condition), velocity, valid, torque_scale)


L_fast = fast_loss
L_KD = kd_loss
L_fusion = fusion_loss
L_FM = flow_matching_loss
