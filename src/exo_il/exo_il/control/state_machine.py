from collections import OrderedDict
import math
from ..contracts import GateState, GateDecision, ns


class PrepareConfirmWithdrawRecoverFSM:
    """Single fast-tick owner. Withdraw invalidates all known plans immediately.
    Recovery requires evidence sampled after the withdrawal and an unseen plan
    anchored after withdrawal. FAULT is latched until an explicit reset.

    Plan tracking uses a revocation watermark (``last_withdraw``) plus bounded,
    expiration-pruned ``OrderedDict`` tables (no heaps with stale duplicates)
    so ALL internal containers remain strictly ``<= max_tracked_plans``.
    """
    def __init__(self, *, max_tracked_plans: int = 256):
        if max_tracked_plans < 1:
            raise ValueError("max_tracked_plans must be >= 1")
        self.max_tracked_plans = int(max_tracked_plans)
        self.state = GateState.IDLE
        self._seen_meta: OrderedDict[str, tuple[int, int]] = OrderedDict()  # plan_id -> (t_expire, t_anchor)
        self._revoked_expire: OrderedDict[str, int] = OrderedDict()  # plan_id -> t_expire
        self.revocation_epoch = 0
        self.last_withdraw = -1
        self.last_tick = -1
        self.plan_id = None
        self.lead = None

    @property
    def seen(self) -> frozenset[str]:
        return frozenset(self._seen_meta.keys())

    @property
    def revoked(self) -> frozenset[str]:
        return frozenset(self._revoked_expire.keys())

    def _prune_expired(self, now: int) -> None:
        expired_seen = [pid for pid, (exp, _) in self._seen_meta.items() if exp <= now]
        for pid in expired_seen:
            del self._seen_meta[pid]
        expired_revoked = [pid for pid, exp in self._revoked_expire.items() if exp <= now]
        for pid in expired_revoked:
            del self._revoked_expire[pid]

    def _track_seen(self, plan, now: int) -> None:
        t_expire = int(plan.t_expire)
        t_anchor = int(plan.t_anchor)
        if t_expire <= now or (self.last_withdraw >= 0 and t_anchor <= self.last_withdraw):
            return
        if plan.plan_id in self._seen_meta:
            prev_exp, prev_anchor = self._seen_meta[plan.plan_id]
            if t_expire > prev_exp:
                self._seen_meta[plan.plan_id] = (t_expire, prev_anchor)
            self._seen_meta.move_to_end(plan.plan_id)
            return
        self._seen_meta[plan.plan_id] = (t_expire, t_anchor)
        while len(self._seen_meta) > self.max_tracked_plans:
            self._seen_meta.popitem(last=False)

    def invalidate(self, t_now):
        now = int(ns(t_now))
        self.last_withdraw = now
        self.revocation_epoch += 1
        self._prune_expired(now)
        # Any plan with t_anchor <= last_withdraw is already rejected in O(1) by the
        # anchor watermark; only unexpired future-anchored plans need explicit IDs.
        for pid, (t_expire, t_anchor) in self._seen_meta.items():
            if t_expire > now and t_anchor > now:
                prev = self._revoked_expire.get(pid)
                if prev is None or t_expire > prev:
                    self._revoked_expire[pid] = t_expire
                self._revoked_expire.move_to_end(pid)
        self._seen_meta.clear()
        while len(self._revoked_expire) > self.max_tracked_plans:
            self._revoked_expire.popitem(last=False)
        self.plan_id = None
        self.lead = None
        self.state = GateState.WITHDRAW

    def tick(self, t_now, *, p_prepare=0., p_applicable=0., imu_confirm=False,
             lead=None, evidence_id='', evidence_time=-1, plan=None, withdraw=False,
             fault=False, reset_fault=False, stopped=False):
        now = int(ns(t_now))
        if now <= self.last_tick:
            raise ValueError("FSM ticks must strictly increase")
        self.last_tick = now
        self._prune_expired(now)
        if plan is not None:
            self._track_seen(plan, now)
        valid = (plan is not None and plan.valid_at(now) and plan.plan_id not in self._revoked_expire)
        if valid and self.last_withdraw >= 0:
            # Applies on every post-withdraw tick, including PREPARE and ACTIVE;
            # a delayed in-flight old plan, a plan with unknown (None) evidence time,
            # or a plan replanned from stale pre-withdraw sensor evidence must not
            # recover or replace a fresh recovery plan.
            plan_evidence_time = int(plan.evidence_time_ns) if plan.evidence_time_ns is not None else None
            valid = bool(
                plan.t_anchor > self.last_withdraw
                and plan_evidence_time is not None
                and self.last_withdraw < plan_evidence_time <= now
                and evidence_time is not None
                and self.last_withdraw < int(evidence_time) <= now
                and evidence_id
                and evidence_id == plan.evidence_id
            )
        if not all(math.isfinite(v) and 0 <= v <= 1 for v in (p_prepare, p_applicable)):
            fault = True
        if fault:
            self.invalidate(now); self.state = GateState.FAULT
        elif self.state == GateState.FAULT:
            if reset_fault:
                self.invalidate(now)
        elif withdraw or stopped:
            self.invalidate(now)
        elif self.state == GateState.ACTIVE and not valid:
            self.invalidate(now)
        elif self.state == GateState.WITHDRAW:
            self.state = GateState.RECOVER
        elif self.state == GateState.RECOVER:
            plan_evidence_time = (
                int(plan.evidence_time_ns)
                if (plan is not None and plan.evidence_time_ns is not None)
                else None
            )
            fresh = bool(
                valid
                and plan.t_anchor > self.last_withdraw
                and plan_evidence_time is not None
                and self.last_withdraw < plan_evidence_time <= now
                and evidence_time is not None
                and self.last_withdraw < int(evidence_time) <= now
                and evidence_id
                and evidence_id == plan.evidence_id
            )
            if fresh and p_prepare >= .5:
                self.state = GateState.PREPARE
        elif self.state == GateState.IDLE and p_prepare >= .5:
            self.state = GateState.PREPARE
        if self.state == GateState.PREPARE:
            if p_prepare < .5:
                self.state = GateState.IDLE
            elif valid and imu_confirm and p_applicable >= .5 and lead in (0, 1):
                self.state = GateState.ACTIVE
        if self.state == GateState.ACTIVE:
            if not imu_confirm or p_applicable < .5 or lead not in (0, 1):
                self.invalidate(now)
            else:
                self.plan_id, self.lead = plan.plan_id, lead
        active = self.state == GateState.ACTIVE
        return GateDecision(now, self.state, (1., 1.) if active else (0., 0.),
                            self.plan_id if active else None, self.lead if active else None,
                            'confirmed' if active else self.state.value.lower())
