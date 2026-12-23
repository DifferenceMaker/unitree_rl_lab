"""goal-pose walk (line gp, wave gp1; design of 2026-12-22 afternoon + decisions D1-D2 of 2026-12-23): the Isaac Lab side. The task,
the formulas and the worked numbers: mdp/gp_core.py (pure torch, tested by scripts/test_gp_terms.py) and aspired-isaac-lab
scripts/queue/gp1/GP_DESIGN.md. The target: this policy brings the torso to 1 cm / 1 deg (true error); the observed box (enter 3 cm /
2 deg, leave 5 cm / 4 deg) is only the "stop stepping" edge.

  GoalPoseCommand    a SlewVelocityCommand subclass (every curriculum and event of the parent that asserts or writes the slew term keeps
                     working: slew_dec_ramp, the hand-over hold, the command-range ladders). One goal per SEGMENT (GOAL: T_nom + 2-4 s;
                     LEAD: a lead goal walked 1-3 s, then a GOAL from wherever the walk is = a mid-walk start; NONE: the parent's 3 s
                     hand-over hold after a balance-bank start). Each env step it computes the torso pose, e_true, e_obs (gp_core.ObsModel),
                     the slots, the fine view, the observed box, and writes c (the reward's command) into vel_command_b. No timer: the
                     segment's length is never observed and no reward reads it.
  goal_slots / goal_fine / goal_privileged   the observations (policy: slots in the parent's command columns + the fine view; critic: the
                     same + the TRUE error coarse and fine, lead, goal)
  gp_pose_wide / gp_pose_fine   the dense pose income on e_true (kernels 4 cm / 4 deg and 2 cm / 2 deg); gp_steps the price per real
                     touchdown inside the observed zone; gp_touchdown the price on the touchdown speed^2 inside the observed zone
The mirror map (mdp/symmetry.py, keyed by the term NAME) learns the three new observation terms here, at import.

Proof of life (JOB_VALIDITY 13) every PROOF_EVERY env steps: segments, LANDINGS (the first stop inside 0.30 m: both feet down, no real
touchdown for 0.75 s) with the TRUE torso error, the precision ladder (the share of landings within 1 cm / 1 deg, 2 cm / 2 deg, 3 cm /
3 deg), the observed-minus-true error, the time to the landing, the
touchdowns to and after it, the touchdown speeds near the goal, the observation model's counters, and the MEASURED LEDGER: the per-second
income of every reward term split by regime (walking, still off the box, inside the box moving, stopped inside the box, no goal).
Added 2026-12-23 for the robot-noise rows (printed in every row; no random draw, nothing the policy or the reward reads): the observed
box BY SOURCE (far = the localiser / before the marker fix, near = the markers / after it): env-seconds inside, exits per minute
inside, FALSE exits per minute (the true error still inside the leave edge), and the HAND-OVER the stack makes (inside the observed
box GOAL_HOLD_S = 1 s without an exit -> the balance request): its share of the goal segments, the time to it, the TRUE error at it.
"""
from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
from isaaclab.utils import configclass

from . import gp_core as C
from . import s10 as S10
from . import symmetry as _sym
from .lm7j import SlewVelocityCommand, SlewVelocityCommandCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

# the mirror rules of the new observation terms (symmetry.py raises on an unknown term name)
_sym._TERM_KIND.setdefault("goal_slots", ("signs", (1.0, -1.0, -1.0)))
_sym._TERM_KIND.setdefault("goal_fine", ("signs", (1.0, -1.0, -1.0)))
_sym._TERM_KIND.setdefault("goal_privileged", ("signsn", (1.0, -1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0)))

PROOF_EVERY = 480            # env steps (20 iterations of 24): a 90-iteration smoke prints 4 proof blocks
REGIMES = ("walking_far", "walking_near", "still_far", "still_near", "box_moving", "stopped_in_box", "no_goal")   # far / near: the
#                                                                     observed distance beyond / inside ZONE (0.30 m), outside the box


def _ids(env_ids, n, device) -> torch.Tensor:
    if isinstance(env_ids, slice):
        return torch.arange(n, device=device)[env_ids]
    return torch.as_tensor(env_ids, device=device, dtype=torch.long)


class GoalPoseCommand(SlewVelocityCommand):
    cfg: "GoalPoseCommandCfg"

    def __init__(self, cfg: "GoalPoseCommandCfg", env):
        super().__init__(cfg, env)
        N, dev = self.num_envs, self.device
        z = lambda *s: torch.zeros(*s, device=dev)                                         # noqa: E731
        b = lambda *s: torch.zeros(*s, dtype=torch.bool, device=dev)                       # noqa: E731
        self.goal_w, self.e_true, self.e_obs, self.slots, self.fine = z(N, 3), z(N, 3), z(N, 3), z(N, 3), z(N, 3)
        self.seg_age, self.seg_len = z(N), z(N)
        self.phase = torch.zeros(N, dtype=torch.long, device=dev)
        self.kind = torch.zeros(N, dtype=torch.long, device=dev)
        self.at_goal, self.landed, self._left = b(N), b(N), b(N)
        self.land_e, self.land_eo, self.land_t, self.land_td = z(N, 3), z(N, 3), z(N), z(N)
        self.land_mv, self.land_b = z(N), z(N)                         # at the landing: |true pose now - the pose behind e_obs|, |bias|
        self.seg_td, self.td_after, self.left_after = z(N), z(N), z(N)
        self.box_run, self.hand_t, self.hand_e, self.handed, self.hand_near = z(N), z(N), z(N, 3), b(N), b(N)   # the hand-over (proof)
        self._box_acc = z(8)       # env-steps inside far / near, exits far / near, false exits far / near, goal env-steps, on near
        self._torso_j = int(self.robot.find_joints("torso_joint")[0][0])
        self.box = C.reach_box(cfg.reach_xy, cfg.reach_yaw_deg, cfg.leave_xy, cfg.leave_yaw_deg)   # asserts leave > enter
        self.om = C.ObsModel(N, float(env.step_dt), dev, dict(cfg.obs))
        self._vz_prev = z(N, 2)
        self._P = self._proof_reset()
        self._led, self._led_n, self._steps = None, torch.zeros(len(REGIMES), dtype=torch.float64), 0
        print(f"[gp] goal command (torso pose = torso_link point {C.TORSO_POINT}, heading = torso_link yaw): slots = clip(K e_obs), K "
              f"({cfg.k_xy:g}, {cfg.k_xy:g}, {cfg.k_yaw:g}) /s, box {tuple(cfg.box_lo)} .. {tuple(cfg.box_hi)}; fine view e_obs / "
              f"{tuple(round(x, 4) for x in cfg.fine)} ({'ON' if cfg.fine_on else 'OFF: zeros'}); observed box (the stop-stepping edge) "
              f"enter {self.box[0]:g} m / {math.degrees(self.box[1]):.1f} deg, leave {self.box[2]:g} m / {math.degrees(self.box[3]):.1f} "
              f"deg; pose kernels wide {cfg.sig_wide[0]:g} m / {math.degrees(cfg.sig_wide[1]):.1f} deg, narrow {cfg.sig_fine[0]:g} m / "
              f"{math.degrees(cfg.sig_fine[1]):.1f} deg; segment = {cfg.t0:g} + d / {cfg.v_nom:g} + |dyaw| / "
              f"{cfg.w_nom:g} + U{tuple(cfg.goal['extra'])} s (never observed); lead share {cfg.p_lead:g}; observation model "
              f"{dict(cfg.obs)} (ring {self.om.L} steps)", flush=True)

    # ── the hand-over hold of the parent (lm7h): no goal while it runs ──────────────────────────────────────────────────────────────
    def _held(self) -> torch.Tensor:
        h = getattr(self._env, "_lm7h_hold", None)
        return (h > 0) if h is not None else torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

    def torso_pose_now(self) -> torch.Tensor:
        r = self.robot.data
        return C.torso_pose(r.root_pos_w, r.root_quat_w, r.joint_pos[:, self._torso_j])

    def error_true_now(self) -> torch.Tensor:
        """e_true at the CURRENT pose (the reward terms read it, cached per step), 0 without a goal"""
        p = self.torso_pose_now()
        e = C.goal_error_b(p[:, :2], p[:, 2], self.goal_w)
        return torch.where((self.phase != C.NONE).unsqueeze(1), e, torch.zeros_like(e))

    # ── segments ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────
    def reset(self, env_ids: Sequence[int] | None = None):
        ids = _ids(slice(None) if env_ids is None else env_ids, self.num_envs, self.device)
        self._close_segments(ids, cut=True)
        self.phase[ids] = C.NONE
        self.om.reset_episode(ids, self.torso_pose_now()[ids])
        return super().reset(env_ids)

    def _close_segments(self, ids: torch.Tensor, cut: bool) -> None:
        """the proof's bookkeeping of the GOAL segments that end now (cut = by an episode reset)"""
        g = ids[self.phase[ids] == C.GOALP]
        if g.numel() == 0:
            return
        P = self._P
        if cut:
            P["cut"] += int(g.numel())
            return
        P["ended"] += int(g.numel())
        P["ho"] += int(self.handed[g].sum())
        ho = g[self.handed[g]]
        if ho.numel():
            for k, v in (("ho_t", self.hand_t), ("ho_e", self.hand_e), ("ho_near", self.hand_near)):
                P[k].append(v[ho].detach().float().cpu())
        ld = g[self.landed[g]]
        P["landed"] += int(ld.numel())
        if ld.numel():
            for k, v in (("e", self.land_e), ("eo", self.land_eo), ("t", self.land_t), ("td_to", self.land_td), ("mv", self.land_mv), ("b", self.land_b),
                         ("td_after", self.td_after), ("left_after", self.left_after), ("kind", self.kind), ("lock", self.om.locked)):
                P[k].append(v[ld].detach().float().cpu())

    def _resample_command(self, env_ids: Sequence[int]):
        ids = _ids(env_ids, self.num_envs, self.device)
        if ids.numel() == 0:
            return
        self._close_segments(ids, cut=False)
        n, dev, cfg = int(ids.numel()), self.device, self.cfg
        prev = self.phase[ids]
        held = self._held()[ids]
        pose = self.torso_pose_now()[ids]
        sw = (prev == C.LEADP) & ~held                                              # a lead ends: the mid-walk start
        if sw.any():
            self._P["switch_v"].append(torch.linalg.norm(self.robot.data.root_lin_vel_w[ids[sw], :2], dim=1).detach().cpu())
        to_lead = (~held) & (prev != C.LEADP) & (torch.rand(n, device=dev) < float(cfg.p_lead))
        rel_g, kind = C.sample_goals(n, None, dev, dict(cfg.goal))
        rel_l, t_lead = C.sample_lead(n, None, dev, dict(cfg.lead))
        rel = torch.where(to_lead.unsqueeze(1), rel_l, rel_g)
        lo, hi = cfg.goal["extra"]
        T = C.nominal_s(rel, cfg.t0, cfg.v_nom, cfg.w_nom) + float(lo) + (float(hi) - float(lo)) * torch.rand(n, device=dev)
        self.goal_w[ids] = torch.where(held.unsqueeze(1), pose, C.goal_to_world(pose[:, :2], pose[:, 2], rel))
        self.phase[ids] = torch.where(held, torch.full_like(prev, C.NONE), torch.where(to_lead, torch.full_like(prev, C.LEADP),
                                                                                      torch.full_like(prev, C.GOALP)))
        self.kind[ids] = torch.where(to_lead, torch.full_like(kind, -1), kind)
        self.seg_len[ids] = torch.where(to_lead, t_lead, T)
        self.time_left[ids] = torch.where(held, torch.full_like(T, 1e9), self.seg_len[ids])
        self.seg_age[ids] = 0.0
        for buf in (self.at_goal, self.landed, self.handed, self.hand_near):
            buf[ids] = False
        for buf in (self.land_t, self.land_td, self.seg_td, self.td_after, self.left_after, self.land_mv, self.land_b, self.box_run,
                    self.hand_t):
            buf[ids] = 0.0
        self.hand_e[ids] = 0.0
        self.land_e[ids] = 0.0
        self.land_eo[ids] = 0.0
        self.om.new_segment(ids[~held])
        P = self._P
        P["seg_goal"] += int((self.phase[ids] == C.GOALP).sum())
        P["seg_lead"] += int(to_lead.sum())
        P["seg_none"] += int(held.sum())
        P["switches"] += int(sw.sum())

    # ── every env step, after the reward: the landing latch (proof only), the bookkeeping, the measured ledger ──────────────────────
    def _update_metrics(self):
        super()._update_metrics()
        env = self._env
        if not hasattr(env, "_s10_st") or env.common_step_counter == 0:
            return
        dt = float(env.step_dt)
        st = S10.s10_state(env, "base_velocity")                       # cached: the state this step's reward used
        active, goal = self.phase != C.NONE, self.phase == C.GOALP
        since_min = st["since"].amin(dim=1)
        e = self.error_true_now()
        d = torch.linalg.norm(e[:, :2], dim=1)
        td_f = st["since"] <= 0.0                                       # (N, 2) real touchdowns this step (s10's clock)
        td = td_f.sum(dim=1).float()
        first = goal & ~self.landed & st["down"] & (since_min >= C.S_LAND) & (d < C.ZONE)
        self.land_e = torch.where(first.unsqueeze(1), e, self.land_e)
        self.land_eo = torch.where(first.unsqueeze(1), self.e_obs, self.land_eo)
        self.land_t = torch.where(first, self.seg_age, self.land_t)
        self.land_td = torch.where(first, self.seg_td, self.land_td)
        if first.any():
            pnow = self.torso_pose_now()
            self.land_mv = torch.where(first, torch.linalg.norm(pnow[:, :2] - self.om.src[:, :2], dim=1), self.land_mv)
            self.land_b = torch.where(first, torch.linalg.norm(self.om.bias[:, :2], dim=1), self.land_b)
        self.landed = self.landed | first
        self.seg_td += td * (goal & ~self.landed).float()
        self.td_after += td * (goal & self.landed & ~first).float()
        self.left_after += (self._left & goal & self.landed).float()
        self.seg_age += dt
        P = self._P
        post, none = goal & self.landed & ~first, ~active                # the stand after a landing vs the no-goal hold (pushes in both)
        P["post_s"] += dt * float(post.sum()); P["post_td"] += float((td * post.float()).sum())        # noqa: E702
        P["none_s"] += dt * float(none.sum()); P["none_td"] += float((td * none.float()).sum())        # noqa: E702
        # the touchdown speed near the goal (the foot's downward speed one env step before contact, s11's measure)
        _, v_feet = S10.feet_state(env)
        near = (goal & (d < C.ZONE)).unsqueeze(1) & td_f
        if near.any():
            P["vz"].append((-self._vz_prev[near]).clamp(min=0.0).detach().cpu())
        self._vz_prev = torch.nan_to_num(v_feet[..., 2]).clone()
        # the measured ledger: this step's per-second income per term (RewardManager._step_reward = weight x value), by regime
        sr = getattr(env.reward_manager, "_step_reward", None)
        if sr is not None:
            stopped = st["down"] & (since_min >= C.S0)
            speed = torch.linalg.norm(self.robot.data.root_lin_vel_w[:, :2], dim=1)
            near = torch.linalg.norm(self.e_obs[:, :2], dim=1) < C.ZONE
            out = active & ~self.at_goal
            reg = torch.full_like(self.phase, 6)
            reg = torch.where(out & (speed >= 0.10) & ~near, torch.full_like(reg, 0), reg)
            reg = torch.where(out & (speed >= 0.10) & near, torch.full_like(reg, 1), reg)
            reg = torch.where(out & (speed < 0.10) & ~near, torch.full_like(reg, 2), reg)
            reg = torch.where(out & (speed < 0.10) & near, torch.full_like(reg, 3), reg)
            reg = torch.where(active & self.at_goal & ~stopped, torch.full_like(reg, 4), reg)
            reg = torch.where(active & self.at_goal & stopped, torch.full_like(reg, 5), reg)
            if self._led is None:
                self._led = torch.zeros(len(REGIMES), sr.shape[1], dtype=torch.float64)
            for k in range(len(REGIMES)):
                m = reg == k
                if m.any():
                    self._led[k] += sr[m].sum(dim=0).double().cpu()
                    self._led_n[k] += float(m.sum())
        P["env_s"] += dt * self.num_envs
        self._steps += 1
        if self._steps % PROOF_EVERY == 0:
            self._print_proof()

    def _update_command(self):
        held = self._held()
        if held.any():
            self.phase[held] = C.NONE
        active = self.phase != C.NONE
        a3 = active.unsqueeze(1)
        pose = self.torso_pose_now()
        e = C.goal_error_b(pose[:, :2], pose[:, 2], self.goal_w)
        self.e_true = torch.where(a3, e, torch.zeros_like(e))
        self.e_obs = self.om.step(pose, self.goal_w, active, torch.linalg.norm(self.e_true[:, :2], dim=1)).clone()
        zero = torch.zeros_like(e)
        self.slots = torch.where(a3, C.slots_of(self.e_obs, self.cfg.k_xy, self.cfg.k_yaw, tuple(self.cfg.box_lo), tuple(self.cfg.box_hi)), zero)
        self.fine = torch.where(a3, C.fine_of(self.e_obs, tuple(self.cfg.fine)), zero) * (1.0 if self.cfg.fine_on else 0.0)
        new_at = C.inside(self.e_obs, self.at_goal, self.box) & active
        self._left = self.at_goal & ~new_at                            # left the observed box this step
        self._count_box(new_at)
        self.at_goal = new_at
        self.vel_command_b[:] = C.reward_command(self.slots, self.at_goal, active)

    def _count_box(self, new_at: torch.Tensor) -> None:
        """proof only (no random draw; nothing the policy or the reward reads): the observed box by source, its false exits, and the
        hand-over the stack makes (inside the observed box GOAL_HOLD_S without an exit). Called before at_goal takes new_at."""
        goal, near = self.phase == C.GOALP, self.om.near_now
        was, left, far = self.at_goal & goal, self._left & goal, ~near
        tin = (torch.linalg.norm(self.e_true[:, :2], dim=1) < self.box[2]) & (self.e_true[:, 2].abs() < self.box[3])   # truly inside the leave edge
        self._box_acc += torch.stack([(was & far).sum(), (was & near).sum(), (left & far).sum(), (left & near).sum(),
                                      (left & far & tin).sum(), (left & near & tin).sum(), goal.sum(), (goal & near).sum()]).float()
        self.box_run = torch.where(new_at & goal, self.box_run + float(self._env.step_dt), torch.zeros_like(self.box_run))
        first = goal & ~self.handed & (self.box_run >= C.GOAL_HOLD_S - 1e-6)
        self.handed |= first
        self.hand_t = torch.where(first, self.seg_age, self.hand_t)
        self.hand_e = torch.where(first.unsqueeze(1), self.e_true, self.hand_e)
        self.hand_near = torch.where(first, near, self.hand_near)

    # ── proof ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
    @staticmethod
    def _proof_reset() -> dict:
        return dict(seg_goal=0, seg_lead=0, seg_none=0, switches=0, ended=0, cut=0, landed=0, e=[], eo=[], t=[], td_to=[], td_after=[],
                    left_after=[], kind=[], lock=[], mv=[], b=[], switch_v=[], vz=[], env_s=0.0, post_s=0.0, post_td=0.0, none_s=0.0,
                    none_td=0.0, ho=0, ho_t=[], ho_e=[], ho_near=[])

    def _print_proof(self):
        P, env, om = self._P, self._env, self.om
        cat = lambda k: torch.cat(P[k]) if P[k] else torch.zeros(0)                       # noqa: E731
        q = lambda x, p: float(torch.quantile(x.float(), p)) if x.numel() else float("nan")   # noqa: E731
        mean = lambda x: float(x.float().mean()) if x.numel() else float("nan")             # noqa: E731
        e, eo, t, tdt, tda, la, lk, sv, vz, mv, bb = (cat(k) for k in ("e", "eo", "t", "td_to", "td_after", "left_after", "lock", "switch_v",
                                                                       "vz", "mv", "b"))
        if e.numel():
            e = e.view(-1, 3)
            eo = eo.view(-1, 3)
            exy, eyaw = torch.linalg.norm(e[:, :2], dim=1), e[:, 2].abs()
            rungs = C.ladder_within(e).float().mean(dim=0).tolist()                       # the share within each rung
            dobs = torch.linalg.norm((eo - e)[:, :2], dim=1)
        else:
            exy = eyaw = dobs = torch.zeros(0)
            rungs = [float("nan")] * len(C.LADDER)
        ladder = ", ".join(f"{100 * xy:g} cm / {yd:g} deg {s:.3f}" for (xy, yd), s in zip(C.LADDER, rungs))
        print(f"[gp proof] last {PROOF_EVERY} steps x {self.num_envs} envs (counter {env.common_step_counter}): segments goal "
              f"{P['seg_goal']} / lead {P['seg_lead']} / none {P['seg_none']}; goal segments ended {P['ended']} (cut by a reset {P['cut']}), "
              f"LANDED {P['landed']} = {P['landed'] / max(1, P['ended']):.3f}; TRUE torso error at the landing xy p50 / p90 "
              f"{1e3 * q(exy, 0.5):.0f} / {1e3 * q(exy, 0.9):.0f} mm, yaw p50 / p90 {math.degrees(q(eyaw, 0.5)):.1f} / "
              f"{math.degrees(q(eyaw, 0.9)):.1f} deg; TRUE error within {ladder}; "
              f"|observed - true| at the landing p50 / p90 {1e3 * q(dobs, 0.5):.0f} / {1e3 * q(dobs, 0.9):.0f} mm (marker fix by then "
              f"{mean(lk):.2f}; its parts p50 / p90: the torso's motion since the pose behind e_obs {1e3 * q(mv, 0.5):.0f} / "
              f"{1e3 * q(mv, 0.9):.0f} mm, |bias| {1e3 * q(bb, 0.5):.0f} / {1e3 * q(bb, 0.9):.0f} mm)", flush=True)
        print(f"[gp proof] time to the landing p50 / p90 {q(t, 0.5):.2f} / {q(t, 0.9):.2f} s; touchdowns goal -> landing mean {mean(tdt):.2f}; "
              f"AFTER the landing mean {mean(tda):.2f}, landings with 0 after {mean((tda == 0).float()) if tda.numel() else float('nan'):.3f}, "
              f"observed-box exits after it {mean(la):.2f}; touchdowns per s standing after a landing {P['post_td'] / max(1e-6, P['post_s']):.2f} "
              f"(over {P['post_s']:.0f} env-s) vs the no-goal hold's {P['none_td'] / max(1e-6, P['none_s']):.2f} (over {P['none_s']:.0f} env-s, "
              f"its settling included); touchdown speed inside {C.ZONE:g} m p50 / p90 {q(vz, 0.5):.3f} / {q(vz, 0.9):.3f} m/s; "
              f"lead -> goal switches {P['switches']} at base speed p50 / p90 {q(sv, 0.5):.2f} / {q(sv, 0.9):.2f} m/s; observation model: "
              f"{om.refresh / max(1e-6, P['env_s']):.2f} refreshes / env-s, {om.fixes} marker fixes (mean jump "
              f"{1e3 * om.fix_jump_sum / max(1, om.fixes):.0f} mm), {om.kicks} kicks", flush=True)
        # the observed box by source and the stack's hand-over (2026-12-23, the robot-noise rows; printed in every row)
        a, dt = self._box_acc.tolist(), float(env.step_dt)
        self._box_acc.zero_()
        s_far, s_near = a[0] * dt, a[1] * dt
        pm = lambda x, s: 60.0 * x / s if s > 0 else float("nan")                         # noqa: E731  per minute inside the box
        he, ht, hn = cat("ho_e"), cat("ho_t"), cat("ho_near")
        he = he.view(-1, 3)
        hxy, hyaw = torch.linalg.norm(he[:, :2], dim=1), he[:, 2].abs()
        hr = C.ladder_within(he).float().mean(dim=0).tolist() if he.numel() else [float("nan")] * len(C.LADDER)
        print(f"[gp proof] the observed box by source (far = the localiser / before the marker fix, near = the markers / after it), goal "
              f"segments: far {s_far:.0f} env-s inside, {int(a[2])} exits = {pm(a[2], s_far):.2f} per min, FALSE {int(a[4])} = "
              f"{pm(a[4], s_far):.2f} per min; near {s_near:.0f} env-s inside, {int(a[3])} exits = {pm(a[3], s_near):.2f} per min, FALSE "
              f"{int(a[5])} = {pm(a[5], s_near):.2f} per min (false = the true error still inside the leave edge); the near source in use "
              f"{a[7] / max(1.0, a[6]):.3f} of the goal env-steps; HAND-OVER (inside the box {C.GOAL_HOLD_S:g} s without an exit) in "
              f"{P['ho']} = {P['ho'] / max(1, P['ended']):.3f} of the ended goal segments, time to it p50 / p90 {q(ht, 0.5):.2f} / "
              f"{q(ht, 0.9):.2f} s, true error at it xy p50 / p90 {1e3 * q(hxy, 0.5):.0f} / {1e3 * q(hxy, 0.9):.0f} mm, yaw p50 / p90 "
              f"{math.degrees(q(hyaw, 0.5)):.1f} / {math.degrees(q(hyaw, 0.9)):.1f} deg, rungs "
              + ", ".join(f"{100 * xy:g} cm / {yd:g} deg {s:.3f}" for (xy, yd), s in zip(C.LADDER, hr))
              + f", on the near source {mean(hn):.2f}", flush=True)
        om.refresh, om.fixes, om.fix_jump_sum, om.kicks = 0, 0, 0.0, 0
        if self._led is not None:
            names = list(self._env.reward_manager._term_names)
            n = self._led_n.clamp(min=1.0)
            per = self._led / n.unsqueeze(1)                                                # mean per-second income per term, by regime
            tot = per.sum(dim=1)
            share = self._led_n / max(1.0, float(self._led_n.sum()))
            print("[gp ledger] per-second income (sum of weight x term) by regime: "
                  + "; ".join(f"{REGIMES[k]} {tot[k]:+.2f} /s ({100 * share[k]:.1f} % of env-steps)" for k in range(len(REGIMES))),
                  flush=True)
            gp_i = [i for i, nm in enumerate(names) if nm.startswith("gp_")]
            print("[gp ledger] the gp terms by regime (/s): " + "; ".join(
                f"{names[i]} " + " ".join(f"{float(per[k, i]):+.3f}" for k in range(len(REGIMES))) for i in gp_i), flush=True)
            for a, bb in ((5, 4), (5, 3), (3, 2), (0, 2)):
                if self._led_n[a] > 0 and self._led_n[bb] > 0:
                    dd = per[a] - per[bb]
                    top = torch.argsort(dd.abs(), descending=True)[:8]
                    print(f"[gp ledger] {REGIMES[a]} - {REGIMES[bb]} = {float(tot[a] - tot[bb]):+.2f} /s; largest terms: "
                          + ", ".join(f"{names[i]} {float(dd[i]):+.2f}" for i in top.tolist()), flush=True)
            self._led.zero_()
            self._led_n.zero_()
        self._P = self._proof_reset()


@configclass
class GoalPoseCommandCfg(SlewVelocityCommandCfg):
    class_type: type = GoalPoseCommand
    k_xy: float = C.K_XY
    k_yaw: float = C.K_YAW
    box_lo: tuple = C.BOX_LO
    box_hi: tuple = C.BOX_HI
    fine: tuple = C.FINE
    fine_on: bool = True
    reach_xy: float = C.REACH_XY                       # the observed box's enter edge (the stop-stepping edge)
    reach_yaw_deg: float = C.REACH_YAW_DEG
    leave_xy: float = C.LEAVE_XY                       # the observed box's leave edge (explicit; must lie beyond the enter edge)
    leave_yaw_deg: float = C.LEAVE_YAW_DEG
    sig_wide: tuple = C.SIG_WIDE                       # the wide pose kernel's width (m, rad)
    sig_fine: tuple = C.SIG_FINE
    t0: float = C.T0
    v_nom: float = C.V_NOM
    w_nom: float = C.W_NOM
    p_lead: float = C.LEAD["p"]
    goal: dict = dataclasses.field(default_factory=lambda: dict(C.GOAL))
    lead: dict = dataclasses.field(default_factory=lambda: {k: v for k, v in C.LEAD.items() if k != "p"})
    obs: dict = dataclasses.field(default_factory=lambda: dict(C.OBS))


def goal_command_cfg(c, **kw) -> GoalPoseCommandCfg:
    """a GoalPoseCommandCfg carrying every field of the parent's SlewVelocityCommandCfg `c` (+ the gp fields in kw)"""
    base = {f.name: getattr(c, f.name) for f in dataclasses.fields(c) if f.name != "class_type"}
    n = GoalPoseCommandCfg(**base)
    for k, v in kw.items():
        assert hasattr(n, k), f"[gp] GoalPoseCommandCfg has no field {k}"
        setattr(n, k, v)
    return n


def _term(env, command_name: str) -> GoalPoseCommand:
    t = env.command_manager.get_term(command_name)
    assert isinstance(t, GoalPoseCommand), f"[gp] {command_name} is {type(t).__name__}, not GoalPoseCommand"
    return t


# ── observations ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def goal_slots(env: "ManagerBasedRLEnv", command_name: str = "base_velocity") -> torch.Tensor:
    """(N, 3) s = clip(K e_obs): the parent's three command inputs, now the observed goal error (0 without a goal)"""
    return _term(env, command_name).slots.clone()


def goal_fine(env: "ManagerBasedRLEnv", command_name: str = "base_velocity") -> torch.Tensor:
    """(N, 3) f = clip(e_obs / FINE, +-1): the fine view (0 without a goal, and in the fine-off row)"""
    return _term(env, command_name).fine.clone()


def goal_privileged(env: "ManagerBasedRLEnv", command_name: str = "base_velocity") -> torch.Tensor:
    """(N, 8) the critic's: the TRUE error coarse (ex / 3, ey / 3, eyaw / pi) and fine, lead, goal"""
    t = _term(env, command_name)
    return C.critic_extra(t.e_true, t.phase != C.NONE, t.phase == C.LEADP, tuple(t.cfg.fine))


# ── rewards ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def _e_true(env, t: GoalPoseCommand) -> torch.Tensor:
    return S10._cache(env, "gp_e_true", t.error_true_now)


def gp_pose_wide(env: "ManagerBasedRLEnv", command_name: str = "base_velocity") -> torch.Tensor:
    """S k(e_true; SIG_WIDE = 4 cm, 4 deg) per second (S = both feet down x s10's settle weight). POSITIVE weight."""
    t = _term(env, command_name)
    st = S10.s10_state(env, command_name)
    return torch.nan_to_num(C.pose_rate(_e_true(env, t), C.standing(st["down"], st["w"]), t.phase != C.NONE, *t.cfg.sig_wide))


def gp_pose_fine(env: "ManagerBasedRLEnv", command_name: str = "base_velocity") -> torch.Tensor:
    """S k(e_true; SIG_FINE = 2 cm, 2 deg) per second. POSITIVE weight."""
    t = _term(env, command_name)
    st = S10.s10_state(env, command_name)
    return torch.nan_to_num(C.pose_rate(_e_true(env, t), C.standing(st["down"], st["w"]), t.phase != C.NONE, *t.cfg.sig_fine))


def gp_steps(env: "ManagerBasedRLEnv", command_name: str = "base_velocity", zone: float = C.ZONE) -> torch.Tensor:
    """ONE-SHOT per real touchdown (s10's stance clock: air >= 0.10 s before it) while the OBSERVED distance (the one the policy acted
    on) is below `zone` (/ dt: weight x 1 per touchdown). NEGATIVE weight."""
    t = _term(env, command_name)
    st = S10.s10_state(env, command_name)
    td = (st["since"] <= 0.0).sum(dim=1)
    return C.steps_rate(td, t.e_obs, zone) / float(env.step_dt)


def gp_touchdown(env: "ManagerBasedRLEnv", command_name: str = "base_velocity", zone: float = C.ZONE) -> torch.Tensor:
    """ONE-SHOT per real touchdown inside the OBSERVED zone: (the foot's downward speed one env step before the contact)^2, capped at
    2 m/s (s11's touchdown_speed measure; the speed is the one the proof prints) (/ dt). NEGATIVE weight."""
    t = _term(env, command_name)
    st = S10.s10_state(env, command_name)
    v2 = (-t._vz_prev).clamp(min=0.0, max=2.0) ** 2 * (st["since"] <= 0.0).to(t._vz_prev.dtype)
    return C.steps_rate(torch.ones_like(v2[:, 0]), t.e_obs, zone) * v2.sum(dim=1) / float(env.step_dt)
