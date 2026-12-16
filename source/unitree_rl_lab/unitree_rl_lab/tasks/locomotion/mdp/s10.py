"""study s10 terms (2026-12-14): RAISE A LEG FIRST, THEN MOVE. Design: S10_DESIGN.md (drafted in unitree_rl_lab-ik
logs/s10_scaffold_2026-12-14/, to move to aspired-isaac-lab scripts/study/ once the s9 watcher is stopped).

THE FAULT (robot 2026-12-10 / 12-14, sim): at a slow command from standstill (0.05-0.25 m/s, worst backward and sideways) the policy
first leans the body toward the command and only then steps, or holds the lean and never steps (robot 12-14, vx +0.10 for 5 s: no step,
tilt +4.6 deg held 4.1 s). THE MECHANISM: the tracking reward pays the BASE velocity, and a lean moves the base without a step's prices.
On the parent s9_t33's own 60 reward terms (Isaac, 2026-12-15, the +-0.10 starts; S10_DESIGN.md 10, ledger_t33_*.txt) the lean phase
earns 54.42 /s and the walk after it 53.02 /s with mean actions (29.72 / 27.71 sampled): leaning pays 1.40 /s (2.01) MORE than walking
(first measured on s9_t47 on 2026-12-14: 0.95 / 2.12).

MEASURED (Isaac, the parent s9_t33 @200945, 2026-12-15, mean and sampled actions, 192 slow starts per command and recording;
logs/s10_scaffold_2026-12-14/signals_t33_*.txt; first on s9_t47 @200750 and sr1_stick_hist_adr @196946, signals_t47 / _sr1). From the start
to the first contact loss, along the command:
  the CoM travels 0.85-0.97 of the base's way, the capture point xi = x + v / omega 0.90-1.86 of it, the SUPPORT (the soles' midpoint)
  0.01-0.17 of it; while walking all four move with the base. On s9_t33's own windowed kernel (10 env steps, vx -0.10, mean actions)
  the pre-step phase earns 5.21 /s on the base, 4.90 on the CoM, 4.50 on the capture point and 1.37 on the support (over a stride),
  against 1.36 for standing still and 5.54 / 5.53 / 2.83 / 4.30 while walking: the walk's premium over the lean is +0.33 /s on the base,
  +2.14 at blend 0.5, +2.93 on the support (vx +0.10: +0.42 / +2.45 / +3.68). So only the support's progress takes the lean's premium
  away; the CoM keeps 94 % of it and the capture point pays the lean MORE than the walk.

Three families; every one is OFF at its default (weight 0 / blend 0 = the parent's job bit for bit: the gene adds or swaps nothing).

1. THE STANCE STATE (one per env, advanced once per env step, shared by the terms; s10_state):
   real lift / touchdown   an air phase of >= lift_air_s (0.10 s; the gait's swing is ~0.34 s) / its landing. A shorter flicker is
                           neither: it does not restart a clock and earns nothing.
   stance weight w         w = clip((s - 0.375) / (0.75 - 0.375), 0, 1), s = the shorter of the two feet's clocks since their last real
                           touchdown (running in the air too; an episode's start counts as a settled stance, s = 0.75): 0 within one
                           step of the 0.75 s gait (the walk's double support), 1 from one stride on (standing still: before the first
                           step of a start, in a pause, holding a foot up). A ramp, not a latch on the command's history: the gate reads
                           the legs and the stance's own clock, which the actor sees in its legs and the command (MLP probe on the
                           actor's observation: settled vs walking double support 0.74 balanced, 0.80-0.83 away from the ramp; the
                           first draft's start latch 0.52-0.66; S10_DESIGN.md 3). settled = both feet down and w = 1.
   stepping                stepping = max(1 - w, [a foot in a real swing: air in [0.10, 0.60] s]): 1 while walking (a swing in the air,
                           or < 0.375 s since a real touchdown), ramping to 0 over a pause of 0.375 -> 0.75 s, 0 standing still, 0 for a
                           flicker (< 0.10 s) and for a foot held up (> 0.60 s, and its clock runs on).
   reference g_ref         the robot's own quiet-stand gravity vector: an EMA (time constant ref_tau_s 1 s) of the base's projected
                           gravity over the ZERO-command settled steps of the episode, started at the episode's first step. Frozen
                           under a command. rise = angle(g, g_ref) in deg (atan2 form, never NaN) -- the exam row low_lean_rise_deg
                           reads the tilt magnitude's rise since the rung's start; the vector angle is never smaller.
2. stepping_reward (INCOME, positive weight)    g_slow(c) x lin x stepping                                          [per step, <= 1]
       the reward for raising a foot early: under a slow linear command it flows from 0.10 s after the first lift-off on and not before,
       so lifting t seconds earlier earns weight x t. Continuous walking earns it in full; a pause loses it after 0.375 s (it is the
       negative of a price on standing still under a slow command, up to a command-only constant). An earlier draft paid a bonus per
       lift out of a settled stance instead: live on s9_t47 (2026-12-14) it paid 1.8-4.4 lifts per 6 s start at +-0.10 (t47's slow walk
       is stop-and-go) and 8.6x more paid lifts than starts in the training distribution: it priced the RE-starts after pauses
       (S10_DESIGN.md 2).
   lean_before_step (PENALTY, negative weight)   g_slow(c) x lin x down x w x min(max(0, rise - allow), 30)          [deg per step]
       allow 1.0 deg (the quiet stand's own tilt change over 1 s, p90 0.98 deg). A perfect robot pays 0: it either steps (w = 0) or stands
       upright under the command.
   lin = the linear command |(vx, vy)| >= cmd_thr (the exam row reads the vx / vy rungs); g_slow = mdp/s9.slow_band (1 on |c| in
   [0.03, 0.25], linear to 0 at 0.40, 0 at a stand): a normal walk and a stand are not touched.
3. track_lin_vel_xy_split_mean_blend   mdp/s9.track_lin_vel_xy_split_mean (the parent's tracking: the kernel on the window mean of the
       planar error over window_s) with, in the MOVING branch only, e = e_b + blend (e_s - e_b), e_s = the mean planar error of the
       SOURCE velocity over src_window_s: "feet" = the mean of the two ankle_roll_links' velocities = the support's progress (one
       stride 0.75 s by default: over a stride a walk's feet advance exactly v x T, a lean's not at all), "com" = the whole-body CoM
       (kept for the A/B of the design question; the measurement rejects it). blend 0 (or a standing row) = s9's function bit for bit.

Bounded and NaN-safe: every input through nan_to_num, the hinge clamped at 30 deg, the stepping reward in [0, 1].
"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_apply_inverse, yaw_quat

from . import s9 as S9
from .lm7i import cmd_relative_std

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

__all__ = ["S10_CMD_THR", "S10_LIFT_AIR_S", "S10_SWING_MAX_S", "S10_SETTLE_S0", "S10_SETTLE_S1", "S10_REF_TAU_S", "S10_FEET_WIN_S",
           "settle_weight", "masses", "com_state", "feet_state", "tilt_angle_deg", "s10_state", "stepping_reward", "lean_before_step",
           "source_velocity_w", "track_lin_vel_xy_split_mean_blend"]

S10_COMMAND = "base_velocity"
S10_CMD_THR = 0.03           # the trunk's standing gate on the command norm
S10_LIFT_AIR_S = 0.10        # a REAL lift: a foot airborne this long (the gait's swing is 0.75 x 0.45 = 0.34 s)
S10_SWING_MAX_S = 0.60       # ... and a real SWING up to this long (a foot held up longer is not stepping)
S10_SETTLE_S0 = 0.375        # the stance weight's ramp: 0 up to one step of the 0.75 s gait since the last real touchdown ...
S10_SETTLE_S1 = 0.75         # ... 1 from one stride on (standing still)
S10_REF_TAU_S = 1.0          # the stand reference: EMA time constant over the zero-command settled steps
AIR_EPS = 1e-4               # float32 sums of physics steps land a hair under 0.10 (5 x 0.02 = 0.0999999): read them as 0.10
S10_FEET_WIN_S = 0.75        # the feet source's window: one stride of the 0.75 s gait
FEET = ("left_ankle_roll_link", "right_ankle_roll_link")
TILT_CLAMP = 30.0            # the hinge's ceiling (deg)
PROOF_EVERY = 2400           # env steps between two proof-of-life lines (100 iterations of 24 steps)


# ── cached helpers (once per env step) ─────────────────────────────────────────────────────────────────────────────────────────────
def _step_key(env):
    return getattr(env, "common_step_counter", None)


def _cache(env, name, fn):
    """fn() once per env step (common_step_counter); without a counter every call recomputes"""
    c = getattr(env, "_s10_cache", None)
    if c is None:
        c = env._s10_cache = {}
    k = _step_key(env)
    hit = c.get(name)
    if k is not None and hit is not None and hit[0] == k:
        return hit[1]
    v = fn()
    c[name] = (k, v)
    return v


def _ids(env):
    """(robot feet body ids, contact-sensor feet body ids), resolved once by name in FEET order"""
    ids = getattr(env, "_s10_ids", None)
    if ids is None:
        ids = env._s10_ids = (list(env.scene["robot"].find_bodies(list(FEET), preserve_order=True)[0]),
                              list(env.scene.sensors["contact_forces"].find_bodies(list(FEET), preserve_order=True)[0]))
    return ids


def masses(env) -> torch.Tensor:
    """(N, B) body masses read once from PhysX at the first call (after the startup events); the reset-time hand payload (0-3 kg) is
    not followed (<= 4 % of the ~80 kg body)"""
    m = getattr(env, "_s10_masses", None)
    if m is None:
        m = env._s10_masses = env.scene["robot"].root_physx_view.get_masses().to(env.device).float()
    return m


def com_state(env):
    """(p_com (N, 3), v_com (N, 3)) of the whole body in the world: the mass-weighted mean of the bodies' CoM states"""
    def f():
        d = env.scene["robot"].data
        m = masses(env).unsqueeze(-1)
        mt = m.sum(dim=1)
        return (torch.nan_to_num((m * d.body_com_pos_w).sum(dim=1) / mt), torch.nan_to_num((m * d.body_com_lin_vel_w).sum(dim=1) / mt))
    return _cache(env, "com", f)


def feet_state(env):
    """(positions (N, 2, 3), velocities (N, 2, 3)) of the two ankle_roll_links in the world, FEET order"""
    def f():
        d = env.scene["robot"].data
        r = _ids(env)[0]
        return d.body_pos_w[:, r], d.body_lin_vel_w[:, r]
    return _cache(env, "feet", f)


def tilt_angle_deg(g: torch.Tensor, g0: torch.Tensor) -> torch.Tensor:
    """the angle between two gravity vectors (deg), atan2(|g x g0|, g . g0): exact at small angles, never NaN for finite inputs"""
    return torch.rad2deg(torch.atan2(torch.linalg.norm(torch.cross(g, g0, dim=-1), dim=-1), (g * g0).sum(dim=-1)))


# ── 1. the stance state ───────────────────────────────────────────────────────────────────────────────────────────────────────────
def settle_weight(since_min: torch.Tensor, s0: float = S10_SETTLE_S0, s1: float = S10_SETTLE_S1) -> torch.Tensor:
    """w(s) = clip((s - s0) / (s1 - s0), 0, 1) on the shorter of the two feet's stance clocks: 0 inside one step of the gait (s0 0.375 s,
    the walk's double support), 1 from one stride on (s1 0.75 s, standing still). A ramp, not a cliff: the actor can only estimate how
    long it has stood (module doc, 1)"""
    return ((since_min - float(s0)) / (float(s1) - float(s0))).clamp(min=0.0, max=1.0)


def s10_state(env, command_name: str = S10_COMMAND):
    """the per-env stance state, advanced once per env step (module doc, 1). Keys (this step):
    since (N, 2) s per foot since its last real touchdown (running in the air); down (N,) both feet on the ground; w (N,)
    settle_weight(min since); settled (N,) bool = down and w == 1; swing (N,) bool = a foot in a real swing (air in [0.10, 0.60] s);
    stepping (N,) = max(1 - w, swing); ref (N, 3) the stand reference; rise (N,) deg"""
    st = getattr(env, "_s10_st", None)
    N, dev = env.num_envs, env.device
    if st is None:
        z = lambda *s: torch.zeros(*s, device=dev)                                     # noqa: E731
        b = lambda *s: torch.zeros(*s, dtype=torch.bool, device=dev)                   # noqa: E731
        st = env._s10_st = {"step": None, "since": z(N, 2) + S10_SETTLE_S1, "prev_air": z(N, 2),
                            "ref": torch.tensor([0.0, 0.0, -1.0], device=dev).repeat(N, 1), "down": b(N), "w": z(N), "settled": b(N),
                            "swing": b(N), "stepping": z(N), "rise": z(N), "proof": {"calls": 0, "slow": 0.0, "settled": 0.0, "stepping": 0.0,
                                                                                       "rise": 0.0}}
    k = _step_key(env)
    if k is not None and st["step"] == k:
        return st
    st["step"] = k
    dt = float(env.step_dt)
    fresh = env.episode_length_buf <= 1                                                  # an episode's first reward call
    f1 = fresh.unsqueeze(1)
    g = torch.nan_to_num(env.scene["robot"].data.projected_gravity_b)
    sens = env.scene.sensors["contact_forces"].data
    sid = _ids(env)[1]
    air = torch.nan_to_num(sens.current_air_time[:, sid])
    last_air = torch.nan_to_num(sens.last_air_time[:, sid])
    cmd = env.command_manager.get_command(command_name)
    zero_cmd = torch.linalg.norm(cmd, dim=1) < S10_CMD_THR
    # an episode's start: a settled stance (the clocks at one stride), the reference = the reset pose's gravity
    since = torch.where(f1, torch.full_like(st["since"], S10_SETTLE_S1), st["since"])
    prev_air = torch.where(f1, torch.zeros_like(air), st["prev_air"])
    ref = torch.where(f1, g, st["ref"])
    thr = S10_LIFT_AIR_S - AIR_EPS
    on = air <= 0.0                                                                      # (N, 2) each foot on the ground
    real_td = on & (prev_air > 0.0) & (last_air >= thr)                                  # a real touchdown during this env step
    # the per-foot clock since the last real touchdown: runs on the ground AND in the air; a flicker does not restart it
    since = torch.where(real_td, torch.zeros_like(since), since + dt)
    down = on.all(dim=1)
    w = settle_weight(since.amin(dim=1))
    settled = down & (w >= 1.0)
    swing = ((air >= thr) & (air <= S10_SWING_MAX_S)).any(dim=1)
    stepping = torch.maximum(1.0 - w, swing.to(w.dtype))
    # the stand reference follows the quiet stand at a zero command
    a = 1.0 - math.exp(-dt / S10_REF_TAU_S)
    quiet = (settled & zero_cmd & ~fresh).unsqueeze(1)
    r = ref + a * (g - ref)
    ref = torch.where(quiet, r / torch.linalg.norm(r, dim=1, keepdim=True).clamp(min=1e-6), ref)
    rise = torch.nan_to_num(tilt_angle_deg(g, ref)).clamp(min=0.0, max=180.0)
    st.update(since=since, prev_air=air, ref=ref, down=down, w=w, settled=settled, swing=swing, stepping=stepping, rise=rise)
    P = st["proof"]                                                                       # JOB_VALIDITY 13: proof of life in the log
    P["calls"] += 1
    sl = _slow_linear(env, command_name, S9.S9_C_LO, S9.S9_C_HI) > 0.0
    P["slow"] += float(sl.sum())
    P["settled"] += float((settled & sl).sum())
    P["stepping"] += float((stepping * sl).sum())
    P["rise"] += float((rise * (settled & sl)).sum())
    if P["calls"] % PROOF_EVERY == 0:
        n = max(1.0, P["slow"])
        print(f"[s10] stance state, last {PROOF_EVERY} steps x {N} envs: a slow linear command on {P['slow'] / (PROOF_EVERY * N):.4f} of the "
              f"env-steps; there settled {P['settled'] / n:.3f} (mean rise {P['rise'] / max(1.0, P['settled']):.2f} deg), stepping "
              f"{P['stepping'] / n:.3f}; settled now {int(settled.sum())}", flush=True)
        P.update(slow=0.0, settled=0.0, stepping=0.0, rise=0.0)
    return st


def _slow_linear(env, command_name: str, c_lo: float, c_hi: float) -> torch.Tensor:
    """g_slow(c) x [|(vx, vy)| >= cmd_thr]: the slow band on the full command norm, linear commands only"""
    cmd = env.command_manager.get_command(command_name)
    lin = (torch.linalg.norm(cmd[:, :2], dim=1) >= S10_CMD_THR).to(cmd.dtype)
    return S9.slow_band(env, command_name, S10_CMD_THR, c_lo, c_hi) * lin


# ── 2. stepping and the lean ──────────────────────────────────────────────────────────────────────────────────────────────────────
def stepping_reward(env: "ManagerBasedRLEnv", command_name: str = S10_COMMAND, c_lo: float = S9.S9_C_LO,
                    c_hi: float = S9.S9_C_HI) -> torch.Tensor:
    """the share of stepping, max(1 - w, a real swing in the air), under a slow linear command (POSITIVE weight = the reward per second
    of stepping; module doc, 2): 0 standing still, 0 at a stand (zero command), 0 for a turn-only or a normal-speed command"""
    st = s10_state(env, command_name)
    return torch.nan_to_num(st["stepping"] * _slow_linear(env, command_name, c_lo, c_hi))


def lean_before_step(env: "ManagerBasedRLEnv", allow: float = 1.0, command_name: str = S10_COMMAND, c_lo: float = S9.S9_C_LO,
                     c_hi: float = S9.S9_C_HI) -> torch.Tensor:
    """the tilt rise over the stand reference beyond `allow` deg, both feet down in a standing stance (x w), under a slow linear command
    (NEGATIVE weight; module doc, 2): 0 while stepping, 0 at a stand (zero command), 0 for a turn-only command, 0 within the allowance"""
    st = s10_state(env, command_name)
    h = (st["rise"] - float(allow)).clamp(min=0.0, max=TILT_CLAMP)
    return torch.nan_to_num(h * st["w"] * st["down"].to(h.dtype) * _slow_linear(env, command_name, c_lo, c_hi))


# ── 3. the tracked velocity ────────────────────────────────────────────────────────────────────────────────────────────────────────
def source_velocity_w(env, source: str) -> torch.Tensor:
    """(N, 3) world velocity of the blend source: "feet" = the mean of the two feet (the support's progress), "com" = the whole-body CoM"""
    if source == "feet":
        return feet_state(env)[1].mean(dim=1)
    if source == "com":
        return com_state(env)[1]
    raise ValueError(f"[s10] blend source {source!r} is 'feet' or 'com'")


def track_lin_vel_xy_split_mean_blend(
    env: "ManagerBasedRLEnv",
    std: float,
    window_s: float,
    blend: float = 0.0,
    source: str = "feet",
    src_window_s: float = S10_FEET_WIN_S,
    std_stand: float = 0.5,
    command_name: str = "base_velocity",
    cmd_thr: float = 0.03,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    cref: float = 0.0,
    fmin: float = 0.25,
) -> torch.Tensor:
    """mdp/s9.track_lin_vel_xy_split_mean with, in the moving branch, the window-mean error e = e_b + blend (e_s - e_b) (module doc, 3):
    e_b = the base's planar error over window_s (the parent), e_s = the source's over src_window_s, both in the base's yaw frame"""
    asset = env.scene[asset_cfg.name]
    yq = yaw_quat(asset.data.root_quat_w)
    cmd = env.command_manager.get_command(command_name)
    vel_yaw = quat_apply_inverse(yq, asset.data.root_lin_vel_w[:, :3])
    e = S9.step_mean(env, "lin", cmd[:, :2] - vel_yaw[:, :2], window_s)
    standing = torch.linalg.norm(cmd, dim=1) < cmd_thr
    if blend > 0.0:
        src_yaw = quat_apply_inverse(yq, torch.nan_to_num(source_velocity_w(env, source)))
        e_s = S9.step_mean(env, f"lin_src_{source}", cmd[:, :2] - src_yaw[:, :2], src_window_s)
        e = torch.where(standing.unsqueeze(1), e, e + float(blend) * (e_s - e))
    err = torch.sum(torch.square(e), dim=1)
    s_move = torch.full_like(err, std)
    if cref > 0.0:
        own = torch.linalg.norm(cmd[:, :2], dim=1)
        narrow = (own >= cmd_thr) & (own < cref)
        s_move = torch.where(narrow, cmd_relative_std(std, own, cref, fmin), s_move)
    s = torch.where(standing, torch.full_like(err, std_stand), s_move)
    return torch.exp(-err / torch.square(s))
