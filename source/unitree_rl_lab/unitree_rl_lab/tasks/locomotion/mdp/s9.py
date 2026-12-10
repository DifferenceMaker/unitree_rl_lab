"""study s9 terms (2026-12-10): LIVE LOW RUNGS on sr1_stick_hist_adr. Design: aspired-isaac-lab scripts/study/S9_DESIGN.md.

The reward ledger of 2026-12-09 (scripts/reward_ledger/stand_vs_step.py, sampled actions in Isaac): at a 0.10 m/s command STANDING out-earns
STEPPING by 0.2-1.1 /s. Two causes, two families of terms here.

1. THE TRACKING KERNELS GRADE EVERY 20 ms. A stepping body sways about its mean speed (measured 0.089 m/s rms at a 0.10 m/s command), so
   with the narrowed kernel sigma_eff = 0.0743 the stepping robot earns 1 / (1 + 0.089^2 / 0.0743^2) = 0.41 of track_lin_vel_xy while it
   walks at exactly the commanded MEAN speed; standing earns exp(-(0.10 / 0.0743)^2) = 0.16. The yaw terms do the same to the yaw rate.
       step_mean                 the mean of a per-step ERROR over the last `window_s` seconds of the episode (a ring per env)
       track_lin_vel_xy_split_mean    lm7i.track_lin_vel_xy_split with |mean error|^2 in the kernel
       track_ang_vel_z_exp_rel_mean   lm7i.track_ang_vel_z_exp_rel with (mean error)^2
       track_yaw_err_l2_mean / _l1_mean   lm7u's yaw prices on the mean error
   The mean is taken over the ERROR e_k = cmd_k - v_k, not over the speed: a command that changes inside the window (the slew ramp, a
   heading env's wz) is then graded against what was commanded at each step, and nothing has to be reset when the command moves.
   A constant error (standing still under a command) has the same mean as every sample: standing earns what it earned. An error that
   swings about zero with the step earns ~1. So the terms pay the walk for its mean speed and still price a wrong mean in full.
   Worked (cmd 0.10, sigma_eff 0.0743): standing e = 0.10 -> exp(-1.81) = 0.16 (unchanged); stepping at the commanded mean with a sway
   that averages out over the window -> exp(0) = 1.0 (was 0.41); a shuffle at half the speed -> exp(-(0.05 / 0.0743)^2) = 0.64.

2. FOUR TERMS PRICE THE STEP ITSELF at a slow command (the ledger's stand-minus-step gaps at 0.10: action_rate +0.65 /s, energy +0.4..0.7,
   backward feet_force_cap + knee_torque_cap +0.75, sideways feet_width_walking +0.3).
       slow_band                 g(c) in [0, 1] on the OBSERVED command norm c = |(vx, vy, wz)|: 0 below cmd_thr (the stand keeps every
                                 price: the quiet stand is not touched), 1 on [cmd_thr, c_lo], linear to 0 at c_hi, 0 above (the normal
                                 walk keeps the parent's prices)
       slow_factor               1 - (1 - scale) g(c): the term's multiplier; scale 1 = the parent everywhere
       action_rate_l2_slow, energy_cmd_gated_slow, contact_forces_slow, joint_torque_over_limit_slow, feet_width_walking_slow
                                 = the parent's term x slow_factor (feet_width_walking_slow only where a sideways speed is commanded)
   Worked (c_lo 0.25, c_hi 0.40, scale 0.5): c 0.00 -> x1; 0.10 -> x0.5; 0.25 -> x0.5; 0.325 -> x0.75; 0.40 and above -> x1.

Every term: gated on the command only (the policy observes it: Bible rule 32), bounded as its parent, NaN -> 0 in the window (rule 14).
The parent's own terms are called, never re-written: a scale of 1 or a window of one step is the parent's value.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from isaaclab.envs.mdp import action_rate_l2, contact_forces
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_apply_inverse, yaw_quat

from .lm7i import cmd_relative_std
from .lm7j import feet_width_walking
from .lm7u import energy_cmd_gated
from .rewards import joint_torque_over_limit

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

__all__ = ["S9_C_LO", "S9_C_HI", "window_steps", "step_mean", "track_lin_vel_xy_split_mean", "track_ang_vel_z_exp_rel_mean",
           "track_yaw_err_l2_mean", "track_yaw_err_l1_mean", "slow_band", "slow_factor", "action_rate_l2_slow", "energy_cmd_gated_slow",
           "contact_forces_slow", "joint_torque_over_limit_slow", "feet_width_walking_slow"]

S9_C_LO = 0.25             # the slow band's flat end: covers the exam's low commands (vx to 0.15, vy to 0.20 m/s, wz to 0.25 rad/s)
S9_C_HI = 0.40             # the band is back at the parent's price here (the exam's walk rungs start at 0.40 m/s)


# ── 1. the step mean ───────────────────────────────────────────────────────────────────────────────────────────────────────────────
def window_steps(window_s: float, step_dt: float) -> int:
    """the window in env steps: round(window_s / step_dt), at least 1 (0.5 s at 0.02 s = 25)"""
    return max(1, int(round(float(window_s) / float(step_dt))))


def step_mean(env: "ManagerBasedRLEnv", key: str, value: torch.Tensor, window_s: float) -> torch.Tensor:
    """the mean of `value` (N, D) over the last S = window_steps(window_s) env steps of each env's CURRENT episode (fewer at its start:
    the mean of what the episode has so far). One ring (N, S, D) per key on the env; several terms asking for the same key in the same
    env step share one push (the yaw terms). An episode's first reward call (episode_length_buf <= 1: Isaac Lab increments the counter,
    computes the rewards, then resets) starts its env's count at zero, so no sample crosses a reset."""
    S = window_steps(window_s, env.step_dt)
    store = getattr(env, "_s9_win", None)
    if store is None:
        store = env._s9_win = {}
    k = f"{key}:{S}"
    st = store.get(k)
    v = torch.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0)
    if st is None:
        st = store[k] = {"buf": torch.zeros(v.shape[0], S, v.shape[1], dtype=v.dtype, device=v.device),
                         "n": torch.zeros(v.shape[0], dtype=torch.long, device=v.device), "ptr": -1, "step": None, "mean": None}
    step = getattr(env, "common_step_counter", None)
    if step is not None and st["step"] == step and st["mean"] is not None:
        return st["mean"]                                                       # a second term in the same env step: no second push
    st["n"][env.episode_length_buf <= 1] = 0
    st["ptr"] = (st["ptr"] + 1) % S
    st["buf"][:, st["ptr"]] = v
    st["n"] = (st["n"] + 1).clamp(max=S)
    age = (st["ptr"] - torch.arange(S, device=v.device)) % S                    # 0 = the sample just pushed
    live = (age.unsqueeze(0) < st["n"].unsqueeze(1)).to(v.dtype)                # (N, S): the env's own samples of this episode
    st["mean"] = (st["buf"] * live.unsqueeze(-1)).sum(dim=1) / st["n"].unsqueeze(1).to(v.dtype)
    st["step"] = step
    return st["mean"]


def track_lin_vel_xy_split_mean(
    env: "ManagerBasedRLEnv",
    std: float,
    window_s: float,
    std_stand: float = 0.5,
    command_name: str = "base_velocity",
    cmd_thr: float = 0.03,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    cref: float = 0.0,
    fmin: float = 0.25,
) -> torch.Tensor:
    """lm7i.track_lin_vel_xy_split with the kernel on the MEAN planar velocity error of the last window_s seconds (module doc): the same
    yaw-frame error, the same standing split (std_stand below cmd_thr) and the same command-relative width (cref, fmin), all chosen by the
    CURRENT command. std is the current param (the tracking ladder mutates it, as on the parent's term)."""
    asset = env.scene[asset_cfg.name]
    vel_yaw = quat_apply_inverse(yaw_quat(asset.data.root_quat_w), asset.data.root_lin_vel_w[:, :3])
    cmd = env.command_manager.get_command(command_name)
    e = step_mean(env, "lin", cmd[:, :2] - vel_yaw[:, :2], window_s)
    err = torch.sum(torch.square(e), dim=1)
    standing = torch.linalg.norm(cmd, dim=1) < cmd_thr
    s_move = torch.full_like(err, std)
    if cref > 0.0:
        own = torch.linalg.norm(cmd[:, :2], dim=1)
        narrow = (own >= cmd_thr) & (own < cref)
        s_move = torch.where(narrow, cmd_relative_std(std, own, cref, fmin), s_move)
    s = torch.where(standing, torch.full_like(err, std_stand), s_move)
    return torch.exp(-err / torch.square(s))


def _yaw_err_mean(env, command_name: str, asset_cfg: SceneEntityCfg, window_s: float):
    """(the command, the mean of wz_cmd - wz over the window): ONE ring for the three yaw terms"""
    asset = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    e = step_mean(env, "yaw", (cmd[:, 2] - asset.data.root_ang_vel_b[:, 2]).unsqueeze(1), window_s)
    return cmd, e.squeeze(1)


def track_ang_vel_z_exp_rel_mean(
    env: "ManagerBasedRLEnv",
    std: float,
    window_s: float,
    command_name: str = "base_velocity",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    cref: float = 0.0,
    fmin: float = 0.25,
    cmd_thr: float = 0.03,
) -> torch.Tensor:
    """lm7i.track_ang_vel_z_exp_rel with the kernel on the MEAN yaw-rate error of the last window_s seconds; the narrowed rows (moving,
    own |wz_cmd| in [cmd_thr, cref)) are chosen by the current command as on the parent's term."""
    cmd, e = _yaw_err_mean(env, command_name, asset_cfg, window_s)
    err = torch.square(e)
    base = torch.exp(-err / std**2)
    if cref <= 0.0:
        return base
    wz = cmd[:, 2].abs()
    narrow = (torch.linalg.norm(cmd, dim=1) >= cmd_thr) & (wz >= cmd_thr) & (wz < cref)
    return torch.where(narrow, torch.exp(-err / torch.square(cmd_relative_std(std, wz, cref, fmin))), base)


def track_yaw_err_l2_mean(env: "ManagerBasedRLEnv", window_s: float, command_name: str = "base_velocity",
                          asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """lm7u.track_yaw_err_l2 on the mean error: (mean(wz_cmd - wz))^2"""
    return torch.square(_yaw_err_mean(env, command_name, asset_cfg, window_s)[1])


def track_yaw_err_l1_mean(env: "ManagerBasedRLEnv", window_s: float, command_name: str = "base_velocity",
                          asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """lm7u.track_yaw_err_l1 on the mean error: |mean(wz_cmd - wz)|"""
    return torch.abs(_yaw_err_mean(env, command_name, asset_cfg, window_s)[1])


# ── 2. the slow band ───────────────────────────────────────────────────────────────────────────────────────────────────────────────
def slow_band(env: "ManagerBasedRLEnv", command_name: str = "base_velocity", cmd_thr: float = 0.03, c_lo: float = S9_C_LO,
              c_hi: float = S9_C_HI) -> torch.Tensor:
    """g(c) on the full command norm c = |(vx, vy, wz)| (the trunk's standing gate reads the same norm): 0 for c < cmd_thr, 1 for
    cmd_thr <= c <= c_lo, (c_hi - c) / (c_hi - c_lo) between, 0 from c_hi up"""
    c = torch.linalg.norm(env.command_manager.get_command(command_name), dim=1)
    return ((c_hi - c) / (c_hi - c_lo)).clamp(min=0.0, max=1.0) * (c >= cmd_thr).to(c.dtype)


def slow_factor(env: "ManagerBasedRLEnv", scale: float, command_name: str = "base_velocity", cmd_thr: float = 0.03, c_lo: float = S9_C_LO,
                c_hi: float = S9_C_HI) -> torch.Tensor:
    """the multiplier 1 - (1 - scale) g(c): `scale` inside the slow band, 1 at a stand and at a normal walk"""
    return 1.0 - (1.0 - float(scale)) * slow_band(env, command_name, cmd_thr, c_lo, c_hi)


def action_rate_l2_slow(env: "ManagerBasedRLEnv", slow_scale: float, command_name: str = "base_velocity", cmd_thr: float = 0.03,
                        c_lo: float = S9_C_LO, c_hi: float = S9_C_HI) -> torch.Tensor:
    """isaaclab's action_rate_l2 x slow_factor"""
    return action_rate_l2(env) * slow_factor(env, slow_scale, command_name, cmd_thr, c_lo, c_hi)


def energy_cmd_gated_slow(env: "ManagerBasedRLEnv", slow_scale: float, command_name: str = "base_velocity", moving_scale: float = 0.5,
                          cmd_ref: float = 0.1, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"), cmd_thr: float = 0.03,
                          c_lo: float = S9_C_LO, c_hi: float = S9_C_HI) -> torch.Tensor:
    """lm7u.energy_cmd_gated (full price at a stand, moving_scale under a command) x slow_factor"""
    return energy_cmd_gated(env, command_name, moving_scale, cmd_ref, asset_cfg) * slow_factor(env, slow_scale, command_name, cmd_thr, c_lo, c_hi)


def contact_forces_slow(env: "ManagerBasedRLEnv", threshold: float, sensor_cfg: SceneEntityCfg, slow_scale: float,
                        command_name: str = "base_velocity", cmd_thr: float = 0.03, c_lo: float = S9_C_LO, c_hi: float = S9_C_HI) -> torch.Tensor:
    """isaaclab's contact_forces (the hinge on the feet's contact force above `threshold`) x slow_factor"""
    return contact_forces(env, threshold, sensor_cfg) * slow_factor(env, slow_scale, command_name, cmd_thr, c_lo, c_hi)


def joint_torque_over_limit_slow(env: "ManagerBasedRLEnv", slow_scale: float, limit_nm: float = 80.0,
                                 asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"), command_name: str = "base_velocity",
                                 cmd_thr: float = 0.03, c_lo: float = S9_C_LO, c_hi: float = S9_C_HI) -> torch.Tensor:
    """rewards.joint_torque_over_limit (the hinge on |tau| above limit_nm) x slow_factor"""
    return joint_torque_over_limit(env, limit_nm, asset_cfg) * slow_factor(env, slow_scale, command_name, cmd_thr, c_lo, c_hi)


def feet_width_walking_slow(env: "ManagerBasedRLEnv", asset_cfg: SceneEntityCfg, slow_scale: float, target: float = 0.30, std: float = 0.06,
                            command_name: str = "base_velocity", cmd_thr: float = 0.03, c_lo: float = S9_C_LO,
                            c_hi: float = S9_C_HI) -> torch.Tensor:
    """lm7j.feet_width_walking x slow_factor, the factor applied ONLY where a sideways speed is commanded (|vy_cmd| >= cmd_thr): a
    sideways step has to change the width, a slow forward walk or a turn in place does not"""
    f = slow_factor(env, slow_scale, command_name, cmd_thr, c_lo, c_hi)
    side = env.command_manager.get_command(command_name)[:, 1].abs() >= cmd_thr
    return feet_width_walking(env, asset_cfg, target, std, command_name, cmd_thr) * torch.where(side, f, torch.ones_like(f))
