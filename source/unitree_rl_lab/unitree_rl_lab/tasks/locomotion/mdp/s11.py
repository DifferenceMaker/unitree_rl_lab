"""study s11 terms (2026-12-22): STOP WITHOUT A HELD LEAN OR A LATE CATCH, AND SOFTER STEPS. Design: S11_DESIGN.md (drafted in
unitree_rl_lab-ik logs/s11_scaffold_2026-12-22/), exam rows: unitree_mujoco mujoco_sim/logs/s11_exam_rows_2026-12-22/S11_EXAM_ROWS.md (Test 10).

THE FAULT (robot 2026-12-21, s10_t90, logs/stop_softness_2026-12-21): at the vx +0.50 stop the legs stopped at 0.94 s with the CoM 73 mm
behind its settled place, the CoM was HELD there 1.12 s (both soles down, torso -2.5 deg), then a late hard step at 1.63 s (knee 119 Nm,
1.50 x the walk's), 5 lift-offs, settle 3.9 s. At vx +0.30 the lean was held 0.68 s at -1.31 deg with no step.
THE LEDGER (formula ledger on the parent's own weights, stop_ledger_formulas.txt): over 1 s after the zero a held lean costs 2.71 /s (ankle
strategy) .. 5.61 /s (hip strategy) against the hand-over stand, while ONE prompt step costs 3.98 (lands 2 cm off) .. 4.60 (6 cm off), 77-85 %
of it the zero-command STAND income the swing forfeits (standing_pose_legs, energy, torso_still, foot_stance_tracking, the width hold). So
holding the lean is the cheaper path for 1.47-1.70 s (ankle) / 0.71-0.82 s (hip): the robot's 1.12 s hold is the ledger's optimum. The
held CoM sits INSIDE the soles (73 mm behind the settled place, the heel edge is ~130 mm behind the sole centre), so a capture-point-outside
price would not see it; the hinge below reads the CoM against the feet.

Three terms; every one is ABSENT at its lever's centre (the gene adds nothing: the parent's job bit for bit).

1. com_hold_stop (PENALTY, negative weight)      zero x down x w x min(max(0, |c - c0| - allow), cap)                     [m per step]
       c = the whole-body CoM minus the midpoint of the two ankle_roll_links, planar, in the base's heading (yaw) frame; c0 = (x0, 0) the
       parent's own quiet-stand offset (S11_X0); allow 0.035 m; cap 0.10 m. MEASURED on the parent (Isaac liveness smoke 2026-12-22, 90 it
       x 256 envs, settled zero-command stands, pushes and arm poses included): the CoM ahead of the ankle midpoint x p10 / p50 / p90
       -21 / +5 / +32 mm, y -13 / +7 / +26 mm; at allow 0.02 the parent's own quiet stands were priced on 50-57 % of those steps (a
       price on standing, not on the held lean), hence x0 +0.005 (the median) and allow 0.035 (about the p90 of the spread). Gates: zero = |cmd| < 0.03 (the observed command, Rule 32), down = both feet on the ground, w = s10's stance weight (0
       within 0.375 s of a real touchdown, 1 from 0.75 s: a held stance, read from the legs' own clock -- the same gate as
       s10_lean_before_step). A step lifts a foot and stops the price at once; a catch step that lands under the CoM ends it. A perfect
       robot pays 0. Worked: the robot's +0.50 hold (|c - c0| = 0.073 m) at weight -60: 60 x 0.038 = 2.28 /s on top of the parent's 2.71 /s.
2. capture_step (INCOME, positive weight)       zero x [a real touchdown this step] x min(max(0, h_before - h_after), cap) / dt   [per touchdown]
       h = max(0, |c - c0| - allow) (ungated); h_before = h at the last env step with both feet down (i.e. before the lift-off), h_after
       = h at the touchdown. Pays weight x (the hinge the step removed): a catch step that puts the feet back under the CoM earns, a step
       that does not change it earns 0, and it never charges. NOT FARMABLE: at most weight x cap = 20 x 0.10 = 2.0 per touchdown, below
       the 3.98 that the cheapest zero-command step costs on the parent's own terms (ledger), and the hinge it removes must first be built
       (paid by com_hold_stop once the stance is held).
3. touchdown_speed (PENALTY, negative weight)   sum over the feet that touched down this step of min(max(0, -vz_prev), 2)^2 / dt   [(m/s)^2 per touchdown]
       vz_prev = the foot's (ankle_roll_link) world vertical velocity one env step (20 ms) before the contact; weight x f x dt = weight x
       vz^2 per landing. Ungated: walking, stopping and stepping alike (the softness rows are walk rows). MEASURED on the parent (smoke
       2026-12-22): 3.1-3.5 touchdowns per env-second, downward speed p50 / p90 / p99 0.53-0.60 / 1.13-1.19 / 1.66-1.91 m/s, mean vz^2
       0.49-0.57 -> at weight -1 about -0.53 per landing, -1.7 to -2.1 /s (feet_force_cap x3 measured -2.05 /s in the same smoke).
       Worked: weight -1, a 0.6 m/s landing costs 0.36, a 0.3 m/s landing 0.09.
4. feet_width_hold_blend   lm7j.feet_width_hold_standing with the anchor w0 = (1 - b) w_stop + b target: b 0 = the parent (the width the
       robot stopped at, re-anchored at every stop by events.reanchor_on_stop), b 1 = s7.feet_width_hold_nominal (the hand-over stand's
       0.32 m, = foot_stance_tracking's +-0.16). The "stop in the hand-over pose" of lm7h (2026-10-29), diluted by lm7j_legs' re-anchoring.

Bounded and NaN-safe: every input through nan_to_num, every hinge clamped. Proof lines every PROOF_EVERY env steps (JOB_VALIDITY 13).
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_apply_inverse, yaw_quat

from . import s10 as S10

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

__all__ = ["S11_CMD_THR", "S11_X0", "S11_ALLOW_M", "S11_HOLD_CAP_M", "S11_CAPTURE_CAP_M", "S11_VZ_CAP", "com_offset_xy", "com_hinge",
           "com_hold_stop", "capture_step", "touchdown_speed", "feet_width_hold_blend"]

S11_COMMAND = "base_velocity"
S11_CMD_THR = 0.03          # the trunk's standing gate on the (slewed) command norm
S11_X0 = 0.005              # c0's x: the parent's quiet-stand CoM offset ahead of the ankle midpoint (m), the smoke's median (+2.9 .. +5.3 mm)
S11_ALLOW_M = 0.035         # the hinge's allowance around c0: about the p90 of the parent's quiet-stand spread (module doc, 1)
S11_HOLD_CAP_M = 0.10       # the hinge's ceiling
S11_CAPTURE_CAP_M = 0.10    # the most hinge one touchdown can be paid for
S11_VZ_CAP = 2.0            # m/s, the touchdown speed's ceiling
PROOF_EVERY = 480           # env steps between two proof lines (20 iterations of 24 steps: a 90-iteration smoke prints 4)


def _zero_cmd(env, command_name: str = S11_COMMAND, cmd_thr: float = S11_CMD_THR) -> torch.Tensor:
    return torch.linalg.norm(env.command_manager.get_command(command_name), dim=1) < cmd_thr


def _proof(env, key: str) -> dict:
    d = getattr(env, "_s11_proof", None)
    if d is None:
        d = env._s11_proof = {}
    return d.setdefault(key, {"calls": 0})


# ── the CoM against the feet ───────────────────────────────────────────────────────────────────────────────────────────────────────
def com_offset_xy(env) -> torch.Tensor:
    """(N, 2) the whole-body CoM minus the midpoint of the two ankle_roll_links, planar, in the base's heading (yaw) frame (x forward)"""
    def f():
        p_com, _ = S10.com_state(env)
        p_feet, _ = S10.feet_state(env)
        d = torch.nan_to_num(p_com - p_feet.mean(dim=1))
        d = torch.cat([d[:, :2], torch.zeros_like(d[:, 2:3])], dim=1)
        yq = yaw_quat(env.scene["robot"].data.root_quat_w)
        return quat_apply_inverse(yq, d)[:, :2]
    return S10._cache(env, "s11_com_off", f)


def com_hinge(off: torch.Tensor, x0: float = S11_X0, allow: float = S11_ALLOW_M, cap: float = S11_HOLD_CAP_M) -> torch.Tensor:
    """h = min(max(0, |c - (x0, 0)| - allow), cap) (m)"""
    c0 = torch.tensor([float(x0), 0.0], device=off.device, dtype=off.dtype)
    e = torch.linalg.norm(off - c0, dim=1)
    return torch.nan_to_num(e - float(allow)).clamp(min=0.0, max=float(cap))


def com_hold_stop(env: "ManagerBasedRLEnv", x0: float = S11_X0, allow: float = S11_ALLOW_M, cap: float = S11_HOLD_CAP_M,
                  command_name: str = S11_COMMAND, cmd_thr: float = S11_CMD_THR) -> torch.Tensor:
    """zero x down x w x h (module doc, 1). NEGATIVE weight. Bounded [0, cap], NaN -> 0."""
    st = S10.s10_state(env, command_name)
    off = com_offset_xy(env)
    h = com_hinge(off, x0, allow, cap)
    zero = _zero_cmd(env, command_name, cmd_thr)
    r = torch.nan_to_num(h * st["w"] * st["down"].to(h.dtype) * zero.to(h.dtype))
    P = _proof(env, "com_hold")                                          # Rule 31: the parent's own stand, measured
    P["calls"] += 1
    quiet = zero & st["settled"]
    if quiet.any():
        P.setdefault("off", []).append(off[quiet][:4096].detach().cpu())
    P["n_zero"] = P.get("n_zero", 0) + int(zero.sum())
    P["n_paid"] = P.get("n_paid", 0) + int((r > 0).sum())
    P["r"] = P.get("r", 0.0) + float(r.sum())
    if P["calls"] % PROOF_EVERY == 0:
        o = torch.cat(P.pop("off")) if P.get("off") else torch.zeros(0, 2)
        n = PROOF_EVERY * env.num_envs
        if o.numel():
            qx = torch.quantile(o[:, 0], torch.tensor([0.1, 0.5, 0.9]))
            qy = torch.quantile(o[:, 1], torch.tensor([0.1, 0.5, 0.9]))
            e = (o - torch.tensor([float(x0), 0.0])).norm(dim=1)
            print(f"[s11 com_hold] {PROOF_EVERY} steps x {env.num_envs} envs: zero command on {P['n_zero'] / n:.3f} of the env-steps; at the "
                  f"settled zero-command stands ({o.shape[0]} samples) the CoM ahead of the ankle midpoint x p10/p50/p90 "
                  f"{1e3 * float(qx[0]):+.1f} / {1e3 * float(qx[1]):+.1f} / {1e3 * float(qx[2]):+.1f} mm, y {1e3 * float(qy[0]):+.1f} / "
                  f"{1e3 * float(qy[1]):+.1f} / {1e3 * float(qy[2]):+.1f} mm; |c - c0| > allow {1e3 * float(allow):.0f} mm on "
                  f"{float((e > float(allow)).float().mean()):.3f} of them (x0 {1e3 * float(x0):+.1f} mm); priced on {P['n_paid'] / n:.4f} of "
                  f"the env-steps, mean f {P['r'] / n:.5f} m", flush=True)
        else:
            print(f"[s11 com_hold] {PROOF_EVERY} steps x {env.num_envs} envs: no settled zero-command stand; priced on {P['n_paid'] / n:.4f}",
                  flush=True)
        P.update(n_zero=0, n_paid=0, r=0.0)
    return r


def capture_step(env: "ManagerBasedRLEnv", x0: float = S11_X0, allow: float = S11_ALLOW_M, cap: float = S11_CAPTURE_CAP_M,
                 command_name: str = S11_COMMAND, cmd_thr: float = S11_CMD_THR) -> torch.Tensor:
    """zero x [real touchdown] x min(max(0, h_before - h_after), cap) / dt (module doc, 2). POSITIVE weight. Bounded, NaN -> 0."""
    st = S10.s10_state(env, command_name)
    h = com_hinge(com_offset_xy(env), x0, allow, S11_HOLD_CAP_M)
    S = getattr(env, "_s11_cap", None)
    if S is None:
        S = env._s11_cap = {"h_down": h.clone()}
    fresh = env.episode_length_buf <= 1
    h_down = torch.where(fresh, h, S["h_down"])
    td = (st["since"] <= 0.0).any(dim=1) & ~fresh                       # s10_state zeroes a foot's clock exactly at a real touchdown
    zero = _zero_cmd(env, command_name, cmd_thr)
    gain = (h_down - h).clamp(min=0.0, max=float(cap)) * (td & zero).to(h.dtype)
    S["h_down"] = torch.where(st["down"], h, h_down)                      # the hinge of the last both-feet-down step (frozen in a swing)
    dt = float(env.step_dt)
    r = torch.nan_to_num(gain / dt)
    P = _proof(env, "capture")
    P["calls"] += 1
    P["td"] = P.get("td", 0) + int((td & zero).sum())
    P["paid"] = P.get("paid", 0) + int((gain > 0).sum())
    P["gain"] = P.get("gain", 0.0) + float(gain.sum())
    if P["calls"] % PROOF_EVERY == 0:
        print(f"[s11 capture] {PROOF_EVERY} steps x {env.num_envs} envs: {P['td']} real touchdowns at a zero command, {P['paid']} of them "
              f"removed hinge (mean {1e3 * P['gain'] / max(1, P['paid']):.1f} mm per paid touchdown, cap {1e3 * float(cap):.0f} mm)", flush=True)
        P.update(td=0, paid=0, gain=0.0)
    return r


# ── softness ───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def touchdown_speed(env: "ManagerBasedRLEnv", vz_cap: float = S11_VZ_CAP) -> torch.Tensor:
    """sum over the feet touching down this step of min(max(0, -vz_prev), vz_cap)^2 / dt (module doc, 3). NEGATIVE weight."""
    _, v_feet = S10.feet_state(env)
    vz = torch.nan_to_num(v_feet[..., 2])                                 # (N, 2) FEET order
    S = getattr(env, "_s11_td", None)
    if S is None:
        S = env._s11_td = {"vz_prev": vz.clone()}
    ct = env.scene.sensors["contact_forces"].data.current_contact_time[:, S10._ids(env)[1]]
    dt = float(env.step_dt)
    land = (ct > 0.0) & (ct <= dt + 1e-6)                                 # contact made during this env step (s7._touchdown's test)
    fresh = (env.episode_length_buf <= 1).unsqueeze(1)
    down_speed = (-S["vz_prev"]).clamp(min=0.0, max=float(vz_cap))
    f = (down_speed * down_speed * (land & ~fresh).to(vz.dtype)).sum(dim=1) / dt
    S["vz_prev"] = vz.clone()
    r = torch.nan_to_num(f)
    P = _proof(env, "td_speed")
    P["calls"] += 1
    sel = land & ~fresh
    if sel.any():
        P.setdefault("v", []).append(down_speed[sel].detach().cpu())
    if P["calls"] % PROOF_EVERY == 0:
        v = torch.cat(P.pop("v")) if P.get("v") else torch.zeros(0)
        if v.numel():
            q = torch.quantile(v, torch.tensor([0.5, 0.9, 0.99]))
            print(f"[s11 touchdown_speed] {PROOF_EVERY} steps x {env.num_envs} envs: {v.numel()} touchdowns ({v.numel() / (PROOF_EVERY * env.num_envs * dt):.2f} "
                  f"per env-s), the foot's downward speed 20 ms before p50 / p90 / p99 {float(q[0]):.3f} / {float(q[1]):.3f} / {float(q[2]):.3f} m/s, "
                  f"mean vz^2 {float((v * v).mean()):.4f}", flush=True)
        else:
            print(f"[s11 touchdown_speed] {PROOF_EVERY} steps x {env.num_envs} envs: no touchdown", flush=True)
    return r


# ── the stop's width anchor ────────────────────────────────────────────────────────────────────────────────────────────────────────
def _lateral_sep(env, asset_cfg) -> torch.Tensor:
    from .events import feet_lateral_sep_b                               # the function feet_width_hold_standing measures with
    return feet_lateral_sep_b(env, asset_cfg)


def feet_width_hold_blend(env, asset_cfg: SceneEntityCfg, std: float = 0.03, target: float = 0.32, blend: float = 0.0,
                          command_name: str = S11_COMMAND, cmd_thr: float = 0.03) -> torch.Tensor:
    """exp(-(w - w0)^2 / std^2) at a zero command, w0 = (1 - blend) x env.spawn_feet_width + blend x target (module doc, 4). blend 0 =
    lm7j.feet_width_hold_standing (0 until the anchor exists), blend 1 = s7.feet_width_hold_nominal. POSITIVE weight."""
    w = _lateral_sep(env, asset_cfg)
    b = float(blend)
    if hasattr(env, "spawn_feet_width"):
        w0 = (1.0 - b) * env.spawn_feet_width + b * float(target)
    elif b >= 1.0:
        w0 = torch.full_like(w, float(target))
    else:
        return torch.zeros(env.num_envs, device=env.device)
    e = w - w0
    walking = torch.linalg.norm(env.command_manager.get_command(command_name), dim=1) > cmd_thr
    return torch.nan_to_num(torch.exp(-e * e / (std * std)) * (~walking).to(e.dtype), nan=0.0)
