"""study s7 terms (2026-11-30): stopping + upright sideways + the pinned plant. Design: aspired-isaac-lab scripts/study/S7_DESIGN.md.

Operator 2026-11-30 (confirmed levers): the three stop levers (a touchdown-placement reward at zero command, the step price, which stance
target rules at a stop), a roll penalty scaled by the commanded |vy|, the band levers, the pinned-plant training switch, two seeds per
setting. J = the Exam #4 score (in the fitted plant); every lever names the exam metric that measures it (JOB_VALIDITY 6b). Added
2026-11-30 evening: the stand-roll price below and (gene only, no new term) the weight of the parent's track_yaw_l1.

  stop_place_reward     per TOUCHDOWN at a zero command (|cmd| < cmd_thr, the observed command: Bible rule 32), per foot
                            r = exp(-|p_foot - p_nominal|^2 / sigma^2) - c
                        p_foot = the foot (ankle_roll_link) in the base frame at the touchdown step, p_nominal = foot_stance_tracking's
                        nominal stand [0.01, +-0.16] m. POSITIVE weight; 0 = absent. With c = 1 (the s7 default) r = k - 1 <= 0: a
                        PLACEMENT PRICE -- a step that lands the stance costs ~0, one that lands far costs up to w -- that a tap in place
                        can never farm. Worked (sigma 0.04, c 1): e 1 cm -> 0.94 - 1 = -0.06; e 3 cm -> -0.43; e 6 cm -> -0.89; at w 20
                        that is -1.2 / -8.6 / -17.9 per step = x dt 0.02 -> -0.02 / -0.17 / -0.36 of return per touchdown.
                        With c < 1 a landed step PAYS w (1 - c); then a tap in place at the stance farms unless the step price feet_step_price
                        (0.4 |w_step| per standing touchdown) covers it: 0.4 |w_step| >= w (1 - c) at every corner of the space.
  vy_roll_penalty       p = clip(|vy_cmd| / v_ref, 0, 1) x (1 - exp(-|roll| / sigma)), roll = the pelvis roll from its projected
                        gravity, atan2(-g_y, -g_z) (+ = right side down). Scaled by the COMMANDED sideways speed (observed; never the
                        base velocity, which the actor does not see). Laplace: slope 1 / sigma at roll 0 (not flat where the robot
                        lives, Rule 31), bounded [0, 1]. NEGATIVE weight; 0 = absent.
                        Worked (sigma 0.026 rad = 1.5 deg, v_ref 0.3): vy 0.3, roll 2 deg -> 1 x (1 - exp(-1.33)) = 0.74; vy 0.15 ->
                        0.37; roll 0.5 deg at vy 0.3 -> 0.28.
  stand_roll_penalty    (2026-11-30, Exam #4 rev 4's stand_roll_deg: the stands' mean |roll| from true upright) the same laplace on the
                        same pelvis roll, at a ZERO command: p = g x (1 - exp(-|roll| / sigma)), g = 1[|cmd| < cmd_thr] x (1 - clip(|vy_cmd|
                        / v_ref, 0, 1)) = the zero-command gate (observed, rule 32) times the share vy_roll_penalty does not take: g +
                        vy_roll_scale <= 1 at every step, so a slew-ramp step (|cmd| < 0.03, vy_cmd 0.02) is priced 0.933 / 0.067, never
                        twice in full. Roll only: the exam row is roll, and the stand's pitch already has its own target (s5 torso_pitch,
                        theta0 +1.35 deg nose down), which a pitch price at 0 would fight. NEGATIVE weight; 0 = absent.
                        Worked (sigma 0.026 rad = 1.49 deg): roll 0.5 deg -> 0.285, 1 deg -> 0.489, 2.65 deg (the parent's n3best stand) ->
                        0.831; slope 1 / sigma = 38.5 per rad at roll 0, 19.7 at 1 deg, 5.1 at 3 deg (13 % of it at the exam's zero-point
                        line). At w -2 a 2.65 deg stand costs 1.66 /s, the parent's flat_orientation_l2 (-23.25 sin^2) 0.05 /s.
  feet_width_hold_nominal   stance_anchor 'nominal': feet_width_hold_standing's kernel exp(-(w - w0)^2 / std^2) with w0 FIXED at the
                        nominal stand width (2 x 0.16 = 0.32 m) instead of the width the robot stopped at (env.spawn_feet_width,
                        re-anchored at every stop by reanchor_on_stop): then it agrees with foot_stance_tracking's +-0.16 at a stop.
  the pinned plant      (gene_plant_pin in s7_env_cfg): CoulombDelayedPDActuator = Isaac Lab's DelayedPDActuator (the command
                        delay in physics steps) + a Coulomb joint friction tau_f = Fs tanh(qd / va) subtracted after the effort clip
                        (the plant fits' MJCF frictionloss on the hips, ~2 Nm); projected_gravity_imu_mount / base_ang_vel_imu_mount =
                        the policy's IMU read through the torso IMU's mount rotation M = R_x(roll) R_y(pitch): g_rep = M^T g, w_rep =
                        M^T w (unitree_mujoco plant_fit.py: R_reported = R_true M; imu_pitch > 0 reads more forward pitch). The critic
                        keeps the true values (privileged), observation widths unchanged (warmstart-compatible).

Every term: bounded, NaN -> 0 (Bible rule 14), proof lines printed from the training rollouts (Rule 31: the parent's own numbers).
"""
from __future__ import annotations

import math

import torch
from isaaclab.actuators import DelayedPDActuator, DelayedPDActuatorCfg
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

__all__ = ["S7_FEET", "S7_NOMINAL_STAND", "stop_place_kernel", "stop_place_reward", "pelvis_roll", "vy_roll_scale", "vy_roll_penalty",
           "stand_roll_scale", "stand_roll_penalty", "feet_width_hold_nominal", "coulomb_torque", "CoulombDelayedPDActuator",
           "CoulombDelayedPDActuatorCfg", "imu_mount_T",
           "projected_gravity_imu_mount", "base_ang_vel_imu_mount"]

S7_FEET = ("left_ankle_roll_link", "right_ankle_roll_link")        # explicit order (preserve_order) in the sensor AND the asset cfg
S7_NOMINAL_STAND = ((0.01, 0.16), (0.01, -0.16))                    # = the parent's foot_stance_tracking nominal_stand (asserted in the gene)
PROOF_EVERY = 500                                                   # calls between two proof lines (one call per env step)
SETTLE_S = 3.0                                                      # proof only: the pose-bank reset's zero-command hold (hold_s 3.0)


def _standing(env, command_name: str, cmd_thr: float) -> torch.Tensor:
    return torch.linalg.norm(env.command_manager.get_command(command_name), dim=1) < cmd_thr


def _feet_b_xy(env, asset_cfg) -> torch.Tensor:
    """(N, F, 2): the feet in the base frame (the frame foot_stance_tracking measures in: lm7h._feet_b_xy)"""
    from isaaclab.utils.math import quat_apply_inverse
    asset = env.scene[asset_cfg.name]
    d = asset.data.body_pos_w[:, asset_cfg.body_ids, :3] - asset.data.root_pos_w[:, :3].unsqueeze(1)
    n = d.shape[1]
    q = asset.data.root_quat_w.unsqueeze(1).expand(-1, n, -1).reshape(-1, 4)
    return quat_apply_inverse(q, d.reshape(-1, 3)).reshape(-1, n, 3)[..., :2]


def _touchdown(env, sensor_cfg) -> torch.Tensor:
    """(N, F) bool: the foot made contact during this env step (feet_step_price_standing's test, lm7h)"""
    ct = env.scene.sensors[sensor_cfg.name].data.current_contact_time[:, sensor_cfg.body_ids]
    return (ct > 0.0) & (ct <= env.step_dt + 1e-6)


def _proof(env, key: str):
    """a per-term accumulator on the env: {'n': calls, ...} -> the caller prints every PROOF_EVERY calls"""
    d = getattr(env, "_s7_proof", None)
    if d is None:
        d = env._s7_proof = {}
    return d.setdefault(key, {"calls": 0})


def stop_place_kernel(e2: torch.Tensor, sigma: float, c: float) -> torch.Tensor:
    """r = exp(-e^2 / sigma^2) - c for a squared placement error e2 (m^2)"""
    return torch.exp(-e2 / (sigma * sigma)) - c


def stop_place_reward(env, sensor_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg, sigma: float = 0.04, c: float = 1.0,
                      nominal: tuple = S7_NOMINAL_STAND, command_name: str = "base_velocity", cmd_thr: float = 0.03) -> torch.Tensor:
    """sum over the feet that touched down this step, at a zero command, of exp(-|p_foot - p_nominal|^2 / sigma^2) - c (module doc).
    POSITIVE weight. The sensor and asset cfgs name the same feet in the same order (S7_FEET, preserve_order)."""
    land = _touchdown(env, sensor_cfg)                                         # (N, 2)
    fb = _feet_b_xy(env, asset_cfg)                                            # (N, 2, 2)
    nom = torch.as_tensor(nominal, device=fb.device, dtype=fb.dtype).unsqueeze(0)
    e2 = ((fb - nom) ** 2).sum(dim=-1)                                         # (N, 2) squared placement error
    st = _standing(env, command_name, cmd_thr)
    r = (stop_place_kernel(e2, sigma, c) * land.float()).sum(dim=1) * st.float()
    r = torch.nan_to_num(r, nan=0.0, posinf=0.0, neginf=0.0)
    P = _proof(env, "stop_place")                                              # Rule 31: the parent's stop touchdowns, measured
    P["calls"] += 1
    sel = land & st.unsqueeze(1)
    # the proof splits by episode age: the first SETTLE_S after a reset (the pose-bank spawn + its zero-command hold) settle the feet, a
    # stop later in the episode is the behaviour the exam's stop counts (PROOF ONLY: the reward pays both alike, the policy sees no age)
    eb = getattr(env, "episode_length_buf", None)
    late = (eb > int(SETTLE_S / env.step_dt)) if eb is not None else torch.ones_like(st)
    if sel.any():
        P.setdefault("e", []).append(e2[sel].sqrt().detach().cpu())
        P["n_late"] = P.get("n_late", 0) + int((sel & late.unsqueeze(1)).sum())
        if (sel & late.unsqueeze(1)).any():
            P.setdefault("e_late", []).append(e2[sel & late.unsqueeze(1)].sqrt().detach().cpu())
    P["walk_td"] = P.get("walk_td", 0) + int((land & ~st.unsqueeze(1)).sum())
    prev = P.get("prev_st")                                                    # stops = moving -> zero-command edges (the grip question:
    if prev is not None and prev.shape == st.shape:                            # how many touchdowns does a stop make in Isaac?)
        P["stops_late"] = P.get("stops_late", 0) + int((st & ~prev & late).sum())
    P["prev_st"] = st.clone()
    if P["calls"] % PROOF_EVERY == 0:
        e = torch.cat(P.pop("e")) if P.get("e") else torch.zeros(0)
        el = torch.cat(P.pop("e_late")) if P.get("e_late") else torch.zeros(0)
        n, nl, sl = int(e.numel()), P.get("n_late", 0), P.get("stops_late", 0)
        kl = torch.exp(-(el * el) / (sigma * sigma))
        print(f"[s7 stop_place] after the first {SETTLE_S:g} s of an episode: {sl} stops (moving -> zero command), {nl} zero-command touchdowns "
              f"= {nl / max(1, sl):.2f} per stop; their e median {1e3 * float(el.median()) if nl else float('nan'):.0f} mm, E[k] "
              f"{float(kl.mean()) if nl else float('nan'):.3f}; the other {n - nl} touchdowns are post-reset settling", flush=True)
        P["stops_late"] = P["n_late"] = 0
        if n:
            k = torch.exp(-(e * e) / (sigma * sigma))
            q = torch.quantile(e, torch.tensor([0.5, 0.9]))
            print(f"[s7 stop_place] {PROOF_EVERY} steps x {env.num_envs} envs: {n} touchdowns at a zero command "
                  f"({n / (PROOF_EVERY * env.num_envs * env.step_dt):.3f} per env-s; {P['walk_td']} walking), e median {1e3 * float(q[0]):.0f} mm, "
                  f"p90 {1e3 * float(q[1]):.0f} mm; earned kernel E[k] {float(k.mean()):.3f} (sigma {1e3 * sigma:.0f} mm), r = k - {c:g} mean "
                  f"{float((k - c).mean()):+.3f}, share landing the stance (r > 0) {float(((k - c) > 0).float().mean()):.2f}", flush=True)
        else:
            print(f"[s7 stop_place] {PROOF_EVERY} steps x {env.num_envs} envs: 0 touchdowns at a zero command ({P['walk_td']} walking)", flush=True)
        P["walk_td"] = 0
    return r


def pelvis_roll(g: torch.Tensor) -> torch.Tensor:
    """the roll angle (rad, + = right side down) of a body from its projected gravity g = R^T (0, 0, -1)"""
    return torch.atan2(-g[:, 1], -g[:, 2])


def vy_roll_scale(cmd_vy: torch.Tensor, v_ref: float) -> torch.Tensor:
    """s = clip(|vy_cmd| / v_ref, 0, 1): the share of the sideways command (the observed command, rule 32)"""
    return (cmd_vy.abs() / v_ref).clamp(0.0, 1.0)


def vy_roll_penalty(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"), sigma: float = 0.026, v_ref: float = 0.3,
                    command_name: str = "base_velocity") -> torch.Tensor:
    """clip(|vy_cmd| / v_ref, 0, 1) x (1 - exp(-|roll| / sigma)) (module doc). NEGATIVE weight. Bounded [0, 1], NaN -> 0."""
    s = vy_roll_scale(env.command_manager.get_command(command_name)[:, 1], v_ref)
    roll = pelvis_roll(env.scene[asset_cfg.name].data.projected_gravity_b)
    p = torch.nan_to_num(s * (1.0 - torch.exp(-roll.abs() / sigma)), nan=0.0, posinf=0.0, neginf=0.0)
    P = _proof(env, "vy_roll")
    P["calls"] += 1
    side = s >= 1.0 / 3.0                                                      # |vy| >= 0.1 m/s at v_ref 0.3
    P["n_side"] = P.get("n_side", 0) + int(side.sum())
    P["roll_side"] = P.get("roll_side", 0.0) + float(roll[side].sum()) if side.any() else P.get("roll_side", 0.0)
    P["absroll_side"] = P.get("absroll_side", 0.0) + float(roll[side].abs().sum()) if side.any() else P.get("absroll_side", 0.0)
    P["absroll_rest"] = P.get("absroll_rest", 0.0) + float(roll[~side].abs().sum())
    P["p_sum"] = P.get("p_sum", 0.0) + float(p.sum())
    if P["calls"] % PROOF_EVERY == 0:
        ns, n = P["n_side"], PROOF_EVERY * env.num_envs
        print(f"[s7 vy_roll] {PROOF_EVERY} steps x {env.num_envs} envs: |vy_cmd| >= {v_ref / 3:.2f} on {ns / n:.2f} of the steps, roll there "
              f"mean {math.degrees(P['roll_side'] / max(1, ns)):+.2f} deg (+ = right down), |roll| {math.degrees(P['absroll_side'] / max(1, ns)):.2f} deg "
              f"(elsewhere {math.degrees(P['absroll_rest'] / max(1, n - ns)):.2f}); penalty mean per step {P['p_sum'] / n:.4f} "
              f"(sigma {math.degrees(sigma):.2f} deg)", flush=True)
        for k in ("n_side", "roll_side", "absroll_side", "absroll_rest", "p_sum"):
            P[k] = 0
    return p


def stand_roll_scale(cmd: torch.Tensor, cmd_thr: float, v_ref: float) -> torch.Tensor:
    """g = 1[|cmd| < cmd_thr] x (1 - clip(|vy_cmd| / v_ref, 0, 1)): the zero-command gate (the observed command, rule 32) times the share
    of the step that vy_roll_penalty does NOT take, so g + vy_roll_scale <= 1 at every step and the two never price one step in full
    twice. At an exact zero command g = 1; on a slew ramp |cmd| < cmd_thr with vy_cmd 0.02 (v_ref 0.3) g = 0.933, vy_roll 0.067."""
    st = (torch.linalg.norm(cmd, dim=1) < cmd_thr).float()
    return st * (1.0 - vy_roll_scale(cmd[:, 1], v_ref))


def stand_roll_penalty(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"), sigma: float = 0.026, cmd_thr: float = 0.03,
                       v_ref: float = 0.3, command_name: str = "base_velocity") -> torch.Tensor:
    """stand_roll_scale x (1 - exp(-|roll| / sigma)) (module doc), roll = pelvis_roll (the exam's true base roll). NEGATIVE weight.
    Bounded [0, 1], NaN -> 0."""
    cmd = env.command_manager.get_command(command_name)
    g = stand_roll_scale(cmd, cmd_thr, v_ref)
    roll = pelvis_roll(env.scene[asset_cfg.name].data.projected_gravity_b)
    p = torch.nan_to_num(g * (1.0 - torch.exp(-roll.abs() / sigma)), nan=0.0, posinf=0.0, neginf=0.0)
    P = _proof(env, "stand_roll")                                              # Rule 31: the parent's own stand roll, measured
    P["calls"] += 1
    st = g > 0.0
    ar = torch.nan_to_num(roll.abs(), nan=0.0)
    P["n_st"] = P.get("n_st", 0) + int(st.sum())
    P["roll_st"] = P.get("roll_st", 0.0) + float(roll[st].sum()) if st.any() else P.get("roll_st", 0.0)
    P["absroll_st"] = P.get("absroll_st", 0.0) + float(ar[st].sum()) if st.any() else P.get("absroll_st", 0.0)
    P["over05"] = P.get("over05", 0) + int((st & (ar > math.radians(0.5))).sum())
    P["over15"] = P.get("over15", 0) + int((st & (ar > math.radians(1.5))).sum())
    P["p_sum"] = P.get("p_sum", 0.0) + float(p.sum())
    P["gsum_max"] = max(P.get("gsum_max", 0.0), float((g + vy_roll_scale(cmd[:, 1], v_ref)).max()))
    if P["calls"] % PROOF_EVERY == 0:
        ns, n = P["n_st"], PROOF_EVERY * env.num_envs
        print(f"[s7 stand_roll] {PROOF_EVERY} steps x {env.num_envs} envs: zero command on {ns / n:.2f} of the steps, roll there mean "
              f"{math.degrees(P['roll_st'] / max(1, ns)):+.2f} deg (+ = right down), |roll| {math.degrees(P['absroll_st'] / max(1, ns)):.2f} deg, "
              f"|roll| > 0.5 deg on {P['over05'] / max(1, ns):.2f} / > 1.5 deg on {P['over15'] / max(1, ns):.2f} of them; penalty mean per step "
              f"{P['p_sum'] / n:.4f} (sigma {math.degrees(sigma):.2f} deg); max(stand + vy_roll scale) {P['gsum_max']:.3f} (<= 1: never both in full)",
              flush=True)
        for k in ("n_st", "roll_st", "absroll_st", "over05", "over15", "p_sum", "gsum_max"):
            P[k] = 0
    return p


def _lateral_sep(env, asset_cfg) -> torch.Tensor:
    """the signed lateral foot separation (left y - right y) in the base frame: events.feet_lateral_sep_b, the function
    feet_width_hold_standing itself measures with (imported here so the unit test can replace it)"""
    from .events import feet_lateral_sep_b
    return feet_lateral_sep_b(env, asset_cfg)


def feet_width_hold_nominal(env, asset_cfg: SceneEntityCfg, std: float = 0.03, target: float = 0.32, command_name: str = "base_velocity",
                            cmd_thr: float = 0.03) -> torch.Tensor:
    """exp(-(w - target)^2 / std^2) at a zero command (|cmd| <= cmd_thr, lm7j's gate): feet_width_hold_standing with its anchor FIXED at
    the nominal stand width instead of the width of the last stop. POSITIVE weight (the parent's 3.0)."""
    w = _lateral_sep(env, asset_cfg)
    e = w - target
    walking = torch.linalg.norm(env.command_manager.get_command(command_name), dim=1) > cmd_thr
    return torch.nan_to_num(torch.exp(-e * e / (std * std)) * (~walking).float(), nan=0.0)


# ── the pinned plant ───────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def coulomb_torque(qd: torch.Tensor, fs, va: float) -> torch.Tensor:
    """the Coulomb friction torque Fs tanh(qd / va) (Nm; opposes the motion when subtracted). va = the speed where it is 76 % on."""
    return fs * torch.tanh(qd / va)


class CoulombDelayedPDActuator(DelayedPDActuator):
    """Isaac Lab's DelayedPDActuator (the command delayed by min_delay..max_delay PHYSICS steps, drawn per reset) + a Coulomb joint
    friction subtracted from the clipped effort: tau_applied = clip(kp e + kd de + ff) - Fs tanh(qd / va). Fs 0 = the delayed PD alone."""

    cfg: "CoulombDelayedPDActuatorCfg"

    def compute(self, control_action, joint_pos: torch.Tensor, joint_vel: torch.Tensor):
        control_action = super().compute(control_action, joint_pos, joint_vel)
        if self.cfg.coulomb_nm:
            self.applied_effort = self.applied_effort - coulomb_torque(joint_vel, float(self.cfg.coulomb_nm), float(self.cfg.coulomb_va))
            control_action.joint_efforts = self.applied_effort
        return control_action


@configclass
class CoulombDelayedPDActuatorCfg(DelayedPDActuatorCfg):
    """DelayedPDActuatorCfg + coulomb_nm (Fs, Nm; 0 = off) and coulomb_va (rad/s)"""

    class_type: type = CoulombDelayedPDActuator
    coulomb_nm: float = 0.0
    coulomb_va: float = 0.1


def imu_mount_T(roll: float, pitch: float, device, dtype=torch.float32) -> torch.Tensor:
    """M^T for the torso IMU's mount M = R_x(roll) R_y(pitch): a body-frame vector v reads M^T v in the IMU frame"""
    cr, sr, cp, sp = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch)
    rx = torch.tensor([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], device=device, dtype=dtype)
    ry = torch.tensor([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], device=device, dtype=dtype)
    return (rx @ ry).T


def projected_gravity_imu_mount(env, roll: float = 0.0, pitch: float = 0.0, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """the policy's projected gravity read through the IMU mount: M^T g_b (roll / pitch 0 = Isaac Lab's projected_gravity)"""
    g = env.scene[asset_cfg.name].data.projected_gravity_b
    return g @ imu_mount_T(roll, pitch, g.device, g.dtype).T


def base_ang_vel_imu_mount(env, roll: float = 0.0, pitch: float = 0.0, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """the policy's gyro read through the IMU mount: M^T w_b (roll / pitch 0 = Isaac Lab's base_ang_vel)"""
    w = env.scene[asset_cfg.name].data.root_ang_vel_b
    return w @ imu_mount_T(roll, pitch, w.device, w.dtype).T
