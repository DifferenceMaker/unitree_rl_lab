"""study s8 terms (2026-12-04): domain randomisation over the plant parameters the robot-to-sim fits found. Design: aspired-isaac-lab
scripts/study/S8_DESIGN.md; the ranges: robots/h1_2/s8_ranges.py; the gene: robots/h1_2/s8_env_cfg.py.

Every value is drawn PER ENVIRONMENT and, where a group has joints, PER JOINT (left and right independently). GPU-side values (actuator
tensors, the IMU mount) are redrawn at every reset; PhysX body / joint properties (CoM, mass, armature) once at startup (CPU writes,
Isaac Lab's own advice for them; `randomize_rigid_body_com` ADDS to the current CoM, so a reset-mode CoM would random-walk).

  S8PlantActuator       Isaac Lab's IdealPDActuator (explicit PD, then the effort clip) with two per-env plant pieces, each off unless the
                        gene switches it on in the cfg:
                        - a COMMAND DELAY d (physics steps, fractional, one value per env shared by every actuator group: the robot's
                          lowcmd reaches all motors at once): the target applied at physics step k is
                              (1 - f) c[k - n] + f c[k - n - 1],   n = floor(d), f = d - n
                          (positions, velocities and feed-forward efforts alike, like DelayedPDActuator; after a reset the history is
                          filled with the first command, DelayBuffer's semantics). d = 0 returns c[k] exactly.
                        - a COULOMB JOINT FRICTION Fs per env per joint, subtracted after the clip (s7's CoulombDelayedPDActuator, now
                          a tensor). Unlike s7, applied_effort (-> data.applied_torque, the torque / energy rewards) stays the MOTOR's
                          torque and only the effort sent to PhysX is motor - friction: friction is the joint's, not the motor's (the
                          robot's torque reading and the MuJoCo exam's actuator force do not contain it either):
                              tau_f = clip(Fs tanh(qd / va), -a |qd| / dt, +a |qd| / dt),   a = the joint's armature
                          The cap keeps the EXPLICIT friction stable: the actuator torque is held over a physics step, and the
                          velocity change it causes is (M^-1)_jj tau dt <= tau dt / a (M = A + diag(a), A >= 0), so |tau_f| <=
                          a |qd| / dt can at most stop the joint, never reverse it. Without it a swinging foot chatters: ankle roll
                          (armature 0.0102, foot ~0.0008 kg m^2 about the axis) with Fs 1.6 / va 0.1 has the linear gain
                          Fs dt / (va I) = 1.6 x 0.005 / (0.1 x 0.011) = 7.3 > 2 per step. With the cap the ankles' friction is
                          viscous (a / dt = 2.0 Nm s/rad) below |qd| = Fs dt / a = 0.78 rad/s and full Coulomb above; the hips
                          (a 0.063-0.160) are capped only below 0.06-0.16 rad/s. Fs 0 = no friction.
  s8_randomize_motor_gain   reset: per env, per joint ONE draw g ~ U(lo_j, hi_j); the actuator's stiffness AND damping = default x g
                        (the fits' SIM_GAIN: the motor delivers g x the torque its PD asks for). Joints outside the table keep the
                        default (g = 1). Runs after the trunk's randomize_motor_strength (which resets every joint to default first).
  s8_randomize_coulomb  reset: Fs ~ U(0, Fs_max_j) per env per joint into every S8PlantActuator with friction on.
  s8_randomize_delay    reset: d ~ U(0, d_max) per env into every S8PlantActuator (the same d for all groups of an env).
  s8_randomize_torso_com_mass   startup: torso_link CoM += (U(x), U(y), 0) in its own frame, mass and inertia x U(m_lo, m_hi).
  s8_randomize_leg_armature     startup: the leg joints' PhysX armature = default x U(lo, hi), per env per joint.
  s8_randomize_imu_mount        reset: the IMU mount (roll, pitch) per env; projected_gravity_imu_mount_env / base_ang_vel_imu_mount_env
                        = the POLICY's gravity / gyro read through it, M = R_x(roll) R_y(pitch): g_rep = M^T g, w_rep = M^T w
                        (s7's imu_mount_T per env; the critic keeps the truth; no params, so deploy.yaml keeps `params: {}`).

Every event prints a proof line from the LIVE buffers (read back from the actuators / PhysX) at its first call and every PROOF_EVERY
calls: min / mean / max over the envs, the left-right correlation where both sides exist.

NOT modelled (the fits have them; no Isaac mechanism here): ankle-roll series compliance (0.0034-0.0044 rad/Nm; its static part
is a stiffness loss kp / (1 + kp c) = 40 / 1.16 = 34.5, x0.86, inside dr_gain's ankle range), joint play (0.002-0.008 rad), load-
dependent gear loss (5-9 %), stiction, the contact time constant (MuJoCo 5 ms soft contact), sole softness, torque-speed limits.
"""
from __future__ import annotations

import math

import torch
from isaaclab.actuators import IdealPDActuator, IdealPDActuatorCfg
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

__all__ = ["S8PlantActuator", "S8PlantActuatorCfg", "s8_randomize_motor_gain", "s8_randomize_coulomb", "s8_randomize_delay",
           "s8_randomize_torso_com_mass", "s8_randomize_leg_armature", "s8_randomize_imu_mount", "imu_mount_buffer",
           "imu_mount_apply", "projected_gravity_imu_mount_env", "base_ang_vel_imu_mount_env", "s8_live_stats",
           "standing_pose_legs_bonus"]

PROOF_EVERY = 500


# ── helpers ────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def _ids(env, env_ids) -> torch.Tensor:
    if env_ids is None or isinstance(env_ids, slice):
        return torch.arange(env.num_envs, device=env.device)
    return torch.as_tensor(env_ids, device=env.device, dtype=torch.long)


def _proof_due(env, key: str) -> bool:
    d = getattr(env, "_s8_proof", None)
    if d is None:
        d = env._s8_proof = {}
    d[key] = d.get(key, 0) + 1
    return d[key] == 1 or d[key] % PROOF_EVERY == 0


def _table(env, asset, table: dict, key: str, fill: float = 0.0) -> torch.Tensor:
    """(num_joints, k) per-joint values from {joint regex: value or (lo, hi)}; joints matched by no key = fill. Cached on the env."""
    cache = getattr(env, "_s8_tables", None)
    if cache is None:
        cache = env._s8_tables = {}
    ck = (key, tuple(sorted((str(j), tuple(v) if isinstance(v, (tuple, list)) else (float(v),)) for j, v in table.items())))
    if ck not in cache:
        width = max(len(v) if isinstance(v, (tuple, list)) else 1 for v in table.values())
        out = torch.full((asset.num_joints, width), float(fill), device=env.device)
        for expr, v in table.items():
            ids, _ = asset.find_joints(expr)
            assert ids, f"[s8] {key}: no joint matches {expr!r}"
            out[torch.as_tensor(ids, device=env.device)] = torch.as_tensor(v if isinstance(v, (tuple, list)) else (v,), device=env.device,
                                                                           dtype=torch.float32)
        cache[ck] = out
    return cache[ck]


def _act_cols(act, device) -> torch.Tensor:
    """an actuator's global joint indices as a long tensor"""
    ji = act.joint_indices
    if isinstance(ji, slice):
        return torch.arange(act.num_joints, device=device)
    return torch.as_tensor(ji, device=device, dtype=torch.long)


def _mmm(x: torch.Tensor, fmt: str = "{:.3f}") -> str:
    x = x.detach().float().reshape(-1)
    if x.numel() == 0:
        return "-"
    return "/".join(fmt.format(float(v)) for v in (x.min(), x.mean(), x.max()))


def _corr(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.float().reshape(-1), b.float().reshape(-1)
    if a.numel() < 3 or float(a.std()) < 1e-12 or float(b.std()) < 1e-12:
        return float("nan")
    return float(torch.corrcoef(torch.stack([a, b]))[0, 1])


def _lr_pairs(asset, expr: str):
    """[(left id, right id)] of the joints a regex matches"""
    ids, names = asset.find_joints(expr)
    by = dict(zip(names, ids))
    return [(by[n], by["right_" + n[5:]]) for n in names if n.startswith("left_") and "right_" + n[5:] in by]


# ── the plant actuator ─────────────────────────────────────────────────────────────────────────────────────────────────────────────
class S8PlantActuator(IdealPDActuator):
    """IdealPD + a per-env fractional command delay + a per-env per-joint Coulomb friction (module doc). Both off by cfg default."""

    cfg: "S8PlantActuatorCfg"

    def __init__(self, cfg: "S8PlantActuatorCfg", *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)
        n, J, dev = self._num_envs, self.num_joints, self._device
        self.coulomb_fs = torch.zeros(n, J, device=dev)                               # Nm, written by s8_randomize_coulomb
        self.coulomb_cap = self.armature.to(dev).float() / float(cfg.physics_dt)      # Nm s/rad: the stability cap (module doc)
        self.delay_steps = torch.zeros(n, device=dev)                                 # physics steps, written by s8_randomize_delay
        self.friction_effort = torch.zeros(n, J, device=dev)                          # Nm, the last friction torque (motor - this = to PhysX)
        self._L = int(math.floor(float(cfg.max_delay_steps))) + 2 if float(cfg.max_delay_steps) > 0.0 else 0
        if self._L:
            self._hist = {k: torch.zeros(self._L, n, J, device=dev) for k in ("pos", "vel", "eff")}
            self._ptr = 0
            self._fresh = torch.ones(n, dtype=torch.bool, device=dev)
            self._arange = torch.arange(n, device=dev)

    def reset(self, env_ids):
        super().reset(env_ids)
        if self._L:
            if env_ids is None or isinstance(env_ids, slice):
                self._fresh[:] = True
            else:
                self._fresh[torch.as_tensor(env_ids, device=self._device, dtype=torch.long)] = True

    def _delayed(self, key: str, x: torch.Tensor) -> torch.Tensor:
        """push x at the current pointer and return (1 - f) h[n] + f h[n + 1], h[k] = the command k physics steps ago"""
        H, L, p = self._hist[key], self._L, self._ptr
        H[p] = x
        H.copy_(torch.where(self._fresh.view(1, -1, 1), x.unsqueeze(0), H))          # fresh envs: every slot = the first command
        d = self.delay_steps.clamp(0.0, float(self.cfg.max_delay_steps))             # L = floor(max) + 2 slots: h[n0], h[n0 + 1] fit
        n0 = d.floor().long()
        f = (d - n0.float()).unsqueeze(1)
        a = H[(p - n0) % L, self._arange]
        b = H[(p - n0 - 1) % L, self._arange]
        return a + f * (b - a)

    def compute(self, control_action, joint_pos: torch.Tensor, joint_vel: torch.Tensor):
        if self._L:
            self._ptr = (self._ptr + 1) % self._L
            control_action.joint_positions = self._delayed("pos", control_action.joint_positions)
            control_action.joint_velocities = self._delayed("vel", control_action.joint_velocities)
            control_action.joint_efforts = self._delayed("eff", control_action.joint_efforts)
            self._fresh[:] = False
        control_action = super().compute(control_action, joint_pos, joint_vel)
        if self.cfg.coulomb:
            tau_f = self.coulomb_fs * torch.tanh(joint_vel / float(self.cfg.coulomb_va))
            cap = self.coulomb_cap * joint_vel.abs()
            self.friction_effort = torch.maximum(torch.minimum(tau_f, cap), -cap)
            control_action.joint_efforts = self.applied_effort - self.friction_effort     # the sim gets motor - friction;
        return control_action                                                            # applied_effort stays the MOTOR torque


@configclass
class S8PlantActuatorCfg(IdealPDActuatorCfg):
    """IdealPDActuatorCfg + max_delay_steps (0 = no delay path at all), coulomb (False = no friction path), coulomb_va (rad/s),
    physics_dt (s, for the friction cap)"""

    class_type: type = S8PlantActuator
    max_delay_steps: float = 0.0
    coulomb: bool = False
    coulomb_va: float = 0.1
    physics_dt: float = 0.005


def _plant_actuators(asset):
    return [a for a in asset.actuators.values() if isinstance(a, S8PlantActuator)]


# ── reset events (GPU) ─────────────────────────────────────────────────────────────────────────────────────────────────────────────
def s8_randomize_motor_gain(env, env_ids, scale_range_per_joint: dict, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    """per env, per joint g ~ U(lo_j, hi_j) (table joints; the rest g = 1): actuator stiffness AND damping = default x g (module doc)"""
    asset = env.scene[asset_cfg.name]
    ids = _ids(env, env_ids)
    rng = _table(env, asset, scale_range_per_joint, "gain", fill=1.0)                       # (J, 2)
    g = rng[:, 0] + torch.rand(len(ids), asset.num_joints, device=env.device) * (rng[:, 1] - rng[:, 0])
    for act in asset.actuators.values():
        assert not act.is_implicit_model, "[s8 dr_gain] explicit actuators only (an implicit one needs a sim write)"
        c = _act_cols(act, env.device)
        act.stiffness[ids] = asset.data.default_joint_stiffness[ids][:, c] * g[:, c]
        act.damping[ids] = asset.data.default_joint_damping[ids][:, c] * g[:, c]
    if _proof_due(env, "gain"):
        kp = torch.zeros(env.num_envs, asset.num_joints, device=env.device)
        kd = torch.zeros_like(kp)
        for act in asset.actuators.values():
            c = _act_cols(act, env.device)
            kp[:, c] = act.stiffness / asset.data.default_joint_stiffness[:, c].clamp(min=1e-9)
            kd[:, c] = act.damping / asset.data.default_joint_damping[:, c].clamp(min=1e-9)
        parts = []
        for expr in scale_range_per_joint:
            jid, _ = asset.find_joints(expr)
            pr = _lr_pairs(asset, expr)
            parts.append(f"{expr} {_mmm(kp[:, jid])}" + (f" (L-R corr {_corr(kp[:, pr[0][0]], kp[:, pr[0][1]]):+.2f})" if pr else ""))
        print(f"[s8 dr_gain] call {env._s8_proof['gain']}, {len(ids)} envs drawn; LIVE actuator kp / default over {env.num_envs} envs "
              f"(min/mean/max): " + "; ".join(parts) + f"; max |kd scale - kp scale| {float((kd - kp).abs().max()):.2e}", flush=True)


def s8_randomize_coulomb(env, env_ids, fs_max_per_joint: dict, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    """per env, per joint Fs ~ U(0, Fs_max_j) into every S8PlantActuator with friction on (module doc)"""
    asset = env.scene[asset_cfg.name]
    ids = _ids(env, env_ids)
    fmax = _table(env, asset, fs_max_per_joint, "fric", fill=0.0)[:, 0]                       # (J,)
    fs = torch.rand(len(ids), asset.num_joints, device=env.device) * fmax
    covered = torch.zeros(asset.num_joints, dtype=torch.bool, device=env.device)
    for act in _plant_actuators(asset):
        if act.cfg.coulomb:
            c = _act_cols(act, env.device)
            act.coulomb_fs[ids] = fs[:, c]
            covered[c] = True
    assert bool(covered[fmax > 0].all()), "[s8 dr_fric] a joint with Fs_max > 0 sits in no S8PlantActuator with coulomb on"
    if _proof_due(env, "fric"):
        live = torch.zeros(env.num_envs, asset.num_joints, device=env.device)
        va = torch.zeros_like(live)
        for act in _plant_actuators(asset):
            if act.cfg.coulomb:
                c = _act_cols(act, env.device)
                live[:, c] = act.coulomb_fs
                va[:, c] = torch.maximum(torch.full_like(act.coulomb_fs, float(act.cfg.coulomb_va)), act.coulomb_fs / act.coulomb_cap.clamp(min=1e-9))
        parts = []
        for expr in fs_max_per_joint:
            jid, _ = asset.find_joints(expr)
            pr = _lr_pairs(asset, expr)
            parts.append(f"{expr} {_mmm(live[:, jid], '{:.2f}')} Nm, full Coulomb above {_mmm(va[:, jid], '{:.2f}')} rad/s"
                         + (f" (L-R corr {_corr(live[:, pr[0][0]], live[:, pr[0][1]]):+.2f})" if pr else ""))
        print(f"[s8 dr_fric] call {env._s8_proof['fric']}, {len(ids)} envs drawn; LIVE Coulomb Fs over {env.num_envs} envs (min/mean/max): "
              + "; ".join(parts), flush=True)


def s8_randomize_delay(env, env_ids, max_steps: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    """per env d ~ U(0, max_steps) physics steps into every S8PlantActuator (module doc)"""
    asset = env.scene[asset_cfg.name]
    ids = _ids(env, env_ids)
    acts = _plant_actuators(asset)
    assert acts and len(acts) == len(asset.actuators) and all(a._L and float(a.cfg.max_delay_steps) >= float(max_steps) for a in acts), \
        "[s8 dr_delay] every actuator group an S8PlantActuator with a history >= max_steps"
    d = torch.rand(len(ids), device=env.device) * float(max_steps)
    for act in acts:
        act.delay_steps[ids] = d
    if _proof_due(env, "delay"):
        live = acts[0].delay_steps
        same = all(torch.equal(a.delay_steps, live) for a in acts)
        print(f"[s8 dr_delay] call {env._s8_proof['delay']}, {len(ids)} envs drawn; LIVE command delay over {env.num_envs} envs "
              f"(min/mean/max): {_mmm(live, '{:.2f}')} physics steps = {_mmm(live * env.physics_dt * 1e3, '{:.1f}')} ms; > 1.5 steps on "
              f"{float((live > 1.5).float().mean()):.2f} of the envs; the same d in all {len(acts)} groups: {same}", flush=True)


def imu_mount_buffer(env) -> torch.Tensor:
    """(num_envs, 2) the IMU mount (roll, pitch) rad per env; zeros until s8_randomize_imu_mount fills it"""
    buf = getattr(env, "_s8_imu_rp", None)
    if buf is None:
        buf = env._s8_imu_rp = torch.zeros(env.num_envs, 2, device=env.device)
    return buf


def s8_randomize_imu_mount(env, env_ids, roll_range: tuple = (0.0, 0.0), pitch_range: tuple = (0.0, 0.0)):
    """per env roll ~ U(roll_range), pitch ~ U(pitch_range) (rad): the mount the policy's gravity / gyro are read through"""
    buf = imu_mount_buffer(env)
    ids = _ids(env, env_ids)
    u = torch.rand(len(ids), 2, device=env.device)
    lo = torch.tensor([roll_range[0], pitch_range[0]], device=env.device)
    hi = torch.tensor([roll_range[1], pitch_range[1]], device=env.device)
    buf[ids] = lo + u * (hi - lo)
    if _proof_due(env, "imu"):
        print(f"[s8 dr_misc] imu call {env._s8_proof['imu']}, {len(ids)} envs drawn; LIVE IMU mount over {env.num_envs} envs (min/mean/max): "
              f"roll {_mmm(buf[:, 0], '{:+.4f}')} rad, pitch {_mmm(buf[:, 1], '{:+.4f}')} rad", flush=True)


def imu_mount_apply(v: torch.Tensor, rp: torch.Tensor) -> torch.Tensor:
    """M^T v per env, M = R_x(roll) R_y(pitch): first R_x^T, then R_y^T (= mdp.s7.imu_mount_T(roll, pitch) @ v, env by env)"""
    cr, sr = torch.cos(rp[:, 0]), torch.sin(rp[:, 0])
    cp, sp = torch.cos(rp[:, 1]), torch.sin(rp[:, 1])
    x, y, z = v[:, 0], v[:, 1], v[:, 2]
    y1, z1 = cr * y + sr * z, -sr * y + cr * z                                   # R_x(roll)^T v
    return torch.stack([cp * x - sp * z1, y1, sp * x + cp * z1], dim=1)          # R_y(pitch)^T (x, y1, z1)


def projected_gravity_imu_mount_env(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """the policy's projected gravity read through the env's IMU mount (zeros mount = Isaac Lab's projected_gravity)"""
    return imu_mount_apply(env.scene[asset_cfg.name].data.projected_gravity_b, imu_mount_buffer(env))


def base_ang_vel_imu_mount_env(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """the policy's gyro read through the env's IMU mount (zeros mount = Isaac Lab's base_ang_vel)"""
    return imu_mount_apply(env.scene[asset_cfg.name].data.root_ang_vel_b, imu_mount_buffer(env))


# ── startup events (PhysX, CPU writes) ─────────────────────────────────────────────────────────────────────────────────────────────
def s8_randomize_torso_com_mass(env, env_ids, asset_cfg: SceneEntityCfg, com_range: dict, mass_scale: tuple = (1.0, 1.0)):
    """startup: the body's CoM += (U(x), U(y), 0) (its own frame), its mass AND inertia x U(mass_scale) (uniform density), per env.
    CPU draws: the GPU RNG stream is not shifted."""
    asset = env.scene[asset_cfg.name]
    ids = torch.arange(env.num_envs) if env_ids is None or isinstance(env_ids, slice) else torch.as_tensor(env_ids).cpu()
    bids = torch.as_tensor(asset_cfg.body_ids if not isinstance(asset_cfg.body_ids, slice) else range(asset.num_bodies), dtype=torch.long)
    assert len(bids) == 1, f"[s8 dr_com] one body, got {asset_cfg.body_names} -> {bids.tolist()}"
    coms = asset.root_physx_view.get_coms().clone()
    com0 = coms[ids[:, None], bids, :3].clone()
    r = torch.zeros(len(ids), 3)
    for k, i in (("x", 0), ("y", 1)):
        lo, hi = com_range.get(k, (0.0, 0.0))
        r[:, i] = float(lo) + torch.rand(len(ids)) * (float(hi) - float(lo))
    coms[ids[:, None], bids, :3] += r.unsqueeze(1)
    asset.root_physx_view.set_coms(coms, ids)
    m_lo, m_hi = (float(x) for x in mass_scale)
    if (m_lo, m_hi) != (1.0, 1.0):
        sc = m_lo + torch.rand(len(ids), 1) * (m_hi - m_lo)
        masses = asset.root_physx_view.get_masses()
        dm = asset.data.default_mass[ids[:, None], bids].cpu()
        masses[ids[:, None], bids] = dm * sc
        asset.root_physx_view.set_masses(masses, ids)
        inert = asset.root_physx_view.get_inertias()
        inert[ids[:, None], bids] = asset.data.default_inertia[ids[:, None], bids].cpu() * sc[..., None]
        asset.root_physx_view.set_inertias(inert, ids)
    live = asset.root_physx_view.get_coms()[ids[:, None], bids, :3] - com0
    ms = asset.root_physx_view.get_masses()[ids[:, None], bids] / asset.data.default_mass[ids[:, None], bids].cpu()
    print(f"[s8 dr_com] startup, {len(ids)} envs; LIVE {asset_cfg.body_names} CoM shift read back from PhysX (min/mean/max): x "
          f"{_mmm(live[..., 0] * 1e3, '{:+.1f}')} mm, y {_mmm(live[..., 1] * 1e3, '{:+.1f}')} mm, z {_mmm(live[..., 2] * 1e3, '{:+.1f}')} mm; mass "
          f"scale {_mmm(ms, '{:.4f}')} (default {float(asset.data.default_mass[0, bids[0]]):.3f} kg)", flush=True)


def s8_randomize_leg_armature(env, env_ids, asset_cfg: SceneEntityCfg, scale_range: tuple = (1.0, 1.0)):
    """startup: the joints' PhysX armature = default x U(scale_range), per env per joint (CPU draw)"""
    asset = env.scene[asset_cfg.name]
    jids = list(asset_cfg.joint_ids) if not isinstance(asset_cfg.joint_ids, slice) else list(range(asset.num_joints))
    ids = torch.arange(env.num_envs, device=asset.device) if env_ids is None or isinstance(env_ids, slice) else torch.as_tensor(env_ids, device=asset.device)
    lo, hi = (float(x) for x in scale_range)
    sc = (lo + torch.rand(len(ids), len(jids)) * (hi - lo)).to(asset.device)
    arm = asset.data.default_joint_armature[ids][:, jids] * sc
    asset.write_joint_armature_to_sim(arm, joint_ids=jids, env_ids=ids)
    live = asset.root_physx_view.get_dof_armatures()[:, jids] / asset.data.default_joint_armature[:, jids].cpu().clamp(min=1e-12)
    pr = _lr_pairs(asset, ".*_knee_joint")
    kc = [jids.index(p) for p in pr[0]] if pr and all(p in jids for p in pr[0]) else None
    print(f"[s8 dr_misc] armature startup, {len(ids)} envs x {len(jids)} joints; LIVE PhysX armature / default (min/mean/max): {_mmm(live, '{:.4f}')}"
          + (f" (knee L-R corr {_corr(live[:, kc[0]], live[:, kc[1]]):+.2f})" if kc else ""), flush=True)


def s8_live_stats(env, asset_name: str = "robot") -> dict:
    """the live per-env plant values (for a probe): {name: tensor} of what every s8 group holds right now"""
    asset = env.scene[asset_name]
    out = {}
    kp = torch.zeros(env.num_envs, asset.num_joints, device=env.device)
    for act in asset.actuators.values():
        c = _act_cols(act, env.device)
        kp[:, c] = act.stiffness / asset.data.default_joint_stiffness[:, c].clamp(min=1e-9)
    out["kp_scale"] = kp
    pa = _plant_actuators(asset)
    if pa:
        fs = torch.zeros_like(kp)
        for act in pa:
            fs[:, _act_cols(act, env.device)] = act.coulomb_fs
        out["coulomb_fs"] = fs
        out["delay_steps"] = pa[0].delay_steps.clone()
    out["imu_rp"] = imu_mount_buffer(env).clone()
    out["encoder_offset"] = getattr(env, "encoder_offset", torch.zeros_like(kp)).clone()
    out["armature"] = asset.root_physx_view.get_dof_armatures().clone()
    out["coms"] = asset.root_physx_view.get_coms().clone()
    out["masses"] = asset.root_physx_view.get_masses().clone()
    return out


def standing_pose_legs_bonus(env, std: float, asset_cfg: SceneEntityCfg, command_name: str = "base_velocity", cmd_thr: float = 0.03) -> torch.Tensor:
    """the default stance FOLLOWED at rest (s8 lever pose_legs_w, 2026-12-05): exp(-sum_j (q_j - q_j0)^2 / std^2) over the joints of
    asset_cfg (the 12 leg joints + the torso), paid only at a zero command (|cmd| <= cmd_thr, an observation: the gate is observable).

    Why a new term: the parent's standing_pose (rewards.standing_pose_bonus) sums over ALL 27 joints, and the 14 arm joints sit far from
    their defaults (the arm workspace commands), so its error is ~0.3 rad^2: at its std 0.8 it earns ~0.6 with a slope of 1 per rad^2,
    and sharpened to std 0.10 it earns exp(-0.3 / 0.01) = 1e-13 (measured 0.0000 in the 300-iteration smoke of 2026-12-05): a dead
    kernel at one end, a flat one at the other. Over the legs + torso alone the rest error is ~0.01-0.02 rad^2 (stock quiet leg: 1.2
    deg rms on 12 joints + a 4 deg torso = 0.010; in training with pushes and encoder offsets ~0.018, from stance_bonus_legs_torso's
    income), so at std 0.15 the kernel earns exp(-0.018 / 0.0225) = 0.45 with a slope of 20 per rad^2: alive where the robot stands.
    The gate keeps it off every commanded step (no standing subsidy at a small command; the ungated twin stance_bonus_legs_torso stays
    at the parent's 0.75)."""
    asset = env.scene[asset_cfg.name]
    d = asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    cmd = torch.linalg.norm(env.command_manager.get_command(command_name), dim=1)
    return torch.exp(-torch.sum(d * d, dim=-1) / (std * std)) * (cmd <= cmd_thr).float()
