"""stick (2026-12-07): joint friction that STICKS at rest, from the gantry measurement (robots/h1_2/stick_ranges.py). Default OFF: only
the gene robots/h1_2/stick_env_cfg.py adds the event below; no existing task or lever changes.

WHY. The robot's joints hold a position error up to tau_c / kp at rest (ankle pitch: 1.19 Nm / 40 = 0.030 rad stays forever). The
lineage trained with joint friction 0; s8's actuator law (mdp/s8.py) is tau_f = clip(Fs tanh(qd / va), +-a |qd| / dt): ZERO at
qd = 0, so it cannot hold any static load (an equilibrium at rest needs tau_f = the net torque != 0); below ~0.6 rad/s at the ankle
it is the viscous drag a / dt = 2.0 Nm s/rad, i.e. a 1 Nm residual creeps at 0.5 rad/s instead of sticking.

THE LAW = PhysX's own articulation joint friction (Isaac Sim >= 5.0: PxJointFrictionParams, an EFFORT in Nm; static, dynamic,
viscous). It lives inside the solver, so it is IMPLICIT: over one physics step it applies the torque that brings the joint to rest,
if that torque is within the static limit, and the dynamic level against the motion otherwise:

    tau_stop = M qd / dt + tau_net        (tau_net = motor + gravity + coupling + contact: everything but friction)
    |tau_stop| <= Fs_static  ->  tau_f = tau_stop                (stuck: qd_next = 0)
    else                     ->  tau_f = Fs_dynamic sign(tau_stop) (slipping)

with the TRUE joint-space inertia M and the true net torque, which an actuator never knows. Measured on the hanging parent robot in
Isaac (scripts/stick/physx_friction_probe.py, 2026-12-07): it acts on joints driven by Isaac Lab's EXPLICIT actuators (IdealPD ->
set_dof_actuation_forces); left ankle pitch, kp 40, Fs 1.2 Nm: a 0.02 rad step (0.8 Nm) does not move the joint at all, a 0.04 rad
step (1.6 Nm) moves it until |kp e + tau_gravity| = 1.2 Nm (rest error 24.8 mrad with the foot's +0.2 Nm gravity); |qd| at rest
exactly 0, no velocity sign flip in 9 x 1 s of rest; per-env per-joint values written at run time are read back exactly. The gantry
replay (scripts/stick/gantry_replay.py + compare_gantry.py: the 13 recordings replayed on the hanging parent robot, read by
joint_excite's own analysis) at Fs = the measured value: triangle friction -12 % .. +2 % and stick band -11 % .. -1 % of the robot on
all 13 joints (s8's law at the same Fs: friction -55 % .. -92 %, stick band -53 % .. -86 %; zero friction: -100 %); the chirp's
low-frequency gain / phase moves onto the robot's (left ankle pitch 0.74 / -29 deg vs the robot's 0.72 / -33, frictionless 1.01 / -5).
implicit_coulomb() below is that solver model on plain tensors (the unit test's 1-DoF integrator, scripts/test_stick_friction.py).

  stick_friction        event (startup by default; reset possible): Fs ~ U(lo_j, hi_j) per env per joint from a {joint name: (lo, hi)}
                        table (left and right are separate names = separate draws; lo = hi = a fixed value), written into PhysX as
                        static = static_ratio x Fs, dynamic = Fs, viscous = 0, for the table's joints only. Prints a proof line of the
                        LIVE values read back from PhysX (min / mean / max per joint, the L-R correlation).

Isaac Sim < 5 interprets the same number as a UNITLESS coefficient on the joint's spatial force (Isaac Lab's actuator_base_cfg note):
the event refuses to run there rather than train a different plant.

LOAD-DEPENDENT friction on top of this one (2026-12-10, default off): mdp/stick_load.py, Fs = Fs0 + mu |tau_m| every physics step.
"""
from __future__ import annotations

import torch
from isaaclab.managers import SceneEntityCfg

__all__ = ["stick_friction", "write_stick_friction", "draw_stick_fs", "implicit_coulomb", "stick_live_fs"]

PROOF_EVERY = 500


def implicit_coulomb(qd: torch.Tensor, tau_net: torch.Tensor, m, dt: float, fs_static, fs_dynamic) -> torch.Tensor:
    """the friction torque (opposing, to be SUBTRACTED from tau_net) a velocity-level constraint solver applies over one step of a
    joint with inertia m: the torque that makes qd_next = qd + dt (tau_net - tau_f) / m = 0 when it lies within the static limit,
    the dynamic level against the pending motion otherwise (module doc). Broadcasts over tensors."""
    tau_stop = m * qd / dt + tau_net
    fs_static = torch.as_tensor(fs_static, dtype=tau_stop.dtype, device=tau_stop.device)
    fs_dynamic = torch.as_tensor(fs_dynamic, dtype=tau_stop.dtype, device=tau_stop.device)
    return torch.where(tau_stop.abs() <= fs_static, tau_stop, fs_dynamic * torch.sign(tau_stop))


def _isaac_sim_major() -> int:
    from isaaclab.utils.version import get_isaac_sim_version
    return int(get_isaac_sim_version().major)


def _table_ids(asset, table: dict):
    """-> (joint ids list, lo tensor, hi tensor) of a {exact joint name: (lo, hi)} table"""
    ids, lo, hi = [], [], []
    for name, rng in table.items():
        jid, _ = asset.find_joints(f"^{name}$")
        assert len(jid) == 1, f"[stick] joint {name!r}: {len(jid)} matches"
        lo_, hi_ = (float(rng[0]), float(rng[1])) if isinstance(rng, (tuple, list)) else (float(rng), float(rng))
        assert 0.0 <= lo_ <= hi_, f"[stick] {name}: (lo, hi) = ({lo_}, {hi_})"
        ids.append(int(jid[0])); lo.append(lo_); hi.append(hi_)
    return ids, torch.tensor(lo), torch.tensor(hi)


def draw_stick_fs(table_lo: torch.Tensor, table_hi: torch.Tensor, n: int, generator: torch.Generator | None = None) -> torch.Tensor:
    """(n, k) Fs ~ U(lo_j, hi_j), every env and joint its own draw (CPU: the GPU RNG stream is not shifted)"""
    u = torch.rand(n, len(table_lo), generator=generator)
    return table_lo + u * (table_hi - table_lo)


def write_stick_friction(asset, env_ids: torch.Tensor, joint_ids: list, fs: torch.Tensor, static_ratio: float = 1.0):
    """PhysX joint friction of (env_ids x joint_ids): static = static_ratio x fs, dynamic = fs, viscous = 0 (Nm, Nm, Nm s/rad)"""
    assert _isaac_sim_major() >= 5, "[stick] Isaac Sim >= 5 needed: below 5 PhysX reads joint friction as a unitless coefficient"
    assert float(static_ratio) >= 1.0, f"[stick] static_ratio >= 1 (static >= dynamic), got {static_ratio}"
    fs = fs.to(asset.device, torch.float32)
    env_ids = torch.as_tensor(env_ids, device=asset.device, dtype=torch.long)
    asset.write_joint_friction_coefficient_to_sim(fs * float(static_ratio), fs, torch.zeros_like(fs), joint_ids=joint_ids, env_ids=env_ids)


def stick_live_fs(asset, joint_ids: list | None = None) -> torch.Tensor:
    """(num_envs, k, 3) static / dynamic / viscous friction read back from PhysX"""
    fp = asset.root_physx_view.get_dof_friction_properties()
    return fp if joint_ids is None else fp[:, joint_ids]


def _mmm(x: torch.Tensor, fmt: str = "{:.2f}") -> str:
    x = x.detach().float().reshape(-1)
    return "/".join(fmt.format(float(v)) for v in (x.min(), x.mean(), x.max())) if x.numel() else "-"


def stick_friction(env, env_ids, fs_range_per_joint: dict, static_ratio: float = 1.0,
                   asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    """per env, per joint Fs ~ U(lo_j, hi_j) -> PhysX joint friction (module doc). Joints outside the table are not touched."""
    asset = env.scene[asset_cfg.name]
    if env_ids is None or isinstance(env_ids, slice):
        env_ids = torch.arange(env.num_envs)
    env_ids = torch.as_tensor(env_ids).cpu().long()
    cache = getattr(env, "_stick_table", None)
    if cache is None:
        cache = env._stick_table = _table_ids(asset, fs_range_per_joint)
    jids, lo, hi = cache
    fs = draw_stick_fs(lo, hi, len(env_ids))
    write_stick_friction(asset, env_ids, jids, fs, static_ratio)
    cnt = getattr(env, "_stick_calls", 0) + 1
    env._stick_calls = cnt
    if cnt == 1 or cnt % PROOF_EVERY == 0:
        live = stick_live_fs(asset, jids)                                      # (num_envs, k, 3), CPU
        parts = []
        names = list(fs_range_per_joint)
        for i, n in enumerate(names):
            s = f"{n.replace('_joint', '')} {_mmm(live[:, i, 1])}"
            if n.startswith("left_") and ("right_" + n[5:]) in names and env.num_envs >= 3:
                r = names.index("right_" + n[5:])
                a, b = live[:, i, 1], live[:, r, 1]
                if float(a.std()) > 1e-9 and float(b.std()) > 1e-9:
                    s += f" (L-R corr {float(torch.corrcoef(torch.stack([a, b]))[0, 1]):+.2f})"
            parts.append(s)
        ratio = live[:, :, 0] / live[:, :, 1].clamp(min=1e-9)
        print(f"[stick] call {cnt}, {len(env_ids)} envs drawn; LIVE PhysX joint friction over {env.num_envs} envs, dynamic (min/mean/max) "
              f"Nm: " + "; ".join(parts) + f"; static / dynamic {_mmm(ratio[live[:, :, 1] > 0], '{:.3f}') if bool((live[:, :, 1] > 0).any()) else '-'}"
              f"; viscous max {float(live[:, :, 2].abs().max()):.2e}", flush=True)
