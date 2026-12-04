"""s8 term unit tests (no simulator): mdp/s8.py + robots/h1_2/s8_ranges.py on synthetic states. The REAL files are loaded with stubbed
isaaclab imports (the IdealPD stub = Isaac Lab's IdealPDActuator.compute line by line); the delay reference is Isaac Lab's REAL
DelayBuffer (isaaclab/utils/buffers, loaded by path). Checks:
  1. the command delay: d = 0 returns the command bit for bit; integer d = 1..3 equals DelayBuffer(set_time_lag(d)) step by step, through
     a mid-run reset of half the envs; a fractional d = (1 - f) c[k - n] + f c[k - n - 1]; a fractional maximum (1.5) is reachable.
  2. the Coulomb friction: tau_f = clip(Fs tanh(qd / va), -a |qd| / dt, a |qd| / dt) with the module's worked numbers (ankle a 0.0102:
     viscous 2.04 Nm s/rad below 0.78 rad/s); it opposes qd, 0 at qd 0; applied_effort stays the motor's torque, the sim gets motor -
     friction; coulomb off = IdealPD exactly. STABILITY: a swinging ankle (I = 0.011, Fs 1.6, va 0.1, dt 0.005, explicit) chatters
     without the cap (qd changes sign) and stops monotonically with it.
  3. the IMU mount: imu_mount_apply = s7's imu_mount_T(roll, pitch) @ v env by env; zero mount = identity.
  4. the events on a stub articulation (4096 envs, two actuator groups): kp AND kd x the same g inside the table's range, joints outside
     the table untouched, left and right drawn independently (|corr| < 0.05); Fs in [0, Fmax], a joint with Fmax > 0 outside every
     friction group refused; one d per env shared by every group; the IMU mount inside its ranges.
  5. s8_ranges: s = 0 = the stock plant in every group and enc_plan(0) = s7_bands.plan (the parent's 2 rungs); s = 1 = the FULL values;
     s = 0.5 = the docstring's knee (0.90, 1.15); out-of-range scales refused; the encoder climb: rung 0 = s7's held table, every rung
     <= x1.25, the last rung = the target, rung 1 of the non-ankle joints = the parent's rung 1; sum b^2 at s = 0 / 0.5 / 1.
Usage: python -I scripts/test_s8_terms.py   (any python with torch)   -> "ALL PASS"
"""
import importlib.util
import math
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import torch

REPO = Path(__file__).resolve().parents[1]
PKG = REPO / "source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion"
ISAACLAB = Path.home() / "Projects/robot_projects/repos/IsaacLab/source/isaaclab/isaaclab"
FAILS = []


def check(c, msg):
    print(("  ok  " if c else "  FAIL ") + msg)
    if not c:
        FAILS.append(msg)


class _StubIdealPD:
    """Isaac Lab's IdealPDActuator (actuator_pd.py: compute) on plain tensors"""
    is_implicit_model = False

    def __init__(self, cfg, joint_names, joint_ids, num_envs, device, stiffness=40.0, damping=2.0, armature=0.0102, effort_limit=1e9):
        J = len(joint_names)
        self.cfg, self._num_envs, self._device, self.num_joints, self.joint_indices = cfg, num_envs, device, J, joint_ids
        self.joint_names = joint_names
        full = lambda v: torch.full((num_envs, J), float(v), device=device)
        self.stiffness, self.damping, self.armature, self.effort_limit = full(stiffness), full(damping), full(armature), effort_limit

    def reset(self, env_ids):
        pass

    def _clip_effort(self, e):
        return e.clamp(-self.effort_limit, self.effort_limit)

    def compute(self, ca, joint_pos, joint_vel):
        self.seen = (ca.joint_positions.clone(), ca.joint_velocities.clone(), ca.joint_efforts.clone())   # what reaches the PD
        error_pos = ca.joint_positions - joint_pos
        error_vel = ca.joint_velocities - joint_vel
        self.computed_effort = self.stiffness * error_pos + self.damping * error_vel + ca.joint_efforts
        self.applied_effort = self._clip_effort(self.computed_effort)
        ca.joint_efforts = self.applied_effort
        ca.joint_positions = None
        ca.joint_velocities = None
        return ca


def load():
    m = {n: types.ModuleType(n) for n in ("isaaclab", "isaaclab.managers", "isaaclab.actuators", "isaaclab.utils")}
    m["isaaclab.managers"].SceneEntityCfg = lambda name, **kw: SimpleNamespace(name=name, **kw)
    m["isaaclab.actuators"].IdealPDActuator = _StubIdealPD
    m["isaaclab.actuators"].IdealPDActuatorCfg = type("IdealPDActuatorCfg", (), {})
    m["isaaclab.utils"].configclass = lambda cls: cls
    saved = {k: sys.modules.get(k) for k in m}
    sys.modules.update(m)
    mod = types.ModuleType("s8"); mod.__file__ = str(PKG / "mdp/s8.py")
    exec(compile((PKG / "mdp/s8.py").read_text(), mod.__file__, "exec"), mod.__dict__)
    # s7 for imu_mount_T (its own isaaclab imports stubbed the same way)
    m2 = {n: types.ModuleType(n) for n in ("isaaclab.envs", "isaaclab.utils.math")}
    m["isaaclab.actuators"].DelayedPDActuator = _StubIdealPD
    m["isaaclab.actuators"].DelayedPDActuatorCfg = type("DelayedPDActuatorCfg", (), {})
    m2["isaaclab.utils.math"].quat_apply_inverse = lambda q, v: v
    sys.modules.update(m2)
    s7 = types.ModuleType("s7"); s7.__file__ = str(PKG / "mdp/s7.py")
    exec(compile((PKG / "mdp/s7.py").read_text(), s7.__file__, "exec"), s7.__dict__)
    # Isaac Lab's real DelayBuffer (+ CircularBuffer), by path, as a tiny package
    pk = types.ModuleType("_il_buffers"); pk.__path__ = [str(ISAACLAB / "utils/buffers")]
    sys.modules["_il_buffers"] = pk
    for name in ("circular_buffer", "delay_buffer"):
        spec = importlib.util.spec_from_file_location(f"_il_buffers.{name}", ISAACLAB / f"utils/buffers/{name}.py")
        mm = importlib.util.module_from_spec(spec); sys.modules[spec.name] = mm; spec.loader.exec_module(mm)
    spec = importlib.util.spec_from_file_location("s8_ranges", PKG / "robots/h1_2/s8_ranges.py")
    R = importlib.util.module_from_spec(spec); spec.loader.exec_module(R)
    return mod, s7, sys.modules["_il_buffers.delay_buffer"].DelayBuffer, R


def make_act(S, n, J, max_delay=0.0, coulomb=False, va=0.1, dt=0.005, joint_ids=None, **kw):
    """the REAL S8PlantActuator over the IdealPD stub"""
    cfg = SimpleNamespace(max_delay_steps=max_delay, coulomb=coulomb, coulomb_va=va, physics_dt=dt)
    names = [f"j{i}" for i in range(J)]
    return S.S8PlantActuator(cfg, names, joint_ids if joint_ids is not None else list(range(J)), n, "cpu", **kw)


def ca_of(p, v, e):
    return SimpleNamespace(joint_positions=p.clone(), joint_velocities=v.clone(), joint_efforts=e.clone(), joint_indices=None)


def main():
    S, S7, DelayBuffer, R = load()
    torch.manual_seed(0)

    print("1. the command delay")
    n, J, T = 6, 3, 14
    seq = torch.randn(T, n, J)
    for d in (0, 1, 2, 3):
        act = make_act(S, n, J, max_delay=3.0)
        act.delay_steps[:] = float(d)
        buf = DelayBuffer(3, n, device="cpu"); buf.set_time_lag(d)
        ok = True
        for k in range(T):
            if k == 7:                                              # reset half the envs mid-run
                act.reset([0, 2, 4]); buf.reset([0, 2, 4])
            act.compute(ca_of(seq[k], seq[k] * 2, seq[k] * 3), seq[k] * 0, seq[k] * 0)
            ref = buf.compute(seq[k])
            p, v, e = act.seen
            ok &= torch.equal(p, ref) and torch.equal(v, 2 * ref) and torch.equal(e, 3 * ref)
            if d == 0:
                ok &= torch.equal(p, seq[k])
        check(ok, f"d = {d}: positions / velocities / efforts == Isaac Lab DelayBuffer(lag {d}) at all {T} steps, through a reset of envs 0 2 4"
              + (" (and == the command bit for bit)" if d == 0 else ""))
    act = make_act(S, n, J, max_delay=3.0); act.delay_steps[:] = 1.5
    outs = []
    for k in range(T):
        act.compute(ca_of(seq[k], seq[k], seq[k]), seq[k], seq[k]); outs.append(act.seen[0])
    want = 0.5 * seq[T - 2] + 0.5 * seq[T - 3]
    check(torch.allclose(outs[-1], want, atol=1e-6), "d = 1.5: output = 0.5 c[k - 1] + 0.5 c[k - 2]")
    act = make_act(S, n, J, max_delay=1.5); act.delay_steps[:] = 1.5
    for k in range(T):
        act.compute(ca_of(seq[k], seq[k], seq[k]), seq[k], seq[k])
    check(act._L == 3 and torch.allclose(act.seen[0], want, atol=1e-6), "max_delay 1.5 (L = 3 slots): d = 1.5 reachable, not clamped to 1")
    act = make_act(S, n, J, max_delay=3.0); act.delay_steps[:] = torch.tensor([0.0, 0.5, 1.0, 2.25, 3.0, 2.0])
    for k in range(T):
        act.compute(ca_of(seq[k], seq[k], seq[k]), seq[k], seq[k])
    exp = torch.stack([(1 - (d - math.floor(d))) * seq[T - 1 - math.floor(d), i] + (d - math.floor(d)) * seq[T - 2 - math.floor(d), i]
                       for i, d in enumerate([0.0, 0.5, 1.0, 2.25, 3.0, 2.0])])
    check(torch.allclose(act.seen[0], exp, atol=1e-6), "per-env delays (0, 0.5, 1, 2.25, 3, 2): each env its own interpolated lag")

    print("2. the Coulomb friction")
    dt, va, a_ank = 0.005, 0.1, 0.0102
    act = make_act(S, 5, 1, coulomb=True, va=va, dt=dt, stiffness=0.0, damping=0.0, armature=a_ank)
    act.coulomb_fs[:] = 1.6
    qd = torch.tensor([[0.0], [0.5], [-0.5], [1.0], [-3.0]])
    z = torch.zeros(5, 1)
    out = act.compute(ca_of(z, z, z + 7.0), z, qd)
    tf = act.friction_effort[:, 0]
    want = [0.0, a_ank / dt * 0.5, -a_ank / dt * 0.5, 1.6 * math.tanh(10.0), -1.6 * math.tanh(30.0)]
    check(all(abs(float(tf[i]) - want[i]) < 1e-5 for i in range(5)),
          f"tau_f at qd (0, 0.5, -0.5, 1, -3) = {[round(float(x), 4) for x in tf]} == {[round(w, 4) for w in want]} (viscous {a_ank / dt:.2f} Nm s/rad below "
          f"{1.6 * dt / a_ank:.2f} rad/s, Coulomb 1.6 above)")
    check(torch.allclose(act.applied_effort, z + 7.0) and torch.allclose(out.joint_efforts, 7.0 - act.friction_effort),
          "applied_effort = the motor's 7 Nm (-> data.applied_torque); the sim gets 7 - tau_f")
    act0 = make_act(S, 5, 1, coulomb=False, stiffness=0.0, damping=0.0)
    act0.coulomb_fs[:] = 1.6
    out0 = act0.compute(ca_of(z, z, z + 7.0), z, qd)
    check(torch.equal(out0.joint_efforts, z + 7.0), "coulomb off: the effort = IdealPD's exactly (Fs ignored)")

    def swing(cap: bool, steps=200, I=0.011, Fs=1.6, qd0=0.3):
        q = qd0; flips = 0; tr = [q]
        for _ in range(steps):
            tf = Fs * math.tanh(q / va)
            if cap:
                tf = max(min(tf, a_ank * abs(q) / dt), -a_ank * abs(q) / dt)
            qn = q - tf * dt / I
            flips += (qn * q < 0)
            q = qn; tr.append(q)
        return flips, max(abs(x) for x in tr[-20:]), tr
    f0, last0, _ = swing(False)
    f1, last1, tr1 = swing(True)
    mono = all(abs(b) <= abs(a) + 1e-12 for a, b in zip(tr1, tr1[1:])) and all(x >= -1e-12 for x in tr1)
    check(f0 > 10 and last0 > 0.01, f"no cap: a free ankle (I 0.011, Fs 1.6) chatters: {f0} sign flips in 200 steps, |qd| still {last0:.3f} rad/s")
    check(f1 == 0 and mono and last1 < 1e-3, f"with the cap: {f1} sign flips, |qd| falls monotonically to {last1:.1e} rad/s")

    print("3. the IMU mount")
    rp = torch.tensor([[0.0, 0.0], [0.004, -0.018], [-0.005, -0.035], [0.03, 0.02]])
    v = torch.randn(4, 3)
    got = S.imu_mount_apply(v, rp)
    ref = torch.stack([torch.as_tensor(S7.imu_mount_T(float(r), float(p), "cpu"), dtype=torch.float32) @ v[i] for i, (r, p) in enumerate(rp.tolist())])
    check(torch.allclose(got, ref, atol=1e-6), "imu_mount_apply == s7.imu_mount_T(roll, pitch) @ v, env by env")
    check(torch.equal(got[0], v[0]), "zero mount = identity (bit for bit)")

    print("4. the events on a stub articulation")
    N = 4096
    names = ["left_hip_yaw_joint", "right_hip_yaw_joint", "left_knee_joint", "right_knee_joint", "left_ankle_roll_joint",
             "right_ankle_roll_joint", "torso_joint"]
    import re

    def find_joints(expr):
        ids = [i for i, nm in enumerate(names) if re.fullmatch(expr, nm)]
        return ids, [names[i] for i in ids]
    g1 = make_act(S, N, 4, coulomb=True, joint_ids=torch.tensor([0, 1, 2, 3]), max_delay=3.0, stiffness=100.0, damping=5.0, armature=0.16)
    g2 = make_act(S, N, 3, coulomb=True, joint_ids=torch.tensor([4, 5, 6]), max_delay=3.0, stiffness=40.0, damping=2.0)
    data = SimpleNamespace(default_joint_stiffness=torch.tensor([[100.0] * 4 + [40.0] * 3]).repeat(N, 1),
                           default_joint_damping=torch.tensor([[5.0] * 4 + [2.0] * 3]).repeat(N, 1))
    robot = SimpleNamespace(actuators={"legs": g1, "ankles": g2}, data=data, num_joints=7, find_joints=find_joints)
    env = SimpleNamespace(scene={"robot": robot}, num_envs=N, device="cpu", physics_dt=0.005)
    AC = SimpleNamespace(name="robot")
    rng = R.gain_ranges(1.0)
    S.s8_randomize_motor_gain(env, None, rng, AC)
    kp = torch.cat([g1.stiffness / 100.0, g2.stiffness / 40.0], 1)
    kd = torch.cat([g1.damping / 5.0, g2.damping / 2.0], 1)
    inr = all(float(kp[:, j].min()) >= lo - 1e-6 and float(kp[:, j].max()) <= hi + 1e-6
              for j, (lo, hi) in [(0, rng[".*_hip_.*_joint"]), (2, rng[".*_knee_joint"]), (4, rng[".*_ankle_.*_joint"])])
    check(inr and float(kp[:, 2].min()) < 0.82 and float(kp[:, 2].max()) > 1.28, f"kp scale inside the table (knee {float(kp[:, 2].min()):.3f}-{float(kp[:, 2].max()):.3f} "
          f"of 0.80-1.30)")
    check(torch.allclose(kd, kp, atol=1e-6), "kd scale == kp scale (one draw g per env per joint)")
    check(torch.equal(g2.stiffness[:, 2], torch.full((N,), 40.0)), "torso (outside the table) keeps its default kp")
    c = float(torch.corrcoef(torch.stack([kp[:, 2], kp[:, 3]]))[0, 1])
    check(abs(c) < 0.05, f"left / right knee drawn independently: corr {c:+.3f}")
    S.s8_randomize_motor_gain(env, torch.tensor([0, 1]), {".*_knee_joint": (1.0, 1.0)}, AC)
    check(float((g1.stiffness[:2, 2:4] - 100.0).abs().max()) < 1e-6 and float((g1.stiffness[2:, 2:4] / 100.0 - kp[2:, 2:4]).abs().max()) < 1e-6,
          "a reset of envs 0 1 redraws only them (from the DEFAULT, not compounding)")
    fmax = {".*_hip_yaw_joint": 2.0, ".*_knee_joint": 1.2, ".*_ankle_roll_joint": 1.6}
    S.s8_randomize_coulomb(env, None, fmax, AC)
    fs = torch.cat([g1.coulomb_fs, g2.coulomb_fs], 1)
    check(float(fs[:, :2].min()) >= 0 and float(fs[:, :2].max()) <= 2.0 and float(fs[:, :2].max()) > 1.95 and float(fs[:, 6].abs().max()) == 0.0,
          f"Fs in [0, Fmax] (hip yaw max {float(fs[:, :2].max()):.3f} of 2.0; torso 0)")
    g2.cfg.coulomb = False
    try:
        S.s8_randomize_coulomb(env, None, fmax, AC); check(False, "a joint with Fmax > 0 outside every friction group must be refused")
    except AssertionError:
        check(True, "a joint with Fmax > 0 outside every friction group is refused")
    g2.cfg.coulomb = True
    S.s8_randomize_delay(env, None, 3.0, AC)
    check(torch.equal(g1.delay_steps, g2.delay_steps) and float(g1.delay_steps.min()) >= 0 and float(g1.delay_steps.max()) <= 3.0
          and float(g1.delay_steps.std()) > 0.8, f"one d per env shared by both groups, in [0, 3] (sd {float(g1.delay_steps.std()):.3f}; U(0,3) 0.866)")
    S.s8_randomize_imu_mount(env, None, (-0.005, 0.005), (-0.035, 0.0))
    b = env._s8_imu_rp
    check(float(b[:, 0].abs().max()) <= 0.005 and float(b[:, 1].max()) <= 0.0 and float(b[:, 1].min()) >= -0.035 and float(b[:, 1].std()) > 0.009,
          f"IMU mount roll in +-0.005, pitch in [-0.035, 0] (pitch sd {float(b[:, 1].std()):.4f}; U 0.0101)")

    print("5. s8_ranges")
    B7 = R.B7
    z0 = (R.gain_ranges(0), R.fric_max(0), R.delay_max(0), R.com_ranges(0), R.misc_ranges(0))
    check(all(v == (1.0, 1.0) for v in z0[0].values()) and all(v == 0.0 for v in z0[1].values()) and z0[2] == 0.0
          and z0[3] == ({"x": (0.0, 0.0), "y": (0.0, 0.0)}, (1.0, 1.0)) and z0[4] == ((1.0, 1.0), {"roll": (0.0, 0.0), "pitch": (0.0, 0.0)}),
          "s = 0: the stock plant in every group")
    check(R.enc_plan(0, 0.0323, 0.0232) == B7.plan(0.0323, 0.0232) and len(B7.plan(0.0323, 0.0232)[2]) == 2,
          "enc_plan(0) = s7_bands.plan = the parent's 2-rung ladder")
    check(R.gain_ranges(1) == R.GAIN_FULL and R.fric_max(1) == R.FRIC_FULL and R.delay_max(1) == R.DELAY_FULL
          and R.com_ranges(1) == (R.COM_FULL, R.MASS_FULL) and R.misc_ranges(1) == (R.ARM_FULL, R.IMU_FULL), "s = 1: the FULL values exactly")
    check(R.gain_ranges(0.5)[".*_knee_joint"] == (0.9, 1.15), f"s = 0.5: knee {R.gain_ranges(0.5)['.*_knee_joint']} (the docstring's worked number)")
    for bad in (-0.1, 1.1):
        try:
            R.check_scale("dr_gain", bad); check(False, f"scale {bad} must be refused")
        except AssertionError:
            check(True, f"scale {bad} refused")
    for s in (0.25, 0.5, 1.0):
        t, held, rungs = R.enc_plan(s, 0.0323, 0.0232)
        t7, h7, r7 = B7.plan(0.0323, 0.0232)
        okr = rungs[0] == {j: round(h7[j], 6) for j in t} and rungs[-1] == {j: round(float(t[j]), 6) for j in t} \
            and all(b[j] <= 1.25 * a[j] + 1e-9 and b[j] >= a[j] for a, b in zip(rungs, rungs[1:]) for j in t) \
            and all(rungs[1][j] == r7[1][j] for j in t if j not in (R.AP, R.AR))
        check(okr, f"s = {s}: {len(rungs) - 1} rungs, rung 0 = the held table, <= x1.25, last = target (ap {t[R.AP]:g}, ar {t[R.AR]:g}), "
              f"non-ankle rung 1 = the parent's; sum b^2 {R.sum_b2(t) * 1e3:.2f}e-3")
    print(f"  sum b^2: parent {R.sum_b2(B7.plan(0.0323, 0.0232)[0]) * 1e3:.2f}e-3, s 0.5 {R.sum_b2(R.enc_plan(0.5, 0.0323, 0.0232)[0]) * 1e3:.2f}e-3, "
          f"s 1 {R.sum_b2(R.enc_plan(1, 0.0323, 0.0232)[0]) * 1e3:.2f}e-3 (enc03 broke training at 11.7e-3)")

    print("6. the legs + torso standing kernel (lever pose_legs_w)")
    n, legs = 5, [0, 1, 2, 3]                                   # 6 joints: four "legs + torso", two "arms"
    q0 = torch.zeros(n, 6); q = torch.zeros(n, 6)
    q[1, 0] = 0.15                                              # one leg joint 0.15 rad off: exp(-0.0225 / 0.0225) = 0.368
    q[2, 4] = 1.0                                               # an ARM joint 1 rad off: must not count
    q[3, 1] = 0.15; q[4, 0] = 0.15
    cmd = torch.zeros(n, 3); cmd[3, 0] = 0.05; cmd[4, 0] = 0.03  # env 3 is commanded (gate off), env 4 sits on the threshold (still standing)
    env = SimpleNamespace(scene={"robot": SimpleNamespace(data=SimpleNamespace(joint_pos=q, default_joint_pos=q0))},
                          command_manager=SimpleNamespace(get_command=lambda name: cmd))
    r = S.standing_pose_legs_bonus(env, std=0.15, asset_cfg=SimpleNamespace(name="robot", joint_ids=legs), cmd_thr=0.03)
    e1 = math.exp(-1.0)
    check(abs(float(r[0]) - 1.0) < 1e-6 and abs(float(r[1]) - e1) < 1e-6, f"at the default 1.0; one leg joint one std off exp(-1) = {float(r[1]):.4f}")
    check(abs(float(r[2]) - 1.0) < 1e-6, "an arm joint 1 rad off does not count (the parent's standing_pose would earn exp(-1 / 0.64) = 0.21)")
    check(float(r[3]) == 0.0 and abs(float(r[4]) - e1) < 1e-6, "paid at |cmd| <= 0.03 only: a 0.05 m/s command earns 0, the threshold itself still earns")
    q.requires_grad_(True)
    S.standing_pose_legs_bonus(env, std=0.15, asset_cfg=SimpleNamespace(name="robot", joint_ids=legs))[1].backward()
    g = q.grad[1]
    check(abs(float(g[0]) + 2 * 0.15 / 0.0225 * e1) < 1e-4 and float(g[4]) == 0.0,
          f"slope toward the default on the off joint {float(g[0]):.2f} per rad (= -2 e / std^2 x r), none on an arm joint")

    print("\nALL PASS" if not FAILS else f"\n{len(FAILS)} FAIL: {FAILS}")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
