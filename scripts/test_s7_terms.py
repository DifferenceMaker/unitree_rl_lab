"""s7 term unit tests (no simulator): mdp/s7.py + robots/h1_2/s7_bands.py on synthetic states. The REAL files are loaded with stubbed
isaaclab imports. Checks:
  1. stop_place_reward: per touchdown exp(-e^2 / sigma^2) - c (the module's worked numbers), only on the step a foot lands, only at a zero
     command, the left foot against +0.16 and the right against -0.16 (order kept), a foot already standing pays nothing, NaN -> 0; the
     proof line prints the touchdown error distribution.
  2. vy_roll_penalty: roll from projected gravity (a body rolled right-side-down by +phi reads +phi), clip(|vy| / v_ref) x (1 - exp(-|roll| /
     sigma)) with the worked numbers, 0 at vy 0 or roll 0, bounded [0, 1], NaN -> 0, the laplace slope at roll 0 = s / sigma.
  3. feet_width_hold_nominal: exp(-(w - 0.32)^2 / std^2) at a zero command, 0 while walking.
  4. the pinned plant: coulomb_torque = Fs tanh(qd / va); CoulombDelayedPDActuator subtracts it AFTER the clip (on a stub delayed PD); the
     IMU mount: zero mount = identity, an upright body with pitch -0.018 reads g_x = -sin(0.018) (less forward pitch), a body pitched
     forward by 0.018 under that mount reads upright, the gyro is rotated the same way (M^T w).
  5. s7_bands: the centre = the parent's top rung (no ladder), narrowing held at once, widening = one rung from the narrowed table.
  6. stand_roll_penalty (2026-11-30): 1 - exp(-|roll| / sigma) at a zero command with the module's worked numbers (0.5 / 1 / 2.65 deg),
     symmetric in the sign, 0 while walking, the slew-ramp share 1 - |vy| / v_ref, NaN -> 0, slope 1 / sigma at roll 0; with vy_roll:
     the two scales sum to <= 1 on a command grid (= 1 at |cmd| < cmd_thr), so equal weights never price a step more than one full price;
     the proof line prints.
  7. the yaw lever (2026-11-30): the REAL lm7u.track_yaw_err_l1 and lm7i.track_ang_vel_z_exp_rel (their source cut out of the files)
     on synthetic states: the L1's worked numbers at the range ends (a 0.10 command ignored), never paying at a zero command, the kernel's
     value and slope at the same error (std 0.15 and the ladder's 0.0817), and the L1's slope under the exploration noise measured in
     the parent's rollouts (sd 0.21 rad/s): erf(e / (sd sqrt 2)) x |w|.
Usage: python -I scripts/test_s7_terms.py   (any python with torch)   -> "ALL PASS"
"""
import ast
import importlib.util
import io
import math
import sys
import types
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

import torch

REPO = Path(__file__).resolve().parents[1]
PKG = REPO / "source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion"
FAILS = []


def check(c, msg):
    print(("  ok  " if c else "  FAIL ") + msg)
    if not c:
        FAILS.append(msg)


def quat_apply_inverse(q, v):
    """wxyz: rotate v by the inverse of q (isaaclab.utils.math.quat_apply_inverse)"""
    w, xyz = q[:, :1], q[:, 1:]
    t = 2.0 * torch.cross(xyz, v, dim=-1)
    return v - w * t + torch.cross(xyz, t, dim=-1)


class _StubDelayedPD:
    """the IdealPD clip + no delay: computed = kp e + kd de + ff, applied = clip(computed, +-limit)"""
    def __init__(self, cfg, kp=100.0, kd=2.0, limit=50.0):
        self.cfg, self.stiffness, self.damping, self.limit = cfg, kp, kd, limit

    def compute(self, ca, joint_pos, joint_vel):
        self.computed_effort = self.stiffness * (ca.joint_positions - joint_pos) + self.damping * (ca.joint_velocities - joint_vel) + ca.joint_efforts
        self.applied_effort = self.computed_effort.clamp(-self.limit, self.limit)
        ca.joint_efforts, ca.joint_positions, ca.joint_velocities = self.applied_effort, None, None
        return ca


def load():
    m = {n: types.ModuleType(n) for n in ("isaaclab", "isaaclab.managers", "isaaclab.envs", "isaaclab.actuators", "isaaclab.utils", "isaaclab.utils.math")}
    m["isaaclab.managers"].SceneEntityCfg = lambda name, **kw: SimpleNamespace(name=name, **kw)
    m["isaaclab.actuators"].DelayedPDActuator = _StubDelayedPD
    m["isaaclab.actuators"].DelayedPDActuatorCfg = type("DelayedPDActuatorCfg", (), {})
    m["isaaclab.utils"].configclass = lambda cls: cls
    m["isaaclab.utils.math"].quat_apply_inverse = quat_apply_inverse
    sys.modules.update(m)
    mod = types.ModuleType("s7"); mod.__file__ = str(PKG / "mdp/s7.py")
    exec(compile((PKG / "mdp/s7.py").read_text(), mod.__file__, "exec"), mod.__dict__)
    spec = importlib.util.spec_from_file_location("s7_bands", PKG / "robots/h1_2/s7_bands.py")
    bands = importlib.util.module_from_spec(spec); spec.loader.exec_module(bands)
    return mod, bands


def load_fns(path, names):
    """the named top-level functions of a module file, cut out of its source and executed alone (the module's own imports are not
    loadable without Isaac); they see torch and a SceneEntityCfg stub"""
    tree = ast.parse(path.read_text())
    body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert {n.name for n in body} == set(names), f"{path.name}: {names} not all found"
    ns = {"torch": torch, "SceneEntityCfg": lambda name, **kw: SimpleNamespace(name=name, **kw)}
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), "exec"), ns)
    return [ns[n] for n in names]


def quat_x(a):
    return torch.tensor([math.cos(a / 2), math.sin(a / 2), 0.0, 0.0])


def make_env(feet_xy, contact_time, cmd, quat=None, g=None, w=None):
    """N envs, bodies [left foot, right foot]; root at the origin (identity quaternion unless given)"""
    n = feet_xy.shape[0]
    pos = torch.zeros(n, 2, 3); pos[..., :2] = feet_xy
    q = torch.tensor([1.0, 0.0, 0.0, 0.0]).repeat(n, 1) if quat is None else quat
    data = SimpleNamespace(body_pos_w=pos, root_pos_w=torch.zeros(n, 3), root_quat_w=q,
                           projected_gravity_b=g if g is not None else torch.tensor([[0.0, 0.0, -1.0]]).repeat(n, 1),
                           root_ang_vel_b=w if w is not None else torch.zeros(n, 3))
    sensor = SimpleNamespace(data=SimpleNamespace(current_contact_time=contact_time))
    cm = SimpleNamespace(get_command=lambda name: cmd)
    return SimpleNamespace(scene={"robot": SimpleNamespace(data=data)} | {}, num_envs=n, device="cpu", step_dt=0.02,
                           command_manager=cm, _sensors={"contact_forces": sensor})


def scene_with_sensors(env):
    class Scene(dict):
        sensors = env._sensors
    s = Scene(env.scene); env.scene = s
    return env


def main():
    S, B = load()
    SC = SimpleNamespace(name="contact_forces", body_ids=[0, 1]); AC = SimpleNamespace(name="robot", body_ids=[0, 1])
    sig, c = 0.04, 0.5
    print("1. stop_place_reward")
    k = lambda e: math.exp(-e * e / sig ** 2) - c
    check(abs(k(0.01) - 0.4394) < 1e-3 and abs(k(0.03) - 0.0698) < 1e-3 and abs(k(0.06) + 0.3946) < 1e-3
          and abs(sig * math.sqrt(math.log(1 / c)) - 0.0333) < 1e-3,
          f"the worked numbers: e 1 cm {k(0.01):+.3f}, 3 cm {k(0.03):+.3f}, 6 cm {k(0.06):+.3f}; break-even {100 * sig * math.sqrt(math.log(1 / c)):.1f} cm")
    # env 0: both feet land at the nominal stand, standing; env 1: left lands 3 cm out (y 0.19), right already standing (contact 0.5 s);
    # env 2: same as 0 but walking (cmd 0.3); env 3: left lands 6 cm forward, right lands at the nominal; env 4: NaN position
    feet = torch.tensor([[[0.01, 0.16], [0.01, -0.16]], [[0.01, 0.19], [0.01, -0.16]], [[0.01, 0.16], [0.01, -0.16]],
                         [[0.07, 0.16], [0.01, -0.16]], [[float("nan"), 0.16], [0.01, -0.16]]])
    ct = torch.tensor([[0.02, 0.02], [0.02, 0.5], [0.02, 0.02], [0.02, 0.02], [0.02, 0.02]])
    cmd = torch.zeros(5, 3); cmd[2, 0] = 0.3
    env = scene_with_sensors(make_env(feet, ct, cmd))
    r = S.stop_place_reward(env, SC, AC, sigma=sig, c=c)
    want = [2 * (1 - c), k(0.03), 0.0, k(0.06) + (1 - c), None]
    check(all(abs(float(r[i]) - want[i]) < 1e-5 for i in range(4)),
          f"per env {[round(float(x), 4) for x in r[:4]]} == {[round(x, 4) for x in want[:4]]} (both land / left 3 cm out, right standing / walking / left 6 cm fwd)")
    check(float(r[4]) == 0.0 or math.isfinite(float(r[4])), f"NaN position -> finite ({float(r[4])})")
    feet_sw = feet.flip(1)                                                 # the feet swapped: each now 32 cm from its own nominal
    r2 = S.stop_place_reward(scene_with_sensors(make_env(feet_sw[:1], ct[:1], cmd[:1])), SC, AC, sigma=sig, c=c)
    check(abs(float(r2[0]) - 2 * k(0.32)) < 1e-6, f"left / right kept apart: swapped feet pay 2 x {k(0.32):+.3f} = {float(r2[0]):+.3f}")
    env = scene_with_sensors(make_env(feet[:1].repeat(4, 1, 1), ct[:1].repeat(4, 1), torch.zeros(4, 3)))
    buf = io.StringIO()
    with redirect_stdout(buf):
        for _ in range(S.PROOF_EVERY):
            S.stop_place_reward(env, SC, AC, sigma=sig, c=c)
    out = buf.getvalue()
    check("[s7 stop_place]" in out and "touchdowns at a zero command" in out and "e median 0 mm" in out, f"proof line: {out.strip()[:150]}")

    print("2. vy_roll_penalty")
    phi = math.radians(2.0)
    g = quat_apply_inverse(quat_x(phi).unsqueeze(0), torch.tensor([[0.0, 0.0, -1.0]]))
    check(abs(float(S.pelvis_roll(g)[0]) - phi) < 1e-6, f"a body rolled by +2 deg about x (right side down) reads roll {math.degrees(float(S.pelvis_roll(g)[0])):+.3f} deg")
    sg, vr = 0.026, 0.3
    gs = torch.cat([g, g, g, torch.tensor([[0.0, 0.0, -1.0]]), g, torch.tensor([[float("nan"), 0.0, -1.0]])])
    cmdv = torch.tensor([[0.0, 0.3, 0.0], [0.0, -0.15, 0.0], [0.5, 0.0, 0.0], [0.0, 0.3, 0.0], [0.0, 0.6, 0.0], [0.0, 0.3, 0.0]])
    env = make_env(torch.zeros(6, 2, 2), torch.zeros(6, 2), cmdv, g=gs)
    p = S.vy_roll_penalty(env, SimpleNamespace(name="robot"), sigma=sg, v_ref=vr)
    base = 1 - math.exp(-phi / sg)
    check(abs(float(p[0]) - base) < 1e-5 and abs(float(p[0]) - 0.7388) < 1e-3 and abs(float(p[1]) - 0.5 * base) < 1e-5 and float(p[2]) == 0.0
          and float(p[3]) == 0.0 and abs(float(p[4]) - base) < 1e-5 and float(p[5]) == 0.0,
          f"vy 0.3 roll 2 deg {float(p[0]):.4f} (worked 0.74), vy -0.15 {float(p[1]):.4f}, vx only 0, roll 0 -> 0, vy 0.6 clipped {float(p[4]):.4f}, NaN -> 0")
    eps = 1e-4
    gsm = quat_apply_inverse(quat_x(eps).unsqueeze(0), torch.tensor([[0.0, 0.0, -1.0]]))
    ps = S.vy_roll_penalty(make_env(torch.zeros(1, 2, 2), torch.zeros(1, 2), cmdv[:1], g=gsm), SimpleNamespace(name="robot"), sigma=sg, v_ref=vr)
    check(abs(float(ps[0]) / eps - 1 / sg) / (1 / sg) < 0.01, f"laplace slope at roll 0 = 1 / sigma = {1 / sg:.1f} per rad (measured {float(ps[0]) / eps:.1f})")

    print("3. feet_width_hold_nominal")
    S._lateral_sep = lambda env, ac: torch.tensor([0.32, 0.29, 0.20, 0.32])
    env = make_env(torch.zeros(4, 2, 2), torch.zeros(4, 2), torch.tensor([[0.0, 0, 0], [0, 0, 0], [0, 0, 0], [0.4, 0, 0]]))
    h = S.feet_width_hold_nominal(env, AC, std=0.03, target=0.32)
    check(abs(float(h[0]) - 1.0) < 1e-6 and abs(float(h[1]) - math.exp(-1.0)) < 1e-5 and float(h[2]) < 1e-6 and float(h[3]) == 0.0,
          f"w 0.32 -> {float(h[0]):.3f}, 0.29 -> {float(h[1]):.3f} (e^-1), 0.20 -> {float(h[2]):.1e}, walking -> 0")

    print("4. the pinned plant")
    qd = torch.tensor([0.0, 0.1, 1.0, -2.0])
    ct_ = S.coulomb_torque(qd, 2.0, 0.1)
    check(float(ct_[0]) == 0.0 and abs(float(ct_[1]) - 2.0 * math.tanh(1.0)) < 1e-6 and abs(float(ct_[2]) - 2.0) < 1e-6 and abs(float(ct_[3]) + 2.0) < 1e-6,
          f"Coulomb 2 Nm: qd 0 / 0.1 / 1 / -2 -> {[round(float(x), 3) for x in ct_]} (76 % at va)")
    act = S.CoulombDelayedPDActuator(SimpleNamespace(coulomb_nm=2.0, coulomb_va=0.1))
    ca = SimpleNamespace(joint_positions=torch.tensor([1.0, 0.0]), joint_velocities=torch.zeros(2), joint_efforts=torch.zeros(2))
    out = act.compute(ca, torch.zeros(2), torch.tensor([1.0, 1.0]))
    check(abs(float(out.joint_efforts[0]) - (50.0 - 2.0)) < 1e-4 and abs(float(out.joint_efforts[1]) - (-2.0 - 2.0)) < 1e-4
          and torch.equal(out.joint_efforts, act.applied_effort),
          f"friction after the clip: a saturated joint 50 -> {float(out.joint_efforts[0]):.2f}, a free one -2 -> {float(out.joint_efforts[1]):.2f}")
    act0 = S.CoulombDelayedPDActuator(SimpleNamespace(coulomb_nm=0.0, coulomb_va=0.1))
    out0 = act0.compute(SimpleNamespace(joint_positions=torch.tensor([1.0, 0.0]), joint_velocities=torch.zeros(2), joint_efforts=torch.zeros(2)),
                        torch.zeros(2), torch.tensor([1.0, 1.0]))
    check(torch.allclose(out0.joint_efforts, torch.tensor([50.0, -2.0])), "Fs 0 = the delayed PD alone")
    up = torch.tensor([[0.0, 0.0, -1.0]])
    env = make_env(torch.zeros(1, 2, 2), torch.zeros(1, 2), torch.zeros(1, 3), g=up, w=torch.tensor([[0.1, 0.2, 0.3]]))
    gi = S.projected_gravity_imu_mount(env, 0.0, 0.0, SimpleNamespace(name="robot"))
    check(torch.allclose(gi, up), "zero mount = Isaac Lab's projected_gravity")
    gp = S.projected_gravity_imu_mount(env, 0.0, -0.018, SimpleNamespace(name="robot"))
    check(abs(float(gp[0, 0]) + math.sin(0.018)) < 1e-6, f"upright, mount pitch -0.018: reads g_x {float(gp[0, 0]):+.5f} = -sin(0.018) (less forward pitch than true)")
    th = 0.018                                                              # a body pitched forward by +0.018 about y: g_b = (sin th, 0, -cos th)
    env.scene["robot"].data.projected_gravity_b = torch.tensor([[math.sin(th), 0.0, -math.cos(th)]])
    gf = S.projected_gravity_imu_mount(env, 0.0, -0.018, SimpleNamespace(name="robot"))
    check(torch.allclose(gf, up, atol=1e-6), f"pitched forward 0.018 under the -0.018 mount reads upright {gf.tolist()}")
    wv = S.base_ang_vel_imu_mount(env, 0.0, -0.018, SimpleNamespace(name="robot"))
    MT = S.imu_mount_T(0.0, -0.018, "cpu")
    check(torch.allclose(wv[0], MT @ torch.tensor([0.1, 0.2, 0.3])), "the gyro reads M^T w")

    print("5. s7_bands")
    t, h, r = B.plan()
    check(t == B.PARENT_TABLE and h == B.PARENT_TABLE and r == () and not B.moves(t), "centre (no genes) = the parent's top rung, held, no ladder")
    t, h, r = B.plan(0.038, 0.020)
    check(t == B.PARENT_TABLE and r == (), "centre values 0.038 / 0.020 = the parent's table exactly")
    t, h, r = B.plan(0.030, 0.020)
    check(t[B.AP] == 0.030 and h == t and r == (), "ap 0.030: narrowing held at once, no ladder")
    t, h, r = B.plan(0.045, 0.010)
    check(h[B.AP] == 0.038 and h[".*_knee_joint"] == 0.010 and len(r) == 2 and r[0] == h and r[-1] == t and t[".*_ankle_roll_joint"] == 0.01918,
          f"ap 0.045 / floor 0.010: the rest narrowed at once {h['.*_knee_joint']}, then ONE rung to ap 0.045 (ankle roll {t['.*_ankle_roll_joint']})")

    print("6. stand_roll_penalty")
    sg, vr, thr = 0.026, 0.3, 0.03
    rolled = lambda deg: quat_apply_inverse(quat_x(math.radians(deg)).unsqueeze(0), torch.tensor([[0.0, 0.0, -1.0]]))
    pw = lambda deg: 1 - math.exp(-math.radians(abs(deg)) / sg)
    check(abs(pw(0.5) - 0.2851) < 1e-3 and abs(pw(1.0) - 0.4889) < 1e-3 and abs(pw(2.65) - 0.8312) < 1e-3,
          f"the worked numbers: 0.5 deg {pw(0.5):.4f}, 1 deg {pw(1.0):.4f}, 2.65 deg {pw(2.65):.4f} (sigma {math.degrees(sg):.2f} deg)")
    # env: 0 stand 2.65 deg | 1 stand -1 deg | 2 stand 0.5 deg | 3 walking vx 0.3 at 2.65 | 4 slew ramp vy 0.02 at 2.65 | 5 stand upright |
    #      6 NaN gravity | 7 a tiny heading turn wz 0.02 (|cmd| < thr) at 1 deg | 8 vy 0.3 at 2.65 (vy_roll's step)
    gs = torch.cat([rolled(2.65), rolled(-1.0), rolled(0.5), rolled(2.65), rolled(2.65), torch.tensor([[0.0, 0.0, -1.0]]),
                    torch.tensor([[float("nan"), float("nan"), -1.0]]), rolled(1.0), rolled(2.65)])
    cmds = torch.zeros(9, 3); cmds[3, 0] = 0.3; cmds[4, 1] = 0.02; cmds[7, 2] = 0.02; cmds[8, 1] = 0.3
    env = make_env(torch.zeros(9, 2, 2), torch.zeros(9, 2), cmds, g=gs)
    p = S.stand_roll_penalty(env, SimpleNamespace(name="robot"), sigma=sg, cmd_thr=thr, v_ref=vr)
    want = [pw(2.65), pw(1.0), pw(0.5), 0.0, pw(2.65) * (1 - 0.02 / vr), 0.0, 0.0, pw(1.0), 0.0]
    check(all(abs(float(p[i]) - want[i]) < 1e-5 for i in range(9)),
          f"per env {[round(float(x), 4) for x in p]} == {[round(x, 4) for x in want]} (stand 2.65 / -1 / 0.5 deg, walking 0, slew vy 0.02 "
          f"x {1 - 0.02 / vr:.3f}, upright 0, NaN 0, tiny turn full, vy 0.3 -> 0)")
    check(float(p.min()) >= 0.0 and float(p.max()) <= 1.0, "bounded [0, 1]")
    eps = 1e-4
    ps = S.stand_roll_penalty(make_env(torch.zeros(1, 2, 2), torch.zeros(1, 2), torch.zeros(1, 3), g=rolled(math.degrees(eps))),
                              SimpleNamespace(name="robot"), sigma=sg, cmd_thr=thr, v_ref=vr)
    check(abs(float(ps[0]) / eps - 1 / sg) / (1 / sg) < 0.01, f"laplace slope at roll 0 = 1 / sigma = {1 / sg:.1f} per rad (measured {float(ps[0]) / eps:.1f})")
    ax = torch.tensor([0.0, 0.005, 0.01, 0.02, 0.029, 0.05, 0.1, 0.3])
    grid = torch.cartesian_prod(torch.cat([-ax, ax]), torch.cat([-ax, ax]), torch.cat([-ax, ax]))
    gsum = S.stand_roll_scale(grid, thr, vr) + S.vy_roll_scale(grid[:, 1], vr)
    st = torch.linalg.norm(grid, dim=1) < thr
    check(float(gsum.max()) <= 1.0 + 1e-6 and torch.allclose(gsum[st], torch.ones(int(st.sum()))),
          f"stand + vy_roll scale <= 1 on {len(grid)} commands (max {float(gsum.max()):.4f}), = 1 on the {int(st.sum())} with |cmd| < {thr}")
    gs2 = rolled(2.65).repeat(len(grid), 1)
    env = make_env(torch.zeros(len(grid), 2, 2), torch.zeros(len(grid), 2), grid, g=gs2)
    both = S.stand_roll_penalty(env, SimpleNamespace(name="robot"), sigma=sg, cmd_thr=thr, v_ref=vr) + S.vy_roll_penalty(env, SimpleNamespace(name="robot"), sigma=sg, v_ref=vr)
    check(float(both.max()) <= pw(2.65) + 1e-6, f"equal weights, same sigma: stand_roll + vy_roll <= one full price {pw(2.65):.4f} at 2.65 deg (max {float(both.max()):.4f})")
    env = make_env(torch.zeros(4, 2, 2), torch.zeros(4, 2), torch.zeros(4, 3), g=rolled(1.0).repeat(4, 1))
    buf = io.StringIO()
    with redirect_stdout(buf):
        for _ in range(S.PROOF_EVERY):
            S.stand_roll_penalty(env, SimpleNamespace(name="robot"), sigma=sg, cmd_thr=thr, v_ref=vr)
    out = buf.getvalue()
    check("[s7 stand_roll]" in out and "zero command on 1.00" in out and "|roll| 1.00 deg" in out and "max(stand + vy_roll scale) 1.000" in out,
          f"proof line: {out.strip()[:200]}")

    print("7. the yaw lever: track_yaw_err_l1 and the angular kernel")
    (yaw_l1,) = load_fns(PKG / "mdp/lm7u.py", ["track_yaw_err_l1"])
    crs, kern = load_fns(PKG / "mdp/lm7i.py", ["cmd_relative_std", "track_ang_vel_z_exp_rel"])
    kern.__globals__["cmd_relative_std"] = crs

    def yenv(cmd_wz, wz):
        e = make_env(torch.zeros(len(wz), 2, 2), torch.zeros(len(wz), 2), torch.tensor([[0.0, 0.0, c] for c in cmd_wz]),
                     w=torch.tensor([[0.0, 0.0, x] for x in wz]))
        return e
    e = yaw_l1(yenv([0.10, 0.10, 0.0, 0.0, -0.10], [0.0, 0.10, 0.064, -0.064, 0.0]))
    check(torch.allclose(e, torch.tensor([0.10, 0.0, 0.064, 0.064, 0.10]), atol=1e-6),
          f"|wz_cmd - wz| {[round(float(x), 3) for x in e]} (0.10 ignored / tracked / the stand's wobble 0.064 / -0.064 / -0.10 ignored)")
    W = {"-7.5 (cheap end)": -7.5, "-15 (the parent)": -15.0, "-60 (dear end)": -60.0}
    check(all(abs(w * float(e[0]) - w * 0.1) < 1e-6 for w in W.values()) and all(w * float(e[2]) <= 0.0 for w in W.values()),
          "a 0.10 command ignored costs " + ", ".join(f"{k} {abs(w) * 0.1:.2f} /s" for k, w in W.items())
          + f"; at a zero command it only charges (the stand's 0.064 rad/s wobble: {-15 * 0.064:+.2f} /s at -15), never pays")
    env = yenv([0.10, 0.10, 0.10], [0.0, 0.08, 0.10])
    k15 = kern(env, std=0.15, cref=0.0857, fmin=0.25)
    k08 = kern(env, std=0.0817, cref=0.0857, fmin=0.25)
    check(abs(float(k15[0]) - math.exp(-0.01 / 0.0225)) < 1e-6 and abs(14 * (1 - float(k15[0])) - 5.02) < 0.01 and abs(14 * (1 - float(k08[0])) - 10.87) < 0.01,
          f"the kernel (w 14) on a 0.10 command ignored: k {float(k15[0]):.3f} -> costs {14 * (1 - float(k15[0])):.2f} /s at std 0.15, "
          f"{14 * (1 - float(k08[0])):.2f} /s at the ladder's 0.0817")
    h = 1e-4
    def slope(std, wz):
        a, b = (kern(yenv([0.10], [wz - h]), std=std, cref=0.0857, fmin=0.25), kern(yenv([0.10], [wz + h]), std=std, cref=0.0857, fmin=0.25))
        return 14 * float(b[0] - a[0]) / (2 * h)
    s_far, s_near, s_far08 = slope(0.15, 0.0), slope(0.15, 0.08), slope(0.0817, 0.0)
    check(abs(s_far - 79.8) < 0.5 and abs(s_near - 24.4) < 0.5 and abs(s_far08 - 93.8) < 0.5,
          f"its slope per rad/s at e 0.10: {s_far:.1f} (std 0.15), {s_far08:.1f} (0.0817); at e 0.02: {s_near:.1f} -- the L1's is |w| "
          f"(15 at the parent) at every e, the kernel's -> 0 as e -> 0")
    torch.manual_seed(0)
    sd, mu, n, hh = 0.21, 0.054, 1_000_000, 1e-3
    z = sd * torch.randn(n)

    def noisy(mean_wz):                                                    # the real term on n envs whose yaw rate = mean + the noise
        return yaw_l1(make_env(torch.zeros(1, 2, 2).expand(n, 2, 2), torch.zeros(1, 2).expand(n, 2), torch.tensor([[0.0, 0.0, 0.10]]).expand(n, 3),
                               w=torch.stack([torch.zeros(n), torch.zeros(n), mean_wz + z], dim=1))).double().mean()
    eff = float(noisy(0.10 - mu - hh) - noisy(0.10 - mu + hh)) / (2 * hh)
    check(abs(eff - math.erf(mu / (sd * math.sqrt(2)))) < 0.01 and abs(eff - 0.20) < 0.02,
          f"under the exploration noise (yaw rate sd {sd} rad/s, the parent's rollouts) the L1's slope at a {mu} rad/s mean error is "
          f"{eff:.3f} x |w| (erf {math.erf(mu / (sd * math.sqrt(2))):.3f}): {15 * eff:.1f} at -15, {60 * eff:.1f} at -60 per rad/s")
    print("ALL PASS" if not FAILS else f"FAILED: {len(FAILS)}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
