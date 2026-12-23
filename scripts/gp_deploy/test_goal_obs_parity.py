"""Parity of the deploy-side goal observation (scripts/gp_deploy/goal_obs.py, numpy) with the training side (mdp/gp_core.py, torch) and
with Isaac's own ObservationManager (line gp, 2026-12-23). No simulator; the Isaac half reads a capture written by scripts/gp_export.py.

  1. goal_slots / goal_fine on random errors (far, near, exactly on the clip edges): numpy float32 vs gp_core float32 (bit for bit) and
     vs gp_core float64 (max |diff|)
  2. the stop-stepping box: random error walks through both edges, hysteresis state step by step, numpy vs gp_core.inside
  3. the frames: torso_pose (the pelvis pose + the waist -> the torso point) and goal_error vs gp_core (float64, max |diff|); the
     sensor route: a frame fixed on torso_link (the lidar, the camera) placed by forward kinematics, point_from_sensor recovers the point
  4. the held error: a refresh schedule like ObsModel's (every 5-10 env steps) gives the same held sequence; stale -> zeros
  5. --deploy <deploy.yaml>: GoalSpec.from_deploy reads exactly gp_core's design numbers (K, box, FINE, REACH / LEAVE, TORSO_POINT)
  6. --capture <capture.pt>: (a) numpy slots / fine of Isaac's e_obs == the command term's slots / fine, bit for bit; (b) the STACK'S
     TermHistory (MovementModule/main/policy_contract.py, read by its source at --arp-ref, nothing imported from the stack) fed those
     frames, reset wherever Isaac reset, == Isaac's policy observation columns of goal_slots / goal_fine, bit for bit
Usage: python scripts/gp_deploy/test_goal_obs_parity.py [--deploy D] [--capture C] [--arp REPO] [--arp-ref REF] [--impl goal_obs.py]
       (the isaacsim env's python: torch + numpy)   -> "ALL PASS"
"""
import argparse
import ast
import importlib.util
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
MDP = REPO / "source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/mdp"
ap = argparse.ArgumentParser()
ap.add_argument("--impl", default=str(HERE / "goal_obs.py"), help="the goal_obs.py under test (phase 2: the stack's copy)")
ap.add_argument("--deploy", default=None)
ap.add_argument("--capture", default=None)
ap.add_argument("--arp", default=str(REPO.parent / "Aspired_Robot_Project"))
ap.add_argument("--arp-ref", default="HEAD", help="git ref of the stack whose TermHistory is used (read by `git show`, never checked out)")
ap.add_argument("--n", type=int, default=200000)
args = ap.parse_args()
FAILS, REPORT = [], {}


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


C = load("gp_core_by_path", MDP / "gp_core.py")
G = load("goal_obs_under_test", args.impl)


def check(c, msg):
    print(("  ok  " if c else "  FAIL ") + msg, flush=True)
    if not c:
        FAILS.append(msg)


def spec_of_core() -> "G.GoalSpec":
    return G.GoalSpec(k=np.asarray([C.K_XY, C.K_XY, C.K_YAW], np.float32), lo=np.asarray(C.BOX_LO, np.float32),
                      hi=np.asarray(C.BOX_HI, np.float32), scale=np.asarray(C.FINE, np.float32), fine_on=True,
                      enter_xy=C.REACH_XY, enter_yaw=math.radians(C.REACH_YAW_DEG), leave_xy=C.LEAVE_XY,
                      leave_yaw=math.radians(C.LEAVE_YAW_DEG), point=np.asarray(C.TORSO_POINT, np.float64))


SP = spec_of_core()
rng = np.random.default_rng(20261223)


def random_errors(n):
    far = np.stack([rng.uniform(-4, 4, n), rng.uniform(-4, 4, n), rng.uniform(-math.pi, math.pi, n)], 1)
    near = np.stack([rng.uniform(-0.1, 0.1, n), rng.uniform(-0.1, 0.1, n), rng.uniform(-0.2, 0.2, n)], 1)
    edges = []                                                    # exactly on every clip edge of both terms, and just beside it
    for v in list(np.asarray(C.BOX_LO) / np.array([C.K_XY, C.K_XY, C.K_YAW])) + list(np.asarray(C.BOX_HI) / np.array([C.K_XY, C.K_XY, C.K_YAW])) \
            + list(np.asarray(C.FINE)) + list(-np.asarray(C.FINE)):
        for d in (-1e-7, 0.0, 1e-7):
            edges.append([v + d] * 3)
    return np.concatenate([far, near, np.asarray(edges)]).astype(np.float32)


print("1. goal_slots / goal_fine", flush=True)
E = random_errors(args.n // 2)
Et = torch.from_numpy(E)
s_np, f_np = G.slots(E, SP), G.fine(E, SP)
s_t32, f_t32 = C.slots_of(Et).numpy(), C.fine_of(Et).numpy()
s_t64, f_t64 = C.slots_of(Et.double()).numpy(), C.fine_of(Et.double()).numpy()
REPORT["slots_f32_bits_equal"] = bool(np.array_equal(s_np.view(np.uint32), s_t32.view(np.uint32)))
REPORT["fine_f32_bits_equal"] = bool(np.array_equal(f_np.view(np.uint32), f_t32.view(np.uint32)))
REPORT["slots_max_abs_vs_f64"] = float(np.abs(s_np.astype(np.float64) - s_t64).max())
REPORT["fine_max_abs_vs_f64"] = float(np.abs(f_np.astype(np.float64) - f_t64).max())
check(REPORT["slots_f32_bits_equal"], f"slots: numpy float32 == gp_core float32 bit for bit over {len(E)} errors (far, near, clip edges)")
check(REPORT["fine_f32_bits_equal"], f"fine:  numpy float32 == gp_core float32 bit for bit over {len(E)} errors")
check(REPORT["slots_max_abs_vs_f64"] < 1e-6 and REPORT["fine_max_abs_vs_f64"] < 1e-6,
      f"vs gp_core float64: max |diff| slots {REPORT['slots_max_abs_vs_f64']:.2e}, fine {REPORT['fine_max_abs_vs_f64']:.2e} (float32 rounding)")
w = np.array([[0.01, 0.0, 0.0], [0.0, 0.03, 0.0], [0.0, 0.0, math.radians(1.0)], [2.0, 0.03, 0.0]], np.float32)
check(np.allclose(G.fine(w, SP)[:3].diagonal(), [0.2, 0.6, 0.2], atol=1e-6) and np.allclose(G.slots(w, SP)[3], [0.5, 0.06, 0.0], atol=1e-7),
      f"worked: 1 cm / 3 cm / 1 deg -> fine 0.2 / 0.6 / 0.2; 2.0 m ahead + 3 cm left -> slots {G.slots(w, SP)[3].tolist()}")
off = G.GoalSpec(**{**SP.__dict__, "fine_on": False})
check(not G.fine(E[:100], off).any(), "fine view off (row gp1_nofine): zeros")

print("2. the stop-stepping box (hysteresis)", flush=True)
T, N = 600, 400
walk = np.cumsum(rng.normal(0, 1, (T, N, 3)) * np.array([0.004, 0.004, math.radians(0.4)]), axis=0)
walk += rng.uniform(-1, 1, (1, N, 3)) * np.array([0.06, 0.06, math.radians(5.0)])
box = (SP.enter_xy, SP.enter_yaw, SP.leave_xy, SP.leave_yaw)
prev_np, prev_t, same, flips = np.zeros(N, bool), torch.zeros(N, dtype=torch.bool), True, 0
for t in range(T):
    a = G.inside(walk[t], prev_np, SP)
    b = C.inside(torch.from_numpy(walk[t]), prev_t, box).numpy()
    same &= np.array_equal(a, b)
    flips += int((a != prev_np).sum())
    prev_np, prev_t = a, torch.from_numpy(b)
bx = G.Box(SP)
seq = [bx.update(e) for e in [(0.04, 0, 0), (0.029, 0, 0), (0.045, 0, 0), (0.051, 0, 0), (0.0, 0.0, math.radians(2.5)),
                              (0.0, 0.0, math.radians(1.9)), (0.0, 0.0, math.radians(3.9)), (0.0, 0.0, math.radians(4.1))]]
REPORT["box_steps"], REPORT["box_flips"] = T * N, flips
check(same, f"inside(): numpy == gp_core step by step, {T} x {N} random walks through both edges")
check(flips > 300, f"the walks really cross the edges: {flips} state changes")
check(seq == [False, True, True, False, False, True, True, False] and (bx.enters, bx.exits) == (2, 2),
      f"Box: 4 cm out, 2.9 cm in, 4.5 cm held, 5.1 cm out; 2.5 deg out, 1.9 deg in, 3.9 deg held, 4.1 deg out -> {seq}")

print("3. frames", flush=True)
n3 = 2000
rp = rng.uniform(-5, 5, (n3, 3)); rp[:, 2] = rng.uniform(0.9, 1.05, n3)
yaw = rng.uniform(-math.pi, math.pi, n3)
tilt = rng.normal(0, math.radians(3.0), (n3, 2))
qs = []
for i in range(n3):                                              # wxyz of Rz(yaw) Ry(pitch) Rx(roll)
    cy, sy, cp, sp_, cr, sr = (math.cos(yaw[i] / 2), math.sin(yaw[i] / 2), math.cos(tilt[i, 1] / 2), math.sin(tilt[i, 1] / 2),
                              math.cos(tilt[i, 0] / 2), math.sin(tilt[i, 0] / 2))
    qs.append([cr * cp * cy + sr * sp_ * sy, sr * cp * cy - cr * sp_ * sy, cr * sp_ * cy + sr * cp * sy, cr * cp * sy - sr * sp_ * cy])
qs = np.asarray(qs)
qt = rng.uniform(-0.6, 0.6, n3)
tp_np = np.stack([G.torso_pose(rp[i], qs[i], qt[i], SP.point) for i in range(n3)])
tp_t = C.torso_pose(torch.from_numpy(rp), torch.from_numpy(qs), torch.from_numpy(qt)).numpy()
REPORT["torso_pose_max_abs"] = float(np.abs(np.concatenate([tp_np[:, :2] - tp_t[:, :2], G.wrap(tp_np[:, 2:] - tp_t[:, 2:])], 1)).max())
check(REPORT["torso_pose_max_abs"] < 1e-9, f"torso_pose: numpy == gp_core (float64) over {n3} poses, max |diff| {REPORT['torso_pose_max_abs']:.1e}")
goal = np.stack([rng.uniform(-5, 5, n3), rng.uniform(-5, 5, n3), rng.uniform(-math.pi, math.pi, n3)], 1)
ge_np = np.stack([G.goal_error(tp_np[i, :2], tp_np[i, 2], goal[i]) for i in range(n3)])
ge_t = C.goal_error_b(torch.from_numpy(tp_t[:, :2]), torch.from_numpy(tp_t[:, 2]), torch.from_numpy(goal)).numpy()
REPORT["goal_error_max_abs"] = float(np.abs(ge_np - ge_t).max())
check(REPORT["goal_error_max_abs"] < 1e-9, f"goal_error: numpy == gp_core.goal_error_b (float64), max |diff| {REPORT['goal_error_max_abs']:.1e}")
worst = 0.0
for xyz in ((0.04874, 0.0, 0.67980), (0.11109, 0.01750, 0.68789), (0.0, 0.0, 0.0)):    # the lidar, the head camera, the torso_link origin
    for i in range(300):
        Rt = G._quat_wxyz_to_mat(qs[i]) @ G._rz(qt[i])               # torso_link in the world
        ps = rp[i] + Rt @ np.asarray(xyz)                            # where that sensor frame is
        ytor = math.atan2(Rt[1, 0], Rt[0, 0])
        # the torso's roll / pitch as the IMU on torso_link reads them (ZYX Euler of Rt)
        pitch, roll = -math.asin(max(-1.0, min(1.0, Rt[2, 0]))), math.atan2(Rt[2, 1], Rt[2, 2])
        got = G.point_from_sensor(ps[:2], ytor, roll, pitch, xyz, SP.point)
        worst = max(worst, float(np.abs(got[:2] - tp_np[i, :2]).max()), abs(float(G.wrap(got[2] - tp_np[i, 2]))))
REPORT["sensor_route_max_abs"] = worst
check(worst < 1e-9, f"point_from_sensor recovers the torso point from the lidar / the camera / the torso_link origin + IMU tilt: max |diff| {worst:.1e}")
up = G.point_from_sensor((0.0, 0.0), 0.0, 0.0, math.radians(2.0), (0.04874, 0.0, 0.67980), SP.point)
check(abs(up[0] - (-0.04874 - (0.67980 - 0.42333) * math.sin(math.radians(2.0)))) < 2e-4,
      f"worked: the lidar at the origin, 2 deg forward pitch -> the point at x {up[0] * 1000:.1f} mm (4.9 cm behind + 9 mm)")

print("4. the held error", flush=True)
dt, H = 0.02, G.HeldError(stale_s=0.5)
true = np.cumsum(rng.normal(0, 0.01, (400, 3)), 0).astype(np.float32)
per = 7                                                          # ObsModel: refreshed every per_k env steps, held between
held, ref, ok_hold = [], None, True
for k in range(400):
    if k % per == 0:
        H.update(k * dt, true[k], seq=k)
        ref = true[k]
    v = H.value(k * dt)
    ok_hold &= np.array_equal(v, ref)
check(ok_hold, "refresh every 7 env steps, held between: the policy reads the newest refresh at every step (ObsModel's hold)")
check(not H.update(0.0, true[0], seq=399 - 399 % per) and np.array_equal(H.value(399 * dt), H.e), "a repeat of the same fix (seq) is not a new value")
check(not H.value(399 * dt + 0.6).any() and not H.fresh(399 * dt + 0.6), "older than stale_s 0.5 s -> zeros (training's no-goal input)")

if args.deploy:
    print("5. deploy.yaml", flush=True)
    import yaml

    class _L(yaml.SafeLoader):                                   # the stack's loader (policy_contract._Loader): slice tags -> None
        pass
    _L.add_multi_constructor("tag:yaml.org,2002:python/object/apply:", lambda loader, suffix, node: None)
    _L.add_constructor("tag:yaml.org,2002:python/tuple", lambda loader, node: loader.construct_sequence(node))
    D = yaml.load(Path(args.deploy).read_text(), Loader=_L)
    S = G.GoalSpec.from_deploy(D)
    ok = (np.array_equal(S.k, SP.k) and np.array_equal(S.lo, SP.lo) and np.array_equal(S.hi, SP.hi) and np.array_equal(S.scale, SP.scale)
          and S.fine_on and S.enter_xy == SP.enter_xy and S.enter_yaw == SP.enter_yaw and S.leave_xy == SP.leave_xy
          and S.leave_yaw == SP.leave_yaw and np.array_equal(S.point, SP.point))
    check(ok, f"GoalSpec.from_deploy == gp_core's design numbers exactly: {S.describe()}")
    obs = D["observations"]
    names = list(obs)
    check(names[-2:] == ["goal_slots", "goal_fine"] and "velocity_commands" not in names
          and all(int(obs[n]["history_length"]) == 5 for n in ("goal_slots", "goal_fine")),
          f"observations end with goal_slots, goal_fine (history 5 each), no velocity_commands: {names}")
    check(int(D["obs_history"]["obs_dim"]) == 465 and int(D["obs_history"]["frame_dim"]) == 93,
          f"obs_history: obs_dim {D['obs_history']['obs_dim']}, frame_dim {D['obs_history']['frame_dim']} (465 / 93)")

if args.capture:
    print("6. Isaac's ObservationManager (capture) vs this builder + the stack's TermHistory", flush=True)
    cap = torch.load(args.capture, map_location="cpu", weights_only=False)
    src = subprocess.run(["git", "-C", args.arp, "show", f"{args.arp_ref}:MovementModule/main/policy_contract.py"],
                         capture_output=True, text=True, check=True).stdout
    cls = next(n for n in ast.parse(src).body if isinstance(n, ast.ClassDef) and n.name == "TermHistory")
    ns = {"np": np}
    exec(compile(ast.Module(body=[cls], type_ignores=[]), "policy_contract.TermHistory", "exec"), ns)
    TermHistory = ns["TermHistory"]
    cs = cap["cfg"]
    SPc = G.GoalSpec(k=np.asarray(cs["k"], np.float32), lo=np.asarray(cs["lo"], np.float32), hi=np.asarray(cs["hi"], np.float32),
                     scale=np.asarray(cs["fine"], np.float32), fine_on=bool(cs["fine_on"]), enter_xy=SP.enter_xy, enter_yaw=SP.enter_yaw,
                     leave_xy=SP.leave_xy, leave_yaw=SP.leave_yaw, point=SP.point)
    eo, sl, fi, ph = cap["e_obs"].numpy(), cap["slots"].numpy(), cap["fine"].numpy(), cap["phase"].numpy()
    act = (ph != 0)[..., None]                                   # gp_core.NONE = 0: no goal -> the term writes zeros
    s_np = np.where(act, G.slots(eo, SPc), np.float32(0.0)).astype(np.float32)
    f_np = np.where(act, G.fine(eo, SPc), np.float32(0.0)).astype(np.float32)
    REPORT["capture_slots_bits_equal"] = bool(np.array_equal(s_np.view(np.uint32), sl.view(np.uint32)))
    REPORT["capture_fine_bits_equal"] = bool(np.array_equal(f_np.view(np.uint32), fi.view(np.uint32)))
    check(REPORT["capture_slots_bits_equal"] and REPORT["capture_fine_bits_equal"],
          f"numpy slots / fine of Isaac's e_obs == the command term's, bit for bit ({sl.shape[0]} steps x {sl.shape[1]} envs; "
          f"max |diff| {float(np.abs(s_np - sl).max()):.1e} / {float(np.abs(f_np - fi).max()):.1e})")
    names, dims, hist = cap["names"], cap["dims"], cap["hist"]
    o, blocks = 0, {}                                            # dims = Isaac's flattened term widths (frame width x history)
    for n, d, h in zip(names, dims, hist):
        blocks[n] = (o, d // h, h)
        o += d
    check(o == cap["obs"].shape[-1], f"the term widths sum to the policy observation's {cap['obs'].shape[-1]} columns ({o})")
    obs, dones = cap["obs"].numpy(), cap["dones"].numpy()
    Tn, Nn = obs.shape[0], obs.shape[1]
    ok, worst, resets = True, 0.0, int(dones.sum())
    for n, frames in (("goal_slots", sl), ("goal_fine", fi)):
        a, d, h = blocks[n]
        for e in range(Nn):
            th = TermHistory(h, d)
            for t in range(Tn):
                if t == 0 or dones[t, e]:
                    th.reset()
                got = th.push(frames[t, e])
                want = obs[t, e, a:a + d * h]
                ok &= np.array_equal(got.view(np.uint32), want.view(np.uint32))
                worst = max(worst, float(np.abs(got - want).max()))
    REPORT["capture_stack_bits_equal"], REPORT["capture_stack_max_abs"] = bool(ok), worst
    check(ok, f"the stack's TermHistory ({args.arp_ref}) fed these frames == Isaac's policy observation columns of goal_slots / goal_fine, "
              f"bit for bit ({Tn} steps x {Nn} envs, {resets} resets inside; max |diff| {worst:.1e})")
    a, d, h = blocks["goal_slots"]
    check(a == 435 and blocks["goal_fine"][0] == 450 and d * h == 15, f"layout: goal_slots columns {a}..{a + 14}, goal_fine "
          f"{blocks['goal_fine'][0]}..{blocks['goal_fine'][0] + 14} (the parent's command columns 435..449, the fine view appended)")
    check(float(np.abs(sl).max()) > 0.1 and int((ph == 2).sum()) > 0, f"the capture walks real goals (|slot| up to {float(np.abs(sl).max()):.2f}, "
          f"goal phases {int((ph == 2).sum())} env-steps)")

print("REPORT " + " ".join(f"{k}={v}" for k, v in REPORT.items()), flush=True)
print("ALL PASS" if not FAILS else f"{len(FAILS)} FAIL", flush=True)
sys.exit(0 if not FAILS else 1)
