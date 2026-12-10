"""stick-friction unit tests (no simulator, 2026-12-07): mdp/stick.py, robots/h1_2/stick_ranges.py and robots/h1_2/stick_env_cfg.py,
the REAL files loaded with stubbed isaaclab imports. Checks:
  1. the friction law (mdp.stick.implicit_coulomb = the solver model of PhysX's joint friction) in a 1-DoF integrator at dt 0.005,
     explicit PD kp 40 / kd 2 held over the step, semi-implicit Euler (PhysX's): an error of 0.02 rad with Fs 1.2 Nm stays stuck
     (q and qd exactly unchanged for 3 s), 0.04 rad breaks loose and comes to rest within Fs / kp = 0.030 rad of the target, no velocity
     sign flip anywhere (approach and rest); the same over joint inertias 0.0102 (the ankle's armature alone) .. 2.0 kg m^2, with a
     constant gravity load (holds while |kp e + tau_g| <= Fs), at the knee's kp 300 / kd 4, and with static > dynamic. CONTRAST: s8's
     law (mdp/s8.py, tau_f = clip(Fs tanh(qd / 0.1), +-a |qd| / dt)) in the same integrator does NOT hold the 0.02 rad error.
  2. stick_ranges: the measured table (13 joints), the band x0.7-1.3 about each side's own value, scale 0 = no friction, the pair_mean
     centre = mirror-symmetric, out-of-range inputs refused; the fixed mode = exactly the given Nm on the given joint, 0 elsewhere.
  3. the event (mdp.stick.stick_friction) on a stub articulation with Isaac Lab's write_joint_friction_coefficient_to_sim semantics:
     the FIXED mode writes exactly the given Nm on the given joint and side (static = dynamic = value, viscous 0) and nothing else
     (the mirror joint, the arms, the other envs keep theirs); the band mode over 4096 envs stays inside each joint's range, left and right
     independent (|corr| < 0.05); static_ratio; refused on Isaac Sim 4.
  4. the gene (stick_env_cfg) on a stub cfg: adds events.stick_friction with the table, refuses s8's Coulomb law, a configured friction,
     an implicit leg actuator and a second call; study_s8_stick refuses dr_fric > 0.
Usage: python -I scripts/test_stick_friction.py   (any python with torch)   -> "ALL PASS"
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
FAILS = []
DT = 0.005


def check(c, msg):
    print(("  ok  " if c else "  FAIL ") + msg)
    if not c:
        FAILS.append(msg)


SIM_VERSION = [5]


def load():
    m = {n: types.ModuleType(n) for n in ("isaaclab", "isaaclab.managers", "isaaclab.utils", "isaaclab.utils.version")}
    m["isaaclab.managers"].SceneEntityCfg = lambda name, **kw: SimpleNamespace(name=name, **kw)
    m["isaaclab.managers"].EventTermCfg = lambda **kw: SimpleNamespace(**kw)
    m["isaaclab.utils.version"].get_isaac_sim_version = lambda: SimpleNamespace(major=SIM_VERSION[0])
    sys.modules.update(m)
    st = types.ModuleType("stick"); st.__file__ = str(PKG / "mdp/stick.py")
    exec(compile((PKG / "mdp/stick.py").read_text(), st.__file__, "exec"), st.__dict__)
    spec = importlib.util.spec_from_file_location("stick_ranges", PKG / "robots/h1_2/stick_ranges.py")
    R = importlib.util.module_from_spec(spec); spec.loader.exec_module(R)
    # the gene: its package imports (mdp.stick, the ranges, the s8 gene) as stub modules
    pk = {n: types.ModuleType(n) for n in ("unitree_rl_lab", "unitree_rl_lab.tasks", "unitree_rl_lab.tasks.locomotion",
                                           "unitree_rl_lab.tasks.locomotion.mdp", "gene_pkg")}
    pk["unitree_rl_lab.tasks.locomotion.mdp"].stick = st
    pk["gene_pkg"].__path__ = []
    pk["gene_pkg"].stick_ranges = R
    sys.modules.update(pk)
    sys.modules["gene_pkg.stick_ranges"] = R
    s8calls = []
    s8 = types.ModuleType("gene_pkg.s8_env_cfg"); s8.study_s8 = lambda cfg, **kw: s8calls.append(kw)
    sys.modules["gene_pkg.s8_env_cfg"] = s8
    spec = importlib.util.spec_from_file_location("gene_pkg.stick_env_cfg", PKG / "robots/h1_2/stick_env_cfg.py")
    G = importlib.util.module_from_spec(spec); G.__package__ = "gene_pkg"; spec.loader.exec_module(G)
    return st, R, G, s8calls


# ── 1. the law in a 1-DoF integrator ──────────────────────────────────────────────────────────────────────────────────────────────
def run_1dof(fric, u, m, kp=40.0, kd=2.0, tau_g=0.0, T=3.0, q0=0.0):
    """explicit PD on the state at the start of the step (Isaac Lab's IdealPD), friction from fric(qd, tau_net), semi-implicit Euler
    qd+ = qd + dt (tau_m + tau_g - tau_f) / m, q+ = q + dt qd+. -> (q, qd) histories as float64 tensors"""
    q, qd = torch.tensor(q0, dtype=torch.float64), torch.tensor(0.0, dtype=torch.float64)
    Q, V = [], []
    for _ in range(int(round(T / DT))):
        tau_m = kp * (u - q) - kd * qd
        tau_f = fric(qd, tau_m + tau_g, m)
        qd = qd + DT * (tau_m + tau_g - tau_f) / m
        q = q + DT * qd
        Q.append(float(q)); V.append(float(qd))
    return torch.tensor(Q, dtype=torch.float64), torch.tensor(V, dtype=torch.float64)


V_REST = 1e-9                                                     # rad/s: "at rest" (the solver model leaves ~1e-17 rounding)


def sign_flips(v, eps=V_REST):
    s = torch.sign(v[v.abs() > eps])
    return int((s[1:] != s[:-1]).sum())


def rest_time(v):
    """the time after which |qd| stays <= V_REST"""
    moving = (v.abs() > V_REST).nonzero()
    return 0.0 if len(moving) == 0 else (int(moving.max()) + 1) * DT


def test_law(st):
    print("1. the friction law (implicit_coulomb, the solver model) in a 1-DoF integrator, dt 0.005")
    law = lambda fs, fd=None: (lambda qd, tn, m: st.implicit_coulomb(qd, tn, m, DT, fs, fs if fd is None else fd))  # noqa: E731
    m_ank = 0.0102 + 0.0015                                       # the ankle's armature + a foot about the pitch axis
    q, v = run_1dof(law(1.2), 0.02, m_ank)
    check(float(q.abs().max()) == 0.0 and float(v.abs().max()) == 0.0,
          f"kp 40, Fs 1.2 Nm, error 0.02 rad (0.8 Nm): STUCK -- q and qd exactly 0 for 3 s (max |q| {float(q.abs().max()):.1e})")
    q, v = run_1dof(law(1.2), 0.04, m_ank)
    rest_err = 0.04 - float(q[-1])
    check(float(q.max()) > 0.005, f"error 0.04 rad (1.6 Nm): BREAKS LOOSE (moves {float(q.max()) * 1e3:.1f} mrad)")
    check(0.0 <= rest_err <= 1.2 / 40 * (1 + 1e-9) and float(v[-100:].abs().max()) <= V_REST,
          f"... comes to rest {rest_err * 1e3:.4f} mrad short of the target, within Fs / kp = 30.0 mrad (the overdamped ankle creeps onto "
          f"the band's edge: |kp e| -> Fs from above), |qd| <= {V_REST:g} over the last 0.5 s")
    check(sign_flips(v) == 0, f"... no velocity sign flip on the way or at rest ({sign_flips(v)} flips)")
    t_rest = rest_time(v)
    check(t_rest < 1.5, f"... at rest after {t_rest:.3f} s and stays there to 3 s")
    # every inertia from the armature alone to a hip with its leg; kp 40 and the knee's kp 300
    ok, worst, rev, t_max = True, 0.0, 0, 0.0
    for m in (0.0102, 0.02, 0.1, 0.5, 2.0):
        for kp, kd, fs, e_hold, e_break in ((40.0, 2.0, 1.2, 0.02, 0.04), (300.0, 4.0, 1.97, 0.005, 0.01)):
            qh, vh = run_1dof(law(fs), e_hold, m, kp, kd)
            qb, vb = run_1dof(law(fs), e_break, m, kp, kd, T=6.0)
            r = abs(e_break - float(qb[-1]))
            tr = rest_time(vb)
            after = vb[int(round(tr / DT)):]
            ok &= float(qh.abs().max()) == 0.0 and r <= fs / kp * (1 + 1e-9) and tr < 5.0 and (len(after) == 0 or float(after.abs().max()) <= V_REST)
            worst, rev, t_max = max(worst, r / (fs / kp)), max(rev, sign_flips(vb)), max(t_max, tr)
    check(ok and rev <= 1, f"m 0.0102 .. 2.0 kg m^2 x (kp 40 / kd 2, Fs 1.2) and (kp 300 / kd 4, Fs 1.97): hold below Fs, break above, "
                           f"at rest by {t_max:.2f} s inside the band (largest rest error {worst:.2f} x Fs / kp) and STAYING there (no "
                           f"flip at rest); {rev} reversal(s) on the way (allowed: an underdamped heavy joint overshooting with |kp e| > Fs)")
    # a constant gravity load: holds while |kp e + tau_g| <= Fs
    q, v = run_1dof(law(1.2), 0.02, m_ank, tau_g=0.35)            # 0.8 + 0.35 = 1.15 <= 1.2: stuck
    q2, v2 = run_1dof(law(1.2), 0.02, m_ank, tau_g=0.5)           # 0.8 + 0.5 = 1.3 > 1.2: moves, rests where the sum is 1.2
    e2 = 0.02 - float(q2[-1])
    check(float(q.abs().max()) == 0.0 and abs(40 * e2 + 0.5 - 1.2) < 1e-6 and sign_flips(v2) == 0,
          f"gravity 0.35 Nm + 0.8 Nm PD = 1.15: stuck; 0.5 + 0.8 = 1.3: slides until kp e + tau_g = {40 * e2 + 0.5:.3f} Nm (~ Fs 1.2)")
    # static > dynamic: breaks at the static level, slides at the dynamic one
    q, v = run_1dof(law(1.2, 0.9), 0.02, m_ank)
    q2, v2 = run_1dof(law(1.2, 0.9), 0.04, m_ank)
    check(float(q.abs().max()) == 0.0 and 0.04 - float(q2[-1]) <= 1.2 / 40 and sign_flips(v2) == 0,
          f"static 1.2 / dynamic 0.9: 0.02 rad held, 0.04 rad rests {(0.04 - float(q2[-1])) * 1e3:.1f} mrad short, no flip")
    # contrast: s8's law (mdp/s8.py) in the same integrator
    a = 0.0102
    s8law = lambda fs: (lambda qd, tn, m: torch.clamp(fs * torch.tanh(qd / 0.1), -a * qd.abs() / DT, a * qd.abs() / DT))  # noqa: E731
    q, v = run_1dof(s8law(1.2), 0.02, m_ank, T=3.0)
    q2, v2 = run_1dof(s8law(1.2), 0.02, m_ank, tau_g=0.5, T=3.0)
    check(abs(0.02 - float(q[-1])) < 1e-3, f"CONTRAST s8's tanh law, Fs 1.2, error 0.02 rad: does NOT hold -- creeps to "
                                           f"{(0.02 - float(q[-1])) * 1e3:.2f} mrad of the target (the robot holds 20 mrad)")
    check(abs(40 * (0.02 - float(q2[-1])) + 0.5) < 0.05, f"... and with 0.5 Nm gravity it settles where the PD alone balances it "
                                                         f"(error {(0.02 - float(q2[-1])) * 1e3:+.1f} mrad = -tau_g / kp): no friction at rest")


# ── 2. the ranges ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def test_ranges(R):
    print("2. stick_ranges")
    want = {"hip_yaw": (1.96, 2.51), "hip_pitch": (2.33, 1.56), "hip_roll": (1.55, 1.69), "knee": (1.97, 2.39),
            "ankle_pitch": (1.19, 1.33), "ankle_roll": (1.11, 0.99)}   # ankle roll: the 2026-12-10 re-measurement
    ok = len(R.MEASURED) == 13 and R.MEASURED["torso_joint"] == 3.16
    for j, (l, r) in want.items():
        ok &= R.MEASURED[f"left_{j}_joint"] == l and R.MEASURED[f"right_{j}_joint"] == r
    check(ok, "MEASURED = the gantry table of 2026-12-07, ankle roll of 2026-12-10 (12 leg joints left / right + the torso, Nm)")
    b = R.band_ranges()
    check(all(abs(b[j][0] - 0.7 * f) < 1e-6 and abs(b[j][1] - 1.3 * f) < 1e-6 for j, f in R.MEASURED.items()),
          f"band x0.7-1.3 about each side's own value (left ankle pitch {b['left_ankle_pitch_joint']}, right {b['right_ankle_pitch_joint']})")
    check(all(v == (0.0, 0.0) for v in R.band_ranges(0.0).values()), "scale 0 = (0, 0) on every joint = no friction")
    h = R.band_ranges(0.5)
    check(abs(h["torso_joint"][1] - 0.5 * 1.3 * 3.16) < 1e-6, f"scale 0.5 halves the band (torso {h['torso_joint']})")
    pm = R.band_ranges(1.0, (0.7, 1.3), "pair_mean")
    check(all(pm[j] == pm[R.mirror(j)] for j in pm) and abs(pm["left_hip_pitch_joint"][0] - 0.7 * (2.33 + 1.56) / 2) < 1e-6,
          f"pair_mean: left = right, about the L/R mean (hip pitch {pm['left_hip_pitch_joint']})")
    bad = 0
    for f in (lambda: R.band_ranges(1.5), lambda: R.band_ranges(1.0, (1.3, 0.7)), lambda: R.band_ranges(1.0, R.BAND, "x"),
              lambda: R.ranges("fixed", values={"left_elbow_pitch_joint": 1.0}), lambda: R.ranges("fixed", values={"torso_joint": -1.0}),
              lambda: R.ranges("other")):
        try:
            f()
        except AssertionError:
            bad += 1
    check(bad == 6, "refused: scale 1.5, a reversed band, an unknown centre, an arm joint / a negative value in fixed mode, an unknown mode")
    fx = R.ranges("fixed", values={"left_ankle_pitch_joint": 1.19})
    check(fx["left_ankle_pitch_joint"] == (1.19, 1.19) and fx["right_ankle_pitch_joint"] == (0.0, 0.0)
          and sum(v[1] for v in fx.values()) == 1.19, "fixed {left ankle pitch: 1.19} = (1.19, 1.19) there, 0 on the right ankle and the rest")


# ── 3. the event on a stub articulation ───────────────────────────────────────────────────────────────────────────────────────────
JOINTS = (["left_hip_yaw_joint", "right_hip_yaw_joint", "torso_joint", "left_hip_roll_joint", "right_hip_roll_joint",
           "left_shoulder_pitch_joint", "right_shoulder_pitch_joint", "left_hip_pitch_joint", "right_hip_pitch_joint",
           "left_knee_joint", "right_knee_joint", "left_ankle_pitch_joint", "right_ankle_pitch_joint", "left_ankle_roll_joint",
           "right_ankle_roll_joint", "left_elbow_pitch_joint", "right_elbow_pitch_joint"])


class StubArticulation:
    """find_joints + Isaac Lab's write_joint_friction_coefficient_to_sim (articulation.py, Isaac Sim >= 5 branch) on a (n, J, 3)
    'PhysX' tensor"""

    def __init__(self, n, arms=0.123):
        import re
        self._re = re
        self.joint_names, self.num_joints, self.device = list(JOINTS), len(JOINTS), "cpu"
        self.props = torch.zeros(n, self.num_joints, 3)
        for i, nm in enumerate(self.joint_names):
            if "shoulder" in nm or "elbow" in nm:
                self.props[:, i] = arms                          # something to keep
        self.root_physx_view = SimpleNamespace(get_dof_friction_properties=lambda: self.props.clone())
        self.writes = 0

    def find_joints(self, expr):
        ids = [i for i, n in enumerate(self.joint_names) if self._re.fullmatch(expr.strip("^$"), n)]
        return ids, [self.joint_names[i] for i in ids]

    def write_joint_friction_coefficient_to_sim(self, static, dynamic=None, viscous=None, joint_ids=None, env_ids=None):
        e = torch.as_tensor(env_ids).long().cpu()[:, None]
        j = torch.as_tensor(joint_ids).long()
        self.props[e, j, 0] = static.cpu()
        if dynamic is not None:
            self.props[e, j, 1] = dynamic.cpu()
        if viscous is not None:
            self.props[e, j, 2] = viscous.cpu()
        self.writes += 1


def test_event(st, R):
    print("3. the event (stick_friction) on a stub articulation")
    for side, val in (("left", 1.19), ("right", 1.33)):
        art = StubArticulation(8)
        env = SimpleNamespace(scene={"robot": art}, num_envs=8)
        before = art.props.clone()
        st.stick_friction(env, None, R.ranges("fixed", values={f"{side}_ankle_pitch_joint": val}))
        j = JOINTS.index(f"{side}_ankle_pitch_joint")
        jm = JOINTS.index(f"{'right' if side == 'left' else 'left'}_ankle_pitch_joint")
        other = [i for i in range(len(JOINTS)) if i != j]
        legs = [i for i, n in enumerate(JOINTS) if n in R.MEASURED and i != j]
        arms = [i for i, n in enumerate(JOINTS) if n not in R.MEASURED]
        exact = bool((art.props[:, j, 0] == torch.tensor(val)).all() and (art.props[:, j, 1] == torch.tensor(val)).all()
                     and (art.props[:, j, 2] == 0).all())
        check(exact and bool((art.props[:, legs] == 0).all()) and torch.equal(art.props[:, arms], before[:, arms])
              and float(art.props[:, jm].abs().max()) == 0.0,
              f"fixed {side} ankle pitch {val} Nm: static = dynamic = {float(art.props[0, j, 0]):.6g} (float32 of {val}) on that joint in all "
              f"8 envs, viscous 0; the other side 0, every other leg / torso joint 0, the arms untouched")
    # a subset of envs (what a reset does): only those change
    art = StubArticulation(8)
    env = SimpleNamespace(scene={"robot": art}, num_envs=8)
    st.stick_friction(env, torch.tensor([2, 5]), R.ranges("fixed", values={"torso_joint": 3.16}))
    jt = JOINTS.index("torso_joint")
    check(bool((art.props[[2, 5], jt, 1] == torch.tensor(3.16)).all()) and float(art.props[[0, 1, 3, 4, 6, 7], jt].abs().max()) == 0.0,
          "env_ids [2, 5]: the torso's 3.16 Nm lands on those two envs only")
    # band over 4096 envs
    n = 4096
    art = StubArticulation(n)
    env = SimpleNamespace(scene={"robot": art}, num_envs=n)
    torch.manual_seed(0)
    tab = R.band_ranges()
    st.stick_friction(env, None, tab, static_ratio=1.25)
    ok, worst = True, 0.0
    for nm, (lo, hi) in tab.items():
        i = JOINTS.index(nm)
        d = art.props[:, i, 1]
        ok &= float(d.min()) >= lo - 1e-6 and float(d.max()) <= hi + 1e-6 and abs(float(d.mean()) - (lo + hi) / 2) < 0.02 * hi
        ok &= bool(torch.allclose(art.props[:, i, 0], 1.25 * d, atol=1e-6))
    for j in ("hip_yaw", "hip_pitch", "hip_roll", "knee", "ankle_pitch", "ankle_roll"):
        a, b = art.props[:, JOINTS.index(f"left_{j}_joint"), 1], art.props[:, JOINTS.index(f"right_{j}_joint"), 1]
        worst = max(worst, abs(float(torch.corrcoef(torch.stack([a, b]))[0, 1])))
    check(ok, "band x0.7-1.3, 4096 envs: every joint inside its own (lo, hi), mean at the centre, static = 1.25 x dynamic")
    check(worst < 0.05, f"left and right drawn independently: largest |corr(L, R)| over the six pairs {worst:.3f}")
    # Isaac Sim 4: refused
    SIM_VERSION[0] = 4
    art = StubArticulation(2)
    try:
        st.stick_friction(SimpleNamespace(scene={"robot": art}, num_envs=2), None, tab)
        refused = False
    except AssertionError:
        refused = True
    SIM_VERSION[0] = 5
    check(refused and art.writes == 0, "Isaac Sim 4.x (friction = a unitless coefficient there): refused, nothing written")


# ── 4. the gene on a stub cfg ─────────────────────────────────────────────────────────────────────────────────────────────────────
def stub_cfg(**act_over):
    class IdealPD:
        is_implicit_model = False

    class Implicit:
        is_implicit_model = True

    acts = {}
    for g in ("hip_yaw", "hip_pitch_roll", "knee", "ankle_pitch", "ankle_roll", "torso", "shoulder_strong", "hands"):
        acts[g] = SimpleNamespace(class_type=IdealPD, friction=None, dynamic_friction=None, viscous_friction=None)
    for g, kw in act_over.items():
        for k, v in kw.items():
            setattr(acts[g], k, Implicit if v == "implicit" else v)
    return SimpleNamespace(scene=SimpleNamespace(robot=SimpleNamespace(actuators=acts)), events=SimpleNamespace())


def test_gene(G, R, s8calls):
    print("4. the gene (stick_env_cfg) on a stub cfg")
    cfg = stub_cfg()
    G.gene_stick_friction(cfg)
    ev = getattr(cfg.events, "stick_friction", None)
    check(ev is not None and ev.mode == "startup" and ev.params["static_ratio"] == 1.0
          and ev.params["fs_range_per_joint"] == {j: [lo, hi] for j, (lo, hi) in R.band_ranges().items()},
          "default: events.stick_friction at startup, the band x0.7-1.3 about each side's value, static = dynamic")
    cfg = stub_cfg()
    G.gene_stick_friction(cfg, mode="fixed", values={"right_knee_joint": 2.39}, event_mode="reset")
    t = cfg.events.stick_friction.params["fs_range_per_joint"]
    check(cfg.events.stick_friction.mode == "reset" and t["right_knee_joint"] == [2.39, 2.39] and t["left_knee_joint"] == [0.0, 0.0],
          "fixed {right knee: 2.39}: that joint 2.39 / 2.39, the left knee 0; reset mode")
    bad = 0
    for over in ({"knee": {"coulomb": True}}, {"ankle_roll": {"friction": 0.5}}, {"hip_yaw": {"class_type": "implicit"}}):
        try:
            G.gene_stick_friction(stub_cfg(**over))
        except AssertionError:
            bad += 1
    cfg = stub_cfg(); G.gene_stick_friction(cfg)
    try:
        G.gene_stick_friction(cfg)
    except AssertionError:
        bad += 1
    try:
        G.study_s8_stick(stub_cfg(), dr_fric=0.5)
    except AssertionError:
        bad += 1
    check(bad == 5 and not s8calls, "refused: s8's Coulomb on a group, a configured joint friction, an implicit leg actuator, a second "
                                    "call, study_s8_stick with dr_fric 0.5 (before the s8 gene ran)")
    cfg = stub_cfg()
    G.study_s8_stick(cfg, stick_scale=0.0, dr_gain=1.0)
    check(s8calls == [{"dr_gain": 1.0}] and getattr(cfg.events, "stick_friction", None) is None,
          "study_s8_stick(stick_scale 0) = study_s8 with the same keywords and no stick event")


def main():
    torch.set_default_dtype(torch.float32)
    st, R, G, s8calls = load()
    test_law(st)
    test_ranges(R)
    test_event(st, R)
    test_gene(G, R, s8calls)
    print("\nALL PASS" if not FAILS else f"\n{len(FAILS)} FAIL(S):\n  " + "\n  ".join(FAILS))
    return 0 if not FAILS else 1


if __name__ == "__main__":
    sys.exit(main())
