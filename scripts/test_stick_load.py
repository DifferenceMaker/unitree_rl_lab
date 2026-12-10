"""load-dependent joint friction, unit tests (no simulator, 2026-12-10): mdp/stick_load.py, robots/h1_2/stick_load_ranges.py and the
gene (stick_env_cfg.gene_stick_load, the stick_load* keywords of study_s8_stick / study_s8_adr), the REAL files imported through a stub
package (isaaclab, the s8 gene and mdp/adr.py stubbed). Checks:
  1. the law on plain tensors: Fs = Fs0 + mu |tau| and static = static0 + static_ratio mu |tau| (worked number); mu = 0 -> Fs0 and
     static0 BIT FOR BIT for any torque, NaN torque included; a NaN torque reads as 0.
  2. the gantry read in a 1-DoF integrator (stick.implicit_coulomb, dt 0.005, PD kp 200 / kd 2.5 as on the gantry, Fs from the PREVIOUS
     step's motor torque): a slow triangle +-0.06 rad at 0.05 rad/s under a constant gravity load L, read like joint_excite (moving
     samples, lstsq on [1, q - q_mean, direction]): tau_c = tau_0 + mu |load| for |L| above Fs; over three loads the fit gives back
     tau_0 and mu; the read load = |L| + mu tau_c (module doc of mdp/stick_load.py).
  3. the ranges: the four measured joints per side (tau_0, mu moving / all), the band x0.5 .. x1.5 about each side's own slope (ends exact,
     contains the "all" read on every joint), refusals; StickLoad.draw over 4096 envs inside every joint's band, L and R independent.
  4. the hook on a stub articulation (Isaac Lab's write_data_to_sim order: the load write, then the actuator model that sets
     applied_torque): exactly ONE set_dof_friction_properties per physics step, none at env.reset()'s write_data_to_sim, over every env;
     it uses the PREVIOUS physics step's applied torque (not this step's); 0 after a reset; only the table's static / dynamic columns
     differ from the base buffers (other joints and every viscous value = the base, bit for bit); a base change between steps (an ADR
     write) is used at the next step; the base buffers themselves never change; mu = 0 writes the base bit for bit; period "control"
     writes at the first physics step of each control step; installed once; refused on Isaac Sim 4.
  5. the gene on a stub cfg: its base = the stick event or the ADR's stick group (their static_ratio), refused with none / both / twice /
     an unknown period or read; study_s8_stick(stick_load=True) adds events.stick_load after events.stick_friction; study_s8_adr(...,
     stick_load=True) after events.adr (study_s8 never sees a stick_load keyword); a stick_load_* setting with stick_load=False refused;
     the three edit lines of scripts/stick/speed_load.py (sr1_stick_hist_adr's line through sr_env_cfg.study_s8_sr, + nothing /
     stick_load physics / control; read from its source, not run) build: no load event / the event with that period on the ADR base.
  6. DEFAULT OFF: the cfg the existing calls build (gene_stick_friction, study_s8_stick, study_s8_adr incl. the quantile rule and
     adr=False, and study_s8_sr with the speed script's recipe) dumped canonically (every attribute in order, every function by module
     + name) -> md5 = the pins taken with the tree of 2bcc0f5 (before this change): python3 scripts/test_stick_load.py --pins-only --pkg
     <that tree's tasks/locomotion>.
Usage: python -I scripts/test_stick_load.py   (any python with torch)   -> "ALL PASS"
"""
import argparse
import ast
import hashlib
import importlib
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import torch

REPO = Path(__file__).resolve().parents[1]
PKG = REPO / "source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion"
SPEED = REPO / "scripts/stick/speed_load.py"
FAILS = []
DT = 0.005
SIM_VERSION = [5]
# section 6: md5 of the canonical stub cfg per call, taken with the tree of 2bcc0f5 (before the load term), 2026-12-10
PINS = {
    "gene_stick_friction()": "600c3c105254bbb265768dbeff4e371c",
    "gene_stick_friction(fixed, reset, 1.2)": "ee787e4051ea4b317a5622a413141896",
    "study_s8_stick(dr_gain)": "d25712af44fb692d44b72b1fa28cd51b",
    "study_s8_stick(scale 0)": "e4981249c690dc5f7625f2365ef5c0fa",
    "study_s8_stick(pair_mean, reset)": "43457ba484f97bbd3a286989b7e1d3f6",
    "study_s8_adr(stick, side)": "8aac912e42e48b4484362147a1816fdd",
    "study_s8_adr(stick, side, quantile)": "17551255b8d101b972c119108f00b9fc",
    "study_s8_adr(adr=False)": "3e35653227b8f0b380ca9745b504442c",
    "study_s8_sr(sr1_stick_hist_adr line)": "6ff22f273d8c1c1da31ed79a9fbb1c4e",
}


def check(c, msg):
    print(("  ok  " if c else "  FAIL ") + msg)
    if not c:
        FAILS.append(msg)


def refused(fn, *a, **kw) -> bool:
    try:
        fn(*a, **kw)
    except AssertionError:
        return True
    return False


def load(pkg: Path):
    """the real modules under `pkg` through a stub package tree (module doc). -> (stick, stick_load or None, ranges or None, gene, adr gene)"""
    for k in [k for k in sys.modules if k.startswith(("unitree_rl_lab", "isaaclab"))]:
        del sys.modules[k]
    m = {n: types.ModuleType(n) for n in ("isaaclab", "isaaclab.managers", "isaaclab.utils", "isaaclab.utils.version", "isaaclab.actuators")}
    m["isaaclab.managers"].SceneEntityCfg = lambda name, **kw: SimpleNamespace(name=name, **kw)
    m["isaaclab.managers"].EventTermCfg = lambda **kw: SimpleNamespace(**kw)
    m["isaaclab.managers"].CurriculumTermCfg = lambda **kw: SimpleNamespace(**kw)
    m["isaaclab.utils.version"].get_isaac_sim_version = lambda: SimpleNamespace(major=SIM_VERSION[0])

    class IdealPDActuator:
        is_implicit_model = False
    m["isaaclab.actuators"].IdealPDActuator = IdealPDActuator
    sys.modules.update(m)
    names = ("unitree_rl_lab", "unitree_rl_lab.tasks", "unitree_rl_lab.tasks.locomotion", "unitree_rl_lab.tasks.locomotion.mdp",
             "unitree_rl_lab.tasks.locomotion.robots", "unitree_rl_lab.tasks.locomotion.robots.h1_2")
    pk = {n: types.ModuleType(n) for n in names}
    for n in names:
        pk[n].__path__ = []
    pk["unitree_rl_lab.tasks.locomotion.mdp"].__path__ = [str(pkg / "mdp")]
    pk["unitree_rl_lab.tasks.locomotion.robots.h1_2"].__path__ = [str(pkg / "robots/h1_2")]
    pk["unitree_rl_lab.tasks.locomotion"].mdp = pk["unitree_rl_lab.tasks.locomotion.mdp"]
    sys.modules.update(pk)
    adr = types.ModuleType("unitree_rl_lab.tasks.locomotion.mdp.adr")           # the ADR's env glue: only its functions' identity matters
    for fn in ("adr_reset", "adr_gate", "adr_count"):
        f = lambda *a, **k: None  # noqa: E731
        f.__name__ = f.__qualname__ = fn
        f.__module__ = adr.__name__
        setattr(adr, fn, f)
    s8 = types.ModuleType("unitree_rl_lab.tasks.locomotion.robots.h1_2.s8_env_cfg")

    def study_s8(cfg, **kw):
        cfg.s8_calls.append(dict(kw))
    s8.study_s8 = study_s8
    s8._plant_actuators = lambda cfg: {}                                          # adr_env_cfg._prepare_plant imports it (delay group only)
    hist = types.ModuleType("unitree_rl_lab.tasks.locomotion.robots.h1_2.s8_hist_env_cfg")    # sr_env_cfg's history gene
    hist.gene_obs_history = lambda cfg, history_length=5: setattr(cfg, "history", int(history_length))
    sys.modules.update({adr.__name__: adr, s8.__name__: s8, hist.__name__: hist})
    pk["unitree_rl_lab.tasks.locomotion.mdp"].adr = adr
    imp = importlib.import_module
    st = imp("unitree_rl_lab.tasks.locomotion.mdp.stick")
    has_load = (pkg / "mdp/stick_load.py").is_file()
    sl = imp("unitree_rl_lab.tasks.locomotion.mdp.stick_load") if has_load else None
    rl = imp("unitree_rl_lab.tasks.locomotion.robots.h1_2.stick_load_ranges") if has_load else None
    G = imp("unitree_rl_lab.tasks.locomotion.robots.h1_2.stick_env_cfg")
    GA = imp("unitree_rl_lab.tasks.locomotion.robots.h1_2.adr_env_cfg")
    return st, sl, rl, G, GA


# ── 1. the law ────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def test_law(SL):
    print("1. the law on plain tensors")
    s0, f0 = torch.tensor([2.325]), torch.tensor([1.86])
    st, dy = SL.load_friction(s0, f0, torch.tensor([-29.0]), torch.tensor([0.076]), 1.25)
    check(abs(float(dy) - (1.86 + 0.076 * 29.0)) < 1e-6 and abs(float(st) - (2.325 + 1.25 * 0.076 * 29.0)) < 1e-6,
          f"Fs0 1.86, mu 0.076, tau -29 Nm: dynamic 1.86 + 0.076 x 29 = {float(dy):.4f} Nm, static 2.325 + 1.25 x 2.204 = {float(st):.4f} Nm")
    g = torch.Generator().manual_seed(3)
    s0, f0 = torch.rand(512, 4, generator=g) * 3, torch.rand(512, 4, generator=g) * 3
    tau = torch.randn(512, 4, generator=g) * 50
    tau[0, 0], tau[1, 1], tau[2, 2] = float("nan"), float("inf"), -float("inf")
    st, dy = SL.load_friction(s0, f0, tau, torch.zeros(512, 4), 1.25)
    check(torch.equal(st, s0) and torch.equal(dy, f0), "mu = 0: static0 and Fs0 back BIT FOR BIT (512 x 4 random torques up to +-150 Nm, "
                                                       "a NaN and +-inf among them)")
    st, dy = SL.load_friction(s0[:1], f0[:1], torch.full((1, 4), float("nan")), torch.full((1, 4), 0.07), 1.0)
    check(torch.equal(dy, f0[:1]) and torch.equal(st, s0[:1]), "a NaN torque reads as 0: Fs = Fs0")


# ── 2. the gantry read in a 1-DoF integrator ──────────────────────────────────────────────────────────────────────────────────────
def gantry_run(ST, SL, tau0, mu, L, m=1.0, kp=200.0, kd=2.5, A=0.06, v=0.05, periods=3, hold=2.0, ratio=1.0):
    """slow triangle about 0 under a constant gravity torque -L, Fs from the previous step's motor torque -> (t, u, q, qd, tau_m) float64"""
    f64 = torch.float64
    half = 2 * A / v                                        # s per leg of the triangle (0 -> +A first: a quarter leg)
    n = int(round((hold + periods * 2 * half) / DT))
    t = torch.arange(n, dtype=f64) * DT
    s = (t - hold).clamp(min=0.0) * v                       # path length travelled by the target
    ph = (s + A) % (4 * A)                                  # 0 .. 4A: -A -> +A (up) then +A -> -A (down), starting at 0 going up
    u = torch.where(ph < 2 * A, ph - A, 3 * A - ph)
    q = torch.tensor(-L / kp, dtype=f64)                    # the PD balances the load at rest
    qd = torch.tensor(0.0, dtype=f64)
    tau_prev = torch.tensor(0.0, dtype=f64)
    Q, V, T = [], [], []
    tau0_t, mu_t = torch.tensor(tau0, dtype=f64), torch.tensor(mu, dtype=f64)
    for k in range(n):
        tau_m = kp * (u[k] - q) - kd * qd                   # this step's applied torque (explicit PD on the state at the step's start)
        fst, fdy = SL.load_friction(ratio * tau0_t, tau0_t, tau_prev, mu_t, ratio)
        f = ST.implicit_coulomb(qd, tau_m - L, m, DT, fst, fdy)
        qd = qd + DT * (tau_m - L - f) / m
        q = q + DT * qd
        tau_prev = tau_m
        Q.append(float(q)); V.append(float(qd)); T.append(float(tau_m))
    return t, u, torch.tensor(Q, dtype=f64), torch.tensor(V, dtype=f64), torch.tensor(T, dtype=f64)


def gantry_read(t, u, q, qd, tau, v=0.05, hold=2.0):
    """joint_excite.analyse_triangle's 'moving' read: direction = the command's, 0.4 s after each reversal dropped, samples whose 0.1 s
    mean speed is above half the command speed the commanded way; lstsq tau = a + b (q - q_mean) + tau_c direction -> (tau_c, load)"""
    du = torch.diff(u, prepend=u[:1])
    direction = torch.sign(du)
    keep = (t > hold + 0.01) & (direction != 0)
    rev = torch.nonzero(torch.diff(direction) * (direction[1:] != 0) * (direction[:-1] != 0) != 0).flatten() + 1
    for i in rev.tolist():
        keep &= ~((t >= t[i]) & (t < t[i] + 0.4))
    w = int(round(0.1 / DT))
    dqs = torch.nn.functional.conv1d(qd.view(1, 1, -1), torch.ones(1, 1, w, dtype=qd.dtype) / w, padding=w // 2).flatten()[:len(qd)]
    mov = keep & (dqs * direction > 0.5 * v)
    A_ = torch.stack([torch.ones(int(mov.sum()), dtype=q.dtype), q[mov] - q[mov].mean(), direction[mov]], dim=1)
    c = torch.linalg.lstsq(A_, tau[mov].unsqueeze(1)).solution.flatten()
    return float(c[2]), float(c[0]), float(mov.float().mean())


def gantry_three(ST, SL, tau0, mu, loads, sign, m, v=0.05):
    """three runs -> (rows [(|read load|, tau_c, quasi-static theory, moving share)], worst |tau_c - (tau_0 + mu |load|)|, fit (tau_0, mu))"""
    rows, worst = [], 0.0
    for L in loads:
        tc, load, share = gantry_read(*gantry_run(ST, SL, tau0, mu, sign * L, m=m, v=v), v=v)
        worst = max(worst, abs(tc - (tau0 + mu * abs(load))))
        rows.append((abs(load), tc, (tau0 + mu * L) / (1 - mu * mu), share))
    Lr = torch.tensor([r[0] for r in rows], dtype=torch.float64)
    fr = torch.tensor([r[1] for r in rows], dtype=torch.float64)
    fit = torch.linalg.lstsq(torch.stack([torch.ones(len(rows), dtype=torch.float64), Lr], 1), fr.unsqueeze(1)).solution.flatten()
    return rows, worst, (float(fit[0]), float(fit[1]))


def test_gantry(ST, SL, RL):
    print("2. the gantry read in a 1-DoF integrator (implicit_coulomb, Fs = tau_0 + mu |tau_m of the previous step|, kp 200 / kd 2.5)")
    cases = (("left_hip_pitch_joint", (4.1, 16.9, 29.3), 1.0), ("right_hip_roll_joint", (7.0, 13.0, 20.0), -1.0))
    for joint, loads, sign in cases:                         # quasi-static: a light joint (0.1 kg m^2), the identity itself
        tau0, mu = RL.TAU0[joint], RL.MU["moving"][joint]
        rows, worst, fit = gantry_three(ST, SL, tau0, mu, loads, sign, m=0.1)
        check(worst < 0.005 and abs(fit[0] - tau0) < 0.005 and abs(fit[1] - mu) < 0.0005
              and all(abs(r[0] - (L + mu * r[1])) < 0.002 for L, r in zip(loads, rows)),
              f"{joint.replace('_joint', '')} (tau_0 {tau0}, mu {mu}, load sign {sign:+.0f}), quasi-static (0.1 kg m^2, 0.05 rad/s): "
              + ", ".join(f"|L| {L:g} -> load {r[0]:.3f} tau_c {r[1]:.4f} (theory (tau_0 + mu |L|) / (1 - mu^2) = {r[2]:.4f})" for L, r in zip(loads, rows))
              + f"; |tau_c - (tau_0 + mu |load|)| <= {worst:.1e} Nm; the fit over the three gives back tau_c = {fit[0]:.4f} + {fit[1]:.5f} |load|; "
              "the read load = |L| + mu tau_c")
    rows, worst, fit = gantry_three(ST, SL, 1.86, 0.076, (4.1, 16.9, 29.3), 1.0, m=1.2)
    rows2, worst2, _ = gantry_three(ST, SL, 1.86, 0.076, (4.1, 16.9, 29.3), 1.0, m=1.2, v=0.02)
    check(worst < 0.05 and worst2 < 0.3 * worst and abs(fit[1] - 0.076) < 0.002,
          f"left hip pitch with its raised leg (1.2 kg m^2, underdamped at kd 2.5): the read tau_c sits above the line by up to {worst:.3f} Nm "
          f"(the read's own inertial term, the same on the robot; {worst2:.3f} Nm at 0.02 rad/s), fit {fit[0]:.3f} + {fit[1]:.4f} |load|")


# ── 3. the ranges ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def test_ranges(RL, SL):
    print("3. stick_load_ranges and the draw")
    want = {"left_hip_pitch_joint": (1.86, 0.076, 0.042), "right_hip_pitch_joint": (1.64, 0.081, 0.064),
            "left_hip_roll_joint": (1.52, 0.071, 0.065), "right_hip_roll_joint": (1.80, 0.057, 0.039)}
    check(set(RL.TAU0) == set(want) == set(RL.MU["moving"]) == set(RL.MU["all"]) == set(RL.JOINTS)
          and all(RL.TAU0[j] == a and RL.MU["moving"][j] == b and RL.MU["all"][j] == c for j, (a, b, c) in want.items()),
          "the table = the gantry fit of 2026-12-10 per side: tau_0 / mu moving / mu all (L hip pitch 1.86 / 0.076 / 0.042 .. R hip roll "
          "1.80 / 0.057 / 0.039); no knee / ankle / hip yaw / torso (not measured under load)")
    b = RL.band_ranges()
    check(RL.BAND == (0.5, 1.5) and all(b[j] == (round(0.5 * v[1], 6), round(1.5 * v[1], 6)) for j, v in want.items()),
          f"default band x0.5 .. x1.5 about each side's own moving slope: " + RL.describe(b))
    check(all(b[j][0] <= v[2] <= b[j][1] for j, v in want.items()),
          "the band contains the 'all samples' read on every joint: " + ", ".join(f"{j.replace('_joint', '')} {v[2]} in {b[j]}" for j, v in want.items()))
    check(b["left_hip_pitch_joint"] != b["right_hip_pitch_joint"] and not hasattr(RL, "CENTRES"),
          "per side: left and right on their own values, no L/R-mean centre exists")
    check(refused(RL.band_ranges, (1.5, 0.5)) and refused(RL.band_ranges, (-0.1, 1.0)) and refused(RL.band_ranges, RL.BAND, "mean")
          and refused(RL.fixed_values, {"left_knee_joint": 0.05}) and refused(RL.fixed_values, {"left_hip_roll_joint": -0.01}),
          "refused: a reversed band, a negative end, an unknown read, a slope for an unmeasured joint, a negative slope")
    n = 4096
    art = StubArt(n)
    names = list(b)
    jids = [JOINTS.index(j) for j in names]
    s = SL.StickLoad(art, jids, torch.tensor([b[j][0] for j in names]), torch.tensor([b[j][1] for j in names]))
    torch.manual_seed(0)
    s.draw(torch.arange(n))
    ok = all(float(s.mu[:, i].min()) >= b[j][0] - 1e-7 and float(s.mu[:, i].max()) <= b[j][1] + 1e-7
             and abs(float(s.mu[:, i].mean()) - 0.5 * sum(b[j])) < 0.02 * b[j][1] for i, j in enumerate(names))
    corr = max(abs(float(torch.corrcoef(torch.stack([s.mu[:, names.index("left_" + p)], s.mu[:, names.index("right_" + p)]]))[0, 1]))
               for p in ("hip_pitch_joint", "hip_roll_joint"))
    check(ok and corr < 0.05, f"StickLoad.draw over {n} envs: every joint inside its own band, mean at the centre; |corr(L, R)| {corr:.3f}")


# ── 4. the hook on a stub articulation ────────────────────────────────────────────────────────────────────────────────────────────
JOINTS = (["left_hip_yaw_joint", "right_hip_yaw_joint", "torso_joint", "left_hip_roll_joint", "right_hip_roll_joint",
           "left_shoulder_pitch_joint", "right_shoulder_pitch_joint", "left_hip_pitch_joint", "right_hip_pitch_joint",
           "left_knee_joint", "right_knee_joint", "left_ankle_pitch_joint", "right_ankle_pitch_joint", "left_ankle_roll_joint",
           "right_ankle_roll_joint", "left_elbow_pitch_joint", "right_elbow_pitch_joint"])


class StubArt:
    """an articulation as the load term sees it: data (applied_torque, the three friction buffers), a 'PhysX' (n, J, 3) tensor behind
    root_physx_view's get / set, find_joints, and write_data_to_sim = the actuator model (a new applied torque every call, in place)"""

    def __init__(self, n, ratio=1.25, seed=0):
        import re
        self._re = re
        J = len(JOINTS)
        self.joint_names, self.num_joints, self.device = list(JOINTS), J, "cpu"
        g = torch.Generator().manual_seed(seed)
        dyn = torch.zeros(n, J)
        legs = [i for i, nm in enumerate(JOINTS) if "shoulder" not in nm and "elbow" not in nm]
        dyn[:, legs] = 1.0 + 2.0 * torch.rand(n, len(legs), generator=g)      # a stick / ADR draw
        arms = [i for i, nm in enumerate(JOINTS) if i not in legs]
        dyn[:, arms] = 0.123
        visc = torch.zeros(n, J)
        visc[:, legs] = 0.1032                                                   # the ADR's leg viscous column
        self.data = SimpleNamespace(applied_torque=torch.zeros(n, J), joint_dynamic_friction_coeff=dyn, joint_friction_coeff=ratio * dyn,
                                    joint_viscous_friction_coeff=visc)
        self.physx = torch.stack([self.data.joint_friction_coeff, dyn, visc], dim=-1).clone()
        self.sets, self.log = [], []
        self.gen = torch.Generator().manual_seed(seed + 1)
        self.root_physx_view = SimpleNamespace(set_dof_friction_properties=self._set, get_dof_friction_properties=lambda: self.physx.clone())

    def _set(self, data, indices):
        assert data.dtype == torch.float32 and data.shape == self.physx.shape and data.device.type == "cpu"
        self.sets.append((data.clone(), indices.clone()))
        self.log.append("set")
        self.physx[indices.long()] = data[indices.long()]

    def find_joints(self, expr):
        ids = [i for i, n in enumerate(self.joint_names) if self._re.fullmatch(expr.strip("^$"), n)]
        return ids, [self.joint_names[i] for i in ids]

    def write_data_to_sim(self):
        self.log.append("actuator")
        self.data.applied_torque.copy_(torch.randn(self.data.applied_torque.shape, generator=self.gen) * 40.0)


def env_of(art, n, decimation=4):
    return SimpleNamespace(scene={"robot": art}, num_envs=n, device="cpu", _sim_step_counter=0, cfg=SimpleNamespace(decimation=decimation))


def physics_step(env):
    """the decimation loop's part that matters: the counter, then scene.write_data_to_sim (sim.step / scene.update do nothing here)"""
    env._sim_step_counter += 1
    env.scene["robot"].write_data_to_sim()


def test_hook(SL, RL):
    print("4. the hook on a stub articulation")
    n, ratio = 6, 1.25
    art = StubArt(n, ratio)
    env = env_of(art, n)
    table = RL.band_ranges()
    names = list(table)
    jt = [JOINTS.index(j) for j in names]
    other = [i for i in range(len(JOINTS)) if i not in jt]
    base = {k: getattr(art.data, k).clone() for k in ("joint_friction_coeff", "joint_dynamic_friction_coeff", "joint_viscous_friction_coeff")}
    orig = art.write_data_to_sim
    torch.manual_seed(1)
    SL.stick_load(env, None, {j: list(v) for j, v in table.items()}, static_ratio=ratio)
    s = SL.find_stick_load(art)
    check(s is not None and getattr(art.write_data_to_sim, "__wrapped__", None) == orig and env._stick_load is s and bool(s.fresh.all())
          and all(float(s.mu[:, i].min()) >= table[j][0] - 1e-7 and float(s.mu[:, i].max()) <= table[j][1] + 1e-7 for i, j in enumerate(names)),
          "first call: the state on the articulation, write_data_to_sim wrapped (the original kept), mu inside each joint's band, every env "
          "fresh")
    art.write_data_to_sim()                                          # env.reset()'s write_data_to_sim: no physics step behind it
    check(art.log == ["actuator"] and not art.sets, "env.reset()'s write_data_to_sim (the counter did not move): no friction write")

    def expect(prev_tau, fresh_rows=()):
        """the (n, J, 3) tensor the step must write: base everywhere, table columns Fs0 + mu |prev| (0 torque on fresh rows)"""
        d = art.data
        tau = prev_tau[:, jt].clone()
        tau[list(fresh_rows)] = 0.0
        add = s.mu * tau.abs()
        e = torch.stack([d.joint_friction_coeff, d.joint_dynamic_friction_coeff, d.joint_viscous_friction_coeff], dim=-1).clone()
        e[:, jt, 0] = d.joint_friction_coeff[:, jt] + ratio * add
        e[:, jt, 1] = d.joint_dynamic_friction_coeff[:, jt] + add
        return e

    ok_seq, ok_prev, ok_cols, not_current, ok_idx = True, True, True, True, True
    for k in range(5):
        prev = art.data.applied_torque.clone()
        exp = expect(prev, fresh_rows=range(n) if k == 0 else ())
        art.log.clear()
        n_sets = len(art.sets)
        physics_step(env)
        data, idx = art.sets[-1]
        ok_seq &= art.log == ["set", "actuator"] and len(art.sets) == n_sets + 1
        ok_prev &= torch.equal(data, exp)
        ok_idx &= torch.equal(idx, torch.arange(n, dtype=torch.int32))
        b3 = torch.stack([base["joint_friction_coeff"], base["joint_dynamic_friction_coeff"], base["joint_viscous_friction_coeff"]], -1)
        ok_cols &= torch.equal(data[:, other], b3[:, other]) and torch.equal(data[:, jt, 2], b3[:, jt, 2])
        if k > 0:
            cur = expect(art.data.applied_torque)                    # the torque the actuator set IN this step
            not_current &= not torch.allclose(data, cur)
        if k == 0:
            first_is_base = torch.equal(data, b3)
    check(ok_seq, "every physics step: ONE set_dof_friction_properties, BEFORE the actuator model (5 of 5 steps)")
    check(first_is_base, "the first step after the (initial) reset: tau_m = 0 -> PhysX = the base exactly")
    check(ok_prev and not_current, "steps 2-5: Fs = Fs0 + mu |applied torque of the PREVIOUS physics step| and static = static0 + 1.25 mu |tau| "
                                   "on the table's joints, bit for bit (not the torque the actuator sets in the same step)")
    check(ok_cols and ok_idx, "every other joint's static / dynamic / viscous and the table joints' viscous = the base buffers bit for bit; "
                              "indices = every env (int32, CPU), the tensor float32 on the CPU, full (n, J, 3)")
    check(all(torch.equal(getattr(art.data, k), v) for k, v in base.items()), "the base buffers (asset.data) are never written by the hook")
    # a base change between steps (what mdp/adr.py write_group does at a reset): used at the next step
    e2 = [1, 4]
    j0 = JOINTS.index("left_hip_pitch_joint")
    art.data.joint_dynamic_friction_coeff[e2, j0] = 2.5
    art.data.joint_friction_coeff[e2, j0] = ratio * 2.5
    prev = art.data.applied_torque.clone()
    physics_step(env)
    got = art.sets[-1][0]
    mu0 = s.mu[e2, names.index("left_hip_pitch_joint")]
    check(torch.equal(got, expect(prev)) and torch.equal(got[e2, j0, 1], 2.5 + mu0 * prev[e2, j0].abs()),
          f"a base written between steps (envs {e2} left hip pitch -> 2.5 Nm, an ADR redraw) is the next step's Fs0: "
          f"{[round(float(x), 4) for x in got[e2, j0, 1]]} = 2.5 + mu |tau|")
    # a reset of envs 2 and 5: their mu redrawn, the next step uses tau_m = 0 there
    mu_before = s.mu.clone()
    SL.stick_load(env, torch.tensor([2, 5]), {j: list(v) for j, v in table.items()}, static_ratio=ratio)
    kept = [0, 1, 3, 4]
    check(torch.equal(s.mu[kept], mu_before[kept]) and not torch.equal(s.mu[[2, 5]], mu_before[[2, 5]])
          and getattr(art.write_data_to_sim, "__wrapped__", None) == orig,
          "a reset of envs [2, 5]: their mu redrawn, the others' kept bit for bit; the hook not wrapped twice")
    prev = art.data.applied_torque.clone()
    physics_step(env)
    got = art.sets[-1][0]
    check(torch.equal(got, expect(prev, fresh_rows=[2, 5])) and torch.equal(got[[2, 5]][:, jt, 1], art.data.joint_dynamic_friction_coeff[[2, 5]][:, jt]),
          "the next step: envs 2 and 5 at their base exactly (tau_m = 0 after the reset), the others Fs0 + mu |tau|")
    check(refused(SL.install_stick_load, art, jt, torch.zeros(4), torch.ones(4)), "a second install on the same articulation is refused")
    # mu = 0: the base bit for bit at every step
    art0 = StubArt(n, ratio, seed=5)
    env0 = env_of(art0, n)
    SL.stick_load(env0, None, {j: [0.0, 0.0] for j in table}, static_ratio=ratio)
    for _ in range(4):
        physics_step(env0)
    b0 = torch.stack([art0.data.joint_friction_coeff, art0.data.joint_dynamic_friction_coeff, art0.data.joint_viscous_friction_coeff], -1)
    check(len(art0.sets) == 4 and all(torch.equal(d, b0) for d, _ in art0.sets) and torch.equal(art0.physx, b0),
          "mu = 0 on every joint: 4 writes, each = the base bit for bit (torques up to ~+-150 Nm), PhysX unchanged")
    # period control, decimation 4: one write per control step, at its first physics step
    artc = StubArt(n, ratio, seed=7)
    envc = env_of(artc, n, decimation=4)
    SL.stick_load(envc, None, {j: list(v) for j, v in table.items()}, static_ratio=ratio, period="control")
    sc = SL.find_stick_load(artc)
    at, prevs = [], {}
    for k in range(1, 13):
        prevs[k] = artc.data.applied_torque.clone()
        before = len(artc.sets)
        physics_step(envc)
        if len(artc.sets) > before:
            at.append(k)
    d9 = artc.sets[-1][0]
    tau = prevs[9][:, [JOINTS.index(j) for j in table]]
    check(at == [1, 5, 9] and torch.equal(d9[:, [JOINTS.index(j) for j in table], 1],
                                          artc.data.joint_dynamic_friction_coeff[:, [JOINTS.index(j) for j in table]] + sc.mu * tau.abs()),
          f"period 'control', decimation 4: writes at physics steps {at} of 12 (the first of each control step), with the torque of the "
          "step before it")
    # Isaac Sim 4: refused
    SIM_VERSION[0] = 4
    art4 = StubArt(2)
    r = refused(SL.stick_load, env_of(art4, 2), None, {j: list(v) for j, v in table.items()})
    SIM_VERSION[0] = 5
    check(r and SL.find_stick_load(art4) is None, "Isaac Sim 4.x: refused, nothing installed")


# ── 5. the gene ───────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def stub_cfg():
    class IdealPD:
        is_implicit_model = False

    def trunk_event(*a, **k):
        return None
    acts = {g: SimpleNamespace(class_type=IdealPD, friction=None, dynamic_friction=None, viscous_friction=None)
            for g in ("hip_yaw", "hip_pitch_roll", "knee", "ankle_pitch", "ankle_roll", "torso", "shoulder_strong", "hands")}
    ev = SimpleNamespace()
    ev.randomize_motor_strength = SimpleNamespace(func=trunk_event, mode="reset", params={"stiffness_distribution_params": (1.0, 1.0)})
    ev.push_robot = SimpleNamespace(func=trunk_event, mode="interval", interval_range_s=(5.0, 8.0), params={"velocity_range": {"x": (-0.5, 0.5)}})
    track = SimpleNamespace(func=trunk_event, weight=2.0, params={"command_name": "base_velocity", "std": 0.0817, "std_stand": 0.05, "cmd_thr": 0.1})
    return SimpleNamespace(scene=SimpleNamespace(robot=SimpleNamespace(actuators=acts)), events=ev, curriculum=SimpleNamespace(),
                           rewards=SimpleNamespace(track_lin_vel_xy=track), sim=SimpleNamespace(dt=0.005), s8_calls=[])


def speed_edits() -> dict:
    """the speed script's edit line per variant, from its module-level string constants (the script itself starts the simulator)"""
    tree = ast.parse(SPEED.read_text())
    keep = [n for n in tree.body if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name)
            and n.targets[0].id in ("S8_T41", "RECIPE", "LOAD", "GENE")]
    ns = {}
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(SPEED), "exec"), ns)
    return {v: ns["GENE"].format(ns["RECIPE"] + ns["LOAD"][v]) for v in ns["LOAD"]}


def build(edit: str):
    """one edit_raw line on a fresh stub cfg, as the task's __post_init__ applies it (self = the cfg)"""
    cfg = stub_cfg()
    eval(edit, {"self": cfg})
    return cfg


def event_names(cfg):
    return [k for k, v in vars(cfg.events).items() if v is not None]


def test_gene(G, GA, RL, SL):
    print("5. the gene on a stub cfg")
    cfg = stub_cfg()
    G.gene_stick_friction(cfg, static_ratio=1.2)
    G.gene_stick_load(cfg)
    e = cfg.events.stick_load
    check(e.func is SL.stick_load and e.mode == "reset" and e.params["static_ratio"] == 1.2 and e.params["period"] == "physics"
          and e.params["mu_range_per_joint"] == {j: [lo, hi] for j, (lo, hi) in RL.band_ranges().items()}
          and event_names(cfg)[-2:] == ["stick_friction", "stick_load"],
          "gene_stick_load on the stick gene: events.stick_load (reset) after events.stick_friction, its static_ratio 1.2, the band x0.5-1.5, "
          "period physics")
    cfg = stub_cfg()
    G.study_s8_stick(cfg, dr_gain=0.5, stick_load=True, stick_load_band=(0.8, 1.2), stick_load_read="all", stick_load_period="control")
    e = cfg.events.stick_load
    check(cfg.s8_calls == [{"dr_gain": 0.5}] and e.params["period"] == "control"
          and e.params["mu_range_per_joint"] == {j: [lo, hi] for j, (lo, hi) in RL.band_ranges((0.8, 1.2), "all").items()},
          "study_s8_stick(stick_load=True, band (0.8, 1.2), read all, period control): study_s8 sees only dr_gain; the event carries them")
    cfg = stub_cfg()
    GA.study_s8_adr(cfg, adr_groups=("stick",), stick_centre="side", stick_static_ratio=1.1, dr_gain=0.86, stick_load=True)
    names = event_names(cfg)
    check(names[-2:] == ["adr", "stick_load"] and getattr(cfg.events, "stick_friction", None) is None
          and cfg.events.adr.params["static_ratio"] == cfg.events.stick_load.params["static_ratio"] == 1.1
          and cfg.s8_calls == [{"dr_gain": 0.86}],
          f"study_s8_adr(ADR over stick, stick_load=True): events {names[-2:]} (the load term after the ADR, its base), static_ratio 1.1 = "
          f"the ADR's, no stick event; study_s8 called with {cfg.s8_calls} only (no stick_load keyword reaches it)")
    bad = [refused(G.gene_stick_load, stub_cfg())]                                 # no base friction
    cfg = stub_cfg(); G.gene_stick_friction(cfg)
    cfg.events.adr = SimpleNamespace(func=None, mode="reset", params={"groups": ["stick"], "static_ratio": 1.0})
    bad.append(refused(G.gene_stick_load, cfg))                                    # two bases
    cfg = stub_cfg(); G.gene_stick_friction(cfg); G.gene_stick_load(cfg)
    bad.append(refused(G.gene_stick_load, cfg))                                    # twice
    cfg = stub_cfg(); G.gene_stick_friction(cfg)
    bad += [refused(G.gene_stick_load, cfg, period="step"), refused(G.gene_stick_load, cfg, read="median")]
    cfg = stub_cfg()
    bad.append(refused(G.study_s8_stick, cfg, stick_load_band=(0.8, 1.2)))         # a load setting with the load off
    bad.append(refused(G.study_s8_stick, stub_cfg(), stick_scale=0.0, stick_load=True))   # no base at all
    cfg = stub_cfg()
    G.gene_stick_friction(cfg)
    cfg.events.adr = SimpleNamespace(func=None, mode="reset", params={"groups": ["gain", "delay"], "static_ratio": 1.0})
    G.gene_stick_load(cfg)
    check(all(bad) and len(bad) == 7 and cfg.events.stick_load.params["static_ratio"] == 1.0,
          f"refused ({sum(bad)}/{len(bad)}): no base friction, the stick event AND the ADR's stick group, a second call, period 'step', read "
          "'median', stick_load_band with stick_load off, stick_load with stick_scale 0 and no ADR; accepted: the stick event next to an ADR "
          "without the stick group")
    ed = speed_edits()
    c = {v: build(e) for v, e in ed.items()}
    s8kw = c["off"].s8_calls
    ok_load = all(event_names(c[v])[-2:] == ["adr", "stick_load"] and c[v].events.stick_load.params["period"] == v
                  and c[v].events.stick_load.params["static_ratio"] == c[v].events.adr.params["static_ratio"] for v in ("physics", "control"))
    check(sorted(ed) == ["control", "off", "physics"] and getattr(c["off"].events, "stick_load", None) is None
          and event_names(c["off"])[-1] == "adr" and ok_load and all(c[v].history == 5 for v in c)
          and len(s8kw) == 1 and s8kw[0]["dr_fric"] == 0.0 and not any(k.startswith(("stick", "adr")) for k in s8kw[0])
          and all(c[v].s8_calls == s8kw for v in c),
          "speed_load.py's three edit lines through study_s8_sr: off = no load event (ADR last); physics / control = events.stick_load with "
          "that period after events.adr, the ADR's static_ratio; history 5; study_s8 gets the s8 levers only (dr_fric 0: one friction law)")
    check(G.LOAD_KEYS == ("stick_load", "stick_load_band", "stick_load_read", "stick_load_period")
          and tuple(G.gene_stick_load.__defaults__[0]) == RL.BAND,
          "the option keywords stick_load / _band / _read / _period; the gene's default band = stick_load_ranges.BAND")


# ── 6. default off ────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def canon(x):
    """every attribute in order (env.yaml's order), functions / classes by module + qualified name, tuples tagged"""
    if isinstance(x, SimpleNamespace):
        return {"ns": [[k, canon(v)] for k, v in vars(x).items()]}
    if isinstance(x, dict):
        return {"dict": [[str(k), canon(v)] for k, v in x.items()]}
    if isinstance(x, tuple):
        return {"tuple": [canon(v) for v in x]}
    if isinstance(x, list):
        return [canon(v) for v in x]
    if x is None or isinstance(x, (bool, int, float, str)):
        return x
    if callable(x):
        return f"<{getattr(x, '__module__', '?')}.{getattr(x, '__qualname__', getattr(x, '__name__', '?'))}>"
    return f"<{type(x).__name__} {x!r}>"


def pin_calls(G, GA):
    """the existing calls (before the load term) on fresh stub cfgs -> {name: md5 of the canonical cfg}"""
    calls = {
        "gene_stick_friction()": lambda c: G.gene_stick_friction(c),
        "gene_stick_friction(fixed, reset, 1.2)": lambda c: G.gene_stick_friction(c, mode="fixed", values={"right_knee_joint": 2.39},
                                                                                 static_ratio=1.2, event_mode="reset"),
        "study_s8_stick(dr_gain)": lambda c: G.study_s8_stick(c, dr_gain=0.5),
        "study_s8_stick(scale 0)": lambda c: G.study_s8_stick(c, stick_scale=0.0, dr_gain=1.0),
        "study_s8_stick(pair_mean, reset)": lambda c: G.study_s8_stick(c, stick_centre="pair_mean", stick_event_mode="reset", stick_static_ratio=1.2),
        "study_s8_adr(stick, side)": lambda c: GA.study_s8_adr(c, adr_groups=("stick",), stick_centre="side", dr_gain=0.86),
        "study_s8_adr(stick, side, quantile)": lambda c: GA.study_s8_adr(c, adr_groups=("stick",), stick_centre="side", adr_rule="quantile"),
        "study_s8_adr(adr=False)": lambda c: GA.study_s8_adr(c, adr=False, dr_gain=0.3),
        "study_s8_sr(sr1_stick_hist_adr line)": lambda c: eval(speed_edits()["off"], {"self": c}),
    }
    out = {}
    for name, fn in calls.items():
        cfg = stub_cfg()
        fn(cfg)
        out[name] = hashlib.md5(json.dumps(canon(cfg)).encode()).hexdigest()
    return out


def test_default_off(G, GA):
    print("6. default OFF: the cfg every existing call builds = the pins of 2bcc0f5")
    got = pin_calls(G, GA)
    for name, h in got.items():
        check(PINS.get(name) == h, f"{name}: md5 {h[:12]} = pinned {str(PINS.get(name))[:12]}")
    md5 = lambda c: hashlib.md5(json.dumps(canon(c)).encode()).hexdigest()  # noqa: E731
    on, off0 = stub_cfg(), stub_cfg()
    GA.study_s8_adr(on, adr_groups=("stick",), stick_centre="side", dr_gain=0.86, stick_load=True)
    GA.study_s8_adr(off0, adr_groups=("stick",), stick_centre="side", dr_gain=0.86, stick_load=False)
    cut = stub_cfg()
    GA.study_s8_adr(cut, adr_groups=("stick",), stick_centre="side", dr_gain=0.86, stick_load=True)
    delattr(cut.events, "stick_load")
    check(md5(on) != PINS["study_s8_adr(stick, side)"] and md5(off0) == PINS["study_s8_adr(stick, side)"] == md5(cut),
          "the dump sees the load term: study_s8_adr(stick, side) with stick_load=True differs from the pin, with stick_load=False equals it, "
          "and with the load event removed again equals it (the load gene changes nothing else)")
    sr = {v: build(e) for v, e in speed_edits().items()}
    for v in ("physics", "control"):
        delattr(sr[v].events, "stick_load")
    check(all(md5(c) == PINS["study_s8_sr(sr1_stick_hist_adr line)"] for c in sr.values()),
          "speed_load.py's physics / control cfgs with events.stick_load removed = its off cfg = the sr pin of 2bcc0f5")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkg", default=str(PKG), help="the tasks/locomotion dir to load (default: this checkout)")
    ap.add_argument("--pins-only", action="store_true", help="print the section-6 md5s of --pkg (e.g. an older tree) and exit")
    a = ap.parse_args()
    torch.set_default_dtype(torch.float32)
    ST, SL, RL, G, GA = load(Path(a.pkg))
    if a.pins_only:
        print(json.dumps(pin_calls(G, GA), indent=1))
        return 0
    test_law(SL)
    test_gantry(ST, SL, RL)
    test_ranges(RL, SL)
    test_hook(SL, RL)
    test_gene(G, GA, RL, SL)
    test_default_off(G, GA)
    print("\nALL PASS" if not FAILS else f"\n{len(FAILS)} FAIL(S):\n  " + "\n  ".join(FAILS))
    return 0 if not FAILS else 1


if __name__ == "__main__":
    sys.exit(main())
