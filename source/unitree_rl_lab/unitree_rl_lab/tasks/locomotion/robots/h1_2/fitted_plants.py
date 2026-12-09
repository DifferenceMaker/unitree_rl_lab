"""fitted plants (2026-12-09): the MuJoCo plant fits of the walk line as the CENTRES of the ADR's narrow plant bands, so a row can train
"in n3best", "in g3" or in bands spanning both (adr_env_cfg.study_s8_adr(adr_plant="n3best" | "g3" | "span")). PURE PYTHON (no isaaclab,
no torch): the gene and the unit test (scripts/test_fitted_plant.py) read the numbers from here. The values are COPIED from the fit files
(the training hosts do not have the MuJoCo repo); the unit test compares them with the files and their md5 where that repo exists.

WHAT A FITTED NUMBER MEANS is defined by the MuJoCo side (unitree_mujoco: mujoco_sim/tools/plant_fit_cl.py rig_args, tools/plant_variant.py,
tools/r2s_sim_build.sh, simulate/src) and is mapped ONLY where Isaac has the quantity with the same meaning (ADR group . parameter):

  gain_hip / _knee / _ankle  SIM_GAIN: ctrl = g (tau_ff + kp (q* - q) + kd (dq* - dq)) on motors   gain . the 6 hip / 2 knee / 4 ankle joints:
                             0..11, per joint group, BEFORE MuJoCo's force clip (200 / 300 / 60 /   actuator stiffness AND damping = default x g
                             40 Nm). kp / kd = the deploy's = the training's                         (IdealPD, then the same effort clip)
  delay_ms                   the WHOLE loop (obs age + control loop + motor path) as ONE wire delay  delay . S8PlantActuator command delay (physics
                             of the lowcmd; the rig runs round(delay_ms / 2) frames of 2 ms, the     steps of 5 ms, every actuator group); the
                             observation is fresh. Centre = the delay the rig RAN (10 ms for both)   observation is fresh too
  com_x / com_y              torso_link inertial pos += (x, y), torso_link frame (+x fwd, +y left)   com . com_x / com_y: torso_link CoM = startup
                                                                                                     CoM + (x, y) in the PhysX link frame
  mass_torso                 torso_link mass AND inertia x m (the CoM stays)                         com . mass: torso_link mass AND inertia x m
  arm_scale                  the 12 leg joints' armature x a (not the torso joint)                   misc . armature: the 12 leg joints' armature x a
  imu_roll / imu_pitch       the torso IMU site turned: R_reported = R_true Rx(r) Ry(p)              misc . imu_roll / imu_pitch: the POLICY's gravity
                                                                                                     / gyro through M = Rx(r) Ry(p), g_rep = M^T g
Scales and offsets act on the SAME base in both worlds (MJ_BASE: torso_link mass / CoM, leg armature, effort limits of the MuJoCo body =
Isaac's h1_2_comx06_hand790.urdf + UNITREE_H1_2_CFG; scripts/adr/smoke_fitted_plant.py reads the Isaac side back from PhysX).

NOT MAPPED (UNMAPPED below, one reason each): the joint friction family (Coulomb fric_* / fj_*, lr_ratio, gear loss, load stiction,
passive damping, the friction impedance) -- the gantry's per-side stick friction owns joint friction (decision 2026-12-09); the encoder
offsets (the encoder band / ladder); load flex, joint play, series compliance, soft contact and sole (no Isaac mechanism); the foot-floor
friction (the trunk's material event already draws 0.8-1.2 around it); everything at its stock value in both plants.

WIDTHS (the band at ADR width w = 0; ADR's w = 1 range is the s8 full range widened to contain it, as before): each parameter's half-width
is sr1_stick_hist_adr5's (adr_ranges.DEFAULTS half0), RELATIVE for a scale (gain, torso mass, armature: half0 / the default centre, e.g.
gain 0.03 / 0.97 = 3.09 %) and ABSOLUTE for an offset (delay 1.0 ms, CoM x 3 mm, CoM y 2 mm, IMU roll 1 mrad, IMU pitch 3.5 mrad).
"span" = per parameter the hull of the plants' narrow bands: [min_p (c_p - h_p), max_p (c_p + h_p)].
Worked (knee gain): n3best 1.2319 +- 1.2319 x 0.0309 = 1.1938 .. 1.2701, g3 1.0788 +- 0.0334 = 1.0455 .. 1.1122, span 1.0455 .. 1.2701.
"""
import importlib.util
import math
import os
import re

try:                                                    # inside the package (the gene)
    from . import adr_ranges as RA
except ImportError:                                     # loaded by path (the tests)
    _spec = importlib.util.spec_from_file_location("adr_ranges", os.path.join(os.path.dirname(os.path.abspath(__file__)), "adr_ranges.py"))
    RA = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(RA)

SPAN = "span"
PLANTS = {                                              # copied 2026-12-09 from unitree_mujoco/mujoco_sim (never read at run time)
    "n3best": dict(source="results/plant_fit_cl_n3best.json", md5="9b2c63c35129b8841008fd065528d8bb", note="n3 best clean trial t259",
                   values=dict(gain_hip=1.03827936976083, gain_knee=1.2319488354095915, gain_ankle=0.8931587304946272,
                               delay_ms=10.418633265526433, com_x=0.014707455792351588, com_y=0.0065123547979887494,
                               mass_torso=0.9557031263637442, arm_scale=1.1067797905751249, imu_roll=0.002847826382909202,
                               imu_pitch=-0.017605770623284497)),
    "g3": dict(source="logs/plant_fit_cl/best_g3.json", md5="4ee145b34b7de4093a2cfa0a65b268db", note="plant search g3 trial 635 (gantry term)",
               values=dict(gain_hip=1.0447722204694865, gain_knee=1.0788218182296, gain_ankle=0.9588206705452322,
                           delay_ms=9.878292713124786, com_x=0.010514580387774308, com_y=-0.004205291081743771,
                           mass_torso=0.938754994788976, arm_scale=1.1067797905751249, imu_roll=-0.004614919268140005,
                           imu_pitch=-0.019369417695381374)),
}
MAP = (                                                 # plant key -> (ADR group, ADR parameter, "scale" | "offset")
    ("gain_hip", "gain", ".*_hip_.*_joint", "scale"),
    ("gain_knee", "gain", ".*_knee_joint", "scale"),
    ("gain_ankle", "gain", ".*_ankle_.*_joint", "scale"),
    ("delay_ms", "delay", "delay_ms", "offset"),
    ("com_x", "com", "com_x", "offset"),
    ("com_y", "com", "com_y", "offset"),
    ("mass_torso", "com", "mass", "scale"),
    ("arm_scale", "misc", "armature", "scale"),
    ("imu_roll", "misc", "imu_roll", "offset"),
    ("imu_pitch", "misc", "imu_pitch", "offset"),
)
GROUPS = ("gain", "delay", "com", "misc")              # every one ADR-driven when a plant is selected
UNMAPPED = (                                            # (regex over the plant file's keys, the reason); the unit test accounts every key
    (r"fric_.*|fj_.*", "joint Coulomb friction: the gantry's per-side stick friction owns it (stick_ranges.MEASURED, decision 2026-12-09)"),
    (r"lr_ratio", "the left / right ratio of the joint friction (L x sqrt r, R / sqrt r) and of the gear loss: neither is mapped"),
    (r"loss_.*|stic_.*", "load-dependent gear loss / stiction (fractions of |tau|): no PhysX or actuator equivalent; friction family"),
    (r"damp_scale", "passive joint damping (Nm s/rad, replaces the model's 1): PhysX's viscous friction coefficient is the like quantity, "
                    "but the fit traded it against its own Coulomb friction and gear loss, which the gantry replaces"),
    (r"fimp_ankle", "MuJoCo's soft friction constraint (solimpfriction): PhysX joint friction is a hard constraint; friction family"),
    (r"enc_.*", "encoder zero offsets: the encoder band / ladder owns them (s8 dr_enc_ankle, lm7t)"),
    (r"flex_.*|play_.*|sea_.*", "load flex / joint play / series compliance on the encoder side: no Isaac mechanism"),
    (r"contact_.*|foot_tor|sole_.*", "MuJoCo soft-contact timeconst / damping ratio, torsional friction, soft sole: no PhysX equivalent"),
    (r"foot_mu", "foot-floor friction (one mu on a soft contact): the trunk's material event draws 0.8-1.2 (PhysX static / dynamic, "
                 "multiply with the floor's 1.0); the same 0.886 in both plants"),
    (r"mass_leg|d(flex|loss|stic|damp|gain)_.*|deff_.*|tss?_.*", "at its stock value in both plants (the unit test checks it)"),
)
MJ_BASE = dict(                                         # the MuJoCo body the fits scale / shift (plant_variant.py BODY)
    source="unitree_robots/h1_2/h1_2_comx06_armature_hand790.xml", md5="4cc2bb56f0e59793f8be5fad82f493f0",
    torso_mass=26.4926, torso_com=(-0.031007, -1e-05, 0.172098),
    armature={"hip_yaw": 0.063259741, "hip_pitch": 0.160478022, "hip_roll": 0.160478022, "knee": 0.160478022, "ankle_pitch": 0.01017752,
              "ankle_roll": 0.01017752},
    effort={"hip_yaw": 200.0, "hip_pitch": 200.0, "hip_roll": 200.0, "knee": 300.0, "ankle_pitch": 60.0, "ankle_roll": 40.0},
)
RIG_FRAME_MS = 2.0                                      # the lock-step rig's physics frame


def rig_delay_ms(delay_ms: float) -> float:
    """the delay the rig RUNS for a plant's delay_ms: plant_fit_cl.rig_args --delay = floor(delay_ms / 2 + 0.5) frames of 2 ms"""
    return RIG_FRAME_MS * math.floor(float(delay_ms) / RIG_FRAME_MS + 0.5)


def names() -> tuple:
    return tuple(PLANTS) + (SPAN,)


def _check(name: str):
    assert name in names(), f"[plant] unknown fitted plant {name!r} (one of {names()})"


def _default_width(g: str, p: str) -> tuple:
    """(default centre, default half-width) of one ADR parameter at w = 0 = sr1_stick_hist_adr5's table"""
    D = RA.DEFAULTS[g]
    if g == "gain":
        return float(D["centre"]), float(D["half0"])
    if g == "delay":
        return float(D["centre_ms"]), float(D["half0_ms"])
    return float(D["centre"][p]), float(D["half0"][p])


def narrow(plant: str) -> dict:
    """{plant key: (Isaac centre, half-width)} of one fitted plant (module doc: delay = the rig's applied value; WIDTHS)"""
    assert plant in PLANTS, f"[plant] narrow bands exist for {tuple(PLANTS)}, got {plant!r}"
    v = PLANTS[plant]["values"]
    out = {}
    for key, g, p, kind in MAP:
        c = rig_delay_ms(v[key]) if key == "delay_ms" else float(v[key])
        c0, h0 = _default_width(g, p)
        out[key] = (c, abs(c) * h0 / c0 if kind == "scale" else h0)
    return out


def bands(name: str) -> dict:
    """{plant key: (lo, hi)} in Isaac units (gain / mass / armature scales, delay ms, CoM m, IMU rad): one plant c +- h, or the span"""
    _check(name)
    if name == SPAN:
        nb = [narrow(p) for p in PLANTS]
        return {key: (min(b[key][0] - b[key][1] for b in nb), max(b[key][0] + b[key][1] for b in nb)) for key, *_ in MAP}
    return {key: (c - h, c + h) for key, (c, h) in narrow(name).items()}


def adr_ranges(name: str) -> dict:
    """the adr_ranges overrides (adr_ranges.merged) that put the w = 0 band of gain / delay / com / misc on bands(name)"""
    b = bands(name)
    out = {g: {"centre": {}, "half0": {}} for g in GROUPS if g != "delay"}
    for key, g, p, _ in MAP:
        lo, hi = b[key]
        c, h = 0.5 * (lo + hi), 0.5 * (hi - lo)
        if g == "delay":
            out["delay"] = {"centre_ms": c, "half0_ms": h}
        else:
            out[g]["centre"][p] = c
            out[g]["half0"][p] = h
    return out


def merge(name: str, user_ranges: dict | None, groups) -> dict:
    """the gene's adr_ranges with the plant's centres / half-widths: every plant group ADR-driven, no (group, key) given twice"""
    _check(name)
    missing = [g for g in GROUPS if g not in tuple(groups)]
    assert not missing, f"[plant] adr_plant {name!r} centres {GROUPS}: {missing} not ADR-driven (adr_groups {tuple(groups)})"
    po, user = adr_ranges(name), dict(user_ranges or {})
    clash = sorted(f"{g}.{k}" for g in po for k in po[g] if k in user.get(g, {}))
    assert not clash, f"[plant] adr_plant {name!r} sets {clash}; adr_ranges gives them too: one source per key"
    out = {g: dict(d) for g, d in user.items()}
    for g, d in po.items():
        out.setdefault(g, {}).update(d)
    return out


def provenance(name: str) -> dict:
    """what env.yaml records next to the table: the plant(s), their source files and md5"""
    _check(name)
    one = lambda p: {"plant": p, "source": PLANTS[p]["source"], "md5": PLANTS[p]["md5"]}
    return {"name": name, "of": [one(p) for p in PLANTS]} if name == SPAN else {"name": name, **one(name)}


def unmapped_reason(key: str) -> str | None:
    """the reason a plant-file key is not mapped (None = mapped or unknown)"""
    hits = [why for rx, why in UNMAPPED if re.fullmatch(rx, key)]
    return hits[0] if len(hits) == 1 else None


def describe(name: str) -> str:
    """one line per mapped parameter: the plant value(s) and the Isaac band"""
    b = bands(name)
    rows = []
    for key, g, p, _ in MAP:
        vals = "/".join(f"{PLANTS[q]['values'][key]:.5g}" for q in (PLANTS if name == SPAN else (name,)))
        rows.append(f"{key} {vals} -> {g}.{re.sub(r'[.*]|_joint', '', p).strip('_')} {b[key][0]:.5g}..{b[key][1]:.5g}")
    return f"{name}: " + "; ".join(rows)


if __name__ == "__main__":     # python3 fitted_plants.py -> every plant's bands
    for n in names():
        print(describe(n))
