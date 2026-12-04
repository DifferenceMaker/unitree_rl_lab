"""s8 (2026-12-04): the plant domain-randomisation RANGES of study s8. PURE PYTHON (no isaaclab import): the gene (s8_env_cfg) writes
these numbers into the env, and the s8 test / lineage check load THIS file by its path to derive the same numbers from a job's keywords
-- one source for both (the s7_bands convention).

One continuous lever per group, a scale s in [0, 1]: 0 = off (the parent's plant, nothing in the env changes), 1 = the full range below.
Each bound moves linearly from the stock value to its full value:
    bound(s) = stock + s (bound_full - stock)
e.g. the knee gain at s = 0.5: (1 + 0.5 (0.80 - 1), 1 + 0.5 (1.30 - 1)) = (0.90, 1.15).
Values are drawn PER ENVIRONMENT (per joint where the group has joints: left and right independently).

group         what                                               stock          full (s = 1)                           fits (G / H / n3best / n4cen)
dr_gain       actuator kp AND kd x g (one draw per joint)        1.0            hip 0.95-1.15, knee 0.80-1.30,         hip 1.04-1.08, knee 1.15-1.23,
                                                                                ankle 0.80-1.10                        ankle 0.89-1.00 (SIM_GAIN tau x g)
dr_fric       Coulomb joint friction Fs (Nm), lower bound 0      0 (Isaac)      hip yaw 2.0, hip pitch 3.0, hip roll   1.2-1.6, 1.8-2.3, 2.7-3.2, knee
                                                                                4.0, knee 1.2, ankle 1.6               0.45-0.79, ankle 0.24-1.23
dr_delay      command delay (physics steps, dt 0.005), from 0    0              3 (15 ms)                              7.6-10.4 ms = 1.5-2.1 steps
dr_com        torso_link CoM shift x / y (m), mass scale         0 / 0 / 1      x 0..+0.03, y -0.01..+0.01,            x +0.013-0.015, y +0.003-0.007,
                                                                                mass 0.93-1.00                         mass 0.956-0.966
dr_enc_ankle  encoder half-width of ankle roll / pitch (rad)     the parent's   0.05 (both)                            right ankle roll 0.031-0.051,
                                                                 top rung                                              ankle pitch 0.035-0.049
dr_misc       leg armature scale; IMU mount roll / pitch (rad)   1 / 0 / 0      1.0-1.2; roll -0.005..+0.005,          arm 1.107; roll 0.0013-0.0028,
                                                                                pitch -0.035..0                        pitch -0.0185..-0.0176
"""
import importlib.util
import os

try:                                                    # inside the package (the gene)
    from . import s7_bands as B7
except ImportError:                                     # loaded by path (the tests / lineage check)
    _spec = importlib.util.spec_from_file_location("s7_bands", os.path.join(os.path.dirname(os.path.abspath(__file__)), "s7_bands.py"))
    B7 = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(B7)

B6 = B7.B6
AP, AR, HR = ".*_ankle_pitch_joint", ".*_ankle_roll_joint", B7.HR
LEVERS = ("dr_gain", "dr_fric", "dr_delay", "dr_com", "dr_enc_ankle", "dr_misc")
LEG_JOINTS = (".*_hip_yaw_joint", ".*_hip_pitch_joint", ".*_hip_roll_joint", ".*_knee_joint", ".*_ankle_pitch_joint", ".*_ankle_roll_joint")

GAIN_FULL = {".*_hip_.*_joint": (0.95, 1.15), ".*_knee_joint": (0.80, 1.30), ".*_ankle_.*_joint": (0.80, 1.10)}
FRIC_FULL = {".*_hip_yaw_joint": 2.0, ".*_hip_pitch_joint": 3.0, ".*_hip_roll_joint": 4.0, ".*_knee_joint": 1.2,
             ".*_ankle_pitch_joint": 1.6, ".*_ankle_roll_joint": 1.6}       # Nm, the upper bound (the lower bound stays 0)
DELAY_FULL = 3.0                                                            # physics steps (x dt 0.005 = 15 ms)
COM_FULL = {"x": (0.0, 0.03), "y": (-0.01, 0.01)}                           # m, torso_link frame (+x forward, +y left)
MASS_FULL = (0.93, 1.00)                                                    # torso_link mass (and inertia) scale
ENC_FULL = 0.05                                                             # rad, ankle roll AND ankle pitch half-width at s = 1
ARM_FULL = (1.0, 1.2)                                                       # leg armature scale
IMU_FULL = {"roll": (-0.005, 0.005), "pitch": (-0.035, 0.0)}                # rad, policy observations only
FRIC_VA = 0.1                                                               # rad/s: tanh(qd / va) = 76 % of Fs at va (s7's value)


def check_scale(name: str, s) -> float:
    s = float(s)
    assert name in LEVERS and 0.0 <= s <= 1.0, f"[s8] {name} is a scale in [0, 1], got {s}"
    return s


def lerp(s: float, stock: float, full: float) -> float:
    """bound(s) = stock + s (full - stock), rounded to 1e-6 (yaml-clean; s = 1 lands on the full value exactly)"""
    return round(float(stock) + float(s) * (float(full) - float(stock)), 6)


def pair(s: float, stock: float, full: tuple) -> tuple:
    return (lerp(s, stock, full[0]), lerp(s, stock, full[1]))


def gain_ranges(s: float) -> dict:
    """{joint regex: (lo, hi)} of the kp / kd scale"""
    return {j: pair(s, 1.0, r) for j, r in GAIN_FULL.items()}


def fric_max(s: float) -> dict:
    """{joint regex: Fs_max (Nm)}: Fs ~ U(0, Fs_max) per env per joint"""
    return {j: lerp(s, 0.0, f) for j, f in FRIC_FULL.items()}


def delay_max(s: float) -> float:
    """the largest command delay in physics steps: d ~ U(0, d_max) per env, fractional"""
    return lerp(s, 0.0, DELAY_FULL)


def com_ranges(s: float) -> tuple:
    """({"x": (lo, hi), "y": (lo, hi)} m, (mass_lo, mass_hi))"""
    return {k: pair(s, 0.0, r) for k, r in COM_FULL.items()}, pair(s, 1.0, MASS_FULL)


def misc_ranges(s: float) -> tuple:
    """((armature lo, hi), {"roll": (lo, hi), "pitch": (lo, hi)})"""
    return pair(s, 1.0, ARM_FULL), {k: pair(s, 0.0, r) for k, r in IMU_FULL.items()}


def climb(held: dict, target: dict, step: float = B6.SIZE_STEP) -> tuple:
    """encoder ladder rungs from `held` (rung 0 = the band at iteration 0) to `target`: every joint climbs at the fastest rate the
    per-joint ladder allows (x step <= x1.25 per rung, lm7t's limit; 1.249 leaves room for the 6-decimal rounding) and HOLDS at its
    target. A joint the target does not widen keeps its value. With s8's ankle widening this keeps rung 1 of every other joint equal
    to the parent's own rung 1 (floor 0.020 -> 0.0232 in one rung, as in s7_t27_a's ladder); only the ankles climb further."""
    rungs = [{j: round(float(held[j]), 6) for j in target}]
    while any(rungs[-1][j] < float(target[j]) - 1e-12 for j in target):
        prev = rungs[-1]
        rungs.append({j: (round(min(float(target[j]), prev[j] * step), 6) if float(target[j]) > prev[j] else prev[j]) for j in target})
        assert len(rungs) < 20, "[s8_ranges] the climb does not converge"
    for a, b in zip(rungs, rungs[1:]):
        assert all(b[j] <= B6.MAX_STEP * a[j] + 1e-9 for j in b) and any(b[j] > a[j] for j in b), "[s8_ranges] a rung widens <= x1.25"
    return tuple(rungs) if len(rungs) > 1 else ()


def enc_plan(s: float, ap_top=None, floor=None):
    """-> (target table, held table at iteration 0, ladder rungs) for dr_enc_ankle = s on top of s7's band genes (ap_top / floor: s8
    fixes them at the parent's 0.0323 / 0.0232). s = 0 returns s7_bands.plan unchanged (the parent's 2-rung ladder). s > 0: the target
    = s7's target with ankle roll and ankle pitch moved from THEIR s7 values toward ENC_FULL; rung 0 = s7's held table (the parent's
    world at iteration 0); rungs = climb(held, target)."""
    t7, held, rungs7 = B7.plan(ap_top, floor)
    if float(s) == 0.0:
        return t7, held, rungs7
    t8 = dict(t7)
    for j in (AP, AR):
        t8[j] = lerp(s, t7[j], ENC_FULL)
    return t8, dict(held), climb(held, t8)


def sum_b2(table: dict) -> float:
    return B6.sum_b2(table)


def describe(s: dict) -> str:
    """one line per active group (the numbers the gene writes)"""
    out = []
    if s.get("dr_gain"):
        out.append("dr_gain " + ", ".join(f"{j}: {lo:g}-{hi:g}" for j, (lo, hi) in gain_ranges(s["dr_gain"]).items()))
    if s.get("dr_fric"):
        out.append("dr_fric " + ", ".join(f"{j}: 0-{f:g} Nm" for j, f in fric_max(s["dr_fric"]).items()))
    if s.get("dr_delay"):
        out.append(f"dr_delay 0-{delay_max(s['dr_delay']):g} steps")
    if s.get("dr_com"):
        c, m = com_ranges(s["dr_com"])
        out.append(f"dr_com x {c['x']}, y {c['y']}, mass {m}")
    if s.get("dr_enc_ankle"):
        t, h, r = enc_plan(s["dr_enc_ankle"], 0.0323, 0.0232)
        out.append(f"dr_enc_ankle ap {t[AP]:g}, ar {t[AR]:g} ({len(r) - 1} rungs, sum b^2 {sum_b2(t) * 1e3:.2f}e-3)")
    if s.get("dr_misc"):
        a, imu = misc_ranges(s["dr_misc"])
        out.append(f"dr_misc armature {a}, imu {imu}")
    return "; ".join(out) or "all off"


if __name__ == "__main__":   # python3 s8_ranges.py [s]  -> every group's ranges at scale s, the encoder rungs
    import sys
    s = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    print(describe({k: s for k in LEVERS}))
    t, h, r = enc_plan(s, 0.0323, 0.0232)
    print(f"encoder target {t} (sum b^2 {sum_b2(t) * 1e3:.2f}e-3; the parent's top {sum_b2(B7.plan(0.0323, 0.0232)[0]) * 1e3:.2f}e-3)")
    for i, x in enumerate(r):
        print(f"  rung {i}: " + "  ".join(f"{j.strip('.*_').replace('_joint', '')} {v:.6f}" for j, v in x.items()))
