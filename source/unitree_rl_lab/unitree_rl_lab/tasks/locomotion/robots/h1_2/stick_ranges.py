"""stick (2026-12-07): the joint friction the robot was MEASURED with on the gantry, and the ranges the stick-friction gene draws from.
PURE PYTHON (no isaaclab import): the gene (stick_env_cfg), the event (mdp/stick.py), the unit test and the gantry replay all read the
numbers from here (the s8_ranges convention).

THE MEASUREMENT (robot hanging on the gantry, 2026-12-07, ~/robot_recordings/gantry_2026-12-07, MovementModule/Utils/joint_excite.py
--analyse): a slow triangle +-A at 0.05 rad/s about the hanging pose, Coulomb friction tau_c = half the difference of the motor's
torque estimate going up vs going down at the same angle (gravity cancels). Repeat scatter 4-10 %. Deploy = training PD gains.
At rest the joint HOLDS a position error up to tau_c / kp (ankle pitch L: 1.19 / 40 = 0.030 rad; the triangle's position lag on the
robot 31.9 mrad = (tau_c + kd v) / kp = (1.19 + 2 x 0.05) / 40 = 32 mrad).

    joint          left    right    (Nm)
    hip yaw        1.96    2.51
    hip pitch      2.33    1.56
    hip roll       1.55    1.69
    knee           1.97    2.39
    ankle pitch    1.19    1.33
    ankle roll     1.11    0.99    <- UPDATED 2026-12-10 (was 0.83 / 0.74), see below
    torso          3.16

ANKLE ROLL RE-MEASURED 2026-12-10 (~/robot_recordings/gantry_2026-12-10, joint_excite.py --tri-only --amp 0.10 --center 0.0, three
periods). On 2026-12-07 the stroke was +-0.05 rad and the joint travelled only 0.045 / 0.051 rad of the 0.10 commanded, moving the
commanded way 55 % / 24 % of the time: a joint that mostly sticks reads LOW (up - down is taken on samples where it does not slide).
With +-0.10 rad it travelled 0.140 (L) / 0.155 (R) rad of 0.20. Values = tau_c on the samples where the joint moves the commanded
way (for a joint that slides the whole stroke this equals the plain triangle: knees 1.97 / 1.98, 2.39 / 2.46): L 1.11, R 0.99 Nm
(all samples: 1.00 / 0.93; the 12-07 recordings read the same way: 0.98 / 1.11). The right ankle sticks more (37 % vs 72 % moving).
Every run trained before this date (sr1, sr2) drew its ankle-roll band about 0.83 / 0.74.

MODES (one per env per joint value Fs, left and right ALWAYS separate draws):
    band    Fs ~ U(s lo F_j, s hi F_j): a band (lo, hi) around each joint's own measured value F_j (default x0.7 .. x1.3), times
            the s8-style scale s in [0, 1] (bound(s) = stock + s (full - stock), stock = 0 = no friction, s = 1 = the full band).
            centre "side" = each side its own measured value (the robot's L/R asymmetry is in the distribution); "pair_mean" = both
            sides about the mean of left and right (a mirror-symmetric distribution: the mirror loss of the walk line assumes one)
    fixed   Fs = the given Nm exactly (the gantry replay: the measured value of the tested joint and side); a joint not named = 0
"""
LEGS_TORSO = ("left_hip_yaw_joint", "left_hip_pitch_joint", "left_hip_roll_joint", "left_knee_joint", "left_ankle_pitch_joint",
              "left_ankle_roll_joint", "right_hip_yaw_joint", "right_hip_pitch_joint", "right_hip_roll_joint", "right_knee_joint",
              "right_ankle_pitch_joint", "right_ankle_roll_joint", "torso_joint")

MEASURED = {                                     # Nm, triangle tau_c on the gantry 2026-12-07; ankle roll 2026-12-10 (module doc)
    "left_hip_yaw_joint": 1.96, "right_hip_yaw_joint": 2.51,
    "left_hip_pitch_joint": 2.33, "right_hip_pitch_joint": 1.56,
    "left_hip_roll_joint": 1.55, "right_hip_roll_joint": 1.69,
    "left_knee_joint": 1.97, "right_knee_joint": 2.39,
    "left_ankle_pitch_joint": 1.19, "right_ankle_pitch_joint": 1.33,
    "left_ankle_roll_joint": 1.11, "right_ankle_roll_joint": 0.99,   # re-measured 2026-12-10 with a 0.20 rad stroke (was 0.83 / 0.74; module doc)
    "torso_joint": 3.16,
}
BAND = (0.7, 1.3)                                # the default band around each measured value
CENTRES = ("side", "pair_mean")
MODES = ("band", "fixed")


def mirror(name: str) -> str:
    return "right_" + name[5:] if name.startswith("left_") else ("left_" + name[6:] if name.startswith("right_") else name)


def centre_table(centre: str = "side") -> dict:
    """{joint: F_j (Nm)} the band is centred on"""
    assert centre in CENTRES, f"[stick] centre {centre!r} not in {CENTRES}"
    if centre == "side":
        return dict(MEASURED)
    return {j: round(0.5 * (MEASURED[j] + MEASURED[mirror(j)]), 6) for j in MEASURED}


def band_ranges(scale: float = 1.0, band: tuple = BAND, centre: str = "side") -> dict:
    """{joint: (lo, hi)} Nm: Fs ~ U(lo, hi) per env, each joint (and side) its own draw"""
    s = float(scale)
    lo, hi = (float(x) for x in band)
    assert 0.0 <= s <= 1.0, f"[stick] scale is in [0, 1], got {s}"
    assert 0.0 <= lo <= hi, f"[stick] band (lo, hi) with 0 <= lo <= hi, got {band}"
    return {j: (round(s * lo * f, 6), round(s * hi * f, 6)) for j, f in centre_table(centre).items()}


def fixed_values(values: dict) -> dict:
    """{joint: (Fs, Fs)}: the fixed mode as a degenerate band (joints not given = 0); names must be leg / torso joints"""
    bad = [j for j in values if j not in MEASURED]
    assert not bad, f"[stick] fixed values for unknown joints {bad} (one of {LEGS_TORSO})"
    assert all(float(v) >= 0.0 for v in values.values()), "[stick] friction is >= 0 Nm"
    return {j: (float(values.get(j, 0.0)), float(values.get(j, 0.0))) for j in MEASURED}


def ranges(mode: str = "band", scale: float = 1.0, band: tuple = BAND, centre: str = "side", values: dict | None = None) -> dict:
    """{joint: (lo, hi)} Nm for the event: mode band (scale, band, centre) or fixed (values)"""
    assert mode in MODES, f"[stick] mode {mode!r} not in {MODES}"
    if mode == "fixed":
        return fixed_values(values or {})
    return band_ranges(scale, band, centre)


def describe(table: dict) -> str:
    return ", ".join(f"{j.replace('_joint', '')} {lo:g}-{hi:g}" if lo != hi else f"{j.replace('_joint', '')} {lo:g}"
                     for j, (lo, hi) in table.items())


if __name__ == "__main__":     # python3 stick_ranges.py [scale]  -> the band ranges at the scale, both centres
    import sys
    s = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    for c in CENTRES:
        print(f"{c}: " + describe(band_ranges(s, BAND, c)))
