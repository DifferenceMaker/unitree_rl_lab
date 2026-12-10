"""stick load (2026-12-10): how joint friction GROWS WITH THE LOAD the joint carries, measured on the gantry, and the band the load gene
draws its slope from. PURE PYTHON (no isaaclab, no torch): the gene (stick_env_cfg.gene_stick_load), the law (mdp/stick_load.py), the
unit test (scripts/test_stick_load.py) and the gantry replay (scripts/stick/gantry_replay.py, law physx_mu) read the numbers from here.
A SEPARATE table: stick_ranges.py (the constant friction every stick row draws) is not changed by it.

THE MEASUREMENT (~/robot_recordings/gantry_2026-12-10, joint_excite.py --tri-only, kp 200 / kd 2.5). One leg raised so that its own
weight loads ONE hip joint (an open chain: the up / down read is that joint's own friction), a slow triangle at 0.05 rad/s about three
centres per joint (hip pitch -0.3 / -0.7 / -1.1 rad, +-0.06; hip roll +-0.25 / +-0.45 / +-0.65 rad, +-0.05). Per run: tau_c = half
of the motor torque estimate going up minus going down at the same angle; load = the motor torque at the mean angle with the friction
term taken out. Over the three runs of a joint: tau_c = tau_0 + mu |load|.

    joint          tau_0 (Nm)   mu "moving"   mu "all"   loads (Nm)
    L hip pitch    1.86         0.076         0.042      3.5 .. 29
    R hip pitch    1.64         0.081         0.064      3.5 .. 29
    L hip roll     1.52         0.071         0.065      7 .. 20
    R hip roll     1.80         0.057         0.039      7 .. 20

"moving" = the fit on the samples where the joint moves the commanded way (joint_excite's tau_c_moving_nm, the read used since the
ankle-roll re-measurement of 2026-12-10); "all" = the slope over all samples (lower: a joint that sticks after a reversal reads low).
Three loads per joint, scatter of a single read 4-10 %: mu is known to about +-25 % (L hip pitch: se 0.018 on 0.076).
Knees, ankles, hip yaw and the torso were NOT measured under load: no slope here, i.e. mu = 0 = constant friction as before.

THE BAND: mu ~ U(lo x mu_j, hi x mu_j) per env per joint, default x0.5 .. x1.5 about each SIDE's own "moving" value (never the L/R
mean); it contains the "all" read on every joint (L hip pitch 0.042 >= 0.5 x 0.076 = 0.038, R hip roll 0.039 >= 0.0285).

tau_0 is the intercept of the fit (the friction at zero load). A training row uses the stick draw / the ADR value it already has as the
base Fs0 (mdp/stick_load.py); TAU0 here is the base of the single-joint parity bench (gantry_replay law physx_mu).
"""
MEASURED_ON = "2026-12-10"
JOINTS = ("left_hip_pitch_joint", "right_hip_pitch_joint", "left_hip_roll_joint", "right_hip_roll_joint")

TAU0 = {"left_hip_pitch_joint": 1.86, "right_hip_pitch_joint": 1.64,          # Nm, the fit's intercept (module doc)
        "left_hip_roll_joint": 1.52, "right_hip_roll_joint": 1.80}
MU = {                                                                         # Nm / Nm, the fit's slope (module doc)
    "moving": {"left_hip_pitch_joint": 0.076, "right_hip_pitch_joint": 0.081, "left_hip_roll_joint": 0.071, "right_hip_roll_joint": 0.057},
    "all": {"left_hip_pitch_joint": 0.042, "right_hip_pitch_joint": 0.064, "left_hip_roll_joint": 0.065, "right_hip_roll_joint": 0.039},
}
LOAD_SPAN_NM = {"left_hip_pitch_joint": (3.5, 29.0), "right_hip_pitch_joint": (3.5, 29.0),
                "left_hip_roll_joint": (7.0, 20.0), "right_hip_roll_joint": (7.0, 20.0)}
READS = tuple(MU)
BAND = (0.5, 1.5)                                # the default band about each side's "moving" slope
PERIODS = ("physics", "control")                 # how often the load term writes PhysX (mdp/stick_load.py)


def mu_table(read: str = "moving") -> dict:
    """{joint: mu} of one read"""
    assert read in READS, f"[stick load] read {read!r} not in {READS}"
    return dict(MU[read])


def band_ranges(band: tuple = BAND, read: str = "moving") -> dict:
    """{joint: (lo, hi)}: mu ~ U(lo, hi) per env, each joint and side its own draw about its own value"""
    lo, hi = (float(x) for x in band)
    assert 0.0 <= lo <= hi, f"[stick load] band (lo, hi) with 0 <= lo <= hi, got {band}"
    return {j: (round(lo * m, 6), round(hi * m, 6)) for j, m in mu_table(read).items()}


def fixed_values(values: dict) -> dict:
    """{joint: (mu, mu)} for the joints given (an exact slope, e.g. the parity bench); names must be measured joints"""
    bad = [j for j in values if j not in MU["moving"]]
    assert not bad, f"[stick load] no load measurement for {bad} (measured: {JOINTS})"
    assert all(float(v) >= 0.0 for v in values.values()), "[stick load] mu >= 0"
    return {j: (float(v), float(v)) for j, v in values.items()}


def describe(table: dict) -> str:
    return ", ".join(f"{j.replace('_joint', '')} {lo:g}-{hi:g}" if lo != hi else f"{j.replace('_joint', '')} {lo:g}"
                     for j, (lo, hi) in table.items())


if __name__ == "__main__":     # python3 stick_load_ranges.py -> the default band of both reads
    for r in READS:
        print(f"{r}: " + describe(band_ranges(BAND, r)))
