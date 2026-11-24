"""s6 (2026-11-24): the encoder-band genes -> the per-joint top rung and the ladder rungs. PURE PYTHON (no isaaclab import): the gene
(s6_env_cfg.gene_s6_bands) writes these rungs into lm7t's per-joint ladder, and aspired-isaac-lab's lineage_check_study.py loads THIS
file by its path to derive the very same rungs from a job's keywords -- one source for both.

The genes (rad, half-width of the uniform per-joint offset drawn at every reset; 0 = absent = that group keeps the parent's band b0):
    ap_top   ankle pitch's top rung                                   (s6 range 0.020 .. 0.038; the robot's residual r 0.0305)
    hr_top   hip roll's top rung                                      (0.020 .. 0.025; r 0.020)
    floor    every other joint: max(k r_j, floor), k = ap_top / r_ap  (0.010 .. 0.020) -- lm7t's cover / surg rule b_j = max(k r_j, floor)
             with k read off the ankle-pitch gene, so (0.038125, 0.025, 0.020) IS lm7t's COVER top rung and (0.038125, 0.025, 0.010)
             its SURG top rung. Only ankle roll (r 0.013) ever rises above the floor this way (k r <= 1.25 x 0.013 = 0.0163); hip yaw /
             hip pitch / knee (r <= 0.005) and the torso (r 0) sit at the floor.
The two TARGET groups never narrow below b0 (lm7t's rule; matters only for a parent trained wider than 0.020, e.g. lm7t_enc02_uni at
0.025: there hr_top <= 0.025 is a no-op). The floor may narrow the other joints (lm7t's surg did).

A PER-JOINT PARENT (2026-11-24, lm7t_t58w_surg: its band is lm7t's SURG top rung {ap 0.038125, hr 0.025, ankle roll 0.01625, the rest
0.010}): b0 may be a dict {RESID pattern: half-width} = the parent's final per-joint rung, held. The same rule joint by joint: ankle
pitch -> max(ap_top, b0[ap]), hip roll -> max(hr_top, b0[hr]) (never below the parent's own value), every other joint -> max(k r_j,
floor), or with the floor absent max(k r_j, b0[j]) (k as drawn, from the ankle-pitch gene; a uniform b0 gives exactly the formulas
above), and every rung starts from b0's own table. For t58w_surg the whole ap / hr ranges (<= 0.038 / <= 0.025) sit at or below its
own values: those two genes act only through k (ankle roll), and the floor gene is the one that moves its band.

Rungs: rung 0 = b0 on every joint (iteration 0 = the parent's world); n rungs after it, each joint moving geometrically from b0 to its
target, b_j(i) = b0 (t_j / b0)^(i / n); n = the fewest rungs that keep every widening joint at <= x1.249 per rung (lm7t's limit x1.25,
with room for the 6-decimal rounding). Coverage of the robot's residual at the top: P(|o| >= r) = 1 - r / b, e.g. ankle pitch at
b 0.038: 1 - 0.0305 / 0.038 = 0.20.
"""
import math

RESID = {".*_ankle_pitch_joint": 0.0305, ".*_hip_roll_joint": 0.020, ".*_ankle_roll_joint": 0.013, ".*_hip_yaw_joint": 0.005,
         ".*_hip_pitch_joint": 0.004, ".*_knee_joint": 0.004, "torso_joint": 0.0}   # = study_env_cfg.RESID (asserted in s6_env_cfg)
AP, HR = ".*_ankle_pitch_joint", ".*_hip_roll_joint"
MAX_STEP = 1.25          # lm7t gene_enc_ladder_joint: no joint widens more than x1.25 in one rung
SIZE_STEP = 1.249        # the rung count is sized at this ratio, so the 6-decimal rounding can never cross MAX_STEP


def per_joint(b0) -> dict:
    """the parent's band as {RESID pattern: half-width}: a number = that width on every joint, a dict = itself (every pattern named)"""
    if isinstance(b0, dict):
        assert set(b0) == set(RESID), f"[s6_bands] a per-joint band names the 7 RESID patterns, got {sorted(b0)}"
        return {j: float(b0[j]) for j in RESID}
    return {j: float(b0) for j in RESID}


def targets(b0, ap_top: float = 0.0, hr_top: float = 0.0, floor: float = 0.0) -> dict:
    """the top rung {RESID pattern: half-width}: ankle pitch -> max(ap_top, b0[ap]), hip roll -> max(hr_top, b0[hr]), the rest
    max(k r_j, floor); a gene at 0 = absent (ap 0 -> b0[ap] and k 0; hr 0 -> b0[hr]; floor 0 -> each joint's own b0[j]).
    b0 = the parent's band: a number (uniform) or a dict (a per-joint parent)."""
    B = per_joint(b0)
    ap = max(float(ap_top), B[AP]) if ap_top else B[AP]
    hr = max(float(hr_top), B[HR]) if hr_top else B[HR]
    k = float(ap_top) / RESID[AP] if ap_top else 0.0
    out = {}
    for j, r in RESID.items():
        out[j] = ap if j == AP else hr if j == HR else max(k * r, float(floor) if floor else B[j])
    return {j: round(v, 6) for j, v in out.items()}


def moves(b0, table: dict) -> bool:
    """does the table differ from the parent's band on any joint"""
    B = per_joint(b0)
    return any(abs(table[j] - B[j]) > 1e-12 for j in RESID)


def n_rungs(b0, table: dict) -> int:
    """rungs after rung 0: enough that every widening joint moves <= x SIZE_STEP per rung; 0 = nothing widens"""
    B = per_joint(b0)
    up = [table[j] / B[j] for j in RESID if table[j] > B[j] + 1e-12]
    return max((math.ceil(math.log(x) / math.log(SIZE_STEP) - 1e-9) for x in up), default=0)


def ladder(b0: float, table: dict) -> tuple:
    """(rung 0, ..., rung n) as dicts {RESID pattern: half-width}; () when the table is b0 everywhere (no ladder) and also when nothing
    widens (a narrowing-only table needs no ladder: s6_env_cfg holds it as the band directly)"""
    n = n_rungs(b0, table)
    if n == 0:
        return ()
    B = per_joint(b0)                             # rung 0 = the parent's own table (uniform: b0 on every joint, as before)
    rungs = [{j: round(B[j] * (t / B[j]) ** (i / n), 6) for j, t in table.items()} for i in range(n + 1)]
    rungs[0] = {j: round(B[j], 6) for j in table}
    rungs[-1] = dict(table)
    for a, b in zip(rungs, rungs[1:]):            # the guarantees gene_enc_ladder_joint asserts, here too
        assert all(b[j] <= MAX_STEP * a[j] + 1e-9 for j in table), "[s6_bands] a rung widens a joint by more than x1.25"
        assert any(b[j] > a[j] for j in table) and all(b[j] >= a[j] for j in (AP, HR)), "[s6_bands] each rung widens; ap / hr never narrow"
    return tuple(rungs)


def sum_b2(table: dict) -> float:
    """sum of b_j^2 over the 13 joints (every pattern but the torso matches a left and a right joint); lm7t: enc03 (13 x 0.03^2 = 11.7e-3)
    broke training, cover's top 7.76e-3 trained"""
    return sum(v * v * (1 if j == "torso_joint" else 2) for j, v in table.items())


if __name__ == "__main__":   # python3 s6_bands.py [b0 ap hr floor] -> the table, the rungs, sum b^2
    import sys
    b0, ap, hr, fl = (float(x) for x in (sys.argv[1:5] if len(sys.argv) >= 5 else (0.015, 0.038, 0.025, 0.020)))
    if b0 == 0:                                   # b0 0 = lm7t's SURG top rung (the t58w_surg parent's per-joint band)
        b0 = {j: round(max(1.25 * r, 0.010), 6) for j, r in RESID.items()}
    t = targets(b0, ap, hr, fl)
    print(f"b0 {b0}  ap {ap}  hr {hr}  floor {fl}  -> top {t}  sum b^2 {sum_b2(t) * 1e3:.3f}e-3")
    for i, r in enumerate(ladder(b0, t)):
        print(f"  rung {i}: " + "  ".join(f"{j.strip('.*_').replace('_joint', '')} {v:.6f}" for j, v in r.items()))
