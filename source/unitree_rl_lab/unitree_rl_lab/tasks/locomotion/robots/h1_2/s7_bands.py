"""s7 (2026-11-30): the encoder-band genes on the s6_seed_cover parent. PURE PYTHON (no isaaclab import): the gene (s7_env_cfg.gene_s7_band)
writes these tables, and aspired-isaac-lab's lineage_check_study.py loads THIS file by its path to derive the same tables from a job's
keywords -- one source for both. s6_bands.py (next to this file) is loaded by path too, so both work without the package.

The parent's band = its s6 ladder's top rung (s6_seed_cover: enc_ap_top 0.038, enc_hr_top 0.025, enc_floor 0.020 from t58's +-0.015; the
ladder reached 0.038 at +1925 and held it to the end), HELD as s7's centre:
    ankle pitch 0.038, hip roll 0.025, every other joint max(k r_j, 0.020) = 0.020   (k = 0.038 / 0.0305 = 1.246; ankle roll k r = 0.0162)
The s7 genes (rad, half-widths of the per-joint uniform offset drawn at every reset):
    ap_top  ankle pitch               (s7 range 0.030 .. 0.045; centre 0.038 = the parent's)
    floor   every other joint: max(k r_j, floor), k = ap_top / r_ap   (0.010 .. 0.020; centre 0.020)
    hip roll FIXED at 0.025 (operator 2026-11-30)
Unlike s6, ankle pitch MAY narrow below the parent (0.030 < 0.038): a bad band now fails on the plant score instead of being recorded.
Narrowing is applied AT ONCE (an easier world, nothing to climb); widening climbs s6_bands' per-joint ladder (<= x1.25 per rung) from the
narrowed table. Worked: ap 0.045 / floor 0.010 -> held {ap 0.038, hr 0.025, ankle roll 0.0192, rest 0.010} at iteration 0, then one rung to
ap 0.045 (x1.18); ap 0.030 / floor 0.020 -> {ap 0.030, rest 0.020} held, no ladder.
"""
import importlib.util
import os

try:                                                    # inside the package (the gene)
    from . import s6_bands as B6
except ImportError:                                     # loaded by path (the lineage check)
    _spec = importlib.util.spec_from_file_location("s6_bands", os.path.join(os.path.dirname(os.path.abspath(__file__)), "s6_bands.py"))
    B6 = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(B6)

RESID, AP, HR = B6.RESID, B6.AP, B6.HR
S6_COVER = dict(ap_top=0.038, hr_top=0.025, floor=0.020)                  # the s6 seed's own genes (study_s6 keywords enc_*)
PARENT_TABLE = B6.targets(0.015, S6_COVER["ap_top"], S6_COVER["hr_top"], S6_COVER["floor"])   # its ladder's top rung = s7's centre
HR_TOP = 0.025                                                             # fixed in s7
assert PARENT_TABLE[AP] == 0.038 and PARENT_TABLE[HR] == 0.025 and all(PARENT_TABLE[j] == 0.020 for j in RESID if j not in (AP, HR)), \
    f"[s7_bands] the parent's top rung {PARENT_TABLE}"


def table(ap_top=None, floor=None) -> dict:
    """the s7 target table {RESID pattern: half-width}: ankle pitch ap_top, hip roll max(HR_TOP, floor) (2026-11-30: with the floor range
    reaching 0.030 a fixed 0.025 would have made hip roll the NARROWEST joint; unchanged for every floor <= 0.025), the rest max(k r_j, floor), k = ap_top / r_ap;
    a gene at None = the parent's (ap 0.038, floor 0.020) -> table() == PARENT_TABLE"""
    ap = PARENT_TABLE[AP] if ap_top is None else float(ap_top)
    fl = 0.020 if floor is None else float(floor)
    assert 0.0 < ap < 0.05 and 0.0 < fl <= 0.03, f"[s7_bands] ap_top {ap} / floor {fl}"
    k = ap / RESID[AP]
    out = {j: (ap if j == AP else max(HR_TOP, fl) if j == HR else max(k * r, fl)) for j, r in RESID.items()}   # hip roll never below the floor
    return {j: round(v, 6) for j, v in out.items()}


def plan(ap_top=None, floor=None):
    """-> (target table, held table at iteration 0, ladder rungs). held = min(parent, target) joint by joint (narrowing at once);
    rungs = s6_bands.ladder(held, target) when anything widens, else (). The centre: (PARENT_TABLE, PARENT_TABLE, ())."""
    t = table(ap_top, floor)
    held = {j: round(min(PARENT_TABLE[j], t[j]), 6) for j in RESID}
    rungs = B6.ladder(held, t) if any(t[j] > held[j] + 1e-12 for j in RESID) else ()
    return t, held, rungs


def moves(t: dict) -> bool:
    """does a table differ from the parent's top rung"""
    return B6.moves(PARENT_TABLE, t)


sum_b2 = B6.sum_b2


if __name__ == "__main__":   # python3 s7_bands.py [ap floor]
    import sys
    a = [float(x) for x in sys.argv[1:3]] if len(sys.argv) >= 3 else [0.045, 0.010]
    t, h, r = plan(*a)
    print(f"ap {a[0]} floor {a[1]} -> target {t} (sum b^2 {sum_b2(t) * 1e3:.3f}e-3); held at it 0 {h}; {max(0, len(r) - 1)} rung(s)")
    for i, x in enumerate(r):
        print(f"  rung {i}: {x}")
