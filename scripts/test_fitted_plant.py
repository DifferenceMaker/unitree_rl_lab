"""fitted-plant unit tests (no simulator, no torch, 2026-12-09): robots/h1_2/fitted_plants.py and the per-group gain centre of
robots/h1_2/adr_ranges.py, the REAL files loaded by path. Checks:
  1. the table: every mapped key in both plants, finite; the delay the rig RUNS (floor(delay_ms / 2 + 0.5) frames of 2 ms, both plants
     10 ms); the widths (relative for a scale, absolute for an offset; worked: knee gain); the span = the hull of the narrow bands.
  2. the ADR table the gene builds from a plant (adr_ranges.table over fitted_plants.merge): every leg joint's gain band on ITS group's
     centre (hip / knee / ankle), the delay in physics steps, CoM / mass / armature / IMU, nested, inside the physical floors.
  3. nothing old moved: the default table's md5 = the one of 3e5260c (before the per-group gain), one number = the same number per regex
     bit for bit, the per-regex dict refused with the wrong regexes.
  4. the gene's refusals (fitted_plants.merge): an unknown plant, a plant group not ADR-driven, a key given by the plant AND adr_ranges;
     a key the plant does not set is kept.
  5. against the MuJoCo side, where that repo exists (--mujoco, default ~/Projects/robot_projects/repos/unitree_mujoco; skipped
     otherwise, as on a training host): the source md5s, every copied value = the file's bit for bit, every key of each file mapped
     (MAP), mapped when extended (EXT_MAP) or named in UNMAPPED (one pattern), the "stock" keys at plant_fit_cl.STOCK, the flags
     plant_fit_cl.rig_args gives the rig carry the same numbers (--gain, --delay, --torso-com, --mass, --armature-scale, --imu-rp,
     --damp; the encoder vector plant_fit_cl.enc_vec in motor order), and the MuJoCo body = MJ_BASE (md5, torso_link mass / CoM, leg
     armature, force ranges, the model's joint damping 1 that damp_scale replaces).
  6. (2026-12-09) the EXTENDED plants "<plant>_x": damping relative +-10 % (worked: n3best 0.10316 -> 0.09284 .. 0.11347), w = 1 edge
     0.05 .. 0.34; encoder centres = the fit's 12 offsets, +-0.005 rad on the five determined ones and +-0.02 on the other seven, w = 1
     edge centre +-0.05, torso 0 +- 0.02; span_x = the hull; the ADR table from each: stick Fs and the four mapped groups bit for bit
     the plain plant's, + stick.viscous and the enc group; the refusals (an extended plant without the enc / stick group ADR-driven,
     dr_enc_ankle > 0 next to the enc group, an unknown group); the default adr_groups never contain enc.
Usage: python -I scripts/test_fitted_plant.py [--mujoco DIR]   (section 5's rig_args part needs numpy, else it is reported skipped)
"""
import argparse
import hashlib
import importlib.util
import json
import math
import os
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
H12 = REPO / "source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/h1_2"
DEFAULT_TABLE_MD5 = "3d3b4a5cbf5e5c42801e6c24f0a2f758"     # json.dumps(adr_ranges.table(), sort_keys=True). 3e5260c (sr1 / sr2): a2b0dcf684837c776e451aa80c295529;
# 2026-12-10 (daf16e1) the two ankle-roll stick rows moved with the re-measured friction (0.83 / 0.74 -> 1.11 / 0.99 Nm), the other 41 leaves are equal
FAILS = []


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


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def close(a, b, tol=1e-9):
    return abs(float(a) - float(b)) <= tol


def test_table(FP):
    print("1. the table, the delay, the widths, the span")
    for p, d in FP.PLANTS.items():
        v = d["values"]
        check(set(v) == {k for k, *_ in FP.MAP} and all(math.isfinite(x) for x in v.values()) and re.fullmatch(r"[0-9a-f]{32}", d["md5"]),
              f"{p}: the {len(FP.MAP)} mapped keys, finite, source {d['source']} md5 {d['md5'][:12]}")
    check(FP.rig_delay_ms(10.418633265526433) == 10.0 and FP.rig_delay_ms(9.878292713124786) == 10.0 and FP.rig_delay_ms(8.9) == 8.0
          and FP.rig_delay_ms(9.0) == 10.0, "the rig's delay: 10.42 -> floor(5.21 + 0.5) = 5 frames = 10 ms, 9.88 -> 5 frames = 10 ms "
          "(8.9 -> 8 ms, 9.0 -> 10 ms: plant_fit_cl's round half up)")
    n3, g3 = FP.narrow("n3best"), FP.narrow("g3")
    rel = 0.03 / 0.97
    c, h = n3["gain_knee"]
    check(close(c, 1.2319488354095915) and close(h, 1.2319488354095915 * rel), f"n3best knee gain {c:.4f} +- {h:.4f} (= c x 0.03 / 0.97, "
          f"{100 * rel:.2f} %): {c - h:.4f} .. {c + h:.4f}")
    check(close(g3["mass_torso"][1], 0.938754994788976 * 0.005 / 0.965) and close(g3["arm_scale"][1], 1.1067797905751249 * 0.02 / 1.10),
          f"relative half-widths: g3 torso mass +- {g3['mass_torso'][1]:.5f} (0.5 %), armature +- {g3['arm_scale'][1]:.5f} (1.8 %)")
    check(all(close(x[k][1], hw) for x in (n3, g3) for k, hw in (("delay_ms", 1.0), ("com_x", 0.003), ("com_y", 0.002), ("imu_roll", 0.001),
                                                                  ("imu_pitch", 0.0035))),
          "absolute half-widths: delay 1 ms, CoM x 3 mm, y 2 mm, IMU roll 1 mrad, pitch 3.5 mrad (sr1_stick_hist_adr5's half0)")
    check(n3["delay_ms"][0] == g3["delay_ms"][0] == 10.0, "both plants' delay centre = 10.0 ms (the rig ran 5 frames for each)")
    sp = FP.bands("span")
    ok = all(sp[k][0] <= min(FP.bands(p)[k][0] for p in FP.PLANTS) + 1e-15 and sp[k][1] >= max(FP.bands(p)[k][1] for p in FP.PLANTS) - 1e-15
             for k, *_ in FP.MAP)
    tight = all(any(close(sp[k][0], FP.bands(p)[k][0], 1e-15) for p in FP.PLANTS) and any(close(sp[k][1], FP.bands(p)[k][1], 1e-15) for p in FP.PLANTS)
                for k, *_ in FP.MAP)
    check(ok and tight, "span = the hull of the two narrow bands, per parameter (contains both, each end one plant's end)")
    check(sp["gain_knee"] == (g3["gain_knee"][0] - g3["gain_knee"][1], n3["gain_knee"][0] + n3["gain_knee"][1]),
          f"worked: span knee gain {sp['gain_knee'][0]:.4f} (g3's low end) .. {sp['gain_knee'][1]:.4f} (n3best's high end)")
    check(sp["arm_scale"] == FP.bands("n3best")["arm_scale"] == FP.bands("g3")["arm_scale"] and sp["delay_ms"] == (9.0, 11.0),
          "a parameter equal in both plants (armature 1.1068, delay 10 ms) has span = its narrow band")
    check(sp["com_y"][0] < 0.0 < sp["com_y"][1] and sp["imu_roll"][0] < 0.0 < sp["imu_roll"][1],
          f"the two plants' lateral terms have opposite signs: span com_y {sp['com_y'][0]*1e3:+.1f} .. {sp['com_y'][1]*1e3:+.1f} mm, imu_roll "
          f"{sp['imu_roll'][0]*1e3:+.2f} .. {sp['imu_roll'][1]*1e3:+.2f} mrad")


def test_adr_table(FP, RA):
    print("2. the ADR table the gene builds from each plant")
    legs = RA.LEG_JOINTS
    grp = {j: ("gain_hip" if "_hip_" in j else "gain_knee" if "_knee" in j else "gain_ankle") for j in legs}
    for name in [n for n in FP.names() if not FP.is_ext(n)]:      # the extended plants: section 6
        t = RA.table(RA.GROUPS, FP.merge(name, None, RA.GROUPS))
        b = FP.bands(name)
        r6 = lambda x: round(float(x), 6)
        g_ok = all(t["gain"][j][:2] == [r6(b[grp[j]][0]), r6(b[grp[j]][1])] for j in legs)
        d_ok = t["delay"]["delay_steps"][:2] == [r6(b["delay_ms"][0] / 5.0), r6(b["delay_ms"][1] / 5.0)]
        c_ok = all(t["com"][p][:2] == [r6(b[k][0]), r6(b[k][1])] for k, p in (("com_x", "com_x"), ("com_y", "com_y"), ("mass_torso", "mass")))
        m_ok = all(t["misc"]["armature:" + j][:2] == [r6(b["arm_scale"][0]), r6(b["arm_scale"][1])] for j in legs) \
            and all(t["misc"][p][:2] == [r6(b[p][0]), r6(b[p][1])] for p in ("imu_roll", "imu_pitch"))
        nest = all(e[2] <= e[0] <= e[1] <= e[3] for gt in t.values() for e in gt.values())
        st = t["stick"]["left_knee_joint"]
        check(g_ok and d_ok and c_ok and m_ok and nest and st[:2] == [round(1.97 * 0.9, 6), round(1.97 * 1.1, 6)],
              f"{name}: 12 leg joints' gain on their group's band (knee {t['gain']['left_knee_joint'][:2]}, hip roll "
              f"{t['gain']['right_hip_roll_joint'][:2]}, ankle roll {t['gain']['left_ankle_roll_joint'][:2]}), delay steps "
              f"{t['delay']['delay_steps'][:2]}, com {t['com']['com_x'][:2]} / {t['com']['com_y'][:2]} / mass {t['com']['mass'][:2]}, armature "
              f"{t['misc']['armature:left_knee_joint'][:2]}, IMU {t['misc']['imu_roll'][:2]} / {t['misc']['imu_pitch'][:2]}; nested; the stick "
              f"group untouched (left knee 1.97 Nm x 0.9 .. 1.1, centre 'side')")
    t = RA.table(RA.GROUPS, FP.merge("g3", None, RA.GROUPS))
    check(t["misc"]["imu_roll"][2] == round(FP.bands("g3")["imu_roll"][0], 6) and t["gain"]["left_knee_joint"][2:] == [0.8, 1.3]
          and t["delay"]["delay_steps"][2:] == [0.0, 3.0],
          f"w = 1 = the s8 full range, widened only where the band leaves it (g3 IMU roll lo1 {t['misc']['imu_roll'][2]} < -0.005); knee 0.8 .. "
          "1.3, delay 0 .. 3 steps")


def test_unchanged(FP, RA):
    print("3. nothing old moved")
    md5 = hashlib.md5(json.dumps(RA.table(), sort_keys=True).encode()).hexdigest()
    check(md5 == DEFAULT_TABLE_MD5, f"the default five-group table: md5 {md5[:12]} = the pinned {DEFAULT_TABLE_MD5[:12]} (3e5260c's + the 2026-12-10 ankle-roll rows)")
    F = RA.DEFAULTS["gain"]["full"]
    one = RA.table(("gain",))
    per = RA.table(("gain",), {"gain": {"centre": {k: 0.97 for k in F}, "half0": {k: 0.03 for k in F}}})
    check(one == per and one["gain"]["left_knee_joint"] == [0.94, 1.0, 0.8, 1.3] and one["gain"]["left_hip_yaw_joint"] == [0.94, 1.0, 0.94, 1.15],
          "one gain number = the same number per regex, bit for bit (knee 0.94 .. 1.00 -> 0.80 .. 1.30, hip -> 0.94 .. 1.15)")
    check(refused(RA.table, ("gain",), {"gain": {"centre": {".*_knee_joint": 1.2}}})
          and refused(RA.table, ("gain",), {"gain": {"centre": {**{k: 1.0 for k in F}, ".*_torso_joint": 1.0}}}),
          "a per-regex gain centre naming other regexes than the full range's three is refused")


def test_refusals(FP, RA):
    print("4. the gene's refusals")
    check(refused(FP.merge, "n4ap", None, RA.GROUPS) and refused(FP.bands, "stock"), "an unknown plant is refused")
    check(refused(FP.merge, "g3", None, ("stick", "gain", "delay", "com")), "a plant group not ADR-driven (misc) is refused")
    check(refused(FP.merge, "n3best", {"delay": {"centre_ms": 9.0}}, RA.GROUPS)
          and refused(FP.merge, "span", {"com": {"centre": {"com_y": 0.0}}}, RA.GROUPS),
          "a key the plant sets given in adr_ranges too (sr1_stick_hist_adr5's delay centre_ms 9.0; a CoM y centre) is refused")
    m = FP.merge("g3", {"delay": {"full_ms": (0.0, 12.0)}, "stick": {"half0": 0.2}}, RA.GROUPS)
    t = RA.table(RA.GROUPS, m)
    check(m["delay"]["full_ms"] == (0.0, 12.0) and t["delay"]["delay_steps"] == [1.8, 2.2, 0.0, 2.4] and t["stick"]["left_knee_joint"][0] == round(1.97 * 0.8, 6),
          "a key the plant does not set is kept (delay full 0 .. 12 ms -> hi1 2.4 steps; stick half0 0.2)")
    pv = FP.provenance("span")
    check(FP.provenance("g3") == {"name": "g3", "plant": "g3", "source": FP.PLANTS["g3"]["source"], "md5": FP.PLANTS["g3"]["md5"]}
          and [x["plant"] for x in pv["of"]] == list(FP.PLANTS), "provenance: the plant, its file and md5 (span: both)")


def test_mujoco(FP, root: Path):
    print(f"5. against the MuJoCo side ({root})")
    sim = root / "mujoco_sim"
    if not sim.is_dir():
        print("  skipped: no MuJoCo repo here (a training host)")
        return
    md5 = lambda p: hashlib.md5(p.read_bytes()).hexdigest()
    raw = {}
    for p, d in FP.PLANTS.items():
        f = sim / d["source"]
        J = json.loads(f.read_text())
        raw[p] = J["best"]["params"] if "best" in J else J["params"]
        same = all(raw[p][k] == v for k, v in d["values"].items())
        check(md5(f) == d["md5"] and same, f"{p}: {d['source']} md5 {md5(f)[:12]} = the table's; the {len(d['values'])} copied values = the file's bit for bit")
        same_x = all(raw[p][k] == v for k, v in FP.EXT_VALUES[p].items())
        check(same_x, f"{p}: the {len(FP.EXT_VALUES[p])} extended values (damp_scale {FP.EXT_VALUES[p]['damp_scale']:.5f}, 12 encoder offsets) "
              "= the file's bit for bit")
        keys = set(raw[p])
        mapped = {k for k, *_ in FP.MAP}
        ext = {k for k, *_ in FP.EXT_MAP}
        orphan = sorted(k for k in keys - mapped - ext if FP.unmapped_reason(k) is None)
        both = sorted(k for k in keys & (mapped | ext) if FP.unmapped_reason(k) is not None)
        check(not orphan and not both and ext <= keys and not (mapped & ext),
              f"{p}: all {len(keys)} keys accounted ({len(keys & mapped)} mapped, {len(keys & ext)} mapped when extended, "
              f"{len(keys - mapped - ext)} unmapped with a reason){'; orphans ' + str(orphan) if orphan else ''}"
              f"{'; mapped AND unmapped ' + str(both) if both else ''}")
    try:
        import numpy  # noqa: F401
    except ImportError:
        print("  skipped: plant_fit_cl.rig_args needs numpy")
        return
    F = load(sim / "tools/plant_fit_cl.py", "plant_fit_cl")
    stock_rx = [rx for rx, why in FP.UNMAPPED if why.startswith("at its stock value")][0]
    for p in FP.PLANTS:
        off = {k: v for k, v in raw[p].items() if re.fullmatch(stock_rx, k) and v != F.STOCK[k]}
        check(not off, f"{p}: every key filed as 'stock in both' is at plant_fit_cl.STOCK ({sum(bool(re.fullmatch(stock_rx, k)) for k in raw[p])} keys)"
              + (f"; OFF STOCK {off}" if off else ""))
        pv, rr = F.rig_args(F.load_params(str(sim / FP.PLANTS[p]["source"])), "t", 1.0)
        a = dict(zip(rr[0::2], rr[1::2]))
        b = {x.split("=", 1)[0] if x.startswith("--") and "=" in x else x: x.split("=", 1)[1] if x.startswith("--") and "=" in x else None for x in pv}
        pvd = dict(zip(pv[1::2], pv[2::2]))
        v = FP.PLANTS[p]["values"]
        gain = [float(x) for x in a["--gain"].split(",")]
        com = [float(x) for x in b["--torso-com"].split(",")]
        imu = [float(x) for x in b["--imu-rp"].split(",")]
        mass = dict(kv.split("=") for kv in pvd["--mass"].split(","))
        check(gain == [round(v[k], 4) for k in ("gain_hip", "gain_knee", "gain_ankle")]
              and 2.0 * int(a["--delay"]) == FP.narrow(p)["delay_ms"][0]
              and com == [round(v["com_x"], 5), round(v["com_y"], 5)] and imu == [round(v["imu_roll"], 6), round(v["imu_pitch"], 6)]
              and float(mass["torso"]) == round(v["mass_torso"], 5) and float(mass["legs"]) == 1.0
              and pvd["--armature-scale"] == f"legs={v['arm_scale']:.4f}",
              f"{p}: the rig's flags carry the mapped numbers: --gain {a['--gain']} (hips, knees, ankles), --delay {a['--delay']} frames "
              f"({2 * int(a['--delay'])} ms), --torso-com {b['--torso-com']}, --mass {pvd['--mass']}, --armature-scale {pvd['--armature-scale']}, "
              f"--imu-rp {b['--imu-rp']}")
        x = FP.EXT_VALUES[p]
        ev = F.enc_vec(F.load_params(str(sim / FP.PLANTS[p]["source"])))
        order = [k for k, *_ in FP.EXT_MAP[1:]]
        check(pvd["--damp"] == f"legs={x['damp_scale']:.4f}" and [float(e) for e in ev[:12]] == [x[k] for k in order]
              and not any(ev[12:]) and order == list(F.ENC) and [FP.ENC_JOINT[k] for k in order] == list(FP.RA.LEG_JOINTS),
              f"{p}: the extended numbers the rig runs: --damp {pvd['--damp']} (the 12 leg joints), plant_fit_cl.enc_vec = the 12 offsets "
              "in motor order 0..11 (= adr_ranges.LEG_JOINTS' order), 0 on the other 15 joints")
    body = root / "unitree_robots/h1_2" / Path(FP.MJ_BASE["source"]).name
    x = ET.parse(body).getroot()
    tl = x.find(".//body[@name='torso_link']/inertial")
    jt = {j.get("name"): j for j in x.iter("joint")}
    sides = [f"{s}_{n}_joint" for s in ("left", "right") for n in FP.MJ_BASE["armature"]]
    arm_ok = all(float(jt[j].get("armature")) == FP.MJ_BASE["armature"][j.split("_", 1)[1][:-6]] for j in sides)
    eff_ok = all([float(e) for e in jt[j].get("actuatorfrcrange").split()] == [-FP.MJ_BASE["effort"][j.split("_", 1)[1][:-6]],
                                                                             FP.MJ_BASE["effort"][j.split("_", 1)[1][:-6]]] for j in sides)
    check(md5(body) == FP.MJ_BASE["md5"] and float(tl.get("mass")) == FP.MJ_BASE["torso_mass"]
          and tuple(float(s) for s in tl.get("pos").split()) == FP.MJ_BASE["torso_com"] and arm_ok and eff_ok,
          f"the MuJoCo body {body.name} = MJ_BASE: md5 {md5(body)[:12]}, torso_link {tl.get('mass')} kg at ({tl.get('pos')}), the 12 leg "
          "joints' armature and force ranges")
    dj = x.find(".//default/joint")
    own = [j for j in sides if jt[j].get("damping") is not None]
    check(dj is not None and float(dj.get("damping")) == 1.0 and not own,
          f"the MuJoCo body's joint damping = the default class's {dj.get('damping') if dj is not None else None} Nm s/rad on every leg joint "
          "(none sets its own): the value damp_scale REPLACES (plant_variant.py --damp)")


def test_ext(FP, RA):
    print("6. the extended plants (damping + encoder centres)")
    G = RA.GROUPS + ("enc",)
    n3, g3 = FP.narrow_ext("n3best"), FP.narrow_ext("g3")
    check(set(FP.EXT_VALUES) == set(FP.PLANTS) and all(set(v) == {k for k, *_ in FP.EXT_MAP} and all(math.isfinite(x) for x in v.values())
                                                         for v in FP.EXT_VALUES.values())
          and set(FP.ENC_JOINT.values()) == set(RA.LEG_JOINTS) and set(FP.ENC_DETERMINED) <= set(FP.ENC_JOINT),
          f"both plants: damp_scale + 12 encoder offsets, finite; the 12 offsets name the 12 leg joints; determined = {FP.ENC_DETERMINED}")
    c, h = n3["damp_scale"]
    check(close(c, 0.10315906283006034) and close(h, 0.10315906283006034 * 0.10) and close(g3["damp_scale"][1], 0.14801387811932648 * 0.10),
          f"damping relative +-10 %: n3best {c:.5f} +- {h:.5f} = {c - h:.5f} .. {c + h:.5f}, g3 {g3['damp_scale'][0]:.5f} +- {g3['damp_scale'][1]:.5f}")
    check(all(n3[k][1] == (0.005 if k in FP.ENC_DETERMINED else 0.02) for k in FP.ENC_JOINT) and all(n3[k] == g3[k] for k in FP.ENC_JOINT),
          "encoder half-widths 0.005 rad (the five determined) / 0.02 rad (the other seven), the same centres in both plants")
    sx = FP.ext_bands("span_x")
    check(sx["damp_scale"] == (n3["damp_scale"][0] - n3["damp_scale"][1], g3["damp_scale"][0] + g3["damp_scale"][1])
          and all(sx[k] == FP.ext_bands("n3best_x")[k] for k in FP.ENC_JOINT),
          f"span_x = the hull: damping {sx['damp_scale'][0]:.5f} (n3best's low end) .. {sx['damp_scale'][1]:.5f} (g3's high end), the "
          "encoder bands = each plant's (equal centres)")
    r6 = lambda v: round(float(v), 6)
    for name in ("n3best", "g3", "span"):
        tx = RA.table(G, FP.merge(name + "_x", None, G))
        tp = RA.table(RA.GROUPS, FP.merge(name, None, RA.GROUPS))
        e = FP.ext_bands(name + "_x")
        same = all(tx[g] == tp[g] for g in ("gain", "delay", "com", "misc")) and {k: v for k, v in tx["stick"].items() if k != RA.VISCOUS} == tp["stick"]
        visc = tx["stick"][RA.VISCOUS] == [r6(e["damp_scale"][0]), r6(e["damp_scale"][1]), 0.05, 0.34]
        enc = all(tx["enc"][FP.ENC_JOINT[k]] == [r6(e[k][0]), r6(e[k][1]), r6(0.5 * sum(e[k]) - 0.05), r6(0.5 * sum(e[k]) + 0.05)]
                  for k in FP.ENC_JOINT) and tx["enc"]["torso_joint"] == [-0.02, 0.02, -0.05, 0.05] and len(tx["enc"]) == 13
        check(same and visc and enc and RA.VISCOUS not in tp["stick"],
              f"{name}_x: stick Fs + gain / delay / com / misc = {name}'s table bit for bit; stick.viscous {tx['stick'][RA.VISCOUS]}; enc 13 "
              f"joints (right ankle roll {tx['enc']['right_ankle_roll_joint']}, left knee {tx['enc']['left_knee_joint']}, torso "
              f"{tx['enc']['torso_joint']}); the plain plant has no viscous parameter")
    check(refused(FP.merge, "n3best_x", None, RA.GROUPS) and refused(FP.merge, "g3_x", None, ("gain", "delay", "com", "misc", "enc"))
          and refused(FP.merge, "span_x", {"enc": {"half1": 0.03}}, G) and refused(FP.ext_bands, "g3"),
          "refused: an extended plant without the enc (or the stick) group ADR-driven; a key it sets given in adr_ranges too; ext_bands of "
          "a plain plant")
    check(refused(RA.check_settings, G, None, {"dr_enc_ankle": 0.55}, None, False)
          and not refused(RA.check_settings, G, None, {"dr_enc_ankle": 0.0}, None, False)
          and not refused(RA.check_settings, RA.GROUPS, None, {"dr_enc_ankle": 0.55}, None, False)
          and refused(RA.check_settings, RA.GROUPS + ("enx",), None, {}, None, False) and refused(RA.table, ("enx",)),
          "the enc group next to s8's dr_enc_ankle 0.55 is refused (0 is fine; without the enc group dr_enc_ankle stays as before); an "
          "unknown group is refused")
    check("enc" not in RA.GROUPS and RA.ALL_GROUPS == RA.GROUPS + ("enc",) and RA.DEFAULTS["stick"][RA.VISCOUS] is None
          and "extended" not in FP.provenance("n3best") and FP.provenance("g3_x")["extended"],
          "the default adr_groups are the five of before (no enc), the default stick group has no viscous parameter, a plain plant's "
          "provenance as before; an extended one names its extension")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mujoco", default=os.path.expanduser("~/Projects/robot_projects/repos/unitree_mujoco"))
    a = ap.parse_args()
    FP = load(H12 / "fitted_plants.py", "fitted_plants")
    RA = FP.RA
    test_table(FP)
    test_adr_table(FP, RA)
    test_unchanged(FP, RA)
    test_refusals(FP, RA)
    test_mujoco(FP, Path(a.mujoco))
    test_ext(FP, RA)
    print("ALL PASS" if not FAILS else f"{len(FAILS)} FAIL:\n  " + "\n  ".join(FAILS))
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
