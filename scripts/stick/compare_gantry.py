"""robot vs sim on the gantry recordings (2026-12-07): joint_excite.analyse (imported from its path, unchanged) on every robot file and
on its simulated twin per friction law (scripts/stick/gantry_replay.py output), one row per joint and law. No Isaac needed.

Columns: triangle friction tau_c (Nm, half the up - down motor torque); the stick band = the triangle's position lag (mrad, the
position error component that flips with the direction: (tau_c + kd v) / kp); the step returns' stick band (mrad, n/a when a return
did not move); the four step rest positions about the centre (mrad); the chirp's gain / phase at its lowest band (~0.23 Hz) and near
1 Hz; the fitted natural frequency / damping. ACCEPTANCE (the stick law): triangle friction within 15 % and stick band within 30 % of
the robot on every joint.

LOAD-DEPENDENT friction (2026-12-10, gantry_replay.py --set hip_load): the recordings' directory comes from replay.json ("rec_dir";
a replay without it = the 2026-12-07 set; --rec_dir overrides); runs of one joint about several centres are named <joint>@<centre>.
When the triangles report a load, table 4 prints per run the robot's and each law's load (the torque with the friction term taken
out) and tau_c on the samples where the joint MOVES the commanded way (joint_excite's moving read, the one the 2026-12-10 fit used),
and per joint and source the fit tau_c = tau_0 + mu |load| over its runs (joint_excite.mu_across, the same fit as --analyse).

    python scripts/stick/compare_gantry.py <replay dir> [--laws none s8 physx bristle] [--json out.json] [--rec_dir <dir>]
"""
import argparse
import importlib.util
import json
import math
import os

import numpy as np

JE_PATH = os.path.expanduser("~/Projects/robot_projects/repos/Aspired_Robot_Project/MovementModule/Utils/joint_excite.py")
REC_DIR = os.path.expanduser("~/robot_recordings/gantry_2026-12-07")     # a replay.json without "rec_dir" (before 2026-12-10)
TOL_FRIC, TOL_STICK = 0.15, 0.30


def load_je(path=JE_PATH):
    spec = importlib.util.spec_from_file_location("joint_excite", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def metrics(r):
    t, f, fr = r["triangle"] or {}, r["fit"] or {}, r["frf"]
    rests = {}
    for e in r["steps"]:
        key = f"{e.get('from', 0):+.2f}>{e.get('target_off', 0):+.2f}" if e.get("moved") else f"edge{e['edge']}"
        rests[e["edge"]] = (e["rest"] - r["centre"]) * 1e3 if e.get("moved") else None
    g0 = p0 = g1 = p1 = f0 = f1 = None
    if fr and fr["f"]:
        fa = np.asarray(fr["f"])
        i1 = int(np.argmin(np.abs(np.log(fa / 1.0))))
        f0, g0, p0 = fr["f"][0], fr["gain"][0], fr["phase_deg"][0]
        f1, g1, p1 = fr["f"][i1], fr["gain"][i1], fr["phase_deg"][i1]
    return {"tau_c": t.get("tau_c_nm"), "lag_mrad": None if t.get("stick_rad") is None else t["stick_rad"] * 1e3,
            "step_stick_mrad": None if r["stick_rad"] is None else r["stick_rad"] * 1e3, "rests_mrad": rests,
            "f_lo": f0, "gain_lo": g0, "phase_lo": p0, "f_1hz": f1, "gain_1hz": g1, "phase_1hz": p1,
            "fn_hz": f.get("fn_hz"), "zeta": f.get("zeta"), "K": f.get("K"), "delay_ms": f.get("delay_ms"),
            "fit_fric": f.get("tau_c_nm"), "swing": r.get("swing_max"),
            "tau_c_mov": t.get("tau_c_moving_nm"), "load": t.get("tau_load_nm"), "moving_share": t.get("moving_share")}


def rel(a, b):
    return None if a is None or b is None or abs(b) < 1e-12 else a / b - 1.0


def fmt(v, f="{:.2f}"):
    return "n/a" if v is None or (isinstance(v, float) and math.isnan(v)) else f.format(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("replay_dir")
    ap.add_argument("--laws", nargs="+", default=None)
    ap.add_argument("--json", default=None)
    ap.add_argument("--je", default=JE_PATH)
    ap.add_argument("--rec_dir", default=None, help="the robot recordings (default: replay.json's rec_dir, else the 2026-12-07 set)")
    a = ap.parse_args()
    je = load_je(a.je)
    info = json.load(open(os.path.join(a.replay_dir, "replay.json")))
    laws = a.laws or info["laws"]
    rec_dir = a.rec_dir or info.get("rec_dir") or REC_DIR
    print(f"robot recordings: {rec_dir}; laws {laws}")
    base = [rec.replace("joint_excite_", "").rsplit("_2026", 1)[0] for rec in info["recs"]]
    res, raw = {}, {"robot": []}                                         # raw: joint_excite.analyse per source, for mu_across
    for rec, b in zip(info["recs"], base):
        rr = je.analyse(os.path.join(rec_dir, rec))
        raw["robot"].append(rr)
        row = {"robot": metrics(rr)}
        for law in laws:
            p = os.path.join(a.replay_dir, law, rec)
            if os.path.isfile(p):
                rs = je.analyse(p)
                raw.setdefault(law, []).append(rs)
                row[law] = metrics(rs)
        name = b if base.count(b) == 1 else f"{b}@{rr['centre']:+.2f}"     # several centres of one joint (2026-12-10)
        if name in res:
            name = rec.replace("joint_excite_", "").replace(".npz", "")
        res[name] = row
    # ── table 1: friction + stick band ──
    print(f"\nTRIANGLE FRICTION tau_c (Nm) and STICK BAND = triangle position lag (mrad); [rel. error vs robot]; "
          f"acceptance |friction| <= {TOL_FRIC:.0%}, |stick| <= {TOL_STICK:.0%}")
    hdr = f"{'joint':14s} {'robot':>13s} " + " ".join(f"{l:>27s}" for l in laws)
    print(hdr)
    passes = {l: [] for l in laws}
    for name, row in res.items():
        rb = row["robot"]
        cells = []
        for l in laws:
            s = row.get(l)
            if s is None:
                cells.append(f"{'-':>27s}"); continue
            ef, es = rel(s["tau_c"], rb["tau_c"]), rel(s["lag_mrad"], rb["lag_mrad"])
            ok = ef is not None and es is not None and abs(ef) <= TOL_FRIC and abs(es) <= TOL_STICK
            passes[l].append(ok)
            cells.append(f"{fmt(s['tau_c'])} [{fmt(ef, '{:+.0%}')}] {fmt(s['lag_mrad'], '{:.1f}')} [{fmt(es, '{:+.0%}')}]{' ok' if ok else '  X'}")
        print(f"{name:14s} {fmt(rb['tau_c']):>5s} {fmt(rb['lag_mrad'], '{:.1f}'):>6s}  " + " ".join(f"{c:>27s}" for c in cells))
    print("PASS (friction within 15 % AND stick band within 30 %): " + ", ".join(f"{l} {sum(v)}/{len(v)}" for l, v in passes.items()))
    def has(k):                                                         # any run / source with a value for metric k
        vals = [m.get(k) for row in res.values() for m in row.values()]
        return any(v is not None and not (isinstance(v, dict) and all(x is None for x in v.values())) for v in vals)
    # ── table 2: steps (none in a triangle-only run, 2026-12-10) ──
    if has("rests_mrad") or has("step_stick_mrad"):
        print("\nSTEP REST POSITIONS about the centre (mrad), edges 0 -> +s, +s -> 0, 0 -> -s, -s -> 0 ('-' = the joint did not move); "
              "step stick band (mrad)")
        for name, row in res.items():
            line = f"{name:14s}"
            for src in ["robot"] + laws:
                s = row.get(src)
                if s is None:
                    continue
                rs = " ".join(f"{s['rests_mrad'].get(i):+6.1f}" if s["rests_mrad"].get(i) is not None else "     -" for i in range(4))
                line += f" | {src[:5]:5s} {rs} sb {fmt(s['step_stick_mrad'], '{:+.1f}'):>5s}"
            print(line)
    # ── table 3: chirp (none in a triangle-only run) ──
    if has("gain_lo") or has("fn_hz"):
        print("\nCHIRP: gain / phase (deg) at the lowest band and near 1 Hz; fitted natural frequency (Hz) / damping (delay from the steps)")
        for name, row in res.items():
            line = f"{name:14s}"
            for src in ["robot"] + laws:
                s = row.get(src)
                if s is None:
                    continue
                line += (f" | {src[:5]:5s} {fmt(s['gain_lo'])}/{fmt(s['phase_lo'], '{:+.0f}')} @{fmt(s['f_lo'])} "
                         f"{fmt(s['gain_1hz'])}/{fmt(s['phase_1hz'], '{:+.0f}')} fn {fmt(s['fn_hz'])} z {fmt(s['zeta'], '{:.3f}')}")
            print(line)
    # ── table 4: load-dependent friction (the triangles that report a load) ──
    fits = {}
    if any(row["robot"]["load"] is not None for row in res.values()):
        print(f"\nLOAD-DEPENDENT FRICTION: per run the load |L| (Nm, the torque with the friction term taken out) and tau_c on the "
              f"samples where the joint moves the commanded way (Nm) [rel. error vs robot]; within {TOL_FRIC:.0%} = ok")
        print(f"{'run':18s} {'robot |L| tau_c':>16s} " + " ".join(f"{l:>27s}" for l in laws))
        ok_mov = {l: [] for l in laws}
        for name, row in res.items():
            rb = row["robot"]
            cells = []
            for l in laws:
                s = row.get(l)
                if s is None:
                    cells.append(f"{'-':>27s}"); continue
                e = rel(s["tau_c_mov"], rb["tau_c_mov"])
                ok = e is not None and abs(e) <= TOL_FRIC
                ok_mov[l].append(ok)
                cells.append(f"{fmt(None if s['load'] is None else abs(s['load']), '{:.1f}')} {fmt(s['tau_c_mov'])} "
                             f"[{fmt(e, '{:+.0%}')}]{' ok' if ok else '  X'}")
            print(f"{name:18s} {fmt(None if rb['load'] is None else abs(rb['load']), '{:.1f}'):>7s} {fmt(rb['tau_c_mov']):>8s} "
                  + " ".join(f"{c:>27s}" for c in cells))
        print(f"tau_c moving within {TOL_FRIC:.0%} of the robot: " + ", ".join(f"{l} {sum(v)}/{len(v)}" for l, v in ok_mov.items()))
        fits = {src: je.mu_across(rs) for src, rs in raw.items()}
    if fits.get("robot"):                                               # a joint with two or more runs (several centres)
        print("\nFIT tau_c = tau_0 + mu |load| per joint over its runs (joint_excite.mu_across: the moving read, from 3 runs spanning 5 Nm); "
              "tau_0 Nm / mu (se) / load span Nm")
        for jn in fits["robot"]:
            line = f"{jn:24s}"
            for src in ["robot"] + laws:
                o = fits.get(src, {}).get(jn)
                if o is None:
                    continue
                span = max(x[0] for x in o["rows"]) - min(x[0] for x in o["rows"])
                line += (f" | {src[:14]:14s} " + (f"{o['tau_0']:.2f} / {o['mu']:.3f} ({fmt(o['se_mu'], '{:.3f}')}) / {span:.1f}"
                                                  if o["mu"] is not None else f"no fit: {o['why_not']}"))
            print(line)
    if a.json:
        out = dict(res)
        if fits:
            out["_mu_fit"] = {src: {jn: {k: o[k] for k in ("tau_0", "mu", "se_mu", "why_not")} for jn, o in f.items()}
                              for src, f in fits.items()}
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1, default=lambda o: None)
        print(f"\n-> {a.json}")


if __name__ == "__main__":
    main()
