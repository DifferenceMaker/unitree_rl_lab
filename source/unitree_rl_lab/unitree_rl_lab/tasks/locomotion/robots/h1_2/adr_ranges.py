"""adr (2026-12-07): the RANGES of automatic domain randomisation (ADR) over the plant. PURE PYTHON (no isaaclab, no torch): the gene
(adr_env_cfg) writes the table below into the env, the unit test (scripts/test_adr.py) loads THIS file by its path -- one source for
both (the s8_ranges / stick_ranges convention).

Every group k has ONE width w_k in [0, 1] (the ADR state, mdp/adr_state.py). Every parameter p of the group has a narrow range about the
measured robot at w = 0 and a wide one at w = 1, nested (lo1 <= lo0 <= hi0 <= hi1), and both bounds move linearly with w:

    lo(w) = lo0 + w (lo1 - lo0),    hi(w) = hi0 + w (hi1 - hi0)

e.g. the left ankle pitch stick friction (measured 1.19 Nm, half-width 0.10 at w = 0 and 0.50 at w = 1): at w = 0.5 the half-width is
0.10 + 0.5 (0.50 - 0.10) = 0.30, so Fs ~ U(1.19 x 0.70, 1.19 x 1.30) = U(0.833, 1.547) Nm.

group  parameters (one draw per env; per joint where the group has joints)          w = 0 (about the measured robot)        w = 1
stick  PhysX joint friction Fs (Nm), the 13 leg + torso joints                       F_j x (0.90 .. 1.10)                    F_j x (0.50 .. 1.50)
       F_j = stick_ranges.MEASURED (gantry 2026-12-07; centre "side" = each side's own value, "pair_mean" = the L/R mean)
gain   actuator kp AND kd x g, the 12 leg joints (s8's dr_gain mechanism)            0.97 +- 0.03 = 0.94 .. 1.00             s8's full range, widened
       centre 0.97 = the measured reported / commanded torque 0.94-1.02                                                      to contain w = 0: hip
                                                                                                                             0.94-1.15, knee 0.80-1.30,
                                                                                                                             ankle 0.80-1.10
delay  command delay d (physics steps of 5 ms, fractional; s8's actuator)            7.5 +- 1.0 ms = 1.3 .. 1.7 steps        0 .. 15 ms = 0 .. 3 steps
       centre 7.5 ms (measured 6.6-9.2 ms)
com    torso_link CoM shift x / y (m, its frame), mass (and inertia) scale           x 0.015 +- 0.003, y 0 +- 0.002,         s8's full range: x 0 .. 0.03,
       centres = the middle of s8's ranges (fits x +0.013-0.015, mass 0.956-0.966;  mass 0.965 +- 0.005                     y -0.01 .. 0.01,
       y stays centred on 0 as in s8: a mirror-symmetric distribution, the fits' y +0.003-0.007 is not imposed)            mass 0.93 .. 1.00
misc   leg armature scale (12 joints, PhysX); IMU mount roll / pitch (rad, seen by   armature 1.10 +- 0.02, roll 0 +- 0.001,  s8's full range: armature
       the POLICY only; s8's mechanism). Centres = the middle of s8's ranges         pitch -0.0175 +- 0.0035                 1.0-1.2, roll +-0.005,
       (fits armature 1.107, pitch -0.0185..-0.0176; roll centred on 0 as in s8)                                             pitch -0.035 .. 0

Every centre / half-width / full range is a gene keyword (adr_env_cfg.study_s8_adr(adr_ranges={group: {key: value}})); the keys and their
defaults are DEFAULTS below. The gain centre and half-width are one number for all 12 leg joints (the default) OR, since 2026-12-09, a
{joint regex: number} over exactly the full range's three regexes (hip / knee / ankle: a fitted plant's per-group motor gain,
fitted_plants.py); one number gives the same table as before, bit for bit. The encoder band is NOT one of the five default groups: it
keeps its own ladder (s8's dr_enc_ankle, lm7t's per-joint ladder) unless a row names the EXTRA group below.

EXTRA (2026-12-09, never in the default adr_groups; an extended fitted plant, fitted_plants "<plant>_x", requires them):
stick  + "viscous": PhysX joint viscous friction (Nm s/rad) of the 12 leg joints,     DEFAULTS stick.viscous None = no such parameter
         one value per env (passive damping, MuJoCo's joint damping)                  (the stick table exactly as before)
enc    encoder zero offset (rad) of the 13 leg + torso joints = env.encoder_offset      centre +- half0 per joint     centre +- half1
       (mdp/dr.py: the policy observes q + e, its target is applied - e); REPLACES the trunk's encoder event and ladder
       (adr_env_cfg._prepare_plant), refused with s8's dr_enc_ankle > 0
"""
import importlib.util
import os
import re

try:                                                    # inside the package (the gene)
    from . import s8_ranges as R8
    from . import stick_ranges as RS
except ImportError:                                     # loaded by path (the tests)
    def _load(name):
        spec = importlib.util.spec_from_file_location(name, os.path.join(os.path.dirname(os.path.abspath(__file__)), f"{name}.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    R8 = _load("s8_ranges")
    RS = _load("stick_ranges")

GROUPS = ("stick", "gain", "delay", "com", "misc")
EXTRA_GROUPS = ("enc",)                                  # module doc, EXTRA: only when a row names them
ALL_GROUPS = GROUPS + EXTRA_GROUPS
SIDES = ("lo", "hi")
S8_LEVER = {"gain": "dr_gain", "delay": "dr_delay", "com": "dr_com", "misc": "dr_misc", "enc": "dr_enc_ankle"}   # the s8 scale each group replaces
LEG_JOINTS = tuple(j for j in RS.LEGS_TORSO if j != "torso_joint")                      # the 12 leg joints (exact names)
ARM_PREFIX = "armature:"
VISCOUS = "viscous"                                      # the stick group's damping parameter (mdp/adr.py reads the same name)

DEFAULTS = {
    "stick": {"centre": "side", "half0": 0.10, "half1": 0.50, VISCOUS: None},
    "enc": {"centre": {j: 0.0 for j in RS.LEGS_TORSO}, "half0": {j: 0.02 for j in RS.LEGS_TORSO}, "half1": 0.05},
    "gain": {"centre": 0.97, "half0": 0.03, "full": dict(R8.GAIN_FULL)},
    "delay": {"centre_ms": 7.5, "half0_ms": 1.0, "full_ms": (0.0, 15.0)},
    "com": {"centre": {"com_x": 0.015, "com_y": 0.0, "mass": 0.965},
            "half0": {"com_x": 0.003, "com_y": 0.002, "mass": 0.005},
            "full": {"com_x": tuple(R8.COM_FULL["x"]), "com_y": tuple(R8.COM_FULL["y"]), "mass": tuple(R8.MASS_FULL)}},
    "misc": {"centre": {"armature": 1.10, "imu_roll": 0.0, "imu_pitch": -0.0175},
             "half0": {"armature": 0.02, "imu_roll": 0.001, "imu_pitch": 0.0035},
             "full": {"armature": tuple(R8.ARM_FULL), "imu_roll": tuple(R8.IMU_FULL["roll"]), "imu_pitch": tuple(R8.IMU_FULL["pitch"])}},
}
FLOOR = {"stick": 0.0, "gain": 1e-3, "delay": 0.0, "mass": 1e-3, "armature": 1e-3}     # physical lower limits of lo1


def _r(x: float) -> float:
    return round(float(x), 6)


def _nested(c: float, h0: float, full: tuple) -> list:
    """[lo0, hi0, lo1, hi1]: c +- h0 at w = 0, the full range at w = 1 widened (where needed) to contain the w = 0 range"""
    lo0, hi0 = c - h0, c + h0
    return [_r(lo0), _r(hi0), _r(min(float(full[0]), lo0)), _r(max(float(full[1]), hi0))]


def _per_regex(v, regex: str, regexes) -> float:
    """a gain centre / half-width: one number for every leg joint, or {joint regex: number} naming exactly the full range's regexes"""
    if isinstance(v, dict):
        assert set(v) == set(regexes), f"[adr] gain: per-regex values {sorted(v)} must name exactly the full range's regexes {sorted(regexes)}"
        return float(v[regex])
    return float(v)


def merged(overrides: dict | None = None) -> dict:
    """DEFAULTS with the gene's adr_ranges overrides (one level deep per group; unknown groups / keys refused)"""
    out = {g: {k: (dict(v) if isinstance(v, dict) else v) for k, v in d.items()} for g, d in DEFAULTS.items()}
    for g, d in (overrides or {}).items():
        assert g in DEFAULTS, f"[adr] adr_ranges: unknown group {g!r} (one of {GROUPS})"
        for k, v in d.items():
            assert k in DEFAULTS[g], f"[adr] adr_ranges[{g!r}]: unknown key {k!r} (one of {sorted(DEFAULTS[g])})"
            if isinstance(DEFAULTS[g][k], dict) and g != "gain":
                bad = set(v) - set(DEFAULTS[g][k])
                assert not bad, f"[adr] adr_ranges[{g!r}][{k!r}]: unknown entries {sorted(bad)}"
                out[g][k].update(v)
            else:
                out[g][k] = dict(v) if isinstance(v, dict) else v
    return out


def group_table(group: str, spec: dict, dt: float = 0.005) -> dict:
    """{parameter: [lo0, hi0, lo1, hi1]} of one group (module doc). dt = the physics step (s) for the delay in steps."""
    if group == "stick":
        h0, h1 = float(spec["half0"]), float(spec["half1"])
        assert 0.0 <= h0 <= h1 < 1.0, f"[adr] stick half-widths 0 <= half0 <= half1 < 1, got {h0}, {h1}"
        out = {j: [_r(f * (1 - h0)), _r(f * (1 + h0)), _r(f * (1 - h1)), _r(f * (1 + h1))] for j, f in RS.centre_table(spec["centre"]).items()}
        v = spec.get(VISCOUS)
        if v is not None:                                # the leg joints' viscous damping (module doc, EXTRA); None = the table as before
            assert set(v) == {"centre", "half0", "full"}, f"[adr] stick.{VISCOUS}: keys centre / half0 / full, got {sorted(v)}"
            out[VISCOUS] = _nested(float(v["centre"]), float(v["half0"]), tuple(v["full"]))
        return out
    if group == "enc":
        h1 = float(spec["half1"])
        out = {}
        for j in RS.LEGS_TORSO:
            c, h0 = float(spec["centre"][j]), float(spec["half0"][j])
            assert 0.0 <= h0 <= h1, f"[adr] enc {j}: 0 <= half0 {h0} <= half1 {h1}"
            out[j] = [_r(c - h0), _r(c + h0), _r(c - h1), _r(c + h1)]
        return out
    if group == "gain":
        out = {}
        for j in LEG_JOINTS:
            hit = [r for r in spec["full"] if re.fullmatch(r, j)]
            assert len(hit) == 1, f"[adr] gain: joint {j} matched by {hit} of {list(spec['full'])} (exactly one regex per leg joint)"
            c, h0 = (_per_regex(spec[k], hit[0], spec["full"]) for k in ("centre", "half0"))
            out[j] = _nested(c, h0, spec["full"][hit[0]])
        return out
    if group == "delay":
        ms = 1e3 * float(dt)
        lo1, hi1 = (float(x) / ms for x in spec["full_ms"])
        return {"delay_steps": _nested(float(spec["centre_ms"]) / ms, float(spec["half0_ms"]) / ms, (lo1, hi1))}
    if group == "com":
        return {p: _nested(spec["centre"][p], spec["half0"][p], spec["full"][p]) for p in ("com_x", "com_y", "mass")}
    if group == "misc":
        arm = _nested(spec["centre"]["armature"], spec["half0"]["armature"], spec["full"]["armature"])
        out = {ARM_PREFIX + j: list(arm) for j in LEG_JOINTS}
        for p in ("imu_roll", "imu_pitch"):
            out[p] = _nested(spec["centre"][p], spec["half0"][p], spec["full"][p])
        return out
    raise AssertionError(f"[adr] unknown group {group!r}")


def table(groups=GROUPS, overrides: dict | None = None, dt: float = 0.005) -> dict:
    """{group: {parameter: [lo0, hi0, lo1, hi1]}} for the ADR groups, checked (check_table)"""
    assert set(groups) <= set(ALL_GROUPS), f"[adr] unknown groups {sorted(set(groups) - set(ALL_GROUPS))} (one of {ALL_GROUPS})"
    spec = merged(overrides)
    t = {g: group_table(g, spec[g], dt) for g in groups}
    check_table(t)
    return t


def check_table(t: dict):
    """nested ranges (lo1 <= lo0 <= hi0 <= hi1) and the physical floors (friction >= 0, gain / mass / armature > 0, delay >= 0)"""
    for g, ps in t.items():
        for p, (lo0, hi0, lo1, hi1) in ps.items():
            assert lo1 <= lo0 <= hi0 <= hi1, f"[adr] {g}.{p}: not nested lo1 {lo1} <= lo0 {lo0} <= hi0 {hi0} <= hi1 {hi1}"
            key = "armature" if p.startswith(ARM_PREFIX) else ("mass" if p == "mass" else g)
            if key in FLOOR:
                assert lo1 >= FLOOR[key], f"[adr] {g}.{p}: lo1 {lo1} below the physical floor {FLOOR[key]}"


def bounds(entry, w: float) -> tuple:
    """(lo(w), hi(w)) of one [lo0, hi0, lo1, hi1] entry"""
    lo0, hi0, lo1, hi1 = (float(x) for x in entry)
    w = float(w)
    return lo0 + w * (lo1 - lo0), hi0 + w * (hi1 - hi0)


SETTINGS = dict(p_boundary=0.25, rho=0.85, n_buffer=256, t_hi=0.9, t_lo=0.6, delta=0.05, w_min=0.0, w_max=1.0, nominal_window=1024)
T_HI_MIN = 0.9          # the widen gate never below 90 % pass (decision 2026-12-07: a band widens only where the policy succeeds)

# THE PASS RULE (2026-12-09): "rho" (the default, unchanged) = time-out AND q >= rho x q_nom; "quantile" = time-out AND q's residual
# from the nominal fit q ~ a f_s + b (1 - f_s) >= the q_pct quantile of the nominal residuals (mdp/adr_state.py's doc). ref_n = the
# nominal episodes the fit and the quantile are taken over: 2048 (measured on sr1_stick_hist_adr: SE of r05 0.0022, of the nominal pass
# probability 0.005, against the 256-buffer's own sqrt(0.05 x 0.95 / 256) = 0.014; ~42 iterations to fill at 8192 envs x 60 s episodes).
# q_pct in [0.05, 0.08]: below 0.05 the test loosens toward "did not fall" (a back door around the 90 % gate); at 0.10 a nominal episode
# passes only 0.90 x 0.994 < 0.9 and the gate is shut again by construction.
RULES = ("rho", "quantile")
RULE_SETTINGS = dict(rule="rho", q_pct=0.05, ref_n=2048)
Q_PCT_RANGE = (0.05, 0.08)


def rule_settings(rule: str = "rho", q_pct: float = 0.05, ref_n: int = 2048) -> dict:
    """the pass rule's entries of events.adr.params.settings: {} for the default "rho" (so every env.yaml written before 2026-12-09 is
    unchanged byte for byte), {rule, q_pct, ref_n} for "quantile". Refused: an unknown rule, q_pct / ref_n moved with the rho rule, q_pct
    outside Q_PCT_RANGE, ref_n < 256."""
    assert rule in RULES, f"[adr] adr_rule {rule!r}: one of {RULES}"
    if rule == "rho":
        assert float(q_pct) == RULE_SETTINGS["q_pct"] and int(ref_n) == RULE_SETTINGS["ref_n"], \
            f"[adr] adr_q_pct / adr_ref_n ({q_pct}, {ref_n}) belong to adr_rule='quantile'"
        return {}
    assert Q_PCT_RANGE[0] <= float(q_pct) <= Q_PCT_RANGE[1], f"[adr] adr_q_pct {q_pct} outside {Q_PCT_RANGE} (see RULE_SETTINGS)"
    assert int(ref_n) >= 256, f"[adr] adr_ref_n {ref_n} < 256: the reference quantile too noisy"
    return dict(rule="quantile", q_pct=float(q_pct), ref_n=int(ref_n))


def check_settings(groups, init: dict | None, s8_scales: dict, stick_scale, stick_band_given: bool, **st) -> tuple:
    """the gene's refusals; -> (groups tuple, init dict over the groups). s8_scales = {dr_*: value} as given to the gene, stick_scale =
    the stick gene's scale as given (None = not given)."""
    groups = tuple(groups)
    assert groups, "[adr] adr_groups is empty: use adr=False for no ADR"
    assert len(set(groups)) == len(groups) and set(groups) <= set(ALL_GROUPS), f"[adr] adr_groups {groups}: distinct names from {ALL_GROUPS}"
    p = {**SETTINGS, **st}
    assert set(p) == set(SETTINGS), f"[adr] unknown settings {sorted(set(p) - set(SETTINGS))}"
    assert 0.0 < float(p["p_boundary"]) < 1.0, f"[adr] p_boundary in (0, 1) (the nominal envs are the gate's reference), got {p['p_boundary']}"
    assert 0.0 < float(p["rho"]) <= 1.5, f"[adr] rho in (0, 1.5], got {p['rho']}"
    assert int(p["n_buffer"]) >= 1 and int(p["nominal_window"]) >= 1, "[adr] n_buffer, nominal_window >= 1"
    assert 0.0 <= float(p["t_lo"]) < float(p["t_hi"]) <= 1.0, f"[adr] 0 <= t_lo < t_hi <= 1, got {p['t_lo']}, {p['t_hi']}"
    assert float(p["t_hi"]) >= T_HI_MIN, f"[adr] t_hi {p['t_hi']} < {T_HI_MIN}: the 90 % widen gate is a standing decision (2026-12-07)"
    assert 0.0 < float(p["delta"]) <= 1.0, f"[adr] delta in (0, 1], got {p['delta']}"
    assert 0.0 <= float(p["w_min"]) <= float(p["w_max"]) <= 1.0, f"[adr] 0 <= w_min <= w_max <= 1, got {p['w_min']}, {p['w_max']}"
    init = dict(init or {})
    assert set(init) <= set(groups), f"[adr] adr_init names groups {sorted(set(init) - set(groups))} that are not ADR-driven"
    for g, w in init.items():
        assert float(p["w_min"]) <= float(w) <= float(p["w_max"]), f"[adr] adr_init[{g!r}] = {w} outside [w_min, w_max]"
    for g in groups:
        if g == "stick":
            assert stick_scale is None or float(stick_scale) == 0.0, \
                f"[adr] stick is ADR-driven AND stick_scale = {stick_scale} > 0: one friction source (drop stick_scale)"
            assert not stick_band_given, "[adr] stick is ADR-driven: its band comes from adr_ranges['stick'] (half0 / half1), not stick_band"
            assert float(s8_scales.get("dr_fric", 0.0)) == 0.0, "[adr] s8's dr_fric is a second friction law"
        else:
            lever = S8_LEVER[g]
            assert float(s8_scales.get(lever, 0.0)) == 0.0, \
                f"[adr] {g} is ADR-driven AND {lever} = {s8_scales[lever]} > 0: a group is either ADR-driven or a fixed s8 scale"
    return groups, {g: float(init.get(g, p["w_min"])) for g in groups}


def describe(t: dict, w: dict | None = None) -> str:
    """one line per group: every parameter's range at its group's w (default 0) and at w = 1"""
    out = []
    for g, ps in t.items():
        wg = float((w or {}).get(g, 0.0))
        items = []
        for p, e in ps.items():
            lo, hi = bounds(e, wg)
            items.append(f"{p.replace('_joint', '').replace(ARM_PREFIX, 'arm:')} {lo:.4g}..{hi:.4g} (w1 {e[2]:g}..{e[3]:g})")
        out.append(f"{g} @ w {wg:g}: " + ", ".join(items))
    return "\n".join(out)


if __name__ == "__main__":     # python3 adr_ranges.py [w]  -> every group's ranges at w
    import sys
    w = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0
    print(describe(table(), {g: w for g in GROUPS}))
    print(f"delay at w {w:g}: " + " .. ".join(f"{x * 5.0:.2f} ms" for x in bounds(table(("delay",))["delay"]["delay_steps"], w)))
