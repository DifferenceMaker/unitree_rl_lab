"""study s10 (2026-12-14, parent and aims of 2026-12-15, levers of 2026-12-16): RAISE A LEG FIRST, THEN MOVE -- at a slow command from
standstill, step before leaning -- and, second, SIDEWAYS PRECISION on the right side (its overshoot). Design: S10_DESIGN.md (aspired-isaac-lab
scripts/study/; section 12 = the decisions of 2026-12-16), space space_s10.yaml. The study maximises J_s10 = S6 + 6 x s_lean + 4 x s_side
(Exam #6 unchanged; the two terms in [0, 1] = s10_objective.py; the weights 6 / 4, confirmed 2026-12-16, live only in the space's
`objective` block); the top settings are confirmed at two more seeds, as in s9.

PARENT = s9_t33 (s9_t33_2026-12-11 @200945; decision 2026-12-15: the robot's winner, CURRENT_LOCOMOTION on MM) = study_s9(its seven
levers) warm-started from sr1_stick_hist_adr_2026-12-08. study_s10 FIRST re-applies that recipe (Rule 36: terms do not travel with a
checkpoint) through s9_env_cfg.study_s9 with the parent's seven values, so study_s10 with every keyword at its default builds the parent's
job exactly (lineage: 0 of 1788 env.yaml keys differ from the milestone's). Switching the parent = editing S10_PARENT and the re-opened s9
centres of P0 (REOPENED, asserted equal to the parent's values at import).

LEVERS (default = the parent, no term touched; mechanisms, measurements and worked numbers: mdp/s10.py and S10_DESIGN.md):
  step_w         + stepping_reward: step_w per second of stepping under a slow linear command (a real swing in the air, or within
                 0.375 s of a real touchdown, fading to 0 over a pause of 0.375 -> 0.75 s): lifting a foot t s earlier after a command
                 from standstill earns step_w x t                                                  exam: low_step_s, low_start_miss, low_fwd_gain
  lean_w         + lean_before_step: lean_w per deg and second of tilt risen over the quiet-stand reference beyond 1 deg, both feet
                 down, x the stance weight, under a slow linear command (negative)                            exam: low_lean_rise_deg
  support_blend  track_lin_vel_xy's moving-row window error moved toward the FEET's mean velocity over one stride (the support's
                 progress), 0 = the parent                                                                     exam: low_lean_rise_deg, low_start_miss
  rate_slow / energy_slow / caps_slow   s9's step prices in the slow band, re-opened about the parent's values (decision 2026-12-14:
                 the step's costs stay levers)                                                                 exam: low_step_s, low_start_miss, low_back_gain
  yaw_win_s      (confirmed 2026-12-16) s9's yaw window (track_ang_vel_z, track_yaw, track_yaw_l1 graded on the mean yaw-rate error of
                 the last yaw_win_s seconds) re-opened about the parent's 0.0458 s, range 0 .. 0.10 s. In env steps of 0.02 s: below
                 0.03 s = off = per-step grading (1), the parent's 0.0458 = 2, 0.10 = 5. Over the 52 s9 trials without a fall it ranks
                 with the right side's |gain - 1| (Spearman +0.44) and with S6 (+0.50) (lever_sensitivity_s10rows.txt)
                                                                                                     objective: s10_side_right; exam: low_wz_weak_gain
  adr_wmax       (new 2026-12-16) s9's world lever re-opened about the parent's 0.2771, range 0 .. 0.28: the ADR's widest stick-friction
                 band, half-width 0.10 + 0.40 w of each joint's centre (0.2771 = x0.79 .. x1.21). Below 0.005 = off = the sr1 parent's
                 world: the old (rho) pass rule AND the band pinned at x0.90 .. x1.10 (w_max 0, gene_adr_off below). Over the 52 s9
                 trials it ranks with the right side's |gain - 1| at Spearman +0.35; on the robot the sr1 parent (adr_wmax 0, per-step
                 yaw) had a mean sideways |1 - gain| of 0.19 against s9_t33's 0.50       objective: s10_side_right; exam: low_vy_weak_gain
THE WARM-START TRAP (part B of 2026-12-16): every trial restores the parent's ADR state (train.py -> mdp/adr.py restore_from_infos), and
s9_t33's checkpoint carries stick w 0.2771. AdrState.load_state_dict clamps the restored width into [w_min, w_max] of THIS run's settings:
with the quantile rule (adr_wmax >= 0.005) w_max = the lever, so 0.15 restores as 0.15; but study_s9 below 0.005 builds the rho rule with
the default w_max 1.0, which keeps the restored 0.2771 (the sr1 parent's own run never widened: w 0 throughout). gene_adr_off sets the
ADR event's w_max to 0 there, so the restore clamps to 0 and the band is the sr1 parent's from the first step (mdp/adr.py and the s9 gene
untouched).
FROZEN at the parent's value: lin_win_s 0.196 (s9's main gain; support_blend acts on the same term), width_slow 0.968 (s9 screen: rank
correlation -0.03 with J, -0.05 with the lean row).
"""
from isaaclab.managers import RewardTermCfg as RewTerm

from unitree_rl_lab.tasks.locomotion import mdp
from unitree_rl_lab.tasks.locomotion.mdp import s9 as S9
from unitree_rl_lab.tasks.locomotion.mdp import s10 as S10

from .s9_env_cfg import ADR_OFF, WIN_OFF_S, study_s9

# the four s9 confirmation candidates = milestone_checkpoints/<milestone>/overrides.json's study_s9 line (read 2026-12-14)
S9_CANDIDATES = {
    "s9_t47": dict(milestone="s9_t47_2026-12-12", it=200750, levers=dict(lin_win_s=0.5364, yaw_win_s=0.0349, rate_slow=0.9757,
                   energy_slow=0.6792, caps_slow=0.8296, width_slow=0.6929, adr_wmax=0.3516)),
    "s9_t54": dict(milestone="s9_t54_2026-12-12", it=200945, levers=dict(lin_win_s=0.2921, yaw_win_s=0.0051, rate_slow=0.5195,
                   energy_slow=0.2453, caps_slow=0.9019, width_slow=1.0, adr_wmax=0.0)),
    "s9_t33": dict(milestone="s9_t33_2026-12-11", it=200945, levers=dict(lin_win_s=0.196, yaw_win_s=0.0458, rate_slow=0.7824,
                   energy_slow=0.4298, caps_slow=0.9593, width_slow=0.968, adr_wmax=0.2771)),
    "s9_t57": dict(milestone="s9_t57_2026-12-12", it=200945, levers=dict(lin_win_s=0.2841, yaw_win_s=0.003, rate_slow=0.5117,
                   energy_slow=0.2269, caps_slow=0.8974, width_slow=0.9944, adr_wmax=0.0)),
}
S10_PARENT = "s9_t33"                     # decision 2026-12-15: the robot's winner (CURRENT_LOCOMOTION on MM); was the placeholder s9_t47
PARENT = S9_CANDIDATES[S10_PARENT]
FROZEN = ("lin_win_s", "width_slow")
STEP_COSTS = ("rate_slow", "energy_slow", "caps_slow")
# the s9 levers s10 re-opens about the parent's value: the step costs (decision 2026-12-14) + the two side levers, the yaw window and the
# ADR's widest stick-friction band (decisions 2026-12-16)
REOPENED = STEP_COSTS + ("yaw_win_s", "adr_wmax")
# P0 is a literal (the study driver reads it); the re-opened s9 centres = the parent's values (asserted below)
P0 = dict(step_w=0.0, lean_w=0.0, support_blend=0.0, rate_slow=0.7824, energy_slow=0.4298, caps_slow=0.9593, yaw_win_s=0.0458,
          adr_wmax=0.2771)
RANGE = dict(step_w=(0.0, 4.0), lean_w=(-5.0, 0.0), support_blend=(0.0, 1.0), rate_slow=(0.3, 1.0), energy_slow=(0.0, 1.0),
             caps_slow=(0.25, 1.0), yaw_win_s=(0.0, 0.10), adr_wmax=(0.0, 0.28))
ADR_EVENT = "adr"           # the ADR reset event study_s9 adds (adr_env_cfg.EVENT); its params.settings build the AdrState (mdp/adr.get_adr)
ADR_HALF0, ADR_HALF1 = 0.10, 0.50     # the stick group's half-widths at w = 0 / 1 (adr_ranges.DEFAULTS["stick"]): half = 0.10 + 0.40 w
W_OFF = 0.01                # |step_w|, |lean_w| below this = no term added
BLEND_OFF = 0.005           # support_blend below this = the parent's tracking term untouched
LEAN_ALLOW_DEG = 1.0        # the quiet stand's own tilt change over 1 s, p90 0.98 deg (measured 2026-12-14)
FEET_WIN_S = S10.S10_FEET_WIN_S
W_TRACK = 8.3361            # the parent's track_lin_vel_xy weight (asserted)
TERM_STEP, TERM_LEAN = "s10_stepping", "s10_lean_before_step"

assert all(abs(P0[k] - PARENT["levers"][k]) <= 1e-9 for k in REOPENED), \
    f"[s10] P0's re-opened s9 centres {[P0[k] for k in REOPENED]} are not the parent {S10_PARENT}'s {[PARENT['levers'][k] for k in REOPENED]}"
assert set(FROZEN) | set(REOPENED) == set(PARENT["levers"]) and not set(FROZEN) & set(REOPENED), "[s10] FROZEN + REOPENED = s9's seven levers"


def _same(a, b) -> bool:
    return abs(float(a) - float(b)) <= 1e-9 * max(1.0, abs(float(b)))


def _check(name: str, v) -> float:
    lo, hi = RANGE[name]
    assert lo <= float(v) <= hi, f"[s10] {name} {v} outside [{lo}, {hi}]"
    return float(v)


def _step_dt(cfg) -> float:
    return float(cfg.sim.dt) * int(cfg.decimation)


def _need_air_time(cfg) -> None:
    """the stance state reads current_air_time AND last_air_time of the feet: the contact sensor must track air time"""
    cs = getattr(getattr(cfg, "scene", None), "contact_forces", None)
    assert cs is not None and bool(getattr(cs, "track_air_time", False)), "[s10] scene.contact_forces must track air time"


def gene_support_blend(cfg, blend: float):
    """track_lin_vel_xy -> s10's blend kernel: the parent's function, params and weight, + blend toward the feet's mean velocity"""
    t = getattr(cfg.rewards, "track_lin_vel_xy", None)
    windowed = PARENT["levers"]["lin_win_s"] >= WIN_OFF_S
    want = S9.track_lin_vel_xy_split_mean if windowed else mdp.track_lin_vel_xy_split
    assert t is not None and t.func is want and _same(t.weight, W_TRACK), \
        f"[s10] rewards.track_lin_vel_xy = the parent's {want.__name__} at {W_TRACK} underneath, got {getattr(t, 'func', None)}"
    assert "blend" not in t.params, "[s10] rewards.track_lin_vel_xy already blended"
    if not windowed:                                    # a per-step parent: a one-step window is its kernel bit for bit
        t.params["window_s"] = _step_dt(cfg)
    t.func = S10.track_lin_vel_xy_split_mean_blend
    t.params.update(blend=float(blend), source="feet", src_window_s=FEET_WIN_S)
    print(f"[s10] support_blend {float(blend):g}: rewards.track_lin_vel_xy's moving error = (1 - {float(blend):g}) x the base's mean over "
          f"{t.params['window_s']:g} s + {float(blend):g} x the feet's mean over {FEET_WIN_S:g} s (one stride); standing rows untouched", flush=True)


def adr_half(w: float) -> float:
    """the stick band's half-width (a share of each joint's centre) at ADR width w"""
    return ADR_HALF0 + float(w) * (ADR_HALF1 - ADR_HALF0)


def gene_adr_off(cfg):
    """adr_wmax below ADR_OFF: study_s9 left the sr1 parent's ADR (the rho rule, w_max 1.0, w from 0). Pin w_max to 0, so a warm start's
    restored width (s9_t33's checkpoint: stick 0.2771) is clamped to 0 by AdrState.load_state_dict and the band stays x0.90 .. x1.10 (the
    sr1 parent's own run never widened). Without this the rho rule would keep training at the restored width (module doc)."""
    ev = getattr(cfg.events, ADR_EVENT, None)
    assert ev is not None and "settings" in ev.params, f"[s10] events.{ADR_EVENT} (the ADR over the stick group) underneath"
    st = ev.params["settings"]
    assert st.get("rule", "rho") == "rho" and _same(st["w_max"], 1.0) and _same(st["w_min"], 0.0) \
        and all(_same(w, 0.0) for w in ev.params["init"].values()), \
        f"[s10] the sr1 parent's ADR underneath (rho rule, w in [0, 1] from 0), got settings {st}, init {ev.params['init']}"
    st["w_max"] = 0.0
    print(f"[s10] adr_wmax off: events.{ADR_EVENT} settings w_max 1 -> 0 (the rho rule kept): a restored stick width is clamped to 0 at the "
          f"warm start (s9_t33's checkpoint carries 0.2771 = x{1 - adr_half(0.2771):.2f} .. x{1 + adr_half(0.2771):.2f}), so the band is the sr1 "
          f"parent's x{1 - adr_half(0):.2f} .. x{1 + adr_half(0):.2f} from the first step and never widens", flush=True)


def gene_step(cfg, weight: float):
    assert getattr(cfg.rewards, TERM_STEP, None) is None, f"[s10] rewards.{TERM_STEP} exists underneath"
    _need_air_time(cfg)
    setattr(cfg.rewards, TERM_STEP, RewTerm(func=S10.stepping_reward, weight=float(weight), params={}))
    print(f"[s10] step_w {float(weight):g}: + rewards.{TERM_STEP}, {float(weight):g} per second of stepping under a slow linear command (a real "
          f"swing, air {S10.S10_LIFT_AIR_S:g}-{S10.S10_SWING_MAX_S:g} s, or < {S10.S10_SETTLE_S0:g} s since a real touchdown, fading to 0 at "
          f"{S10.S10_SETTLE_S1:g} s of standing): a first lift 0.5 s earlier earns {0.5 * float(weight):.2f}", flush=True)


def gene_lean(cfg, weight: float):
    assert getattr(cfg.rewards, TERM_LEAN, None) is None, f"[s10] rewards.{TERM_LEAN} exists underneath"
    _need_air_time(cfg)
    setattr(cfg.rewards, TERM_LEAN, RewTerm(func=S10.lean_before_step, weight=float(weight), params={"allow": LEAN_ALLOW_DEG}))
    print(f"[s10] lean_w {float(weight):g}: + rewards.{TERM_LEAN}, {float(weight):g} per deg and second of tilt over the quiet-stand reference "
          f"beyond {LEAN_ALLOW_DEG:g} deg, both feet down in a standing stance, under a slow linear command (a 2 deg rise held 1 s: "
          f"{float(weight):.2f})", flush=True)


def study_s10(cfg, step_w=P0["step_w"], lean_w=P0["lean_w"], support_blend=P0["support_blend"], rate_slow=P0["rate_slow"],
              energy_slow=P0["energy_slow"], caps_slow=P0["caps_slow"], yaw_win_s=P0["yaw_win_s"], adr_wmax=P0["adr_wmax"]):
    """the parent's job (study_s9 at the parent's seven values, the re-opened ones at the lever's value) + the s10 levers. Every keyword
    at its default = the parent's job."""
    lv = {k: _check(k, v) for k, v in dict(step_w=step_w, lean_w=lean_w, support_blend=support_blend, rate_slow=rate_slow,
                                             energy_slow=energy_slow, caps_slow=caps_slow, yaw_win_s=yaw_win_s, adr_wmax=adr_wmax).items()}
    s9_levers = dict(PARENT["levers"])
    s9_levers.update({k: lv[k] for k in REOPENED})       # s9's own mechanisms, applied by study_s9 at the lever's value
    study_s9(cfg, **s9_levers)
    print(f"[s10] the parent {S10_PARENT} ({PARENT['milestone']} @{PARENT['it']}) re-applied: study_s9 with "
          f"{', '.join(f'{k} {v:g}' for k, v in s9_levers.items())} (frozen: {', '.join(FROZEN)})", flush=True)
    if lv["yaw_win_s"] < WIN_OFF_S:                      # study_s9 left the yaw family untouched: the sr1 parent's per-step grading
        print(f"[s10] yaw_win_s {lv['yaw_win_s']:g} (< {WIN_OFF_S:g} s): track_ang_vel_z / track_yaw / track_yaw_l1 graded per env step "
              f"(the parent {S10_PARENT} grades them on the mean of {S9.window_steps(PARENT['levers']['yaw_win_s'], _step_dt(cfg))} steps)",
              flush=True)
    w0 = PARENT["levers"]["adr_wmax"]
    if lv["adr_wmax"] < ADR_OFF:                         # study_s9 built the sr1 parent's ADR (rho rule, w_max 1): pin it (module doc)
        gene_adr_off(cfg)
    elif not _same(lv["adr_wmax"], w0):                  # the quantile rule up to the lever: load_state_dict clamps the restored width
        print(f"[s10] adr_wmax {lv['adr_wmax']:g} (the parent {w0:g}): the quantile rule stopped at w {lv['adr_wmax']:g} = x"
              f"{1 - adr_half(lv['adr_wmax']):.3f} .. x{1 + adr_half(lv['adr_wmax']):.3f}; a restored stick width above it (s9_t33's "
              f"checkpoint: {w0:g}) is clamped to {lv['adr_wmax']:g} at the warm start", flush=True)
    if lv["support_blend"] >= BLEND_OFF:
        gene_support_blend(cfg, lv["support_blend"])
    if lv["step_w"] >= W_OFF:
        gene_step(cfg, lv["step_w"])
    if lv["lean_w"] <= -W_OFF:
        gene_lean(cfg, lv["lean_w"])
    off = [k for k, v in lv.items() if _same(v, P0[k]) or (k == "support_blend" and v < BLEND_OFF) or (k in ("step_w", "lean_w") and abs(v) < W_OFF)
           or (k == "yaw_win_s" and v >= WIN_OFF_S and S9.window_steps(v, _step_dt(cfg)) == S9.window_steps(P0[k], _step_dt(cfg)))]   # same ring
    print(f"[s10] levers at the parent's value: {off if off else 'none'}", flush=True)
