"""sim2real options on the s8 gene in ONE call (2026-12-08, wave sr1): an s8 parent's levers + stick friction + ADR + observation history.
The option genes were written apart, each wrapping study_s8 itself (stick_env_cfg.study_s8_stick, adr_env_cfg.study_s8_adr,
s8_hist_env_cfg.study_s8_hist), so two of them cannot be called on one cfg. This file only chains them; it adds no term of its own.

    study_s8_sr(cfg, **s8 levers)                                               = study_s8(cfg, **s8 levers): every option OFF
    study_s8_sr(cfg, stick=True, stick_centre="pair_mean", **s8 levers)         + stick friction, band x0.7-1.3 about the L/R mean
    study_s8_sr(cfg, history_length=5, **s8 levers)                             + the policy's last 5 frames (90 -> 450 inputs)
    study_s8_sr(cfg, stick=True, adr=True, adr_groups=("stick",), **s8 levers)  stick friction whose band ADR widens (w 0 -> 1)
    study_s8_sr(cfg, stick=True, stick_centre="side", adr=True, adr_plant="g3", **s8 levers with dr_gain / dr_delay / dr_com / dr_misc 0)
                                                                                (2026-12-09) gain / delay / CoM / armature / IMU bands centred
                                                                                on a fitted plant ("n3best", "g3", "span"; fitted_plants.py),
                                                                                friction the gantry's per side
    study_s8_sr(cfg, stick=True, adr=True, ..., adr_rule="quantile")           (2026-12-09) the ADR gate's quantile pass rule (adr_env_cfg's
                                                                                doc); the default adr_rule="rho" = the rule of every row before
    study_s8_sr(cfg, stick=True, ..., stick_load=True)                         (2026-12-10) + load-dependent friction Fs = Fs0 + mu |tau_m|
                                                                                on the hip pitch / roll joints, every physics step, on the
                                                                                stick / ADR base (stick_env_cfg.gene_stick_load); also
                                                                                stick_load_band / _read / _period. Off = every row before

ORDER: the plant first, through the chain adr_env_cfg already builds (study_s8 -> stick gene -> ADR), the observation history last.
gene_obs_history only sets observations.policy.history_length / flatten_history_dim; ADR's misc group swaps a policy term's func, never
its name, so the history gene's term-name check holds after it.

ONE FRICTION LAW: with stick ON (a fixed band, or ADR over the stick group) s8's Coulomb lever dr_fric is set to 0 and the change is
printed; the stick genes refuse the two laws together (stick_env_cfg._check_plant, adr_ranges.check_settings). The size of what goes:
s8_t41's dr_fric 0.07 draws Fs ~ U(0, 0.07 x 4.0) = 0 .. 0.28 Nm at hip roll; the stick band there is 1.62 x (0.7 .. 1.3) = 1.13 .. 2.11 Nm.

Job line (the queue's edit_raw), the s8 levers passed through unchanged:
    __import__("unitree_rl_lab.tasks.locomotion.robots.h1_2.sr_env_cfg", fromlist=["x"]).study_s8_sr(self, <s8 levers>, stick=True, ...)
"""
from . import adr_ranges as RA
from .adr_env_cfg import study_s8_adr
from .s8_env_cfg import study_s8
from .s8_hist_env_cfg import gene_obs_history
from .stick_env_cfg import study_s8_stick

OPTION_PREFIXES = ("stick_", "adr_")


def study_s8_sr(cfg, stick: bool = False, history_length: int = 1, adr: bool = False, **kw):
    """study_s8 + stick friction (stick, stick_* keywords) + ADR (adr, adr_* keywords) + observation history (history_length).
    kw = the study_s8 levers and the option genes' stick_* / adr_* keywords; an option's keyword with the option OFF is refused."""
    s8 = {k: v for k, v in kw.items() if not k.startswith(OPTION_PREFIXES)}
    opt = {k: v for k, v in kw.items() if k.startswith(OPTION_PREFIXES)}
    for on, prefix in ((stick, "stick_"), (adr, "adr_")):
        stray = sorted(k for k in opt if k.startswith(prefix))
        assert on or not stray, f"[sr] {stray} given with {prefix[:-1]}=False: drop them or switch the option on"
    if stick and float(s8.get("dr_fric", 0.0)) > 0.0:
        print(f"[sr] stick friction ON: s8's Coulomb lever dr_fric {float(s8['dr_fric']):g} -> 0 (one friction law)", flush=True)
        s8["dr_fric"] = 0.0
    if adr:
        if "stick" in tuple(opt.get("adr_groups", RA.GROUPS)):
            assert stick, "[sr] ADR over the stick group IS stick friction: give stick=True"
        elif not stick:
            opt["stick_scale"] = 0.0             # study_s8_adr builds on study_s8_stick, whose band is ON by default
        study_s8_adr(cfg, adr=True, **s8, **opt)
    elif stick:
        study_s8_stick(cfg, **s8, **opt)
    else:
        study_s8(cfg, **s8)
    gene_obs_history(cfg, history_length)
    print(f"[sr] options: stick {bool(stick)}{' ' + str(opt) if opt else ''}, ADR {bool(adr)}, history {int(history_length)}", flush=True)
