"""line carry, wave carry2 (2026-12-23, smoked locally, NOT enqueued): the walk that HOLDS THE ARM POSE IT WAS HANDED. Design:
aspired-isaac-lab scripts/queue/carry2/CARRY2_DESIGN.md; the terms: mdp/carry2.py (Isaac Lab) on mdp/carry2_core.py (pure torch,
scripts/test_carry2_terms.py); carry1's payload machinery: mdp/carry.py (unchanged).

Decided 2026-12-23: the object is picked up under the BALANCE policy (arms driven by the IK solver); the stack then switches to this
whole-body walk, which keeps the arms where they were handed (in front, or down at the side like a grocery bag; symmetric or not; one hand
loaded or both or none) while it walks, stops and turns -- never moving them to a fixed carry pose.

Job line (TASK Unitree-H1_2-LM7U = the parent's task; WARMSTART = the PADDED parent, scripts/carry2_surgery.py):
    edit_raw '__import__("unitree_rl_lab.tasks.locomotion.robots.h1_2.carry2_env_cfg", fromlist=["x"]).study_carry2(self)'

study_carry2 FIRST re-applies the parent's recipe (Rule 36: terms do not travel with a checkpoint): PARENTS[parent] = the gene and its
values (s10_t90 = study_s10 at its eight values, exactly gp1's). Then gene_carry2:
  1. events      - add_hand_payload (U(0, 3) kg AT the wrist link's CoM) REMOVED
                 + carry2_hold_pose FIRST among the reset events (the hold pose = the env's default arm joints; the hold bank)
                 + carry_payload (carry1's offsets r ~ U(0.05, 0.15) m past the wrist yaw joint) right before events.adr
                 ~ adr: func -> carry2.adr_reset_hold (AdrStateHold), groups + carry2_load (the per-hand load FRACTION, [0, rho0, 0, 1]),
                   settings w_max -> 1 with per-group caps w_cap {stick: the parent's 0.2101, carry2_load: load_cap} and the hold gate
                 ~ curriculum.adr: func -> carry2.adr_gate_hold (the curriculum runs BEFORE the reset events, so it is the term that creates
                   env.adr; the parent's adr_gate would build a plain AdrState from settings it cannot read)
                 ~ reset_pose_bank: carry1's bank start with the arms at the (per-env) default + the bank's noise
                 + carry2_count (interval, every step): the hold gate's per-step error, the proof lines
  2. action      ArmGravityFFEncJointPositionAction -> carry2.Carry2ArmFFJointPositionAction (carry1's payload-blind arm feed-forward,
                 the offset = the per-env default at every reset)
  3. observations policy + carry2_hold_x / _out / _z LAST (2 per frame x 5 frames: 450 -> 480); critic + carry_payload_mass (x 0.25),
                 carry_payload_offset (x 10), carry2_hold_x / _out / _z LAST (120 -> 130). New columns = the padded checkpoint's ZERO weights.
  4. rewards     + carry2_hold (w_hold x mean_h exp(-(e_h / sigma)^2)) + carry2_still (-w_still x sum_h |v_h|^2, the grip point's velocity in
                 the torso frame: the sway cost, 2026-12-23); the parent's 62 terms untouched (Rule 26: none removed or re-weighted at the
                 warm start; upright_bonus keeps std 0.05 -- CARRY2_DESIGN.md d)
REFUSED: a parent other than the one PARENTS describes (each assumption asserted in _check_parent), an unknown lever, a mix that does not
sum to 1, a load row whose floor is not 0.
"""
from __future__ import annotations

import dataclasses
import math

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg

from unitree_rl_lab.tasks.locomotion.mdp import adr as ADR
from unitree_rl_lab.tasks.locomotion.mdp import carry as CA
from unitree_rl_lab.tasks.locomotion.mdp import carry2 as C2M
from unitree_rl_lab.tasks.locomotion.mdp import carry2_core as C2
from unitree_rl_lab.tasks.locomotion.mdp.lm7h import reset_from_pose_bank_hold
from unitree_rl_lab.tasks.locomotion.mdp.lm7j import ARM_FF_JOINTS
from unitree_rl_lab.tasks.locomotion.mdp.lm7l import ArmGravityFFEncJointPositionAction

from .s9_env_cfg import BANK as S9_BANK
from .s10_env_cfg import study_s10

PARENTS = {
    # name: (gene, its keyword values, milestone, iteration). Values = milestone_checkpoints/<milestone>/overrides.json (read 2026-12-23).
    "s10_t90": (study_s10, dict(step_w=3.1805, lean_w=-3.6879, support_blend=0.2325, rate_slow=0.5675, energy_slow=0.2961,
                                caps_slow=0.8007, yaw_win_s=0.0333, adr_wmax=0.2101), "s10_t90_2026-12-19", 204944),
}
P0 = dict(w_hold=2.0, sigma=C2.SIGMA_HOLD, w_still=C2.W_STILL, feat_on=1.0, gate_on=1.0, hold_tol=C2.HOLD_TOL, p_one=C2.P_ONE, p_none=C2.P_NONE, p_sym=C2.P_SYM,
          mix_front=C2.MIX[0], mix_side=C2.MIX[1], mix_nominal=C2.MIX[2], mix_bank=C2.MIX[3], eta=C2.ETA, m_abs=C2.M_ABS,
          rho0=C2.LOAD_TABLE[1], load_cap=1.0, bank_seed=0.0)
RANGE = dict(w_hold=(0.0, 10.0), sigma=(0.01, 0.10), w_still=(0.0, 50.0), feat_on=(0.0, 1.0), gate_on=(0.0, 1.0), hold_tol=(0.01, 0.10), p_one=(0.0, 0.6),
             p_none=(0.0, 0.3), p_sym=(0.0, 1.0), mix_front=(0.0, 1.0), mix_side=(0.0, 1.0), mix_nominal=(0.0, 1.0), mix_bank=(0.0, 1.0),
             eta=(0.5, 1.0), m_abs=(1.0, 10.0), rho0=(0.05, 1.0), load_cap=(0.0, 1.0), bank_seed=(0.0, 1e6))
SWITCHES = ("feat_on", "gate_on")
W_OFF = 0.01                                  # |w_hold| / |w_still| below this = the term is not added
BANK_N = 65536
PARENT_ARMS = {".*_shoulder_pitch_joint": 0.4, ".*_elbow_pitch_joint": 0.3}
PARENT_PAYLOAD = {"mass_distribution_params": (0.0, 3.0), "operation": "add", "body_names": ".*_wrist_yaw_link"}
OFFSET_RANGE, SPHERE_R = C2.R_RANGE, 0.03
MASS_SCALE, OFFSET_SCALE = 0.25, 10.0         # carry1's critic scales


def _check(name: str, v) -> float:
    lo, hi = RANGE[name]
    assert lo <= float(v) <= hi, f"[carry2] {name} {v} outside [{lo}, {hi}]"
    if name in SWITCHES:
        assert float(v) in (0.0, 1.0), f"[carry2] {name} is a switch (0 or 1), got {v}"
    return float(v)


def _func_path(f) -> str:
    return f"{f.__module__}:{f.__name__}"


def _obs_names(grp) -> list:
    return [k for k, v in grp.__dict__.items() if isinstance(v, ObsTerm)]


def _check_parent(cfg):
    """every assumption gene_carry2 makes about the cfg study_s10 built"""
    E = cfg.events
    adr = getattr(E, "adr", None)
    assert adr is not None and adr.func is ADR.adr_reset and list(adr.params["groups"]) == ["stick"], \
        f"[carry2] the walk's ADR (events.adr = mdp/adr.adr_reset over the stick group) underneath, got {adr}"
    st = adr.params["settings"]
    assert st.get("rule") == "quantile" and 0.0 < float(st["w_max"]) < 1.0, f"[carry2] the quantile rule capped at adr_wmax underneath, got {st}"
    assert getattr(E, CA.EVENT, None) is None and getattr(E, C2M.EVENT_POSE, None) is None and getattr(E, C2M.EVENT_COUNT, None) is None, \
        "[carry2] a carry event exists underneath"
    hp = getattr(E, "add_hand_payload", None)
    assert hp is not None and hp.mode == "reset" and tuple(hp.params["mass_distribution_params"]) == PARENT_PAYLOAD["mass_distribution_params"] \
        and hp.params["operation"] == PARENT_PAYLOAD["operation"] and hp.params["asset_cfg"].body_names == PARENT_PAYLOAD["body_names"], \
        f"[carry2] the parent's add_hand_payload (U(0, 3) kg add on .*_wrist_yaw_link, reset) underneath, got {hp}"
    resets = [n for n, t in vars(E).items() if t is not None and getattr(t, "mode", None) == "reset"]
    assert resets[-1] == "adr", f"[carry2] events.adr must be the last reset event, got {resets}"
    rr = getattr(E, "reset_robot_joints", None)
    assert rr is not None and tuple(rr.params["position_range"]) == (1.0, 1.0), f"[carry2] reset_robot_joints = default x 1 underneath, got {rr}"
    rb = getattr(E, "reset_pose_bank", None)
    assert rb is not None and rb.func is reset_from_pose_bank_hold and rb.params["bank"] == S9_BANK, \
        f"[carry2] lm7h's bank reset on the s9 balance bank underneath, got {rb}"
    a = cfg.actions.JointPositionAction
    assert a.class_type is ArmGravityFFEncJointPositionAction and a.arm_gravity_ff and a.use_default_offset, \
        f"[carry2] the parent's ArmGravityFFEncJointPositionAction (arm ff on, default offset) underneath, got {a.class_type}"
    ub = cfg.rewards.upright_bonus
    assert ub is not None and float(ub.params["std"]) == 0.05, f"[carry2] upright_bonus std 0.05 underneath, got {ub}"
    jd = cfg.rewards.joint_deviation_arms
    assert jd is not None and _func_path(jd.func) == "isaaclab.envs.mdp.rewards:joint_deviation_l1", \
        f"[carry2] joint_deviation_arms (L1 to the default) underneath, got {jd}"
    ad = cfg.rewards.arm_adduct
    assert ad is not None and float(ad.params["q_safe_left"]) >= C2.ADDUCT_MAX and float(ad.params["q_safe_right"]) >= C2.ADDUCT_MAX, \
        f"[carry2] arm_adduct's free band >= the sampler's {C2.ADDUCT_MAX} rad underneath, got {ad}"
    for t in ("carry2_hold", "carry2_still"):
        assert getattr(cfg.rewards, t, None) is None, f"[carry2] rewards.{t} exists underneath"
    cur = getattr(cfg.curriculum, "adr", None)
    assert cur is not None and cur.func is ADR.adr_gate and cur.params.get("event_term_name", "adr") == "adr", \
        f"[carry2] curriculum.adr = mdp/adr.py adr_gate on events.adr underneath, got {cur}"
    cnt = getattr(E, "adr_count", None)
    assert cnt is not None and cnt.func is ADR.adr_count and cnt.mode == "interval", f"[carry2] events.adr_count (interval) underneath, got {cnt}"
    jp = cfg.scene.robot.init_state.joint_pos
    arm = {k: v for k, v in jp.items() if any(s in k for s in ("shoulder", "elbow", "wrist"))}
    assert arm == PARENT_ARMS, f"[carry2] the parent's arm defaults {PARENT_ARMS} underneath, got {arm}"
    for g, hist in (("policy", 5), ("critic", None)):
        grp = getattr(cfg.observations, g)
        names = _obs_names(grp)
        assert names[-1] == "velocity_commands" and grp.history_length == hist, \
            f"[carry2] observations.{g}: last term velocity_commands, history {hist} (the padded columns), got {names}, {grp.history_length}"
    other = [n for n, t in vars(E).items() if t is not None and getattr(t, "mode", None) == "reset" and n != "add_hand_payload"
             and (getattr(t.func, "__name__", "") in ("randomize_rigid_body_mass", "randomize_rigid_body_com") or "com_mass" in getattr(t.func, "__name__", ""))]
    assert not other, f"[carry2] another reset-time mass / CoM writer {other}: the payload writer's PhysX cache would overwrite it"


def _reorder_events(E, first_reset: str, before_adr: str, last: str):
    """rebuild events' attribute order (= the event manager's order): first_reset becomes the first reset event, before_adr sits right
    before adr, last goes to the very end"""
    items = [(n, t) for n, t in vars(E).items()]
    for n, _ in items:
        delattr(E, n)
    named = dict(items)
    order = [n for n, _ in items if n not in (first_reset, before_adr, last)]
    i_first = next(i for i, n in enumerate(order) if named[n] is not None and getattr(named[n], "mode", None) == "reset")
    order.insert(i_first, first_reset)
    order.insert(order.index("adr"), before_adr)
    order.append(last)
    for n in order:
        setattr(E, n, named[n])


def gene_carry2(cfg, lv: dict):
    _check_parent(cfg)
    mix = (lv["mix_front"], lv["mix_side"], lv["mix_nominal"], lv["mix_bank"])
    assert abs(sum(mix) - 1.0) < 1e-6, f"[carry2] the family mix {mix} must sum to 1"
    assert lv["p_one"] + lv["p_none"] <= 1.0, (lv["p_one"], lv["p_none"])

    # 1. events
    E = cfg.events
    delattr(E, "add_hand_payload")
    setattr(E, C2M.EVENT_POSE, EventTerm(func=C2M.carry2_hold_pose, mode="reset", params={
        "bank_n": BANK_N, "mix": mix, "p_sym": lv["p_sym"], "balance_bank": S9_BANK, "seed": int(lv["bank_seed"]), "chunk": 2048,
        "nominal_env0": True, "feat_on": bool(lv["feat_on"]), "p_one": lv["p_one"], "p_none": lv["p_none"], "eta": lv["eta"],
        "m_abs": lv["m_abs"], "asset_cfg": SceneEntityCfg("robot")}))
    setattr(E, CA.EVENT, EventTerm(func=CA.payload_offsets_reset, mode="reset",
                                   params={"offset_range": tuple(OFFSET_RANGE), "sphere_r": SPHERE_R, "ff": "blind", "bodies": CA.BODIES}))
    setattr(E, C2M.EVENT_COUNT, EventTerm(func=C2M.carry2_count, mode="interval", interval_range_s=(0.0, 0.0), is_global_time=True,
                                          params={"command_name": "base_velocity"}))
    _reorder_events(E, C2M.EVENT_POSE, CA.EVENT, C2M.EVENT_COUNT)
    adr = E.adr
    w_stick = float(adr.params["settings"]["w_max"])
    adr.func = C2M.adr_reset_hold
    adr.params["groups"] = list(adr.params["groups"]) + [C2.LOAD_GROUP]
    adr.params["table"] = {**dict(adr.params["table"]), C2.LOAD_GROUP: {p: [0.0, lv["rho0"], 0.0, 1.0] for p in C2.LOAD_PARAMS}}
    adr.params["init"] = {**dict(adr.params["init"]), C2.LOAD_GROUP: 0.0}
    w_cap = {"stick": w_stick, C2.LOAD_GROUP: lv["load_cap"]}
    adr.params["settings"] = {**dict(adr.params["settings"]), "w_max": max(w_cap.values()), "w_cap": w_cap,
                              "hold": {"group": C2.LOAD_GROUP, "tol": lv["hold_tol"], "on": bool(lv["gate_on"])}}
    cfg.curriculum.adr.func = C2M.adr_gate_hold      # the curriculum runs before the reset events: it creates env.adr (carry2.adr_gate_hold)
    rb = E.reset_pose_bank
    rb.func = CA.reset_from_pose_bank_hold_arms_default
    rb.params = {**rb.params, "arm_cfg": SceneEntityCfg("robot", joint_names=list(ARM_FF_JOINTS))}
    resets = [n for n, t in vars(E).items() if t is not None and getattr(t, "mode", None) == "reset"]
    assert resets[0] == C2M.EVENT_POSE and resets[-2:] == [CA.EVENT, "adr"] and resets.index("reset_robot_joints") > 0 \
        and resets.index("reset_pose_bank") > 0, f"[carry2] reset order {resets}"

    # 2. the action
    a = cfg.actions.JointPositionAction
    kw = {f.name: getattr(a, f.name) for f in dataclasses.fields(a) if f.name != "class_type"}
    cfg.actions.JointPositionAction = C2M.Carry2ArmFFJointPositionActionCfg(**kw)

    # 3. observations, appended LAST (the obs manager concatenates in attribute order)
    P, Cr = cfg.observations.policy, cfg.observations.critic
    P.carry2_hold_x = ObsTerm(func=C2M.carry2_hold_x)
    P.carry2_hold_out = ObsTerm(func=C2M.carry2_hold_out)
    P.carry2_hold_z = ObsTerm(func=C2M.carry2_hold_z)
    Cr.carry_payload_mass = ObsTerm(func=CA.carry_payload_mass, scale=MASS_SCALE)
    Cr.carry_payload_offset = ObsTerm(func=CA.carry_payload_offset, scale=OFFSET_SCALE)
    Cr.carry2_hold_x = ObsTerm(func=C2M.carry2_hold_x)
    Cr.carry2_hold_out = ObsTerm(func=C2M.carry2_hold_out)
    Cr.carry2_hold_z = ObsTerm(func=C2M.carry2_hold_z)

    # 4. the hold income + the sway cost (a cost: the weight is -w_still on sum_h |v_h|^2, torso frame)
    if lv["w_hold"] >= W_OFF:
        cfg.rewards.carry2_hold = RewTerm(func=C2M.carry2_hold, weight=lv["w_hold"], params={"sigma": lv["sigma"]})
    if lv["w_still"] >= W_OFF:
        cfg.rewards.carry2_still = RewTerm(func=C2M.carry2_still, weight=-lv["w_still"])

    pay = ", ".join(f"{lv['w_hold'] * math.exp(-(e / lv['sigma']) ** 2):.2f}" for e in (0.0, 0.01, 0.03, 0.06))
    print(f"[carry2] events: add_hand_payload removed; {C2M.EVENT_POSE} first (hold bank {BANK_N} entries, mix front / side / nominal / bank "
          f"{mix}, symmetric {lv['p_sym']:g}, seed {int(lv['bank_seed'])}), {CA.EVENT} (r ~ U{tuple(OFFSET_RANGE)} m) before adr, "
          f"{C2M.EVENT_COUNT} every step; reset order {resets}", flush=True)
    print(f"[carry2] ADR: + {C2.LOAD_GROUP} f ~ U(0, {lv['rho0']:g} + {1 - lv['rho0']:g} w) per hand, m = f x the statics cap (eta {lv['eta']:g}, "
          f"<= {lv['m_abs']:g} kg) x the empty-hand mask (one {lv['p_one']:g}, both {lv['p_none']:g}); caps {w_cap}; hold gate "
          f"{'ON' if lv['gate_on'] else 'OFF'} at {lv['hold_tol'] * 100:g} cm", flush=True)
    print(f"[carry2] action: Carry2ArmFFJointPositionAction (payload-blind arm ff, offset = the per-env default); observations: policy + "
          f"{list(C2M.HOLD_TERMS)} ({'ON' if lv['feat_on'] else 'zeros'}; 450 -> 480), critic + carry_payload_mass x{MASS_SCALE:g}, "
          f"carry_payload_offset x{OFFSET_SCALE:g} + the hold terms (120 -> 130)", flush=True)
    print(f"[carry2] rewards: + carry2_hold {lv['w_hold']:g} x mean_h exp(-(e_h / {lv['sigma'] * 100:g} cm)^2) "
          f"{'(not added: w_hold 0)' if lv['w_hold'] < W_OFF else ''}: income per s (x step_dt per step) at 0 / 1 / 3 / 6 cm {pay}; "
          f"the parent's terms untouched (upright_bonus std 0.05)", flush=True)
    cost = ", ".join(f"{lv['w_still'] * v * v:.2f}" for v in (0.05, 0.10, 0.173, 0.30))
    print(f"[carry2] rewards: + carry2_still -{lv['w_still']:g} x sum_h |v_h|^2 (grip velocity over 80 ms, torso frame) "
          f"{'(not added: w_still 0)' if lv['w_still'] < W_OFF else ''}: cost per s at one hand 0.05 / 0.10 / 0.173 / 0.30 m/s {cost}", flush=True)


def study_carry2(cfg, parent="s10_t90", **levers):
    """the parent's job (PARENTS[parent]) + gene_carry2 at the levers (P0 for every lever not given)"""
    assert parent in PARENTS, f"[carry2] unknown parent {parent}; known {sorted(PARENTS)}"
    bad = sorted(set(levers) - set(P0))
    assert not bad, f"[carry2] unknown levers {bad} (known: {sorted(P0)})"
    lv = {k: _check(k, levers.get(k, P0[k])) for k in P0}
    gene, values, milestone, it = PARENTS[parent]
    gene(cfg, **values)
    print(f"[carry2] the parent {parent} ({milestone} @{it}) re-applied: {gene.__name__} with "
          f"{', '.join(f'{k} {v:g}' for k, v in values.items())}", flush=True)
    gene_carry2(cfg, lv)
    print(f"[carry2] levers: {', '.join(f'{k} {v:g}' for k, v in lv.items())} (at P0: "
          f"{', '.join(k for k in lv if abs(lv[k] - P0[k]) <= 1e-9) or 'none'})", flush=True)
