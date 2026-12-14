"""CARRY (2026-12-14, wave carry1): the walk holding a box in front of it with both arms -- a NEW cfg variant on the sr1 walk gene, default
OFF (nothing calls it unless a job does). The terms: mdp/carry.py (its doc has the payload law, the ADR axis, the payload-blind feed-forward);
the unit tests: scripts/test_carry_terms.py; the scaffold (job, hypothesis, lineage, smoke): logs/carry_scaffold_2026-12-14/.

    study_carry(cfg, <the sr1 row's study_s8_sr keywords>, adr_rule="quantile")        the carry1_box4 row (every carry_* at its default)

ONE CALL = study_s8_sr(cfg, **sr keywords) (the parent sr1_stick_hist_adr's gene, unchanged) + gene_carry(cfg, carry_* keywords):

  hold pose     the robot's DEFAULT arm joint positions: shoulder pitch 0.4 -> 0.0, elbow pitch 0.3 -> 0.0, every other arm joint 0 as before
                (upper arm down, forearm straight forward). Action 0 and joint_pos_rel 0 then mean the hold pose, so the warm-started
                network sees the observation layout and values it knows and only the physics differ. Every consumer of the default
                follows it by construction (it reads asset.data.default_joint_pos): the action offset (use_default_offset), the policy's
                and the critic's joint_pos_rel, joint_deviation_arms (L1 to the default), standing_pose (all joints to the default),
                reset_robot_joints (default x 1), the deploy.yaml default_joint_pos / action offset (export_deploy_cfg reads the live env).
                Not a consumer: arm_adduct (absolute shoulder roll vs 0.06, roll default 0 unchanged), arm_motion_walking (joint velocity).
  bank start    events.reset_pose_bank -> carry.reset_from_pose_bank_hold_arms_default: the bank's legs / base / hold as before, the 14 arm
                joints at the default (+ the bank's noise) instead of the balance policy's random arm poses (carry_bank_arms="default";
                "bank" = the parent's reset)
  payload       events.add_hand_payload (U(0, 3) kg AT the wrist link's CoM) REMOVED; events.carry_payload (reset, right before events.adr)
                draws each hand's CoM offset r ~ U(carry_offset) past the wrist yaw joint; the ADR group "payload" (added to events.adr's
                groups / table / init) draws each hand's mass m ~ U(0, M(w)), M = carry_mass0[1] + w (carry_mass1[1] - carry_mass0[1])
                = 2 -> 4 kg, and writes mass + CoM + inertia of the two wrist_yaw_links
  arm ff        actions.JointPositionAction -> carry.CarryArmFFJointPositionAction (carry_ff="blind"): the arm feed-forward without the
                payload's gravity torque = the robot's and the MuJoCo rig's feed-forward; carry_ff="oracle" keeps the parent's class
                (PhysX's compensation, which holds the box for the policy)
  critic        + carry_payload_mass (x carry_mass_scale) and carry_payload_offset (x carry_offset_scale), appended LAST: 120 -> 124
                inputs (the warm start = the zero-padded critic transplant); the actor's observations unchanged
  upright       rewards.upright_bonus std 0.05 -> carry_upright_std 0.08 (a box of 2 x 4 kg at 0.3 m moves the CoM 2.8 cm = 1.9 deg of
                lean; the kernel exp(-(0.033 / std)^2) pays 0.84 at 0.08 instead of 0.65 at 0.05). Nothing else in the reward changes.

REFUSED: no ADR / no stick group underneath (the payload axis rides the walk's ADR), events.add_hand_payload not the parent's, another
reset-time mass / CoM writer (the payload writer caches PhysX's full tensors), events.adr not the last reset event, the action term not the
parent's ArmGravityFFEncJointPositionAction, upright_bonus std not 0.05, the parent's arm defaults not 0.4 / 0.3, a carry_* key unknown.

Job line (the queue's edit_raw; the parent's bank line follows it unchanged):
    __import__("unitree_rl_lab.tasks.locomotion.robots.h1_2.carry_env_cfg", fromlist=["x"]).study_carry(self, <s8 levers>, stick=True, ...)
"""
from __future__ import annotations

import dataclasses
import math

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg

from unitree_rl_lab.tasks.locomotion.mdp import adr as ADR
from unitree_rl_lab.tasks.locomotion.mdp import carry as CA
from unitree_rl_lab.tasks.locomotion.mdp.lm7h import reset_from_pose_bank_hold
from unitree_rl_lab.tasks.locomotion.mdp.lm7j import ARM_FF_JOINTS
from unitree_rl_lab.tasks.locomotion.mdp.lm7l import ArmGravityFFEncJointPositionAction

from .sr_env_cfg import study_s8_sr

PARENT_ARMS = {".*_shoulder_pitch_joint": 0.4, ".*_elbow_pitch_joint": 0.3}
CARRY_DEFAULTS = dict(
    carry_hold={".*_shoulder_pitch_joint": 0.0, ".*_elbow_pitch_joint": 0.0},
    carry_mass0=(0.0, 2.0), carry_mass1=(0.0, 4.0), carry_offset=(0.05, 0.15), carry_sphere_r=0.03,
    carry_ff="blind", carry_bank_arms="default", carry_upright_std=0.08, carry_critic=True,
    carry_mass_scale=0.25, carry_offset_scale=10.0,
)
PARENT_PAYLOAD = {"mass_distribution_params": (0.0, 3.0), "operation": "add", "body_names": ".*_wrist_yaw_link"}


def _check_parent(cfg):
    E = cfg.events
    adr = getattr(E, "adr", None)
    assert adr is not None and adr.func is ADR.adr_reset and "stick" in adr.params["groups"], \
        "[carry] the walk's ADR (events.adr with the stick group) underneath: give study_s8_sr's adr=True, adr_groups=('stick',)"
    assert CA.PAYLOAD not in adr.params["groups"] and getattr(E, CA.EVENT, None) is None, "[carry] the payload axis exists already"
    assert "com" not in adr.params["groups"], "[carry] the ADR com group writes torso masses at reset: the payload writer caches them"
    hp = getattr(E, "add_hand_payload", None)
    assert hp is not None and hp.mode == "reset" and tuple(hp.params["mass_distribution_params"]) == PARENT_PAYLOAD["mass_distribution_params"] \
        and hp.params["operation"] == PARENT_PAYLOAD["operation"] and hp.params["asset_cfg"].body_names == PARENT_PAYLOAD["body_names"], \
        f"[carry] the parent's add_hand_payload (U(0, 3) kg add on .*_wrist_yaw_link, reset) underneath, got {hp}"
    resets = [n for n, t in vars(E).items() if t is not None and t.mode == "reset"]
    assert resets[-1] == "adr", f"[carry] events.adr must be the last reset event (the payload offsets go right before it), got {resets}"
    a = cfg.actions.JointPositionAction
    assert a.class_type is ArmGravityFFEncJointPositionAction and a.arm_gravity_ff, \
        f"[carry] the parent's ArmGravityFFEncJointPositionAction with the arm ff on underneath, got {a.class_type}"
    ub = cfg.rewards.upright_bonus
    assert ub is not None and float(ub.params["std"]) == 0.05, f"[carry] upright_bonus std 0.05 underneath, got {ub}"
    jp = cfg.scene.robot.init_state.joint_pos
    arm = {k: v for k, v in jp.items() if any(s in k for s in ("shoulder", "elbow", "wrist"))}
    assert arm == PARENT_ARMS, f"[carry] the parent's arm defaults {PARENT_ARMS} underneath, got {arm}"
    C = cfg.observations.critic
    terms = [k for k, v in C.__dict__.items() if isinstance(v, ObsTerm)]
    assert terms[-1] == "velocity_commands" and C.history_length is None, f"[carry] the parent's critic (last term velocity_commands), got {terms}"


def _other_mass_writers(cfg) -> list:
    out = []
    for n, t in vars(cfg.events).items():
        if t is None or t.mode != "reset":
            continue
        name = getattr(t.func, "__name__", type(t.func).__name__)
        if name in ("randomize_rigid_body_mass", "randomize_rigid_body_com") or "com_mass" in name:
            out.append(n)
    return out


def gene_carry(cfg, carry_hold: dict, carry_mass0: tuple, carry_mass1: tuple, carry_offset: tuple, carry_sphere_r: float, carry_ff: str,
               carry_bank_arms: str, carry_upright_std: float, carry_critic: bool, carry_mass_scale: float, carry_offset_scale: float):
    """the carry changes on a cfg that study_s8_sr built (module doc)"""
    _check_parent(cfg)
    assert carry_ff in ("blind", "oracle") and carry_bank_arms in ("default", "bank"), (carry_ff, carry_bank_arms)
    lo0, hi0 = (float(x) for x in carry_mass0)
    lo1, hi1 = (float(x) for x in carry_mass1)
    assert lo0 == lo1 == 0.0 and 0.0 < hi0 <= hi1, f"[carry] mass U(0, M): M from {hi0} (w 0) to {hi1} (w 1), floor 0, got {carry_mass0} {carry_mass1}"
    r_lo, r_hi = (float(x) for x in carry_offset)
    assert 0.0 <= r_lo <= r_hi <= 0.3, f"[carry] offset range {carry_offset} m past the wrist yaw joint"
    assert set(carry_hold) <= set(PARENT_ARMS), f"[carry] hold pose keys {sorted(carry_hold)}: the parent's arm default keys {sorted(PARENT_ARMS)}"

    # 1. the hold pose = the robot's default arm joint positions (new dict + new init_state object: no shared module-level cfg mutated)
    rob = cfg.scene.robot
    jp = dict(rob.init_state.joint_pos)
    jp.update({k: float(v) for k, v in carry_hold.items()})
    rob.init_state = rob.init_state.replace(joint_pos=jp)

    # 2. the payload: the parent's wrist mass event out, the offsets event + the ADR group in (events.adr stays the last reset event)
    E = cfg.events
    delattr(E, "add_hand_payload")
    other = _other_mass_writers(cfg)
    assert not other, f"[carry] another reset-time mass / CoM writer {other}: the payload writer's PhysX cache would overwrite it"
    adr = E.adr
    delattr(E, "adr")
    setattr(E, CA.EVENT, EventTerm(func=CA.payload_offsets_reset, mode="reset",
                                   params={"offset_range": (r_lo, r_hi), "sphere_r": float(carry_sphere_r), "ff": carry_ff, "bodies": CA.BODIES}))
    setattr(E, "adr", adr)
    adr.params["groups"] = list(adr.params["groups"]) + [CA.PAYLOAD]
    adr.params["table"] = dict(adr.params["table"])
    adr.params["table"][CA.PAYLOAD] = {p: [lo0, hi0, lo1, hi1] for p in CA.MASS_PARAMS}
    adr.params["init"] = {**dict(adr.params["init"]), CA.PAYLOAD: 0.0}
    resets = [n for n, t in vars(E).items() if t is not None and t.mode == "reset"]
    assert resets[-2:] == [CA.EVENT, "adr"], f"[carry] reset order {resets}"

    # 3. the arm feed-forward without the payload (the robot's and the MuJoCo rig's)
    if carry_ff == "blind":
        a = cfg.actions.JointPositionAction
        kw = {f.name: getattr(a, f.name) for f in dataclasses.fields(a) if f.name != "class_type"}
        cfg.actions.JointPositionAction = CA.CarryArmFFJointPositionActionCfg(**kw)

    # 4. the handover bank start with the arms at the default
    if carry_bank_arms == "default":
        rb = E.reset_pose_bank
        assert rb.func is reset_from_pose_bank_hold, f"[carry] lm7h's bank reset underneath, got {rb.func}"
        rb.func = CA.reset_from_pose_bank_hold_arms_default
        rb.params = {**rb.params, "arm_cfg": SceneEntityCfg("robot", joint_names=list(ARM_FF_JOINTS))}

    # 5. the critic's privileged payload inputs, appended LAST (the obs manager concatenates in attribute order)
    if carry_critic:
        C = cfg.observations.critic
        C.carry_payload_mass = ObsTerm(func=CA.carry_payload_mass, scale=float(carry_mass_scale))
        C.carry_payload_offset = ObsTerm(func=CA.carry_payload_offset, scale=float(carry_offset_scale))

    # 6. uprightness
    cfg.rewards.upright_bonus.params["std"] = float(carry_upright_std)

    g = 9.81
    print(f"[carry] hold pose (default arm joints) {carry_hold} (parent {PARENT_ARMS}); payload per hand m ~ U(0, M(w)), M {hi0:g} -> {hi1:g} kg "
          f"(ADR group '{CA.PAYLOAD}', floor corner unscored), CoM {r_lo:g}..{r_hi:g} m past the wrist yaw joint, sphere r {carry_sphere_r:g} m; "
          f"events.add_hand_payload removed, events.{CA.EVENT} before events.adr; arm ff {carry_ff}; bank arms {carry_bank_arms}; critic "
          f"+{4 if carry_critic else 0} inputs (mass x{carry_mass_scale:g}, offset x{carry_offset_scale:g}); upright_bonus std 0.05 -> "
          f"{carry_upright_std:g} (exp(-(0.033 / std)^2): {math.exp(-(0.033 / 0.05) ** 2):.2f} -> {math.exp(-(0.033 / carry_upright_std) ** 2):.2f}); "
          f"static elbow load of the top mass at r = 0.33 m: {hi0:g} kg {hi0 * g * 0.33:.1f} Nm, {hi1:g} kg {hi1 * g * 0.33:.1f} Nm "
          f"(+ the forearm's own, limit 18 Nm)", flush=True)


def study_carry(cfg, **kw):
    """study_s8_sr(cfg, **the non-carry keywords) + gene_carry(cfg, **the carry_* keywords, defaults CARRY_DEFAULTS)"""
    ck = {k: kw.pop(k) for k in list(kw) if k.startswith("carry_")}
    bad = sorted(set(ck) - set(CARRY_DEFAULTS))
    assert not bad, f"[carry] unknown keywords {bad} (known: {sorted(CARRY_DEFAULTS)})"
    study_s8_sr(cfg, **kw)
    gene_carry(cfg, **{**CARRY_DEFAULTS, **ck})
