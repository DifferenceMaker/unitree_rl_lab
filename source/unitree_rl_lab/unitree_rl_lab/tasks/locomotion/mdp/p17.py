"""p17 (2026-12-14): the BALANCE wave's new curriculum / event terms. NO reward term is added or changed (RL Bible pre-flight: every
p17 lever is an observation layout, a reset event or a curriculum; the gates below only READ the reward manager's episode sums).

Own module, NOT imported by mdp/__init__.py (robots/h1_2/p17_env_cfg.py imports it directly), so no shared file changes.

THE STILLNESS QUALITY of an ended episode (read, never paid): the income per second of the parent's two stillness terms,
    q_e = (S_upright_bonus + S_hand_still) / (L_e dt)
S = the reward manager's episode sum (= sum_t w raw_t dt), L_e = the episode's steps, dt = the env step. With bal1_t29's weights
(upright_bonus w 1.5 std 0.0314 = the pelvis lean; hand_still w -2.3477 = the exam's hand-point d in rate form) q_e = 1.5 E[upright]
- 2.3477 E[hand_still]: one number in the units the policy is paid in, higher = stiller. A lean of 1 deg drops the upright kernel from
exp(-(0.0087 / 0.0314)^2) = 0.93 (0.5 deg) to 0.73, i.e. q by 0.3 /s.

1. encoder_offset_ladder_still -- the encoder-offset LADDER with a SURVIVAL + STILLNESS gate (curriculum term). The mechanism is lm7m's
   (per-joint rungs written into the reset event's offset_range_per_joint, never back, one decision per episode boundary via
   curriculums.episode_boundary_due, held min_hold_steps, nothing before hold_until_step = the critic warm-up). The gate is new:
       reference  Q_ref = the ref_pct (5 %) quantile of q_e over the timed-out episodes of the FIRST eligible window (rung 0 = the
                  parent's own +-0.010 band, the actor frozen for most of it by the critic warm-up); FIXED for the rest of the run
       promote    s = N_timeout / N >= survive_frac (0.90)  AND  p = #{timed-out e : q_e >= Q_ref} / N_timeout >= pass_frac (0.90)
   over the episodes that ended since the last eligible check AND began on the current rung (after a promotion the next
   max_episode_length steps are not scored: every time-out ending there was drawn on the old rung). At rung 0, p = 1 - ref_pct = 0.95 by
   construction, so the first check promotes when the parent survives. Every decision (the reference too) needs >= ref_min episodes
   in its window, else the window is kept to the next boundary; a later rung is held when more than 10 % of the surviving episodes stand worse than the parent's
   worst 5 %. Why: a survival-only gate climbs blindly (p16_dr enc03 2026-10-12: time-out 0.99 while the critic blew up and the upright
   income fell 85 % -> 71 %); a FIXED rung-0 reference (unlike ADR's nominal-relative rule) also catches a uniform decline over the band.
   The state lives on the env (env._p17_enc_ladder): a warm start / a resume restarts it at rung 0 (the walk ladders' known behaviour).
   Returns a dict -> logged as Curriculum/<term>/<key> (level, b_max, survive, pass, q_thr, q_mean, ...).
2. reset_from_pose_bank_arm -- lm7f.reset_from_pose_bank (the walk policy's stance, a share `prob` of the resets) + the ARM COMMAND
   starts at the bank's arm pose: the IK command's joint_targets of the picked envs = the arm joints just written. Without it the
   command keeps the previous episode's last target (IKArmPoseCommand has no reset of joint_targets) and the arms are yanked by PD from
   the walk pose to an unrelated pose at the switch; with it they travel from the walk pose to the next target at max_joint_speed, as
   on the robot (walk arm pose at the switch, then the manipulation start pose at <= 0.75 rad/s).
3. ADR over the stick friction with the JOINT THREE-QUALITY pass rule "quantile_multi" (decision 2026-12-14, 5th scope update):
   AdrStateMulti (a subclass: mdp/adr.py and mdp/adr_state.py are unchanged, 0 lines, the walk's rules byte-identical) + the reset event
   adr_reset_multi (creates env.adr as AdrStateMulti, then mdp/adr.py's own adr_reset) + adr_gate_still + adr_count_all. An edge
   episode passes when it SURVIVES and is not worse than ordinary episodes on ALL THREE of
       hand_still        hand-point stillness   (w < 0)
       upright_bonus     the pelvis-lean kernel (w > 0)
       torso_lin_vel_xy  the torso's planar speed |v_xy|^2, ungated: the arms move all episode long in this task (w < 0)
   each read as its income per second Q_k = S_k / (L dt) (the gene asserts the weight signs, so higher Q_k = better on every quality;
   for the velocity this IS its inverted rank). Reference = a ring of the last ref_n timed-out NOMINAL episodes. Per episode e:
       r_k(e) = #{ring j : Q_jk <= Q_ek} / n       the share of ordinary episodes it is at least as good as, per quality
       s_e    = min_k r_k(e)                        its worst rank
       pass_e = 1[time-out] x 1[s_e >= s05]         s05 = the q_pct (5 %) quantile of s over the ring itself (leave-one-out ranks)
   A nominal episode passes with probability 1 - q_pct = 0.95 (x its time-out rate) BY CONSTRUCTION, whatever the correlation of the
   three; three separate 5 % tests would pass it ~0.95^3 = 0.857 < t_hi 0.9 (independent qualities), and ADR could never widen. A
   degradation in any single quality lowers s. No standing-share regressor (no velocity command); adr_count_all still counts the steps
   (the step count == episode length check), every step "standing". The widen gate t_hi stays 0.90.
"""
from __future__ import annotations

import torch

from .adr_state import SIDES, AdrState
from .curriculums import episode_boundary_due

QUALITY_TERMS = ("upright_bonus", "hand_still")   # the LADDER's stillness quality q_e (unchanged by the 5th scope update)
REF_MIN = 256                     # episodes the rung-0 reference needs before its quantile is used (8192 envs: ~4 iterations' worth)
MULTI_RULE = "quantile_multi"
ADR_QUALITY_TERMS = ("hand_still", "upright_bonus", "torso_lin_vel_xy")              # ADR's three (module doc, 3)
ADR_QUALITY_SIGNS = {"hand_still": -1.0, "upright_bonus": 1.0, "torso_lin_vel_xy": -1.0}   # the weight sign: income higher = better


# ── the episode quality ──────────────────────────────────────────────────────────────────────────────────────────────────────────────
def _ids(env, env_ids) -> torch.Tensor:
    return torch.as_tensor(env_ids, device=env.device, dtype=torch.long)


def episode_quality(env, ids: torch.Tensor, terms=QUALITY_TERMS) -> torch.Tensor:
    """q_e (module doc) of the episodes of `ids`, read at the episode's end (the curriculum runs before reward_manager.reset)"""
    rm = env.reward_manager
    L = env.episode_length_buf[ids].clamp(min=1).float()
    s = torch.zeros(len(ids), device=env.device)
    for t in terms:
        s = s + rm._episode_sums[t][ids]
    return s / (L * float(env.step_dt))


# ── 1. the encoder ladder with the stillness gate ─────────────────────────────────────────────────────────────────────────────────────
def _rung_max(level: dict) -> float:
    return max(float(v) for v in level.values())


def _set_rung(env, event_term_name: str, level: dict) -> None:
    """a rung = {joint-name regex: half-width rad} -> the reset event's offset_range_per_joint (mdp.dr.randomize_encoder_offset)"""
    env.event_manager.get_term_cfg(event_term_name).params["offset_range_per_joint"] = {str(k): float(v) for k, v in level.items()}


def _rung_str(level: dict) -> str:
    return "{" + ", ".join(f"{k}: {float(v):.4f}" for k, v in level.items()) + "}"


def _ladder_log(S: dict, levels) -> dict:
    lv = levels[S["level"]]
    return {"level": float(S["level"]), "b_max": _rung_max(lv), "survive": float(S["last_survive"]), "pass": float(S["last_pass"]),
            "q_thr": float(S["thr"]) if S["thr"] is not None else 0.0, "ref_ready": 1.0 if S["thr"] is not None else 0.0,
            "q_mean": float(S["q_sum"] / S["q_n"]) if S["q_n"] else 0.0, "window_n": float(S["n"]), "checks": float(S["checks"])}


def encoder_offset_ladder_still(
    env,
    env_ids,
    event_term_name: str = "encoder_offset",
    levels: tuple = (),
    survive_frac: float = 0.90,
    pass_frac: float = 0.90,
    quality_terms: tuple = QUALITY_TERMS,
    ref_pct: float = 0.05,
    ref_min: int = REF_MIN,
    min_hold_steps: int = 4800,
    hold_until_step: int = 0,
) -> dict:
    """the encoder-offset ladder with the survival + stillness gate (module doc, 1). levels = per-joint rung dicts, rung 0 = the band
    the parent trained on. Called by CurriculumManager.compute inside _reset_idx(env_ids), BEFORE reward_manager.reset and
    termination_manager.reset: the ended episodes' sums and time-out flags are still there."""
    assert len(levels) >= 2 and all(isinstance(x, dict) for x in levels), "[p17 ladder] >= 2 per-joint rungs"
    step = int(env.common_step_counter)
    S = getattr(env, "_p17_enc_ladder", None)
    if S is None:
        S = env._p17_enc_ladder = {"level": 0, "first_step": step, "hold_start": step, "score_from": step + int(env.max_episode_length),
                                   "n": 0, "n_to": 0, "n_pass": 0, "q_ref": [],
                                   "thr": None, "ref": None, "last_survive": -1.0, "last_pass": -1.0, "q_sum": 0.0, "q_n": 0,
                                   "checks": 0}
        _set_rung(env, event_term_name, levels[0])
    if env_ids is None or isinstance(env_ids, slice) or len(env_ids) == 0:
        S["first_step"] = S["hold_start"] = step                 # compute(None) on a resume: the run's real first step
        S["score_from"] = step + int(env.max_episode_length)
        return _ladder_log(S, levels)
    if step <= S["score_from"]:                                   # these episodes began before the run / the current rung: not scored
        return _ladder_log(S, levels)

    ids = _ids(env, env_ids)
    to = env.termination_manager.time_outs[ids].bool()
    q = episode_quality(env, ids, quality_terms)
    to_c, q_c = to.cpu(), q.detach().double().cpu()               # one host copy per reset step
    qt = q_c[to_c]
    S["n"] += int(len(ids))
    S["n_to"] += int(to_c.sum())
    S["q_sum"] += float(qt.sum())
    S["q_n"] += int(qt.numel())
    if S["thr"] is None:
        S["q_ref"].append(qt)                                     # the rung-0 window = the reference
    else:
        S["n_pass"] += int((qt >= S["thr"]).sum())

    due = episode_boundary_due(env, f"p17_enc_ladder:{event_term_name}")
    if due and step >= hold_until_step and step - S["hold_start"] >= min_hold_steps and S["n"] > 0:
        if S["thr"] is None:
            ref = torch.cat(S["q_ref"]) if S["q_ref"] else torch.zeros(0, dtype=torch.float64)
            if ref.numel() < ref_min:
                print(f"[p17 ladder] step {step}: reference has {ref.numel()} timed-out episodes (< {ref_min}): no decision, window kept",
                      flush=True)
                return _ladder_log(S, levels)
            S["thr"] = float(torch.quantile(ref, ref_pct))
            S["ref"] = {"n": int(ref.numel()), "mean": float(ref.mean()), "sd": float(ref.std()) if ref.numel() > 1 else 0.0,
                        "p50": float(torch.quantile(ref, 0.5)), "pct": float(ref_pct)}
            S["n_pass"] = int((ref >= S["thr"]).sum())
            S["q_ref"] = []
            r = S["ref"]
            print(f"[p17 ladder] step {step}: REFERENCE (rung 0) q = {' + '.join(quality_terms)} income /s over {r['n']} timed-out "
                  f"episodes: mean {r['mean']:.4f}, sd {r['sd']:.4f}, median {r['p50']:.4f}, Q{100 * ref_pct:g} = {S['thr']:.4f} "
                  f"(fixed for the run)", flush=True)
        elif S["n"] < ref_min:                                    # a decision needs ref_min episodes as well (liveness smoke 2026-12-14:
            print(f"[p17 ladder] step {step}: window has {S['n']} episodes (< {ref_min}): no decision, window kept",   # rungs 2 and 3
                  flush=True)                                     # were decided on ONE episode each, synchronised 10 s episodes)
            return _ladder_log(S, levels)
        survive = S["n_to"] / S["n"]
        p = S["n_pass"] / max(1, S["n_to"])
        ok = survive >= survive_frac and p >= pass_frac
        S["last_survive"], S["last_pass"] = survive, p
        S["checks"] += 1
        why = (f"survive {survive:.3f} (>= {survive_frac}), stillness pass {p:.3f} (>= {pass_frac}: q >= {S['thr']:.4f} in "
               f"{S['n_pass']} of {S['n_to']} timed-out; window q mean {S['q_sum'] / max(1, S['q_n']):.4f}) over {S['n']} episodes")
        if S["level"] < len(levels) - 1:
            if ok:
                S["level"] += 1
                S["hold_start"] = step
                S["score_from"] = step + int(env.max_episode_length)   # the clean window: only episodes begun on the new rung
                _set_rung(env, event_term_name, levels[S["level"]])
                print(f"[p17 ladder] step {step}: PROMOTED to rung {S['level']} = {_rung_str(levels[S['level']])}: {why}", flush=True)
            else:
                print(f"[p17 ladder] step {step}: HELD at rung {S['level']} = {_rung_str(levels[S['level']])}: {why}", flush=True)
        else:
            print(f"[p17 ladder] step {step}: at the TOP rung {S['level']}: {why}", flush=True)
        S["n"] = S["n_to"] = S["n_pass"] = 0
        S["q_sum"], S["q_n"] = 0.0, 0
    return _ladder_log(S, levels)


def encoder_offset_ladder_still_from(
    env,
    env_ids,
    event_term_name: str = "encoder_offset",
    levels: tuple = (),
    survive_frac: float = 0.90,
    pass_frac: float = 0.90,
    quality_terms: tuple = QUALITY_TERMS,
    ref_pct: float = 0.05,
    ref_min: int = REF_MIN,
    min_hold_steps: int = 4800,
    hold_until_step: int = 0,
    start_level: int = 0,
) -> dict:
    """(bal2 2026-12-22, option c) encoder_offset_ladder_still started at rung start_level instead of rung 0; the function above runs
    unchanged underneath. Its first call creates the state at rung 0 and scores nothing (score_from lies one episode ahead, or the call
    is the resume compute(None)); right after it the state moves to start_level and the reset event gets that rung, BEFORE the event
    manager's first reset draw (CurriculumManager.compute runs first in _reset_idx). From then on the gate above decides: the reference
    Q5 is taken on the START rung's window (its print still says 'rung 0'), promotions run on from there, there is no demotion; at the
    top rung nothing moves (the gate only prints 'at the TOP rung'). start_level 0 = the function above, call for call."""
    k = int(start_level)
    assert 0 <= k < len(levels), f"[p17 ladder] start_level {start_level} outside 0..{len(levels) - 1}"
    fresh = getattr(env, "_p17_enc_ladder", None) is None
    out = encoder_offset_ladder_still(env, env_ids, event_term_name, levels, survive_frac, pass_frac, quality_terms, ref_pct, ref_min,
                                      min_hold_steps, hold_until_step)
    if fresh and k > 0:
        S = env._p17_enc_ladder
        assert S["level"] == 0 and S["n"] == 0 and S["thr"] is None, f"[p17 ladder] the first call left rung 0 unscored, got {S}"
        S["level"] = k
        _set_rung(env, event_term_name, levels[k])
        top = " (the TOP rung: the band stays fixed)" if k == len(levels) - 1 else ""
        print(f"[p17 ladder] step {int(env.common_step_counter)}: STARTS at rung {k} of {len(levels) - 1} = {_rung_str(levels[k])}, "
              f"b_max {_rung_max(levels[k]):.4f}{top}", flush=True)
        out = _ladder_log(S, levels)
    return out


# ── 2. the handover bank with the arm command starting at the bank's arm pose ─────────────────────────────────────────────────────────
def reset_from_pose_bank_arm(
    env,
    env_ids: torch.Tensor,
    bank: str,
    prob: float = 0.3,
    pos_noise: float = 0.03,
    vel_noise: float = 0.3,
    xy_range: float = 0.1,
    asset_cfg=None,
    command_name: str = "arm_pose_command",
):
    """lm7f.reset_from_pose_bank + the IK arm command of the picked envs starts at their (bank + noise, clamped) arm joint positions
    (module doc, 2). Returns the picked env ids. Counts on env._p17_bank (resets seen, picked) and prints a proof line at the first pick
    and every 2000 calls: the largest |command - arm joint| of this call's picked envs (0 = the command starts where the arms are)."""
    from isaaclab.managers import SceneEntityCfg

    from .lm7f import reset_from_pose_bank

    asset_cfg = asset_cfg if asset_cfg is not None else SceneEntityCfg("robot")
    pick = reset_from_pose_bank(env, env_ids, bank, prob, pos_noise, vel_noise, xy_range, asset_cfg)
    B = getattr(env, "_p17_bank", None)
    if B is None:
        B = env._p17_bank = {"calls": 0, "resets": 0, "picked": 0, "proofs": 0}
    B["calls"] += 1
    B["resets"] += int(len(env_ids)) if env_ids is not None else int(env.num_envs)
    n = int(pick.numel())
    if n == 0:
        return pick
    B["picked"] += n
    cmd = env.command_manager.get_term(command_name)
    asset = env.scene[asset_cfg.name]
    arm = asset.data.joint_pos[pick][:, cmd.all_arm_joint_ids]
    cmd.joint_targets[pick] = arm
    if B["proofs"] == 0 or B["calls"] % 2000 == 0:
        B["proofs"] += 1
        gap = float((cmd.joint_targets[pick] - asset.data.joint_pos[pick][:, cmd.all_arm_joint_ids]).abs().max())
        print(f"[p17 bank] call {B['calls']}: {n} of {len(env_ids)} resets from the bank ({B['picked']} of {B['resets']} so far = "
              f"{B['picked'] / max(1, B['resets']):.3f}); arm command set to the bank arm pose, max |cmd - q_arm| {gap:.1e} rad", flush=True)
    return pick


# ── 3. ADR with the joint three-quality rule "quantile_multi" ─────────────────────────────────────────────────────────────────────────
class MultiQualityRef:
    """the joint rule's reference (module doc, 3): a ring of the last n timed-out NOMINAL episodes' K qualities (each higher = better),
    CPU float64; refitted whenever entries arrive and the ring is full: the sorted columns and s05 (None before)"""

    def __init__(self, n: int, k: int, pct: float):
        self.n, self.k, self.pct = int(n), int(k), float(pct)
        assert self.n >= 2 and self.k >= 1 and 0.0 < self.pct < 0.5
        self.Q = torch.zeros(self.n, self.k, dtype=torch.float64)
        self.clear()

    def clear(self):
        self.pos, self.count = 0, 0
        self.sorted = self.s05 = None

    @property
    def ready(self) -> bool:
        return self.count >= self.n

    def add(self, Q: torch.Tensor):
        """append rows (oldest dropped once full), then refit if full"""
        Q = Q.reshape(-1, self.k)[-self.n:].double()
        m = int(Q.shape[0])
        if m == 0:
            return
        idx = (self.pos + torch.arange(m)) % self.n
        self.Q[idx] = Q
        self.pos = (self.pos + m) % self.n
        self.count = min(self.n, self.count + m)
        if self.ready:
            self.refit()

    def counts(self, Q: torch.Tensor) -> torch.Tensor:
        """(m, K) float64: #{ring j : Q_jk <= Q_ek} per quality (binary search in the sorted ring columns)"""
        return torch.stack([torch.searchsorted(self.sorted[:, k].contiguous(), Q[:, k].contiguous(), right=True)
                            for k in range(self.k)], 1).double()

    def refit(self):
        self.sorted = self.Q.sort(dim=0).values
        r_ring = (self.counts(self.Q) - 1.0) / (self.n - 1)                    # leave-one-out: an entry is not ranked against itself
        self.s05 = float(torch.quantile(r_ring.min(dim=1).values, self.pct))

    def score(self, Q: torch.Tensor) -> tuple:
        """-> (s (m,) = the worst of the K ranks r_k = counts / n, the index of the quality that was the worst (m,))"""
        s, worst = (self.counts(Q.double()) / self.n).min(dim=1)
        return s, worst

    def entries(self) -> torch.Tensor:
        """(count, K) oldest first"""
        if self.count < self.n:
            return self.Q[:self.count].clone()
        return torch.roll(self.Q, -self.pos, dims=0)


class AdrStateMulti(AdrState):
    """mdp/adr_state.py's AdrState (unchanged) with the joint rule "quantile_multi" (module doc, 3). Ranges, draws, buffers, decisions,
    the step counter and the kernel check are AdrState's own; the reference, the scoring, the log and the checkpoint "ref" are this
    class's. AdrState.__init__ runs with rule "quantile" (its per-env step counters, edge pass rates, kernel); then rule = quantile_multi,
    so none of AdrState's quantile / rho branches runs on this object."""

    def __init__(self, groups, table: dict, num_envs: int, device, rule: str = MULTI_RULE, quality_terms=ADR_QUALITY_TERMS, **kw):
        assert rule == MULTI_RULE, f"[p17 adr] AdrStateMulti runs rule {MULTI_RULE!r}, got {rule!r}"
        super().__init__(groups, table, num_envs, device, rule="quantile", **kw)
        self.rule = MULTI_RULE
        self.quality_terms = tuple(quality_terms)
        assert len(self.quality_terms) >= 2 and len(set(self.quality_terms)) == len(self.quality_terms), self.quality_terms
        self.ref = MultiQualityRef(self.ref_n, len(self.quality_terms), self.q_pct)
        self.fail_by = [0] * len(self.quality_terms)          # failed time-out edge episodes, by the quality that was their worst rank

    def begin_episodes(self, ids, k, side, valid):
        super().begin_episodes(ids, k, side, valid)           # the boundary tags (AdrState: rule != "quantile")
        self.env_stand[ids] = 0.0
        self.env_steps[ids] = 0.0

    def end_episodes(self, ids: torch.Tensor, timed_out: torch.Tensor, q: torch.Tensor, length: torch.Tensor | None = None) -> list:
        """q = (len(ids), K) the ended episodes' qualities: ONE GPU -> CPU copy of the valid ones; every episode scored against the ring
        as it stands BEFORE this batch (never its own reference), then the ring takes this batch's timed-out nominal episodes"""
        g, s, v = self.env_group[ids], self.env_side[ids], self.env_valid[ids]
        steps = self.env_steps[ids]
        gap = (steps - length.float()).abs() if length is not None else torch.zeros_like(steps)
        head = torch.stack([torch.where(g >= 0, 2 * g + s, torch.full_like(g, -1)).float(), timed_out.float(), gap], 1)
        rows = torch.cat([head, q.float().reshape(len(ids), -1)], 1)[v].double().cpu()
        self.env_valid[ids] = False
        combo, to, gap, Q = rows[:, 0], rows[:, 1] > 0.5, rows[:, 2], rows[:, 3:]
        nom = combo < 0
        self.count_mismatch += int((gap > 0.5).sum())
        out = []
        if self.ref.ready:
            sc, worst = self.ref.score(Q)
            perf = to & (sc >= self.ref.s05)
            for i in (to & ~perf & ~nom).nonzero().flatten().tolist():
                self.fail_by[int(worst[i])] += 1
            a_e = 1.0 / self.n_buffer
            for c, p in zip(combo[~nom].long().tolist(), perf[~nom].long().tolist()):    # the edge episodes, in env order
                e = self.edge_pass[c]
                self.edge_pass[c] = float(p) if e is None else e + a_e * (p - e)
                self.score_n[c] += 1
                self.score_s[c] += p
                d = self.record(c, p)
                if d is not None:
                    out.append(d)
            n_nom = int(nom.sum())
            if n_nom > 0:
                self.score_n[-1] += n_nom
                self.score_s[-1] += int(perf[nom].sum())
                m = float(perf[nom].double().mean())
                self.nominal_pass = m if self.nominal_pass is None else m + (1.0 - 1.0 / self.nominal_window) ** n_nom * (self.nominal_pass - m)
        else:
            self.skipped += int((~nom).sum())
        ref = nom & to
        if bool(ref.any()):
            self.nominal_n += int(ref.sum())
            self.ref.add(Q[ref])
        return out

    def log_dict(self) -> dict:
        out = super().log_dict()                              # widths, fills, last gates, nominal_pass (no quantile keys: rule != "quantile")
        for i, g in enumerate(self.groups):
            for j, sd in enumerate(SIDES):
                e = self.edge_pass[2 * i + j]
                out[f"{g}_{sd}_pass"] = -1.0 if e is None else float(e)
        out["ref_fill"] = self.ref.count / self.ref.n
        out["ref_s05"] = -1.0 if self.ref.s05 is None else float(self.ref.s05)   # -1 = no reference (ref_fill < 1)
        nf = sum(self.fail_by)
        for k, t in enumerate(self.quality_terms):
            out[f"fail_by_{t}"] = self.fail_by[k] / nf if nf else -1.0         # share of the failed time-out edges, by worst quality
        out["kernel_changes"] = float(self.kernel_changes)
        out["skipped"] = float(self.skipped)
        out["count_mismatch"] = float(self.count_mismatch)
        return out

    def settings(self) -> dict:
        out = super().settings()
        out.update(rule=self.rule, q_pct=self.q_pct, ref_n=self.ref_n, quality_terms=list(self.quality_terms))
        return out

    def state_dict(self) -> dict:
        out = super().state_dict()
        out["ref"] = {"rule": self.rule, "q_pct": self.q_pct, "n": self.ref_n, "quality_terms": list(self.quality_terms),
                      "Q": self.ref.entries().tolist(), "kernel": self.kernel, "s05": self.ref.s05, "kernel_changes": self.kernel_changes,
                      "fail_by": list(self.fail_by),
                      "edge_pass": {f"{g}:{sd}": self.edge_pass[2 * i + j] for i, g in enumerate(self.groups) for j, sd in enumerate(SIDES)}}
        return out

    def load_state_dict(self, sd: dict | None) -> str:
        """AdrState's restore (widths; buffers when the rule and q_pct match) + this rule's ring when the checkpoint has one over the SAME
        quality terms (a bal1_t29 warm start has no ADR state: every group at init, an empty ring)"""
        msg = super().load_state_dict(sd)
        self.ref.clear()
        self.kernel = None
        self.edge_pass = [None] * len(self.edge_pass)
        r = (sd or {}).get("ref")
        if not r or r.get("rule") != self.rule or list(r.get("quality_terms", [])) != list(self.quality_terms):
            return msg + f"; {self.rule}: no matching reference in the checkpoint (an empty ring: nothing scored until it holds {self.ref_n})"
        self.ref.add(torch.tensor(r["Q"], dtype=torch.float64).reshape(-1, len(self.quality_terms)))
        self.kernel = r.get("kernel")
        self.kernel_changes = int(r.get("kernel_changes", 0))
        self.fail_by = [int(x) for x in r.get("fail_by", self.fail_by)]
        for i, g in enumerate(self.groups):
            for j, side in enumerate(SIDES):
                e = (r.get("edge_pass") or {}).get(f"{g}:{side}")
                self.edge_pass[2 * i + j] = None if e is None else float(e)
        return msg + (f"; {self.rule}: reference ring restored ({self.ref.count} of {self.ref_n}"
                      + (f", s05 {self.ref.s05:.4f}" if self.ref.ready else "") + "; dropped at the first gate call if the terms differ)")


def get_adr_multi(env, event_term_name: str = "adr") -> AdrStateMulti:
    """env.adr, created as AdrStateMulti on the first call from the event term's params (the same attributes mdp/adr.py get_adr sets).
    mdp/adr.py's own get_adr then finds it; if it ever ran first, its AdrState(rule="quantile_multi") is refused by AdrState itself"""
    a = getattr(env, "adr", None)
    if a is None:
        p = env.event_manager.get_term_cfg(event_term_name).params
        a = AdrStateMulti(p["groups"], p["table"], env.num_envs, env.device, init=p["init"], **p["settings"])
        a.event_term_name = event_term_name
        a.track_term = p["track_term"]
        a.static_ratio = float(p["static_ratio"])
        a.restore = bool(p["restore"])
        a.asset_name = p["asset_cfg"].name
        a.cache = {}
        a.calls = 0
        env.adr = a
        print(f"[p17 adr] state created on the env (AdrStateMulti, rule {a.rule}): groups {a.groups}, widths {a.w}, p_boundary "
              f"{a.p_boundary}, n_buffer {a.n_buffer}, t_hi {a.t_hi} / t_lo {a.t_lo}, delta {a.delta}; reference = the last {a.ref_n} "
              f"timed-out nominal episodes, qualities {a.quality_terms}, pass at min rank >= their {a.q_pct:g} quantile", flush=True)
    assert isinstance(a, AdrStateMulti), f"[p17 adr] env.adr is a {type(a).__name__}: the joint rule is not running"
    return a


def adr_reset_multi(env, env_ids, groups: list, table: dict, init: dict, settings: dict, track_term: str = "upright_bonus",
                    static_ratio: float = 1.0, restore: bool = True, asset_cfg=None, plant: dict | None = None):
    """reset event: env.adr created as AdrStateMulti, then mdp/adr.py's own adr_reset (tag + draw + write, unchanged). A resume's
    restore_from_infos calls adr_reset directly: env.adr exists by then (the initial env.reset ran this event)."""
    from .adr import adr_reset

    get_adr_multi(env, "adr")
    kw = {} if asset_cfg is None else {"asset_cfg": asset_cfg}
    return adr_reset(env, env_ids, groups, table, init, settings, track_term=track_term, static_ratio=static_ratio, restore=restore,
                     plant=plant, **kw)


def _quality_key(env, terms) -> list:
    """the quality terms' weights and numeric parameters: a change makes the qualities incomparable (the reference ring is cleared)"""
    out = []
    for t in terms:
        c = env.reward_manager.get_term_cfg(t)
        out.append([f"{t}.weight", float(c.weight)])
        out += [[f"{t}.{k}", float(v)] for k, v in sorted((c.params or {}).items())
                if isinstance(v, (int, float)) and not isinstance(v, bool)]
    return out


def episode_qualities(env, ids: torch.Tensor, terms) -> torch.Tensor:
    """(len(ids), K): each term's income per second S_k / (L dt) of the ended episodes (read before reward_manager.reset)"""
    rm = env.reward_manager
    sec = env.episode_length_buf[ids].clamp(min=1).float() * float(env.step_dt)
    return torch.stack([rm._episode_sums[t][ids] / sec for t in terms], 1)


def adr_count_all(env, env_ids, event_term_name: str = "adr"):
    """interval event, every env step: + 1 step per env (the step count == episode length check of a scored episode); every step counts
    as standing (no velocity command; the joint rule has no standing-share regressor)"""
    a = get_adr_multi(env, event_term_name)
    a.count_steps(torch.ones(env.num_envs, dtype=torch.bool, device=env.device))


def adr_gate_still(env, env_ids, event_term_name: str = "adr", quality_terms: tuple = ADR_QUALITY_TERMS) -> dict:
    """curriculum term: score the ended episodes with the joint three-quality rule (module doc, 3); returns the log dict"""
    a = get_adr_multi(env, event_term_name)
    assert a.rule == MULTI_RULE and tuple(quality_terms) == a.quality_terms, \
        f"[p17 adr] gate terms {tuple(quality_terms)} != the state's {a.quality_terms} (rule {a.rule})"
    if a.check_kernel(_quality_key(env, a.quality_terms)):
        print(f"[p17 adr] step {env.common_step_counter}: quality terms changed: the reference ring cleared", flush=True)
    if env_ids is None or isinstance(env_ids, slice) or len(env_ids) == 0:
        return a.log_dict()
    ids = _ids(env, env_ids)
    L = env.episode_length_buf[ids].clamp(min=1).float()
    Q = episode_qualities(env, ids, a.quality_terms)
    for g, sd, m, w0, w1 in a.end_episodes(ids, env.termination_manager.time_outs[ids], Q, L):
        verdict = "WIDEN" if w1 > w0 else ("SHRINK" if w1 < w0 else ("hold (at a limit)" if m >= a.t_hi or m <= a.t_lo else "hold"))
        nf = sum(a.fail_by)
        fails = ", ".join(f"{t} {a.fail_by[k] / nf:.2f}" for k, t in enumerate(a.quality_terms)) if nf else "none yet"
        print(f"[p17 adr] step {env.common_step_counter}: {g} {sd} buffer full ({a.n_buffer} episodes), pass mean {m:.3f} (widen >= "
              f"{a.t_hi}, shrink <= {a.t_lo}; {MULTI_RULE}: pass at min rank over {list(a.quality_terms)} >= s05 {a.ref.s05:.4f} of "
              f"{a.ref.count} nominal episodes, nominal pass {round(a.nominal_pass, 3) if a.nominal_pass is not None else None}, "
              f"{g} {sd} pass {a.edge_pass[2 * a.groups.index(g) + SIDES.index(sd)]:.3f}; failed edges by worst quality: {fails}; "
              f"step-count mismatches {a.count_mismatch}) -> {verdict}: w {w0:g} -> {w1:g}", flush=True)
    return a.log_dict()
