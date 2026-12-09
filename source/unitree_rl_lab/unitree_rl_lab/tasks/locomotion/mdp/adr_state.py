"""adr_state (2026-12-07): the STATE MACHINE of automatic domain randomisation (OpenAI ADR, boundary evaluation), torch only -- no
isaaclab import, so the unit test (scripts/test_adr.py) runs it without a simulator. The env glue (the reset event that writes the drawn
values into PhysX / the actuators, the curriculum term that feeds ended episodes in): mdp/adr.py. The ranges: robots/h1_2/adr_ranges.py.

ONE AdrState object lives on the env (env.adr). It holds, per ADR group k, the width w_k in [w_min, w_max]; the parameter bounds of the
group move with it, lo(w) = lo0 + w (lo1 - lo0), hi(w) = hi0 + w (hi1 - hi0) (adr_ranges).

DRAW (every reset, for the resetting envs): each env is, with probability p_boundary, a BOUNDARY env of one group k (uniform over the
groups) and one side (low / high, uniform): every parameter of k is set exactly to lo(w_k) (or hi(w_k)); every other group, and every
group of a non-boundary env, is drawn uniformly inside [lo(w), hi(w)], per parameter (per joint) independently.

GATE (every episode end, before the env is redrawn): q = the episode's mean per-step planar velocity-tracking kernel (mdp/adr.py reads it
from the reward manager). The NOMINAL reference q_nom = an exponential running mean of q over the non-boundary episodes that ended by
TIME-OUT (memory nominal_window episodes). A boundary episode scores

    perf = 1[time-out] x 1[q >= rho q_nom]

into the buffer of its (group, side). When a buffer holds n_buffer episodes, its mean m decides:

    w_k <- clip(w_k + delta 1[m >= t_hi] - delta 1[m <= t_lo], w_min, w_max),   then the buffer is cleared.

The two sides of a group feed the same w_k through their own buffers: one side filling never waits for the other. There is no step-based
trigger anywhere (the 2026-11-27 freeze, db3eeca): a decision happens whenever a buffer fills, on whatever step that is.
Episodes that started at the initial reset (env.reset(): a partial first episode under rsl_rl's random initial episode length) are not
scored (valid = False). Boundary episodes ending while q_nom does not exist yet are not scored either (counted as skipped).
The control statistic nominal_pass = the running mean of the SAME perf over non-boundary episodes: the pass rate a nominal env would get at
the gate; if it is below t_hi the ADR cannot widen even where a boundary costs nothing (read it beside the widths).

STATE in the checkpoint (state_dict: plain python floats / ints / lists, rsl_rl's checkpoint `infos`): the widths, the buffers, the last
gate means, the decision counters. load_state_dict restores those; q_nom is NOT restored (a warm start may change the reward kernel, and
the tracking-std ladder restarts on a warm start), it is re-estimated from the first nominal episodes. A group missing from the saved
state (a non-ADR parent, a new group) starts at init.

THE QUANTILE RULE (rule="quantile", 2026-12-09; the default stays "rho" above, unchanged). Measured on sr1_stick_hist_adr (scripts/adr/
measure_gate.py): q is the kernel averaged over a 60 s episode, and the kernel's std is 0.5 under a standing command but 0.0817 under a
moving one, so q ~ f_s x 0.923 + (1 - f_s) x 0.207 with f_s = the episode's share of standing-command steps (91 % of q's variance); the
rho rule passes only 61 % of NOMINAL episodes, so its 90 % gate can never open. This rule compares like with like:

    reference   least squares over the last ref_n timed-out NOMINAL episodes:  q ~ a f_s + b (1 - f_s)   (a = standing level, b = moving)
                r05 = the q_pct quantile (0.05) of their residuals q - (a f_s + b (1 - f_s))
    perf        = 1[time-out] x 1[q - (a f_s + b (1 - f_s)) >= r05]

e.g. a = 0.922, b = 0.207, r05 = -0.072: an edge episode with f_s 0.30 passes at q >= 0.30 x 0.922 + 0.70 x 0.207 - 0.072 = 0.3495,
with f_s 0 at q >= 0.135. A nominal episode passes with probability ~ (1 - q_pct) x its time-out rate ~ 0.95 x 0.994 = 0.944, so the 90 % gate
is reachable, and an edge episode passes as often as a nominal one only if it tracks as well GIVEN its command mix.
f_s comes from the env glue (mdp/adr.py adr_count: |cmd| < the tracking term's cmd_thr, counted per step = the reward's own standing gate).
The reference is a ring (QuantileRef, CPU float64) refitted whenever nominal episodes enter it; an episode is scored against the reference
BEFORE its own batch enters (never its own reference). Until the ring is full, no episode is scored (edges counted as skipped: no widening
and no shrinking). The reference must compare one tracking kernel: when the tracking term's parameters change (the std ladder steps), the
ring is cleared and every running episode is unscored (it straddles two kernels). The ring, its kernel and the per-side edge pass rates
ride in the checkpoint (state "ref"); a restored ring whose kernel is not the live one is dropped at the first gate call.
"""
from __future__ import annotations

import torch

SIDES = ("lo", "hi")
STATE_VERSION = 1
RULES = ("rho", "quantile")
REF_VAR_MIN = 1e-3          # var(f_s) of the reference below this (sd 0.032): the slope a - b is not identified -> a = b = mean q


def fit_line(q: torch.Tensor, f: torch.Tensor, var_min: float = REF_VAR_MIN) -> tuple:
    """least squares q ~ a f + b (1 - f) (= q ~ b + (a - b) f: slope s = cov(f, q) / var(f), b = mean q - s mean f, a = b + s)
    -> (a, b, True); var(f) < var_min (every episode at about the same standing share) -> (mean q, mean q, False)"""
    fm, qm = f.mean(), q.mean()
    vf = ((f - fm) ** 2).mean()
    if not bool(vf >= var_min):
        return float(qm), float(qm), False
    s = ((f - fm) * (q - qm)).mean() / vf
    b = qm - s * fm
    return float(b + s), float(b), True


class QuantileRef:
    """the quantile rule's reference (module doc): a ring of the last n timed-out nominal episodes (q, f_s), CPU float64; a, b, r05 refitted
    whenever entries arrive and the ring is full (None before)"""

    def __init__(self, n: int, pct: float):
        self.n, self.pct = int(n), float(pct)
        self.q = torch.zeros(self.n, dtype=torch.float64)
        self.f = torch.zeros(self.n, dtype=torch.float64)
        self.clear()

    def clear(self):
        self.pos, self.count = 0, 0
        self.a = self.b = self.r05 = self.line = None

    @property
    def ready(self) -> bool:
        return self.count >= self.n

    def add(self, q: torch.Tensor, f: torch.Tensor):
        """append (oldest dropped once full), then refit if full"""
        k = int(q.numel())
        if k == 0:
            return
        q, f = q.reshape(-1)[-self.n:].double(), f.reshape(-1)[-self.n:].double()
        k = int(q.numel())
        idx = (self.pos + torch.arange(k)) % self.n
        self.q[idx], self.f[idx] = q, f
        self.pos = (self.pos + k) % self.n
        self.count = min(self.n, self.count + k)
        if self.ready:
            self.refit()

    def refit(self):
        q, f = self.q[:self.count], self.f[:self.count]
        self.a, self.b, self.line = fit_line(q, f)
        self.r05 = float(torch.quantile(self.residual(q, f), self.pct))       # linear interpolation (= numpy's percentile)

    def residual(self, q: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
        return q - (self.a * f + self.b * (1.0 - f))

    def entries(self) -> tuple:
        """(q, f) oldest first"""
        if self.count < self.n:
            return self.q[:self.count].clone(), self.f[:self.count].clone()
        return torch.roll(self.q, -self.pos), torch.roll(self.f, -self.pos)


class AdrState:
    def __init__(self, groups, table: dict, num_envs: int, device, p_boundary: float = 0.25, rho: float = 0.85, n_buffer: int = 256,
                 t_hi: float = 0.9, t_lo: float = 0.6, delta: float = 0.05, w_min: float = 0.0, w_max: float = 1.0,
                 nominal_window: int = 1024, init: dict | None = None, rule: str = "rho", q_pct: float = 0.05, ref_n: int = 2048):
        self.groups = tuple(groups)
        assert self.groups and set(self.groups) <= set(table), f"[adr] groups {self.groups} not all in the table {sorted(table)}"
        self.p_boundary, self.rho, self.n_buffer = float(p_boundary), float(rho), int(n_buffer)
        self.t_hi, self.t_lo, self.delta, self.w_min, self.w_max = float(t_hi), float(t_lo), float(delta), float(w_min), float(w_max)
        self.nominal_window = int(nominal_window)
        assert 0.0 < self.p_boundary < 1.0 and 0.0 <= self.t_lo < self.t_hi <= 1.0 and 0.0 <= self.w_min <= self.w_max <= 1.0
        self.device = torch.device(device)
        self.num_envs = int(num_envs)
        self.params = {g: list(table[g]) for g in self.groups}                                      # parameter names, in order
        e = {g: torch.tensor([table[g][p] for p in self.params[g]], dtype=torch.float32, device=self.device) for g in self.groups}
        self.lo0 = {g: e[g][:, 0] for g in self.groups}
        self.hi0 = {g: e[g][:, 1] for g in self.groups}
        self.lo1 = {g: e[g][:, 2] for g in self.groups}
        self.hi1 = {g: e[g][:, 3] for g in self.groups}
        self.init = {g: float((init or {}).get(g, self.w_min)) for g in self.groups}
        self.w = {g: self._clamp(self.init[g]) for g in self.groups}
        K2 = 2 * len(self.groups)
        self.buf_n, self.buf_s = [0] * K2, [0] * K2
        self.last_gate = [None] * K2
        self.n_widen = {g: 0 for g in self.groups}
        self.n_shrink = {g: 0 for g in self.groups}
        self.n_decisions = 0
        self.nominal_q = None
        self.nominal_pass = None
        self.nominal_n = 0
        self.skipped = 0
        self.decisions = []                                                                    # [(group, side, mean, w_before, w_after)]
        self.env_group = torch.full((self.num_envs,), -1, dtype=torch.long, device=self.device)   # -1 = not a boundary env
        self.env_side = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.env_valid = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.rule, self.q_pct, self.ref_n = str(rule), float(q_pct), int(ref_n)
        assert self.rule in RULES, f"[adr] rule {self.rule!r} not in {RULES}"
        if self.rule == "quantile":
            assert 0.0 < self.q_pct < 0.5 and self.ref_n >= 64, f"[adr] quantile rule: q_pct in (0, 0.5), ref_n >= 64, got {q_pct}, {ref_n}"
            self.ref = QuantileRef(self.ref_n, self.q_pct)
            self.env_stand = torch.zeros(self.num_envs, device=self.device)   # steps of the running episode under a standing command
            self.env_steps = torch.zeros(self.num_envs, device=self.device)   # steps counted (= the episode length for a scored episode)
            self.edge_pass = [None] * K2                                        # per (group, side) running pass rate, window n_buffer
            self.kernel = None                                                  # the tracking kernel's parameters the ring was filled under
            self.kernel_changes = 0
            self.count_mismatch = 0                                             # scored episodes whose step count != their length
            self.score_n, self.score_s = [0] * (K2 + 1), [0] * (K2 + 1)       # run totals scored / passed per (group, side), [-1] nominal

    # ── ranges and draws ───────────────────────────────────────────────────────────────────────────────────────────────────────────
    def _clamp(self, w: float) -> float:
        return round(min(self.w_max, max(self.w_min, float(w))), 9)

    def bounds(self, g: str) -> tuple:
        """(lo, hi) tensors (num params of g,) at the current w_g"""
        w = self.w[g]
        return self.lo0[g] + w * (self.lo1[g] - self.lo0[g]), self.hi0[g] + w * (self.hi1[g] - self.hi0[g])

    def assign(self, n: int, generator: torch.Generator | None = None) -> tuple:
        """-> (group index (n,) long, -1 = not a boundary env; side (n,) long, 0 = lo, 1 = hi)"""
        u = torch.rand(n, device=self.device, generator=generator)
        k = torch.randint(len(self.groups), (n,), device=self.device, generator=generator)
        side = torch.randint(2, (n,), device=self.device, generator=generator)
        return torch.where(u < self.p_boundary, k, torch.full_like(k, -1)), side

    def draw(self, g: str, k: torch.Tensor, side: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
        """(n, num params of g): U(lo, hi) per env per parameter; the boundary envs of g exactly on lo (side 0) or hi (side 1)"""
        lo, hi = self.bounds(g)
        v = lo + torch.rand(k.shape[0], lo.shape[0], device=self.device, generator=generator) * (hi - lo)
        at = (k == self.groups.index(g)).unsqueeze(1)
        v = torch.where(at & (side == 0).unsqueeze(1), lo.expand_as(v), v)
        return torch.where(at & (side == 1).unsqueeze(1), hi.expand_as(v), v)

    def begin_episodes(self, ids: torch.Tensor, k: torch.Tensor, side: torch.Tensor, valid: torch.Tensor):
        """remember each new episode's boundary tag; valid = False for an episode that must not be scored (the initial reset)"""
        self.env_group[ids] = k
        self.env_side[ids] = side
        self.env_valid[ids] = valid
        if self.rule == "quantile":
            self.env_stand[ids] = 0.0
            self.env_steps[ids] = 0.0

    def count_steps(self, standing: torch.Tensor):
        """quantile rule, every env step: + 1 step, + standing (bool (num_envs,): the command the tracking reward will score next)"""
        self.env_stand += standing.float()
        self.env_steps += 1.0

    def check_kernel(self, key) -> bool:
        """quantile rule: key = the tracking kernel's parameters now. A change (not the first sight) clears the ring and unscores every
        running episode (module doc). -> True on a change"""
        if self.kernel is None or key == self.kernel:
            self.kernel = key
            return False
        self.kernel = key
        self.ref.clear()
        self.env_valid[:] = False
        self.kernel_changes += 1
        return True

    # ── the gate ───────────────────────────────────────────────────────────────────────────────────────────────────────────────────
    def end_episodes(self, ids: torch.Tensor, timed_out: torch.Tensor, q: torch.Tensor, length: torch.Tensor | None = None) -> list:
        """the episodes of `ids` ended (timed_out bool, q = mean per-step tracking kernel): score the boundary ones into their buffers
        against the CURRENT q_nom, then move q_nom / nominal_pass with this batch's nominal episodes. One GPU -> CPU copy.
        -> the decisions taken (group, side, mean, w_before, w_after). The quantile rule: _end_quantile (length = the episode lengths)."""
        if self.rule == "quantile":
            return self._end_quantile(ids, timed_out, q, length)
        g, s, v = self.env_group[ids], self.env_side[ids], self.env_valid[ids]
        timed_out = timed_out.bool()
        q = q.float()
        bnd, nom = v & (g >= 0), v & (g < 0)
        nom_to = nom & timed_out
        qn = self.nominal_q
        perf = timed_out & (q >= self.rho * qn) if qn is not None else torch.zeros_like(timed_out)
        head = torch.stack([nom_to.sum().float(), (q * nom_to).sum(), nom.sum().float(), (perf & nom).sum().float(), bnd.sum().float()])
        pairs = torch.stack([(g * 2 + s)[bnd].float(), perf[bnd].float()], 1).reshape(-1)
        host = torch.cat([head, pairs]).cpu().tolist()
        n_nom_to, sum_q, n_nom, n_nom_pass, n_bnd = host[:5]
        self.env_valid[ids] = False
        out = []
        if qn is None:
            self.skipped += int(n_bnd)
        else:
            for i in range(5, len(host), 2):
                d = self.record(int(host[i]), int(host[i + 1]))
                if d is not None:
                    out.append(d)
        a = 1.0 / self.nominal_window
        if n_nom_to > 0:
            m = sum_q / n_nom_to
            self.nominal_q = m if self.nominal_q is None else m + (1.0 - a) ** n_nom_to * (self.nominal_q - m)
            self.nominal_n += int(n_nom_to)
        if qn is not None and n_nom > 0:
            m = n_nom_pass / n_nom
            self.nominal_pass = m if self.nominal_pass is None else m + (1.0 - a) ** n_nom * (self.nominal_pass - m)
        return out

    def _end_quantile(self, ids: torch.Tensor, timed_out: torch.Tensor, q: torch.Tensor, length: torch.Tensor | None) -> list:
        """the quantile rule's end_episodes (module doc): ONE GPU -> CPU copy of the valid ended episodes (combo, time-out, q, f_s, steps
        - length); every edge episode scored against the reference as it stands BEFORE this batch, then the nominal pass rate, q_nom, and
        the ring takes this batch's timed-out nominal episodes"""
        g, s, v = self.env_group[ids], self.env_side[ids], self.env_valid[ids]
        steps = self.env_steps[ids]
        f = self.env_stand[ids] / steps.clamp(min=1.0)
        gap = (steps - length.float()).abs() if length is not None else torch.zeros_like(steps)
        rows = torch.stack([torch.where(g >= 0, 2 * g + s, torch.full_like(g, -1)).float(), timed_out.float(), q.float(), f, gap], 1)
        rows = rows[v].double().cpu()
        self.env_valid[ids] = False
        combo, to, qq, ff, gap = rows.unbind(1)
        to, nom = to > 0.5, combo < 0
        self.count_mismatch += int((gap > 0.5).sum())
        out = []
        if self.ref.ready:
            perf = to & (self.ref.residual(qq, ff) >= self.ref.r05)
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
        n_ref = int(ref.sum())
        if n_ref > 0:                                       # q_nom: the rho rule's reference, kept as a log (same running mean)
            m = float(qq[ref].mean())
            a = 1.0 / self.nominal_window
            self.nominal_q = m if self.nominal_q is None else m + (1.0 - a) ** n_ref * (self.nominal_q - m)
            self.nominal_n += n_ref
            self.ref.add(qq[ref], ff[ref])
        return out

    def record(self, combo: int, perf: int):
        """one boundary episode (combo = 2 group index + side, perf 0 / 1) into its buffer; a full buffer decides (module doc)"""
        self.buf_n[combo] += 1
        self.buf_s[combo] += int(perf)
        if self.buf_n[combo] < self.n_buffer:
            return None
        g, side = self.groups[combo // 2], SIDES[combo % 2]
        m = self.buf_s[combo] / self.buf_n[combo]
        before = self.w[g]
        if m >= self.t_hi:
            self.w[g] = self._clamp(before + self.delta)
            self.n_widen[g] += 1
        elif m <= self.t_lo:
            self.w[g] = self._clamp(before - self.delta)
            self.n_shrink[g] += 1
        self.last_gate[combo] = m
        self.buf_n[combo] = self.buf_s[combo] = 0
        self.n_decisions += 1
        d = (g, side, m, before, self.w[g])
        self.decisions.append(d)
        del self.decisions[:-64]
        return d

    # ── log and checkpoint ─────────────────────────────────────────────────────────────────────────────────────────────────────────
    def log_dict(self) -> dict:
        """flat {key: float} for the Curriculum/<term>/<key> log: per group w, per side buffer fill (n / n_buffer) and the last gate
        mean (-1 before the first decision); the nominal q and pass rate (-1 before the first estimate)"""
        out = {}
        for i, g in enumerate(self.groups):
            out[f"{g}_w"] = float(self.w[g])
            for j, sd in enumerate(SIDES):
                c = 2 * i + j
                out[f"{g}_{sd}_fill"] = self.buf_n[c] / self.n_buffer
                out[f"{g}_{sd}_gate"] = -1.0 if self.last_gate[c] is None else float(self.last_gate[c])
        out["nominal_q"] = -1.0 if self.nominal_q is None else float(self.nominal_q)
        out["nominal_pass"] = -1.0 if self.nominal_pass is None else float(self.nominal_pass)
        if self.rule == "quantile":            # nominal_pass above = the pass rate of nominal episodes under THIS rule
            for i, g in enumerate(self.groups):
                for j, sd in enumerate(SIDES):
                    e = self.edge_pass[2 * i + j]
                    out[f"{g}_{sd}_pass"] = -1.0 if e is None else float(e)
            r = self.ref
            out["ref_fill"] = r.count / r.n
            out["ref_a"] = -1.0 if r.a is None else float(r.a)             # -1 = no reference (ref_fill < 1)
            out["ref_b"] = -1.0 if r.b is None else float(r.b)
            out["ref_r05"] = -1.0 if r.r05 is None else float(r.r05)
            out["ref_line"] = -1.0 if r.line is None else float(r.line)   # 1 = the line fit, 0 = the mean (f_s spread too small)
            out["kernel_changes"] = float(self.kernel_changes)
            out["skipped"] = float(self.skipped)
        return out

    def settings(self) -> dict:
        out = dict(p_boundary=self.p_boundary, rho=self.rho, n_buffer=self.n_buffer, t_hi=self.t_hi, t_lo=self.t_lo, delta=self.delta,
                   w_min=self.w_min, w_max=self.w_max, nominal_window=self.nominal_window)
        if self.rule == "quantile":
            out.update(rule=self.rule, q_pct=self.q_pct, ref_n=self.ref_n)
        return out

    def state_dict(self) -> dict:
        """plain python (torch.load(weights_only=True) reads it): widths, buffers, last gates, counters, the settings they were made with;
        the quantile rule adds "ref" (the ring oldest first, its kernel, a / b / r05 for reading, the per-side edge pass rates)"""
        out = {"version": STATE_VERSION, "groups": list(self.groups), "w": dict(self.w),
               "buf_n": {f"{g}:{sd}": self.buf_n[2 * i + j] for i, g in enumerate(self.groups) for j, sd in enumerate(SIDES)},
               "buf_s": {f"{g}:{sd}": self.buf_s[2 * i + j] for i, g in enumerate(self.groups) for j, sd in enumerate(SIDES)},
               "last_gate": {f"{g}:{sd}": self.last_gate[2 * i + j] for i, g in enumerate(self.groups) for j, sd in enumerate(SIDES)},
               "n_widen": dict(self.n_widen), "n_shrink": dict(self.n_shrink), "n_decisions": self.n_decisions,
               "nominal_q": self.nominal_q, "nominal_n": self.nominal_n, "settings": self.settings()}
        if self.rule == "quantile":
            q, f = self.ref.entries()
            out["ref"] = {"rule": self.rule, "q_pct": self.q_pct, "n": self.ref_n, "q": q.tolist(), "f": f.tolist(), "kernel": self.kernel,
                          "a": self.ref.a, "b": self.ref.b, "r05": self.ref.r05, "line": self.ref.line, "kernel_changes": self.kernel_changes,
                          "edge_pass": {f"{g}:{sd}": self.edge_pass[2 * i + j] for i, g in enumerate(self.groups) for j, sd in enumerate(SIDES)}}
        return out

    def _load_ref(self, sd: dict) -> str:
        """quantile rule: the ring from a saved state (its last ref_n entries, refitted with THIS run's q_pct), its kernel (checked at the
        first gate call: another kernel drops it) and the per-side edge pass rates. None / a rho-rule state -> an empty ring."""
        self.ref.clear()
        self.kernel = None
        self.edge_pass = [None] * len(self.edge_pass)
        r = (sd or {}).get("ref")
        if not r or r.get("rule") != "quantile":
            return "; quantile rule: no reference in the checkpoint (an empty ring: nothing scored until it holds " f"{self.ref_n} episodes)"
        self.ref.add(torch.tensor(r["q"], dtype=torch.float64), torch.tensor(r["f"], dtype=torch.float64))
        self.kernel = r.get("kernel")
        self.kernel_changes = int(r.get("kernel_changes", 0))
        for i, g in enumerate(self.groups):
            for j, side in enumerate(SIDES):
                e = (r.get("edge_pass") or {}).get(f"{g}:{side}")
                self.edge_pass[2 * i + j] = None if e is None else float(e)
        return (f"; quantile rule: reference ring restored ({self.ref.count} of {self.ref_n} episodes"
                + (f", a {self.ref.a:.4f} b {self.ref.b:.4f} r05 {self.ref.r05:+.4f}" if self.ref.ready else "")
                + "; dropped at the first gate call if the tracking kernel differs)")

    def load_state_dict(self, sd: dict | None) -> str:
        """restore a saved state (module doc). None / no ADR state = every group at init. -> a one-line account"""
        if not sd:
            self.w = {g: self._clamp(self.init[g]) for g in self.groups}
            return ("no ADR state in the checkpoint: every group at adr_init " + ", ".join(f"{g} {self.w[g]:g}" for g in self.groups)
                    + (self._load_ref(None) if self.rule == "quantile" else ""))
        assert int(sd.get("version", 0)) == STATE_VERSION, f"[adr] checkpoint ADR state version {sd.get('version')} != {STATE_VERSION}"
        saved = sd.get("settings", {})
        same_n = int(saved.get("n_buffer", -1)) == self.n_buffer
        same_rule = saved.get("rule", "rho") == self.rule and (self.rule == "rho" or float(saved.get("q_pct", -1.0)) == self.q_pct)
        same_buf = same_n and same_rule              # a buffer of episodes scored under another rule is not this rule's evidence
        parts = []
        for i, g in enumerate(self.groups):
            if g in sd.get("w", {}):
                self.w[g] = self._clamp(sd["w"][g])
                self.n_widen[g] = int(sd.get("n_widen", {}).get(g, 0))
                self.n_shrink[g] = int(sd.get("n_shrink", {}).get(g, 0))
                for j, side in enumerate(SIDES):
                    key, c = f"{g}:{side}", 2 * i + j
                    self.buf_n[c] = int(sd["buf_n"].get(key, 0)) if same_buf else 0
                    self.buf_s[c] = int(sd["buf_s"].get(key, 0)) if same_buf else 0
                    lg = sd.get("last_gate", {}).get(key)
                    self.last_gate[c] = None if lg is None else float(lg)
                parts.append(f"{g} {self.w[g]:g} (restored)")
            else:
                self.w[g] = self._clamp(self.init[g])
                parts.append(f"{g} {self.w[g]:g} (adr_init: not in the checkpoint)")
        self.n_decisions = int(sd.get("n_decisions", 0))
        self.nominal_q, self.nominal_pass = None, None
        return ("checkpoint ADR state: " + ", ".join(parts)
                + ("" if same_buf else f"; buffers cleared ({'n_buffer' if not same_n else 'the pass rule'} changed)")
                + "; q_nom re-estimated from this run's first nominal episodes" + (self._load_ref(sd) if self.rule == "quantile" else ""))


def fill_steps(n_buffer: int, n_groups: int, episode_steps: int, p_boundary: float, num_envs: int) -> float:
    """expected env steps until one (group, side) buffer fills: n_buffer 2K T / (p_b N), every episode timing out at T steps"""
    return n_buffer * 2 * n_groups * episode_steps / (p_boundary * num_envs)
