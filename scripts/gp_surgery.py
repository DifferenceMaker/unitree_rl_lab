"""gp1 (2026-12-22): the warm-start surgery for the goal-pose walk -- the parent's checkpoint with ZERO first-layer columns appended for
the new inputs, written as a transplant milestone the queue can resume (JOB_VALIDITY 8: a width change needs a pre-made padded parent;
train.py's maybe_load_with_history only handles a one-frame -> history expansion, _safe_resume loads strict).

    python -I scripts/gp_surgery.py                                   # s10_t90 -> milestone_checkpoints/gp1_s10_t90_pad465_2026-12-22
    python -I scripts/gp_surgery.py --parent <milestone dir> --out <milestone dir> --check-only

THE LAYOUT (mdp/gp.py, robots/h1_2/gp_env_cfg.py): the parent's policy group = 5 history frames, term-major, velocity_commands LAST
(columns 435..449); the goal walk puts goal_slots in exactly those columns and goal_fine (3 per frame x 5 = 15) after them: 450 -> 465.
The critic (no history): velocity_commands LAST (117..119) -> goal_slots there, goal_fine (3) + goal_privileged (8) after: 120 -> 131.

THE SURGERY. actor mlp.0.weight (512, 450) -> (512, 465) with the 15 new columns 0; critic mlp.0.weight (512, 120) -> (512, 131) with
11 new columns 0; every other tensor, the iteration (204944), the ADR state (infos) and the optimizer's step counts untouched. Adam's
moments of the two widened layers: exp_avg 0 in the new columns (no direction yet), exp_avg_sq = the row's mean over the command
columns (each new weight's first steps are scaled like its row's command weights', not the 3x sign step of a zero second moment).
No observation normaliser exists (agent.yaml obs_normalization false for both nets): nothing else has the input width.

THE PROOF (printed, and written to surgery.json): for random inputs with RANDOM values in the new columns, max |a_parent(x) -
a_padded(x, new)| in float64 (the surgery's own error: 0 up to rounding) and float32; the same for the critic's value.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import shutil

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
AIL = os.path.abspath(os.path.join(HERE, "..", "..", "aspired-isaac-lab"))
PARENT_DIR = os.path.join(AIL, "milestone_checkpoints", "s10_t90_2026-12-19")
OUT_DIR = os.path.join(AIL, "milestone_checkpoints", "gp1_s10_t90_pad465_2026-12-22")

FIRST = "mlp.0.weight"
LAYERS = ("mlp.0", "mlp.2", "mlp.4", "mlp.6")       # rsl_rl MLPModel: Linear, ELU, Linear, ELU, Linear, ELU, Linear (agent.yaml: elu)
ACTOR = dict(width=450, new=15, cmd_cols=list(range(435, 450)), opt_index=1)     # 5 frames x 90; velocity_commands = 435..449
CRITIC = dict(width=120, new=11, cmd_cols=[117, 118, 119], opt_index=9)          # no history; velocity_commands = 117..119


def md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def mlp_forward(sd: dict, x: torch.Tensor) -> torch.Tensor:
    """the rsl_rl MLPModel's deterministic output from its state dict (no normaliser): ELU between the four Linear layers"""
    h = x
    for i, name in enumerate(LAYERS):
        h = F.linear(h, sd[f"{name}.weight"].to(x.dtype), sd[f"{name}.bias"].to(x.dtype))
        if i < len(LAYERS) - 1:
            h = F.elu(h)
    return h


def pad_layer(W: torch.Tensor, new: int) -> torch.Tensor:
    return torch.cat([W, torch.zeros(W.shape[0], new, dtype=W.dtype, device=W.device)], dim=1)


def pad_checkpoint(ckpt: dict, actor=ACTOR, critic=CRITIC) -> dict:
    """a copy of the rsl_rl checkpoint with the zero columns appended (module doc)"""
    out = {k: v for k, v in ckpt.items()}
    opt = copy.deepcopy(ckpt["optimizer_state_dict"])
    for key, spec in (("actor_state_dict", actor), ("critic_state_dict", critic)):
        sd = {k: v.clone() for k, v in ckpt[key].items()}
        W = sd[FIRST]
        assert tuple(W.shape[1:]) == (spec["width"],), f"[gp surgery] {key} {FIRST} {tuple(W.shape)} is not width {spec['width']}"
        assert not any("normalizer" in k for k in sd), f"[gp surgery] {key} carries an observation normaliser: widen it too"
        sd[FIRST] = pad_layer(W, spec["new"])
        out[key] = sd
        st = opt["state"].get(spec["opt_index"])
        assert st is not None and tuple(st["exp_avg"].shape) == tuple(W.shape), \
            f"[gp surgery] optimizer slot {spec['opt_index']} is not {key}'s {FIRST} {tuple(W.shape)}"
        st["exp_avg"] = pad_layer(st["exp_avg"], spec["new"])
        v = st["exp_avg_sq"]
        row = v[:, spec["cmd_cols"]].mean(dim=1, keepdim=True)
        st["exp_avg_sq"] = torch.cat([v, row.expand(-1, spec["new"]).clone()], dim=1)
    out["optimizer_state_dict"] = opt
    return out


@torch.no_grad()
def max_gap(sd_par: dict, sd_pad: dict, width: int, new: int, n: int = 512, seed: int = 0, dtype=torch.float64, scale: float = 1.0) -> float:
    """max |f_parent(x) - f_padded(x, z)| over n random x ~ N(0, scale^2) and RANDOM z in the new columns ~ N(0, 1)"""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, width, generator=g, dtype=torch.float64) * scale
    z = torch.randn(n, new, generator=g, dtype=torch.float64)
    a = mlp_forward(sd_par, x.to(dtype))
    b = mlp_forward(sd_pad, torch.cat([x, z], dim=1).to(dtype))
    return float((a - b).abs().max())


def check(parent: dict, padded: dict) -> dict:
    """every non-widened tensor bit-identical, the widened layers identical in their old columns and 0 in the new, the gaps"""
    res = {}
    for key, spec in (("actor_state_dict", ACTOR), ("critic_state_dict", CRITIC)):
        p, q = parent[key], padded[key]
        assert set(p) == set(q), f"[gp surgery] {key} keys differ"
        for k in p:
            if k == FIRST:
                assert torch.equal(q[k][:, :spec["width"]], p[k]) and bool((q[k][:, spec["width"]:] == 0).all()), f"[gp surgery] {key} {k}"
            else:
                assert torch.equal(p[k], q[k]), f"[gp surgery] {key} {k} changed"
        res[key] = {"width": [spec["width"], spec["width"] + spec["new"]],
                    "gap_f64": max_gap(p, q, spec["width"], spec["new"]),
                    "gap_f32": max_gap(p, q, spec["width"], spec["new"], dtype=torch.float32),
                    "gap_f64_wide_inputs": max_gap(p, q, spec["width"], spec["new"], scale=3.0)}
    assert padded["iter"] == parent["iter"], "[gp surgery] iteration changed"
    assert repr(padded.get("infos")) == repr(parent.get("infos")), "[gp surgery] infos (the ADR state) changed"
    po, qo = parent["optimizer_state_dict"], padded["optimizer_state_dict"]
    assert po["param_groups"] == qo["param_groups"], "[gp surgery] optimizer param groups changed"
    for i, s in po["state"].items():
        t = qo["state"][i]
        assert float(s["step"]) == float(t["step"]), f"[gp surgery] optimizer step {i}"
        if i not in (ACTOR["opt_index"], CRITIC["opt_index"]):
            assert torch.equal(s["exp_avg"], t["exp_avg"]) and torch.equal(s["exp_avg_sq"], t["exp_avg_sq"]), f"[gp surgery] slot {i} changed"
    res["iter"] = int(padded["iter"])
    res["optimizer_steps"] = {"actor": float(qo["state"][ACTOR["opt_index"]]["step"]), "critic": float(qo["state"][CRITIC["opt_index"]]["step"])}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parent", default=PARENT_DIR, help="the parent milestone dir (one model_*.pt)")
    ap.add_argument("--out", default=OUT_DIR, help="the transplant milestone dir to write")
    ap.add_argument("--check-only", action="store_true", help="pad in memory and print the proof; write nothing")
    a = ap.parse_args()
    cks = sorted(f for f in os.listdir(a.parent) if f.startswith("model_") and f.endswith(".pt"))
    assert len(cks) == 1, f"[gp surgery] {a.parent}: expected one model_*.pt, got {cks}"
    src = os.path.join(a.parent, cks[0])
    parent = torch.load(src, map_location="cpu", weights_only=False)
    padded = pad_checkpoint(parent)
    res = check(parent, padded)
    res.update(parent_checkpoint=os.path.relpath(src, AIL), parent_md5=md5(src))
    print(json.dumps(res, indent=1))
    if a.check_only:
        return
    assert not os.path.exists(a.out) or not os.listdir(a.out), f"[gp surgery] {a.out} exists and is not empty: not overwritten"
    os.makedirs(a.out, exist_ok=True)
    dst = os.path.join(a.out, cks[0])
    torch.save(padded, dst)
    res["padded_md5"] = md5(dst)
    reloaded = torch.load(dst, map_location="cpu", weights_only=False)
    res["reload_check"] = check(parent, reloaded)
    shutil.copy(os.path.join(a.parent, "overrides.json"), os.path.join(a.out, "parent_overrides.json"))
    with open(os.path.join(a.out, "surgery.json"), "w") as f:
        json.dump({"what": "gp1 transplant (design of 2026-12-22 afternoon): the parent with zero first-layer columns for the goal-pose inputs (scripts/gp_surgery.py)",
                   "actor": ACTOR, "critic": CRITIC, **res}, f, indent=1)
    slug = os.path.basename(os.path.normpath(a.out))
    with open(os.path.join(a.out, "MILESTONE.md"), "w") as f:
        f.write(f"# Milestone: {slug}\n\n"
                f"TRANSPLANT (not a training result), written by unitree_rl_lab-ik scripts/gp_surgery.py on 2026-12-22.\n"
                f"Parent: {os.path.basename(os.path.normpath(a.parent))}/{cks[0]} (md5 {res['parent_md5']}), iteration {res['iter']}.\n"
                f"Change: actor first layer 450 -> 465 inputs, critic first layer 120 -> 131 inputs, the new columns ZERO (the goal-pose walk's\n"
                f"goal_fine / goal_privileged inputs, robots/h1_2/gp_env_cfg.py); Adam exp_avg 0 and exp_avg_sq = the row's mean over the\n"
                f"command columns in the new columns; everything else bit-identical (surgery.json: the checks and the action / value gaps).\n"
                f"Use: WARMSTART=milestones/{slug} with the gp gene (study_gp) on TASK Unitree-H1_2-LM7U. Without the gene the widths do not match.\n"
                f"md5 {res['padded_md5']}\n")
    print(f"[gp surgery] wrote {dst} (md5 {res['padded_md5']}) + surgery.json + MILESTONE.md + parent_overrides.json")


if __name__ == "__main__":
    main()
