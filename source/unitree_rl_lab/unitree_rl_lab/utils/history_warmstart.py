"""Warm start of an observation-HISTORY policy from a ONE-frame checkpoint (2026-12-07).

THE LAYOUT (Isaac Lab 2.3.2, read from the source):
  * ObservationManager.compute_group (managers/observation_manager.py:393-433): per term, func -> modifiers -> noise -> clip -> scale,
    THEN the processed frame is appended to the term's CircularBuffer, and the term's output is buffer.reshape(num_envs, -1); the
    terms are concatenated in cfg order. CircularBuffer.buffer (utils/buffers/circular_buffer.py:80-90) is (num_envs, H, d) with the
    OLDEST frame first. So the flattened policy vector is TERM-MAJOR, oldest frame first inside each term block:
        [term_1(t-H+1) .. term_1(t)] [term_2(t-H+1) .. term_2(t)] ...      width sum_i H_i d_i
  * A group-level history_length overrides every term's (observation_manager.py:550-552).

THE EXPANSION. The parent's first layer is W (out, D) with D = sum_i d_i. The expanded layer W' (out, sum_i H_i d_i) gets W's columns of
term i at the NEWEST frame slot of term i's block and ZEROS at every older slot, so
    W' x_stacked + b = W x_newest + b
exactly whenever the newest frame equals the parent's observation: the network gives the parent's action whatever the older frames hold.
An empirical normaliser (rsl_rl EmpiricalNormalization, buffers _mean / _var / _std of shape (1, D)) is expanded by giving every slot
the statistics of ITS OWN term component (a tile), never zeros: a zero std would divide by eps alone. Adam's moments of the first-layer
weight: exp_avg = the parent's at the newest slot, 0 at older slots (no direction yet); exp_avg_sq = the tile (each new column starts
with the gradient scale of its term component, so its first steps are ~0.1 x a normal Adam step instead of ~3x with v = 0).

Pure torch: no isaaclab import at module level, so the test (scripts/test_obs_history.py) runs without the simulator.
"""
from __future__ import annotations

import copy

import torch

FIRST = "mlp.0.weight"                       # rsl_rl 5.0.1 MLPModel: the first nn.Linear of the actor's MLP
NORM_KEYS = ("obs_normalizer._mean", "obs_normalizer._var", "obs_normalizer._std")   # EmpiricalNormalization buffers, (1, D)


def history_index(frame_dims: list[int], hist: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
    """newest[j] = column of the stacked vector holding parent column j at the newest frame;
    src[c] = the parent column (term component) that stacked column c is a frame of."""
    assert len(frame_dims) == len(hist) and all(h >= 1 for h in hist), (frame_dims, hist)
    newest, src, o = [], [], 0
    for d, h in zip(frame_dims, hist):
        for _ in range(h):                   # frames oldest -> newest, each the term's d components
            src.extend(range(o, o + d))
        newest.extend(range(len(src) - d, len(src)))     # the term block's LAST frame
        o += d
    return torch.tensor(newest, dtype=torch.long), torch.tensor(src, dtype=torch.long)


def expand_checkpoint(ckpt: dict, frame_dims: list[int], hist: list[int], opt_index: int | None) -> dict:
    """A copy of an rsl_rl checkpoint whose actor reads the stacked vector (module doc). opt_index = the position of the actor's
    first-layer weight in the optimizer's parameter list (PPO: chain(actor.parameters(), critic.parameters())); None = drop nothing,
    expand nothing in the optimizer (the caller must then not load it)."""
    newest, src = history_index(frame_dims, hist)
    D, Dn = sum(frame_dims), int(src.numel())
    out = {k: v for k, v in ckpt.items()}
    sd = {k: v.clone() for k, v in ckpt["actor_state_dict"].items()}
    W = sd[FIRST]
    assert W.dim() == 2 and W.shape[1] == D, f"[hist] {FIRST} {tuple(W.shape)} is not a one-frame layer of width {D}"
    Wn = torch.zeros(W.shape[0], Dn, dtype=W.dtype, device=W.device)
    Wn[:, newest] = W                        # newest frame = the parent's columns; older frames = 0
    sd[FIRST] = Wn
    for k in NORM_KEYS:
        if k in sd:
            assert sd[k].shape[-1] == D, f"[hist] {k} {tuple(sd[k].shape)} != width {D}"
            sd[k] = sd[k][..., src].clone()  # every slot carries its own term component's statistics
    out["actor_state_dict"] = sd
    if opt_index is not None and "optimizer_state_dict" in ckpt:
        opt = copy.deepcopy(ckpt["optimizer_state_dict"])
        st = opt["state"].get(opt_index)
        if st is not None:
            assert tuple(st["exp_avg"].shape) == tuple(W.shape), f"[hist] optimizer slot {opt_index} is not {FIRST}: {tuple(st['exp_avg'].shape)}"
            m = torch.zeros_like(Wn)
            m[:, newest] = st["exp_avg"]
            st["exp_avg"] = m
            st["exp_avg_sq"] = st["exp_avg_sq"][:, src].clone()
        out["optimizer_state_dict"] = opt
    return out


def actor_action(actor, x: torch.Tensor) -> torch.Tensor:
    """the deterministic action of an rsl_rl MLPModel actor = what export_onnx writes: mlp(obs_normalizer(obs))"""
    return actor.mlp(actor.obs_normalizer(x))


def parent_actor_from(actor, parent_sd: dict):
    """the parent's one-frame actor rebuilt from the expanded actor's structure + the parent's state dict"""
    import torch.nn as nn

    par = copy.deepcopy(actor)
    W = parent_sd[FIRST]
    par.mlp[0] = nn.Linear(W.shape[1], W.shape[0], device=W.device, dtype=W.dtype)
    if NORM_KEYS[0] in parent_sd:
        from rsl_rl.modules import EmpiricalNormalization

        par.obs_normalizer = EmpiricalNormalization(W.shape[1]).to(W.device)
    par.load_state_dict(parent_sd, strict=True)
    return par.eval()


@torch.no_grad()
def max_action_gap(parent, expanded, frame_dims, hist, n: int = 256, seed: int = 0, col_scale=None,
                   dtype=torch.float64) -> float:
    """random one-frame observations x (N(0, 1) x col_scale per column) and random older frames (the same law, drawn
    independently): max |parent(x) - expanded(stack with newest = x)|. In float64 (the default, copies of both nets) the gap is
    the expansion's own error, ~1e-13; in float32 it adds the summation-order rounding of a 450-wide vs a 90-wide dot product,
    which grows with |a| (N(0, 2) inputs drive the parent to |a| ~ 300 and a 6e-5 float32 gap)."""
    newest, src = history_index(frame_dims, hist)
    if dtype is not None:
        parent, expanded = copy.deepcopy(parent).to(dtype), copy.deepcopy(expanded).to(dtype)
    p0 = next(expanded.parameters())
    dev, dt = p0.device, p0.dtype
    g = torch.Generator(device="cpu").manual_seed(seed)
    cs = torch.ones(sum(frame_dims)) if col_scale is None else torch.as_tensor(col_scale, dtype=torch.float32)
    x = (torch.randn(n, sum(frame_dims), generator=g) * cs).to(dev, dt)
    xs = (torch.randn(n, int(src.numel()), generator=g) * cs[src]).to(dev, dt)    # older frames: anything of the same scale
    xs[:, newest.to(dev)] = x
    return float((actor_action(parent, x) - actor_action(expanded, xs)).abs().max())


def policy_history_spec(env) -> tuple[list[str], list[int], list[int]]:
    """(term names, one-frame dims, history lengths) of the live env's POLICY group, read from its ObservationManager"""
    om = env.observation_manager
    names = list(om.active_terms["policy"])
    cfgs = om._group_obs_term_cfgs["policy"]
    flat = [int(torch.tensor(d).prod()) for d in om.group_obs_term_dim["policy"]]
    hist = [max(1, int(c.history_length or 0)) for c in cfgs]
    for n, c, f, h in zip(names, cfgs, flat, hist):
        assert h == 1 or c.flatten_history_dim, f"[hist] policy/{n}: history {h} without flatten_history_dim"
        assert f % h == 0, f"[hist] policy/{n}: width {f} not a multiple of history {h}"
    return names, [f // h for f, h in zip(flat, hist)], hist


def maybe_load_with_history(env, runner, path: str, log=print) -> bool:
    """train.py's warm start when the POLICY group has a history. Returns False (and does NOTHING) when the group has no history, or
    when the checkpoint already reads the stacked width (a history run resuming itself): the caller then loads as before. Otherwise
    loads the expanded checkpoint into the runner, checks the parent's action is reproduced, and returns True."""
    om = getattr(env, "observation_manager", None)
    if om is None or "policy" not in om.active_terms:
        return False
    names, frame, hist = policy_history_spec(env)
    if max(hist) <= 1:
        return False
    ckpt = torch.load(path, map_location=runner.device, weights_only=False)
    D_old, D_frame, D_new = int(ckpt["actor_state_dict"][FIRST].shape[1]), sum(frame), sum(f * h for f, h in zip(frame, hist))
    if D_old == D_new:
        return False
    if D_old != D_frame:
        raise SystemExit(f"[hist] checkpoint actor reads {D_old} inputs; the policy group's one frame is {D_frame} ({dict(zip(names, frame))}) "
                         f"and its history {D_new}: neither -- refusing to guess a layout")
    actor, critic = runner.alg.actor, runner.alg.critic
    assert actor.mlp[0].in_features == D_new, f"[hist] actor input {actor.mlp[0].in_features} != stacked width {D_new}"
    cW = ckpt["critic_state_dict"][FIRST]
    assert critic.mlp[0].in_features == cW.shape[1], (f"[hist] the critic's input changed ({cW.shape[1]} -> {critic.mlp[0].in_features}): "
                                                      "this loader expands the actor only")
    pnames = [n for n, _ in actor.named_parameters()]
    expanded = expand_checkpoint(ckpt, frame, hist, opt_index=pnames.index(FIRST))
    runner.alg.load(expanded, None, True)    # = OnPolicyRunner.load on the expanded dict: actor, critic, optimizer
    runner.current_learning_iteration = ckpt["iter"]
    was_training = actor.training
    gap = max_action_gap(parent_actor_from(actor, ckpt["actor_state_dict"]), actor.eval(), frame, hist)   # float64 copies
    actor.train(was_training)
    if not gap < 1e-9:
        raise SystemExit(f"[hist] the expanded actor does not reproduce the parent's action: max gap {gap:.3g} (float64)")
    log(f"[INFO]: obs history warm start: actor {D_old} -> {D_new} inputs ({' + '.join(f'{n} {d}x{h}' for n, d, h in zip(names, frame, hist))}; "
        f"term-major, oldest first); newest-frame columns = the parent's, older = 0"
        f"{', normaliser stats tiled' if NORM_KEYS[0] in ckpt['actor_state_dict'] else ' (no normaliser)'}; Adam m 0 / v tiled at the "
        f"older columns; critic unchanged ({int(cW.shape[1])} inputs); parent-action check (float64, 256 random obs) max |da| = "
        f"{gap:.1e}; iteration {ckpt['iter']}",
        flush=True)
    return True
