"""OBSERVATION HISTORY on the s8 gene (2026-12-07): the POLICY sees the last H frames of its six terms -- an OPTION, off unless a job
calls it. With a history the policy can infer what one frame cannot show: joint friction, a command delay, a stuck ankle (s8 randomises
exactly those plants, dr_fric / dr_delay / dr_gain).

USE (a job's edit_raw, task Unitree-H1_2-LM7U, the s8 levers passed through unchanged):
    __import__("unitree_rl_lab.tasks.locomotion.robots.h1_2.s8_hist_env_cfg", fromlist=["x"]).study_s8_hist(self, history_length=5, <s8 levers>)
history_length <= 1 = no history = study_s8 exactly (gene_obs_history is then a no-op and the env.yaml is the s8 one).

WHAT CHANGES (Isaac Lab's own mechanism, ObservationGroupCfg.history_length + flatten_history_dim, read in isaaclab
managers/observation_manager.py and utils/buffers/circular_buffer.py):
  * observations.policy.history_length = H, flatten_history_dim = True -> every policy term gets a CircularBuffer of H frames
    (observation_manager.py:550-552 overrides the terms; :637-646 sizes them), so 90 inputs -> 90 H (450 at H = 5).
  * LAYOUT of the flattened vector: TERM-MAJOR, OLDEST FIRST inside each term (compute_group :408-433, CircularBuffer.buffer :80-90):
        [base_ang_vel t-4 .. t][projected_gravity t-4 .. t][joint_pos_rel t-4 .. t][joint_vel_rel ..][last_action ..][velocity_commands ..]
  * RESET: CircularBuffer.reset zeroes the env's slots and its push count (:96-110); the step's observation is computed AFTER the
    reset (manager_based_rl_env.py:221 _reset_idx -> :238 compute(update_history=True)) and the first append after a reset fills
    ALL H slots with that frame (circular_buffer.py:136-139). So the policy never sees the zeros: frame 1 of an episode = H copies.
  * NOISE / CLIP / SCALE are applied to the frame BEFORE it enters the history (compute_group :395-412: func -> modifiers -> noise ->
    clip -> scale -> append): each stored frame keeps the noise it was drawn with; frames are never re-noised.
  * the CRITIC is unchanged (one frame, 120 privileged inputs: it already reads base_lin_vel and joint_effort, and an unchanged
    critic loads the parent's weights exactly, which keeps s8's critic warm-up meaningful).
  * the MIRROR loss (symmetry_cfg mirror_h1_2_walk, coeff 0.1) mirrors each frame of a block with the one-frame map (mdp/symmetry.py).
  * warm start from the one-frame parent: utils/history_warmstart.py (train.py calls it), newest-frame columns = the parent's,
    older = 0, so the expanded network's action at iteration 0 equals the parent's.
  * deploy.yaml: every observations.<term>.history_length = H (the exporter already wrote it per term) + the obs_history block
    (utils/export_deploy_cfg.py) that the MovementModule checks its stacker against.
"""
from isaaclab.managers import ObservationTermCfg

from .s8_env_cfg import study_s8

S8_POLICY_TERMS = ("base_ang_vel", "projected_gravity", "joint_pos_rel", "joint_vel_rel", "last_action", "velocity_commands")
HISTORY_MAX = 15


def _policy_terms(group) -> list[str]:
    """the group's terms in the order the ObservationManager concatenates them (its own iteration: group_cfg.__dict__)"""
    return [k for k, v in group.__dict__.items() if isinstance(v, ObservationTermCfg)]


def gene_obs_history(cfg, history_length: int = 5):
    """the POLICY group observes its last H frames, flattened (module doc). H <= 1 = untouched (no history)."""
    H = int(history_length)
    if H <= 1:
        print(f"[s8_hist] history_length {history_length}: no history (the policy group untouched)", flush=True)
        return
    assert 2 <= H <= HISTORY_MAX, f"[s8_hist] history_length {H} outside [2, {HISTORY_MAX}]"
    P, C = cfg.observations.policy, cfg.observations.critic
    terms = _policy_terms(P)
    assert tuple(terms) == S8_POLICY_TERMS, f"[s8_hist] the s8 policy terms {S8_POLICY_TERMS} underneath, got {terms}"
    assert P.history_length is None and all(getattr(P, n).history_length == 0 for n in terms), "[s8_hist] no history underneath"
    assert P.concatenate_terms and P.concatenate_dim == -1, "[s8_hist] one concatenated policy vector underneath"
    assert C.history_length is None, "[s8_hist] the critic has no history underneath (and keeps none)"
    P.history_length = H
    P.flatten_history_dim = True
    print(f"[s8_hist] policy observation history {H} frames: 90 -> {90 * H} inputs, term-major oldest first; the critic unchanged",
          flush=True)


def study_s8_hist(cfg, history_length: int = 5, **s8_levers):
    """study_s8 (every lever passed through, defaults = the parent s7_t27_a) + the policy's observation history"""
    study_s8(cfg, **s8_levers)
    gene_obs_history(cfg, history_length)
