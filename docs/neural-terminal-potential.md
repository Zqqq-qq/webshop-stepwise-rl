# Neural terminal potential reward v1

The existing neural_progress arm pays prefix-value increments, whose episode total equals the PRM's final predicted value. A failed episode can therefore receive a positive cumulative learning reward when that final prediction is high.

The new, explicitly separate neural_potential arm uses the same frozen PRM and causal encoder, with gamma=1 and coefficient=1:

    r_t = environment_terminal_t + phi_after_t - phi_before_t
    phi_start = 0
    phi_terminal = 0

Earlier deltas are unchanged. On the last collected turn, replace the raw PRM increment by minus the sum of all earlier increments, then add the true environment terminal reward (purchase score, otherwise zero). Both completed purchases and a normal max_steps end close the potential. An interrupted or failed collection does not reach reward assignment or training.

For prefix predictions [0.5, 0.5, 0.875], a non-purchase produces rewards [0.5, 0, -0.5]. A purchase worth 0.75 produces [0.5, 0, 0.25]. A one-turn episode receives only its true environment reward. An empty reply or unscorable prefix carries the previous value; the final closing correction still applies.

The sum of learning rewards equals the environment return, up to floating point roundoff. This property removes an extra positive episode total from an incorrectly high final PRM prediction. It does not fix inaccurate action ordering, prove better PPO performance, or replace the PRM/data investigation.

Select this version explicitly in a ppo-smoke config copied from an otherwise identical neural_progress run:

    "reward_mode": "neural_potential",
    "reward_scheme_version": "neural-terminal-potential-v1"

Retain the same prm_config, checkpoint, manifest/config hashes, original pinned prm_runtime, external scoring contract and its SHA-256. Missing or unknown scheme versions are rejected. Existing reward modes keep their reward definitions. The one-update runner closes the separate PRM worker before PPO backward, as for neural_progress.

Turn-level reward_components retain the raw progress increment for diagnosis, the actual potential_delta used in training, terminal_outcome and combined reward. For the new arm, combined equals potential_delta plus terminal_outcome. Returns use the existing complete-episode gamma=lambda=1 suffix-return implementation.

Tests cover a failed episode with high page score, zero-score and partial-score purchases, a one-turn episode, empty/EOS-only and unscorable replies, and the unchanged neural_progress collector. The new arm is experimental; a real GPU engineering check and independent checkpoint reload are distinct from an outcome comparison. No larger PPO budget or evaluation split is changed by introducing the mode.
