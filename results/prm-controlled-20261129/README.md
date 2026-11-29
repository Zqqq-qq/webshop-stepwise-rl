# PRM encoding and data controlled comparison v1

This diagnostic follows PR #63 and the training mode measurement in PR #67. The expansion changed both training coverage and encoded inputs. All groups now use the same recursive training mode, per-prefix forward operator, trajectory-balanced terminal-return MSE, B1 initialization, seed 42 and optimizer schedule.

| Group | Trajectories | Encoding |
| --- | ---: | --- |
| common480-legacy | 480 | Original fit501 messages, ASIN augmentation and whole-trajectory acceptance/fallback; crop each prefix after its im_end/newline |
| common480-causal | 480 | Restored invalid-action feedback, actual policy-history budget and current causal ASIN encoding |
| full693-causal | 693 | Same current encoding, with all 213 recovered long trajectories included |

Each group gets 174 optimizer updates of eight trajectories (1392 presentations). Traverse the frozen693 order, filtering for the common groups, and cycle at the pool end. These are equal-update comparisons: about 2.90 passes over 480 or 2.01 over 693. They are not an exact replay of the previous two-epoch run, whose last batch had five trajectories. A versus B isolates the input view; B versus C tests adding the recovered data under this fixed budget. The legacy group deliberately reconstructs a historical training-only view; inference always uses the shared causal contract.

Freeze protocol.json and all encoded payload hashes before starting any group. Expected common coverage is 1899 prefixes with 387 changed prefixes across 102 tasks. Both 480 groups must have identical ordered IDs and targets. Record trainable parameter hashes to check identical initialization. Save step87 for diagnosis and step174 as the primary checkpoint, with strict pinned-runtime manifests and scoring contracts.

The controller holds both shared GPU locks, fails on a failed stage, and executes all three groups sequentially. It verifies each final checkpoint against saved in-process predictions in a separate process, then scores the same 64 natural trajectories and both replay branches. Evaluation inputs are hashed before training. Report all three, including direction accuracy on the 36 environment contrasts, signed click margin, branch-gap size and paired/natural total MSE. The 28 environment ties remain in paired MSE. Paired confidence intervals and denominators accompany the results.

The dev64 scores have already been revealed. These results are diagnosis on known data, not fresh acceptance evidence. Do not select checkpoints or tune budgets from intermediate scores. No automatic promotion to PPO. No test200 access, no recollection, and no change to the original 693 inventory.

The retained source runtime is d25e6164894c87fdea796bb73e3ee546807483d8. Launch from that clean worktree with its src on PYTHONPATH, while loading the versioned experiment script by absolute path. Never edit checkpoint identities to bypass runtime verification.
