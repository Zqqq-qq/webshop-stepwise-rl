# Six-step PPO reward comparison on WebShop

This run completes the six-step terminal-only arm requested in [PR #70](https://github.com/Zqqq-qq/webshop-stepwise-rl/pull/70#issuecomment-7404628794). The two PPO arms started from B1 and a zero-initialized critic, used seed 43, followed the same ordered 522 training tasks over 131 updates, and allowed up to six actions per training episode. The training configurations match outside the reward mode and Arm4-specific scoring fields.

The three policies below used the same frozen val160 task order, FP32 greedy inference, up to ten actions per episode, and 128 new tokens per action. The Arm4 and B1 rows reuse previously audited original trajectories. A purchase with score at least 1 - 1e-6 counts as full success. An episode without a purchase receives zero environment return for this comparison.

| Policy | Mean shopping score | Full successes | Purchases |
| --- | ---: | ---: | ---: |
| B1 (SFT only) | 0.689052 | 54/160 | 156/160 |
| Six-step terminal-only PPO | 0.710771 | 56/160 | 155/160 |
| Six-step Arm4 stepwise-reward PPO | 0.726292 | 56/160 | 158/160 |

| Comparison | Mean score difference (95% paired interval) | Full success difference (95% paired interval) |
| --- | ---: | ---: |
| Arm4 PPO minus terminal-only PPO | +0.015521 [-0.026568, +0.059794] | 0.00 pp [-7.50, +7.50] |
| Arm4 PPO minus B1 | +0.037240 [-0.006359, +0.082188] | +1.25 pp [-5.63, +8.13] |
| Terminal-only PPO minus B1 | +0.021719 [-0.025016, +0.068753] | +1.25 pp [-6.88, +8.77] |

Arm4 obtained the highest observed mean shopping score. The two comparisons involving Arm4 have intervals that include zero. The intervals resample 160 paired task IDs with replacement 2,000 times, using NumPy seed 42 and percentile endpoints. They reflect uncertainty across tasks on the historically used val160 for one PPO training seed. Test200 remains frozen.

## Evidence for independent review

- [Release archive](https://github.com/Zqqq-qq/webshop-stepwise-rl/releases/download/data-v1/ppo70-six-step-terminal-seed43-20261205.zip) with packaged SHA-256 `630d591b1ccd4e7bf54bb2c8ebf6c4a89b4baed16400e7abdd9c026fdda66276`.
- `evaluation/` contains the original rollout JSONL, effective configurations and metadata for the three policies above, the frozen ID file, and the previously audited three-step terminal reference. The new terminal run also includes GPU timings and recorded generated-token counts.
- `training/` and `training-coverage.json` contain the original episode records and a 131-batch coverage index. The archive also contains the execution controller, frozen batch files, and both six-step training configurations.
- `checkpoint/` contains the final terminal-only policy adapter, critic and training state. The archive root contains the final independent-process reload report and `SHA256SUMS` for the payload.
- [comparison.json](comparison.json) includes machine-readable scores and intervals. [evidence.json](evidence.json) records the release asset and checkpoint hashes.

Execution and local arithmetic verification are complete. Independent review of the new terminal-only evidence is pending.
