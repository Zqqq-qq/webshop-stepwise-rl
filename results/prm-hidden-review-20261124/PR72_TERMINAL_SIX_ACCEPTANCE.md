# PR72: Qiu's independent six-step reward statistics

2026-12-06. [Zqqq's assignment](https://github.com/Zqqq-qq/webshop-stepwise-rl/pull/72#issuecomment-7439848999): recompute task-paired val160 means, full-success differences and 95% intervals. Jun separately reviews training configs, common actor/critic initialization and final checkpoints. This receipt accepts saved-output statistics only, not the entire training/checkpoint chain.

## Original evidence and pairing

Downloaded the [original evidence archive](https://github.com/Zqqq-qq/webshop-stepwise-rl/releases/download/data-v1/ppo70-six-step-terminal-seed43-20261205.zip): 17,786,099 bytes, SHA-256 `630d591b1ccd4e7bf54bb2c8ebf6c4a89b4baed16400e7abdd9c026fdda66276`. All **593 payload checksums** passed (594 ZIP entries including SHA256SUMS), with full manifest coverage. No packaged script or pickle was executed.

All four raw groups contain exactly 160 unique frozen tasks in order: B1, historical terminal-three, previously audited Arm4-six and new terminal-six. The ID file SHA is `45440d724b33e69e13916d0adbe243cc63ce3bd67677b8220feff9f30b866c36`. Per-row task instructions, run IDs and goal fingerprints agree with the corresponding metadata. Each effective config matches its raw-byte SHA and metadata payload. Common inference fields match: FP32, greedy, 10 actions, 128 tokens/action, context 2048, evaluation seed42, one attempt/task, no quantization. This evaluation seed is distinct from training seed43.

Recorded environment health, PyTorch version and rollout/model/common source hashes agree. Source bytes were checked against the packaged evaluation code. All three reference JSONLs exactly match earlier audited original hashes; this is historical-reference reuse, not fresh inference for all policies. The new terminal adapter bytes match the evaluation config SHA `ce41953bfdd992db9208b22f497ac446261e5944bb6d68616a71f1ec45b11170`; this byte-hash check does not deserialize tensors or establish optimizer/critic correctness. The effective terminal config SHA is `a70e89e45246431d00dda6128aac1be393a1510d07a999f4a1923c2065a656f5`; the evaluation-protocol template SHA points to the reused terminal-three config, not this effective new config. The replay checks the actual new config against runtime metadata.

## Independently recomputed endpoints

| Policy | Full / 160 | Full success | Purchases | Mean terminal environment return | Actions |
| --- | ---: | ---: | ---: | ---: | ---: |
| Historical B1 | 54 | 33.750% | 156 | 0.689052083333 | 642 |
| Historical terminal-three seed43 | 36 | 22.500% | 160 | 0.668687500000 | 496 |
| Arm4-six seed43 | 56 | 35.000% | 158 | 0.726291666667 | 590 |
| Terminal-six seed43 | 56 | 35.000% | 155 | 0.710770833333 | 641 |

A full success requires a purchase and final reward at least `1 - 1e-6`. A nonpurchase receives zero terminal return even if its last page score is positive. All 160 attempts stay in each denominator; terminal-six's five max-step failures and Arm4-six's two are retained. No context-limit failure occurs in these specific raw files. The report contains per-group raw/meta/config hashes and exact paired outcomes, rather than relying on purchase totals as success counts.

## Task-paired intervals

For each contrast, subtract outcomes on the same frozen task, then resample 160 task indices with replacement 2,000 times using NumPy default_rng(42), linear 2.5/97.5 percentile endpoints. Recomputed endpoints and all eight metric intervals match the bundled comparison within absolute tolerance `1e-12`.

| Contrast | Mean-return difference (95% interval) | Full-success difference (95% interval) |
| --- | --- | --- |
| Arm4-six minus terminal-six | +0.015520833333 [-0.026567708333, +0.059794270833] | 0 pp [-7.500, +7.500] pp |
| Arm4-six minus B1 | +0.037239583333 [-0.006359375000, +0.082187500000] | +1.250 pp [-5.625, +8.125] pp |
| Terminal-six minus B1 | +0.021718750000 [-0.025015625000, +0.068752604167] | +1.250 pp [-6.875, +8.765625] pp |
| Terminal-six minus historical terminal-three | +0.042083333333 [+0.003125000000, +0.076565104167] | +12.500 pp [+6.250, +19.375] pp |

The direct six-step reward comparison has **39 tasks full under both policies, 17 full only under Arm4, 17 full only under terminal, 87 full under neither**. Equal 56/160 totals do not imply identical per-task behavior or equivalence. All direct reward and B1 contrasts include zero; the highest observed mean is Arm4's, without established superiority. The terminal-six versus historical terminal-three contrast is supplementary and not the direct reward comparison.

These intervals describe task variation conditional on one training seed and historically used val160; they do not estimate training-seed uncertainty, prove generalization, or recover the paper's reported success-rate benefit. Do not use the apparent horizon gains to assert that increasing the horizon caused all gains or that reward-by-horizon interaction is established. Zqqq has confirmed development-only closure; test200 remains frozen and untouched.

## Token evidence and reproduction

The new terminal token audit binds to its raw rollout SHA, aligns all 160 task/repeat IDs and 641 action counts, and sums to **34,717** actual generated tensor-length tokens including stop tokens. Original token IDs are not stored. Recorded device is RTX 5060 Ti, PyTorch 2.8.0+cu128, reserved/allocated peaks 9,238/6,495 MiB and runtime 2,685.98 seconds. The runner SHA agrees with the archived runner. The current archive does not include Arm4's earlier token-counter file; its previously audited 28,713 count remains sourced to the earlier comparison audit. B1 and historical terminal-three full token totals are unknown; no decoded-text reconstruction is used.

[Machine report](pr72-terminal-six-validation.json) · [160-task paired table](pr72-terminal-six-paired.csv) · [replay script](../../scripts/audit_ppo72_terminal_results.py).

```powershell
python scripts/audit_ppo72_terminal_results.py --archive PATH_TO_ZIP --output NEW.json --paired-csv NEW.csv
```

Requires NumPy. Real-evidence end-to-end replay, existing metric/token-binding regressions, compilation and repository checks passed. No training, environment interaction or GPU replay was performed. The receipt is to be posted on PR72; report owners can adopt the verified numbers while keeping Jun's training/checkpoint signoff separate.
