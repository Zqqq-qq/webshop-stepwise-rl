# PR70 five-group val160 independent replay

Qiu, 2026-12-02. Assigned in [Zqqq's latest handoff](https://github.com/Zqqq-qq/webshop-stepwise-rl/pull/70#issuecomment-7345529354).

The five archived evaluation endpoints reproduce the published core results. This signs off the saved-output statistical replay only; Jun's three optimizer/RNG recovery boundaries remain a separate review.

## Evidence and checks

Downloaded the [formal evidence ZIP](https://github.com/Zqqq-qq/webshop-stepwise-rl/releases/download/data-v1/ppo70-final-evaluation-and-recovery-20261202.zip), SHA-256 `1ab42de5a9410c23e87984318e1d1eb561dd9d5cc18ccd526d3d7ad0d2d1597e`. All 437 payload checksums passed, including full manifest coverage. No archived controller or pickle was executed.

All 800 raw trajectories match the frozen 160-task order and metadata selected IDs. Frozen ID bytes: `45440d724b33e69e13916d0adbe243cc63ce3bd67677b8220feff9f30b866c36`. Each group has exactly one attempt per task; task instructions and goal fingerprints agree across policies. Config bytes match their metadata digests, actual policy parameters are recorded as FP32, and common evaluation fields agree: 10 steps, 128 new tokens, context 2048, greedy temperature 0, no 4-bit loading. Evaluation seed 42 is shared; training seeds 42/43 identify different policies.

Recorded execution hashes for rollout/model/common match the bundled source bytes, and all four final adapter bytes match the evaluation config hashes. These are provenance checks on saved evidence, not an independent GPU replay. Every one of the 3,200 outcome cells in the supplied task-paired CSV agrees with the raw trajectories. Each run's raw JSONL/meta/config/adapter SHA is retained in [the machine report](ppo70-final-validation.json).

## Recomputed endpoints

| Policy | Full reward / 160 | Success rate | Mean environment return | Generated action turns |
| --- | ---: | ---: | ---: | ---: |
| B1 | 54 | 33.750% | 0.689052083333 | 642 |
| terminal seed42 | 32 | 20.000% | 0.644104166667 | 497 |
| neural potential seed42 | 38 | 23.750% | 0.668583333333 | 499 |
| terminal seed43 | 36 | 22.500% | 0.668687500000 | 496 |
| neural potential seed43 | 39 | 24.375% | 0.681604166667 | 504 |

Success means purchased (`done=true`) with reward at least `1 - 1e-6`, not purchase alone. Environment return is final reward on purchase, otherwise zero. All 160 attempts remain in each denominator, including max-step failures (4/2/1/0/0 respectively); no context-limit failure occurs in this particular evidence. Non-purchase page-match scores are not credited as terminal return.

## Paired inference

Direction is neural potential minus terminal. First average the two seed differences within each frozen task, then resample the 160 task clusters. NumPy `default_rng(42)`, 2,000 resamples, linear percentile 95% interval. This independently implemented replay matches the archived comparison within absolute tolerance `1e-12`.

| Metric | Seed42 difference | Seed43 difference | Pooled difference | 95% interval |
| --- | ---: | ---: | ---: | --- |
| Environment return | +0.024479166667 | +0.012916666667 | +0.018697916667 | [+0.004373697917, +0.032970052083] |
| Full reward success | +3.750 pp | +1.875 pp | +2.8125 pp | [0, +5.9375] pp |

The return interval excludes zero under this task-cluster procedure, conditional on these two training seeds. The success interval touches zero; it does not establish an improvement in full-reward success or equivalence. B1 remains highest on both displayed endpoint metrics. These are historically used val160 results with inherited B1 SFT exposure, not a fresh finaltest or broad evidence across training seeds. test200 stays frozen.

Historical raw trajectories contain no original generated token IDs: all five actual token totals remain `null`; action turns are not token counts. Six-step training and the future same-device three-vs-six validation are separate, pending results.

## Reproduction and validation

From repository root with NumPy installed:

```powershell
python scripts/audit_ppo70_final_validation.py --archive PATH_TO_ZIP --output NEW_REPORT.json
python -m unittest discover -s tests -p test_ppo70_final_validation.py
```

The replay imports no bundled evaluation/summarization code and launches no model. Two regression checks guard against substituting a mutually shared wrong task order and resampling repeated seeds independently. The real-evidence replay, existing three six-vs-three evaluation regressions, source compilation, and repository checks passed.
