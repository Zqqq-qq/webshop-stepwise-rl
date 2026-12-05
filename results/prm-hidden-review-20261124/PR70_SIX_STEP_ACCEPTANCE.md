# Seed43 six-step versus three-step independent saved-output audit

2026-12-04, Qiu. [Assigned raw result](https://github.com/Zqqq-qq/webshop-stepwise-rl/pull/70#issuecomment-7384923041). [Protocol discussion](https://github.com/Zqqq-qq/webshop-stepwise-rl/pull/70#issuecomment-7402596533).

The supplied seed43 comparison reproduces. It is suitable for the report as a historical-val160 development result, with explicit historical-baseline reuse and single-seed limits. This is an independent replay of saved evidence, not independent GPU inference or local final-weight deserialization.

## Provenance and baseline reuse

The [comparison ZIP](https://github.com/Zqqq-qq/webshop-stepwise-rl/releases/download/data-v1/ppo70-val160-six-vs-three-20261204.zip) SHA-256 is `a65e4de5a6bb452662c533349e1054dbc6a4e733501af39153d6651c07a8a5ba`. All 46 payload checksums passed. All three complete raw files have 160 unique tasks in frozen order, matching metadata and the fixed ID file SHA `45440d724b33e69e13916d0adbe243cc63ce3bd67677b8220feff9f30b866c36`.

B1 and three-step raw bytes exactly match the previously audited originals (respectively `587e506482a237407816378171c8a74bc2247b12f853faabd2465a14ed7226bd` and `a645dbfab544daf19e71ffa6201c4be69cd38c7572fc710c2e7bccc0943f92aa`). The supplied new three-step replay has **68 rows**, the first 68 frozen IDs. Every semantic field, including all step observations/responses/actions/outcomes, matches the historical rows; only run ID and runtime differ. Its metadata declares the original 160 scheduled IDs, not 160 newly completed tasks. The remaining 92 tasks were not freshly replayed.

Historical three-step and fresh six-step configs differ only in adapter path and SHA. IDs, source hashes, precision, health/environment fingerprint and PyTorch `2.8.0+cu128` match. Config bytes match metadata SHA, recorded FP32 parameter dtype is consistent, and rollout/model/common bytes match the execution hashes. Both allow at most **10 evaluation actions**, 128 new tokens per action, context 2048 and greedy temperature 0. The new runner/device hashes agree; the six-step run records RTX 5060 Ti, driver 610.88, reserved peak 7,670 MiB, allocated peak 6,490 MiB, 2,468.75 seconds. Historical-baseline parity and exact replay support reuse, while not proving a fresh full paired rerun or bitwise GPU reproducibility over unseen remaining tasks. Adapter hashes are recorded execution identities here; the ZIP contains no final weight tensors to independently rehash.

## Endpoints and paired intervals

| Policy | Full success / 160 | Success rate | Mean terminal environment return | Actions | Actual generated tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| Historical B1 | 54 | 33.750% | 0.689052083333 | 642 | unknown |
| Historical three-step PPO seed43 | 39 | 24.375% | 0.681604166667 | 504 | unknown |
| Six-step PPO seed43 | 56 | 35.000% | 0.726291666667 | 590 | 28,713 |

Nonpurchase terminal returns are zero, including two six-step max-steps failures. Full success requires purchase and reward at least `1 - 1e-6`. All 160 attempted tasks remain in each denominator. The per-task CSV agrees on cohort membership and all 1,920 score/full/turn/early-partial cells. Early partial means purchased within three actions with positive reward strictly below the full-reward threshold; zero-reward purchases are not counted as partial reward.

| Difference | Observed | 95% task-paired bootstrap interval |
| --- | ---: | --- |
| Six minus three mean return | +0.044687500000 | [+0.016653645833, +0.075315104167] |
| Six minus three full success rate | +10.625 pp | [+5.000, +16.875] pp |
| Six minus B1 mean return | +0.037239583333 | [-0.006359375000, +0.082187500000] |
| Six minus B1 full success rate | +1.250 pp | [-5.625, +8.125] pp |

Independent NumPy `default_rng(42)`, 2,000 task-paired resamples, linear percentile intervals match the published statistics within `1e-12`. These intervals condition on a single training seed and historically used val160; they do not estimate uncertainty over training seeds or establish final-test generalization. The six-step point estimates exceed B1, but both B1 contrasts include zero: do not claim established superiority or equivalence. B1 remains best only **within the earlier five-group three-step experiment**, not among all now observed policies.

The runner wraps the actual generation tensor and records output length minus input length, including the stop token. Its separate token audit is bound to the raw JSONL SHA; all 160 task/repeat identities and all 590 per-turn counts align and sum to 28,713. Original token IDs are not saved, so this signs off saved tensor-length evidence rather than reconstructing token IDs or retokenizing decoded text. The full B1/three-step totals remain null and a relative token-efficiency improvement cannot be computed.

## Predeclared cohort and cases

The same 32 tasks are selected from historical B1 full purchases taking at least four actions. Three-step early partial purchases fall from 20 to 6; full successes rise from 8 to 18. These are descriptive counts within a selected diagnostic cohort, not a population failure-rate estimate. [Machine result](six-step-formal-validation.json) and [filled 32-task comparison](six-step-formal-cohort32.csv) retain exact actions/outcomes and frozen membership.

- Task104: six-step policy searches, opens the same product, selects `women`, then buys; reward 0.8, four actions. It still does not explicitly select `white` or a size. Historical three-step reward is 0.6 with three actions; B1 is 1.0 with six. The improvement does not establish complete specification satisfaction or exact per-attribute reward attribution.
- Task5604: six-step and historical three-step each buy without option selection, both reward 2/3 in three actions.
- Task4360: six-step and historical three-step each select the same size then purchase, both reward 0.8 in four actions; neither explicitly selects black. The six-step policy does not fix every illustrative failure.

Six six-step-trained evaluation tasks take more than six actions: 1586 (10, failure), 6077 (7, full), 6700 (7, partial), 6856 (7, partial), 7073 (8, full), 9448 (10, failure). This is allowed: training horizons 3/6 and the common evaluation limit 10 are distinct.

## Reporting and remaining scope

Existing results are enough to report the three-step reward comparison separately from this single-seed horizon experiment. There is **no six-step terminal-only arm**. To claim neural versus terminal superiority at a six-step training budget, or a reward-by-horizon interaction, an otherwise matched six-step terminal arm would be necessary. It is an additional unstarted experiment, not an already assigned or completed requirement. Recommend finishing the report with bounded claims; Zqqq should decide whether a broader research question justifies another training run. This audit starts no GPU work.

Recommend closing the current experimental evidence at the existing development evaluation with test200 still frozen. If the team wants an independent final test, it must first agree on and lock the checkpoint/config and final-test protocol; this review authorizes no test access and makes no final-test claim. Official course submission requirements and real-name-to-handle mapping remain for the responsible people to confirm.

Reproduction: `python scripts/audit_ppo70_six_step_results.py --archive PATH --output NEW.json --cohort-csv NEW.csv` (NumPy required). Real-evidence replay, token-binding regressions, existing evaluation regressions, source compilation and repository checks passed. The replayer executes no bundled controllers or model code.
