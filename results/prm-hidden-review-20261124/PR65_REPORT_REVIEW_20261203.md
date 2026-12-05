# PR65 updated sections 6.3/6.4: Qiu statistical review

2026-12-03. Assignment: [Leo's report handoff](https://github.com/Zqqq-qq/webshop-stepwise-rl/pull/65#issuecomment-7375793923). Reviewed the latest report at commit `215bb78ab5a7dd708bab27811ae1a4a76445d239`, including Zqqq's subsequent method/conclusion update. File: `reports/final-report-experiments-draft.md`, SHA-256 `013f92994b9b6fecda377d06b32ab32100729942ea6ef816f622996c76136ced` (Git blob bytes).

Conclusion: sections 6.3 and 6.4 pass the assigned statistical/source review without a required text change. This supersedes the 2026-11-28 review only for these newly updated sections. It does not certify course submission readiness, other members' method/identity reviews, or the pending same-device six-vs-three results.

## Section 6.3: independent dev64 scorer results

Reopened the original evaluation ZIP, SHA-256 `ae7ebc7e9a6382599dfcb5da7254cf2099cfbc3ae433afa24c52625ecd0c43d9`. All 68 payload checksums passed. Recomputed from the nine raw prediction files and original natural/paired trajectories, checking frozen task order, input hashes, prefix input hash/position parity across scorers, finite scores and telescoping sums. Reloaded the original page annotations and checked their correspondence to locked pages; no relabeling was performed.

The complete recomputed JSON is exactly equal to [the committed independent audit](pr63-independent-review-qiu.json), not merely equal after report rounding. All report values agree:

| Scorer | Direction correct / 36 | Paired trajectory MSE | Natural trajectory MSE |
| --- | ---: | ---: | ---: |
| Old Arm 4 | 30 | 0.085583255654 | 0.065287032135 |
| Epoch 1 | 19 | 0.099910365978 | 0.077296647161 |
| Epoch 2, primary | 23 | 0.094630182264 | 0.084426870498 |

The paired MSE first averages the squared error of the two branches within each task, then averages over all 64 tasks. Direction accuracy uses only the 36 pairs with nonzero environmental outcome differences; 28 ties are excluded from that denominator. Epoch2 minus old direction difference is -19.444444 percentage points, CI [-38.888889, 0]; paired MSE difference is +0.009046926610, CI [-0.002088201572, +0.020124250973]. NumPy default_rng(42), 10,000 task-paired resamples. Signed click margin 0.095801447829 to 0.002314724856 is also correctly rounded in the report.

The report correctly says the primary point estimates do not improve, while avoiding a blanket claim of significant degradation from intervals touching/crossing zero. The page annotation count is 13 determinate/23 abstained, with aggregate-result exposure disclosed. Of the 13 determinate page preferences, 11 agree with the environmental direction and 2 disagree, as retained in the original audit; this is not a fully blind V+ subset. The report's shorter description does not misstate this. Already revealed dev64 results and #68 diagnostics are not presented as fresh generalization evidence or as approval to replace the PPO scorer.

## Section 6.4: five-group PPO val160 results

Reran [the independent five-group replay](../../scripts/audit_ppo70_final_validation.py) on the formal ZIP, SHA-256 `1ab42de5a9410c23e87984318e1d1eb561dd9d5cc18ccd526d3d7ad0d2d1597e`. All 437 payload checksums, 800 frozen-order trajectory identities, config/source/adapter checks and 3,200 paired table cells passed again. The regenerated report is exactly equal to [the committed machine result](ppo70-final-validation.json).

All five report rows agree with the raw results: full successes 54/32/38/36/39; environment returns 0.689052083333 / 0.644104166667 / 0.668583333333 / 0.668687500000 / 0.681604166667; generated action turns 642/497/499/496/504. Nonpurchase outcomes remain zero-return failures in the denominator; purchasing alone is not a full success.

Neural minus terminal per-seed return differences are +0.024479166667 / +0.012916666667. Their task-cluster mean is +0.018697916667, CI [+0.004373697917, +0.032970052083]. Success differences are +3.75/+1.875 percentage points; pooled +2.8125, CI [0,+5.9375]. The procedure averages both seed effects within each task before resampling 160 tasks, using NumPy default_rng(42), 2,000 resamples and linear percentile intervals. It does not treat 320 repeated tasks as independent or estimate training-seed uncertainty.

The report correctly limits inference to these two observed seeds and historically used val160, retains B1's best score/success rate, and does not claim established success-rate improvement, fresh finaltest performance, or faithful reproduction of the original paper. Historical actual generated-token totals remain unknown; action counts are not token counts. Six-step training completion is kept separate from pending same-device evaluation results. test200 stays frozen.

## Validation and handoff

Both original-evidence replay outputs exactly match the previously committed JSON objects; all displayed report values were checked at their stated precision. Repository documentation checks passed. No model inference, GPU training, optimizer-state deserialization or new annotation was performed in this review. No implementation change or new unit test is needed for this prose review.

The current report remains a Chinese technical working draft. Abstract/introduction/related work, contribution statement, references, reproducibility appendix, official course formatting and final submission are outside this approval. The future section 6.5 comparison requires the actual two same-device val160 files and metadata before Qiu can recompute it.
