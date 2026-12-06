# PR68 label-gate patch and saved-result review

2026-12-06, Qiu. Reviewed fixed head `8b7c6acd12fa13c5ade9f4d5937696ec282e246a`, following [Jun's patch request](https://github.com/Zqqq-qq/webshop-stepwise-rl/pull/68#issuecomment-7275507116) and [How's completed evidence](https://github.com/Zqqq-qq/webshop-stepwise-rl/pull/68#issuecomment-7454459025).

The frozen-pair-label patch passes review. The submitted complete package passes saved-file integrity, scoring-input parity and independent arithmetic checks. This does not certify fresh GPU inference, tensor/optimizer reload or independent generalization; the dev64 labels were already revealed.

## Patch and refusal checks

The summarizer reads `primary-pairs.jsonl` bytes once, checks SHA-256 against locked evaluation inputs, then parses that same buffer. It records the frozen label hash in the summary. NumPy is loaded only when numeric intervals are calculated, preserving the dependency-light label check.

Ran all four `test_prm_controlled.py` tests from the exact PR68 source snapshot. They passed. Also exercised the actual patched summarizer end-to-end using the earlier locked PR63 dev data and reference predictions duplicated into three fixture groups (a gate test, not the new experiment): original labels passed and returned 30/36 for every fixture group; flipping one environmental direction failed with the SHA error; appending only a blank line also failed. Both rejection cases created no comparison output. No actionable defect was found in the requested patch.

## Full evidence and execution records

[Results ZIP](https://github.com/Zqqq-qq/webshop-stepwise-rl/releases/download/data-v1/prm68-controlled-results-20261206.zip), 206,997,813 bytes, SHA-256 `79c333709663a2b252c7124181ae2b163829a68be4553c66a18c4350cc45a5d0`. All **124 payload hashes** passed using the root SHA256SUMS, separately from the six inner checkpoint manifests. The archived summarizer bytes match the reviewed Git snapshot exactly. Training execution remains `c87921cd26e6aadce19010918cfde77cea314e37`; the later summary source is `8b7c6acd`.

Recomputed all nine new score files plus three old reference files from the locked natural/target/alternative inputs. Input hashes, 64-task order, coverage, score finiteness, step-to-total sums and prefix token hashes/score positions/skip/fallback parity agree. Raw natural trajectories, pair labels and old reference prediction bytes match the previously audited PR63 archive; no new annotation or tokenizer re-encoding was performed. Pair environment deltas agree with the purchased terminal outcomes.

Saved run records show all three groups at 174 updates, eight tasks each, 1,392 presentations. Unique coverage is 480/480/693, A/B task order is identical, and all three recorded initial trainable digests match. Every original step87/174 checkpoint manifest and scoring contract payload hash passes. The nine score-file contract hashes point to the appropriate step174 checkpoint. Three recorded independent-process reload reports match their reference hashes and report zero error. These are checks of saved records and bytes, not newly deserialized weights or independently executed GPU reloads. Equal presentations correspond to about 2.90 passes for 480 tasks versus 2.01 for 693; data scale does not hold passes fixed.

## Independent metrics and intervals

Direction is evaluated on 36 non-tied environment pairs; 28 ties are excluded. Paired MSE averages both branch errors within task, then all 64 tasks. Natural MSE uses all 64 natural trajectories, with nonpurchase return zero.

| Scorer | Correct / 36 | Paired MSE, 64 tasks | Natural MSE, 64 tasks |
| --- | ---: | ---: | ---: |
| Old Arm4 reference | 30 | 0.085583255654 | 0.065287032135 |
| A: common480 legacy | 17 | 0.094927561972 | 0.097877574971 |
| B: common480 causal | 24 | 0.094824861084 | 0.085865659338 |
| C: full693 causal | 21 | 0.095578164485 | 0.084141772190 |

All 256 per-task result records, 24 aggregate metric values, and all 12 paired metric intervals independently match both old and patched archived summaries within `1e-12`. The paired intervals use NumPy default_rng(42), 10,000 task resamples and linear percentile endpoints.

| Difference | Direction accuracy (95% interval), pp | Paired MSE difference (95% interval) |
| --- | --- | --- |
| B minus A | +19.4444 [0, +38.8889] | -0.000102701 [-0.001707203, +0.001568482] |
| C minus B | -8.3333 [-27.7778, +8.3333] | +0.000753303 [-0.001379363, +0.002861473] |
| C minus old reference | -25.0000 [-44.4444, -5.5556] | +0.009994909 [-0.000650250, +0.020669854] |

B minus A natural MSE is -0.012011916, interval [-0.024570385,-0.001584811]; its signed click margin increases by +0.004623466, interval [+0.001736749,+0.007511730]. These support a diagnostic change in these two measures, while direction accuracy still touches zero. C minus B natural MSE is -0.001723887, interval [-0.004282716,+0.000945134]. Do not collapse these mixed findings into "encoding fixes the scorer" or "more data significantly helps". The old reference still has the best displayed point estimates. The C-minus-old direction interval is negative in this revealed set; that is not a new independent generalization experiment or an automatic model-selection authorization.

[Machine report including per-task values](pr68-controlled-validation.json) · [independent replay](../../scripts/audit_prm68_controlled_results.py).

```powershell
python scripts/audit_prm68_controlled_results.py --archive FULL_RESULTS_ZIP --reference-archive PR63_EVAL_ZIP --output NEW.json
```

Requires NumPy and the fetched reviewed Git commit. The replay executes no bundled controllers or model code. Fixed-source tests, actual summarizer positive/negative gate tests, original-evidence replay, compilation and repository checks passed. test200 stays frozen, `automatic_promotion=false`, and no GPU task was launched.
