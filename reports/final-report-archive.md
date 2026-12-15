# WebShop experiment archive

COMP7608A Team 32, 15 December 2026. This index accompanies the six-page course report. The [data-v1 release](https://github.com/Zqqq-qq/webshop-stepwise-rl/releases/tag/data-v1) hosts the experiment artifacts. The links below identify the records behind each comparison.

## Base-model pilot

The [paired pilot results](https://github.com/Zqqq-qq/webshop-stepwise-rl/blob/main/results/qwen-base-pilot-2026-11-19/paired-summary.json) compare Qwen2.5-1.5B-Instruct with Qwen3-1.7B on eight shared tasks. The [supervised training record](https://github.com/Zqqq-qq/webshop-stepwise-rl/pull/18) documents the adapter used for B1.

## Frozen scorer

[Checkpoint record and selection evidence](https://github.com/Zqqq-qq/webshop-stepwise-rl/pull/59#issuecomment-7190268995). Table 1 describes the original fit501 scorer after 126 updates. Verify the SHA-256 of its prm-manifest.json against the manifest recorded for PPO.

```text
826f9cce3a51365ec6bf02fb10574ca4990010a8927e9082b5a0383fd028b01c
```

## Training logs

Figure 2 uses the [stepwise PPO archive](https://github.com/Zqqq-qq/webshop-stepwise-rl/releases/download/data-v1/ppo70-sixstep-seed43-final-20261203.zip) and [terminal-only PPO archive](https://github.com/Zqqq-qq/webshop-stepwise-rl/releases/download/data-v1/ppo70-six-step-terminal-seed43-20261205.zip). For each of 131 updates, average environment returns within the batch, counting non-purchases as zero. Plot the trailing mean of ten complete batch averages, starting at update 10.

## Evaluation checks

Tables 2 and 3 use the same 160 historical development tasks. The paired intervals resample task IDs, holding the trained policies fixed.

- [Three-action reward comparison, seeds 42 and 43](https://github.com/Zqqq-qq/webshop-stepwise-rl/pull/70#issuecomment-7346363917)
- [Six-action comparison and supervised baseline, seed 43](https://github.com/Zqqq-qq/webshop-stepwise-rl/pull/72#issuecomment-7441227211)
- [Supplementary comparison of training caps, seed 43](https://github.com/Zqqq-qq/webshop-stepwise-rl/pull/70#issuecomment-7403846815)
