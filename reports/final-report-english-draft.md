# Terminal and Stepwise Rewards for a Resource-Constrained WebShop Agent

**COMP7608A — Team 32 — Final Report (English working draft, 6 December 2026)**

**Registered members (order and spelling subject to final confirmation):** Liu Yuxiao; Lin Haoxiang; Zhang Qing; Qiu Yaxuan; Gu Junwei.

> **Draft status.** Qiu independently recomputed the matched six-step evaluation in Section 6.5 from archived rollouts. Jun independently verified both training configurations, the shared B1 adapter and zero-initialized critic, both final checkpoint identities, and the device-side reload records. The reserved `test200` split remains unused. [Statistical audit](https://github.com/Zqqq-qq/webshop-stepwise-rl/pull/72#issuecomment-7441227211) · [Training acceptance](https://github.com/Zqqq-qq/webshop-stepwise-rl/pull/72#issuecomment-7455147820)

## Abstract

We ask whether neural stepwise rewards improve mean WebShop shopping scores over terminal-only rewards under matched PPO training budgets. In this SPA-RL-inspired adaptation, we fine-tune Qwen2.5-1.5B-Instruct, train a separate neural progress scorer, and use the frozen scorer to shape rewards with terminal correction. We evaluate both reward arms on the same historical `val160` development tasks. Under a matched three-action training cap, neural shaping raises mean environment return by **0.01870** across two training seeds (95% task-paired interval **[+0.00437, +0.03297]**). The full-success rate difference is **+2.81 percentage points** (95% interval **[0, +5.94]**). Under a matched six-action cap for seed 43, the neural and terminal-only arms average **0.72629** and **0.71077**, a difference of **+0.01552** (95% task-paired interval **[−0.02657, +0.05979]**). Each achieves **56/160** full successes, with a full-success difference interval of **[−7.5, +7.5] percentage points**. Independent recomputation confirms both sets of estimates. The reserved `test200` split remains unused. The evidence supports a mean-score gain at three actions. At six actions the estimated gain remains uncertain, and the development results provide limited support for the success-rate improvement reported by SPA-RL.

## 1. Introduction

Interactive language agents must act under a sequence of partially informative observations rather than answer a single static question. In WebShop, an instruction might specify a product category, color, clothing fit, variant size, and price limit. The agent searches, follows result links, optionally configures variants, and purchases. A valid action sequence may end in a purchase while achieving only partial task reward. Consequently, a binary description such as “the agent bought something” misses important aspects of instruction satisfaction [1].

Delayed terminal feedback creates a credit-assignment problem for reinforcement learning: an unsuccessful final purchase does not identify which earlier search or attribute-selection choice was responsible. SPA-RL investigates stepwise progress attribution to distribute evidence about task completion over agent actions [2]. However, the quality of learned progress signals, their causal availability at the moment an action is chosen, and their effect on actual policy behavior require separate validation. More reward signals do not necessarily produce more correct purchases.

The primary research question is whether a frozen neural stepwise reward yields a higher **mean WebShop environment return** than terminal-only feedback when the two arms use matched PPO training budgets. We report full-reward success as a complementary outcome. The SFT policy B1 is the shared starting point and an auxiliary baseline. Independent scorer checks help characterize the reward signal.

The proposal examined a fixed, rule-based potential under a shared training schedule. The main experiments extend the reward comparison to a learned potential under separate three-action and six-action caps. An additional seed 43 analysis holds the neural reward fixed and varies the training cap. All policy comparisons use the frozen `val160` development set. [Proposal](proposal-submission.md) · [Three-step comparison](https://github.com/Zqqq-qq/webshop-stepwise-rl/pull/70#issuecomment-7346363917) · [Six-step comparison](https://github.com/Zqqq-qq/webshop-stepwise-rl/pull/72#issuecomment-7441227211)

This study is a **SPA-RL-inspired reproduction and adaptation on WebShop**. It implements supervised fine-tuning, neural progress-model training, PPO with stepwise feedback, and paired evaluation on a shared task list. We archive task mappings, checkpoint identities, reward definitions, and trajectories to support independent checks.

## 2. Related Work

**WebShop and grounded web interaction.** WebShop is a simulated shopping environment with realistic product text, instruction following, search, navigation, variant selection, and purchasing [1]. Its automatically computable task reward creates a convenient setting for studying multi-action agents, but observations and the terminal reward require careful interpretation. In particular, a high match score on a product page is not interchangeable with the outcome of a completed purchase.

**Stepwise progress attribution.** SPA-RL primarily uses Llama-3.2-3B-Instruct and combines learned stepwise contributions with feedback on action executability. Our adaptation uses Qwen2.5-1.5B-Instruct and a frozen neural scorer of causal interaction prefixes. PPO receives a potential difference at each action and a terminal correction that anchors cumulative reward to the environment outcome. [SPA-RL, Sections 3 and 4](https://arxiv.org/html/2505.20732v1)

**Potential-based reward shaping.** Potential differences can redistribute learning signals without changing the total episode return under the relevant endpoint and discount assumptions [3]. The rule-based and neural potential variants in this project both explicitly specify terminal closure. This mathematical property alone does not guarantee improved policy learning with a finite horizon, imperfect estimates, or limited optimization.

**Parameter-efficient models and PPO.** Low-rank adaptation and QLoRA make adaptation of language models feasible under tight GPU memory [4, 5]. We use the Qwen2.5-1.5B-Instruct model family [6] and a versioned SFT adapter as the shared policy starting point. Subsequent policy optimization uses a clipped PPO objective [7] over tokens in generated agent replies, rather than optimizing copied demonstrations as if they were fresh reinforcement-learning trajectories.

## 3. Tasks, Data, and Evaluation Definitions

### 3.1 Environment and input audit

An episode begins with a natural-language WebShop instruction. Each agent response yields one action such as search[query] or click[element], and the environment supplies the next text observation. Termination may occur after purchasing or reaching an action limit. Action validity (grounding), product choice, option selection, and purchase quality are related but distinct properties.

The supplied expert-dialogue material contained **1,624 records**. The original planned instruction-aware organization reported 1,451 training dialogues, 160 validation dialogues, and 13 exclusions. The 1,451-task historical collection plan must not be confused with the actual later archive: only **911 trajectories** from that planned collection were present in the audited archive. After filtering and rebuilding causal prefixes with the fixed tokenizer and instruction mapping, the PRM expansion corpus contained **693 trajectories and 3,656 scoreable prefixes**; 213 recovered examples had previously been excluded because full trajectories exceeded the context limit. These counts refer to different processing stages and are not interchangeable. See the [audited expansion protocol](https://github.com/Zqqq-qq/webshop-stepwise-rl/pull/63).

We preserve a frozen **val160** list for development comparisons, with task-list SHA-256 **45440d724b33e69e13916d0adbe243cc63ce3bd67677b8220feff9f30b866c36** and environment goal fingerprint **e69c9ae2a0aad88977c44a7baf49f1f5ef7918ba8317923c4ae24dcc1f5638d8**. The reserved **test200** list is not accessed. Historical validation use and possible SFT exposure remain limitations; we do not call val160 an untouched final test.

### 3.2 Outcome definitions

A completed purchase is not sufficient for full success. We define full-reward success as an episode that terminates in purchase with final purchase reward at least **1 − 10^−6**. The **full-reward success rate** divides this count by *all* evaluated tasks, including purchases with partial credit and failures to purchase.

The **environment terminal return** is the purchase reward if a purchase completes and **zero otherwise**. This avoids incorrectly crediting a high product-page match score as task success when the agent never purchases. Mean environment terminal return across all evaluated tasks is the primary policy outcome for the reward comparison. Full-reward success rate measures complete task satisfaction. We additionally retain purchase counts, executed action turns, error/grounding information, and model/environment provenance.

Every completed comparison uses the frozen task list in the same order. A paired difference is defined on each task, not between independently sampled sets of 160 outcomes.

## 4. Methods

### 4.1 Base model and supervised adaptation

**B0** is Qwen2.5-1.5B-Instruct, frozen at revision **989aa7980e4cf806f80c7fef2b1adb7bc71aa306**. **B1** adds the SFT adapter saved at update 656; the adapter weight-file SHA-256 is **c39e2a78e7c5973328e9d2c23fb6320e566352e63cc089562488f3dd46ae5f9c**. The performed SFT run used 4-bit QLoRA with the quantized base frozen and trainable rank-8 LoRA modules on **q_proj** and **v_proj** (alpha 16). It trained on 5,241 assistant-response examples from expert shopping trajectories with sequence length 2,048, device batch size 1, gradient accumulation 8, learning rate 2 × 10^−4, and seed 42. It resumed from update 600, reached update 656 after the documented accumulation fix, and yielded validation token loss **0.4003** over 605 examples. SFT applied causal language modeling loss to expert assistant-response tokens, with prompt and padding tokens masked. Shopping success was measured separately in the environment. The performed SFT procedure and weights are recorded in [PR #18](https://github.com/Zqqq-qq/webshop-stepwise-rl/pull/18).

**Precision must be distinguished:** 4-bit describes SFT training. The frozen development rollout evaluations and subsequent PRM/PPO experiment use non-quantized **FP32** execution. The two full-pool PPO reward arms and the six-step training run start independently from the same B1 adapter and a zero-initialized critic. B0 and B1 provide the base-model and SFT baselines, respectively.

### 4.2 Terminal reward and rule-based potential

The terminal-reward baseline gives the environment's completed task reward at the end of the episode and zero at earlier actions. In the earlier rule-based OP experiment, a lexical potential measures matches between selected options and the instruction. With beginning and terminal potential fixed to zero, and discount factor 1, the per-step reward is

**r_OP(t) = r_terminal(t) + Phi(s_(t+1)) − Phi(s_t).**

Summing over a complete episode telescopes the potential differences. This changes where feedback occurs, not the episode's total terminal return. The rule does not guarantee that lexical matches identify the right SKU, and the early OP study is not the neural PPO study.

### 4.3 Learned progress scorer and causal inputs

Our Arm 4 scorer is supervised to predict a trajectory's terminal environment outcome using only the interaction prefix available at that point. At a product click, item information used in the scorer is taken from the *preceding* search page rather than from a future page. This causal restriction is essential: a score that uses information shown only after the action would not be a legitimate online training signal.

The historical direct-difference variant used successive predictions **V_t − V_(t−1)** as intermediate rewards. Because these differences telescope to the final prediction, they need not match the real terminal return. Engineering checks found unsuccessful trajectories with positive accumulated predicted reward; this motivated a versioned terminal-closed reward formulation and separate independent scorer evaluation.

The final PPO neural reward, named **neural-terminal-potential-v1**, is

**r_neural(t) = r_terminal(t) + Phi_t − Phi_(t−1),**

where intermediate Phi values use causal-prefix scorer predictions, but **both the initial and post-termination potentials are zero**. With gamma = 1, the summed learning reward equals the real environment terminal return, although its intermediate timing and estimated suffix returns vary. Terminal closure also applies to purchase, action-budget expiration, and the explicitly handled context-limit termination with actions. This reward contract was separately tested on actual GPU training updates; engineering correctness does not imply better shopping behavior. See [PR #69](https://github.com/Zqqq-qq/webshop-stepwise-rl/pull/69) and [PR #71](https://github.com/Zqqq-qq/webshop-stepwise-rl/pull/71).

### 4.4 PPO optimization

Each reward arm samples its own trajectories from the current policy. Generated agent-response tokens provide the action log probabilities; prompt/context tokens are not directly optimized as actions. A value estimator supplies critic predictions for advantage computation, and PPO updates actor and critic using frozen rollout targets. The full-pool experiment uses the documented clipped policy objective, a zero-initialized critic, AdamW learning rate **1 × 10^−5**, clipping parameter **0.2**, value-loss weight **0.5**, gradient clipping **1.0**, gamma = lambda = 1, and the frozen reward-specific settings. As in the implemented run, a full comparison requires matching frozen task schedules and starting policy identities, not just a shared name such as PPO.

## 5. Experimental Design

### 5.1 Common inference protocol

All policy endpoints use one greedy FP32 evaluation per task on frozen val160, with **at most 10 interaction actions**, at most **128 new tokens per action**, and **2,048-token context**. Run metadata include configuration and adapter hashes, selected IDs, source identity, and the environment goal fingerprint. A run is accepted only when every selected task is accounted for exactly once. A failure to purchase remains in the denominator. Evaluation action limits must not be confused with the smaller limits during PPO training.

### 5.2 Early rule-based comparison

The early TG-versus-OP study used four short PPO training chains, each with four updates and a total of 16 training episodes; across seeds 42/43 and the two arms this is **16 updates / 64 training episodes**. Both arms started from a common SFT policy within each matched pair. This small-budget experiment tests a fixed lexical shaping reward rather than the later learned scorer. Six policies including B0 and B1 were evaluated on the same 160 tasks. The independent task-paired comparisons used 10,000 bootstrap resamples.

### 5.3 Independent scorer assessment

The scorer experiment compares a frozen older Arm 4 checkpoint with one-pass and two-pass expansion checkpoints. The **174-update** two-pass checkpoint was preregistered as the primary expansion candidate; the **87-update** checkpoint was a stage diagnostic. The independent dev64 collection includes 64 natural task traces and 64 same-page product-selection pairs; **36 pairs** have distinct environment outcomes and **28** tie. Only the 36 non-tied pairs contribute to directional choice accuracy. Natural-trajectory prediction MSE and paired-branch prediction MSE are kept separate.

A separate pre-click page audit found that only **13 of 36** non-tied pairs had enough visible evidence for a comparative preference; 23 were undetermined. Because the auditor had already seen aggregate metrics, this was not a fully blind annotation. The scorer assessments concern prediction quality; no observed scorer improvement should be presumed to translate into PPO gains.

### 5.4 Matched three-step reward comparison

The three-step PPO comparison has two reward arms (**terminal** and **frozen-Arm-4 neural terminal-closed potential**) and two training seeds (**42, 43**). Each policy starts independently from the identical B1 adapter and initial critic. Every arm/seed covers the full frozen pool of **522 unique training tasks** in **131 optimizer updates**, with four tasks per batch except the two-task final batch. This totals **524 updates and 2,088 task episodes** across four independent chains. Each training episode allows **three actions**, each with up to **96 generated tokens**, and 2,048-token context.

For the paired uncertainty analysis, compute the neural-minus-terminal difference for each seed and task, average the two seed-specific differences *within each task*, then bootstrap the **160 task clusters** using 2,000 samples with NumPy default_rng(42) and percentile intervals. This does not treat two seed observations of the same task as independent experimental units. The evaluated checkpoints are the final ones, not validation-selected intermediates. The 800 archived policy-task rollout rows and model/configuration identities were independently audited by Qiu; see the [validation report](https://github.com/Zqqq-qq/webshop-stepwise-rl/blob/e9fa3c9/results/prm-hidden-review-20261124/PR70_FINAL_VALIDATION.md).

### 5.5 Matched six-step reward comparison

The execution team reports a matched seed 43 six-step reward comparison with a common B1 policy and initial critic, frozen 522-task order, 131 updates, and six-action training cap. The final policies use the shared ten-action evaluation cap on `val160`. Qiu verified the evaluation task order, saved configuration and rollout identities. Jun independently verified both training configurations, the shared B1 adapter and zero-initialized critic, both final checkpoint identities, and the device-side reload records. [Execution handoff](https://github.com/Zqqq-qq/webshop-stepwise-rl/pull/72) · [Evaluation audit](https://github.com/Zqqq-qq/webshop-stepwise-rl/pull/72#issuecomment-7441227211) · [Training acceptance](https://github.com/Zqqq-qq/webshop-stepwise-rl/pull/72#issuecomment-7455147820)

### 5.6 Supplementary training-horizon comparison

A supplementary seed43 neural-potential policy was trained with **max_steps = 6**, holding the initial actor and critic, batch/task schedule, 131-update budget, reward contract, and other listed training settings fixed relative to the three-step chain. The extra training finished **131/131 updates** and covered 522 tasks, with independent checkpoint reload recorded on 3 December. The training run generated **2,144 agent action turns and 120,981 tokens**, compared with **1,565 action turns and 91,707 tokens** for the three-step training run. These are *training costs*, not evaluation costs.

The Windows RTX 4060 Laptop passed only a CUDA self-test; no four-task FP32 model smoke test ran there because its WebShop environment and pinned base-model snapshot were unavailable. The execution owner used the RTX 5060 Ti for the six-step checkpoint's full val160 evaluation. After replaying the first **68** three-step tasks with exactly matching observations, responses, actions and outcomes, the remaining repeat evaluation was stopped and the **historical complete 160-task three-step original was reused**. This is not a fresh complete rerun of both policies. The recorded task order, environment health/fingerprint, rollout source, FP32 dtype and PyTorch version agree; evaluation configs differ only in adapter path and SHA. Both use greedy decoding, at most ten actions and 128 new tokens per action, context 2048. Independent saved-output checks passed; the auditor did not rerun GPU inference. [Raw evidence](https://github.com/Zqqq-qq/webshop-stepwise-rl/pull/70#issuecomment-7384923041); [independent audit](https://github.com/Zqqq-qq/webshop-stepwise-rl/blob/1de71e9/results/prm-hidden-review-20261124/PR70_SIX_STEP_ACCEPTANCE.md).

## 6. Results

### 6.1 Base and early rule-based PPO development results

*Table 1. Base/SFT and early rule-based PPO performance on the frozen 160-task development set.*

| Policy | Full-reward purchases / 160 | Success rate | Completed purchases | Mean environment return |
| --- | ---: | ---: | ---: | ---: |
| B0 (base) | 15 | 9.375% | 50 | 0.1920 |
| B1 (SFT) | **54** | **33.750%** | **156** | **0.6891** |
| TG, seed 42 | 51 | 31.875% | 155 | 0.6826 |
| OP, seed 42 | 52 | 32.500% | 155 | 0.6847 |
| TG, seed 43 | 53 | 33.125% | 152 | 0.6729 |
| OP, seed 43 | 53 | 33.125% | 151 | 0.6687 |

SFT B1 exceeds B0 by **24.375 percentage points** in full-reward success (paired 95% interval **[17.5, 31.875]** pp). Relative to TG, OP improves success by only **0.625 pp** for seed42 (interval **[0, 1.875]** pp) and **0 pp** for seed43 (interval **[−1.875, 1.875]** pp). Neither short-budget comparison establishes a stable rule-shaping gain. These results belong to the earlier experiment and must not be pooled with the full-pool neural PPO table. Evidence and independent checks: [PR #41](https://github.com/Zqqq-qq/webshop-stepwise-rl/pull/41) and [PR #65 initial audit](https://github.com/Zqqq-qq/webshop-stepwise-rl/pull/65).

### 6.2 Historic scorer checks and engineering validation

An earlier independent scorer comparison found directional agreement in **17/31** scored product-choice pairs for the previous stage126 checkpoint versus **22/31** for historical Arm 4; the paired directional difference was **+16.1 pp**, with interval **[−6.5, 38.7]** pp. In a 24-pair subset with pre-click evidence, directional agreement increased from **14/24 to 21/24**. On 48 common pairs, trajectory-level MSE declined from **0.11114 to 0.09437**. These are historic scorer comparisons, not results for the newly expanded 693-trajectory scorer.

A separate six-action engineering run completed one neural PPO update, actor/critic parameter changes, and reload checks. However, two non-purchase trajectories (task IDs 6285 and 89) with environment return zero received **+0.35730** and **+0.76534** cumulative scores under the earlier direct-difference neural reward. This exposed a reward-alignment hazard: apparent progress could remain positive even without completion. A later terminal-closed engineering check confirmed that the learning-return sum for the non-purchase example 6285 was zero. The experiments prove implementation behavior, not an agent-performance advantage. Evidence: [PR #59](https://github.com/Zqqq-qq/webshop-stepwise-rl/pull/59), [PR #61](https://github.com/Zqqq-qq/webshop-stepwise-rl/pull/61), [PR #69](https://github.com/Zqqq-qq/webshop-stepwise-rl/pull/69).

### 6.3 Expanded scorer: independent dev64

*Table 2. Independent dev64 comparison of the frozen Arm 4 scorer and expanded checkpoints.*

| Scorer checkpoint | Correct direction / 36 non-tied pairs | MSE, 64 paired traces ↓ | MSE, 64 natural traces ↓ |
| --- | ---: | ---: | ---: |
| Previous Arm 4 | **30/36** | **0.085583** | **0.065287** |
| Expansion, one pass | 19/36 | 0.099910 | 0.077297 |
| Expansion, two passes (preregistered primary) | 23/36 | 0.094630 | 0.084427 |

The two-pass expansion minus the previous model gives a **−19.44 pp** directional-accuracy difference (paired 95% interval **[−38.89, 0]** pp) and **+0.009047** paired-trace MSE difference (interval **[−0.002088, +0.020124]**). The point estimates are worse, but the intervals touch or span zero. Mean signed click-score separation in the correct direction also fell from **+0.09580** to **+0.00231**. It was therefore not justified to replace the previously frozen Arm 4 with the expanded scorer.

Follow-up controlled experiments varied the encoding of 480 shared tasks and expansion to 693 tasks under matched update budgets. Their revealed dev64 results are diagnostic, not a fresh generalization test, and do not by themselves establish which change caused the scorer's deterioration. The independently reproduced saved-output and annotation evidence is in [PR #63 acceptance](https://github.com/Zqqq-qq/webshop-stepwise-rl/blob/e9fa3c9/results/prm-hidden-review-20261124/PR63_INDEPENDENT_ACCEPTANCE.md); controlled experiments are documented under [PR #68](https://github.com/Zqqq-qq/webshop-stepwise-rl/pull/68).

### 6.4 Matched three-step reward comparison

The independently audited evaluation package includes **five policies × 160 tasks = 800 original rollouts**. These outcomes were recomputed from saved JSONL under the frozen evaluation configuration; the auditor did not personally re-run GPU inference.

*Table 3. Matched three-step PPO reward experiments and the shared SFT baseline.*

| Policy | Full-reward purchases / 160 | Success rate | Mean environment return | Generated action turns |
| --- | ---: | ---: | ---: | ---: |
| B1 (shared SFT start) | **54** | **33.750%** | **0.689052** | 642 |
| Terminal PPO, seed42 | 32 | 20.000% | 0.644104 | 497 |
| Neural-potential PPO, seed42 | 38 | 23.750% | 0.668583 | 499 |
| Terminal PPO, seed43 | 36 | 22.500% | 0.668688 | 496 |
| Neural-potential PPO, seed43 | 39 | 24.375% | 0.681604 | 504 |

For seed42 and seed43 respectively, neural minus terminal gives mean-return differences of **+0.024479** and **+0.012917**. The task-clustered two-seed average is **+0.018697916667**, with a **95% interval [+0.004373697917, +0.032970052083]**. The corresponding full-reward success-rate difference is **+2.8125 percentage points**, with a **95% interval [0, +5.9375] pp**. Under this prespecified two-seed, historical-development setting, the return interval excludes zero, while the success interval reaches zero. Accordingly, the observed gain is more secure for **mean environment return** than for **full task success**. B1 still has higher mean return and higher success rate than every one of these four PPO policies.

Archived rollout counts cannot establish real token-generation cost. The original token IDs required for such an audit were not retained for the five historical endpoint evaluations; their true generated-token totals remain **unknown**, rather than estimates from decoded strings. Verification: [Qiu's independent PR #70 replay](https://github.com/Zqqq-qq/webshop-stepwise-rl/blob/e9fa3c9/results/prm-hidden-review-20261124/PR70_FINAL_VALIDATION.md).

### 6.5 Matched six-step reward comparison

Qiu independently recomputed the paired differences from the archived `val160` rollouts and verified the frozen task list and order. The task bootstrap uses 2,000 paired resamples and linear percentile endpoints. Jun independently verified the saved training configuration and checkpoint evidence. [Training acceptance](https://github.com/Zqqq-qq/webshop-stepwise-rl/pull/72#issuecomment-7455147820) · [Independent recomputation](https://github.com/Zqqq-qq/webshop-stepwise-rl/pull/72#issuecomment-7441227211) · [Machine-readable audit](https://github.com/Zqqq-qq/webshop-stepwise-rl/blob/4dd1f19/results/prm-hidden-review-20261124/pr72-terminal-six-validation.json)

*Table 4. Matched six-step terminal-only and Arm 4 neural-reward PPO outcomes.*

| Policy | Full successes / 160 | Mean environment return |
| --- | ---: | ---: |
| Six-step terminal-only PPO | 56 | 0.710771 |
| Six-step Arm 4 neural PPO | 56 | 0.726292 |

The neural-minus-terminal difference is **+0.015521** in mean return (95% paired interval **[−0.026568, +0.059794]**) and **0 percentage points** in full-success rate (95% paired interval **[−7.5, +7.5] pp**). Both intervals include zero. The two arms both achieve full reward on 39 tasks, and each achieves full reward on 17 additional tasks. The size and direction of any six-step reward effect remain uncertain.

*Table 5. Task-paired mean-return differences at the two training budgets.*

| Matched training cap | Training seeds | Neural minus terminal mean return | 95% task-paired interval |
| --- | --- | ---: | --- |
| Three actions | 42, 43 | **+0.01870** | **[+0.00437, +0.03297]** [Audit](https://github.com/Zqqq-qq/webshop-stepwise-rl/pull/70#issuecomment-7346363917) |
| Six actions | 43 | **+0.01552** | **[−0.02657, +0.05979]** [Audit](https://github.com/Zqqq-qq/webshop-stepwise-rl/pull/72#issuecomment-7441227211) |

### 6.6 Supplementary seed 43 training-horizon comparison

The frozen historical val160 comparison is independently reproduced from the three complete raw trajectory files. The three-step anchor and B1 are historical originals; only the six-step evaluation is newly complete. The first 68 three-step replay rows match their historical counterparts exactly apart from run ID and runtime. All 46 evidence payload checksums passed. [Raw evidence](https://github.com/Zqqq-qq/webshop-stepwise-rl/pull/70#issuecomment-7384923041); [independent audit and exact provenance](https://github.com/Zqqq-qq/webshop-stepwise-rl/blob/1de71e9/results/prm-hidden-review-20261124/PR70_SIX_STEP_ACCEPTANCE.md).

*Table 6. Supplementary seed43 training-horizon comparison (historic three-step baseline reused).*

| Policy | Full-reward purchases / 160 | Success rate | Mean environment return | Action turns | Actual generated tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| Historical B1 (SFT) | 54 | 33.750% | 0.689052 | 642 | unknown |
| Historical three-step PPO, seed43 | 39 | 24.375% | 0.681604 | 504 | unknown |
| Six-step PPO, seed43 | 56 | 35.000% | 0.726292 | 590 | 28,713 |

*Table 7. Task-paired intervals for the supplementary horizon comparison.*

| Difference | Estimate | 95% task-paired interval |
| --- | ---: | --- |
| Six minus three, mean return | +0.044687500000 | [+0.016653645833, +0.075315104167] |
| Six minus three, full success | +10.625 pp | [+5.000, +16.875] pp |
| Six minus B1, mean return | +0.037239583333 | [-0.006359375000, +0.082187500000] |
| Six minus B1, full success | +1.250 pp | [-5.625, +8.125] pp |

Intervals use 2,000 paired-task bootstrap resamples, NumPy default_rng(42), linear percentile endpoints. Both six-minus-three intervals exclude zero under this procedure, conditional on this one training seed and historically used development set. Six-step point estimates exceed B1, but both corresponding intervals contain zero: neither superiority nor equivalence to B1 is established. This supplementary comparison holds the neural reward fixed. The six-step run used more training actions and generated more tokens (Section 5.6) within the same task and optimizer-update budget.

The six-step generation audit records actual output tensor lengths including the stop token, binds to the raw rollout SHA, and aligns all 590 action turns to the 160 tasks. It sums to 28,713 tokens; original token IDs are not retained. Device metadata records RTX 5060 Ti, PyTorch 2.8.0+cu128, driver 610.88, peak reserved/allocated memory 7,670/6,490 MiB and runtime 2,468.75 seconds. Full historical B1/three-step token totals remain unknown, so relative token efficiency cannot be inferred. The two policies' adapter SHA values are `5c820250829482d6e9530299472a31cbff800c9154d3f21c6666234bb443ad48` and `c9cb36e6fc6d8b34f3a9afeb270c72d11d2a317aabc208af5064643334ccdfbd`; the shared goal fingerprint is retained in Appendix A. The comparison ZIP contains execution identity records, not weights for a new independent tensor-hash check.

Within the predeclared 32-task B1 full-success/long-purchase cohort, purchases within three actions with positive partial reward decrease from 20 to 6 and full successes increase from 8 to 18. These are descriptive selected-cohort counts. Task104 improves from 0.6/three actions to 0.8/four actions by selecting `women`, but still omits explicit white/size choices; tasks5604 and4360 remain at 2/3 and0.8. No exact per-attribute reward attribution is available. Six six-step-trained evaluation trajectories take 7–10 actions, as permitted by the common **ten-action evaluation** limit; the six-step limit applies to training.

## 7. Qualitative Failure Analysis

### 7.1 A scorer can rank a local choice correctly yet mis-rank whole trajectories

In historic paired task **7544**, two traces diverge from the same search page. A running-shoe choice achieves environment return **1** while a competing clog-shoe choice achieves **0**. The historic scorer assigns click-step contributions **−0.01655** and **−0.13171**, a difference of approximately **+0.11516** in the correct direction. But the predicted whole-trajectory totals, **0.71465** and **0.71825**, rank the unsuccessful trace above the successful one. Therefore local reward ordering and whole-trajectory value calibration must be examined independently.

### 7.2 Matching the product does not guarantee matching the requested variant

We inspected three **preselected historic** B1-successful tasks involving longer purchases, comparing the raw B1 rollout against the historical seed43 neural-potential PPO checkpoint trained with a three-step limit. In each pair, both agents select the same product identifier and terminate by purchase, but only B1 obtains the full task reward.

*Table 8. Three preselected historical cases illustrating incomplete option selection.*

| Task | Item and requirement | B1: actions after opening item | Historic three-step-trained PPO | Final rewards (B1 / PPO) |
| --- | --- | --- | --- | --- |
| **104** | BBQ-themed Halloween T-shirt; women's fit, white, under $50; ASIN B08CJ2BW1G | select **women → white → medium**, then buy | buy immediately | **1.0 / 0.6** |
| **5604** | GMO-free Jungle Powders watermelon powder with 3.5oz/5oz mentioned, under $40; ASIN B09CFXLLWM | select **watermelon → 5oz**, then buy | buy immediately | **1.0 / 0.6667** |
| **4360** | Goodthreads black men's pants, **3X-Large and 28-inch inseam**, under $60; ASIN B07N3NN79M | select size → invalid click[color] → recover with **click[black]** → buy | select size, then buy without selecting black | **1.0 / 0.8** |

All PPO actions shown here were completed purchases, **not full-reward successes**. Task 4360 also shows B1 recovering from an invalid interface action, whereas the PPO policy performs fewer actions but leaves an explicitly requested color unselected. Task 104 did **not** specify a medium size; B1 chose it independently. Task 5604 refers to two package sizes but the recorded B1 trajectory buys only one 5oz selection; the evidence does not show two purchased items. We lack per-attribute reward decomposition and cannot assign each entire reward deficit to a single skipped option. Delivery and laundering attributes were not directly verified from these actions.

The cases were **selected from a diagnostic cohort**, not randomly sampled to estimate failure frequency. Importantly, both historic policies were **evaluated with a ten-action limit**; the label “three-step PPO” describes its *training* horizon and does not mean the evaluation forcibly ended after the third action. We cannot causally attribute these cases to the training cap, nor claim that the newly trained six-step checkpoint already fixes them. Raw provenance and exact actions are recorded in [Leo's PR #70 case-study handoff](https://github.com/Zqqq-qq/webshop-stepwise-rl/pull/70#issuecomment-7375671590).

## 8. Limitations and Threats to Validity

**Data reuse and generalization.** The frozen val160 has been used in historical development, and the B1 SFT exposure is a documented concern. The report uses val160 for policy evaluation. The planned separate test200 evaluation was outside the final scope and the split was unused. The development tasks are repeated across training seeds, requiring task-paired rather than naive independent-sample statistics.

**Limited seeds and compute.** The three-step reward comparison uses two training seeds. The six-step reward comparison and the supplementary horizon analysis use seed 43. The task-paired intervals quantify variation across development tasks conditional on the training runs. Model size, reward design, and policy optimization budgets differ from the original study.

**Non-identifiable stepwise credit.** A terminal outcome does not uniquely label the contribution of each earlier action. A scorer may use action count or lexical correlates rather than robust evidence of progress. The independent dev64 scorer expansion was not better than the older scorer in point estimates. Pre-click comparisons also contain substantial unobservable or ambiguous product requirements.

**Policy and reward conclusions.** The three-step comparison supports a mean-return gain, with a full-success interval that reaches zero. At six steps, both outcome intervals include zero for the direct reward comparison and for each policy's comparison with B1. Qiu verified the archived evaluation statistics. The six-step evidence includes Jun's independent acceptance of the training records and final checkpoints. [Six-step statistical audit](https://github.com/Zqqq-qq/webshop-stepwise-rl/pull/72#issuecomment-7441227211) · [Training acceptance](https://github.com/Zqqq-qq/webshop-stepwise-rl/pull/72#issuecomment-7455147820)

**Evidence and measurement boundaries.** Independent reviews verified archived files, metric calculations, and selected checkpoint metadata, but not all independent reviewers reran GPU models. Historical evaluation token IDs were unavailable. The supplementary horizon comparison reuses the historical full three-step scores after 68 exact replay matches; the remaining 92 three-step tasks were not freshly repeated. Source/config/environment parity supports reuse but does not establish a fresh complete paired rerun. Single-seed task-bootstrap intervals do not capture training-seed variability. Saved tensor-length counts support six-step token accounting without recovering original token IDs. The inspected failure cases are illustrative rather than representative.



## 9. Conclusion

Under matched PPO training budgets on WebShop, neural stepwise rewards increased mean environment return by **0.01870** under the three-action cap across two seeds. Under the six-action cap for seed 43, the estimated difference was **+0.01552**. The mean-return and full-success intervals both include zero. Both arms achieved **56/160** full successes. The evidence supports a mean-score gain at three actions. The size and direction of the six-step effect remain uncertain. [Three-step statistical audit](https://github.com/Zqqq-qq/webshop-stepwise-rl/pull/70#issuecomment-7346363917) · [Six-step statistical audit](https://github.com/Zqqq-qq/webshop-stepwise-rl/pull/72#issuecomment-7441227211)

We reproduced the core SPA-RL workflow through a Qwen2.5 adaptation. Evidence for the success-rate improvement reported by SPA-RL remains limited on this development set. The B1 auxiliary baseline comparisons leave the six-step PPO advantage uncertain. The supplementary horizon analysis records how performance changes when the neural reward is held fixed. The conclusions apply to the historical `val160` development set. The reserved `test200` split remains unused. Jun independently verified the six-step training and checkpoint records. [Horizon audit](https://github.com/Zqqq-qq/webshop-stepwise-rl/pull/70#issuecomment-7403846815) · [Training acceptance](https://github.com/Zqqq-qq/webshop-stepwise-rl/pull/72#issuecomment-7455147820)

## Contribution Statement — role-based draft, remaining individual approvals pending

The table records the team members' actual documented contributions and GitHub accounts. **Zhang Qing, Qiu Yaxuan, and Liu Yuxiao** have each confirmed their registered English name, linked GitHub account and contribution descriptions. The remaining two members' individual confirmations are pending.

| Member and GitHub account | Documented contribution and evidence |
| --- | --- |
| **HowseaonLink** | WebShop/runtime integration, main RTX 5060 Ti execution, checkpoint/reload evidence, PPO training and paired inference operations; [PR #70](https://github.com/Zqqq-qq/webshop-stepwise-rl/pull/70) |
| **Zhang Qing (张青)** · `Zqqq-qq` | Coordinated data and task protocols, integrated the progress scorer and rewards, designed the PPO comparisons, and reviewed the report's methods, research question, and conclusions. Name, account, and contribution description confirmed. [Team responsibilities](https://github.com/Zqqq-qq/webshop-stepwise-rl/blob/main/docs/TEAM.md) · [Report review](https://github.com/Zqqq-qq/webshop-stepwise-rl/pull/65#issuecomment-7380139227) · [Training-horizon design](https://github.com/Zqqq-qq/webshop-stepwise-rl/pull/70#issuecomment-7340550173) |
| **Gu Junwei** · `Jun040504` | SFT/model configuration, B1 adapter identity and model-training objective review, optimizer/RNG recovery checks, and independent acceptance of the matched six-step reward groups' configurations, initial states, final checkpoints, and reload evidence; [PR #18](https://github.com/Zqqq-qq/webshop-stepwise-rl/pull/18) · [PR #72 model acceptance](https://github.com/Zqqq-qq/webshop-stepwise-rl/pull/72#issuecomment-7455147820). Reviewed the SFT and PPO methods and reproducibility details in the final report. [PR #65 final review](https://github.com/Zqqq-qq/webshop-stepwise-rl/pull/65#pullrequestreview-6210184085) |
| **Qiu Yaxuan (仇雅萱)** · `QiuQiu-xuan` | Task-level evaluation, original-evidence checksum and pairing audits, statistical and confidence-interval recomputation, scorer and failure-case verification, and numerical/source review of the report. Saved-output audits do not imply personal execution of all GPU training or inference. Name, English spelling, account and contribution description confirmed. [PR #53](https://github.com/Zqqq-qq/webshop-stepwise-rl/pull/53) · [Confirmation](https://github.com/Zqqq-qq/webshop-stepwise-rl/pull/65#issuecomment-7457981154) |
| **Liu Yuxiao** · `Yuxiao-Liu233` | Presentation slides, speaking script and narrative integration; extraction and step-by-step review of historical WebShop tasks 104/5604/4360; RTX 4060 Laptop CUDA/environment preflight and documented fallback evaluation handoff; assembly and revision of the English report, historical case analyses, reproducibility appendix and delivery checklist. **Member-confirmed scope** excludes personally running formal GPU val160 inference, independent statistical recomputation or model-training acceptance. [Personal confirmation](https://github.com/Zqqq-qq/webshop-stepwise-rl/pull/65#issuecomment-7458341611) · [Report PR #65](https://github.com/Zqqq-qq/webshop-stepwise-rl/pull/65) · [Case evidence PR #70](https://github.com/Zqqq-qq/webshop-stepwise-rl/pull/70#issuecomment-7375671590) |

**HowseaonLink** and **Jun040504** must still confirm their own registered names, accounts and contribution statements. All members should confirm any required disclosure of tools and AI assistance before submitting.

## References

[1] S. Yao, H. Chen, J. Yang, and K. Narasimhan, “WebShop: Towards Scalable Real-World Web Interaction with Grounded Language Agents,” *Advances in Neural Information Processing Systems*, vol. 35, 2022. https://arxiv.org/abs/2207.01206

[2] H. Wang, C. T. Leong, J. Wang, J. Wang, and W. Li, “SPA-RL: Reinforcing LLM Agents via Stepwise Progress Attribution,” arXiv:2505.20732, 2025. https://arxiv.org/abs/2505.20732

[3] A. Y. Ng, D. Harada, and S. Russell, “Policy Invariance Under Reward Transformations: Theory and Application to Reward Shaping,” *International Conference on Machine Learning*, 1999. https://aima.cs.berkeley.edu/~russell/papers/icml99-shaping.pdf

[4] E. J. Hu et al., “LoRA: Low-Rank Adaptation of Large Language Models,” 2021. https://arxiv.org/abs/2106.09685

[5] T. Dettmers, A. Pagnoni, A. Holtzman, and L. Zettlemoyer, “QLoRA: Efficient Finetuning of Quantized LLMs,” *Advances in Neural Information Processing Systems*, 2023. https://arxiv.org/abs/2305.14314

[6] Qwen Team et al., “Qwen2.5 Technical Report,” arXiv:2412.15115, 2024. https://arxiv.org/abs/2412.15115

[7] J. Schulman, F. Wolski, P. Dhariwal, A. Radford, and O. Klimov, “Proximal Policy Optimization Algorithms,” arXiv:1707.06347, 2017. https://arxiv.org/abs/1707.06347

## Reproducibility Appendix (draft)

### A. Fixed model and task identities

| Artifact | Identifier |
| --- | --- |
| Base model | Qwen2.5-1.5B-Instruct revision **989aa7980e4cf806f80c7fef2b1adb7bc71aa306** |
| SFT B1 adapter weight SHA-256 | **c39e2a78e7c5973328e9d2c23fb6320e566352e63cc089562488f3dd46ae5f9c** |
| Frozen val160 list SHA-256 | **45440d724b33e69e13916d0adbe243cc63ce3bd67677b8220feff9f30b866c36** |
| Goal fingerprint | **e69c9ae2a0aad88977c44a7baf49f1f5ef7918ba8317923c4ae24dcc1f5638d8** |
| Goal mapping SHA-256 | **6b5d9dfceee913828871b8dff62fd59720a40306738a92a496d1b0fb6838fa88** |
| Historical 3-step seed43 handoff ZIP SHA-256 | **186574d9c71e9b9eaf3e96b37324e9feaba6bd60adff5ee5115a04af498e9e76** |
| Six-step **Arm 4 neural-potential** training/final-checkpoint ZIP SHA-256 | **e82ca3bf01c7ba69f531498e36e5f1fb4fe0c5806fc53cec1f69ec1e4a2728ab** |
| Six-step **Arm 4 neural-potential** final LoRA SHA-256 | **c9cb36e6fc6d8b34f3a9afeb270c72d11d2a317aabc208af5064643334ccdfbd** |
| Six-step **terminal-only** training/final-checkpoint ZIP SHA-256 | **630d591b1ccd4e7bf54bb2c8ebf6c4a89b4baed16400e7abdd9c026fdda66276** |
| Six-step **terminal-only** final LoRA SHA-256 | **ce41953bfdd992db9208b22f497ac446261e5944bb6d68616a71f1ec45b11170** |
| Seed43 horizon comparison ZIP SHA-256 | **a65e4de5a6bb452662c533349e1054dbc6a4e733501af39153d6651c07a8a5ba** |
| Full PPO result-and-recovery archive SHA-256 | **1ab42de5a9410c23e87984318e1d1eb561dd9d5cc18ccd526d3d7ad0d2d1597e** |

### B. Evidence and independent replication boundaries

- [Frozen full-pool PPO evidence and run definitions](https://github.com/Zqqq-qq/webshop-stepwise-rl/pull/70), including configuration, final-policy archives, source identities, optimizer/RNG restart information, and frozen rollout order.
- [Independent saved-output PPO audit at e9fa3c9](https://github.com/Zqqq-qq/webshop-stepwise-rl/blob/e9fa3c9/results/prm-hidden-review-20261124/PR70_FINAL_VALIDATION.md), including each 160-task JSONL and exact paired bootstrap definition.
- [Independent dev64 scorer audit at e9fa3c9](https://github.com/Zqqq-qq/webshop-stepwise-rl/blob/e9fa3c9/results/prm-hidden-review-20261124/PR63_INDEPENDENT_ACCEPTANCE.md).
- [Historical B1 versus three-step cases and direct action evidence](https://github.com/Zqqq-qq/webshop-stepwise-rl/pull/70#issuecomment-7375671590).
- [Six-step terminal-only handoff](https://github.com/Zqqq-qq/webshop-stepwise-rl/pull/72), [independent rollout audit](https://github.com/Zqqq-qq/webshop-stepwise-rl/pull/72#issuecomment-7441227211), and [machine-readable paired statistics](https://github.com/Zqqq-qq/webshop-stepwise-rl/blob/4dd1f19/results/prm-hidden-review-20261124/pr72-terminal-six-validation.json). [Independent acceptance of the training configuration, initial state, final checkpoints, and reload records](https://github.com/Zqqq-qq/webshop-stepwise-rl/pull/72#issuecomment-7455147820).
- [Team's experimental draft, reward corrections, and conclusion](https://github.com/Zqqq-qq/webshop-stepwise-rl/pull/65).

For each final evaluation, preserve the **raw rollout JSONL**, run metadata, exact configuration, model and adapter checksums, frozen task-list digest, environmental goal fingerprint, source revision, GPU and driver information, observed peak VRAM, and generated-token audit if genuinely recorded. Archived action counts must not substitute for missing token IDs. The seed43 comparison has passed independent saved-output arithmetic and provenance checks ([audit](https://github.com/Zqqq-qq/webshop-stepwise-rl/blob/1de71e9/results/prm-hidden-review-20261124/PR70_SIX_STEP_ACCEPTANCE.md)); this does not replace live GPU reproduction or final-test evaluation.

#### Archived-evidence replay commands

Run the following commands from a complete checkout of audit commit 4dd1f19 (PR #53), with its scripts/ modules together and NumPy installed. [Pinned audit source](https://github.com/Zqqq-qq/webshop-stepwise-rl/tree/4dd1f19).

The following commands reproduce **saved-rollout statistics** using the repository's archived evidence and NumPy; they do not perform model inference, training or access the reserved test split. They are the commands recorded in the [six-step reward audit](https://github.com/Zqqq-qq/webshop-stepwise-rl/blob/4dd1f19/results/prm-hidden-review-20261124/PR72_TERMINAL_SIX_ACCEPTANCE.md) and [training-horizon audit](https://github.com/Zqqq-qq/webshop-stepwise-rl/blob/1de71e9/results/prm-hidden-review-20261124/PR70_SIX_STEP_ACCEPTANCE.md). Paths below are placeholders for locally downloaded, checksum-verified archives; reports should not claim these commands were run by the author of this draft.

```bash
# Matched six-action training budget: terminal-only vs Arm 4
python scripts/audit_ppo72_terminal_results.py --archive PATH_TO_PR72_ZIP --output pr72-recomputed.json --paired-csv pr72-recomputed.csv

# Supplementary fixed-neural-reward training-horizon comparison
python scripts/audit_ppo70_six_step_results.py --archive PATH_TO_PR70_SIX_VS_THREE_ZIP --output horizon-recomputed.json --cohort-csv horizon-recomputed.csv
```

The evaluation owner recorded an **RTX 5060 Ti**, PyTorch **2.8.0+cu128** and the common FP32, greedy, at-most-10-action evaluation configuration; the training-horizon evaluation used 2,468.75 s of recorded runtime and a 7,670 MiB reserved-memory peak for the six-step neural policy. The new six-step terminal-only validation recorded 2,685.98 s and 9,238 MiB reserved-memory peak. These are **observed runs, not universal resource requirements or expected runtimes**. For actual end-to-end GPU model inference, consult the pinned evaluation commands, environment assets and setup in the respective verified handoff packages; the two scripts above only audit archived outputs.

### C. Items required before converting this draft into a final submission

- [x] Audit the seed 43 horizon comparison and document the historical three-step baseline reuse after 68 exact replays in Section 6.6.
- [x] Recompute the matched six-step reward comparison from archived rollouts and cite the independent evidence in Section 6.5.
- [x] Record Jun's verification of the matched training configuration, shared B1 and critic initialization, final checkpoints, and reload records. [Acceptance](https://github.com/Zqqq-qq/webshop-stepwise-rl/pull/72#issuecomment-7455147820)
- [ ] Recheck all table values, source and checkpoint hashes against the final archived originals after any new PR commits.
- [ ] Open the official Moodle **Project_Final_Report** submission area and verify the confirmed Moodle-listed deadline (**15 December 2026, 11:59 PM**), Moodle timezone, accepted file type, word/page limit, required language, citation style and AI/tool disclosure requirements. [Team record of course announcement](https://github.com/Zqqq-qq/webshop-stepwise-rl/pull/34#issuecomment-7163680184).
- [ ] Map registered member names to the contribution roles with individual approval, then finalize the contribution statement.
- [ ] Review Introduction, Related Work, and bibliography for appropriate attribution and course-specific expectations.
- [ ] Export and inspect the required official format, and retain submission confirmation. No submission is claimed here.
