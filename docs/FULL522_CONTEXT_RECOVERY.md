# Context-limit recovery for full522 PPO

The original update106 failed while preparing a later action for task6426: its system task plus current observation exceeds the declared context2048 minus96 generation budget, even after all older exchanges are removed. The first three tasks had completed collection; no optimizer update106 occurred. Preserve the failed attempt, restart the original whole batch from update105's optimizer/RNG state.

Classify this specific input-budget exception as context_limit. Do not catch unrelated ValueErrors or network failures. Keep the task as an attempted, not-purchased zero-return episode. If previous actions exist, close the episode and neural potential at that boundary. If there are no actions, retain an empty turn list and generate no fake action/logprob/gradient. The other episodes in the original batch train normally. An all-empty or all-zero-advantage batch still fails explicitly under the existing runner; no task replacement or hidden skipped optimizer update is introduced.

Apply the same boundary to both training arms and final B1/policy rollout evaluation. Evaluation accepts a zero-action record only with explicit context_limit, a nonempty error reason, done=false and reward0. Retain it in the success/return denominator and report context-limit counts separately. Full522 coverage means attempted tasks; such unrepresentable observations do not become synthetic training samples.

No instruction or page truncation, larger window, changed action/token budget, or reward formula. In-budget prompts use the original path unchanged. Updates1–105 used source3bec298; subsequent updates use this reviewed fix, with source identities retained at the boundary. The actual configs and hashes remain unchanged, preserving optimizer/RNG resume compatibility. Transport1200-second wait from the prior operational recovery remains recorded separately.

The continuation controller retains the original protocol, permits only the recorded original/fixed execution commits, verifies all completed update boundaries, and resumes at106. The original controller and protocol are not overwritten. This recovery changes handling of previously unsupported input, so it is disclosed as an execution amendment, not presented as an entirely unmodified launch.

## 评估汇总口径

按实际结束原因分别统计购买、达到步数上限和上下文超限。超限保留错误说明，并在失败案例和结果图中单列。成功率和平均终局奖励均以全部已记录尝试为分母。动作级指标使用实际生成的动作数。整批无动作时，JSON 中的无效动作率与动作落地率记为 null，结果登记表的无效动作率留空。
