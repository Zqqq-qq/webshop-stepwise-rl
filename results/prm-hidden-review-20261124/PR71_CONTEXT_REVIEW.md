# #71 输入超限失败：评估侧审核

## 12/02复审：原请求已闭合

固定a9e1084c56617f9a1316aae4dd7d5dd27ce310ac，在保留该Git身份的独立checkout复审。零动作比率改为null、context_limit和max_steps分别计数、context_limit单独分诊并保留原因；登记支持零动作NA，图表包含上下文超限。原P1/P2修复通过。

实际运行test_context_limit 5项（3通过、2因无Torch跳过），test_evaluation 32项全部通过。覆盖原零动作复现、混合批分母、图表/案例与登记输出。Windows使用Python -X utf8；未把无Git身份的源码归档测试或GBK解码错误冒称产品回归失败。另从已校验原始六组960条rollout重算成功数15/54/51/52/53/53、购买数50/156/155/155/152/151及平均终局奖励，与此前独立记录一致。旧轨迹context_limit均0，max_steps计数分别110/4/5/5/8/9。

此次批准限评估汇总/分诊/输出修复。未运行两个依赖Torch的采集/势关闭测试，未核GPU恢复的优化器/RNG原件，也未签收#70五组最终验证数字。后者仍需公开原件、冻结ID核对与恢复链独立验收；旧请求保留如下供追溯。

2026-11-30，固定7df4518ff8f83d43efbbb13cf4bbf91e4795e772。审阅model/rollout/PPO/评估改动并在独立源码快照运行CPU复现。结论为REQUEST_CHANGES，未批准当前评估接口。

## P1：合法零动作失败导致汇总除零

新load_episodes允许steps=[]、termination=context_limit、done=false、final_reward=0、非空context_error。但summarize_episodes中invalid_action_rate和grounding_accuracy仍无条件除以step_count。当所有记录均为新支持的首动作前超限失败时，step_count=0，必然ZeroDivisionError。

实跑：原test_context_limit三项中1项通过、2项因无Torch跳过。另对下列合法单条记录调用summarize_episodes，实际抛出ZeroDivisionError，而非返回episodes=1、成功率0、平均终局分0。

```python
r = dict(task_id=1, steps=[], final_reward=0.0, done=False,
         goal_fingerprint='x', termination='context_limit',
         context_error='over budget')
summarize_episodes([r])
```

建议无动作时将动作级比率明确标为None/NA，保留任务级分母与0回报，不将其伪装为100% grounding；增加从load到summary的全零动作及混合批回归。

## P2：超限失败仍混入max_steps并被分诊为工程故障

max_steps_terminated仍为n-purchase_terminated，新增context_limit将被错误计为耗尽动作步数。classify_episode对空steps返回engineering，对有动作context_limit也因不在purchase/max_steps中返回engineering；失败分析的说明要求排除engineering。这与本PR“固定预算失败留在方法比较分母、单列超限”的约定矛盾。

建议按实际termination分别统计max_steps/context_limit，将合法context_limit明确分诊为固定上下文预算失败，并保留其上下文错误原因；网络/基础设施错误继续单列工程故障。补核空动作与中途超限两种记录的任务分母、终止计数、分诊和比较口径。

本次没有Torch，未执行模型相关两项测试、GPU采样或恢复105→106的优化器/RNG核验。仅代码阅读认为特定异常捕获、无动作不造token，以及已有动作调用终局势关闭的方向符合预期，不据此签收设备恢复。当前CI通过不覆盖以上评估回归；#70结果仍待回传，test200冻结。
