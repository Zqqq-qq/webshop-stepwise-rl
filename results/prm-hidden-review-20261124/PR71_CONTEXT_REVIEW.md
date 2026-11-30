# #71 输入超限失败：评估侧审核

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
