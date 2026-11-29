# Arm 4 训练模式修复与实测

扩训入口未递归进入训练模式，内部 Qwen decoder 保持 eval，导致梯度检查点虽已配置但没有重计算。每次更新前调用 model.train()，并在新训练运行中保存 training-mode.json。已有训练权重及原件保留。

## 目标设备对照

RTX 5060 Ti，固定 Qwen2.5-1.5B/B1 FP32、seed 42。仅从 train693 取任务 0 的短成功轨迹和任务 3 的长未购买轨迹，各取首末两个可评分前缀，共四个前缀，每路两次更新。旧路使用原 141df52 的训练函数，修复路使用本 PR。冻结输入、两路报告与复算结果随原件交付。

| 实测 | 原训练状态 | 递归 train 后 |
| --- | ---: | ---: |
| 两步耗时（秒） | 197.28 / 242.00 | 5.19 / 4.66 |
| PyTorch 峰值 allocated GiB | 23.13 | 7.04 |
| 每步首层 forward 调用 | 4 | 8 |
| 初始权重、两步裁剪后梯度、最终权重和预测 | 两路逐字节一致 | 两路逐字节一致 |
| 独立进程重载最大误差 | 0 | 0 |

首层调用从 4 次变为 8 次，确认反向时发生重计算。LoRA dropout 的 196 个模块在两路都处于训练状态。这是固定小探针上的性能修复证据，不能将其直接解释为新模型排序下降的原因，不能据此外推完整训练精确加速倍数。

## 输入变化审计

旧 fit501 与新 train693 共有 480 条，原始 messages 完全相同。新旧实际评分输入在其中 102 条、387/1899 个前缀上不同。101 条涉及恢复非法动作后的真实错误提示，另 1 条为任务 1718，涉及 ASIN 长度回退口径差异。新增数据和编码变化需要分别比较。

下一轮数据影响对照应先固定实现和训练预算，再区分共同 480 条的旧/新编码与全 693 条的数据扩充。新 dev64 已揭分，继续使用须披露诊断边界，test200 保持冻结。

## 原件

- [693 条两遍训练检查点、契约和日志](https://github.com/Zqqq-qq/webshop-stepwise-rl/releases/download/data-v1/prm63-expansion-checkpoints-20261129.zip)
- [新 dev 逐步预测与复算](https://github.com/Zqqq-qq/webshop-stepwise-rl/releases/download/data-v1/prm63-independent-evaluation-20261129.zip)
- [训练模式 GPU 对照和重载记录](https://github.com/Zqqq-qq/webshop-stepwise-rl/releases/download/data-v1/prm63-training-mode-diagnostic-20261129.zip)

归档中的 probe-executed.py 保留 GPU 执行时字节。本 PR 后续提交仅规范了该脚本末行 CRLF，未改变计算逻辑。
