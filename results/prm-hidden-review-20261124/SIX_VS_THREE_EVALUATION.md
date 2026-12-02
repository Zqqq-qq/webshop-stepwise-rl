# Zqqq最新分工：6步对3步配对评估

2026-12-02，承接[任务分配](https://github.com/Zqqq-qq/webshop-stepwise-rl/pull/70#issuecomment-7340550173)中Qiu负责的配对评估。锁定比较为旧Arm4神经势差、seed43、同一B1/critic与522题顺序，131更新；训练上限3→6，验证均为冻结val160的10步贪心。设备从5060Ti迁移4090及运行时差异需披露，不能归因成纯回合长度因果效应。

已交付可执行入口scripts/evaluate_ppo_six_vs_three.py，读取B1、3步seed43、6步seed43三份原始验证JSONL，不接收汇总表代替逐题数据。验证val160原字节SHA、完整顺序与唯一覆盖、环境指纹、正常失败及context_limit；未购买环境终局为0，保留全部160的分母。配对差定义6步减3步，2000次Python Random(42)按任务重采样、线性percentile区间，分别报告平均环境回报及满分率。

脚本输出各策略实际生成动作回合数及context_limit数。生成token量只计原始response_token_ids；覆盖不全则总量null，给已知小计和覆盖回合数，不将解码文本重新分词冒充真实生成量。若设备rollout未记录原始token IDs，请另交模型生成计数/逐回合原始token审计及来源SHA，才能完成生成量验收。

32题队列从**本轮B1原始val轨迹**按“满分购买且至少4步”筛出，不借用旧同成功总数的另一B1运行；若不等32立即拒绝汇总并要求查身份。逐题CSV记录B1动作数、3/6步动作数、是否3步内购买、两策略环境分和满分状态；JSON汇总提前购买数、满分获得和丢失。第104题和具体漏选规格由Leo逐轨迹分析，与本表按task ID连接，不凭动作数臆测漏选属性。该子集条件来自B1表现，单列诊断，不替代全160主指标。

```bash
python scripts/evaluate_ppo_six_vs_three.py \
  --ids results/env-2026-11-17/val_ids.json \
  --b1 /evidence/current-b1-val160.jsonl \
  --three /evidence/neural-potential-seed43-three-val160.jsonl \
  --six /evidence/neural-potential-seed43-six-val160.jsonl \
  --output /new/paired-six-minus-three.json --cohort-csv /new/b1-long32.csv
```

输出拒绝覆盖。运行前独立核metadata、实际配置/源码、模型/critic/契约身份、验证精度/解码和恢复链；本工具检查逐题统计，不代替这些溯源验收。3个CPU回归通过，覆盖失败分母和token缺失、错序拒绝、配对符号及32题诊断字段，均为构造数据而非实验结果。

截至本次核查，公开Release尚无本轮B1/3步seed43原始最终验证包和6步结果。已向执行方回传所需原件清单。实际配对数字、生成量及32题表待回传后填入，不能预先完成或以执行方汇总代替。test200继续冻结，本次没有启动训练、模型执行或扩展实验预算。
