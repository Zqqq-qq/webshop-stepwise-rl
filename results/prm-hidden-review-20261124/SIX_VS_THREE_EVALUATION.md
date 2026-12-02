# Zqqq最新分工：6步对3步配对评估

## 历史基线已回传并独立核验

12/02最新执行单已更新：How在5060Ti训练6步策略；Yuxiao先预检4060并在同一设备、同一入口正式验证3/6步，若不稳定则两套均转5060Ti。此前4090安排已被替代，不沿用。

历史交接ZIP SHA186574d9c71e9b9eaf3e96b37324e9feaba6bd60adff5ee5115a04af498e9e76，55载荷SHA全部匹配。核对两份原始160题顺序/IDs SHA、run ID、FP32、10步/128token/2048验证设置和策略adapter哈希；由本轮B1直接筛出的32题与执行方历史表逐条一致。详见[six-step-historical-baseline.json](six-step-historical-baseline.json)及[six-step-cohort32.csv](six-step-cohort32.csv)。

历史B1满分54/160、平均分0.689052083、642个生成动作回合；历史3步seed43满分39/160、平均分0.681604167、504回合。32题中23题在<=3步购买，其中20题为部分分，8题仍满分。104题B1为6步/满分，历史3步为3步/0.6。这里只汇总原始字段，漏选规格与机制解释仍由Leo结合轨迹核对，不从动作数推断。

历史3步减B1的任务配对2000次区间：平均分差−0.007447917 [−0.054798177,+0.039171875]；满分率差−9.375pp [−17.5,−2.5]pp。此对照不是6步减3步，不混入未来同机正式比较。历史轨迹没有response_token_ids，真实生成token总量仍为null，不能把空值当0。

复核入口为scripts/audit_six_step_handoff.py，使用--archive、--output、--cohort-csv，拒绝覆盖已有结果。真实包端到端复核、相关3项CPU回归、compile和仓库检查通过。CSV中formal_three与six列留空，等Yuxiao新原件补入。完整#70五策略及恢复包虽已发布，本次尚未独立验收；不能把本交接包校验扩大为恢复状态通过。

---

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
