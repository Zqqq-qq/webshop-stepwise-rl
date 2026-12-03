# 统一评估、结果登记与失败分析

> 现状（2026-11-16）：评估工具已实现并通过 CPU 测试；**尚无真实 B0/B1 val 日志，本文不含任何模型成功率**。文中出现的数字只用于说明字段定义，全部来自 `tests/` 的合成 fixture，不得写进 proposal、pre 或 report。真实日志到位后按第 6 节执行，并把证据登记到 [结果登记表](../results/experiment-register.csv)。

配套文件：[实验手册](EXPERIMENTS.md) 第 5、6 节是操作入口；[数据指南](DATA.md) 定义划分与 SHA；[分工](TEAM.md) 定义谁在哪个节点交付什么。本文件只负责"怎样算一个可信的数字"。

## 0. 角色与时间点

| 时间 | 谁 | 做什么 | 产出 |
|---|---|---|---|
| 现在 | E（QiuQiu-xuan） | 指标定义、评估脚本、登记表结构、失败分诊规则 | 本文件 + `src/webshop_lab/evaluation.py` 等 |
| 11/25–26 | A/HowseaonLink 执行，C/Jun040504 提供 checkpoint | 用冻结配置在**同一 val 列表**上跑 B0/B1 | `.jsonl` + `.meta.json` 原样交回 |
| 收到日志当天 | E | `check-run` 核对分母，`evaluate` 出指标，人工核对案例 | `artifacts/<run>-evaluation.json`、案例表 |
| 12/10 前 | E + B/Zqqq-qq | 冻结配置后才跑 test；确认 B0/B1 只差 adapter | 冻结声明 + 最终登记行 |
| 12/11–14 | E | 从登记表生成图与表，写不确定性与限制 | report 第 6、7 节素材 |

## 1. 指标定义

### 1.1 购买结束 ≠ 成功

WebShop 在点击 `Buy Now` 时就返回 `done=True`，但最终奖励可以是 0 到 1 之间的任何值：买错规格、买超预算、买错商品类型都会"结束但不成功"。上游演示里已有把 `点击 Buy Now` 直接当成功的写法，本项目不采用。因此：

- `done=True` 只表示**购买结束**；
- **成功**必须是 `done=True` 且 `final_reward >= 1 - 1e-6`；
- 两者之差 `purchase_without_full_reward` 是独立报告的量，不能合并进成功率。

对应代码：`evaluation.is_success()` 与 `evaluation.summarize_episodes()`；`tests/test_evaluation.py::MetricTests` 固定了该行为。

**注意 `final_reward` 不是任务奖励。** 上游 `web_agent_text_env.py` 在搜索页把 `self.reward` 设为 `search_max`、在商品页设为 `maxr`，只有点 `Buy Now` 触发 `done()` 时才返回购买得分。所以一条**从未购买**、只是停在某个匹配度高的页面的 episode，`final_reward` 可能是 0.9 甚至 1.0（2026-11-17 的首批真实日志里，3 条 `max_steps` episode 的 `final_reward` 均值是 0.9167，购买数却是 0）。因此：

- **任务奖励**用 `terminal_reward`：购买结束记 `final_reward`，否则记 0；汇总为 `mean_terminal_reward`，登记表的 `mean_reward` 列用的就是它。
- `mean_final_reward` 只作诊断：它混合了"购买得分"和"最后一页的页面匹配分"。
- 任何用 `final_reward` 当终局回报的训练（进度模型目标、terminal 奖励导出）都必须先转成 `terminal_reward`，否则会学到"停在高分页面"而不是"买到对的东西"。

### 1.2 字段与分母

| 字段 | 定义 | 分母 |
|---|---|---|
| `episodes` | 已完成的 episode 条数（= 任务数 × repeats） | — |
| `unique_tasks` | 不同 `task_id` 数 | — |
| `purchase_terminated` | `done=True` 的 episode 数 | episodes |
| `full_reward_successes`（别名 `successes`） | `done=True` 且 `final_reward >= 1-1e-6` | episodes |
| `purchase_without_full_reward` | `purchase_terminated - full_reward_successes` | episodes |
| `max_steps_terminated` | `termination=max_steps` 的任务数 | episodes |
| `context_limit_terminated` | `termination=context_limit` 的任务数 | episodes |
| `success_rate` | **主指标**：`full_reward_successes / episodes`，失败也进分母 | episodes |
| `conditional_success_given_purchase` | `successes / purchase_terminated`，仅诊断"买了但没买对"占比 | purchase_terminated |
| `mean_terminal_reward` | **任务奖励**：只有购买结束的 episode 记 `final_reward`，其余记 0 | episodes |
| `mean_final_reward` | 最后一步记录到的环境分数。**非购买 episode 这是页面匹配分，不是任务奖励** | episodes |
| `mean_steps` | 实际交互轮数均值，非法动作也消耗步数 | episodes |
| `invalid_action_rate` | `grounding=0` 的步数 / 总步数，无动作时为 `null` | steps |
| `grounding_accuracy` | `1 - invalid_action_rate`，无动作时为 `null` | steps |
| `episodes_with_invalid_actions` | 至少出现一次非法动作的 episode 数 | episodes |
| `termination_counts` | 按实际结束原因计数，包括 `purchase`、`max_steps` 和 `context_limit` | episodes |
| `success_rate_ci95` | 见 1.3 | — |

固定窗口超限记为 `context_limit`。该任务按未购买、终局奖励 0 计入任务分母，并单列超限次数。网络或服务异常会中断运行，应检查原始日志。

### 1.3 不确定性

- 每个任务只有 1 条 episode：报 95% Wilson 区间（`common.wilson`）。
- 同一任务重复采样（`--repeats > 1`）：轨迹不独立，**不报 Wilson**，改用按任务簇重采样的 bootstrap（2000 次，seed=42，`evaluation.cluster_bootstrap_ci`），并注明用的是簇 bootstrap。
- 规模感：n=160、p=0.5 时 Wilson 半宽约 ±7.7 个百分点；n=20 时约 ±20 个百分点；n=6 时约 ±31 个百分点。**少数任务上的成功差异不要写成"提升"**。
- 同一测试集上多次调参后的最优值不是无偏估计；冻结配置后只报告一次 test 结果。

## 2. 运行完整性核对

`rollout` 在采集前写入同名前缀的 `.meta.json`，其中 `selected_ids`、`repeats`、`config_sha256`、`ids_sha256`、`health.goal_fingerprint` 是核对依据。`summarize` 不会替你检查完整性，必须单独跑：

```bash
webshop-lab check-run --meta artifacts/b0-val.meta.json --jsonl artifacts/b0-val.jsonl \
  --config configs/eval-base.json --output artifacts/b0-val-audit.json
```

判定：

| 状态 | 含义 | 处理 |
|---|---|---|
| `complete` | 期望的 (task, repeat) 集合与 JSONL 完全一致 | 可以汇总 |
| `partial` | 缺少部分 episode（中断、手工删除） | 默认拒绝汇总；需 `--allow-partial` 且结果标"partial" |
| `mismatched` | 多了任务、重复了 (task, repeat)、`run_id` 或 fingerprint 不一致 | 视为无效，重跑 |

人工核对清单（每次收到日志都做一遍，约 5 分钟）：

1. `check-run` 的 `expected_episodes` 是否等于"任务数 × repeats"，且等于你被告知的任务数；
2. JSONL 首尾两行是否属于同一 `run_id`，`goal_fingerprint` 是否一致；
3. 抽 1 个成功、1 个"购买但非满奖励"、1 个 `max_steps`，打开原始 JSONL 逐步读动作与观测，确认与指标一致（不只看汇总数字）；
4. `config_sha256` 与给的 config 文件哈希一致（`evaluate --config` 会自动比对，被改过会给出 warning）。

## 3. B0/B1 公平性核对

只允许**一个**差异：`adapter`（B1 的 LoRA 产物）。其余字段必须完全相同：

| 字段 | 含义 |
|---|---|
| `model` | 基础模型名（含 revision 时以日志为准） |
| `load_in_4bit` | 量化方式 |
| `seed`、`temperature`、`top_p`、`top_k` | 采样设置（greedy 时 temperature=0） |
| `context_length`、`max_new_tokens` | 上下文与生成预算 |
| `max_steps` | 动作上限 |
| `environment_url` | 同一环境服务与 goal 顺序 |
| `goal_fingerprint` | 冻结的环境目标映射 |
| `selected_ids`（含顺序）、`repeats` | 同一 val 列表、同一次数 |

系统提示词与动作解析在代码里（`model.SYSTEM`、`common.parse_action`），所以两侧还必须来自**同一 commit**；不同 commit 的 B0/B1 不能对比。

**冻结的评估配置**（11/20）：`configs/eval-b0-frozen.json` 与 `configs/eval-b1-frozen.json` 已固定模型 `Qwen/Qwen2.5-1.5B-Instruct`、revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`、`goal_fingerprint=e69c9ae2…5638d8`、greedy 采样、上下文 2048、`max_steps=10`；两臂只有 `adapter` 不同，`check-parity --require-frozen` 必须为 true。冻结 val 清单在 `results/eval-frozen-20261120/val_ids.json`（160 个任务，sha256 `45440d724b33e69e13916d0adbe243cc63ce3bd67677b8220feff9f30b866c36`），划分的 `goal_map_sha256` 是 `6b5d9dfceee913828871b8dff62fd59720a40306738a92a496d1b0fb6838fa88`。正式开跑前先跑 `preflight --require-frozen`。

`eval-b1-frozen.json` 里的 adapter 路径目前是**占位**（`artifacts/sft-qwen15b-seed42/adapter`）。B1 的 SFT 产物若落在别的目录，必须在 B1 首次评估**之前**改这个路径并重新记录 `config_sha256`（B0 配置不受影响）；不要让 B1 的 run 用旧配置哈希去登记。

采样口径：`rollout` 由 `temperature` 决定 `do_sample`，配置里没写的 `top_k` 等值会从模型的 `generation_config.json` 继承（两侧同一模型，因此一致）。greedy（`temperature=0`）时模型自带的 `temperature`/`top_p`/`top_k` 会被忽略并可能打印警告，这是预期行为；报告只需写清"greedy，temperature=0，seed 42"。若某次 run 改用采样，必须把 `temperature`/`top_p`/`top_k` 都写进 config，否则 `check-parity` 只能比到前两项。

```bash
webshop-lab check-parity --a-meta artifacts/b0-val.meta.json --b-meta artifacts/b1-val.meta.json \
  --require-frozen --output artifacts/b0-b1-parity.json
```

退出码非 0 或 `blocking_issues` 非空时，不得把这对结果写进报告。`goal_fingerprint` 为空只允许出现在开发阶段；正式评估前必须从 `/health` 填进配置与 meta。

## 4. 失败分类

`evaluate --cases` 会给失败 episode 打一个主标签和一个次要信号列表，并保留该 episode 的全部动作、观测、奖励与错误信息。主标签顺序如下：

| 优先级 | 类别 | 判定规则（自动初筛） |
|---|---|---|
| 0 | `context_limit` | 固定窗口超限，保留错误说明并计入任务分母 |
| 1 | `engineering` | 步骤里出现连接、超时或服务错误，或结束原因无法识别 |
| 2 | `budget` | 已购买且奖励 < 1，购买页 `Price: $x` 超过指令的 `price lower than` 预算 |
| 3 | `specification` | 已购买且奖励 < 1，且价格未超预算：奖励 0 = 没有任何必需属性命中（买错商品或规格），0 < 奖励 < 1 = 部分命中 |
| 4 | `format` | 没有唯一可解析的 `Action:` 行（多动作、缺括号、截断），或动作解析成功但不在当前 `available` 列表 |
| 5 | `loop` | `max_steps` 结束且同一动作重复 ≥3 次，或同一"动作+观测"重复 ≥2 次 |
| 6 | `retrieval` | 所有 search 关键词与指令内容词零交集 |
| 7 | `other` | 没有规则命中 → 必须人工看日志，不代表模型没问题 |

购买结果优先于格式错误：WebShop 在被购买时返回 `done=True`，而**买错商品/规格时奖励常常正好是 0**，若让格式错误优先，这类"买了但没买对"会被记成格式问题而消失。因此同一 episode 可以同时有主标签与次要信号：主标签给购买结果，`format`/`loop`/`retrieval` 进 `secondary`。`evaluate` 的 `counts` 按主标签计数，`any_counts` 统计"只要出现过该信号"的 episode 数，报告里两者都要看。

已知局限（写报告时必须承认）：

- 这是**规则初筛**，不是人工标注。`retrieval` 依赖分词，"换个近义词就搜到"的正确行为可能被误判；`budget` 依赖页面上的 `Price: $x` 文本，自定义渲染会失效。
- `specification` 无法仅从文本区分"买错商品类型"与"商品对但规格/选项错"，两种情况合并在该类；报告措辞应写"选错商品或规格"。
- 成功 episode 不进入分类；`engineering` 不计入方法差异，单独列出。
- 上游附带的演示轨迹**不能**替代真实日志：见 `results/upstream-demo-data-check.json`（78 条轨迹、803/1170 个 assistant 回合不可解析、奖励只有 0/1），它只能用来校准"读得懂真实观测文本"。

人工核对流程：从 `--cases` 生成的工作表里每类挑 1–2 条，打开 JSONL 原文确认"动作确实长这样、观测确实是这个页面、奖励确实是这个数"，然后把确认过的案例抄进 `results/failure-cases-<method>.md` 并在报告里引用。没有核对过的自动标签不能直接进报告。

## 5. 结果登记与图表

登记表列（顺序固定，`check-register` 会校验表头）：

```text
run_id,status,method,model,model_revision,seed,split_sha256,goal_fingerprint,git_commit,config_path,
config_sha256,episodes,successes,purchase_terminated,success_rate,success_rate_ci95,mean_reward,
mean_steps,invalid_action_rate,peak_vram_gb,evidence_path,notes
```

规则：

- 一行 = 一次真实 run。`status` 取 `planned/running/complete/failed`；只有 `complete` 行可进报告。
- `method` 取 `B0/B1/P0/R-TG/R-PG`；旧标签 `R0/R1` 只用于 11/16 计划之前导出的结果，`check-register` 会给警告。
- `complete` 行必须同时具备：`split_sha256`（所用 `*_ids.json` 的 sha256）、`goal_fingerprint`、`git_commit`（本仓库存在的 commit）、`config_path` + `config_sha256`、`episodes/successes/purchase_terminated`、`success_rate` 与区间、`evidence_path`。
- `successes <= purchase_terminated <= episodes`，且 `success_rate` 必须等于 `successes/episodes`（1e-6 容差），区间必须包含该值。
- 溯源硬门槛：`run_id` 或 goal fingerprint 与 metadata 不一致 → 完成度直接判 `mismatched`，不能汇总；config 文件哈希不再等于 `config_sha256`、**或文件内容与 `metadata.config` 不一致**（例如只改了 metadata 里的 seed）→ `provenance_ok=false`、`usable_as_result=false`，`check-run` 与 `evaluate --register-row` 都会硬失败；`--split-ids` 必须覆盖本次实际评估的任务 ID，否则 split 哈希描述不了这次 run，`row_from_run` 拒绝登记。
- 输出里的 `usable_as_result` 只有在"任务集完整 + 溯源一致"时才为 true；partial 或溯源异常的诊断输出不能当完成证据。
- 目前只有表头，`check-register` 通过是正常状态；**表头不是结果**。

一条命令从评估直接生成登记行（避免手抄误差）：

```bash
webshop-lab evaluate --method B1 \
  --meta artifacts/b1-val.meta.json --jsonl artifacts/b1-val.jsonl --config configs/eval-b1-frozen.json \
  --split-ids results/eval-frozen-20261120/val_ids.json \
  --output artifacts/b1-val-evaluation.json --cases artifacts/b1-val-cases.md \
  --figures-dir artifacts/figures --register-row artifacts/b1-val-row.csv --peak-vram-gb 7.8
```

然后人工把 `artifacts/b1-val-row.csv` 的那一行贴进登记表，并跑：

```bash
webshop-lab check-register --register results/experiment-register.csv
webshop-lab figures --register results/experiment-register.csv --output results/success-by-method.svg
webshop-lab results-table --register results/experiment-register.csv --output results/summary.md
```

指标定义的机器可读版本在 `results/metrics-definition.json`：冻结开发 val 时，把它与 `*_ids.json`、评估 config 的 SHA 一起写进该次 run 的记录，之后不要再改口径。

结果表模板（等真实数据填，不要预填）：

| method | 模型 | 任务数 | 购买结束 | 满奖励成功 | success_rate (95% CI) | invalid action rate | 备注 |
|---|---|---|---|---|---|---|---|
| B0 |  |  |  |  |  |  |  |
| B1 |  |  |  |  |  |  |  |

`figures` 只画 `status=complete` 的行；没有真实行时它拒绝出图，避免出现"占位图被当成结果"。

## 6. 命令清单

目标机（A/HowseaonLink 执行，按 [实验手册](EXPERIMENTS.md) 第 4 节）：

```bash
webshop-lab rollout --config configs/eval-b0-frozen.json --ids results/eval-frozen-20261120/val_ids.json --output artifacts/b0-val.jsonl
webshop-lab rollout --config configs/eval-b1-frozen.json --ids results/eval-frozen-20261120/val_ids.json --output artifacts/b1-val.jsonl
```

复核机（E，CPU 即可）：

```bash
webshop-lab preflight    --a-config configs/eval-b0-frozen.json --b-config configs/eval-b1-frozen.json \
                         --ids results/eval-frozen-20261120/val_ids.json --require-frozen --output artifacts/preflight.json
webshop-lab check-run    --meta artifacts/b0-val.meta.json --jsonl artifacts/b0-val.jsonl --config configs/eval-b0-frozen.json
webshop-lab check-parity --a-meta artifacts/b0-val.meta.json --b-meta artifacts/b1-val.meta.json --require-frozen
webshop-lab evaluate     --method B0 --meta artifacts/b0-val.meta.json --jsonl artifacts/b0-val.jsonl \
                         --config configs/eval-b0-frozen.json --split-ids results/eval-frozen-20261120/val_ids.json \
                         --output artifacts/b0-val-evaluation.json --cases artifacts/b0-val-cases.md \
                         --figures-dir artifacts/figures --register-row artifacts/b0-val-row.csv
webshop-lab compare      --a-jsonl artifacts/b0-val.jsonl --b-jsonl artifacts/b1-val.jsonl \
                         --a-meta artifacts/b0-val.meta.json --b-meta artifacts/b1-val.meta.json \
                         --a-label B0 --b-label B1 --output artifacts/b0-b1-compare.json
python scripts/verify_metrics.py --jsonl artifacts/b0-val.jsonl --evaluation artifacts/b0-val-evaluation.json
webshop-lab check-register --register results/experiment-register.csv
webshop-lab check-register --register artifacts/b0-val-row.csv   # 贴入前先校验单行
webshop-lab figures      --register results/experiment-register.csv --output results/success-by-method.svg
webshop-lab results-table --register results/experiment-register.csv --output results/summary.md
```

`compare` 只接受**同一批任务**的两条 run，并按**任务**配对而不是按轨迹配对：

- 每个任务先聚合成"该任务的成功率"（1 条轨迹时就是 0/1），再比较两臂；
- 每个任务只有 1 条轨迹时，报精确 McNemar 检验；
- 有重复轨迹时不报 McNemar（其独立性假设不成立），只报按任务簇重采样的配对 bootstrap 区间；
- 任务集不同、或同一任务两臂的 repeat 下标不一致，直接报错，不把两组不同的任务当成对比。

登记表的硬门槛（任一不满足就拒绝写行）：`status=complete`、run_id 与 goal fingerprint 和 metadata 一致、config 文件哈希仍等于 `config_sha256`、`--split-ids` 必须覆盖本次实际评估的任务 ID（split 哈希要能描述这次 run）。

## 7. 当前缺口

- 没有真实 B0/B1 val 日志，因此没有成功率、没有区间、没有真实失败案例；本文第 1 节的数字只描述字段。手工复核 3 条轨迹、五类真实失败案例都要等目标机 `rollout`（11/19 那条任务因此仍是阻塞状态）。
- 上游演示轨迹已被检查过，**不能**当案例来源：`results/upstream-demo-data-check.json` 记录 78 条轨迹中 803/1170 个 assistant 回合不可解析、奖励只有 0/1、没有逐步奖励。
- `preflight` 现在对仓库里的 `configs/eval-sft.json` 会报 `adapter directory does not exist`，因为 SFT 产物还没进本地；这是预期行为，拿到 adapter 后再跑。
- `rollout` 与真实 WebShop 服务的联调、`--repeats` 采样预算、test 集一次性评估都依赖目标机，尚未执行。
- `compare` 的配对检验只回答"这两条 run 在这批任务上是否不同"，不覆盖多 seed 方差；12/05–06 的种子差异仍需单独汇总。
- 图表目前是纯 SVG（无 matplotlib），方法对比图只有一个维度（success rate）；若后面要画奖励分布或步数分布，再扩展 `figures.py` 并补测试。
- 自动化只覆盖"能算对"：任务与指令是否对齐、模型是否真的加载了 adapter，仍要靠 `doctor`、环境 `/health` 与人工抽查。

## 8. 代码与测试入口

| 内容 | 位置 |
|---|---|
| 完整性核对、指标、失败分诊、公平性 | `src/webshop_lab/evaluation.py` |
| 配对比较（McNemar + 配对 bootstrap） | `src/webshop_lab/comparison.py` |
| 跑前闸门（config / ids / parity / 登记表） | `src/webshop_lab/preflight.py` |
| 登记表校验、登记行与结果表 | `src/webshop_lab/register.py` |
| SVG 图表 | `src/webshop_lab/figures.py` |
| 独立指标复算（不 import 本包） | `scripts/verify_metrics.py` |
| 上游演示数据可用性检查 | `scripts/check_upstream_demo_data.py` |
| 指标定义 v1.1（机器可读） | `results/metrics-definition.json` |
| 单元测试（43 项，含端到端 fixture） | `tests/test_core.py`、`tests/test_evaluation.py`、`tests/test_analysis_tools.py` |
