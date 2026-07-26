# CS336 Assignment 3 Scaling 详细实现与学习文档

本文档面向当前公开仓库的实际实现状态，目标是把 Stanford CS336 Assignment 3: Scaling 的作业背景、提供资料、任务要求、实现思路、测试标准、提交流程、代码映射和课外阅读整理成一份可复现的中文说明。

需要先说明一点：CS336 Assignment 3 的主题是 scaling laws；systems 对应另一份作业。本实现和本文档均以当前仓库的 `cs336_assignment3_scaling.pdf` 为准。

## 1. 作业情况

这份作业的主题是语言模型 scaling laws。作业设定是：给定一个固定的大训练预算，目标是预测在这个预算下怎样选择模型大小、训练 token 数和训练超参数，才能得到最低训练/验证 loss。它本质上要求把小规模实验外推到大规模训练。

作业包含两个核心部分：

1. 合成数据上的 IsoFLOPs scaling law 练习。
2. 使用训练 API 或实验数据拟合 scaling law，预测 48 B200-hour 下的最优模型配置和最终验证 loss。

本仓库已经提供 API、训练、调度、schema、测试等基础代码；我们新增的是作业分析工具、脚本、测试、生成图和文档。

## 2. 提供的资料

当前仓库中和作业直接相关的资料如下：

| 资料 | 作用 |
| --- | --- |
| `cs336_assignment3_scaling.pdf` | 官方作业说明，包含任务、API、提交项和方法提示 |
| `data/isoflops_curves.json` | Part 2.1 的合成 IsoFLOPs 训练结果 |
| `README.md` | 安装依赖、API key、服务器和非学生运行说明 |
| `cs336_scaling/client.py` | 访问 Stanford hosted training API 的客户端 |
| `cs336_scaling/training/training_config.py` | API 训练配置及合法性校验 |
| `cs336_scaling/training/model/config.py` | Transformer architecture config |
| `tests/test_api.py` | API 行为测试 |
| `tests/test_scheduler.py` | 调度器测试 |
| `examples/client_example.ipynb` | API 提交和查询示例 |

本次实现新增或修改的关键文件如下：

| 文件 | 作用 |
| --- | --- |
| `cs336_scaling/analysis/power_law.py` | 幂律拟合、loss law 拟合 |
| `cs336_scaling/analysis/isoflops.py` | IsoFLOPs 数据结构、最优点选择、拟合入口 |
| `cs336_scaling/analysis/configs.py` | 从目标参数量生成合法 `TrainingConfig` |
| `cs336_scaling/analysis/experiments.py` | API/离线实验导入、completed-only 过滤、最终配置估计 |
| `cs336_scaling/analysis/plotting.py` | 不依赖 matplotlib 的 SVG 图生成 |
| `scripts/chinchilla_isoflops.py` | Part 2.1 端到端脚本 |
| `scripts/estimate_final_config.py` | 48 B200-hour 最终配置估计 CLI |
| `tests/test_analysis.py` | 新增分析测试 |
| `tests/fixtures/completed_scaling_runs.json` | 离线演示 fixture |
| `docs/assignment3_scaling_report.md` | 已生成的英文简版报告 |
| `docs/assignment3_scaling_detailed_guide_zh.md` | 本中文详细文档 |
| `docs/figures/isoflops_model_size.svg` | 模型大小 scaling law 图 |
| `docs/figures/isoflops_dataset_size.svg` | 数据量 scaling law 图 |
| `docs/figures/isoflops_summary.json` | IsoFLOPs 拟合结果 JSON |
| `docs/figures/sample_final_estimate.json` | 离线示例最终配置估计结果 |

## 3. 要完成的任务

### 3.1 Part 2.1: `chinchilla_isoflops`

作业要求使用 `data/isoflops_curves.json` 中的合成训练结果复现 Chinchilla IsoFLOPs 方法：

1. 对每个固定 compute budget `C`，找出 final loss 最低的训练 run。
2. 取该 run 的模型参数量 `N_opt(C)`。
3. 根据训练 FLOPs 近似公式 `C = 6ND` 推导数据量 `D_opt(C) = C / (6N)`。
4. 拟合幂律：
   - `N_opt(C) = a_N C^b_N`
   - `D_opt(C) = a_D C^b_D`
5. 外推到至少 `1e24` FLOPs 并画图。
6. 给出 `1e23` FLOPs 和 `1e24` FLOPs 下的预测模型大小、数据量。

### 3.2 Part 3: `scaling_laws`

作业要求使用训练 API 的实验结果，在 12 B200-hour 的小预算内拟合 scaling law，然后预测 48 B200-hour 的最终最优配置。真实学生需要：

1. 规划小规模实验。
2. 通过 Stanford API 提交训练配置。
3. 等待完成并读取 `status.val_losses[-1]` 作为 final validation loss。
4. 构建 scaling law。
5. 预测 48 B200-hour 下：
   - 最优非 embedding 参数量。
   - 训练 token 数。
   - 完整 `TrainingConfig`。
   - 预测 final validation loss。
6. 通过 `/final_submission` 提交预测。

用户不是 Stanford 学生，可能没有 Stanford ID、VPN、Gradescope 权限。因此本实现提供两条路径：

| 路径 | 说明 |
| --- | --- |
| Live API | 有 `A3_API_KEY` 且在 Stanford 网络时，用 `--fetch-api` 拉取真实实验 |
| Offline JSON | 没有 API 权限时，导入本地 JSON 实验结果，仍能复现拟合和配置生成流程 |

## 4. 总体思路

### 4.1 为什么用 IsoFLOPs

IsoFLOPs 的核心想法是把训练 compute budget 固定住，在相同 `C` 下扫不同模型大小 `N`。因为 `C = 6ND`，当 `C` 固定时，模型越大，可训练数据 token 数越少；模型越小，能看更多 token，但容量不足。因此同一个 compute budget 下通常存在一个 loss 最低的折中点。

找到多个预算 `C_i` 下的最优点后，就能拟合：

```text
N_opt(C) = a_N C^b_N
D_opt(C) = a_D C^b_D
```

这就是从小规模实验外推到大规模预算的依据。

### 4.2 为什么用 log-log 线性回归

幂律 `y = a x^b` 两边取 log 后变成：

```text
log y = log a + b log x
```

因此可以对 `(log x, log y)` 做普通最小二乘线性回归。这样实现简单、可解释、依赖少，并且符合 handout 对 power law 的要求。

实现位置：

- `fit_power_law`: `cs336_scaling/analysis/power_law.py`
- `fit_isoflops_scaling_law`: `cs336_scaling/analysis/isoflops.py`

### 4.3 loss 预测怎么做

作业要求预测最终 validation loss，但没有强制指定 loss law。本实现使用一个简单透明的形式：

```text
L(C) = E + A C^b
```

其中 `E` 是 irreducible loss。实现方式是扫描一系列低于最小观测 loss 的 `E`，然后对 `log(L - E)` 和 `log(C)` 拟合幂律，选择原始 loss 残差最小的拟合。

实现位置：

- `fit_loss_power_law`: `cs336_scaling/analysis/power_law.py`

### 4.4 最终模型配置怎么生成

作业说明要求用如下近似估计非 embedding 参数量：

```text
non_embedding_params = 12 * n_layer * d_model^2
```

因此最终配置生成流程是：

1. scaling law 预测目标非 embedding 参数量。
2. 搜索合理的 `num_hidden_layers`。
3. 反推出接近目标的 `hidden_size`。
4. 把 `hidden_size` round 到 head-compatible multiple。
5. 设置：
   - `head_dim = 64` 或 `128`
   - `num_attention_heads = hidden_size / head_dim`
   - `num_key_value_heads = num_attention_heads`
   - `intermediate_size` 约为 `8/3 * hidden_size` 并向上取整
6. 构造并通过 `TrainingConfig` 校验。

实现位置：

- `select_architecture_for_params`: `cs336_scaling/analysis/configs.py`
- `build_training_config_for_target`: `cs336_scaling/analysis/configs.py`

### 4.5 为什么不默认提交 API

真实 `/final_submission` 会替换用户最新提交。用户不是 Stanford 学生，也可能没有提交资格。因此脚本默认只输出 JSON，不提交。只有显式加 `--submit` 才会调用 API。

实现位置：

- `scripts/estimate_final_config.py`

## 5. 每个任务如何完成

### 5.1 IsoFLOPs 合成数据任务

对应代码：

- `cs336_scaling/analysis/isoflops.py`
- `cs336_scaling/analysis/power_law.py`
- `cs336_scaling/analysis/plotting.py`
- `scripts/chinchilla_isoflops.py`

执行命令：

```sh
uv run python scripts/chinchilla_isoflops.py --output-dir docs/figures
```

脚本完成的步骤：

1. 读取 `data/isoflops_curves.json`。
2. 用 `select_isoflops_optima` 按 `compute_budget` 分组。
3. 每组选择 `final_loss` 最低的 run。
4. 用 `dataset_tokens_for_compute(C, N)` 计算 `D`。
5. 用 `fit_power_law` 拟合 `N_opt(C)` 和 `D_opt(C)`。
6. 用 `write_power_law_svg` 写出两张 SVG 图。
7. 写出 `docs/figures/isoflops_summary.json`。

当前关键结果：

```text
N_opt(C) = 1.1634106364 * C^0.4686826677
D_opt(C) = 0.1432569563 * C^0.5313173323
```

预测：

| Compute FLOPs | 预测参数量 | 预测数据 token |
| ---: | ---: | ---: |
| `1e23` | `7.005423390e10` | `2.379109118e11` |
| `1e24` | `2.061185392e11` | `8.085961958e11` |

`1e24` FLOPs 已经远高于观测区间上限 `3e21`，因此仍属于强外推；它适合展示拟合趋势，不应被当作真实大规模训练的精确保证。

### 5.2 48 B200-hour 最终配置估计任务

对应代码：

- `cs336_scaling/analysis/experiments.py`
- `cs336_scaling/analysis/configs.py`
- `scripts/estimate_final_config.py`

离线演示命令：

```sh
uv run python scripts/estimate_final_config.py \
  --input tests/fixtures/completed_scaling_runs.json \
  --target-flops 9.6e18 \
  --output-json docs/figures/sample_final_estimate.json
```

真实 API 路径示例：

```sh
export A3_API_KEY=06123456
uv run python scripts/estimate_final_config.py \
  --fetch-api \
  --export-api-experiments docs/figures/api_experiments.json \
  --output-json docs/figures/final_estimate.json
```

如果确认要提交：

```sh
uv run python scripts/estimate_final_config.py \
  --fetch-api \
  --output-json docs/figures/final_estimate.json \
  --submit
```

脚本完成的步骤：

1. 从 API 或 JSON 读取实验。
2. 只保留 `status.status_type == "completed"` 的实验。
3. 读取 `val_losses[-1]` 作为 final validation loss。
4. 从 `TrainingConfig` 计算非 embedding 参数量。
5. 用 `6ND` 计算训练 FLOPs。
6. 按近似相同 compute budget 分组。
7. 每组选择 loss 最低的 run。
8. 拟合 scaling law。
9. 预测目标 FLOPs 下的参数量、token 数和 loss。
10. 生成合法 `TrainingConfig`。
11. 输出 JSON；默认不提交。

离线 fixture 的输出不是 leaderboard 结果，只是用于证明 pipeline 可运行。当前示例输出：

| 字段 | 值 |
| --- | ---: |
| predicted non-embedding params | `5.577096018e8` |
| predicted train tokens | `2.868876553e9` |
| predicted validation loss | `3.2072401901` |
| generated layers | `35` |
| generated hidden size | `1152` |
| generated heads | `18` |
| quantized train tokens | `2,868,903,936` |

### 5.3 API/schema 相关修复

为了让分析脚本可以独立导入，修复了一个原有导入环：

```text
training.model.config -> schemas.base -> schemas.__init__ -> training_config -> training.model.config
```

修复方式：

- 新增 `cs336_scaling/pydantic_base.py`。
- 把 `FrozenForbidExtraModel` 移到这个不依赖 schema package 初始化的模块。
- `cs336_scaling/schemas/base.py` 保留兼容 re-export。

对应文件：

- `cs336_scaling/pydantic_base.py`
- `cs336_scaling/schemas/base.py`
- `cs336_scaling/training/training_config.py`
- `cs336_scaling/training/model/config.py`
- `cs336_scaling/training/optimizer.py`
- `cs336_scaling/schemas/event.py`
- `cs336_scaling/schemas/experiment.py`
- `cs336_scaling/api/internal.py`

另外，`tests/test_api.py` 的 helper 原先设置 `num_key_value_heads=1`，但当前 `TrainingConfig` 校验要求 `num_key_value_heads == num_attention_heads`。因此将测试 helper 改为 `num_key_value_heads=hidden_size`，使测试生成合法配置。

## 6. 测试要求、测试标准和当前结果

### 6.1 新增分析测试

测试文件：

- `tests/test_analysis.py`

覆盖标准：

| 测试 | 标准 |
| --- | --- |
| `test_fit_power_law_recovers_known_relation` | 已知幂律关系应被恢复到数值误差范围内 |
| `test_select_isoflops_optima_takes_lowest_loss_per_budget` | 每个 compute budget 只选择最低 loss run |
| `test_isoflops_fit_on_assignment_data_predicts_positive_values` | 作业数据可拟合，外推结果为正 |
| `test_dataset_tokens_for_compute_uses_chinchilla_formula` | `D = C / (6N)` 公式正确 |
| `test_training_config_for_target_is_valid_and_close_to_target` | 生成配置合法，参数量接近目标 |
| `test_architecture_selection_and_token_quantization` | hidden/head/token divisibility 合法 |
| `test_completed_runs_from_api_payload_filters_to_completed` | 只使用 completed 实验 |
| `test_final_estimate_from_completed_run_fixture` | 离线 fixture 可端到端生成 final estimate |

当前公开仓库使用以下离线测试命令；它不需要 PostgreSQL：

```sh
uv run --extra server pytest -q tests/test_analysis.py tests/test_config.py
```

当前验证结果：`12 passed`。

### 6.2 全量测试

运行命令：

```sh
INTERNAL_API_KEY=test-internal-key uv run pytest
```

测试标准：

1. API endpoint 行为正确。
2. 预算统计正确。
3. 重复训练配置被拒绝。
4. final submission 可保存和读取。
5. scheduler 按 running count 和 queue time 选择任务。
6. 新增 analysis 测试全部通过。

本次公开发布没有重跑全量数据库测试。全量测试需要本地 PostgreSQL，因为 `tests/conftest.py` 会创建和删除临时数据库；还需要设置 `INTERNAL_API_KEY`。这项限制不影响上面的离线 scaling-law 测试。

### 6.3 静态检查和格式检查

运行命令：

```sh
uv run ruff check cs336_scaling scripts tests
uv run ty check cs336_scaling/analysis scripts/chinchilla_isoflops.py scripts/estimate_final_config.py tests/test_analysis.py
```

测试标准：

| 工具 | 标准 |
| --- | --- |
| `ruff check` | 无 lint 诊断 |
| `ty check` | analysis 相关代码无类型诊断 |

当前验证结果：二者均 `All checks passed!`。

### 6.4 脚本端到端测试

IsoFLOPs：

```sh
uv run python scripts/chinchilla_isoflops.py --output-dir docs/figures
```

标准：

1. 成功读取 `data/isoflops_curves.json`。
2. 打印 selected optima。
3. 打印 `1e23` 和 `1e24` 预测。
4. 写出：
   - `docs/figures/isoflops_model_size.svg`
   - `docs/figures/isoflops_dataset_size.svg`
   - `docs/figures/isoflops_summary.json`

Final estimate：

```sh
uv run python scripts/estimate_final_config.py \
  --input tests/fixtures/completed_scaling_runs.json \
  --target-flops 9.6e18 \
  --output-json docs/figures/sample_final_estimate.json
```

标准：

1. 成功读取 fixture。
2. 只使用 completed/scaling records。
3. 输出 JSON 可被解析。
4. `training_config` 通过仓库 schema 校验。
5. 写出 `docs/figures/sample_final_estimate.json`。

## 7. 提交流程

作业说明要求提交：

| 提交物 | 说明 |
| --- | --- |
| `writeup.pdf` | 详细描述 scaling law 方法、实验设计、预测结果 |
| `code.zip` | 拟合 scaling law 和计算估计值的代码 |
| API final submission | 通过 `/final_submission` 提交最终配置和预测 loss |

本仓库当前对应关系：

| 作业提交物 | 当前可用材料 |
| --- | --- |
| `writeup.pdf` | 可由 `docs/assignment3_scaling_report.md` 或本文档整理生成 |
| `code.zip` | 包含 `cs336_scaling/analysis/`、`scripts/chinchilla_isoflops.py`、`scripts/estimate_final_config.py`、测试和 fixture |
| API final submission | `scripts/estimate_final_config.py --submit`，但默认不开启 |

由于用户不是 Stanford 学生，可能不能访问 API 或 Gradescope。因此当前实现重点是：

1. 完成本地可复现的数学和代码流程。
2. 支持未来导入真实 API 实验结果。
3. 避免误提交 `/final_submission`。

## 8. 当前实现的局限

1. 没有真实 Stanford API completed experiments，因此 48 B200-hour 的 leaderboard 结果不能被真实验证。
2. 离线 fixture 是合成数据，只验证 pipeline，不代表真实 loss。
3. loss law 使用简单的 `E + A C^b` 扫描拟合，适合透明复现，但不是唯一可选方法。
4. 最终超参数生成采用保守 heuristic；真实竞赛中应进一步用小规模实验调学习率、batch size、layer-depth tradeoff。
5. `1e24` FLOPs 的 IsoFLOPs 预测远离观测范围，不应当被解释为精确的大规模训练结论。

## 9. 2025-2026 课外知识补充

课外阅读部分结合独立调研与公开资料核对，下面按“和 CS336 A3 Scaling 的贴近程度”整理 2025-2026 年的代表性进展，并补充它们对本作业的启发。

整体来看，2025-2026 的 scaling-law 讨论已经不再局限于 Chinchilla 式的 dense LM `N-D-C` 三变量拟合，而是扩展到 loss surface、超参数 scaling、precision、MoE sparsity、数据混合、数据受限、合成数据、skill-specific evaluation、蒸馏、优化器和硬件系统等维度。本作业仍然是很好的最小闭环：先把 `C≈6ND`、IsoFLOPs 和小实验外推做清楚，再理解现实系统里哪些假设会被打破。

### 9.1 更精细的 scaling-law / loss-surface 建模

1. **Farseer: A Refined Scaling Law in Large Language Models**
   来源：[项目页](https://farseer-scaling-law.github.io/) / arXiv，2025。
   核心观点是直接拟合 `L(N,D)` loss surface，而不只拟合 Chinchilla 风格的平均幂律；并指出 `D/N≈20` 只在中等 compute 区间近似成立，最优 `D/N` 可能随 compute 继续上升。
   **和 A3 的关系**：A3 Part 2 的 IsoFLOPs 方法会先在每个 `C` 上取最优点，再拟合 `N_opt(C)` 和 `D_opt(C)`。Farseer 提醒我们：如果能拿到更多小实验，直接拟合二维 loss surface 往往比只拟合最优点更稳健，也更容易报告外推误差和数据量敏感性。

2. **A Hitchhiker's Guide to Scaling Law Estimation**
   来源：[arXiv:2410.11840](https://arxiv.org/abs/2410.11840)，2024 背景但对 2025-2026 实践仍重要。
   这篇文章系统讨论 scaling law 拟合时的估计偏差、外推风险、数据点选择、噪声和误差报告。
   **和 A3 的关系**：我们当前的 `fit_power_law` 是透明、可复现的 log-log OLS；真正写作业报告或做工业预测时，还应加入置信区间、holdout compute budget、bootstrap 或 leave-one-budget-out 检验。

3. **Compute-Optimal LLMs Provably Generalize Better With Scale**
   来源：[arXiv:2504.15208](https://arxiv.org/abs/2504.15208)，2025。
   该工作从理论角度研究 compute-optimal scaling 与泛化之间的关系。
   **和 A3 的关系**：A3 使用经验 loss 曲线做决策；这类理论工作帮助解释为什么在固定 compute 下沿 compute-optimal frontier 增长，可能比任意扩大模型或数据更可靠。

### 9.2 超参数、优化器和训练策略 scaling

4. **Predictable Scale Part I: Optimal Hyperparameter Scaling Law in LLM Pretraining**
   来源：[项目页](https://step-law.github.io/)，2025。
   该工作用约 3700 个从零训练模型总结学习率、batch size 等超参数的 scaling law；结论包括最优学习率同时依赖 `N,D`，batch size 主要依赖 `D`。
   **和 A3 的关系**：A3 Part 3 不只是选参数量和 token 数，还要给 48 B200-hour run 选 learning rate、batch size、warmup。当前实现采用保守 heuristic；如果有 API 预算，更好的做法是把超参数也纳入小规模 sweep。

5. **Muon is Scalable for LLM Training**
   来源：[arXiv:2502.16982](https://arxiv.org/abs/2502.16982)，Moonshot AI 等，2025。
   核心观点是 Muon 优化器在大规模 LLM 训练中可扩展，并报告相对 AdamW 的 compute efficiency 改善。
   **和 A3 的关系**：A3 的 scaling law 隐含优化器和训练配方固定。若 optimizer 从 AdamW 换成 Muon，loss-vs-compute 曲线会整体改变。因此小实验和 48 B200-hour final 必须保持 optimizer/超参族一致，不能混用不同训练 recipe 的 loss 点。

6. **Revisiting Scaling Laws for Language Models: The Role of Data Quality and Training Strategies**
   来源：[ACL Anthology 2025](https://aclanthology.org/2025.acl-long.1163/)，2025。
   该工作强调 scaling law 不只由参数量和 token 数决定，数据质量、训练策略同样会改变 loss 曲线。
   **和 A3 的关系**：Part 3 的 12 B200-hour 预算不应只扫模型大小，也应把学习率、batch、训练时长、评估分布等控制变量固定或系统化调参，否则拟合到的是混杂效应。

### 9.3 数据受限、数据混合与合成数据

7. **Scaling Data-Constrained Language Models**
   来源：[JMLR 2025](https://jmlr.org/papers/v26/24-1000.html)，原始预印本 [arXiv:2305.16264](https://arxiv.org/abs/2305.16264)。
   该论文讨论高质量数据有限时，Chinchilla 的“更多 token”策略如何变化。
   **和 A3 的关系**：作业公式 `D=C/(6N)` 把 token 当成同质资源，但现实中高质量 token 有上限；如果需要重复数据或混入低质量数据，最优 `D` 不再只是 token 计数问题。

8. **Scaling Laws for Optimal Data Mixtures**
   来源：NeurIPS 2025 / OpenReview，Mustafa Shukor et al.。
   核心观点是把数据域权重 `h` 放入 `L(N,D,h)`，用小规模实验预测大规模最优数据混合。
   **和 A3 的关系**：CS336 A3 固定数据分布，只拟合 `N,D`；工业训练会同时优化 web、code、math、多语种等 mixture，不同数据配比会改变 IsoFLOPs profile 的最优点。

9. **Data Mixing Laws: Optimizing Data Mixtures by Predicting Language Modeling Performance**
   来源：[arXiv:2403.16952](https://arxiv.org/abs/2403.16952)，2024 背景。
   该工作同样把 scaling law 扩展到数据混合比例选择。
   **和 A3 的关系**：如果我们把 A3 的 pipeline 扩展到工业训练，应把每条实验记录中的数据 mixture 作为显式字段，而不能只保存 `parameters / tokens / loss`。

10. **Scaling Laws for Mixture Pretraining Under Data Constraints**
    来源：[arXiv:2605.12715](https://arxiv.org/abs/2605.12715)，2026。
    该工作研究目标领域数据有限时的混合预训练，指出稀缺目标数据可在一定范围内重复使用，最优重复次数依赖 compute、模型规模和数据量。
    **和 A3 的关系**：Chinchilla/A3 默认 token 不重复或重复影响可忽略；数据受限场景下，epoching、本域数据重复和通用数据正则化会改变 compute-optimal `D`。

11. **Scaling Laws of Synthetic Data for Language Models**
    来源：[arXiv:2503.19551](https://arxiv.org/abs/2503.19551)，Microsoft Research 等，COLM 2025。
    核心观点是合成数据也能呈现可预测 scaling，但收益可能在某些 token 规模附近平台化；更大模型可能用更少合成 token 达到最优。
    **和 A3 的关系**：A3 把 token 数作为同质变量；若训练数据包含合成数据，应关注“有效 token”而不是纯计数，48 B200-hour 的最优 token 数可能受数据质量平台期限制。

### 9.4 任务能力、评估与蒸馏

12. **Compute Optimal Scaling of Skills: Knowledge vs Reasoning**
    来源：[ACL Anthology Findings 2025](https://aclanthology.org/2025.findings-acl.688/)，University of Wisconsin / Meta。
    该工作指出 compute-optimal scaling 是 skill-dependent；知识问答、代码/推理等任务的最优参数量和数据量不同，验证集组成错误可让最优参数预测产生很大偏差。
    **和 A3 的关系**：A3 优化的是 validation loss；48 B200-hour 的“最优模型”只对该验证分布最优，不一定对代码、数学、知识或下游榜单同时最优。

13. **Prescriptive Scaling Reveals the Evolution of Language Model Capabilities**
    来源：[arXiv:2602.15327](https://arxiv.org/abs/2602.15327)，2026 预印本。
    该方向从“预测 loss”进一步走向“预测能力随 scale 如何出现和演化”。
    **和 A3 的关系**：作业优化 validation loss，但真实产品更关心 reasoning、coding、tool use 等能力指标；后续可以把 `val_loss` 扩展为多指标 scaling。

14. **Distillation Scaling Laws**
    来源：ICML 2025 / OpenReview，Dan Busbridge et al.。
    该工作建立 teacher/student 蒸馏的 compute allocation scaling law；当已有 teacher 或要训练多个 student 时，蒸馏可能比普通监督预训练更优。
    **和 A3 的关系**：A3 是单模型从头训练视角，`C=6ND` 全部分给一个 dense LM；蒸馏把 compute 分到 teacher、student 和数据生成/标注上，形成更复杂的 compute allocation 问题。

### 9.5 推理和 test-time compute scaling

15. **Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters**
    来源：[arXiv:2408.03314](https://arxiv.org/abs/2408.03314)，2024 背景，2025 后持续影响 test-time scaling 讨论。
    该工作研究在推理时增加采样、搜索或验证计算，可能比单纯增大模型参数更划算。
    **和 A3 的关系**：A3 优化训练 compute 下的模型大小和 token 数，而 2025-2026 工业界越来越重视 inference-time compute 的最优分配。

16. **Inference Scaling Laws: An Empirical Analysis of Compute-Optimal Inference for Problem-Solving with Language Models**
    来源：[arXiv:2408.00724](https://arxiv.org/abs/2408.00724)，2024 背景。
    该工作把 scaling law 思路用于推理阶段的问题求解，分析模型大小、样本数、验证器等推理 compute 的 tradeoff。
    **和 A3 的关系**：训练阶段有 `C=6ND`，推理阶段也需要建立模型大小、样本数、搜索深度、验证器成本和任务成功率之间的 compute-performance 曲线。

17. **Sleep-time Compute: Beyond Inference Scaling at Test-time**
    来源：[arXiv:2504.13171](https://arxiv.org/abs/2504.13171)，2025。
    该方向讨论不只在用户请求时增加计算，还可以在“sleep time”做额外计算或准备。
    **和 A3 的关系**：compute-optimality 不只是一条训练曲线，还可以跨训练、推理、缓存、检索和长期记忆重新分配。

### 9.6 硬件、精度、MoE 和训练系统

18. **Scaling Laws for Precision**
    来源：[ICLR 2025 Oral](https://proceedings.iclr.cc/paper_files/paper/2025/hash/b2cac94f82928a85055987d9fd44753f-Abstract-Conference.html)，Harvard / Stanford / MIT / Databricks / CMU。
    核心观点是把训练/推理数值精度纳入 scaling law；低精度会改变“有效参数量”和 quantization loss，有时低精度训练更大模型反而 compute-optimal。
    **和 A3 的关系**：A3 把 B200-hour 简化成 wall-clock budget，但真实 B200 上 FP8/FP4/bfloat16 会改变有效 FLOPs 与 loss；若 API 固定 bf16，就要避免把结果外推到低精度训练系统。

19. **Scaling Laws for Floating Point Quantization Training**
    来源：[arXiv:2501.02423](https://arxiv.org/abs/2501.02423)，2025。
    这类工作研究低精度训练/量化训练对 scaling 的影响。
    **和 A3 的关系**：同样的 wall-clock budget 下，如果低精度训练稳定可用，实际可训练 token 和模型大小都会改变。

20. **Scaling Law for Quantization-Aware Training**
    来源：[arXiv:2505.14302](https://arxiv.org/abs/2505.14302)，2025。
    该工作关注 quantization-aware training 如何随模型规模变化。
    **和 A3 的关系**：它补充了 A3 的成本模型：训练 loss、部署精度、量化误差和推理成本之间存在新的 tradeoff。

21. **Parameters vs FLOPs: Scaling Laws for Optimal Sparsity for MoE LMs**
    来源：[OpenReview PDF](https://openreview.net/pdf?id=l9FVZ7NXmm)，Apple / MIT，ICML 2025。
    核心观点是 MoE 中 total parameters、active parameters、FLOPs per token 可解耦；固定训练 FLOPs 下存在最优稀疏度。
    **和 A3 的关系**：A3 的 `C≈6ND` 和参数估算默认 dense Transformer。MoE 会打破“参数量约等于每 token compute”的假设，因此 A3 的预测只适用于 dense 模型。

22. **Scaling Laws for Upcycling Mixture-of-Experts Language Models**
    来源：[arXiv:2502.03009](https://arxiv.org/abs/2502.03009)，2025。
    MoE/upcycling 让参数量、激活参数量和训练 compute 的关系更复杂。
    **和 A3 的关系**：A3 用 `12 * n_layer * d_model^2` 估算 dense non-embedding params；MoE 需要区分 total params、active params、routing cost 和训练/推理 cost。

23. **Communication-Efficient Language Model Training Scales Reliably and Robustly: Scaling Laws for DiLoCo**
    来源：[arXiv:2503.09799](https://arxiv.org/abs/2503.09799)，2025。
    该工作研究通信高效分布式训练的 scaling。
    **和 A3 的关系**：大模型训练瓶颈常常不是公式里的 `6ND`，而是通信、并行效率、故障恢复和集群利用率；这会影响 B200-hour 到有效训练 compute 的换算。

24. **Scaling Inference-Efficient Language Models**
    来源：[arXiv:2501.18107](https://arxiv.org/abs/2501.18107)，2025。
    该方向关注不仅训练 loss 好，还要推理效率好。
    **和 A3 的关系**：48 B200-hour 下训练 loss 最优的模型未必 deployment 最优，真实系统还要考虑 latency、吞吐、KV cache、batching 和 serving 成本。

25. **DeepSeek-V3 Technical Report**
    来源：[arXiv:2412.19437](https://arxiv.org/abs/2412.19437)，DeepSeek-AI，2025 修订版。
    该报告介绍 671B total / 37B active MoE、14.8T tokens、FP8、MLA、DeepSeekMoE、MTP 和稳定大规模训练。
    **和 A3 的关系**：这是工业训练系统如何超越简单 dense `6ND` 估算的案例。MoE、FP8、pipeline、load balancing、训练稳定性都会影响 B200-hour 到有效训练 compute 的转换。

26. **MLPerf Training v5.0 / NVIDIA Blackwell Training Results**
    来源：[MLCommons](https://mlcommons.org/2025/06/mlperf-training-v5-0-results/) / [NVIDIA Blog](https://blogs.nvidia.com/blog/blackwell-performance-mlperf-training/)，2025。
    MLPerf v5.0 引入 Llama 3.1 405B pretraining benchmark，B200/GB200 等 Blackwell 系统成为公开训练系统评测重点。
    **和 A3 的关系**：A3 用 48 B200-hour 作为预算单位。真正把 wall-clock 转成 FLOPs 时，必须考虑硬件、kernel、通信、precision、MFU；同样的 `C` 在不同系统上不是同样的可达训练进度。

27. **Epoch AI 关于 frontier AI scaling 和 training compute 的系列分析**
    来源：[Epoch AI](https://epoch.ai/)，2025-2026 持续更新。
    Epoch AI 的报告经常整理 frontier model 的训练 compute、硬件、数据和算法效率趋势。
    **和 A3 的关系**：课程作业用 48 B200-hour 作为目标预算，而真实 frontier 训练的预算、硬件规模、数据瓶颈和能耗约束是同一套 scaling 问题的工业版本。

28. **NVIDIA 关于 Blackwell/B200、推理 scaling 和训练系统的技术博客**
    来源：[NVIDIA Technical Blog](https://developer.nvidia.com/blog/)，2025-2026 持续更新。
    这类博客关注 GPU 架构、低精度、并行训练、inference serving 和系统吞吐。
    **和 A3 的关系**：作业把硬件抽象成 wall-clock budget，NVIDIA 系统文章能帮助理解为什么同样的 FLOPs 在不同 kernels、precision、batching 和并行策略下会对应不同 wall-clock。

## 10. 总结

本次实现把 CS336 Assignment 3 Scaling 拆成了两个层次：

1. **确定可复现的数学核心**：IsoFLOPs 分组、最低 loss 选择、`D=C/(6N)`、log-log 幂律拟合、外推和画图。
2. **构建可扩展的实验分析 pipeline**：支持 Stanford API，也支持离线 JSON；只使用 completed runs；生成合法 final `TrainingConfig`；默认不提交 API。

从工程角度看，这次改动尽量把作业分析逻辑放在 `cs336_scaling/analysis/`，避免侵入训练/API 主路径。新增测试覆盖了数学公式、数据过滤、配置生成和端到端估计。全量测试在提供 `INTERNAL_API_KEY` 且本地 PostgreSQL 可用时通过。

从学习角度看，这份作业的重点不是某个具体数字，而是理解 scaling law 的外推边界：小规模实验如何设计、哪些变量必须固定、为什么 loss/compute 曲线可能失效、以及训练 compute 最优不等于真实系统最优。2025-2026 的新进展显示，scaling law 正在从单纯的 dense model pretraining loss，扩展到数据质量、数据混合、推理计算、低精度训练、MoE、分布式系统和能力预测等更复杂的问题。
