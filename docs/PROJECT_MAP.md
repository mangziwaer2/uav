# 项目目录与文档地图

更新日期：2026-12-16。此页只作导航，不替代各实验目录中的冻结输入、清单与回执。

## 活动入口

- `run.py` 是唯一应用入口。运行环境为 `.venv/bin/python`，依赖清单为 `requirements.txt`。
- `src/uav_em/cli.py` 解析入口命令，`config.py` 保存配置，`io.py` 负责记录与文件读写。
- `README.md` 是仓库首页；研究交接从 [`AGENT_HANDOFF.md`](AGENT_HANDOFF.md) 开始。

## 目录边界

| 目录 | 用途 | 维护方式 |
|---|---|---|
| `src/uav_em/` | 当前 Python 实现 | 先确认调用链和冻结输入依赖，再改代码 |
| `tests/` | 活动测试 | 用 `run.py check` 运行完整测试，不用 skip 掩盖失败 |
| `docs/` | 研究方法、实验合同、运行和结果解释 | 先更新文档索引和交接记录，保留历史记录的时间范围 |
| `outputs/unknown_environment/` | 冻结场景和实验输出 | 每次实验写新目录，保留原始输入、失败和回放 |
| `assets/history/` | 归档的旧实现与旧材料 | 仅追溯，不直接修改或恢复到活动路径 |
| `assets/model_provenance/`、`assets/replay_reference/` | 模型来源和回放参考材料 | 按来源记录维护 |
| `datasets/` | 数据集 | 保留来源、版本和既有内容 |
| `downloads/` | 下载的文献及补充材料 | 作为资料留存，不视为实现入口 |
| `temp/` | 旧任务工作副本、诊断和临时试验 | 不是活动入口；不要为“整洁”而批量删除或挪动 |
| `开题/` | 开题报告材料 | 与项目实践中期报告分别维护 |

仓库没有 Git 工作流。不要提交或推送；不要用目录搬移代替文档导航。

## 研究文档怎么读

1. [`method.md`](method.md) 说明问题定义、当前可支持的研究主张、三个候选贡献和待验证边界。
2. [`fork_course.md`](fork_course.md) 说明逐点分岔实验的场景、传感、运动、目标、约束和配对规则。
3. [`contours.md`](contours.md) 说明等效场假设、信息边界、候选融合变体与评分方法。
4. [`gp_warning_report.md`](gp_warning_report.md) 给出 GP 预警模型的推导和消融结果。
5. [`contour_walkthrough.md`](contour_walkthrough.md) 以一个航次串起 GP、等效源、候选路线和后验评分。
6. [`planning_delay.md`](planning_delay.md) 记录固定规划时延的模拟条件和结果。
7. [`branch_literature.md`](branch_literature.md) 汇总延迟决策、主动观测、LLM 算子演化文献及待验证实验。
8. [`RUNNING.md`](RUNNING.md) 是命令行操作说明。运行前先确认输出目录名未占用。

历史数值和测试数量都应连同其文档日期阅读。交接摘要不是最新重跑记录。

## 实现模块索引

以下是进入实现时的阅读路线，不表示每个文件都属于当前主航次。

### GP 与预警

- `point_belief.py`：八种时空核尺度的因果 GP 模型平均。当前 `fork_trial.py` 与 `contour_trial.py` 的动态等效源航次通过它预测风险。
- `point_gp.py`：因果点测校验、训练点窗口与 Matérn 空间核乘指数时间核。
- `gp.py`：另一条固定先验后验实现，带空间支持度和条件协方差接口，供 `mission.py`、`gp_pricing.py` 等模块使用。
- `warning.py`：配合 `world_planner.py` 的事件预警检测器，带状态锁存、迟滞和冻结预测惊异度检查。它不是当前 `fork_trial.py` / `contour_trial.py` 主航次采用的预警实现。
- `alarm_models.py`、`alarm_trial.py`：预警模型比较和树搜索实验记录；与当前主航次分开阅读。
- 入口与评估：`fork_trial.py`、`contour_trial.py`、`gp_review.py`。

### 等效源与风险定价

- `contour_bank.py`：当前建筑有限位置假设、形状/趋势组合、拟合权重和风险分布。
- `contour_memory.py`：历史实测对候选路线估值的修正。
- `source_kernel.py`、`source_search.py`：较一般的等效源核与搜索组件，需按调用链确认使用场景。
- `gp_pricing.py`、`power.py`：GP/功率估值及尺度转换。

### 分岔路线与执行

- `fork_planner.py`：构造和核验制动可行的完整路线候选。
- `branch_operator.py`、`branch_graph.py`、`point_branches.py`：分岔动作、图和逐点候选逻辑。
- `point_flight.py`、`fork_trial.py`：飞行执行、采样、重规划和航次记录。
- `point_recourse.py`、`alarm_tree.py`：重规划补救/树搜索组件，调用时要核对采用的估计器及计算预算。
- `delay_planner.py`、`delay_trial.py`：固定时延敏感性实验。

### 环境、约束与回放

- `fork_course.py`、`radio_world.py`、`environment.py`：冻结场景、无线环境和仿真条件。
- `buildings.py`、`mission.py`、`cooperative.py`、`link.py`、`outcome.py`：几何、运动控制、链路和结果指标。
- `fork_replay.py`、`contour_replay.py`、`point_replay.py`：回放图像生成。报告用 GIF 遵守纯双图约束，真值仅供事后评价。

## 接手后的工作方式

- 用户当前安排是先由本会话理解和讲解算法。后续接手者的重点是完善创新点与算法方案。
- 先读 `AGENTS.md` 和交接文档，再沿主航次调用链确认实现，不凭模块名字推断其当前是否启用。
- 任何新实验使用新的空目录和原冻结条件。禁止按成绩更换场景、随机种子、端点、源参数、阈值或停止判据。
- 计算等待若在模型方案中出现，要与飞行时间分开记账，并保留原答、非法、超时和搜索开销。
- 讨论结果时明确区分代码已实现、已测过、报告中的计划和未验证的想法。
