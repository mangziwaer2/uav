<<<<<<< HEAD
# 交接：下一步扩展坐标提点与选路RL

先读本页，再读[方法](method.md)；执行看[使用说明](RUNNING.md)。唯一活动实现src/uav_em，根run.py唯一入口。当前没有训练/模型进程，P0–P15全部关闭；本轮只做工程精简与迁移，没有启动新科学。

## 用户最新任务

用户认可已有有限训练改善，下一位agent重点完善**坐标提点和选路**：提得好，再选好路。分岔/等效源算子阶段冻结，沿用GP因果预警→LLM源初始化/进化→自适应world→LLM提点→优化RRT*完整连接→LLM选路→执行。不无限磨提示等未训练模型最优，不默认教师/SFT。

当前nodes/select已经与源控制共同参与RL，但nodes只在已有节点组合和有限偏置坐标中选择，select在带模板理由的有限路线取舍菜单中选择；不是自由坐标生成。下一步需扩展模型真正生成坐标，并改善最终路线比较/探索和阶段信用，不能写成“此前完全没训练提点/选路”。

## 当前可靠证据

[最新回放](../outputs/rl4b_balanced_002_review/combined.html) · [新增到达002](../outputs/rl4b_balanced_002_review/positive_case.html) · [报告](../outputs/rl4b_balanced_002_review/README.md)。P15四场开发：强GP2/4、world1/4、RL前4B1/4、后2/4到达；共同成功003的J30.868936→34.387102（+11.397%）。002由6.65s失联变为24.57s到达、J48.513800。有限到达改善，代价未同步改善，未超过强GP到达数。

真实6次LoRA更新、28回合、7场、401动作参与梯度；128只是登记池。容易12/12、中等6/8、原难度1/8到达，每级覆盖两镜像布局。原难度一组全失败无更新，另一组才产生一次有效更新。002首个分歧为同initial公开提示/seed下种群改变，后续world/候选不同；节点ID回复相同，两次evolve数值方向相同，不能单独归功进化方向或选路。

P14退化3/4→1/4和P13接口对照等已冷存，原失败保留，见[基线摘要](../assets/history/baselines.md)。别从几次更新或小样本直接判4B容量不足。

## 接下来如何推进

1. 先定义自由坐标动作编码/精度/范围与结构化输出；沿用node_protocol逐点建筑、共同GP窗unknown和原已飞＋余程约束核验，所有合法已列ID保留，不整批拒绝。当前有限TokenTrie不支持任意坐标，须明确改造它及概率记录。
2. 选路继续由模型真实选合法ID，不用数值argmin代替。全候选共冻结GP计价窗，参考完整条件目标，分清事实正确和取舍合理。可研究独立选路阶段训练，再联合。
3. 明确阶段信用：当前整局优势复制给所有动作，长回合按动作累积权重更大；全失败组无梯度，−1000罚在组内标准化后不自动解决探索。优先原难度成功数据、探索与GiGPO式公开重复状态分组；不能合并不同GP/world为相同状态，不能用真图给actor补答案。
4. 新科学/模型/训练前自主冻结新合同、新场/拆分、allowlist、强N、上下文/输出、墙钟/GPU/显存/数据和停止条件，无总询问/token上限。当前整理不运行此实验。训练不足再考虑教师，先不缩1.7B。

P15 adapter在outputs/rl4b_balanced_002/adapters/final，latest含优化器/RNG。当前learn从官方4B开始；接现有adapter继续必须在新合同显式接入权重SHA、优化器及概率/新动作兼容，不复制目录冒称续训、不续P15预算。

## 当前代码与工程验证

代码索引见[src说明](../src/uav_em/README.md)。改RL优先action_interface.py、rl_policy.py、learning.py；连续点校验在node_protocol.py与decision.py，完整五阶段在planner.py。旧HTTP模型服务/独立推理运行器已退出活动依赖；固定数值函数保留，未用的旧GP类和配置删除，原件逐字节封包。

本次71项活动测试通过，最新保存记录38事件218完整候选重计价一致，真实浏览器核16臂366帧38预警218预览；迁移副本同样71项测试、配置检查与完整真实浏览器通过，见assets/history/migration_20261204_validation.json。旧历史49项Windows清单/21项缺失未修复，不能称旧全量通过。P15原始科学/冻结代码/模型和回放不改；当前源码是整理后的工程版本，不能冒充当时冻结源码。

模型/HF/.venv/浏览器/数据/开题等保留；精简迁移包不带基座和平台环境，带P15 adapter、优化器与完整当前证据。原服务器模型路径用UAV_MODEL_PATH适配，本地安装见[使用](RUNNING.md)。旧文件恢复见[冷证据](../assets/history/README.md)。无.git，不提交/推送。
=======
# 交接 · 2026-11-26

先读本页与[方法](method.md)，约束见[AGENTS](../AGENTS.md)。本轮只压缩文档、清目录，未改算法、试飞或调用实验模型。旧稿已[压缩归档](../outputs/research_archive/handoff_compaction_20261126.zip)，按需查看，不沿用其中“下一步”。

## 当前结论

主线是 **LLM 调用现有分岔修复工具并调度搜索**；完整余程优化、等效源预测尚未接入飞行。RP3 已关闭，三个预抽随机场六臂均合法到达，平均代价上升，未证明稳定 LLM 增量。

| [同期回放](../outputs/passive_repair_RP3_20261126/index.html) | N T+Q | LLM T+Q | LLM−N |
|---|---:|---:|---:|
| 单侧建筑 | 35.17 | 33.62 | −1.55 |
| 横跨单楼 | 43.84 | 18.39 | −25.45 |
| 错列双楼 | 21.54 | 74.79 | +53.25 |

平均差 **+8.75**。详情只看[本批诊断](../outputs/passive_repair_RP3_20261126/findings.md)与[审计](../outputs/passive_repair_RP3_20261126/audit.json)。第三场暴露两个问题：

- t=3 相同观测下，N 扫描16个引导点找到南侧大绕行；LLM 只试三个较小偏移，遗漏更有利报价。主要是搜索覆盖问题。
- t=13 前视重新越线却被 `persistent` 抑制复核；只缓解一个点，未完成两点重新布防。主要 Q 已在3–12秒累积，不能把全部损失归于此。

## 接下来按顺序做

1. **P1：静止修预警状态。** 覆盖短暂缓解后重新越线、持续高风险不重复复核、未知支持；从 `passive_repair_alert.py` 和 `test_passive_repair_feedback.py` 开始。双方共用，收益不计为LLM增量。
2. **P2：搜索覆盖与对照。** 保留完整 N，双方共享公开走廊建议、参数域和资源；增加读取同样反馈的数值自适应调度，再比较LLM的细化、换方向和停止。不要先认定单引导点不够用。
3. **P3：新合同后再试飞。** 用全新随机场，冻结公开输入、强N、版本、总资源和停止条件；全场保留并交付同期双图，按合法到达与全程T+Q评价。当前批次不补跑。

并行备选见[方法](method.md)：先校核积分再做完整余程优化；等效源先验证未来预测，再接规划。LLM改算子源码仍后置。

## 接手入口

- 工具：`src/uav_em/passive_repair_tools.py`；生成域：`passive_repair_geometry.py`；完整N：`passive_repair_tool_policy.py`。
- 执行/回放：`passive_repair_flight.py`、`passive_repair_pair.py`、`passive_repair_replay.py`；RP3入口复用RP2同步接力驱动，均在同一源码目录。
- [LLM实际配置](method.md#llm配置) · [RP3合同](passive_repair_RP3_contract.md) · [冻结清单](../outputs/passive_repair_RP3_20261126/manifest.json) · [全部回放](../outputs/index.html)。
- 最新全量 **918 passed**，见[原日志](../outputs/passive_repair_RP3_20261126/postflight_tests.log)。维护检查保留 **21个历史缺失**，不能改成全绿；命令见[README](../README.md)。

RP1–RP3、EP1、MC1及更早批次均已关闭。RP2曾因接收器误拒 `final_answer` 停飞，修正后另立RP3；[停飞原件](../outputs/passive_repair_RP2_20261126/RP2-01/flight/replay.html)保留。EP1无模型通道，MC1因旧网关额度不足零有效回答；恢复旧网关、旧校准及RC1传输验收均不是当前门槛。不要读封存场或配置隐藏 `fields`，不自动提交/推送。
>>>>>>> ed87dfe48c55a759aeaa10ca66c248bd5f2904bc
