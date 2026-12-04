# 当前主线代码索引

先读[交接](../../docs/AGENT_HANDOFF.md)与[方法](../../docs/method.md)，执行看[使用](../../docs/RUNNING.md)，唯一入口run.py。

| 文件 | 用途 |
|---|---|
| cli / learning_service / learning | 配置/检查、独立冻结、自有worker资源、4回合分组训练/配对 |
| rl_policy / action_interface | 真实4B/LoRA/动作概率，有限JSON菜单；下一步自由坐标编码改这里 |
| planner / source_control / decision / node_protocol | 五阶段调用、源编辑反馈、提点与最终选路校验/真实采用 |
| experiment / scenarios / outcome / link / power | 因果执行、私有仿真、SINR/奖励、相对单位 |
| source_kernel / source_search | 固定椭圆DE与自适应四叉树 |
| branch_operator / corridors / corridor_protocol / branch_graph / fan / rrt | 固定分岔、完整通道、普通/优化RRT* |
| gp / point_gp / gp_pricing / warning / world_planner | 固定GP、共同计价窗、事件和完整world计价 |
| mission / config / environment / buildings / path_metrics | 固定任务约束/几何/轨迹指标 |
| replay / replay_layout / replay.js / browser | 保存记录只读展示、原样式、真实浏览器核验 |
| io / delivery | 文件/校验/ledger锁、证据封存 |

当前不保留旧HTTP推理服务和独立旧协议入口。GP数值只保留当前固定先验使用的核/点选择，不启用旧常均值预测器。历史原件在assets/history冷包，不能从中恢复旧“下一步”覆盖当前研究。
