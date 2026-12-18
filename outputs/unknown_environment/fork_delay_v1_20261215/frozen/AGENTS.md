# 项目交接规则

唯一活动研究线为 GP 预警 → 动态等效源 → 制动可行的逐点分岔。启动先读 docs/AGENT_HANDOFF.md、docs/method.md、docs/RUNNING.md。保留 docs/contours.md、docs/fork_course.md 所述实验条件与信息边界。新用户指令优先。合并前的资产保护及禁用场规则见 assets/history/merged_navigation_20261210/AGENTS_before_merge.md。701/709 和 1601/1607/1609/1613/1619/1621 继续封存，不读取或生成研究。

- 根 run.py 为唯一应用入口，.venv/bin/python 和 requirements.txt 为运行环境。无 git，不提交或推送。活动测试全部运行，不以 skip 掩盖失败。
- 不以改善成绩为由重选场、随机种子、端点、源参数、阈值或停止判据。原始实验记录、失败、模型回执、冻结输入和 assets/history 不覆盖。新试验写新目录。恢复只能到空目录。旧训练与城市分线已按用户指令退役。
- 用户要求 GIF 只画双图，无标题、文字、侧栏，文件名说明方法。后续每组飞行保留回放。禁止将真值、未来及事后信息提供给决策算法。
- 独立科学 actor 仅在需要且获授权时以 fork_turns=none 创建，禁工具、文件、网络及其他 agent，仅见公开白名单包。LLM 仅提议，数值核验完整路线与约束。保留原答、非法和超时、搜索开销、身份时延与隔离局限。计算暂停仿真，飞行时间与墙钟分列。未知模型、费用或 token 数留空。维护 agent 可按任务读取代码和工具。
