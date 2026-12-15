# 项目维护：仅两条线，环境冻结

## 当前用户要求（2026-12-10）

用户已继续授权城市线近期多帧地图实验及请求时延测量。按 docs/tracks/known_city/recent_maps_contract.md 提供历史帧，在线仅用观测和因果预测；首轮飞前一次独立科学 actor 调用，与周期/事件 A*、同算子规则选择器配对。环境及原结果冻结，生成输出到新的 outputs/known_city 子目录。下述目录整理限制描述此前整理回合，新实验按本段及最新用户授权执行。

只保留两条活动研究线：**未知电磁环境路径规划**、**已知城市动态环境路径规划优化**。本轮为目录整理、压缩、解释与新agent交接，不修改环境/算法，不重飞/训练/科研模型调用。入口docs/AGENT_HANDOFF.md→docs/method.md；执行只看docs/RUNNING.md。

## 环境与信息边界

- 未知线环境见docs/tracks/unknown_environment/environment_contract.md；原v5 private_scenario、mission与RadioWorld不改。actor只有因果点测/已知建筑，真场/源/未来/别组轨迹/事后标签不进决策。保留30m/1Hz/125m/90s、严格m>0首次失联、功率线性合成。unknown不能补0/历史低值；共同冻结GP窗计价边界不变。
- 城市线唯一活动环境规则docs/city_environment_contract.md及city_moving_source_trial.md。既定城市/端点/原Gaussian冻结，已授权v2动态与一个1m/s移动源保留；源飞前冻结，不追随实时UAV，不按方法胜负改场。基础t0与既定基场一致；新总t0因授权加源不同，不冒称全图复现。建筑/相机/完整底图全帧固定。
- 两线环境生成、源参数和费用不可互相迁移。目录整理只移动/复制相同字节；冻结SHA在assets/history/two_tracks_handoff_20261210/environment_frozen.json与environment_verified.json。后续更改须用户明确授权与独立合同，不自行放大风险/换seed/加机制。

## 科学真实状态

- 未知线持久测绘记忆、动态预测、反复折返仍未解决；用户否定斜纹显示为记忆修复。日志85点未删不证明规划记忆有效。原v5固定站址功率变化不证明源跟随；开发场到达不证明LLM优势。
- 城市线最新6航次为同strong核once/periodic/event传统方法，LLM0。事件搜索4/4 vs周期16/13，费用一例+0.162%另一例相同，飞行步数151/121不变。搜索调用/节点扩展/飞行步数分别记录，151扩展不等于151次重规划。
- LLM后续是飞前一次组合已有算子、飞中最多一次修订。city_operator_policy.py仅人工验证原型，尚未接入真实LLM闭环/未证收益；不自动进化/训练。准确未来已知时状态推进不是未知变化揭示，信息模式须全组一致、先冻合同。未来actor不默认Qwen1.7B。
- LLM仅提议，数值核完整验算；传统对照同信息/同算子/同预算，保留全部失败/非法原答/搜索开销，不静默回退伪称成功。失败前缀与成功完整费用分开。计算时仿真暂停，墙钟另报，不称真实推理时延安全。
- 科学actor fork_turns=none、白名单公开packet、指令禁工具并记录隔离局限/身份/时延，精确模型/token/费用未知留空。项目交接agent可读文件/用工具，两者角色不同。

## 目录、资产与验证

根run.py唯一应用入口，活动共享包src/uav_em，.venv/bin/python，requirements.txt唯一依赖，无.git，不提交/推送。独立勘测/SNARM/多机/多任务退出活动CLI，其原代码/测试/文档保留本轮inactive_materials与before_cleanup.tar.gz；共同依赖中的cooperative等命名不代表活动第三线。

outputs仅两线目录unknown_environment、known_city，current是指针，qwen17_local_progress是原压缩模型资产，旧三个run_id符号链接只为基场兼容。原结果全部先压缩逐文件SHA/长度核验后收起；恢复只能到新空目录，不覆盖。包/清单见本轮README/HANDOFF_BUNDLE。

模型、adapter、优化器、datasets、原失败、开题/原DOCX、.venv、temp/HF/浏览器、已有assets/history均保留。701/709和1601/1607/1609/1613/1619/1621继续封存，不开展读取/生成研究。历史Windows fixture缺失未修，不称历史全量通过。活动测试全跑，不skip遮失败；退役测试明确归档，不能混淆活动与旧套件数量。

新agent启动先只读核对交接/包与两线入口、简短报告接收状态，等待用户下一条指令；不要在交接启动自动抽场、重飞、训练、进化或扩大第三线。开题从零拟开展，不把预研回放/训练当正式已有成果。

## 文档表述（用户最新要求）

活动交接文档按已完成工作、真实结果、未解决问题及固定环境组织，不体现两线分别采用哪些论文的方法，不给下一agent预设文献/算法路线。历史文献来源保留归档供追溯；不能把未接通闭环或未验证收益改写为已完成。
