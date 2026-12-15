<<<<<<< HEAD
# UAV主线：4B学习源优化、提点与选路

[最新回放](outputs/rl4b_balanced_002_review/combined.html) · [新增到达002](outputs/rl4b_balanced_002_review/positive_case.html) · [结果](outputs/rl4b_balanced_002_review/README.md)

GP预警→LLM源初始化/进化→自适应world→LLM提点→优化RRT*→LLM选路→执行。底层算子冻结，下一步扩展自由坐标提点与选路RL；当前是有限语义动作，选路已经参与训练。

先读[交接](docs/AGENT_HANDOFF.md)、[方法](docs/method.md)，安装/迁移/执行只看[使用](docs/RUNNING.md)。唯一入口：
=======
# LLM辅助UAV路径重规划

目标：在局部带噪功率点测下，让LLM调用共同数值算子，检验相对强数值方法的实际全程T+Q增量。RP3六臂均合法到达，但平均代价上升8.75，尚无稳定优势。

- 接手只读[交接](docs/AGENT_HANDOFF.md)、[方法](docs/method.md)，约束见[AGENTS](AGENTS.md)。
- [最新三场回放](outputs/passive_repair_RP3_20261126/index.html) · [全部结果](outputs/index.html)。
- `src/uav_em/`：活动算法；`tests/`：回归/合成验收；`tools/`：维护；`docs/`：两页入口与冻结合同。
- `outputs/`：试飞证据；`outputs/development/`：静止夹具；`outputs/research_archive/`：默认不读的历史归档。
- `models/`、`datasets/`、`记录表/`、`docs/submissions/`、`temp/`：保留资产。

检查不调用模型或启动科学实验：
>>>>>>> ed87dfe48c55a759aeaa10ca66c248bd5f2904bc

```bash
python run.py doctor
python run.py check
python run.py learn-init my_rl_run --seed-base 2026122001
python run.py check-config configs/my_rl_run.json
python run.py learn configs/my_rl_run.json
```

<<<<<<< HEAD
训练需先准备固定revision的官方Qwen3-4B并设置UAV_MODEL_PATH。Linux/WSL2＋CUDA训练；静态HTML无需环境即可查看。迁移包带当前adapter/优化器/证据，基座和平台环境另装，不带旧大历史包。

P15真实6更新28回合，四场开发到达1/4→2/4，共同成功J+11.397%；有限增益，尚未同时优化代价。所有失败保留，旧预算P0–P15关闭。本轮仅代码/目录精简、文档与迁移验证，不启动新科学。
=======
各历史批次均已关闭，不补跑。检查器保留21个历史缺失，分别报告当前问题。旧稿合并为[一个ZIP](outputs/research_archive/handoff_compaction_20261126.zip)，不影响冻结合同与试飞原件。
>>>>>>> ed87dfe48c55a759aeaa10ca66c248bd5f2904bc
