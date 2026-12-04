# UAV主线：4B学习源优化、提点与选路

[最新回放](outputs/rl4b_balanced_002_review/combined.html) · [新增到达002](outputs/rl4b_balanced_002_review/positive_case.html) · [结果](outputs/rl4b_balanced_002_review/README.md)

GP预警→LLM源初始化/进化→自适应world→LLM提点→优化RRT*→LLM选路→执行。底层算子冻结，下一步扩展自由坐标提点与选路RL；当前是有限语义动作，选路已经参与训练。

先读[交接](docs/AGENT_HANDOFF.md)、[方法](docs/method.md)，安装/迁移/执行只看[使用](docs/RUNNING.md)。唯一入口：

```bash
python run.py doctor
python run.py check
python run.py learn-init my_rl_run --seed-base 2026122001
python run.py check-config configs/my_rl_run.json
python run.py learn configs/my_rl_run.json
```

训练需先准备固定revision的官方Qwen3-4B并设置UAV_MODEL_PATH。Linux/WSL2＋CUDA训练；静态HTML无需环境即可查看。迁移包带当前adapter/优化器/证据，基座和平台环境另装，不带旧大历史包。

P15真实6更新28回合，四场开发到达1/4→2/4，共同成功J+11.397%；有限增益，尚未同时优化代价。所有失败保留，旧预算P0–P15关闭。本轮仅代码/目录精简、文档与迁移验证，不启动新科学。
