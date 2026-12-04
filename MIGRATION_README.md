# 下载包说明

解压uav_mainline_20261204.zip后进入uav-mainline目录。先打开README.md，接手研究先读docs/AGENT_HANDOFF.md和docs/method.md；本地安装/模型路径/训练/回放看docs/RUNNING.md。

可直接打开outputs/index.html或最新回放，无需模型。带P15全部当前科学证据/失败、final LoRA、latest优化器/RNG，代码/测试/配置模板、用户四个原页面、模型身份清单，以及开题/原DOCX保留资产。

不带Qwen基座、HF缓存、.venv、浏览器二进制、旧科学大历史包。训练需自己准备固定revision的Qwen3-4B、Linux/WSL2+CUDA与依赖，设置UAV_MODEL_PATH；服务器HF分片是符号链接，另复制模型时必须复制真实文件。当前训练入口是fresh基座，接现有adapter继续需下一agent明确接入，不续旧P15预算。

包内MIGRATION_MANIFEST.json列每个交付文件的SHA256/长度；安装依赖后用python run.py verify-bundle逐项核验。包外同名.zip.sha256校验下载本身。原科学记录中的服务器绝对路径仅为溯源，不代表本地必须复制旧目录结构。

只保留当前主线展开目录，P12–P14/旧代码/旧文档全部原字节核验压包冷存在原服务器；assets/history含清单/基线摘要和恢复说明。此精简包可继续当前开发，但不是包含一切旧实验和运行环境的服务器镜像。

用户最新方向：让RL扩展到真正坐标提点和更好的最终选路。当前有限菜单已有nodes/select训练；自由连续坐标和阶段信用改进留给下一个agent，在新合同/新场中运行。

交付前已在迁移副本运行71项活动测试、配置验证及16臂完整Chromium审计，未调用模型或重飞；迁移清单和下载包另做逐项字节校验。
