# 使用与本地迁移

根run.py是唯一入口；只有src/uav_em活动。先直接打开[最新回放](../outputs/rl4b_balanced_002_review/combined.html)或[新增到达002](../outputs/rl4b_balanced_002_review/positive_case.html)，无需Python、模型或联网。也可启动本地页面服务：

```bash
python run.py serve --port 8000
```

浏览器打开http://127.0.0.1:8000/index.html。页面保留原CSS/800×600、真场左/因果GP右、独立world、全部预警/预览/倒退；可切RL前后与强数值参考。

## 安装与验证

迁移ZIP包含当前代码/测试/配置模板、4份简明文档、P15全部当前证据/回放、final adapter/最新优化器，以及开题和根DOCX保留资产。**不包含Qwen基座、HF缓存、虚拟环境、浏览器二进制、旧实验大历史包。** 它们保留在原服务器，不能随手删除；完整旧证据可按assets/history/README.md另取。原始科学记录保留服务器绝对路径作溯源，运行代码用新路径解析，不追改原证据。

建议Python3.10或3.11；训练使用Linux或Windows的WSL2＋NVIDIA CUDA。原生Windows可读回放、配置和导入代码；训练监督使用Linux进程信号/文件锁，不能声称已验证原生Windows训练。安装时先按显卡配置合适的PyTorch，再装唯一依赖文件requirements.txt。例如已验证服务器为Python3.10.22、torch2.7.0+cu128、transformers4.54.1、peft0.21.3；RTX5090，P15实际峰值约14GiB，登记上限28GiB，不保证其他设备等同表现。

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m playwright install chromium
python run.py doctor
python run.py check
python run.py verify-bundle
```

Linux若缺Chromium系统库，可用`python -m playwright install --with-deps chromium`。原生Windows激活命令为`.venv\Scripts\activate`，回放直接HTML打开即可。本服务器继续使用`.venv/bin/python`，不重建或删除既有环境。doctor只看依赖和模型路径，不加载模型、不启动实验；check运行所有活动测试；verify-bundle逐项核迁移包清单中的SHA/长度，不启动模型。

## 准备官方基座

当前官方模型Qwen/Qwen3-4B，固定revision：

`1cfa9a7208912126459214e8b04321603b3df60c`

可从原服务器另复制完整官方snapshot，或自行从Hugging Face下载该revision。模型目录必须包含config.json、tokenizer文件和3个safetensors分片。原服务器HF目录的分片是指向/root/autodl-tmp/Qwen3-4B的符号链接，复制时必须跟随链接复制真实文件，不能只拷链接。自动训练不会下载模型。

```bash
export UAV_MODEL_PATH=/absolute/path/to/Qwen3-4B
python run.py doctor
```

PowerShell设置方式为`$env:UAV_MODEL_PATH="D:\models\Qwen3-4B"`。代码先用UAV_MODEL_PATH，其次尝试原记录cache，再找本地HF缓存；每次新科学启动仍逐SHA核官方资产，搬路径不改变权重身份。元数据中的原绝对路径是溯源，不需要手改它。

## 开始一轮独立训练

配置模板[configs/example.json](../configs/example.json)只展示现有有限动作RL。名字与seed都换成新的值：

```bash
python run.py learn-init my_rl_run --seed-base 2026122001
python run.py check-config configs/my_rl_run.json
python run.py learn configs/my_rl_run.json
```

learn-init同时生成JSON和同名.contract.md；按研究目的检查/修改模型身份、训练/开发seed、链路、公开allowlist与资源后再执行。check-config只读、不加载模型。learn依次冻结源码/测试/合同、验收固定新场、运行强数值GP/world与未训练4B、4回合分组RL、保存/重载adapter、训练后配对、关闭worker、生成回放/浏览器审计并封包。已有名字拒绝覆盖，不按胜负重抽。`--mode gate`只比较未训练自由JSON/有限菜单，不更新参数。

现有默认：每组4回合；课程容易−6/中等−3/原难度0dB循环；16384上下文，initial输出4096、其余1536。总墙钟、worker墙钟（含CPU/资产加载）、显存、传感/真场receiver/源评价/数据资源、请求/事件/单飞上限都在JSON。无总调用/token上限。train_window_s为新组准入窗口，已准入整组可在窗口后完成，整体资源仍受监督，预留训练后评估。

P0–P15全部关闭；登记旧seeds见assets/history/closed_runs.json，不沿用作新泛化场。用户下一步是自由坐标提点与更好选路，目前有限菜单实现不能直接称已经支持；下一agent先按交接改动作编码/概率记录/阶段信用并立新合同，再开始新科学。本次整理没有启动这些实验。

## 输出和继续开发

只展开最新科学目录`outputs/rl4b_balanced_002/`与同名_review。`worker_finished.json`记录真实更新数，`training_trace.jsonl`是组回报/优势/梯度，`episode_summary.jsonl`含全部飞行结果。`adapters/final`可用标准PEFT加载，`adapters/latest`含最新优化器/RNG；本项目入口当前从官方基座开始，不能用旧run_id直接续训练。若下一轮接P15 adapter，须明确接入其SHA/优化器、模型新动作兼容，并新立合同。

只读重展示保存记录：

```bash
python run.py render outputs/rl4b_balanced_002 --out temp/replay_audit
python run.py audit-replay outputs/rl4b_balanced_002 --out temp/replay_audit
python run.py replay
```

不重新飞行、调用模型或查询真场；不要覆盖封包后的原回放/公开JSONL。最新原请求/回执/阶段证据/训练飞行/冻结代码在raw_evidence.tar.xz；先核archive_index.json中的包SHA，再解到新建空目录，不覆盖活动树。
