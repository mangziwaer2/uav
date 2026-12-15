# 动态电磁环境下单无人机重规划

**GP 预警 → 等效源估计 → 制动约束分岔**。只使用飞行中收到的本机点测，优化飞行时间和归一化干扰积分之和。当前最可靠的方案为数值融合全候选。LLM 提议的额外收益尚待验证。

- [交接说明](docs/AGENT_HANDOFF.md) · [三个方法贡献与文献](docs/method.md) · [运行命令](docs/RUNNING.md)
- [GP 推导及消融](docs/gp_warning_report.md) · [等效源计算及换道实例](docs/contour_walkthrough.md)

## 精简包快速开始

解压到空目录，在包含 `run.py` 的 `uav` 目录中打开终端。建议使用 Python 3.10，首次安装依赖需要联网。数值实验只需 CPU。

**Windows PowerShell**

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:OPENBLAS_NUM_THREADS = "1"
.\.venv\Scripts\python.exe run.py check
```

**macOS 和 Linux**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1
.venv/bin/python run.py check
```

## 运行六场数值实验并生成回放

保留 `outputs/unknown_environment/fork_course_v1_20261214` 中的原始输入和登记文件。按顺序执行以下命令。Windows 上将 `.venv/bin/python` 换成 `.\.venv\Scripts\python.exe`。

```bash
.venv/bin/python run.py contours local_01 --stage prepare
.venv/bin/python run.py contours local_01 --stage numeric
.venv/bin/python run.py contours local_01 --stage render
```

新结果和 GIF 位于 `outputs/unknown_environment/local_01/`。再次做实验时，三条命令统一换用一个新目录名。

为减小体积，包内省略了历史航迹、回放、模型和归档。原文档中的历史结果链接仅在完整项目中可用。`gp-review`、`contour-review`、`previous` 和完整 `audit` 需要相应历史文件。`guided` 另需独立模型答复，详见 [运行说明](docs/RUNNING.md)。
