# 主线运行说明

根目录使用 .venv/bin/python 和 requirements.txt。建议设置 OPENBLAS_NUM_THREADS=1。单机 CPU 即可完成数值组和重绘。GP 报告图需要本机有中文字体。新结果写入 outputs/unknown_environment，每次使用未占用的目录名，后续阶段复用同名。现成的 [57 份无字双图](../outputs/unknown_environment/replays/README.md) 和 [GP 复算](../outputs/unknown_environment/gp_review_v2_20261214/review.json) 无需重新执行。

## 测试与只读复算

```bash
.venv/bin/python run.py --help
OPENBLAS_NUM_THREADS=1 .venv/bin/python run.py check
OPENBLAS_NUM_THREADS=1 .venv/bin/python run.py gp-review gp_check_new
OPENBLAS_NUM_THREADS=1 .venv/bin/python run.py contour-review contours_v2_20261214 replay_new --stage render
OPENBLAS_NUM_THREADS=1 .venv/bin/python run.py contour-review contours_v2_20261214 replay_new --stage memory
OPENBLAS_NUM_THREADS=1 .venv/bin/python run.py contour-review contours_v2_20261214 replay_new --stage compare
```

gp-review 对固定航线计算 GP 和位置先验对照。contour-review 依次生成双图、历史诊断及圆形对照。依赖原归档输入和核心估计器指纹。复算旧结果时保留原冻结实现，不要重写指纹。

## 固定时延对照

现有 [18 份回放](../outputs/unknown_environment/fork_delay_v1_20261215/README.md) 和 [实验说明](planning_delay.md)。复跑时用新的目录名，三组均使用全候选数值融合，无需模型。audit 会与 contours_v2_20261214 的六场 blend 轨迹核对，并从各次发出请求时的点测重算候选。

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python run.py delay delay_new --stage prepare
OPENBLAS_NUM_THREADS=1 .venv/bin/python run.py delay delay_new --stage numeric
OPENBLAS_NUM_THREADS=1 .venv/bin/python run.py delay delay_new --stage audit
OPENBLAS_NUM_THREADS=1 .venv/bin/python run.py delay delay_new --stage render
```

## 新航次

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python run.py contours trial_new --stage prepare
OPENBLAS_NUM_THREADS=1 .venv/bin/python run.py contours trial_new --stage numeric
OPENBLAS_NUM_THREADS=1 .venv/bin/python run.py contours trial_new --stage render
```

prepare 登记原场和当前代码。numeric 飞六场的三组数值方法。render 处理已有航次，不重复写已生成的图片。若需完整引导组，先运行 numeric，再执行 guided，全部完成后再 audit、render。历史对照按需使用 previous。

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python run.py contours trial_new --stage guided
OPENBLAS_NUM_THREADS=1 .venv/bin/python run.py contours trial_new --stage audit
```

guided 在 A_front、A_other 的首个请求处打印 AWAITING。由独立科学 actor 仅根据 requests/D001/public.json 和允许动作生成原答，写入该目录 raw.txt 后重新调用 guided。原答为 JSON，键为 shape、trend、reason 和 choice，前三项为非空字符串，choice 为 north 和 south 的有序排列。240 s 超时或非法保留记录。现有完整 audit 包括两次引导航次，纯数值试验不要伪造引导答复。归档复算无需模型调用。

[方法与文献](method.md) · [交接](AGENT_HANDOFF.md) · [原始场景](fork_course.md) · [计算实例](contour_walkthrough.md)
