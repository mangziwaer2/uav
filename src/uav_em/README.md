# 单线模块

- cli.py 只开放主线航次、重绘、诊断与测试。
- point_belief.py 负责八分量时空 GP。contour_bank.py 负责等效场。fork_planner.py 负责完整候选。contour_trial.py 连接数值计价与首警提议。
- fork_trial.py 管理执行与审计。fork_course.py 定义两种布局。radio_world.py 仅供测量和事后评价。
- contour_replay.py 输出无字双图。contour_review.py、contour_memory.py 和 gp_review.py 做归档复算。
- 其余模块含共享运动学、数值工具及原对照方法依赖。历史方法不单独开放 CLI。
