# 冷证据，不是活动代码

当前只展开P15：outputs/rl4b_balanced_002及其_review。旧页中的“当前/下一步”失效，不默认恢复。

| 包 | 内容 | SHA256 |
|---|---|---|
| pre_cleanup_20261203.tar.xz | 更早源码/文档/测试/P10/P11，959文件 | 5481f96d20c65843e285f9fdf20e4ea47b1c5a04024a184a74965f976e6c904d |
| mainline_cleanup_20261204.tar.xz | 本次整理前代码/文档/测试/配置/P12–P14含失败与P14模型/优化器，349文件 | 912d2ef11ab85778336c00d03f7c48c8cbcc3125eb61cd084227c0fa6dd6b829 |

每个包创建后均逐文件读回核SHA和长度，才移除展开原件。对应index.json是包内逻辑路径清单；closed_runs.json保留P12–P15登记seeds与关闭状态。迁移精简包只带本页、清单和基线摘要，不带这两个大历史包；完整冷证据在原服务器保留。

需要恢复时先算包SHA256，再新建空目录并解压到其中，不能覆盖当前项目。例如：

```bash
sha256sum assets/history/mainline_cleanup_20261204.tar.xz
mkdir temp/history_restore
tar -xJf assets/history/mainline_cleanup_20261204.tar.xz -C temp/history_restore
```

所有旧预算关闭，不因为恢复文件就允许续跑。最新P15原请求/回执/训练飞行/冻结代码在其raw_evidence.tar.xz，archive_index.json记包SHA与每个逻辑路径SHA；同样先核SHA、解新空目录。
