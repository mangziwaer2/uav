# 双图回放

[读图与逐步计算](../../../docs/contour_walkthrough.md)

左图为真实总干扰，供事后检查。右图白线对应超过 −80 dBm 的估计概率 20%、50%、80%。彩色小点保留各次实测功率，金线为选中路线，紫色虚线为代表性备选。

A 原走北侧，B 原走南侧。front 表示主源靠近原通道，other 靠近对侧，quiet 表示两台源都较弱。表中数值是实际全程 T + I，单位为秒。

## 多形状等效源

| 方法 | A_front | A_other | A_quiet | B_front | B_other | B_quiet |
|---|---|---|---|---|---|---|
| GP 预警 · 仅用多形状等效源估算路线代价 | [52.33](A_front/source/等效源.gif) | [45.79](A_other/source/等效源.gif) | [34.57](A_quiet/source/等效源.gif) | [46.30](B_front/source/等效源.gif) | [78.78](B_other/source/等效源.gif) | [34.14](B_quiet/source/等效源.gif) |
| GP 与多形状等效源等权融合 · 每次点测后评估全部候选路线 | [52.33](A_front/blend/GP等效源融合.gif) | [45.79](A_other/blend/GP等效源融合.gif) | [34.57](A_quiet/blend/GP等效源融合.gif) | [46.30](B_front/blend/GP等效源融合.gif) | [44.13](B_other/blend/GP等效源融合.gif) | [34.14](B_quiet/blend/GP等效源融合.gif) |
| GP 与多形状等效源等权融合 · 三点估算优先通道 · 限量评估路线 | [133.05](A_front/budget/融合限额.gif) | [46.89](A_other/budget/融合限额.gif) | [34.57](A_quiet/budget/融合限额.gif) | [46.30](B_front/budget/融合限额.gif) | [44.13](B_other/budget/融合限额.gif) | [34.14](B_quiet/budget/融合限额.gif) |
| GP 与多形状等效源等权融合 · 首次预警由 LLM 建议优先通道 · 限量评估路线 | [133.05](A_front/guided/LLM限额.gif) | [46.89](A_other/guided/LLM限额.gif) | 未运行 | 未运行 | 未运行 | 未运行 |

## 历史对照

| 方法 | A_front | A_other | A_quiet | B_front | B_other | B_quiet |
|---|---|---|---|---|---|---|
| 固定初始航线 | [161.31](previous/A_front/fixed/固定航线.gif) | [46.99](previous/A_other/fixed/固定航线.gif) | [34.57](previous/A_quiet/fixed/固定航线.gif) | [177.66](previous/B_front/fixed/固定航线.gif) | [45.66](previous/B_other/fixed/固定航线.gif) | [34.11](previous/B_quiet/fixed/固定航线.gif) |
| GP 首次预警 · 优先切换至对侧通道 | [52.33](previous/A_front/divert/首警换道.gif) | [71.76](previous/A_other/divert/首警换道.gif) | [34.57](previous/A_quiet/divert/首警换道.gif) | [46.31](previous/B_front/divert/首警换道.gif) | [78.78](previous/B_other/divert/首警换道.gif) | [34.11](previous/B_quiet/divert/首警换道.gif) |
| GP 首次预警 · 单次重规划 | [161.31](previous/A_front/once/GP单次.gif) | [46.99](previous/A_other/once/GP单次.gif) | [34.57](previous/A_quiet/once/GP单次.gif) | [177.66](previous/B_front/once/GP单次.gif) | [45.66](previous/B_other/once/GP单次.gif) | [34.11](previous/B_quiet/once/GP单次.gif) |
| GP 预警 · 仅用 GP 逐点展开 | [131.87](previous/A_front/rolling/GP逐点.gif) | [46.89](previous/A_other/rolling/GP逐点.gif) | [34.46](previous/A_quiet/rolling/GP逐点.gif) | [149.65](previous/B_front/rolling/GP逐点.gif) | [45.66](previous/B_other/rolling/GP逐点.gif) | [34.10](previous/B_quiet/rolling/GP逐点.gif) |
| GP 预警 · GP 与圆形等效源融合 · 逐点展开 | [52.33](previous/A_front/radial/GP圆形等效源.gif) | [45.79](previous/A_other/radial/GP圆形等效源.gif) | [34.57](previous/A_quiet/radial/GP圆形等效源.gif) | [46.30](previous/B_front/radial/GP圆形等效源.gif) | [44.13](previous/B_other/radial/GP圆形等效源.gif) | [34.14](previous/B_quiet/radial/GP圆形等效源.gif) |
| GP 预警 · 数值先验蒙特卡洛树搜索 | [131.87](previous/A_front/tree/数值树搜索.gif) | [46.89](previous/A_other/tree/数值树搜索.gif) | [35.81](previous/A_quiet/tree/数值树搜索.gif) | [149.65](previous/B_front/tree/数值树搜索.gif) | [47.02](previous/B_other/tree/数值树搜索.gif) | [35.29](previous/B_quiet/tree/数值树搜索.gif) |
| GP 预警 · LLM 引导蒙特卡洛树搜索 | [131.87](previous/A_front/guided/LLM树搜索.gif) | 未运行 | 未运行 | 未运行 | 未运行 | 未运行 |
