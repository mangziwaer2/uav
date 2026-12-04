# P4-T 只读训练证据审计

## 修正网络训练

三组120epochs已落盘，总更新 9720；选LR=0.0003、epoch=112，identity_selected=False。

初始开发目标 0.709641 → 选定目标 0.517206。开发集221个world中接受修正 120 个。

原失败开销在内总墙钟 1445.399s；三trial实际累计 1281.490s；峰值CUDA分配 108191232 bytes。

只将cuda改为显式cuda:0的工程补充保留了原失败、总5400s锚点和LR1原1800s锚点。科学源码/损失/数据/超参未改。宿主会话最终exit143原因不明，但3×120epoch、checkpoint、selected/closed及manifest均已保存核验，未重跑。

以下为history-only门控后的开发集冻结后缀指标，不能据此宣称新闭环效果；new_point_rmse_db与覆盖指标为空。

|指标|identity|corrected|
|---|---:|---:|
|candidate_I_mse|998707.830892|775149.012819|
|candidate_log_mse|3.967085|2.489563|
|group_max_I_mse|2126423.518428|1592234.777752|
|group_log_mse|3.301570|2.169430|
|group_relative_regret|0.300142|0.250472|
|rank_agreement|0.653979|0.643599|
|history_mse|5.082163|5.714531|
|selected_suffix_J_sum|14458.801973|14042.166552|

