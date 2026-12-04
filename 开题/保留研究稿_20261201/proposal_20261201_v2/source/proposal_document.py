"""Fill a preserved graduate proposal template with a research draft.

Document engineering only: no simulator, model, sensing or training is invoked.
The source template and its approval table are never modified.
"""

from copy import deepcopy
from hashlib import sha256
import argparse
import html
import json
from pathlib import Path
import re
import zipfile
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = ROOT / "专业学位研究生学位论文开题报告表-2023版_251616281358.docx"
OUTPUT = ROOT / "outputs/proposal_20261201_v2"
TITLE = "复杂电磁环境下大语言模型辅助的无人机动态路径规划方法研究"
TEMPLATE_SHA256 = "c73d5c033fe94aa970fbd07e96520622a9a2764e4f6e44b34c7e15c24b675664"
W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
NS = {"w": W}


RESEARCH = [
    ("一、研究目标", "heading"),
    ("面向建筑遮挡、局部热点和时变干扰并存的低空任务，研究仅依赖当前位置带噪总功率点测及已知2.5D建筑的动态路径规划。以组合优化为核心，耦合等效场假设、分岔拓扑与连续路点；由GP预警触发，LLM参与等效源及分岔，数值核负责完整计价与硬约束。以实际完整任务质量和搜索代价检验增量，不向决策输入隐藏源、未来读数或事后真场。", "body"),
    ("二、主要研究内容", "heading"),
    ("1. 因果电磁认知与事件触发。由原始点测构建GP预测及支持信息，结合旧版新点残差、已观测风险及未飞路线预测形成预警，采用滞回或新增信息判据控制重复触发。采样可以等间隔进行，重规划只能由GP预警事件触发，禁止固定时刻或固定间隔重规划。", "body"),
    ("2. 紧凑表示与等效源优化。压缩编码历史、建筑、资源、互斥等效场及已发生验证，保留单位、边界和未知区域。等效源近似任务相关功率分布，不要求恢复真实发射机；LLM以结构化接口选择搜索算子或给出有界更新方向，接受共享优化器的历史拟合与复杂度评价。", "body"),
    ("3. 本地8B辅助采集与等效场修正。数值策略与冻结8B策略分别产生分岔、不同历史和剩余预算的闭环样本；训练相对时间、当前中心锚定且保持峰数的轻量修正器。监督同时考虑历史一致性、路线积分与排序，标签与公开前向输入隔离，LLM不提供真值标签。", "body"),
    ("4. 分岔与完整路线组合优化。LLM提出可追溯锚点和连接意图，公共连接器生成未飞后缀；各world按完整路线和到达时钟分别积分后比较稳健目标。建筑、原始全程长度、能量及完整到达由共同核检查。数值臂为纯数值算法，LLM臂在每个应处理预警中参与等效源及分岔；失败不得静默降级后仍记作完整LLM方法。", "body"),
    ("三、拟解决的关键问题", "heading"),
    ("（1）如何用多假设保留稀疏点测的不确定性；（2）如何证明LLM源算子及分岔的有限预算增量；（3）如何在不规则场失配下保持历史解释并改善路线排序；（4）如何携带前缀时钟、已飞资源和暴露进行完整计价；（5）如何评价输入压缩、事件触发和计算代价的权衡。", "body"),
]


BASIS = [
    ("一、选题依据与研究意义", "heading"),
    ("低空无人机在巡检、应急保障和环境监测等任务中，需要同时满足空间通行、航程和能量约束。城市建筑、无线设备活动及传播遮挡使电磁功率分布呈现空间不规则性与时间变化；仅沿几何最短路径飞行，可能造成持续高干扰暴露。实际任务往往难以预先获得完整且始终准确的电磁地图，无人机只能在自身位置获取带噪读数。因此，如何在局部观测条件下及时修正环境认知并选择未飞路线，是具有工程价值的动态组合优化问题。", "body"),
    ("本课题将等效场假设、源搜索算子、分岔与连接意图的选择视为离散决策，将路点坐标及等效场参数视为连续变量，研究有限资源下的协同优化。LLM提供搜索策略，公共数值核执行连续拟合与完整路线评价。目标是提高任务的时间—干扰综合表现，而非单独重建地图或识别发射机。系统仅使用因果点测、已知建筑和飞行状态；真场只用于隔离监督及事后评价。总功率不等于SINR，低干扰不直接保证通信质量；几何及资源合法性与电磁风险需分别报告。", "body"),
    ("二、国内外研究现状与发展态势", "heading"),
    ("经典A*通过启发式组织离散图搜索，RRT*等采样方法适用于连续空间运动规划[1-2]。差分进化能够在不依赖梯度的条件下处理连续参数优化[3]。这些方法为可行性检查和数值搜索提供了基础，但动态场景中的模型误差、组合空间规模和评价开销仍会限制有限预算下的求解效果。学习辅助组合优化研究强调在问题分布中学习构造、改进或选择启发式，同时保留可核验的优化结构[5]，为引入LLM决策提供了方法背景。", "body"),
    ("无线电地图规划利用位置相关信道或SINR分布优化无人机路径。Zhang等以三维无线电地图建立图搜索问题，并通过栅格量化研究性能与计算复杂度的折中[6]。Zeng等提出同时导航与无线电建图框架，将沿途测量用于环境预测和深度强化学习[7]。这类研究说明环境认知与路径决策应闭环耦合，但已知全图、连接概率或特定训练分布等条件，与仅有当前位置总功率点测的设置存在差异，不能直接沿用其信息条件或指标结论。", "body"),
    ("GP能够结合观测和先验给出局部预测及不确定性表达[4]，适合组织稀疏点测。然而，核函数、传播机理和场时变性失配时，预测方差不天然等于校准后的真实风险。缺少支持的区域应显式保留为未知，不能通过最近读数延续或模型均值填补后视为低风险。对动态规划而言，应先冻结旧版预测，再由随后自然获得的新点验证，最后更新模型，以免重复历史拟合成绩被误当成泛化能力。", "body"),
    ("大语言模型的上下文学习能力为结构化决策提供了新工具[8]。OPRO利用候选解及其评价反馈迭代产生新解[9]；LLM-A*将模型生成的中间目标与数值搜索结合[10]，说明高层引导与低层求解可以分工。Pei等的无线电地图路径规划研究进一步采用射线追踪和四叉树表示，把地图转化为LLM可理解的提示，再结合图搜索[11]。已有摘要支持上述方法脉络，但不足以据此推断其对本课题稀疏未知场的性能保证。", "body"),
    ("现有工作为本课题提供了三点启示：LLM应通过受约束接口提出可评价的搜索动作；地图压缩需要保留任务相关信息和未知区域；学习预测应接受真实闭环任务检验。当前仍需研究的问题是：在原始点测相同、强数值基线完整且不读取真场的条件下，LLM参与等效源优化与分岔是否具有独立增量，压缩是否影响有效决策，修正模型能否应对不规则场和闭环分布偏移。", "body"),
    ("这一研究还需区别真实发射机与等效基函数。一个发射机经过反射和遮挡，也可能形成多个热点及不连续低功率区域；增加发射机数量并不能自动代表复杂传播。若真实场和估计模型都限定为少量高斯峰，实验可能主要测量同模型族内的拟合与搜索能力。本课题拟采用明显超出估计模型族的场景，检验低维假设在规划比较中的有效范围，而不以等效源坐标接近真实源作为主要成功标准。", "body"),
    ("在表达层面，采用矩形区域或四叉树并不意味着物理场规则化，其作用是组织已有认知以便决策。若高精度全图已知，地图规划可作为另一设定或事后信息参照；本课题的主设置仍只能用已发生点测构建公开表示。压缩应同时保存边界、风险范围与未知程度，防止信息丢失造成错误确定性。性能评价需联结表示误差、搜索行为和实际飞行结果，才能判断节省上下文是否带来有效决策。", "body"),
    ("因此，本课题将以可检验的闭环增量作为研究主张：在相同公共信息和资源条件下，比较LLM方法与完整数值算法、同预算随机引导及职责消融，分析有效场景、失败原因和代价。若模型建议没有优于这些对照，应明确适用边界，而不以调用次数、图示复杂度或候选规模代替研究贡献。", "body"),
    ("三、理论与应用价值、已有工作积累", "heading"),
    ("理论上，本课题关注部分可观测条件下的多假设代理建模、事件驱动搜索和决策相关修正，研究离散拓扑选择与连续参数优化之间的联系。应用上，预期形成可本地运行、能够追溯建议来源和资源消耗的动态规划原型，为缺少完整无线电地图的低空任务提供方法参考，不预先宣称全局最优或无条件电磁安全。", "body"),
    ("已具备因果点测、GP预警、等效场优化、路线约束及E5原式回放。P4以纯数值与冻结8B策略完成40场80条合法采集轨迹；8B在各预警中参与源优化与分岔。268个事件按整场分为215训练、53开发事件，隔离生成35711个路线接收点评价标签。基于集合注意力[12]的539656参数相对时间固定峰数修正器完成三组各120轮训练，开发选择学习率0.0003、第112轮的非恒等权重。开发误差改善与排序、历史拟合退化并存，不能替代闭环检验。", "body"),
    ("八个新程序合成场的五臂40条评价轨迹均完整合法。8B相对原DE的实际J合计下降9.393%，但逐场仅3胜5负，逐场百分比均值反增13.276%；相对数值UCB为6胜2负，配对区间仍跨零。8B加修正相对8B的J合计上升0.978%、4胜4负。当前仅支持完整事件闭环已接通，未证明稳定优势或修正器闭环增益。场景均沿用两栋建筑，不属于实测或射线追踪；同预算随机引导、源与分岔职责消融尚待执行。历史P3为固定时刻、仅路点、无新版修正的消融，不代表完整方法。", "body"),
]


METHOD = [
    ("一、问题建模与评价目标", "heading"),
    ("固定高度下，已知建筑形成2.5D几何约束，未知动态功率场仅以当前位置带噪点测进入决策。实际评价J=T+λI，I=∫10^((d(t)+80)/10)dt，d(t)为干扰功率dBm；I是以−80dBm参考功率归一的等效暴露秒数，T与I均以秒计，λ为无量纲任务权重，当前取1。预测则对互斥world沿整路及到达时钟分别积分，使用J_pred=T+max(0.1T,I_W1,…,I_WK)。0.1T为固定参考项，预测目标不是实际J或真实场上界，不保证电磁安全。", "body"),
    ("共同数值核统一校验建筑净空、原始全程长度、能量、时钟和完整到达；保留已飞资源，LLM仅改变未飞后缀。当前开发基准为起终点直线距离D0的1.25倍全程上限，后续变化按独立协议登记。原有DE、候选菜单和连接器构成强数值参照，不通过缩减其信息或计算额度制造模型优势。", "body"),
    ("二、GP预警与紧凑公开输入", "heading"),
    ("在每次自然点测前冻结预测，测量到达后计算旧版残差，并更新因果GP。以支持范围内的风险上升、已观测异常和预测失配构成预警条件，使用滞回或新增信息判据控制重复触发。是否重规划由预警事件决定，不采用定时重规划。预警参数须在评价前冻结，数值臂和LLM臂使用同一检测规则，并记录漏报、重复触发及触发后实际任务表现。", "body"),
    ("将状态、建筑边界、相对时间历史、互斥world、源拟合及已发生反馈编码为公开请求，采用固定字段、单位表和适当有效数字。区域摘要保留支持类型、预测范围与观测年龄，不把未知压缩成低风险；数值核仍使用原始精度和完整历史。P4仅验证同一公开packet的压缩字节下降，尚无同职责未压缩prompt的真实token及闭环对照，因此后续须比较token、结构合规、有效算子与任务损失，不能把字节比例当token节省率。", "body"),
    ("三、LLM参与等效源和分岔优化", "heading"),
    ("等效场是解释稀疏测量的任务代理，保留若干互斥假设。每个应处理的GP预警，LLM依据公开拟合状态与已发生验证选择源搜索算子策略，公共优化器据此生成、评价候选并留存实际执行记录。随后单独请求分岔锚点和连接意图，由公共连接器生成完整路线。当前实现是RRT*软采样引导，不强制经过锚点，也未实现完整显式分岔图；显式拓扑组合属于后续研究。请求、原答、实际算子和采用路线与版本绑定，共同工具收益不归为LLM增量。", "body"),
    ("LLM调用由预警与优化反馈驱动，不设置询问次数或累计token上限来截断必要参与。总墙钟、GPU显存及计算、单请求上下文与响应范围、故障停止条件仍在实验前冻结。无效输出可按预定规则再次请求或停止该臂；资源耗尽保留已完成合法进展，如实报告部分结果，禁止静默回退纯数值后继续称为完整LLM实验。在线子agent若用于验证，须独立新会话，只接收公开输入和已发生反馈。", "body"),
    ("四、8B辅助数据采集与修正模型训练", "heading"),
    ("按完整环境划分训练、开发和最终评价场景，采用数值策略与冻结8B策略分别采集轨迹，保留路线分歧后各自的真实因果历史。输入为候选参数、相对时间点测和飞行资源，标签为隔离仿真评价或随后自然新点，不把未来信息附到前向输入。不同候选共享同一几何路线标签，避免把GP派生格点当成额外传感样本。", "body"),
    ("以当前中心和时间零点为锚定，训练保持输入峰数的集合注意力修正器。损失兼顾历史解释、路线积分误差及排序，观察过度乐观与最差场表现。先以不规则场检验低维等效表示的容量，再根据学习曲线确定扩充数据的必要性；本阶段训练轻量修正器，8B权重保持冻结，不以LLM生成的参数作为真值。", "body"),
    ("五、分层实验与复现方案", "heading"),
    ("P4已评价原DE、数值UCB、数值加修正、完整8B、8B加修正五臂；独立在线对照另作小样本能力诊断。同预算随机引导与源优化、分岔职责消融尚未执行，是后续必要对照。当前场由程序生成多峰、建筑阴影和波纹/狭长热点，均使用相同两栋建筑，不能代表真实传播或跨建筑泛化。后续扩展建筑、噪声与动态分布，条件允许时引入公开射线追踪地图，仍仅由隔离仿真器提供当前位置读数。", "body"),
    ("分别报告完整合法到达率、T/I/J、尾部和最差场、旧版新点误差、路线排序、触发事件、实际DE/搜索/接收点评价量、token及端到端墙钟。统计单位为独立场景，报告配对差异及置信区间，不把相关快照视为独立样本。模拟计算期间是否冻结飞行时钟须明确；没有满足实际决策期限的测量，不作实时部署结论。回放固定保留E5左真场、右公开GP及原明细，独立附加等效world图。", "body"),
]


FEASIBILITY = [
    ("一、研究条件与技术基础", "heading"),
    ("已具备可运行的因果点测、GP与等效场模型、完整路线约束、数值优化和原式回放工具，以及Qwen3-8B本地推理资产。云端RTX5090提供32GB级显存，可支持冻结8B推理和轻量修正网络分阶段运行。当前GPU与其他任务共享，实验需记录实际占用和延迟，不停止他人进程，也不将共享负载下耗时解释为独占性能。已有源码、测试和历史证据可为新协议提供工程基础，旧预算和旧结果保持封存。", "body"),
    ("二、主要风险及解决办法", "heading"),
    ("（1）表示容量不足：一至两个等效峰可能无法解释不规则传播。先进行跨模型族检验，记录残差、路线排序和实际任务退化，再决定扩展基函数或局部残差表示；不以增加同族样本掩盖失配。", "body"),
    ("（2）LLM能力或输出可靠性不足：采用紧凑字段、明确单位、少样本和公共约束接口，保留结构失败并区分本地8B与独立在线验证。模型不必直接输出可执行轨迹，但必须真实影响源优化与分岔。若无增量，报告失败和适用边界，不削弱数值基线。", "body"),
    ("（3）预警重复或漏报：冻结判据、使用滞回和新增信息条件，分析误差和触发日志。允许基于事件持续询问，禁止为方便编排改回固定时刻。", "body"),
    ("（4）修正训练与真实任务脱节：按整场隔离数据，增加闭环策略覆盖，使用路线相关监督与新点先验验证；开发集仅用于预先登记的模型选择，最终评价不续训、不重复调参。", "body"),
    ("（5）计算与运行资源不足：分阶段冻结采集、训练和评价协议，给出总墙钟、GPU/显存及故障停止规则；达到资源界限时终止并保存已完成部分，不以模型询问次数上限或纯数值回退替代完整方法。", "body"),
    ("三、可行性判断与范围控制", "heading"),
    ("本课题已有事件闭环、8B辅助采集与修正训练的工程证据，适合围绕场景失配、尾部退化和决策增量继续研究。P4八场评价未证明稳定优势，需保留负结果并补职责及随机对照；事件数与实际计算不同，不宣称等实际算力。模拟计算时冻结飞行时钟，不能据当前耗时称实时系统。几何及资源约束由共同核检查，电磁安全和全局最优仍不作保证。个人信息、实际起止年月和审批意见由本人及指导教师填写。", "body"),
]


PLAN = [
    ("第1个月", "完成文献梳理、任务形式化和独立协议；实现GP预警日志与因果检查，建立纯数值基线。形成问题定义、指标、资源记录和开题修订稿。"),
    ("第2个月", "实现紧凑公开输入及LLM等效源算子接口；接入分岔建议与公共连接器，完成触发/源优化/路线的真实参与留证和工程验证。"),
    ("第3个月", "以数值与冻结8B策略开展整场隔离的闭环采集；构建不规则场和模型失配场，形成公开输入、独立监督标签及采集质量报告。"),
    ("第4个月", "训练相对时间固定峰数修正器，按学习曲线检查样本效率和容量限制；完成路线误差、排序、新点验证及必要的表示改进。"),
    ("第5个月", "开展纯数值/完整8B/独立在线对照与职责消融；进行跨场景、噪声、动态和资源敏感性评价，形成配对统计、反例和原式回放。"),
    ("第6个月", "整理算法与证据、撰写论文和复现实验说明；完成局限讨论、成果材料及答辩准备。实际起止年月由开题通过日期和培养安排确定。"),
]


INNOVATION = [
    ("预期创新点（有待实验验证）", "heading"),
    ("1. 面向部分可观测电磁场的事件驱动组合优化：将GP预警、LLM等效源搜索策略与分岔决策纳入同一因果闭环，以共同数值核统一处理完整路径及已飞资源，研究高层建议对有限预算搜索的实际增量。", "body"),
    ("2. 面向决策的紧凑多假设表示：在控制token和计算代价的同时保留互斥解释、未知区域、时间年龄及几何边界，评价压缩对算子执行和实际任务的影响。地图格式转换本身不作为主要创新。", "body"),
    ("3. 8B辅助闭环采集与路线相关修正：以不同采集策略覆盖分岔和失配状态，学习保持峰数的相对时间修正，并通过路线积分、排序和新点验证约束修正方向。具体增量须由强数值及消融对照支持。", "body"),
    ("预期成果形式", "heading"),
    ("形成完整动态规划原型、可追溯的采集与训练数据、修正模型及独立评价报告；保留原E5形式交互回放、源码版本、公开请求与原始回执、资源及失败记录；完成专业学位论文，并在结果支持时形成学术论文或软件成果。是否达到投稿要求取决于完整证据及目标刊会标准，不预先承诺发表或固定提升幅度。", "body"),
]


REFERENCES = [
    "[1] HART P E, NILSSON N J, RAPHAEL B. A Formal Basis for the Heuristic Determination of Minimum Cost Paths[J]. IEEE Transactions on Systems Science and Cybernetics, 1968, 4(2): 100-107. DOI:10.1109/TSSC.1968.300136.",
    "[2] KARAMAN S, FRAZZOLI E. Sampling-based algorithms for optimal motion planning[J]. The International Journal of Robotics Research, 2011, 30(7): 846-894. DOI:10.1177/0278364911406761.",
    "[3] STORN R, PRICE K. Differential Evolution—A Simple and Efficient Heuristic for Global Optimization over Continuous Spaces[J]. Journal of Global Optimization, 1997, 11: 341-359. DOI:10.1023/A:1008202821328.",
    "[4] RASMUSSEN C E, WILLIAMS C K I. Gaussian Processes for Machine Learning[M]. Cambridge, MA: MIT Press, 2006. https://gaussianprocess.org/gpml/.",
    "[5] BENGIO Y, LODI A, PROUVOST A. Machine learning for combinatorial optimization: A methodological tour d’horizon[J]. European Journal of Operational Research, 2021, 290(2): 405-421. DOI:10.1016/j.ejor.2020.07.063.",
    "[6] ZHANG S, ZHANG R. Radio Map Based 3D Path Planning for Cellular-Connected UAV[EB/OL]. arXiv:1912.00021, 2019[2026-12-01]. https://arxiv.org/abs/1912.00021.",
    "[7] ZENG Y, XU X, JIN S, et al. Simultaneous Navigation and Radio Mapping for Cellular-Connected UAV with Deep Reinforcement Learning[EB/OL]. arXiv:2003.07574, 2020[2026-12-01]. https://arxiv.org/abs/2003.07574.",
    "[8] BROWN T B, MANN B, RYDER N, et al. Language Models are Few-Shot Learners[EB/OL]. arXiv:2005.14165, 2020[2026-12-01]. https://arxiv.org/abs/2005.14165.",
    "[9] YANG C, WANG X, LU Y, et al. Large Language Models as Optimizers[EB/OL]. arXiv:2309.03409, 2023[2026-12-01]. https://arxiv.org/abs/2309.03409.",
    "[10] MENG S, WANG Y, YANG C F, et al. LLM-A*: Large Language Model Enhanced Incremental Heuristic Search on Path Planning[EB/OL]. arXiv:2407.02511, 2024[2026-12-01]. https://arxiv.org/abs/2407.02511.",
    "[11] PEI X, MA F, WANG S, et al. Cellular-Connected UAV Path Planning on Radio Maps: LLMs Enhanced Approach[C]//GLOBECOM 2025—2025 IEEE Global Communications Conference. 2025: 6220-6225. DOI:10.1109/GLOBECOM59602.2025.11431969.",
    "[12] LEE J, LEE Y, KIM J, et al. Set Transformer: A Framework for Attention-based Permutation-Invariant Neural Networks[EB/OL]. arXiv:1810.00825, 2018[2026-12-01]. https://arxiv.org/abs/1810.00825.",
]


def q(name):
    return "{" + W + "}" + name


def text_of(node):
    return "".join(item.text or "" for item in node.findall(".//w:t", NS))


def replace_text(paragraph, text):
    """Retain cover paragraph/run styles while replacing its visible text."""
    texts = paragraph.findall(".//w:t", NS)
    if texts:
        texts[0].text = text
        texts[0].set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
        for node in texts[1:]:
            node.text = ""
    else:
        run = ET.SubElement(paragraph, q("r"))
        ET.SubElement(run, q("t")).text = text


def paragraph(text, kind="body"):
    node = ET.Element(q("p"))
    props = ET.SubElement(node, q("pPr"))
    ET.SubElement(props, q("spacing"), {q("before"): "100" if kind == "heading" else "0", q("after"): "40" if kind == "reference" else "60", q("line"): "240" if kind == "reference" else "312", q("lineRule"): "auto"})
    ET.SubElement(props, q("widowControl"))
    if kind == "heading":
        ET.SubElement(props, q("keepNext"))
    elif kind == "body":
        ET.SubElement(props, q("ind"), {q("firstLineChars"): "200", q("firstLine"): "480"})
        ET.SubElement(props, q("jc"), {q("val"): "both"})
    else:
        ET.SubElement(props, q("jc"), {q("val"): "left"})
    run = ET.SubElement(node, q("r"))
    rp = ET.SubElement(run, q("rPr"))
    ET.SubElement(rp, q("rFonts"), {q("ascii"): "Times New Roman", q("hAnsi"): "Times New Roman", q("eastAsia"): "宋体"})
    ET.SubElement(rp, q("sz"), {q("val"): "24"})
    ET.SubElement(rp, q("szCs"), {q("val"): "24"})
    if kind == "heading":
        ET.SubElement(rp, q("b"))
    t = ET.SubElement(run, q("t"), {"{http://www.w3.org/XML/1998/namespace}space": "preserve"})
    t.text = text
    return node


def fill_cell(cell, content, *, keep_first=False):
    """Allow research text to flow over pages, leaving cell border/width intact."""
    for node in list(cell):
        if node.tag != q("tcPr"):
            cell.remove(node)
    tcpr = cell.find("w:tcPr", NS)
    if tcpr is not None:
        align = tcpr.find("w:vAlign", NS)
        if align is not None:
            align.set(q("val"), "top")
    for text, kind in content:
        cell.append(paragraph(text, kind))


def flow_table(table):
    for row in table.findall("w:tr", NS):
        props = row.find("w:trPr", NS)
        if props is not None:
            for node in list(props):
                if node.tag in (q("cantSplit"), q("trHeight")):
                    props.remove(node)


def continuation_rows(table, prototype, content, *, side_label=False):
    """Split long content into continuable rows without inner horizontal rules.

    Writer 6.4 may push or truncate a multi-page single row. Paragraph-sized
    rows preserve the template border/widths and make page breaking reliable.
    """
    groups, pending = [], []
    for item in content:
        pending.append(item)
        if item[1] != "heading":
            groups.append(pending)
            pending = []
    if pending:
        groups.append(pending)
    rows = []
    for index, items in enumerate(groups):
        row = deepcopy(prototype)
        cells = row.findall("w:tc", NS)
        if side_label:
            label = cells[0]
            props = label.find("w:tcPr", NS)
            merged = props.find("w:vMerge", NS)
            if merged is None:
                merged = ET.SubElement(props, q("vMerge"))
            if index == 0:
                merged.set(q("val"), "restart")
            else:
                merged.attrib.pop(q("val"), None)
                for child in list(label):
                    if child.tag != q("tcPr"):
                        label.remove(child)
                label.append(ET.Element(q("p")))
        fill_cell(cells[-1], items)
        for cell in cells:
            props = cell.find("w:tcPr", NS)
            borders = props.find("w:tcBorders", NS)
            if borders is None:
                borders = ET.SubElement(props, q("tcBorders"))
            for edge, suppress in (("top", index > 0), ("bottom", index < len(groups)-1)):
                if suppress:
                    node = borders.find("w:" + edge, NS)
                    if node is None:
                        node = ET.SubElement(borders, q(edge))
                    node.set(q("val"), "nil")
        rows.append(row)
    return rows


def replace_rows(table, start, stop, new_rows):
    original = table.findall("w:tr", NS)
    insert = list(table).index(original[start])
    for row in original[start:stop]:
        table.remove(row)
    for index, row in enumerate(new_rows):
        table.insert(insert + index, row)


def serialize_document(root, original):
    namespaces = re.findall(rb'xmlns(?::([A-Za-z0-9_]+))?="([^"]+)"', original.split(b">", 2)[1])
    for prefix, uri in namespaces:
        ET.register_namespace(prefix.decode(), uri.decode())
    data = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    # ElementTree omits unused namespace declarations, but mc:Ignorable lists
    # extension prefixes which Word still requires to be declared on the root.
    start = data.find(b"<w:document")
    end = data.find(b">", start)
    tag = data[start:end]
    extra = []
    for prefix, uri in namespaces:
        attr = b"xmlns" + (b":" + prefix if prefix else b"")
        if attr + b"=" not in tag:
            extra.append(b" " + attr + b'="' + uri + b'"')
    return data[:end] + b"".join(extra) + data[end:]


def draft_markdown():
    lines = ["# " + TITLE, "", "研究稿 v2，修订日期：2026-12-01。个人信息、实际年月和导师/考评意见待填写；本稿不替代学校审批。", "",
        "课题类型建议：应用研究；课题来源待本人/导师确认。", "", "## 学位论文研究内容", ""]
    for text, kind in RESEARCH:
        lines.extend([("### " if kind == "heading" else "") + text, ""])
    lines += ["## 学位论文研究依据（正文约2000字，参考文献另列）", ""]
    for text, kind in BASIS:
        lines.extend([("### " if kind == "heading" else "") + text, ""])
    lines += ["### 主要参考文献", "", *[r + "\n" for r in REFERENCES], "## 研究方法、技术路线和实施方案", ""]
    for text, kind in METHOD:
        lines.extend([("### " if kind == "heading" else "") + text, ""])
    lines += ["## 可行性、研究条件及风险应对", ""]
    for text, kind in FEASIBILITY:
        lines.extend([("### " if kind == "heading" else "") + text, ""])
    lines += ["## 六个月相对研究计划", "", "|时间|完成内容|", "|---|---|"]
    lines += ["|" + month + "|" + content + "|" for month, content in PLAN]
    lines += ["", "## 预期创新点与成果", ""]
    for text, kind in INNOVATION:
        lines.extend([("### " if kind == "heading" else "") + text, ""])
    return "\n".join(lines)


def html_preview():
    chunks = []
    for title, items in [("学位论文研究内容", RESEARCH), ("学位论文研究依据", BASIS),
                         ("研究方法、技术路线和实施方案", METHOD), ("研究计划可行性与风险应对", FEASIBILITY),
                         ("预期创新点与成果形式", INNOVATION)]:
        chunks.append("<section><h2>" + html.escape(title) + "</h2>")
        for text, kind in items:
            tag = "h3" if kind == "heading" else "p"
            chunks.append("<" + tag + ">" + html.escape(text) + "</" + tag + ">")
        if items is BASIS:
            chunks.append("<h3>主要参考文献</h3>" + "".join("<p class='reference'>" + html.escape(r) + "</p>" for r in REFERENCES))
        chunks.append("</section>")
    chunks.append("<section><h2>六个月相对研究计划</h2><table>" + "".join("<tr><th>" + html.escape(m) + "</th><td>" + html.escape(c) + "</td></tr>" for m, c in PLAN) + "</table></section>")
    return "<!doctype html><html lang='zh-CN'><meta charset='utf-8'><title>开题报告研究稿预览</title><style>body{font:16px/1.8 'Noto Sans CJK SC','Microsoft YaHei',sans-serif;background:#eee;color:#111;margin:0}main{max-width:900px;margin:24px auto;background:white;padding:50px 65px}h1{font-size:25px;text-align:center}h2{font-size:22px;border-bottom:1px solid #666;padding-top:25px}h3{font-size:18px}p{text-align:justify;text-indent:2em;margin:.6em 0}.reference{text-indent:0;font:13px/1.5 'Times New Roman',serif;overflow-wrap:anywhere}table{border-collapse:collapse;width:100%}td,th{border:1px solid #666;padding:10px;text-align:left}.note{background:#f5f5f5;padding:12px;text-indent:0}@media print{body{background:white}main{padding:0;max-width:none;margin:0}h2,h3{break-after:avoid}p{orphans:2;widows:2}}</style><main><h1>" + html.escape(TITLE) + "</h1><p class='note'>这是研究内容的HTML阅读预览，不是DOCX实际排版渲染。原模板与审批签字表保留，个人信息及年月待填写。</p>" + "".join(chunks) + "</main></html>"


def build(template=TEMPLATE, output=OUTPUT):
    template, output = Path(template), Path(output)
    original_bytes = template.read_bytes()
    if sha256(original_bytes).hexdigest() != TEMPLATE_SHA256:
        raise ValueError("Expected the unchanged user template")
    output.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(template) as source:
        original_xml = source.read("word/document.xml")
        for prefix, uri in re.findall(rb'xmlns(?::([A-Za-z0-9_]+))?="([^"]+)"', original_xml.split(b">", 2)[1]):
            ET.register_namespace(prefix.decode(), uri.decode())
        root = ET.fromstring(original_xml)
        body = root.find("w:body", NS)
        children = list(body)
        approval_before = ET.tostring(children[24], encoding="utf-8")
        cover = {
            2: "攻读学位级别： □博士        □硕士",
            3: "培养方式： □全日制      □非全日制",
            4: "专业学位类别或领域：【待填写】", 5: "学        院：【待填写】", 6: "学        号：【待填写】",
            7: "姓        名：【待填写】", 8: "论文题目：复杂电磁环境下大语言模型辅助的",
            9: "          无人机动态路径规划方法研究", 10: "校内指导教师：【待填写】",
            11: "校外指导教师：【待填写】", 12: "填表日期：【待填写】",
        }
        for index, text in cover.items():
            replace_text(children[index], text)
        # Use paragraph pagination instead of an inline hard break in the
        # numbered section heading, so Writer keeps the heading with its table.
        for index in (17, 19, 23):
            heading = children[index]
            for run in heading.findall("w:r", NS):
                for br in list(run):
                    if br.tag == q("br") and br.get(q("type")) == "page":
                        run.remove(br)
            props = heading.find("w:pPr", NS)
            for tag in ("pageBreakBefore", "keepNext"):
                if props.find("w:" + tag, NS) is None:
                    ET.SubElement(props, q(tag))
        tables = {i: children[i] for i in (16, 18, 20, 22)}
        for table in tables.values():
            flow_table(table)
        rows = tables[16].findall("w:tr", NS)
        fill_cell(rows[0].findall("w:tc", NS)[1], [("□应用基础研究    □应用研究（建议应用研究，待确认）", "body")])
        fill_cell(rows[1].findall("w:tc", NS)[1], [("□纵向    □横向    □自拟（来源待确认）", "body")])
        research_content = [("学位论文的研究目标、研究内容及拟解决的关键性问题", "heading"), *RESEARCH]
        replace_rows(tables[16], 2, 3, continuation_rows(tables[16], rows[2], research_content, side_label=True))
        basis_proto = tables[18].find("w:tr", NS)
        basis_content = [*BASIS, ("主要参考文献", "heading"), *[(r, "reference") for r in REFERENCES]]
        replace_rows(tables[18], 0, 1, continuation_rows(tables[18], basis_proto, basis_content))
        method_rows = tables[20].findall("w:tr", NS)
        method_content = [("1.拟采取的主要理论、研究方法、技术路线和实施方案", "heading"), *METHOD]
        feasible_content = [("2.研究计划可行性，研究条件落实情况，可能存在的问题及解决办法", "heading"), *FEASIBILITY]
        replace_rows(tables[20], 0, 2, continuation_rows(tables[20], method_rows[0], method_content)
            + continuation_rows(tables[20], method_rows[1], feasible_content))
        plan_rows = tables[22].findall("w:tr", NS)
        for row, (month, content) in zip(plan_rows[2:8], PLAN):
            cells = row.findall("w:tc", NS)
            fill_cell(cells[1], [(month, "body")])
            fill_cell(cells[2], [(content, "body")])
        fill_cell(plan_rows[8].findall("w:tc", NS)[1], INNOVATION)
        if ET.tostring(children[24], encoding="utf-8") != approval_before:
            raise AssertionError("Approval table changed")
        xml = serialize_document(root, original_xml)
        original_tables = list(re.finditer(rb"<w:tbl(?:\s[^>]*)?>.*?</w:tbl>", original_xml, re.S))
        generated_tables = list(re.finditer(rb"<w:tbl(?:\s[^>]*)?>.*?</w:tbl>", xml, re.S))
        if len(original_tables) != 5 or len(generated_tables) != 5:
            raise AssertionError("Expected five unnested original template tables")
        original_approval_raw = original_tables[-1].group()
        last = generated_tables[-1]
        xml = xml[:last.start()] + original_approval_raw + xml[last.end():]
        ET.fromstring(xml)
        target = output / "开题报告_复杂电磁环境LLM辅助动态路径规划_研究稿.docx"
        if target.exists():
            raise FileExistsError("Refuse to replace an existing draft")
        with zipfile.ZipFile(target, "x") as destination:
            for info in source.infolist():
                destination.writestr(info, xml if info.filename == "word/document.xml" else source.read(info.filename))
    (output / "research_draft.md").write_text(draft_markdown() + "\n", encoding="utf-8")
    (output / "preview.html").write_text(html_preview(), encoding="utf-8")
    with zipfile.ZipFile(target) as result, zipfile.ZipFile(template) as source:
        if set(result.namelist()) != set(source.namelist()) or result.testzip() is not None:
            raise AssertionError("DOCX package member mismatch")
        unchanged = [n for n in source.namelist() if n != "word/document.xml" and source.read(n) == result.read(n)]
        if len(unchanged) != len(source.namelist()) - 1:
            raise AssertionError("Non-document template package parts changed")
        actual_root = ET.fromstring(result.read("word/document.xml"))
        actual_body = actual_root.find("w:body", NS)
        if ET.tostring(list(actual_body)[24], encoding="utf-8") != approval_before:
            raise AssertionError("Serialized approval table changed")
        if list(re.finditer(rb"<w:tbl(?:\s[^>]*)?>.*?</w:tbl>", result.read("word/document.xml"), re.S))[-1].group() != original_approval_raw:
            raise AssertionError("Raw approval table XML differs from original")
    basis_body = "".join(t for t, kind in BASIS if kind == "body")
    all_research = "".join(t for section in (RESEARCH, BASIS, METHOD, FEASIBILITY, INNOVATION) for t, _ in section)
    summary = dict(template_sha256=TEMPLATE_SHA256, template_unchanged=sha256(template.read_bytes()).hexdigest() == TEMPLATE_SHA256,
        output_docx_sha256=sha256(target.read_bytes()).hexdigest(), title=TITLE,
        basis_body_nonwhitespace_characters=len(re.sub(r"\s", "", basis_body)),
        basis_body_cjk_characters=len(re.findall(r"[\u4e00-\u9fff]", basis_body)),
        research_total_cjk_characters=len(re.findall(r"[\u4e00-\u9fff]", all_research)), references=len(REFERENCES),
        package_parts=len(unchanged)+1, unchanged_non_document_parts=len(unchanged),
        approval_table_xml_unchanged=True, raw_approval_xml_byte_identical=True, table_count=len(actual_body.findall("w:tbl", NS)),
        modified_research_tables=4, research_table_long_rows_split_for_continuation=True, changed_original_template=False,
        personal_information="Unknown items explicitly marked pending; degree/cultivation/source checkboxes not selected",
        approvals="All original tutor, committee and college comments, dates and signatures retained blank",
        rendering="OOXML/package/content checks passed; HTML is a reading preview, not actual Word/LibreOffice layout rendering",
        scientific_actions=dict(model_calls=0, new_flights=0, training=0, new_truth_queries=0))
    (output / "document_validation.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", type=Path, default=TEMPLATE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    print(json.dumps(build(args.template, args.output), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
