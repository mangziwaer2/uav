"""Read-only analysis of completed runs on the restored author risk fields.

No planner, actor, scene sampler or output selector is invoked. The numerical
completion marker is checked before metrics and case results are read.
"""
from __future__ import annotations

import csv
import math
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
import numpy as np

from .city_paper_dynamics import PaperDynamicRisk
from .io import ROOT, atomic, read
from .voxel_city import author_modules, risk_components


CASES = ('development', 'validation')
CASE_LABELS = dict(development='开发场', validation='独立验证场')
METHODS = ('author_periodic', 'author_event', 'strong_event', 'matched_astar',
           'goal_guided', 'numeric_guided', 'llm_guided')
LABELS = dict(author_periodic='作者 A*／周期', author_event='作者 A*／事件',
              strong_event='强数值 A*／事件', matched_astar='同引擎 A*／L2',
              goal_guided='目标附加项控制', numeric_guided='数值目标引导', llm_guided='LLM 目标引导')
FIELDS = ('distance_m', 'steps', 'path_cost', 'planning_calls', 'expanded_nodes',
          'planner_runtime_s', 'planning_pipeline_s', 'llm_wall_s',
          'total_planning_s', 'shared_preparation_s')


def _number(value, label, nullable=False):
    if value is None or value in ('', 'None', 'null'):
        if nullable:
            return None
        raise ValueError(f'{label} is required')
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f'{label} must be finite and nonnegative')
    return value


def _success(value):
    if value is True or value == 'True':
        return True
    if value is False or value == 'False':
        return False
    raise ValueError(f'Invalid success flag: {value!r}')


def _load(out):
    marker = out / 'numerical_completed.json'
    if not marker.is_file() or read(marker).get('groups') != 14:
        raise ValueError('Report requires numerical_completed.json with groups=14; partial scores are not read')
    completed = read(marker)
    with (out / 'metrics.csv').open(newline='') as stream:
        reader = csv.DictReader(stream)
        required = {'case', 'method', 'success', 'failure_reason', *FIELDS}
        if not required <= set(reader.fieldnames or []):
            raise ValueError('metrics.csv does not contain the restored-run metric schema')
        raw_rows = list(reader)
    expected = {(case, method) for case in CASES for method in METHODS}
    if len(raw_rows) != 14 or {(r['case'], r['method']) for r in raw_rows} != expected:
        raise ValueError('metrics.csv must contain exactly the registered two cases and seven methods')
    rows, flights = {}, {}
    for raw in raw_rows:
        key = raw['case'], raw['method']
        row = dict(raw, success=_success(raw['success']))
        for field in FIELDS:
            row[field] = _number(raw[field], field, nullable=field in ('llm_wall_s', 'total_planning_s'))
        rows[key] = row
    for key, row in rows.items():
        case, method = key
        flight = read(out / case / f'{method}.json')
        if flight.get('method') != method or _success(flight.get('success')) != row['success']:
            raise ValueError(f'Flight identity/status differs from metrics for {key}')
        for field in FIELDS:
            value = _number(flight.get(field), field, nullable=field in ('llm_wall_s', 'total_planning_s'))
            if value is None or row[field] is None:
                consistent = value is None and row[field] is None
            else:
                consistent = math.isclose(value, row[field], rel_tol=1e-10, abs_tol=1e-10)
            if not consistent:
                raise ValueError(f'Flight metric differs from metrics.csv for {key}/{field}')
        if not flight.get('trajectory'):
            raise ValueError(f'Missing saved execution trajectory for {key}')
        flights[key] = flight
    return completed, rows, flights


def _fmt(value, digits=3):
    return '未记录' if value is None else f'{value:.{digits}f}'


def _pct(value, digits=3):
    return f'{100. * value:.{digits}f}%'


def _link(path, base):
    return os.path.relpath(path, base).replace(os.sep, '/')


def _coverage(field):
    projection = field.max(axis=2)
    return dict(projected_fraction_risk_ge_02=float(np.mean(projection >= .2)),
                projected_fraction_risk_ge_08=float(np.mean(projection >= .8)),
                projected_fraction_saturated=float(np.mean(projection >= 1.)),
                voxel_fraction_saturated=float(np.mean(field >= 1.)))


def _environment(out, case, flights):
    folder = out / case
    model = read(folder / 'risk_model.json')
    metadata = model['metadata']
    with np.load(folder / 'scene.npz') as scene:
        occupancy = scene['occupancy']
        start, goal = scene['start'], scene['goal']
        saved_t0 = scene['risk_t0']
        voxel_m = float(scene['voxel_m'])
    world = PaperDynamicRisk(model['shape'], model['components'], model['schedules'], model['scale'])
    # Recover only the original Gaussian parameter draws, with the saved
    # endpoints. This does not sample a new city or perform a flight/search.
    original = risk_components(tuple(model['shape']), np.random.default_rng(metadata['risk_seed']), start, goal)
    author_field = author_modules()['data.interference_generator'].generate_interference_field(
        tuple(model['shape']), np.random.default_rng(metadata['risk_seed']), start=tuple(start),
        goal=tuple(goal), scenario='dense', split='test')
    current_t0 = world.field(0.)
    discrepancy = float(np.max(np.abs(current_t0 - author_field)))
    saved_error = float(np.max(np.abs(saved_t0 - author_field)))
    component_rows = []
    if len(original) != len(model['components']):
        raise ValueError(f'Original and saved component count differs for {case}')
    for index, (old, current) in enumerate(zip(original, model['components'])):
        component_rows.append(dict(index=index, kind=current.get('kind', 'base'),
                                   author_radius=float(old['radius']), current_radius=float(current['radius']),
                                   radius_ratio=float(current['radius'] / old['radius']),
                                   center_equal=bool(np.array_equal(old['center'], current['center'])),
                                   intensity_equal=bool(old['intensity'] == current['intensity'])))
    endpoints = {method: float(flights[case, method]['trajectory'][-1]['time_s']) for method in METHODS}
    maximum = max(endpoints.values())
    statistics = []
    for t in sorted({0., maximum, *endpoints.values()}):
        labels = (['初始'] if t == 0. else []) + [LABELS[m] + '末时' for m in METHODS if endpoints[m] == t]
        if t == maximum:
            labels.append('max_t')
        statistics.append(dict(time_s=t, labels=labels, **_coverage(world.field(t))))
    evidence = dict(case=case, radius_multiplier=metadata.get('radius_multiplier'),
                    t0_author_max_error=discrepancy, saved_t0_author_max_error=saved_error,
                    initial_components_equal=all(r['radius_ratio'] == 1. and r['center_equal'] and r['intensity_equal']
                                                 for r in component_rows),
                    component_comparison=component_rows, coverage=statistics,
                    coverage_domain='all xy columns / all voxels including occupied cells; no route-based masking',
                    coverage_times='0, every recorded execution terminal time, and maximum terminal time',
                    max_execution_time_s=maximum, terminal_times=endpoints,
                    dynamics=model['metadata'].get('dynamics', {}))
    return dict(world=world, occupancy=occupancy, voxel_m=voxel_m, evidence=evidence)


def _overview(out, environments):
    fig, axes = plt.subplots(2, 3, figsize=(13.8, 8.8))
    for row, case in enumerate(CASES):
        environment = environments[case]
        occupancy, voxel_m = environment['occupancy'], environment['voxel_m']
        height = occupancy.sum(axis=2)
        extent = (0, occupancy.shape[0] * voxel_m, 0, occupancy.shape[1] * voxel_m)
        for ax, time_s in zip(axes[row], (0., 80., 160.)):
            field = environment['world'].field(time_s)
            ax.imshow(field.max(axis=2).T, origin='lower', extent=extent, cmap='turbo',
                       vmin=0, vmax=1, interpolation='nearest')
            if height.any() and not (height > 0).all():
                ax.contour((np.arange(height.shape[0]) + .5) * voxel_m,
                           (np.arange(height.shape[1]) + .5) * voxel_m,
                           (height.T > 0).astype(float), levels=[.5], colors='#3e4852',
                           linewidths=.25, alpha=.55)
            ax.set(title=f'{case.capitalize()} | t={time_s:.0f} s', xlabel='x (m)', ylabel='y (m)')
            ax.tick_params(labelsize=8)
    fig.suptitle('Restored author Gaussian fields | original radius / intensity / center | bounded dynamics only', fontsize=12)
    fig.subplots_adjust(left=.055, right=.91, bottom=.1, top=.9, wspace=.25, hspace=.3)
    fig.colorbar(ScalarMappable(norm=Normalize(0, 1), cmap='turbo'),
                 cax=fig.add_axes([.935, .18, .012, .62]), label='Maximum normalized risk over height')
    fig.text(.5, .025, 'Same fixed scale [0,1] in all panels; no per-frame normalization, radius amplification, background field or route-dependent scene selection.',
             ha='center', fontsize=8, color='#52606c')
    fig.savefig(out / 'restored_field_overview.png', dpi=160)
    plt.close(fig)


def _component_table(evidence):
    lines = ['| 分量 / 从0计 | 类型 | 作者半径 / 格 | 本次 t0 半径 / 格 | 比值 | 中心一致 | 强度一致 |',
             '| --- | --- | ---: | ---: | ---: | --- | --- |']
    for row in evidence['component_comparison']:
        lines.append(f'| {row["index"]} | {row["kind"]} | {_fmt(row["author_radius"], 6)} | '
                     f'{_fmt(row["current_radius"], 6)} | {_fmt(row["radius_ratio"], 6)} | '
                     f'{"是" if row["center_equal"] else "否"} | {"是" if row["intensity_equal"] else "否"} |')
    return '\n'.join(lines)


def _coverage_table(evidence):
    lines = ['| 时刻 / s | 对应记录 | 投影 I≥0.2 | 投影 I≥0.8 | 投影饱和 I=1 | 体素饱和 I=1 |',
             '| ---: | --- | ---: | ---: | ---: | ---: |']
    for row in evidence['coverage']:
        lines.append(f'| {_fmt(row["time_s"], 0)} | {"、".join(row["labels"])} | '
                     f'{_pct(row["projected_fraction_risk_ge_02"])} | {_pct(row["projected_fraction_risk_ge_08"])} | '
                     f'{_pct(row["projected_fraction_saturated"])} | {_pct(row["voxel_fraction_saturated"], 5)} |')
    return '\n'.join(lines)


def _metric_table(rows, case, prefix=''):
    lines = ['| 方法 | 状态 | 完整 C / 失败前缀 | L / m | 搜索次数 | 扩展数 | 搜索 / s | LLM包络 / s | 总规划 / s | 回放 | 末帧 |',
             '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |']
    for method in METHODS:
        row = rows[case, method]
        fee = _fmt(row['path_cost'], 3) if row['success'] else f'—（前缀 {_fmt(row["path_cost"], 3)}）'
        status = '到达' if row['success'] else '失败前缀'
        lines.append(f'| [{LABELS[method]}]({prefix}{method}.json) | {status} | {fee} | {_fmt(row["distance_m"], 0)} | '
                     f'{int(row["planning_calls"])} | {int(row["expanded_nodes"])} | {_fmt(row["planner_runtime_s"])} | '
                     f'{_fmt(row["llm_wall_s"])} | {_fmt(row["total_planning_s"])} | [GIF]({prefix}{method}.gif) | [PNG]({prefix}{method}_final.png) |')
    return '\n'.join(lines)


def _target_table(flights, case):
    lines = ['| 同引擎组 | 规划调用 | 目标推进次数 | OPEN重排次数 | 重排节点累计数 |',
             '| --- | ---: | ---: | ---: | ---: |']
    for method in ('matched_astar', 'goal_guided', 'numeric_guided', 'llm_guided'):
        flight = flights[case, method]
        plans = flight.get('plans', [])
        total = lambda key: sum(p.get(key, 0) for p in plans)
        suffix = '（未搜索）' if not plans else ''
        lines.append(f'| {LABELS[method]}{suffix} | {len(plans)} | {total("target_switch_count")} | '
                     f'{total("reprioritizations")} | {total("reprioritized_nodes")} |')
    return '\n'.join(lines)


def _execution_risk_table(flights, case):
    lines = ['| 方法 | 实飞进入点最高风险 | 进入点 I≥0.2 比例 |', '| --- | ---: | ---: |']
    for method in METHODS:
        rows = flights[case, method]['trajectory'][1:]
        risks = np.asarray([row['risk'] for row in rows])
        maximum = _fmt(float(risks.max()), 6) if len(risks) else '未执行'
        fraction = _pct(float(np.mean(risks >= .2))) if len(risks) else '未执行'
        lines.append(f'| {LABELS[method]} | {maximum} | {fraction} |')
    return '\n'.join(lines)


def _risk_conclusion(flights, case):
    successful = [flights[case, method] for method in METHODS if flights[case, method]['success']]
    all_low = successful and all(all(row['risk'] < .2 for row in flight['trajectory'][1:]) for flight in successful)
    message = ('本场所有到达组的实飞进入点均处于最低风险档（I<0.2），C 等于实际步数×[1+exp(−0.5)]。'
               '这些航次没有形成更高风险档位的避让挑战，不能将相同 C 解释为 LLM 改善了风险规避。') if all_low else ''
    controls = [flights[case, method] for method in ('goal_guided', 'numeric_guided', 'llm_guided')]
    if all(flight['success'] for flight in controls) and len({flight['expanded_nodes'] for flight in controls}) == 1:
        message += ('目标控制、数值目标和 LLM 目标三组扩展数完全相同；单次测量中的细小搜索墙钟差异'
                    '不足以证明 LLM 目标优于这些数值控制。')
    return message or '沿航迹风险按保存的实际进入点记录统计，不改变场景或规划结果。'


def _change(value, baseline, label):
    if value is None or baseline is None:
        return label + '未记录完整时间'
    if math.isclose(value, baseline, rel_tol=1e-10, abs_tol=1e-10):
        return label + '相同'
    direction = '下降' if value < baseline else '上升'
    return label + direction + (f'{abs(value - baseline) / baseline:.2%}' if baseline else f'{abs(value - baseline):.3f}（基准为0）')


def _comparison(rows, case, candidate, baseline):
    a, b = rows[case, candidate], rows[case, baseline]
    title = f'{LABELS[candidate]}相对{LABELS[baseline]}'
    if not a['success'] or not b['success']:
        return f'{title}：至少一组失败，不比较前缀 C 与完整路线，也不据此声明加速或代价改善。'
    return (f'{title}：C {_fmt(b["path_cost"])}→{_fmt(a["path_cost"])}（{_change(a["path_cost"], b["path_cost"], "C")}），'
            f'搜索调用 {int(b["planning_calls"])}→{int(a["planning_calls"])}；'
            f'搜索 {_fmt(b["planner_runtime_s"])}→{_fmt(a["planner_runtime_s"])} s；'
            f'含 LLM 总规划 {_fmt(b["total_planning_s"])}→{_fmt(a["total_planning_s"])} s。')


def _actor_evidence(out, case, flights):
    flight = flights[case, 'llm_guided']
    meta_path = out / case / 'actor_provenance.json'
    meta = read(meta_path) if meta_path.is_file() else {}
    response_path = out / case / 'actor_response.json'
    response = read(response_path) if response_path.is_file() else {}
    ids = response.get('waypoint_ids') if isinstance(response, dict) else None
    wall = flight.get('llm_wall_s')
    line = f'LLM 登记包络 {_fmt(wall)} s；原答目标 ID：`{ids}`。'
    if wall is not None and wall > 180.:
        line += ('包络超过预登记的 180 s 软预算，按合同标记 actor 无效并保留失败。'
                 f'该组实际执行 {flight["steps"]} 步、规划 {flight["planning_calls"]} 次；'
                 '零步前缀 C=0 不能解释为低代价到达。')
    elif not flight['success']:
        line += '本组失败，仅报告实际前缀。'
    else:
        line += '本次调用在登记软预算内，目标用于实际搜索排序；效果仍须与同引擎控制组比较。'
    line += ('此包络由父进程从登记到收答保存计时，包含父级准备、调度和编排；'
             '纯模型生成延迟未知，不能把包络超限等同于已测得纯推理超限。')
    if meta:
        line += '身份、哈希和工具隔离局限见 actor_provenance.json。'
    return line


def _case_report(out, case, rows, flights, environment):
    folder = out / case
    evidence = environment['evidence']
    lines = [f'# {CASE_LABELS[case]}：原作者风险尺度与 LLM-A* 直接适配', '',
             '[返回总报告](../README.md) · [恢复环境总览](../restored_field_overview.png) · '
             '[全部轨迹](methods_paths.png) · [动态风险回放切片](risk_evolution_slow.png) · [飞行遥测](methods_telemetry.png)', '',
             f'原始分量中心、强度、半径保持一致：{evidence["initial_components_equal"]}；半径倍率 '
             f'{evidence["radius_multiplier"]}。保存初始图对作者原图最大误差 {evidence["saved_t0_author_max_error"]:.3g}；'
             f'重建初始图误差 {evidence["t0_author_max_error"]:.3g}（要求≤1e-6）。', '',
             _component_table(evidence), '', _coverage_table(evidence), '',
             '覆盖按整张图统计：投影指沿高度取最大风险后的 x-y 面积比例，包含建筑列；体素饱和按全部体素统计。'
             '饱和指固定初始归一化并截断后 I=1。统计仅取 t0、各组实际飞行末时与 max_t（最大实际末时），'
             '不把 LLM 墙钟加进仿真时间。', '', _metric_table(rows, case), '',
             _execution_risk_table(flights, case), '', _risk_conclusion(flights, case), '',
             _target_table(flights, case), '', _actor_evidence(out, case, flights), '',
             _comparison(rows, case, 'author_event', 'author_periodic'), '',
             _comparison(rows, case, 'llm_guided', 'matched_astar'), '',
             _comparison(rows, case, 'llm_guided', 'goal_guided'), '',
             _comparison(rows, case, 'llm_guided', 'numeric_guided'), '',
             '目标推进发生在搜索生成相应邻居时，不能解读为 UAV 实际飞到该点。一次重规划只调用一个搜索，'
             '额外目标影响同一 OPEN 的排序，不运行多个完整候选后择优。', '',
             'GIF 左边为三维城市和高度最大风险投影，右边为 UAV 当前高度切片。青线为已执行路线，'
             '琥珀虚线为已采用余程，黄三角为 UAV，绿点起点、品红星终点；固定色标 0–1。'
             '二维投影跨过楼体轮廓不等于三维碰撞。', '',
             '[场景](scene.npz) · [原始分量和动态参数](risk_model.json) · [几何可达性](geometry.json) · '
             '[公共 actor 输入](public_packet.json) · [原始 prompt](actor_prompt.txt) · [LLM 原答文本](actor_response.txt) · '
             '[LLM 原答 JSON](actor_response.json) · [actor 登记](actor_provenance.json) · [渲染核验](render_verification.json)']
    failures = [f'`{method}`：{flights[case, method].get("failure_reason", "未记录")}'
                for method in METHODS if not rows[case, method]['success']]
    if failures:
        lines += ['', '失败记录：' + '；'.join(failures) + '。']
    (folder / 'README.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def report(out_folder):
    """Generate reports only after the restored experiment has all 14 groups."""
    out = Path(out_folder)
    completed, rows, flights = _load(out)
    environments = {case: _environment(out, case, flights) for case in CASES}
    _overview(out, environments)
    for case in CASES:
        _case_report(out, case, rows, flights, environments[case])
    successes = sum(row['success'] for row in rows.values())
    contract = _link(ROOT / 'docs/city_paper_restoration_trial.md', out)
    adaptation = _link(ROOT / 'docs/llm_astar_direct_adaptation.md', out)
    meng_pdf = _link(ROOT / 'downloads/radio_planning_papers/meng_llm_astar_acl.pdf', out)
    li_pdf = _link(ROOT / 'downloads/radio_planning_papers/li_2026_voxel_planning.pdf', out)
    lines = ['# 恢复原作者场景：小幅动态与 LLM-A* 单次搜索引导', '',
             '本轮恢复 Li 等原作者的高斯分量、原始半径、强度、中心、城市几何和起终点，半径倍率为 1。'
             '只新增预登记的小幅慢动态，不增背景风险、不重抽源或障碍、不按航迹改场。'
             '两个固定场×七组，全部成功与失败前缀均保留。', '',
             '[开发场七组 GIF 与末帧](development/README.md) · [验证场七组 GIF 与末帧](validation/README.md) · '
             '[全部指标](metrics.csv) · [数值完成记录](numerical_completed.json)', '',
             '![原作者尺度与有限动态](restored_field_overview.png)', '',
             '总览为 t=0/80/160 s 的高度最大值投影，全部面板共用 0–1 色条和固定初始归一化；'
             '未对每帧重新拉伸颜色。灰线是建筑轮廓，热点不覆盖航迹时仍保持原样。'
             '风险为作者的无量纲合成规划层，未校准为实际发射功率、SINR 或失联概率。', '',
             '| 场景 | 原始半径倍率 | 中心/半径/强度均一致 | 保存 t0 对作者最大误差 | 重建 t0 误差 |',
             '| --- | ---: | --- | ---: | ---: |']
    for case in CASES:
        evidence = environments[case]['evidence']
        lines.append(f'| [{CASE_LABELS[case]}]({case}/README.md) | {evidence["radius_multiplier"]} | '
                     f'{evidence["initial_components_equal"]} | {evidence["saved_t0_author_max_error"]:.3g} | {evidence["t0_author_max_error"]:.3g} |')
    lines += ['', '每个分量的原始/当前半径以及投影 I≥0.2、I≥0.8、饱和比例列在两场景页；'
              '覆盖统计只用 t0、实际飞行末时和最大实际末时，不使用规划路线筛选区域。'
              '原图逐格核验要求最大误差≤1e-6。', '',
              '动态仅为每第三分量水平慢移（每轴≤2格），强度±20%、半径±10%，周期600–900 s，'
              '正负方向按索引交替；t0全部相位为0，激活项关闭。中心不额外裁剪，以保持作者域外中点分量的定义。', '',
              '方法直接适配 Meng 等 LLM-A* Algorithm 1：LLM 提出有序目标，单次搜索用 '
              '`f(s)=g(s)+h(s)+distance(t,s)` 排序，h 与目标距离均为未缩放欧氏距离；'
              '生成邻居命中当前目标后推进并重排同一 OPEN，CLOSED 不重开，终点从 OPEN 取出即结束。'
              '目标不必全部实飞访问；本轮不再运行航路点组合候选，也没有 ETA 近似场。'
              '起点视为已完成、目标从首个后续点开始，是针对原伪代码歧义登记的适配；并未运行 Meng 官方源码。', '',
              '对照包括作者周期/事件 A*、强数值 A*、同引擎无目标项 A*、目标项只指向终点的控制、'
              '数值规则目标和 LLM 目标。同引擎组用于区分额外距离项与 LLM 目标选择；'
              'strong_event 与作者实现还存在启发尺度、平局规则和实现差异，不能将其全部收益归因于 LLM。', '',
              '全部方法规划时仅用当前快照，执行按实际到达时刻计费 C=Σ[1+exp(q(I(vₖ,k)))]，起点不收费；'
              '六邻接、5m/1s、无等待、最多400步。事件检查每5步、正常最小重规划间隔15s，'
              '阈值为余程费用恶化≥max(4,5%冻结余程费用)或升档点≥max(3,ceil(8%余程点数))；'
              '周期对照每10步规划。它不是精确时空搜索，LLM 附加项不保证最优或有界次优。', '',
              f'本轮到达 {successes}/14 组。失败行完整 C 显示“—”，另保留前缀费用，不能据失败 C=0 或提前停止时间声称改善。', '']
    for case in CASES:
        lines += [f'**{CASE_LABELS[case]}**', '', _metric_table(rows, case, prefix=case + '/'), '',
                  _risk_conclusion(flights, case), '',
                  _actor_evidence(out, case, flights), '',
                  _comparison(rows, case, 'author_event', 'author_periodic'), '',
                  _comparison(rows, case, 'llm_guided', 'matched_astar'), '',
                  _comparison(rows, case, 'llm_guided', 'goal_guided'), '',
                  _comparison(rows, case, 'llm_guided', 'numeric_guided'), '',
                  _target_table(flights, case), '']
    lines += ['搜索墙钟包括该引擎目标推进和 OPEN 重排；总规划还包括场构造、验证、事件检查和 LLM 登记包络。'
              'LLM 每场仅起飞前一次，后续复用目标。父进程包络包含准备与编排，纯生成延迟、精确模型、token 和费用未知时保持未知。'
              '仿真在规划期间暂停；本轮没有验证实际飞行中的推理延迟安全。', '',
              '| 场景 | 共享场景与摘要准备 / s | LLM 组总规划含准备 / s |', '| --- | ---: | ---: |']
    for case in CASES:
        row = rows[case, 'llm_guided']
        total = None if row['total_planning_s'] is None else row['total_planning_s'] + row['shared_preparation_s']
        lines.append(f'| {CASE_LABELS[case]} | {_fmt(row["shared_preparation_s"])} | {_fmt(total)} |')
    lines += ['', '两例仅用于固定设置下的探索，不是统计重复或泛化证明。时间为本机串行单次测量，'
              '未达到完整到达或未胜过同引擎数值控制时保留负结果。无训练、无 GPU；本轮活动测试282项通过，'
              '测试通过不等于 LLM 方法有效。', '',
              f'[冻结合同]({contract}) · [逐条算法适配说明]({adaptation}) · [运行登记](registration.json) · '
              '[冻结源码](frozen_source/) · [环境统计与核验 JSON](restored_field_statistics.json)', '',
              f'文献：Li 等 [本地 PDF]({li_pdf}) / [DOI](https://doi.org/10.3390/drones10080618)；'
              f'Meng 等 [本地 PDF]({meng_pdf}) / [ACL 原文](https://aclanthology.org/2024.findings-emnlp.60/)。', '',
              f'数值完成时间：{completed.get("utc", "未记录")}；数值流程墙钟 {_fmt(completed.get("wall_s"))} s。']
    (out / 'README.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    atomic(out / 'restored_field_statistics.json', dict(
        cases={case: environment['evidence'] for case, environment in environments.items()},
        plot_times_s=[0., 80., 160.], fixed_color_scale=[0., 1.],
        postprocessing_only=True, planners_or_actors_invoked=False))
    return dict(groups=14, successes=successes, report=str(out / 'README.md'),
                overview=str(out / 'restored_field_overview.png'))
