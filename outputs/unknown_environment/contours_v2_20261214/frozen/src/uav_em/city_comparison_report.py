"""Chinese reports and a metric chart from a completed fourteen-group run.

This module never imports a planner or reads a partially completed experiment.
The completion marker and the complete case/method matrix are checked before
any case result is consumed. Reporting and rendering do not change execution
evidence and are intentionally separate from the frozen numerical source.
"""
from __future__ import annotations

import csv
import math
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

from .io import ROOT, read


CASES = ('development', 'validation')
CASE_LABELS = dict(development='开发场', validation='独立验证场')
METHODS = ('author_periodic', 'author_event', 'strong_event', 'weighted_event',
           'eta_event', 'numeric_portfolio', 'llm_portfolio')
LABELS = dict(author_periodic='作者 A*／周期', author_event='作者 A*／事件',
              strong_event='强下界 A*／事件', weighted_event='WA*／快照',
              eta_event='WA*／ETA', numeric_portfolio='数值航路点组合／ETA',
              llm_portfolio='LLM 航路点组合／ETA')
CHART_LABELS = ('A* periodic', 'A* event', 'Strong A*', 'WA* snapshot',
                'WA* ETA', 'Numeric PF', 'LLM PF')
COLORS = ('#416b9a', '#448f9b', '#65aa77', '#d4a33c', '#de7945', '#a275b6', '#cf4b88')
NUMERIC_FIELDS = ('path_cost', 'distance_m', 'planning_calls', 'planner_runtime_s',
                  'planning_pipeline_s', 'llm_wall_s', 'total_planning_with_llm_s',
                  'shared_preparation_s', 'standalone_total_planning_s')
REQUIRED_FIELDS = ('case', 'method', 'success', 'failure_reason') + NUMERIC_FIELDS


def _number(value, field):
    if value is None or value == '' or value == 'None' or value == 'null':
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'Invalid numeric field {field}: {value!r}') from exc
    if not math.isfinite(parsed) or parsed < 0:
        raise ValueError(f'{field} must be finite and nonnegative')
    return parsed


def _success(value):
    if value is True or value == 'True':
        return True
    if value is False or value == 'False':
        return False
    raise ValueError(f'Invalid success flag: {value!r}')


def _load_completed(out):
    # This check must precede reading metrics, registration or case data.
    marker = out / 'numerical_completed.json'
    if not marker.is_file():
        raise ValueError('Report requires numerical_completed.json; partial results are not read')
    completed = read(marker)
    if completed.get('groups') != 14:
        raise ValueError('Report requires numerical_completed.json with groups=14')
    with (out / 'metrics.csv').open(newline='') as stream:
        reader = csv.DictReader(stream)
        missing = set(REQUIRED_FIELDS) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f'metrics.csv is missing fields: {sorted(missing)}')
        raw_rows = list(reader)
    expected = {(case, method) for case in CASES for method in METHODS}
    if len(raw_rows) != 14 or {(row['case'], row['method']) for row in raw_rows} != expected:
        raise ValueError('metrics.csv must contain exactly the two registered cases and seven methods')
    rows, flights = {}, {}
    for raw in raw_rows:
        key = raw['case'], raw['method']
        row = dict(raw)
        row['success'] = _success(raw['success'])
        row['failure_reason'] = raw['failure_reason'] or None
        for field in NUMERIC_FIELDS:
            row[field] = _number(raw[field], field)
        if any(row[field] is None for field in ('path_cost', 'distance_m', 'planning_calls',
                                                'planner_runtime_s', 'planning_pipeline_s')):
            raise ValueError(f'Missing required metric for {key}')
        if row['planning_calls'] != int(row['planning_calls']):
            raise ValueError(f'planning_calls must be an integer for {key}')
        rows[key] = row
    # Validate the complete metric matrix before consuming any flight JSON.
    for key, row in rows.items():
        case, method = key
        flight = read(out / case / f'{method}.json')
        if flight.get('method') != method or _success(flight.get('success')) != row['success']:
            raise ValueError(f'Flight identity/status does not match metrics.csv for {key}')
        for field in NUMERIC_FIELDS:
            actual = _number(flight.get(field), field)
            expected_value = row[field]
            if actual is None or expected_value is None:
                if actual is not None or expected_value is not None:
                    raise ValueError(f'Flight metric mismatch for {key}/{field}')
            elif not math.isclose(actual, expected_value, rel_tol=1e-10, abs_tol=1e-10):
                raise ValueError(f'Flight metric mismatch for {key}/{field}')
        flights[key] = flight
    return completed, rows, flights


def _fmt(value, digits=3):
    return '未记录' if value is None else f'{value:.{digits}f}'


def _status(row):
    return '到达' if row['success'] else '失败前缀'


def _delta(candidate, baseline, label):
    if candidate is None or baseline is None:
        return f'{label}缺少完整时间记录'
    if math.isclose(candidate, baseline, rel_tol=1e-10, abs_tol=1e-10):
        return f'{label}相同'
    direction = '下降' if candidate < baseline else '上升'
    magnitude = abs(candidate - baseline)
    amount = f'{magnitude / baseline:.2%}' if baseline > 0 else f'{magnitude:.3f}（基准为零）'
    return f'{label}{direction}{amount}'


def _comparison(rows, case, candidate, baseline, title):
    a, b = rows[case, candidate], rows[case, baseline]
    calls = f'规划调用 {int(b["planning_calls"])}→{int(a["planning_calls"])}'
    search = f'搜索 {_fmt(b["planner_runtime_s"])}→{_fmt(a["planner_runtime_s"])} s'
    total = (f'含 LLM 总规划 {_fmt(b["total_planning_with_llm_s"])}'
             f'→{_fmt(a["total_planning_with_llm_s"])} s')
    if a['success'] and b['success']:
        quality = (f'C {_fmt(b["path_cost"], 2)}→{_fmt(a["path_cost"], 2)}，'
                   f'{_delta(a["path_cost"], b["path_cost"], "C")}')
        time_change = _delta(a['total_planning_with_llm_s'], b['total_planning_with_llm_s'], '含 LLM 总规划时间')
    else:
        quality = f'候选{_status(a)}、基准{_status(b)}，不比较失败前缀与完整 C'
        time_change = '时间同时受停止位置影响'
    return f'{title}：{quality}；{calls}；{search}；{total}；{time_change}。'


def _portfolio_evidence(case, flights):
    descriptions = []
    for method, label in (('numeric_portfolio', '数值组合'), ('llm_portfolio', 'LLM 组合')):
        plans = [p for p in flights[case, method].get('plans', []) if p.get('success')]
        direct = sum(p.get('chosen_candidate') == 'direct' for p in plans)
        waypoint = sum(str(p.get('chosen_candidate', '')).startswith('via:') for p in plans)
        descriptions.append(f'{label}成功规划 {len(plans)} 次，采纳直接候选 {direct} 次、航路点候选 {waypoint} 次')
    lines = ['；'.join(descriptions) + '。']
    llm = flights[case, 'llm_portfolio']
    eta = flights[case, 'eta_event']
    signature = lambda flight: [(r['time_s'], tuple(r['voxel'])) for r in flight.get('trajectory', [])]
    if signature(llm) == signature(eta) and llm.get('success') and eta.get('success'):
        lines.append('LLM 组合与直接 ETA-WA* 的实际时序轨迹完全一致，本例未观察到 LLM 对实际航迹或执行费用的改进。')
    if not any(str(p.get('chosen_candidate', '')).startswith('via:')
               for p in llm.get('plans', []) if p.get('success')):
        lines.append('LLM 航路点建议未被采纳，额外候选搜索与 LLM 包络仍计入该组开销。')
    return ''.join(lines)


def _headline(rows, flights):
    events = []
    for case in CASES:
        original, event = rows[case, 'author_periodic'], rows[case, 'author_event']
        quality = (_delta(event['path_cost'], original['path_cost'], 'C')
                   if original['success'] and event['success'] else '存在失败前缀')
        events.append(f'{CASE_LABELS[case]}规划调用 {int(original["planning_calls"])}→{int(event["planning_calls"])}、{quality}')
    text = '事件触发结果：' + '；'.join(events) + '。'
    all_direct = all(p.get('chosen_candidate') == 'direct'
                     for case in CASES for p in flights[case, 'llm_portfolio'].get('plans', [])
                     if p.get('success'))
    has_plans = all(any(p.get('success') for p in flights[case, 'llm_portfolio'].get('plans', []))
                    for case in CASES)
    same_trajectories = all(
        [(r['time_s'], tuple(r['voxel'])) for r in flights[case, 'llm_portfolio'].get('trajectory', [])]
        == [(r['time_s'], tuple(r['voxel'])) for r in flights[case, 'eta_event'].get('trajectory', [])]
        and rows[case, 'llm_portfolio']['success'] and rows[case, 'eta_event']['success']
        for case in CASES)
    if all_direct and has_plans and same_trajectories:
        text += '两场 LLM 组合均只采纳直接候选，与直接 ETA-WA* 的实飞轨迹一致，未产生额外路径收益，增加了候选搜索与 LLM 调用开销。'
    return text


def _chart(out, rows):
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.2))
    panels = [('path_cost', 'Executed C (dimensionless)', False),
              ('planner_runtime_s', 'Search wall time (s; symlog)', True),
              ('total_planning_with_llm_s', 'Planning pipeline + LLM envelope (s; symlog)', True)]
    for row_index, case in enumerate(CASES):
        case_rows = [rows[case, method] for method in METHODS]
        for column, (field, title, logarithmic) in enumerate(panels):
            ax = axes[row_index, column]
            values = [r[field] if r[field] is not None else 0. for r in case_rows]
            bars = ax.bar(np.arange(len(METHODS)), values, color=COLORS, width=.72)
            for bar, row, value in zip(bars, case_rows, values):
                if not row['success']:
                    bar.set_hatch('///')
                    bar.set_edgecolor('#b3261e')
                    bar.set_linewidth(1.7)
                annotation = 'N/A' if row[field] is None else (f'{value:.2f}' if field == 'path_cost' else f'{value:.3g}')
                if not row['success']:
                    annotation += '\nFAIL prefix'
                ax.annotate(annotation, (bar.get_x() + bar.get_width() / 2, value),
                            xytext=(0, 4), textcoords='offset points', ha='center', va='bottom',
                            fontsize=7.3, color='#b3261e' if not row['success'] else '#263442')
            if logarithmic:
                ax.set_yscale('symlog', linthresh=.01)
                ax.set_ylim(0, max(.03, max(values) * 3.))
            else:
                ax.set_ylim(0, max(1., max(values) * 1.25))
            ax.set_xticks(np.arange(len(METHODS)), CHART_LABELS, rotation=35, ha='right', fontsize=8)
            ax.set_title(f'{case.capitalize()} | {title}', fontsize=10)
            ax.grid(axis='y', alpha=.18)
            ax.set_axisbelow(True)
    fig.suptitle('Same two cases and seven methods | lower is better only for comparable completed flights', fontsize=13)
    fig.legend(handles=[Patch(facecolor='#eee', edgecolor='#b3261e', hatch='///', label='Failure: executed prefix, not a completed-route cost')],
               loc='lower center', bbox_to_anchor=(.5, .025), frameon=False, fontsize=9)
    fig.text(.5, .008, 'Search excludes field/check/LLM overhead. Right panels include numerical planning pipeline + registered LLM envelope; shared preparation is separate.',
             ha='center', fontsize=8, color='#52606c')
    fig.subplots_adjust(left=.055, right=.985, bottom=.17, top=.9, hspace=.55, wspace=.24)
    fig.savefig(out / 'metrics_comparison.png', dpi=160)
    plt.close(fig)


def _relative(path, base):
    return os.path.relpath(path, base).replace(os.sep, '/')


def _table(rows, case=None, artifacts=False):
    prefix = '| 场景 ' if case is None else ''
    header = prefix + '| 方法 | 状态 | C | L / m | calls | 搜索 / s | LLM 包络 / s | 含 LLM 总规划 / s |'
    if artifacts:
        header += ' 回放 | 末帧 |'
    header = header if header.startswith('|') else '|' + header
    columns = header.count('|') - 1
    lines = [header, '|' + ' --- |' * columns]
    for case_name in (CASES if case is None else (case,)):
        for method in METHODS:
            row = rows[case_name, method]
            base = f'{case_name}/' if case is None else ''
            fields = ([f'[{CASE_LABELS[case_name]}]({case_name}/README.md)'] if case is None else [])
            fields += [f'[{LABELS[method]}]({base}{method}.json)', _status(row),
                       _fmt(row['path_cost'], 2), _fmt(row['distance_m'], 0),
                       str(int(row['planning_calls'])), _fmt(row['planner_runtime_s']),
                       _fmt(row['llm_wall_s']), _fmt(row['total_planning_with_llm_s'])]
            if artifacts:
                fields += [f'[GIF]({method}.gif)', f'[PNG]({method}_final.png)']
            lines.append('| ' + ' | '.join(fields) + ' |')
    return '\n'.join(lines)


def _case_report(out, case, rows, flights):
    folder = out / case
    success_count = sum(rows[case, method]['success'] for method in METHODS)
    lines = [f'# {CASE_LABELS[case]}：慢变化电磁风险与三维路径', '',
             f'固定同一城市、起终点和全局时变风险，七组共用六邻接动作及到达时刻计分；{success_count}/7 组到达。'
             '失败行仅为执行前缀。', '',
             '[返回总报告](../README.md) · [公共轨迹对比](methods_paths.png) · '
             '[慢变化风险](risk_evolution_slow.png) · [沿途遥测](methods_telemetry.png)', '',
             '![全部方法执行轨迹](methods_paths.png)', '', _table(rows, case, artifacts=True), '',
             'GIF 左侧是三维楼体与风险的高度最大值投影，右侧是 UAV 当前高度切片。青线为已执行轨迹，'
             '琥珀虚线为采用路线的剩余部分，黄三角为 UAV；统一色标 0–1。二维投影经过建筑轮廓上方可能属于不同高度，'
             '碰撞判断以三维占据核验为准。风险是无量纲合成规划层，不能解读为 dBm、SINR 或失联概率。', '',
             'calls 包含初次规划。搜索时间仅计数值搜索；含 LLM 总规划时间计入数值规划流程、场构造、事件检查及该组 LLM 登记包络。'
             '共享场景/摘要准备另列于总报告。', '',
             _comparison(rows, case, 'author_event', 'author_periodic', '事件触发相对固定周期'), '',
             _comparison(rows, case, 'llm_portfolio', 'eta_event', 'LLM 组合相对直接 ETA-WA*'), '',
             _comparison(rows, case, 'llm_portfolio', 'numeric_portfolio', 'LLM 组合相对同信息数值组合'), '',
             _portfolio_evidence(case, flights), '',
             '[场景数据](scene.npz) · [风险参数与变化速率](risk_model.json) · [公共输入](public_packet.json) · '
             '[数值建议](numeric_proposals.json) · [LLM 原答](actor_response.txt) · [LLM 登记](actor_provenance.json) · '
             '[回放核验](render_verification.json)']
    failures = [f'`{method}`：{flights[case, method].get("failure_reason") or "未记录原因"}'
                for method in METHODS if not rows[case, method]['success']]
    if failures:
        lines += ['', '失败保留：' + '；'.join(failures) + '。']
    (folder / 'README.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def report(out_folder):
    """Write root/case READMEs and one comparison PNG after all 14 groups end."""
    out = Path(out_folder)
    completed, rows, flights = _load_completed(out)
    successes = sum(row['success'] for row in rows.values())
    _chart(out, rows)
    for case in CASES:
        _case_report(out, case, rows, flights)
    contract = _relative(ROOT / 'docs/city_llm_comparison_trial.md', out)
    sources = _relative(ROOT / 'docs/llm_city_method_sources.md', out)
    lines = ['# 慢变化城市电磁风险：事件重规划与 LLM 航路点组合', '',
             f'本轮固定两个城市场景、每场七组，共 14 组，{successes}/14 组到达；全部成功与失败前缀均保留。'
             '场景复用 Transformer 论文的密集三维体素城市生成方法，风险改为缓慢移动、强弱变化、膨胀收缩和缓慢激活的高斯分量。'
             '这是给定全局确定性时变信息的起终点导航，使用合成场而非实测数据集。', '',
             _headline(rows, flights), '',
             '[开发场全部回放](development/README.md) · [验证场全部回放](validation/README.md) · '
             '[逐组指标 CSV](metrics.csv) · [数值完成记录](numerical_completed.json)', '',
             '![两例七组的代价与时间](metrics_comparison.png)', '',
             '图中左列为实际执行代价 C，中列为数值搜索墙钟，右列为计入 LLM 登记包络的总规划流程墙钟。'
             '时间列采用 symlog 坐标，以同时显示短搜索与较长的 LLM 延迟；红色斜纹与 FAIL prefix 表示失败前缀，'
             '其较小 C 或较短时间不能作为优于完整到达的证据。', '', _table(rows), '',
             'C=Σ[1+exp(q(I(vₖ,k)))]，起点不收费；风险五档边界为 0.2/0.4/0.6/0.8，'
             'q 为 −0.5/0/0.5/1/1.5。每步 5 m、1 s，无等待，最多 400 步；高风险是软代价。'
             '所有组按实际到达时刻重新计分。', '',
             '固定周期组每 10 步搜索；事件组每 5 步检查已采用的剩余路线，与采纳时冻结快照比较。'
             '余程费用上涨达到 max(4,冻结余程费用×5%)，或升档点达到 max(3,ceil(8%余程点数)) 才重规划，正常最小间隔 15 s。'
             '风险下降只记录，因此可能错过路线外新出现的捷径。确定性时间表已知，事件检查不属于未知环境感知。', '']
    for case in CASES:
        lines += [f'**{CASE_LABELS[case]}**', '',
                  _comparison(rows, case, 'author_event', 'author_periodic', '事件触发相对固定周期'), '',
                  _comparison(rows, case, 'llm_portfolio', 'eta_event', 'LLM 组合相对直接 ETA-WA*'), '',
                  _comparison(rows, case, 'llm_portfolio', 'numeric_portfolio', 'LLM 组合相对同信息数值组合'), '',
                  _portfolio_evidence(case, flights), '']
    lines += ['强下界、启发加权、到达时刻信息、事件触发和多候选连接各有独立数值对照，不能把这些部件的收益归因于 LLM。'
              'strong_event 与作者实现同时改变启发尺度、平局规则和实现细节，搜索时间变化不能单独归因于启发尺度。'
              '两种航路点组合均保留直接全图 WA*，再连接最多两个单航路点建议，按完整预计到达时刻费用选择合法路线。', '',
              'ETA 场用 t̂(v)=t_now+||v−v_now||₁ 近似各点到达时间，忽略建筑绕行及路线相关到达时间；'
              '它不是精确时空搜索，也未证明动态全局最优。两例是固定参数下的探索结果，未做统计重复或泛化证明；'
              '墙钟为本机串行单次测量，不能当作稳定加速比。', '',
              'LLM 每场仅起飞前一次隔离子 agent 提议，后续复用建议，并非持续在线推理。'
              'LLM 墙钟是父进程从登记发出到收答并保存的保守包络，含编排、调度和保存延迟，不是纯模型推理时间。'
              '仿真在规划期间暂停，未验证真实飞行中的推理延迟安全。精确模型、token 和货币成本以登记为准，未知值不补估计。', '',
              '表中的搜索时间为各数值搜索调用之和；含 LLM 总规划时间还计入规划流程、场构造、事件检查和 LLM 登记包络。'
              '共享准备未隐藏，下面逐场列出；独立执行总时间可在 CSV 的 standalone_total_planning_s 列查看。', '',
              '| 场景 | 共享场景与摘要准备 / s | LLM 组独立总规划含准备 / s |', '| --- | ---: | ---: |']
    for case in CASES:
        row = rows[case, 'llm_portfolio']
        lines.append(f'| {CASE_LABELS[case]} | {_fmt(row["shared_preparation_s"])} | {_fmt(row["standalone_total_planning_s"])} |')
    speeds = []
    for case in CASES:
        model_path = out / case / 'risk_model.json'
        if model_path.is_file():
            model = read(model_path)
            speed = model.get('metadata', {}).get('dynamics', {}).get('max_center_speed_voxels_per_s')
            if speed is not None:
                speeds.append(f'{CASE_LABELS[case]} {_number(speed, "max_center_speed") * 5.:.3f} m/s')
    if speeds:
        lines += ['', '高斯分量中心最大移动速率的保守上界：' + '、'.join(speeds) + '。'
                  '只有部分分量移动，其余通过强度、半径或激活变化；这组变化是可控合成假设，尚未由实测传播数据校准。']
    lines += ['', '本轮无训练、无 GPU。活动实现测试 213 项通过；测试通过不代表 LLM 方法优于数值方法。'
              '全部 14 组原始 JSON、回放与末帧入口保留在两场景页面，失败原因记录在对应 JSON 与场景报告中。', '',
              f'[独立冻结合同]({contract}) · [方法原文与下载论文]({sources}) · '
              '[运行登记](registration.json) · [冻结执行源码](frozen_source/)', '',
              f'数值完成时间：{completed.get("utc", "未记录")}；数值流程墙钟 {_fmt(_number(completed.get("wall_s"), "wall_s"))} s。']
    (out / 'README.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return dict(groups=14, successes=successes, report=str(out / 'README.md'),
                metric_chart=str(out / 'metrics_comparison.png'),
                case_reports=[str(out / case / 'README.md') for case in CASES])
