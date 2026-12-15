"""Read archived flights for a separate, immutable replay and memory study."""
import re
from statistics import mean

from .contour_replay import CURRENT_TITLES, PREVIOUS_TITLES, gif_name, render
from .contour_trial import ARMS, CASES, PARENT, PROBES, check_field
from .fork_trial import audit
from .io import ROOT, digest, read, write
from .point_flight import BASE


def verified_inputs(source):
    registration = read(source/'registration.json')
    scores = read(source/'audit.json')['cases']
    hashes = {}
    for rel, sha in registration['files'].items():
        if digest((source/'frozen'/rel).read_bytes()) != sha:
            raise ValueError(f'changed archive {rel}')
    for name in ('contour_bank', 'point_belief', 'radio_world', 'cooperative', 'fork_planner'):
        rel = f'src/uav_em/{name}.py'
        if digest((ROOT/rel).read_bytes()) != registration['files'][rel]:
            raise ValueError(f'estimator or simulation changed {rel}')
    for rel, sha in registration['archived'].items():
        if digest((PARENT/rel).read_bytes()) != sha:
            raise ValueError(f'changed flight {rel}')
    for case in CASES:
        folder = source/case
        public, spec = (read(folder/filename) for filename in ('layout.json','private.json'))
        if [digest(public), digest(spec)] != registration['inputs'][case]:
            raise ValueError(f'changed environment {case}')
        for arm in ARMS + (('guided',) if case in PROBES else ()):
            if audit(folder/arm, public, spec) != scores[case][arm]:
                raise ValueError(f'flight audit mismatch {case}/{arm}')
            path = folder/arm/'flight.json'
            hashes[str(path.relative_to(source))] = digest(path.read_bytes())
    return dict(source=source.name, registration=digest((source/'registration.json').read_bytes()),
                audit=digest((source/'audit.json').read_bytes()), flights=hashes,
                previous=PARENT.name, archived=registration['archived'])


def render_all(source, dest, manifest):
    index = ['# 双图回放', '', '[读图与逐步计算](../../../docs/contour_walkthrough.md)',
             '', '左图为真实总干扰，供事后检查。右图白线对应超过 −80 dBm 的估计概率 20%、50%、80%。彩色小点保留各次实测功率，金线为选中路线，紫色虚线为代表性备选。',
             '', 'A 原走北侧，B 原走南侧。front 表示主源靠近原通道，other 靠近对侧，quiet 表示两台源都较弱。表中数值是实际全程 T + I，单位为秒。', '']
    for previous, names in [(False, CURRENT_TITLES), (True, PREVIOUS_TITLES)]:
        base = PARENT if previous else source
        out = dest/'previous' if previous else dest
        flights = manifest['archived' if previous else 'flights']
        index.extend(['## 历史对照' if previous else '## 多形状等效源', '',
                      '| 方法 | ' + ' | '.join(CASES) + ' |',
                      '|---|' + '---|'*len(CASES)])
        for arm, title in names.items():
            cells = []
            for case in CASES:
                rel = f'{case}/{arm}/flight.json'
                if rel not in flights:
                    cells.append('未运行')
                    continue
                metric = read(base/rel)['metrics']
                label = f"{metric['T_I']:.2f}" if metric['arrived'] else '未到达'
                path = (out/case/arm/gif_name(arm,previous)).relative_to(dest)
                cells.append(f'[{label}]({path.as_posix()})')
            index.append('| '+title+' | '+' | '.join(cells)+' |')
        index.append('')
        for case in CASES:
            sources = [base/case/arm for arm in names if f'{case}/{arm}/flight.json' in flights]
            render(read(source/case/'layout.json'), read(source/case/'private.json'),
                   sources, out/case, previous)
    with (dest/'README.md').open('x', encoding='utf-8') as stream:
        stream.write('\n'.join(index))


def compare(source):
    records = {}
    archived = read(source/'audit.json')['forecasts']
    for case in CASES:
        folder = source/case
        flight = read(folder/'blend/flight.json')
        old = read(PARENT/case/'radial/flight.json')
        if flight['executed'] != old['executed']:
            raise ValueError(f'different tracks {case}')
        scores = check_field(read(folder/'layout.json'), read(folder/'private.json'),
                             flight, include_radial=True)
        if [s for s in scores if s['method'] in ('gp','bank')] != archived[case]:
            raise ValueError(f'cannot reproduce archived forecasts {case}')
        records[case] = scores
    summary = []
    for horizon in (0.,3.):
        for method in ('gp','radial','radial_sd','bank'):
            rows = [s for c in records.values() for s in c
                    if s['method']==method and s['horizon']==horizon]
            iou = [s['iou'] for s in rows if s['iou'] is not None]
            summary.append(dict(horizon=horizon, method=method, n=len(rows),
                                brier=mean(s['brier'] for s in rows), n_iou=len(iou),
                                iou=mean(iou) if iou else None))
    print(summary)
    return dict(summary=summary, cases=records)


def run(source_id, run_id, stage):
    if not all(re.fullmatch('[a-zA-Z0-9_-]+', name) for name in (source_id, run_id)):
        raise ValueError('invalid directory name')
    source, dest = BASE/source_id, BASE/run_id
    manifest = verified_inputs(source)
    if stage == 'render':
        dest.mkdir()
        write(dest/'inputs.json', manifest)
        render_all(source, dest, manifest)
    elif stage in ('memory','compare'):
        if read(dest/'inputs.json') != manifest:
            raise ValueError('different inputs from replay')
        if stage == 'memory':
            from .contour_memory import study
            write(dest/'memory.json', study(source))
        else:
            write(dest/'compare.json', compare(source))
    else:
        raise ValueError(stage)
