"""Original 800x600 layout, saved-record adapter; no simulation or fitting."""
from copy import deepcopy
from pathlib import Path
import re,json,hashlib
from .io import wire
ROOT=Path(__file__).resolve().parents[2]
SCRIPT=Path(__file__).with_name('replay.js')
def parse_page(path):
    text=Path(path).read_text(encoding='utf-8')
    def payload(name):
        match=re.search(r'<script[^>]*\bid="'+re.escape(name)+r'"[^>]*>(.*?)</script>',text,re.S)
        if not match:raise ValueError('original replay is missing '+name)
        return json.loads(match[1])
    return text,payload('data'),payload('decision-data')


def original_style(page):
    match=re.search(r'<style>(.*?)</style>',page,re.S)
    if not match:raise ValueError('original CSS missing')
    return match[1]


def render(data,decisions,equivalents,*,css,title,navigation,current,role):
    options=''.join(f'<option value="{key}">{name}</option>' for key,name in data['labels'].items())
    cases=''.join(f'<option value="{file}"'+(' selected' if file==current else '')+f'>{name}</option>' for name,file in navigation)
    payload=dict(data=data,decisions=decisions,equivalents=equivalents,role=role)
    extra='''
.timeline-box{position:relative;flex:1;min-width:200px;padding-bottom:16px}.timeline-box input{width:100%;margin:0}
#event-markers{position:absolute;left:8px;right:8px;bottom:0;height:16px}#event-markers button{position:absolute;transform:translateX(-50%);min-height:14px;width:14px;height:14px;padding:0;border-radius:50%;background:#ce5269;border:2px solid #fff;box-shadow:0 0 0 1px #9a3d2a;font-size:0}
#event-markers button[data-current=true]{background:#ffd169;box-shadow:0 0 0 2px #9a3d2a}.keys{margin-top:14px}
.panels figure h2{display:flex;align-items:center;gap:10px;flex-wrap:wrap}.equivalent-panel{margin-top:20px}.equivalent-panel select{font-size:14px;min-height:30px}.badge{font-size:12px;font-weight:400;color:#405553}
'''
    return '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>'''+title+'''</title><style>'''+css+extra+'''</style><main>
<header><h1>整程改路双图回放</h1><label>场景 <select id="scenario">'''+cases+'''</select></label></header>
<div class="controls"><label>飞行 <select id="arm">'''+options+'''</select></label>
<button type="button" id="play" aria-label="播放" title="播放">▶</button><button type="button" id="previous" aria-label="上一预警" title="上一预警">‹</button><button type="button" id="next" aria-label="下一预警" title="下一预警">›</button>
<div class="timeline-box"><input type="range" id="timeline" min="0" value="0" aria-label="飞行时间"><div id="event-markers"></div></div><output id="time"></output>
<label>右图 <select id="layer"><option value="mean">功率估计</option><option value="std">后验标准差</option></select></label>
<label>候选快照 <select id="decision-time"></select></label><label>预览路线 <select id="decision-route"></select></label>
<label><input id="points-layer" type="checkbox" checked>提议路点</label>'''+('<label><input id="graph-layer" type="checkbox" checked>主分岔图</label>' if data.get('branch_graph') else '')+'''<label><input id="candidate-layer" type="checkbox"'''+(' checked' if data.get('few_candidate_lines',True) else '')+'''>候选连线</label></div>
<div class="stats" id="stats"></div>
<div class="keys"><span>功率 −105 <i class="scale"></i> −65 dBm</span><span class="tx">✚ 真实源</span><span><i class="dot"></i>点测</span><span><i class="solid"></i>已飞</span><span><i class="dash" style="border-color:#007c83"></i>未飞路线</span><span>● 预警触发</span><span><i class="dot" style="background:#ffd169"></i>提议路点</span><span><i class="unknown"></i>GP未支持</span></div>
<div class="panels"><figure><h2>逐时真场 · 事后观察</h2><canvas id="truth" width="800" height="600" aria-label="真实场、真实源与已飞轨迹"></canvas></figure>
<figure><h2>GP 与候选余程 · 仅当时信息</h2><canvas id="belief" width="800" height="600" aria-label="因果GP、预警位置与分岔路点"></canvas></figure></div>
<div class="panels equivalent-panel"><figure><h2>等效源世界 <select id="world"></select><span id="world-kind" class="badge"></span></h2><canvas id="equivalent" width="800" height="600" aria-label="互斥等效源假设与相同路线"></canvas></figure></div>
</main><script type="application/json" id="replay-data">'''+wire(payload).decode().replace('<','\\u003c')+'''</script><script>'''+SCRIPT.read_text()+'''</script></html>'''


def trim_recorded_route(route, distance, position):
    """Advance on an already committed polyline; never plan or use future frames."""
    import math
    remaining=max(0.,float(distance))
    for index,(a,b) in enumerate(zip(route,route[1:])):
        length=math.dist(a,b)
        if remaining<length-1e-8:
            expected=[a[i]+remaining/length*(b[i]-a[i]) for i in (0,1)]
            if math.dist(expected,position)>1e-5:raise ValueError('recorded route/frame mismatch')
            return [list(position),*deepcopy(route[index+1:])]
        remaining-=length
    if math.dist(route[-1],position)>1e-5:raise ValueError('recorded goal/frame mismatch')
    return [list(position)]


def p4_record(records):
    first=next(iter(records.values()));public=first['public'];grid=deepcopy(public['grid'])
    grid.update(start=public['start'],goal=public['goal'],obstacles=public['obstacles'],buildings=[])
    arms={};decisions={};equivalents={};labels={}
    for arm,r in records.items():
        frames=[];events=[];snapshots=[];points=deepcopy(r['observations']);warnings={w['t']:w for w in r['warnings']}
        # The precommitted public route in P4's frozen mission.py.
        nominal=[[10.,50.],[16.,57.],[26.,57.],[46.,60.],[64.,60.],[110.,50.]]
        distance_at={f['t']:f['flown_m'] for f in r['frames']}
        for frame in r['frames']:
            prior=[e for e in r['events'] if e['t']<=frame['t']];event=prior[-1] if prior else None
            route=next(c['xy'] for c in event['candidates'] if c['id']==event['selected']) if event else nominal
            route=trim_recorded_route(route,frame['flown_m']-(distance_at[event['t']] if event else 0.),frame['xy'])
            warning=warnings.get(frame['t']);alert=None if warning is None else dict(active=warning['event'],state=' / '.join(warning['reasons']),evidence=dict(review=warning['event'],reason=' / '.join(warning['reasons'])))
            frames.append(dict(t=frame['t'],xy=frame['xy'],flown_m=frame['flown_m'],moved=[frame['xy']],remaining=route,
                prefix_size=sum(p['time_seconds']<=frame['t'] for p in points),measured_dbm=frame['measured_dbm'],
                gp=dict(dbm=frame['gp']['dbm'],std_db=frame['gp']['std'],support=[0 if s else 2 for s in frame['gp']['support']]),alert=alert))
        for event in r['events']:
            vertices=[];edges=[];seen=set()
            for branch in event['proposal'].get('raw_branches',event['proposal'].get('branches',[])):
                for point in branch['waypoints_m']:
                    if point not in vertices:vertices.append(point)
            routes=[]
            for c in event['candidates']:
                route=dict(id=c['id'],xy=c['xy'],travel_s=c['travel_s'],total=c['proxy'],waypoints=[vertices.index(p) for p in c['xy'][1:-1] if p in vertices])
                routes.append(route)
                for a,b in zip(c['xy'],c['xy'][1:]):
                    key=tuple(sorted((tuple(a),tuple(b))))
                    if key not in seen:edges.append([a,b]);seen.add(key)
            snapshots.append(dict(t=event['t'],routes=routes,vertices=vertices,edges=edges,selected=event['selected']))
            events.append(dict(t=event['t'],selected=event['selected'],controller=arm))
        distance_objective='L_plus_power_ds' in r['metrics']
        arms[arm]=dict(log=dict(frames=frames,points=points,decisions=events),evaluation=dict(metrics=dict(r['metrics'],
            display_objective='L+∫Pds' if distance_objective else 'T+I',
            display_value=r['metrics']['L_plus_power_ds'] if distance_objective else r['metrics']['T_plus_I']),trajectory=[dict(dbm=f['truth_grid'],sources=f['sources']) for f in r['frames']]))
        decisions[arm]=snapshots;labels[arm]=public['labels'][arm]
        equivalents[arm]=[dict(t=e['t'],worlds=[dict(theta=w['parameters'],fitness=w['fitness']) for w in e['worlds']]) for e in r['events']]
    return dict(grid=grid,arms=arms,labels=labels,few_candidate_lines=False),decisions,equivalents
