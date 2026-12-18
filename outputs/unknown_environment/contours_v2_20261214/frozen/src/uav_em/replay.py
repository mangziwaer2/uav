"""Saved-record replay and complete-candidate audit; never flies or calls models."""
from pathlib import Path
from copy import deepcopy
import math,json
from . import replay_layout as view
from . import world_planner as core
from . import branch_operator as graph
from .io import ROOT,read,wire,digest
from .link import SINRLink
from .power import canonical_history

def script():
 s=view.SCRIPT.read_text()
 s=s.replace('W${i+1} · ${w.theta?.[0]??w.parameters.length} 峰','${w.label}')
 s=s.replace('function bases(world,t){','function bases(world,t){\n if(world.model)return [];')
 s=s.replace('function equivalentPower(world,t){','''function equivalentPower(world,t){
 if(world.model){
  const values=[];
  for(let row=0;row<grid.rows;row++)for(let col=0;col<grid.cols;col++){
   const x=col*grid.spacing,y=row*grid.spacing;
   const cells=world.model.leaves.filter(c=>x>=c.bounds[0]&&x<=c.bounds[2]&&y>=c.bounds[1]&&y<=c.bounds[3]);
   cells.sort((a,b)=>(a.bounds[2]-a.bounds[0])*(a.bounds[3]-a.bounds[1])-(b.bounds[2]-b.bounds[0])*(b.bounds[3]-b.bounds[1]));
   let value=cells.length?(world.view==='risk'?cells[0].risk_dbm:cells[0].mean_dbm):null;
   const f=world.model.forecast;
   if(value!==null&&f){
    const p=world.model.parameters,dt=t-f.issued_s;
    const power=lead=>{let total=1e-10;for(let j=0;j<2;j++){
     const k=j*6,m=f.motion[j],dx=x-p[k]-lead*m[0],dy=y-p[k+1]-lead*m[1],c=Math.cos(p[k+4]),s=Math.sin(p[k+4]);
     const u=c*dx+s*dy,v=-s*dx+c*dy;
     total+=10**((p[k+5]+lead*m[2])/10)*Math.exp(-.5*((u/p[k+2])**2+(v/p[k+3])**2));
    }return 10*Math.log10(total);};
    value+=Math.max(-12,Math.min(12,power(dt)-power(0)))+(world.view==='risk'?Math.max(0,dt)*f.settings.risk_growth_dbps:0);
   }
   values.push(value);
  }return values;
 }''')
 s=s.replace('heat(equivalent,equivalentPower(world,frame.t));endpoints(equivalent);','''const values=equivalentPower(world,frame.t);
    heat(equivalent,values.map(v=>v===null?-105:v));
    if(world.model)for(const cell of world.model.leaves){
      const [x0,y0,x1,y1]=cell.bounds,[px,py]=xy(equivalent,[x0,y1]),[qx,qy]=xy(equivalent,[x1,y0]);
      equivalent.strokeStyle=cell.support==='GP_supported'?"rgba(255,225,150,.45)":"rgba(220,233,234,.25)";equivalent.lineWidth=1;equivalent.strokeRect(px,py,qx-px,qy-py);
      if(cell.support!=='GP_supported'){
       equivalent.save();equivalent.beginPath();equivalent.rect(px,py,qx-px,qy-py);equivalent.clip();equivalent.strokeStyle="rgba(225,240,245,.25)";
       for(let off=-(qy-py);off<qx-px;off+=22){equivalent.beginPath();equivalent.moveTo(px+off,qy);equivalent.lineTo(px+off+qy-py,py);equivalent.stroke();}equivalent.restore();
      }
    }
    endpoints(equivalent);''')
 s=s.replace('当时决策实际保存','模型条件表示 · 斜线为含外推假设')
 s=s.replace(' · t=${fmt(worldSnapshot.t,1)} s · fitness',' · 生成${fmt(worldSnapshot.t,1)}s / 年龄${fmt(frame.t-worldSnapshot.t,1)}s · fitness')
 s=s.replace('worldGrid:world?equivalentPower(world,frame.t):null,','worldGrid:world?equivalentPower(world,frame.t):null,worldView:world?.view??null,worldID:world?.id??null,leafCount:world?.model?.leaves?.length??0,assumptionLeafCount:world?.model?.leaves?.filter(c=>c.support!=="GP_supported").length??0,worldKind:world?.kind??null,')
 s=s.replace('configure(0);','const requestedArm=new URLSearchParams(location.search).get("arm");if(requestedArm&&arms[requestedArm])arm.value=requestedArm;configure(0);')
 s=s.replace('const stops={arrived:', 'const stops={link_lost:"SINR失联",policy_incomplete:"模型事件未完成",resource_or_tool_failure:"工具/资源停止",arrived:')
 s=s.replace('const events=warningEvents(mode);','byId("stats").textContent+=` · 回放真值SINR ${fmt(frame.actual_SINR_db,2)} dB${metrics.regression_only?" · 仅回归，不启失联":(" · SINR<"+(metrics.minimum_SINR_db??0)+"失联")}`;\n  const events=warningEvents(mode);')
 s=s.replace('worldKind:world?.kind??null,','worldKind:world?.kind??null,actualSINR:frame.actual_SINR_db??null,')
 s=s.replace('${snapshot.selected_by==="llm"?"LLM":"数值"}选 R${snapshot.selected}','${snapshot.selected_by==="llm"?"LLM":"数值"}选 ${snapshot.decision_alias??("R"+snapshot.selected)}')
 s=s.replace('8B选路理由','LLM选路理由')
 return s

def records(folder):
    result={};hashes={}
    folder=Path(folder)
    manifest=read(folder/'replay_inputs.json') if (folder/'replay_inputs.json').exists() else None
    sources=[(alias,entry['label'],folder/name) for alias,entry in manifest.items() for name in entry['files']] if manifest else [(None,None,p) for p in sorted((folder/'flights').glob('*.json'))]
    for alias,label,path in sources:
        value=read(path);key=alias or value['arm']
        if alias:value['public']['labels'][alias]=label
        result.setdefault(value['case'],{})[key]=value;hashes[str(path)]=digest(path.read_bytes())
    if not result:raise ValueError('no saved flights')
    return result,hashes

def audit(values):
    events=routes=0
    for arms in values.values():
        for r in arms.values():
            reference=SINRLink(**r['link']).reference
            for e in r['events']:
                history=[p for p in r['observations'] if p['time_seconds']<=e['t']]
                assert digest(history)==e['history_sha256'] and e['warning']['event']
                relative=[dict(position_m=p['position_m'],time_seconds=p['time_seconds'],interference_margin_db=reference.to_margin(p['interference_dbm'])) for p in history]
                price=core.WorldPricing(canonical_history(relative,reference),e['t'],e['state']['position_m'],e['state']['flown_m'],e['incumbent_m'],worlds=e['adaptive_worlds'] if e.get('source_worlds_used_for_routing',True) else [],
                    objective='distance_power' if e['candidates'][0].get('objective_unit')=='m' else 'time_power')
                for candidate in e['candidates']:
                    description=price.describe(candidate['xy'])
                    assert math.isfinite(description['proxy']) and abs(description['proxy']-candidate['proxy'])<1e-6
                    routes+=1
                assert e['selected']==e['selection']['route_id'] and e['no_numerical_model_fallback']
                events+=1
    return dict(status='passed',events=events,complete_route_reprices=routes,truth_queries=0,model_calls=0,new_source_fits=0)

def export(folder,out=None):
    folder=Path(folder);out=Path(out) if out else folder.with_name(folder.name+'_review')
    if (folder/'raw_evidence.tar.xz').exists() and out.exists():raise RuntimeError('sealed delivery: use existing replay, or a new audit output directory')
    out.mkdir(parents=True,exist_ok=True)
    values,hashes=records(folder);js=script();pages={};metrics={}
    css=view.original_style(view.parse_page(ROOT/'assets/replay_reference/replay (1).html')[0])
    nav=[(scene,'index.html' if i==0 else scene+'.html') for i,scene in enumerate(values)]
    for i,(scene,arms) in enumerate(values.items()):
        plotted=deepcopy(arms)
        for r in plotted.values():
            shift=-SINRLink(**r['link']).interference_limit_dbm-70.
            for p in r['observations']:p['interference_dbm']+=shift
            for f in r['frames']:f['truth_grid']=[v+shift for v in f['truth_grid']]
        labels={a:r['public']['labels'].get(a,a) for a,r in arms.items()}
        for r in plotted.values():r['public']['labels']=labels
        data,decisions,equivalents=view.p4_record(plotted)
        data.update(branch_graph=True,no_equivalent_arms=[a for a,r in arms.items() if not any(e['adaptive_worlds'] for e in r['events'])],warning_marks={a:[dict(t=w['t']) for w in r['warnings'] if w['event']] for a,r in arms.items()})
        for arm,r in arms.items():
            data['arms'][arm]['evaluation']['metrics']['minimum_SINR_db']=r['link']['minimum_sinr_db']
            for f,original in zip(data['arms'][arm]['log']['frames'],r['frames']):f['actual_SINR_db']=original['actual_SINR_db']
            equivalents[arm]=[]
            for snap,e in zip(decisions[arm],r['events']):
                nodes={graph._key(n['xy']):n for n in e['graph']['nodes']};chosen=set(e['proposal']['node_decision'].get('node_ids',[]))
                chosen.update(n['id'] for n in e['proposal']['node_decision'].get('new_nodes',[]))
                model=e.get('nodes_proposed_by',e['selected_by'])=='llm'
                action=e['selection'].get('actual_model_action',e['selection'])
                snap.update(graph=e['graph'],selected_by=e['selected_by'],common_window_s=e['common_window_s'],vertex_labels=[nodes[graph._key(p)]['id']+'·'+nodes[graph._key(p)].get('group_id','') for p in snap['vertices']],vertex_origins=['llm' if model and nodes[graph._key(p)]['id'] in chosen else 'numeric' for p in snap['vertices']],decision_reason=action.get('reason'),reason_evidence=[str(action)],decision_alias=(str(action['route_id'])+'（R'+str(e['selected'])+'）') if e['selection'].get('actual_model_action') else 'R'+str(e['selected']))
                if e['adaptive_worlds']:
                    worlds=[dict(id=w['id'],kind='conditional_world',view=kind,label=w['id']+' · '+label,model=w['model'],fitness=w['fitness']) for w in e['adaptive_worlds'] for kind,label in [('mean','线性功率均值'),('risk','风险包络')]]
                    equivalents[arm].append(dict(t=e['t'],worlds=worlds))
            if r['unfinished_event']:decisions[arm].append(dict(t=r['unfinished_event']['now'],routes=[],vertices=[],edges=[],selected=None,failed_proposal=True,rejection_reason=r['failure']['message']))
            metrics.setdefault(arm,[]).append(r['metrics'])
        name='index.html' if i==0 else scene+'.html'
        html=view.render(data,decisions,equivalents,css=css,title=folder.name+' · '+scene,navigation=nav,current=name,role='recorded')
        html=html.replace(view.SCRIPT.read_text(),js).replace('功率 −105','干扰裕量 −35').replace('−65 dBm','+5 dB').replace('功率估计','干扰裕量')
        (out/name).write_text(html);pages[name]=digest(html.encode())
    evidence=audit(values);(out/'scientific_audit.json').write_bytes(wire(evidence))
    summary={arm:dict(recorded=len(ms),arrived=sum(m['arrived'] for m in ms),link_lost=sum(m['link_lost'] for m in ms),
        objective='L+integral(P/P_ref ds)' if all('L_plus_power_ds' in m for m in ms) else 'legacy T+I',
        full_J_sum=sum(m.get('L_plus_power_ds',m['T_plus_I']) for m in ms) if all(m['arrived'] for m in ms) else None,metrics=ms) for arm,ms in metrics.items()}
    (out/'summary.json').write_bytes(wire(summary))
    (out/'render_manifest.json').write_bytes(wire(dict(source_flights=hashes,pages=pages,script_sha256=digest(js.encode()),model_calls=0,truth_queries=0)))
    lines=['# '+folder.name+' · 结果与回放','','[回放](index.html) · [统计](summary.json) · [保存候选核验](scientific_audit.json)','','| 方法 | 到达/已记录 | 完整J合计（全部到达才计） |','|---|---:|---:|']
    for arm,value in summary.items():lines.append(f"| {arm} | {value['arrived']}/{value['recorded']} | {value['full_J_sum']} |")
    lines+=['','到达率应以登记总数为分母；未启动/基础设施中断见科学目录closed.json。失败前缀不是完整J。预测风险不是安全保证，单组开发场不是泛化证明。原始请求与失败必须保留，不能自动当作教师最优标签。']
    (out/'README.md').write_text('\n'.join(lines)+'\n')
    return out
