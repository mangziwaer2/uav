"""Saved-only replay with physical colorbar and distinct controller actions."""
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from .cooperative_replay import font
from .io import ROOT,read,write,digest
from .mapping_memory import HistoricalSurvey,historical_snapshot

KNOTS=np.array([-30.,-20.,-12.,-8.,-4.,0.,6.,12.])
COLORS=np.array([[13,30,62],[20,87,140],[32,157,160],[136,191,105],
    [244,210,65],[232,67,47],[160,21,55],[83,10,71]],float)
ACTION_COLORS=dict(task=(90,215,255),probe=(236,110,255),retreat=(255,148,62),brake_abort=(255,148,62),protect_hold=(255,148,62))


def rgb(values):
    a=np.asarray(values,float)
    return np.stack([np.interp(a,KNOTS,COLORS[:,i]) for i in range(3)],axis=-1).astype('uint8')


def picture(record,index,memory=None):
    frame=record['frames'][index];now=frame['t'];grid=record['public']['grid']
    rows,cols=grid['rows'],grid['cols'];canvas=Image.new('RGB',(1600,900),(12,19,30));draw=ImageDraw.Draw(canvas)
    normal,small,big=font(19),font(16),font(23)
    draw.text((12,7),f"{record['arm']}  t={now:.2f}s  已飞 {frame['flown_m']:.2f}m",font=big,fill='white')
    draw.text((12,41),'真值总干扰场（仅评估）',font=normal,fill='white')
    right_label=('初始频谱先验＋当前残差GP；点为历次原始观测' if record.get('initial_prior_active')
                 else '当前GP＋历史测绘；斜纹=历史估计；灰=从未支持')
    draw.text((812,41),right_label,font=normal,fill='white')
    def point(xy,col):return col*800+xy[0]/120*800,75+(100-xy[1])*6
    values=[np.asarray(frame['truth_grid'])-record['derived_loss_dbm'],np.asarray(frame['gp']['dbm'])-record['derived_loss_dbm']]
    supports=[np.ones(rows*cols,bool),np.asarray(frame['gp']['support'])]
    memory=historical_snapshot(record['frames'],index) if memory is None else memory
    ex=[r for r in record['executed'] if r['t']<=now+1e-8]
    events=[e for e in record['events'] if e['t']<=now+1e-8]
    for col,(z,known) in enumerate(zip(values,supports)):
        pixels=rgb(z);pixels[~known]=[56,60,70]
        stale=None
        if col==1:
            stale=memory['ever_supported'] & ~known
            historical=rgb(np.nan_to_num(memory['dbm']-record['derived_loss_dbm'],nan=-30.))
            pixels[stale]=(.65*historical[stale]+.35*np.array([56,60,70])).astype('uint8')
        canvas.paste(Image.fromarray(pixels.reshape(rows,cols,3)[::-1]).resize((800,600),Image.Resampling.BILINEAR),(col*800,75))
        if col==1 and stale.any():
            # Masked hatching distinguishes retained history from current GP.
            hatch=Image.new('RGB',(800,600));hd=ImageDraw.Draw(hatch)
            hd.rectangle((0,0,800,600),fill=(118,128,143))
            pattern=Image.new('L',(800,600));pd=ImageDraw.Draw(pattern)
            for x in range(-600,800,14):pd.line((x,600,x+600,0),fill=145,width=1)
            mask=Image.fromarray((stale.reshape(rows,cols)[::-1]*255).astype('uint8')).resize((800,600),Image.Resampling.NEAREST)
            from PIL import ImageChops
            canvas.paste(hatch,(800,75),ImageChops.multiply(mask,pattern))
        # Isolines reflect physical thresholds, not per-frame normalization.
        from matplotlib.figure import Figure
        fig=Figure();ax=fig.subplots();a=np.where(known,z,np.nan).reshape(rows,cols)
        for level,color in [(-8.,(255,223,115)),(0.,(255,242,242))]:
            finite=a[np.isfinite(a)]
            if not len(finite) or not finite.min()<level<finite.max():continue
            contours=ax.contour(np.arange(cols)*grid['spacing'],np.arange(rows)*grid['spacing'],a,levels=[level])
            for segment in contours.allsegs[0]:
                if len(segment)>1:draw.line([point(p,col) for p in segment],fill=color,width=2)
        for box in record['public']['obstacles']:
            draw.rectangle([point([box[0],box[3]],col),point([box[2],box[1]],col)],fill=(85,94,105),outline='white',width=2)
        for start,end in zip(ex,ex[1:]):
            draw.line([point(start['xy'],col),point(end['xy'],col)],fill=ACTION_COLORS.get(end['mode'],(90,215,255)),width=4)
        if len(frame['route'])>1:
            draw.line([point(p,col) for p in frame['route']],fill=ACTION_COLORS.get(frame['mode'],(90,215,255)),width=2)
        for p,color in [(record['public']['start'],'lime'),(record['public']['goal'],'white')]:
            x,y=point(p,col);draw.ellipse([x-4,y-4,x+4,y+4],fill=color)
        if col==0:
            for source in frame['sources']:
                x,y=point(source['position_m'],col);draw.line([x-6,y,x+6,y],fill='white',width=2);draw.line([x,y-6,x,y+6],fill='white',width=2)
        else:
            for obs in record['observations']:
                if obs['received_s']<=now+1e-8:
                    x,y=point(obs['xy'],col)
                    color=tuple(map(int,rgb([obs['margin_db']])[0]))
                    draw.ellipse([x-3,y-3,x+3,y+3],fill=color,outline='white')
            if events:
                for node in events[-1]['graph']['nodes']:
                    if node['id'] in ('C','G'):continue
                    x,y=point(node['xy'],col)
                    color=(255,224,93) if node.get('actor_priority')=='llm' else (70,210,255)
                    draw.ellipse([x-3,y-3,x+3,y+3],fill=color)
                    if node.get('actor_priority')=='llm':draw.text((x+4,y+3),node['id'],font=small,fill=color)
            task=frame.get('active_probe')
            if task:
                x,y=point(task['target'],col);draw.polygon([(x,y-8),(x+8,y),(x,y+8),(x-8,y)],outline=(236,110,255),width=3)
                draw.text((x+10,y),task['id'],font=small,fill=(236,110,255))
        x,y=point(frame['xy'],col)
        outline=ACTION_COLORS.get(frame['mode'],'black') if frame['mode']!='task' else 'black'
        draw.ellipse([x-7,y-7,x+7,y+7],fill='white',outline=outline,width=3)
    bar=np.tile(np.linspace(-30.,12.,1100),(16,1));canvas.paste(Image.fromarray(rgb(bar)),(250,693))
    for level in [-30,-20,-12,-8,-4,0,6,12]:
        x=250+(level+30)/42*1100
        draw.text((x-12,713),str(level),font=small,fill='white')
    draw.text((12,742),'干扰裕量dB：越大越危险；0为失联边界；−8等值线提示接近风险（不是额外传感）',font=normal,fill='white')
    legend=('青：任务路线  橙：制动/退避  黄：LLM节点；旧点颜色为当时测值，当前风险由融合GP重新估计'
            if record.get('initial_prior_active') else
            '青：任务路线  紫：小绕行  橙：制动/退避  黄：LLM节点；右图斜纹保留历史估计，不代表当前安全')
    draw.text((12,773),legend,font=normal,fill='white')
    mode=dict(task='任务飞行',probe='补测/等实际采样',retreat='机载退避',brake_abort='机载制动',protect_hold='保护停留/等待真实新点').get(frame['mode'],frame['mode'])
    draw.text((12,807),f"状态：{mode}  速度 {frame['speed_mps']:.2f}m/s  真值SINR {frame['actual_SINR_db']:.2f}dB（仅评估）",font=normal,fill='white')
    controls=[c for c in record['controls'] if c['t']<=now+1e-8]
    if controls:
        last=controls[-1]
        labels=dict(probe_committed='开始论文式小绕行',probe_completed='目标真实点测完成',
            advisory_slowdown='GP预警，减速/分岔',onboard_retreat='机载制动/退避',
            braking_complete_wait_for_real_sample='制动完成，等待真实新点',braking_recovery='实测后恢复任务',
            retreat_completed='退避完成',branch_budget_keep_committed='继续已提交的完整路线')
        draw.text((12,840),f"最近事件 @{last['t']:.2f}s：{labels.get(last['kind'],last['kind'])}",font=normal,fill='white')
    llm_events=[e for e in events if e.get('LLM') is not None]
    if llm_events:
        last=llm_events[-1];ids=last['LLM']['proposal'].get('node_ids',[])
        draw.text((812,807),f"LLM @{last['t']:.2f}s 优先：{','.join(ids)}",font=normal,fill=(255,224,93))
    if index==len(record['frames'])-1:
        draw.text((812,840),f"结局：{record['metrics']['stop']}  实测 {len(record['observations'])}点",font=normal,fill='white')
    calls=sum(e.get('LLM') is not None for e in events)
    llm_label=f'LLM真实节点提议 {calls}次；数值选路' if calls else 'LLM未调用'
    footer='均匀低干扰组件演示，非动态性能验证；1Hz实际点测；LLM未调用' if record.get('component_demo') else '原高度30m；1Hz点测；有限加速度；计算时暂停仿真；'+llm_label
    draw.text((12,872),footer,font=small,fill=(183,200,218))
    return canvas


def export(record,path):
    path=Path(path)
    if path.exists():raise FileExistsError('saved replay will not be overwritten')
    # Keep action colors exact: adaptive palettes otherwise discard small
    # magenta/orange/yellow marks in favor of the large heatmap background.
    entries=[tuple(x) for x in rgb(np.linspace(-30.,12.,192))]
    entries.extend((v,v,v) for v in range(0,256,16))
    entries.extend([tuple(map(int,c)) for c in COLORS])
    entries.extend(list(ACTION_COLORS.values())+[(255,224,93),(70,210,255),(255,223,115),(255,242,242),
        (255,255,255),(0,0,0),(0,255,0),(56,60,70),(85,94,105),(12,19,30),(183,200,218)])
    entries=(entries+[(0,0,0)]*256)[:256]
    palette=Image.new('P',(1,1));palette.putpalette([v for color in entries for v in color])
    memory=HistoricalSurvey(len(record['frames'][0]['gp']['dbm']));frames=[]
    for i,frame in enumerate(record['frames']):
        gp=frame['gp'];memory.update(frame['t'],gp['dbm'],gp['std'],gp['support'])
        frames.append(picture(record,i,memory.snapshot()).quantize(palette=palette,dither=Image.Dither.NONE))
    duration=[max(80,int(650*(b['t']-a['t']))) for a,b in zip(record['frames'],record['frames'][1:])]+[2000]
    frames[0].save(path,save_all=True,append_images=frames[1:],duration=duration,loop=0,disposal=2,optimize=False)
    picture(record,len(record['frames'])//2).save(path.with_name(path.stem+'_frame.png'))


def export_saved(folder,out):
    folder,out=Path(folder),Path(out);out.mkdir(parents=True,exist_ok=False)
    inputs=sorted((folder/'flights').glob('*.json'));hashes={str(p):digest(p.read_bytes()) for p in inputs}
    for path in inputs:export(read(path),out/(path.stem+'.gif'))
    for path in inputs:assert digest(path.read_bytes())==hashes[str(path)]
    write(out/'replay_manifest.json',dict(saved_inputs=hashes,source_records_unchanged=True,new_flights=0,new_model_calls=0,
        renderer_sha256=digest((ROOT/'src/uav_em/onboard_replay.py').read_bytes()),
        memory_sha256=digest((ROOT/'src/uav_em/mapping_memory.py').read_bytes()),
        historical_display='latest supported causal snapshot; muted and hatched when no current support; never used by planning',
        palette='fixed physical scale with reserved probe/guard/LLM action colors'))
    return out
