"""Two-panel dual-UAV GIFs, exclusively from saved evaluator/public records."""
from pathlib import Path
import math
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from .io import read

KINDS={'forward':'前方补测','cross_scan':'横向扫描','revisit':'返回重测','return':'返航','escape':'预警脱离'}
OUTCOMES={'arrived':'到达终点','link_lost':'首次失联','mission_constraint':'约束终止',
    'infrastructure_interrupted':'工具中断','policy_invalid':'前视协同中止','time_limit':'时限终止',None:'执行中'}


def font(size):
    for path in ('/usr/share/fonts/truetype/wqy/wqy-microhei.ttc',
                 '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'):
        if Path(path).exists():return ImageFont.truetype(path,size)
    return ImageFont.load_default()


def picture(record,index):
    frame=record['frames'][index];now=frame['t'];dual=frame['scout_xy'] is not None
    canvas=Image.new('RGB',(1600,790),(12,19,30));draw=ImageDraw.Draw(canvas)
    big=font(24);normal=font(18);small=font(16)
    title=record.get('title') or ('双 UAV 数值主动补测' if dual else '单 UAV 数值对照')
    draw.text((16,8),f'{title}   t={now:.2f}s   主机：{OUTCOMES.get(frame["main_stop"],frame["main_stop"])}',font=big,fill='white')
    draw.text((16,41),'真场 / 真实源（仅评估，不进入决策）',font=normal,fill=(210,220,230))
    draw.text((816,41),'因果 GP / 已回传点测（灰色 = 未知）',font=normal,fill=(210,220,230))
    grid=record['public']['grid'];palette=np.array([[10,27,47],[20,85,109],[40,142,133],[224,187,77],[219,66,51]],float)
    def p(xy,column=0):return (column*800+xy[0]/120*800,68+(100-xy[1])/100*600)
    def line(points,column,color,width):
        if len(points)>1:draw.line([p(x,column) for x in points],fill=color,width=width)
    for col in (0,1):
        values=(np.asarray(frame['truth_grid'])-record['derived_loss_dbm'] if col==0 else np.asarray(frame['gp']['margin']))
        known=np.ones(len(values),bool) if col==0 else np.asarray(frame['gp']['support'],bool)
        z=np.clip((values+35)/40,0,1)*(len(palette)-1);low=np.minimum(z.astype(int),len(palette)-2);f=z-low
        rgb=palette[low]*(1-f[:,None])+palette[low+1]*f[:,None];rgb[~known]=[53,58,70]
        im=Image.fromarray(rgb.reshape(grid['rows'],grid['cols'],3)[::-1].astype('uint8')).resize((800,600),Image.Resampling.BILINEAR)
        canvas.paste(im,(col*800,68))
        for box in record['public']['obstacles']:
            draw.rectangle([p([box[0],box[3]],col),p([box[2],box[1]],col)],fill=(94,102,112),outline=(222,226,233),width=2)
        for xy,label,color in (([10,50],'起点',(90,243,140)),([110,50],'终点',(255,255,255))):
            x,y=p(xy,col);draw.ellipse([x-6,y-6,x+6,y+6],fill=color);draw.text((x+9,y-22),label,font=small,fill=color)
        line(frame['main_route'],col,(220,211,126),2)
        line([x['main_xy'] for x in record['frames'][:index+1]],col,(255,229,95),4)
        if dual:
            line(frame['scout_route'],col,(255,163,67) if frame.get('scout_mode')=='escape' else (74,174,199),3)
            line([x['scout_xy'] for x in record['frames'][:index+1]],col,(77,231,255),4)
            for j in range(1,index+1):
                if record['frames'][j].get('scout_mode')=='escape':
                    line([record['frames'][j-1]['scout_xy'],record['frames'][j]['scout_xy']],col,(255,163,67),4)
        if col==0:
            for source in frame['sources']:
                x,y=p(source['position_m']);draw.line([x-7,y,x+7,y],fill=(255,72,89),width=3);draw.line([x,y-7,x,y+7],fill=(255,72,89),width=3)
        else:
            for row in record['observations']:
                if row['receive_time_s']>now+1e-8:continue
                x,y=p(row['position_m'],col);color=(78,234,255) if row['platform']=='S' else (255,248,217)
                radius=5 if now-row['receive_time_s']<.6 else 3
                draw.ellipse([x-radius,y-radius,x+radius,y+radius],fill=color,outline=(5,15,25))
            task=frame.get('task')
            events=[e for e in record['main_events'] if e['t']<=now+1e-8]
            if events and 'graph' in events[-1]:
                selected=events[-1]['selected']
                for node in events[-1]['graph']['nodes']:
                    if node['id'] in ('C','G'):continue
                    x,y=p(node['xy'],col);color=(255,172,73) if node['id'] in selected.get('via',[]) else (182,141,91)
                    draw.ellipse([x-3,y-3,x+3,y+3],fill=color)
                    if node['id'] in selected.get('via',[]):draw.text((x+4,y-18),node['id'],font=small,fill=color)
            if task:
                for j,target in enumerate(task['xy'][1:]):
                    x,y=p(target,col);draw.ellipse([x-5,y-5,x+5,y+5],outline=(84,236,255),width=2)
                    if j<3:draw.text((x+6,y-18),chr(65+j),font=small,fill=(84,236,255))
        for xy,color,label in ((frame['main_xy'],(255,227,83),'主机'),
                               (frame['scout_xy'],(69,235,255),'副机')):
            if xy is None:continue
            x,y=p(xy,col);draw.ellipse([x-8,y-8,x+8,y+8],fill=color,outline='black',width=2)
            draw.text((x+10,y+2),label,font=small,fill=color,stroke_width=1,stroke_fill=(10,20,30))
    task=frame.get('task');kind=KINDS.get(task['kind'],'') if task else ''
    if dual:
        text=f"副机 {task['task_id']}：{kind}" if task else '副机：等待可执行的补测任务'
        if frame['scout_detail']=='returned':text='副机：已返航回收'
        elif frame['scout_detail']=='return':text='副机：目标点已测，正在返航回收'
        elif frame['scout_detail']=='standby':text='副机：尚未派出，等待有用且可执行的前方测点'
        elif frame['scout_detail']=='return_blocked':text='副机：返航检查未通过，已停止（未回收）'
        elif frame['scout_stop']=='link_lost':text='副机：首次失联，停止补测'
        elif frame.get('scout_mode')=='escape_infeasible':text='副机：无可核验的脱离分支，制动并终止当前任务'
        elif frame.get('scout_mode')=='escape':text=f"副机 {task['task_id'] if task else ''}：预警立即脱离 {task.get('branch_id','') if task else ''}，主机等待"
        if task and task.get('expected_variance_gain_db2') is not None:
            text+=f"  预期方差缩减 {task['expected_variance_gain_db2']:.1f} dB²"
        draw.text((16,680),text,font=normal,fill=(96,235,255))
    else:
        probe=frame.get('main_probe')
        text=f"单机主动补测 {probe['task_id']}：自行前往圆弧点，航程计入125m" if probe else '单机：使用自己的实际点测，允许绕行试探和回退'
        draw.text((16,680),text,font=normal,fill=(240,231,182))
    lead=f"   前视 {frame['scout_lead_m']:+.1f}m / 侧距 {frame['scout_lateral_m']:.1f}m" if dual and 'scout_lead_m' in frame else ''
    waiting=' 等待/制动' if frame.get('main_holding') and not frame['main_stop'] else ''
    draw.text((16,708),f"已回传：主机 {frame['received_main']} / 副机 {frame['received_scout']}   主机 {frame['main_speed_mps']:.1f}m/s{waiting}{lead}",font=normal,fill=(232,237,242))
    events=[e for e in record['main_events'] if e['t']<=now+1e-8]
    if events:
        e=events[-1];n=len(e['shared_scout_observation_ids']);reduction=e['information_effect']['mean_std_reduction_db']
        fork=f"；分岔 {len(e['branch_proposal']['node_ids'])} 节点 / {len(e['candidates'])} 路线，选择 R{e['selected']['id']}" if 'branch_proposal' in e else ''
        text=f"主机规划 {e['event_id']} @ {e['t']:.1f}s：使用 {n} 个副机点{fork}"
        draw.text((16,736),text,font=small,fill=(225,229,236))
    draw.text((16,762),'黄：主机   青：副机补测   橙线：副机脱离   橙点：主机分岔   青/白点：已回传实测   裕量 -35 → +5dB',font=small,fill=(174,191,207))
    return canvas


def export(record,path):
    path=Path(path)
    if path.exists():raise FileExistsError('cooperative GIF is not overwritten')
    frames=[picture(record,i).convert('P',palette=Image.Palette.ADAPTIVE,colors=128) for i in range(len(record['frames']))]
    durations=[max(80,int(700*(b['t']-a['t']))) for a,b in zip(record['frames'],record['frames'][1:])]+[2000]
    frames[0].save(path,save_all=True,append_images=frames[1:],duration=durations,loop=0,optimize=False,disposal=2)
    # Saved PNG is an actual rendered replay frame, not a substitute screenshot.
    snapshots={0,len(frames)-1}
    for kind in ('forward','cross_scan','revisit','escape','return'):
        found=[i for i,f in enumerate(record['frames']) if f.get('task') and f['task']['kind']==kind]
        if found:snapshots.add(found[len(found)//2])
    selected=sorted(snapshots)
    tiles=[picture(record,i).resize((800,395)) for i in selected]
    gallery=Image.new('RGB',(1600,395*math.ceil(len(tiles)/2)),(12,19,30))
    for i,tile in enumerate(tiles):gallery.paste(tile,((i%2)*800,(i//2)*395))
    gallery.save(path.with_name(path.stem+'_overview.png'))
    if record['arm']=='dual_numeric' or record.get('schema')=='uav.scouting_trial.v1':
        task_timeline(record,path.with_name(path.stem+'_tasks.png'))
    return path


def task_timeline(record,path):
    tasks=record['scout_tasks'];width=1500;height=170+len(tasks)*65
    im=Image.new('RGB',(width,height),(15,23,36));draw=ImageDraw.Draw(im)
    large=font(25);normal=font(19);small=font(16)
    timeline_title='单机主动试探时间轴' if record['arm']=='single_active' else '副机实际任务时间轴'
    draw.text((20,14),timeline_title+'（依据保存记录）',font=large,fill='white')
    end=max(1.,record['metrics']['total_elapsed_s']);left=350;right=width-35
    def x(t):return left+(right-left)*t/end
    for t in np.arange(0.,end+.1,5.):
        draw.line([x(t),67,x(t),height-65],fill=(42,58,75))
        draw.text((x(t)-10,45),f'{t:.0f}s',font=small,fill=(170,185,201))
    for i,task in enumerate(tasks):
        y=80+i*65;kind=KINDS.get(task['kind'],task['kind']);status=task.get('status','未完成')
        complete=status in ('completed','closed_arrived','completed_target_measurement');stop=task.get('closed_s',end)
        color=(255,157,74) if task['kind']=='escape' else (74,200,224) if task['kind']=='forward' else (186,135,244)
        draw.text((20,y),f"{task['task_id']}  {kind}",font=normal,fill=color)
        label={'deadline_expired':'期限取消','cancelled_risk':'风险取消','closed_arrived':'回收完成'}.get(status,'完成' if complete else '取消/终止')
        draw.text((20,y+26),f"{task['issued_s']:.1f} → {stop:.1f}s  {label}",font=small,fill=(201,210,221))
        draw.rounded_rectangle([x(task['issued_s']),y+3,max(x(task['issued_s'])+4,x(stop)),y+25],radius=4,fill=color)
        if not complete:
            draw.ellipse([x(stop)-5,y,x(stop)+5,y+28],fill=(240,109,94))
    for e in record['main_events']:
        if not e['shared_scout_observation_ids']:continue
        xx=x(e['t']);draw.line([xx,66,xx,height-67],fill=(255,225,110),width=2)
        draw.text((xx+4,height-63),f"主机规划 {e['t']:.1f}s",font=small,fill=(255,225,110))
    scans=sum(t['kind']=='cross_scan' for t in tasks)
    draw.text((20,height-32),f'青：前视  紫：扫描/重测/返航  橙：预警脱离  红：取消/终止  黄线：使用副机点测的主机规划；横向扫描 {scans} 次。',font=small,fill=(203,216,231))
    im.save(path)


def export_saved(folder,out):
    folder=Path(folder);out=Path(out);out.mkdir(parents=True,exist_ok=False)
    for arm in ('single_numeric','dual_numeric'):
        export(read(folder/'flights'/(arm+'.json')),out/(arm+'.gif'))
    return out
