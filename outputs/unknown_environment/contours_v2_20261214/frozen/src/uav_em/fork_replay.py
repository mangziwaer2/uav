"""Causal two-map GIF with a synchronized tree of realized observations."""
from functools import lru_cache
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from .io import read
from .point_belief import Belief
from .point_replay import heat,FONT
from .radio_world import RadioWorld
from .cooperative import Trajectory
from .fork_course import side

LABELS={'fixed':'航线保持','divert':'预警即换道','once':'单次 GP 规划','rolling':'逐点 GP 展开',
        'radial':'GP 与等效源逐点展开','tree':'逐点树搜索','guided':'LLM 引导树搜索'}
DIR={'north':'北侧','south':'南侧','past':'出口'}
NAVY='#102b40'
GOLD='#ffdc44'
ALT='#593c97'
GREEN='#007965'
RED='#b91b37'
GRID=np.array([[x,y] for y in range(100,-1,-2) for x in range(0,121,2)])


@lru_cache(None)
def font(size):
    return ImageFont.truetype(FONT,size)


def visible(node):
    rows=[node['chosen']]
    sorted_rows=sorted(node['scored'],key=lambda r:r['predicted_T_I'])
    def add(r):
        if len(rows)<4 and r not in rows and not any(r['xy']==s['xy'] for s in rows):
            rows.append(r)
    for r in sorted_rows:
        if r['channel']!=rows[0]['channel']:
            add(r)
            break
    add(node['scored'][0])
    for r in sorted_rows:
        add(r)
    return rows


def dash(d,points):
    for p,q in zip(points,points[1:]):
        a,b=np.array(p),np.array(q)
        step=b-a
        total=np.linalg.norm(step)
        if total<1:
            continue
        for offset in np.arange(0,total,13):
            seg=[tuple(a+step*s/total) for s in (offset,min(offset+8,total))]
            d.line(seg,fill='white',width=4)
            d.line(seg,fill=ALT,width=2)


def frame(public,f,r,cost,ground,estimate):
    t=r['t']
    history=[p for p in f['points'] if p['received']<=t]
    events=[e for e in f['events'] if e['now']<=t]
    latest=events[-1] if events else None
    active=next((e for e in reversed(events) if e['changed']),None)
    start=active['now'] if active else 0.
    route=active['chosen']['xy'] if active else f['initial']
    v=f['executed'][int(20*start)]['speed']
    m=Trajectory(route,5.,3.,start,v)
    suffix=m.suffix(t)
    im=Image.new('RGB',(1320,564),'#f3f7f8')
    d=ImageDraw.Draw(im)
    def label(x,y,text,size=16,color=NAVY):
        d.text((x,y),text,font=font(size),fill=color)
    def dot(p,size,color,edge=NAVY):
        x,y=p
        d.ellipse((x-size,y-size,x+size,y+size),fill=color,outline=edge,width=2)
    d.rectangle((0,0,1320,55),fill=NAVY)
    label(16,10,LABELS[f['arm']],22,'white')
    label(320,14,f"{t:05.2f} s      T + I   {cost:.2f} s       点测 {len(history)}       节点 {len(events)}       换道 {sum(e['switch'] for e in events)}",17,'white')
    label(1130,12,'网络可用' if r['online'] else '断网续飞',19,'#73f4ca' if r['online'] else '#ff9695')
    label(16,64,'01   动态真场     ·     仅供评估',18)
    label(512,64,'02   机载 GP 与候选路线',18)
    label(1008,64,'03   观测与分岔',18)
    choices=visible(latest) if latest else []
    for x0,field in ((16,ground),(512,estimate)):
        im.paste(field,(x0,100))
        def pt(p):
            return (x0+4*p[0],500-4*p[1])
        for x,y,u,v in public['walls']:
            d.rectangle([pt((x,v)),pt((u,y))],fill=NAVY,outline='#effaff',width=1)
        if x0==512:
            dash(d,[pt(p) for p in f['initial']])
            if latest and t-latest['now']<1.:
                for option in reversed(choices[1:]):
                    dash(d,[pt(p) for p in option['xy']])
                    for bend in option['xy'][1:-1]:
                        dot(pt(bend),4,'white',ALT)
            if len(suffix)>1:
                d.line([pt(p) for p in suffix],fill=NAVY,width=8)
                d.line([pt(p) for p in suffix],fill=GOLD,width=4)
                for bend in suffix[1:-1]:
                    dot(pt(bend),5,GOLD)
        else:
            for tx in f['sites']:
                x,y=pt(tx)
                for s in (-1,1):
                    d.line([(x-6,y-6*s),(x+6,y+6*s)],fill='white',width=3)
        path=[p for p in f['executed'] if p['t']<=t]
        for a,b in zip(path,path[1:]):
            d.line([pt(a['xy']),pt(b['xy'])],fill='white' if a['online'] else RED,width=4)
        if x0==512:
            for p in history:
                dot(pt(p['xy']),3,NAVY,'white')
        dot(pt([110,50]),7,'#47eaa5')
        dot(pt(r['xy']),7,'#27cce2' if r['online'] else '#f94964')
    label(16,513,'干扰功率   −96',15)
    for i in range(185):
        color=tuple(int(np.interp(i,[0,45,92,140,184],c)) for c in
                ([23,18,98,253,180],[63,128,190,226,29],[110,152,170,122,62]))
        d.line([(140+i,521),(140+i,534)],fill=color)
    label(332,513,'−65 dBm',15)
    label(512,513,'金色  选中路径      紫虚线  原路与备选      白色  已飞',15)
    label(512,536,'灰色  高不确定区      青点  飞行器      绿色  终点',14)
    label(1008,102,f"当前点测   {history[-1]['dbm']:.2f} dBm",16)
    label(1008,133,'起飞路线    '+DIR[side(f['initial'],public)],15)
    if not latest:
        label(1008,181,'按起飞航线执行' if f['arm']=='fixed' else '等待 GP 预警',17,GREEN)
    else:
        for j,e in enumerate(events[-4:]):
            y=182+j*30
            if j:
                d.line([(1020,y-30),(1020,y)],fill=NAVY,width=2)
            dot((1020,y),6,GOLD if e==latest else 'white')
            label(1036,y-12,f"{e['now']:.0f} s   {e['dbm']:.1f}   →   R{e['chosen']['id']}  {DIR[e['chosen']['channel']]}",15)
        label(1008,299,f"节点 {latest['node']+1}   共 {len(latest['scored'])} 路   预测 T + I",15)
        for j,option in enumerate(choices):
            y=350+j*42
            d.line([(1020,333),(1020,y),(1047,y)],fill=NAVY,width=2)
            d.rounded_rectangle((1048,y-17,1300,y+17),radius=5,fill=GOLD if not j else 'white',outline=NAVY if not j else '#bccbd5')
            label(1056,y-12,f"R{option['id']}    {DIR[option['channel']]}",15)
            label(1181,y-12,f"{option['predicted_T_I']:.2f} s",15)
            if not j:
                label(1256,y-11,'选中',14)
        state='预警展开' if len(events)==1 else '新点测展开'
        if latest['switch']:
            state+='   已换道'
        if t-latest['now']>=1.:
            state='执行末次选择'
        label(1008,514,state,16,GREEN)
    return im



def tree_chart(f, path):
    events=f['events']
    im=Image.new('RGB',(1270,164+max(len(events),1)*82),'#f4f7fa')
    d=ImageDraw.Draw(im)
    def label(x,y,s,size=16,fill=NAVY):
        d.text((x,y),s,font=font(size),fill=fill)
    label(22,12,LABELS[f['arm']]+'   |   已执行分岔与新点测',23)
    label(22,57,'金色为实际选择    数值为当时预测的余程 T + I（秒）    灰线为未执行方案    每层只展示代表路径',16)
    if not events:
        label(22,118,'未展开候选，沿初始通道飞行。')
    for i,e in enumerate(events):
        y=124+82*i
        if i:
            d.line([(570,y-58),(570,y-42),(337,y-42),(337,y)],fill=GREEN,width=3)
            d.polygon([(331,y-10),(343,y-10),(337,y)],fill=GREEN)
        label(22,y-24,f"{e['now']:.0f} s    {e['dbm']:.2f} dBm",18)
        name='首次 GP 预警' if not i else '新点测'
        label(22,y+4,name+('   换道' if e['switch'] else ''),15,RED if e['switch'] else GREEN)
        rows=visible(e)
        d.line([(337,y),(490+192*(len(rows)-1),y)],fill='#a8b4c2',width=3)
        d.line([(337,y),(490,y)],fill=GREEN,width=4)
        d.ellipse((330,y-7,344,y+7),fill=NAVY)
        label(195,y-11,f"共 {len(e['scored'])} 条",16)
        for j,row in enumerate(rows):
            x=480+192*j
            d.rounded_rectangle((x,y-25,x+174,y+25),6,fill=GOLD if not j else 'white',outline=NAVY)
            label(x+9,y-14,f"R{row['id']}   {DIR[row['channel']]}   {row['predicted_T_I']:.2f}",16)
    with path.open('xb') as stream:
        im.save(stream,format='PNG')


def render(folder,public,spec,methods):
    world=RadioWorld(spec)
    ground={}
    forecasts={}
    for arm in methods:
        out=folder/arm
        f=read(out/'flight.json')
        f['sites']=[s['position_m'][:2] for s in spec['sources']]
        tree_chart(f,out/'branches.png')
        cost=0.
        frames=[]
        delays=[]
        nodes={e['now']:e for e in f['events']}
        for i,r in enumerate(f['executed']):
            if i:
                prev=f['executed'][i-1]
                cost+=(r['t']-prev['t'])*(1+.5*(10**((prev['truth_dbm']+80)/10)+10**((r['truth_dbm']+80)/10)))
            if i%10 and i!=len(f['executed'])-1 and r['online']==prev['online']:
                continue
            t=r['t']
            if t not in ground:
                ground[t]=heat(world.truth(GRID,t))
            pts=[p for p in f['points'] if p['received']<=t]
            key=(t,tuple(p['dbm'] for p in pts),tuple(map(tuple,[p['xy'] for p in pts])))
            if key not in forecasts:
                mu,sd=Belief(pts,t).predict(np.c_[GRID,np.full(len(GRID),t)])[:2]
                forecasts[key]=heat(mu,sd)
            im=frame(public,f,r,cost,ground[t],forecasts[key])
            if t in nodes:
                with (out/f"node_{nodes[t]['node']:02d}.png").open('xb') as stream:
                    im.save(stream,format='PNG')
            frames.append(im.quantize(256,method=Image.Quantize.FASTOCTREE,dither=Image.Dither.NONE))
            delays.append(780 if t in nodes else 160)
        delays[-1]=1600
        with (out/'replay.gif').open('xb') as stream:
            frames[0].save(stream,format='GIF',loop=0,duration=delays,save_all=True,
                           append_images=frames[1:],optimize=False,disposal=2)
        print('replay',folder.name,arm,len(frames),flush=True)
