"""Post-flight two-panel replay. Refit only measurements received by each frame."""
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from .mission import NOMINAL
from .point_belief import Belief
from .radio_world import RadioWorld
from .io import read

INK = '#142e42'
FONT = next((str(p) for p in [Path.home()/'.local/share/fonts/NotoSansCJKsc-Regular.otf',
              Path('/usr/share/fonts/truetype/wqy/wqy-microhei.ttc')] if p.exists()), 'DejaVuSans.ttf')
GRID = np.array([[x,y] for y in range(100,-1,-2) for x in range(0,121,2)])
COLORS = np.array([[23,63,110],[18,128,152],[98,190,170],[253,226,122],
                   [249,149,82],[216,58,57],[125,19,61]])


def heat(values, sd=None):
    rgb = np.array([np.interp(values, [-96,-90,-85,-80,-75,-70,-65], channel)
                    for channel in COLORS.T]).T
    if sd is not None:
        rgb[sd >= 5.5] = [192,203,212]
    return Image.fromarray(rgb.astype('uint8').reshape(51,61,3)).resize((480,400), Image.Resampling.BILINEAR)


def frame(world, f, r, cost):
    t = r['t']
    points = [p for p in f['points'] if p['received'] <= t]
    events = [e for e in f['events'] if e['now'] <= t]
    current = events[-1] if events else None
    from .alarm_models import Discounted
    model = (Discounted if f['arm']=='discount' else Belief)(points, t)
    mu, sd = model.predict(np.c_[GRID, np.full(len(GRID), t)])[:2]
    im = Image.new('RGB', (1020, 578), '#f6f8fa')
    d = ImageDraw.Draw(im)
    def label(x,y,txt,size=16, color=INK):
        d.text((x,y),txt,fill=color,font=ImageFont.truetype(FONT,size))
    title = {'dense':'可行转弯点全枚举','reuse':'共用预测','bound':'共用预测与剪枝','hint':'LLM 排序回放与剪枝',
             'fixed':'原航线','numeric':'数值重规划','assisted':'LLM 辅助重规划',
             'commit':'直接选路','puct':'数值树搜索','guided':'LLM 引导树搜索',
             'integral':'信息价值与条件选路','discount':'时效加权与条件选路'}[f['arm']]
    label(18,7,title,23)
    label(276,10,f"t   {t:05.2f} s      T + I   {cost:.2f} s      点测   {len(points)}      核验   {len(events)}      换路   {sum(e['changed'] for e in events)}",17)
    label(909,9,'网络在线' if r['online'] else '断网续飞',18,'#09684b' if r['online'] else '#bf3030')
    label(18,49,'01   动态真场   /   仅供评估',17)
    label(522,49,'02   点测与 GP 估计   /   灰色为高不确定区域',17)
    for left, field in [(18, heat(world.truth(GRID,t))), (522, heat(mu,sd))]:
        im.paste(field,(left,83))
        def pt(xy):
            return (left+xy[0]*4,483-xy[1]*4)
        def dot(xy,radius,fill,outline='white'):
            x,y=pt(xy)
            d.ellipse((x-radius,y-radius,x+radius,y+radius),fill=fill,outline=outline,width=2)
        for x1,y1,x2,y2 in [(18,45,24,55),(48,42,62,58)]:
            d.rectangle([pt((x1,y2)),pt((x2,y1))],fill=INK,outline='white')
        if left==18:
            for source in world.source_positions_for_evaluation(t):
                x,y=pt(source['position_m'])
                d.line((x-6,y-6,x+6,y+6),fill='white',width=3)
                d.line((x-6,y+6,x+6,y-6),fill='white',width=3)
        else:
            if current and t-current['now'] <= 1.:
                for row in sorted(current['scored'],key=lambda x:x['predicted_T_I'])[:3]:
                    d.line([pt(p) for p in row['xy']], fill='#687187',width=2)
            active = next((e for e in reversed(events) if e['changed']), None)
            route = active['chosen']['xy'] if active else NOMINAL
            from .cooperative import Trajectory
            start = active['now'] if active else 0.
            speed = f['executed'][int(start*20)]['speed']
            suffix = Trajectory(route,5.,3.,start,speed).suffix(t)
            if len(suffix)>1:
                d.line([pt(p) for p in suffix],fill='#ffde3f',width=4)
        path = [p for p in f['executed'] if p['t'] <= t]
        for a,b in zip(path,path[1:]):
            d.line([pt(a['xy']),pt(b['xy'])],fill='white' if a['online'] else '#6c0839',width=4)
        if left==522:
            for p in points:
                dot(p['xy'],3,INK)
        dot([110,50],7,'#39df95',INK)
        dot(r['xy'],7,'#00e1ff' if r['online'] else '#ff3355',INK)
    label(18,495,'总干扰  dBm',15)
    for i in range(260):
        d.line((135+i,501,135+i,514),fill=tuple(int(np.interp(i,np.linspace(0,259,7),c)) for c in COLORS.T))
    label(132,517,'−96                 −80                 −65',14)
    label(522,496,'白线  已飞      黄线  计划      酒红  断网      ×  发射机',16)
    state = '执行已存航线'
    if current:
        llm=current['proposed']
        state = f"上次核验 {current['now']:.0f} s    " + (('LLM '+', '.join(map(str,llm['choice']))) if llm and llm['valid'] else '数值') + '    采用 '+current['chosen']['family']
    label(522,531,state,15)
    return im


def render(folder, spec, arms):
    world = RadioWorld(spec)
    for arm in arms:
        out=folder/arm
        if not (out/'flight.json').is_file():
            continue
        flight=read(out/'flight.json')
        rows=flight['executed']
        frames=[]
        cost=0.
        for i,r in enumerate(rows):
            if i:
                a=rows[i-1]
                cost+=(r['t']-a['t'])*(1+.5*(10**((a['truth_dbm']+80)/10)+10**((r['truth_dbm']+80)/10)))
            if not i%10 or i==len(rows)-1 or (i and rows[i-1]['online']!=r['online']):
                frames.append(frame(world,flight,r,cost))
        with (out/'replay.gif').open('xb') as stream:
            frames[0].save(stream,format='GIF',save_all=True,append_images=frames[1:],
                           duration=[150]*(len(frames)-1)+[1700],loop=0, optimize=False)
        with (out/'final.png').open('xb') as stream:
            frames[-1].save(stream,format='PNG')
        print(arm,len(frames),'frames',flush=True)
