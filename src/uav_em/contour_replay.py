"""Two aligned panels without captions, with persistent point colors."""
import numpy as np
from PIL import Image, ImageDraw
from scipy.special import ndtr
from scipy.ndimage import maximum_filter, minimum_filter

from .contour_bank import Bank
from .cooperative import Trajectory
from .fork_planner import Footprint
from .fork_replay import dash, visible, GRID, NAVY, GOLD
from .io import read
from .point_belief import Belief
from .point_replay import heat, COLORS
from .radio_world import RadioWorld

SIZE=(480,400)
GAP=4
CURRENT_TITLES={
    'source':'GP 预警 · 仅用多形状等效源估算路线代价',
    'blend':'GP 与多形状等效源等权融合 · 每次点测后评估全部候选路线',
    'budget':'GP 与多形状等效源等权融合 · 三点估算优先通道 · 限量评估路线',
    'guided':'GP 与多形状等效源等权融合 · 首次预警由 LLM 建议优先通道 · 限量评估路线',
}
PREVIOUS_TITLES={
    'fixed':'固定初始航线',
    'divert':'GP 首次预警 · 优先切换至对侧通道',
    'once':'GP 首次预警 · 单次重规划',
    'rolling':'GP 预警 · 仅用 GP 逐点展开',
    'radial':'GP 预警 · GP 与圆形等效源融合 · 逐点展开',
    'tree':'GP 预警 · 数值先验蒙特卡洛树搜索',
    'guided':'GP 预警 · LLM 引导蒙特卡洛树搜索',
}


CURRENT_FILES = dict(source='等效源', blend='GP等效源融合', budget='融合限额', guided='LLM限额')
PREVIOUS_FILES = dict(fixed='固定航线', divert='首警换道', once='GP单次', rolling='GP逐点',
                      radial='GP圆形等效源', tree='数值树搜索', guided='LLM树搜索')


def gif_name(arm, previous):
    return (PREVIOUS_FILES if previous else CURRENT_FILES)[arm]+'.gif'


def delay_name(seconds):
    return f'GP等效源融合_时延{seconds}s.gif'


def observation_color(dbm):
    return tuple(round(np.interp(dbm,[-96,-90,-85,-80,-75,-70,-65],ch)) for ch in COLORS.T)


def probability_map(p):
    values=np.asarray(p,dtype=np.float32).reshape(51,61)
    z=np.asarray(Image.fromarray(values).resize(SIZE,Image.Resampling.BILINEAR))
    scale=[0.,.05,.2,.5,.8,1.]
    colors=np.array([[206,218,227],[152,199,205],[58,163,166],
                     [255,210,103],[242,105,71],[155,32,58]])
    rgb=np.stack([np.interp(z,scale,c) for c in colors.T],axis=2)
    lo,hi=minimum_filter(z,3),maximum_filter(z,3)
    for level in (.2,.5,.8):
        rgb[(lo<level)&(hi>=level)]=[255,255,248]
    return Image.fromarray(rgb.astype('uint8'))


def forecast(public,points,t,kind):
    if kind=='old':
        m,s=Belief(points,t).predict(np.c_[GRID,np.full(len(GRID),t)])[:2]
        return probability_map(ndtr((m+80.)/np.maximum(s,1e-8)))
    if kind=='radial':
        bank=Footprint(public,points)
        p=((bank.level+bank.offsets(GRID))>-80.) @ bank.w
        return probability_map(p)
    model=Bank(public,points,points[-1]['t'])
    return probability_map(model.probability(GRID,t-points[-1]['t']))


def pair(public,f,r,left,right,sites):
    t=r['t']
    events=[e for e in f['events'] if e['now']<=t]
    picked=next((e for e in reversed(events) if e['changed']),None)
    start=picked['now'] if picked else 0.
    m=Trajectory(picked['chosen']['xy'] if picked else f['initial'],5.,3.,start,
                 f['executed'][int(20*start)]['speed'])
    path=m.suffix(t)
    im=Image.new('RGB',(SIZE[0]*2+GAP,SIZE[1]),'white')
    pen=ImageDraw.Draw(im)
    traveled=[v for v in f['executed'] if v['t']<=t]
    def dot(p,rad,fill,edge=NAVY):
        x,y=p
        pen.ellipse((x-rad,y-rad,x+rad,y+rad),fill=fill,outline=edge,width=2)
    for x0,field in ((0,left),(SIZE[0]+GAP,right)):
        def xy(p):
            return x0+p[0]*(SIZE[0]-1)/120.,(100-p[1])*(SIZE[1]-1)/100.
        im.paste(field,(x0,0))
        for a,b,c,d in public['walls']:
            pen.rectangle([xy((a,d)),xy((c,b))],fill=NAVY,outline='white')
        if not x0:
            for pos in sites:
                x,y=xy(pos)
                for s in (-1,1):
                    pen.line((x-6,y+6*s,x+6,y-6*s),fill='white',width=3)
        else:
            if events and t-events[-1]['now']<1.:
                for opt in visible(events[-1])[1:]:
                    dash(pen,[xy(p) for p in opt['xy']])
            if len(path)>1:
                pen.line([xy(p) for p in path],fill=NAVY,width=8)
                pen.line([xy(p) for p in path],fill=GOLD,width=4)
                for pt in path[1:-1]:
                    dot(xy(pt),5,GOLD)
        for a,b in zip(traveled,traveled[1:]):
            pen.line([xy(a['xy']),xy(b['xy'])],fill='white' if a['online'] else '#8a1451',width=4)
        if x0:
            for pt in f['points']:
                if pt['received']<=t:
                    dot(xy(pt['xy']),5,observation_color(pt['dbm']))
            if 'delay_s' in f:
                version=sum(e['changed'] for e in events)
                waiting=[q for q in f['requests'] if q['sent']<=t<q['due'] and q['version']==version]
                if waiting:
                    x,y=xy(waiting[0]['xy'])
                    for radius,color,width in ((10,NAVY,5),(9,'#ff9235',3)):
                        pen.ellipse((x-radius,y-radius,x+radius,y+radius),outline=color,width=width)
        dot(xy([110.,50.]),7,'#5ee39e')
        dot(xy(r['xy']),7,'#37d3f1' if r['online'] else '#ff5050')
    return im


def render(public,spec,sources,dest,previous):
    world=RadioWorld(spec)
    sites=[v['position_m'][:2] for v in spec['sources']]
    truth,estimates={},{}
    for source in sources:
        out=dest/source.name
        out.mkdir(exist_ok=True,parents=True)
        f=read(source/'flight.json')
        delayed='delay_s' in f
        target=out/(delay_name(f['delay_s']) if delayed else gif_name(f['arm'],previous))
        if target.exists():
            continue
        kind=('radial' if f['arm']=='radial' else 'old') if previous else 'bank'
        frames,delays=[],[]
        nodes={e['now']:e for e in f['events']}
        for i,r in enumerate(f['executed']):
            if i%10 and i+1<len(f['executed']) and f['executed'][i-1]['online']==r['online']:
                continue
            t=r['t']
            points=[p for p in f['points'] if p['received']<=t]
            key=(kind,t,tuple((p['t'],*p['xy'],p['dbm']) for p in points))
            if key not in estimates:
                estimates[key]=forecast(public,points,t,kind)
            if t not in truth:
                truth[t]=heat(world.truth(GRID,t))
            im=pair(public,f,r,truth[t],estimates[key],sites)
            if t in nodes and not previous:
                with (out/f"view_{nodes[t]['node']:02d}.png").open('xb') as stream:
                    im.save(stream,format='PNG')
            frames.append(im.quantize(256,method=Image.Quantize.FASTOCTREE,
                                      dither=Image.Dither.NONE))
            if delayed:
                # Preserve relative flight times, including the interval before delivery.
                if len(frames)>1:
                    delays[-1]=max(10, round((t-last_t)*60)*10)
                last_t=t
                delays.append(300)
            else:
                delays.append(720 if t in nodes else 160)
        delays[-1]=1550
        with target.open('xb') as stream:
            frames[0].save(stream,format='GIF',loop=0,duration=delays,save_all=True,
                           append_images=frames[1:],optimize=False,disposal=2)
        print(out.parent.name,source.name,len(frames),flush=True)
