"""GIF from saved records: truth/GP, with optional separate equivalent-world view."""
from pathlib import Path
import math
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from .source_search import evaluate_world


def export(record,path):
    path=Path(path)
    if path.exists():raise FileExistsError('saved GIF is not overwritten')
    frames=[];grid=record['public']['grid'];limit=record['derived_loss_dbm']
    has_world=any(e['adaptive_worlds'] for e in record['events'])
    xy=np.array([[x*grid['spacing'],y*grid['spacing']] for y in range(grid['rows']) for x in range(grid['cols'])])
    # Fixed scale: margin -35 .. +5 dB, power added in the simulator in mW.
    stops=np.array([[11,24,40],[22,82,104],[41,143,136],[222,187,77],[217,66,51]],float)
    def panel(values):
        v=np.asarray(values,float).reshape(grid['rows'],grid['cols']);known=np.isfinite(v)
        z=np.clip((np.where(known,v,-35)+35)/40,0,1)*(len(stops)-1)
        lo=np.minimum(z.astype(int),len(stops)-2);f=z-lo
        rgb=stops[lo]*(1-f[...,None])+stops[lo+1]*f[...,None];rgb[~known]=[50,54,66]
        return Image.fromarray(rgb[::-1].astype('uint8')).resize((800,600),Image.Resampling.BILINEAR)
    def point(p,offset):return (round(offset+p[0]/120*800),round(45+(100-p[1])/100*600))
    for index,frame in enumerate(record['frames']):
        stamp=frame['t'];events=[e for e in record['events'] if e['t']<=stamp+1e-8];event=events[-1] if events else None
        truth=np.asarray(frame['truth_grid'])-limit
        gp=np.asarray(frame['gp']['dbm'])+70.;gp[~np.asarray(frame['gp']['support'],bool)]=np.nan
        model=event['adaptive_worlds'][0]['model'] if event and event['adaptive_worlds'] else None
        conditional=10*np.log10(evaluate_world(model,xy,'power_mean',times=np.full(len(xy),stamp)))-10 if model else np.full(len(xy),np.nan)
        canvas=Image.new('RGB',(2400 if has_world else 1600,690),(12,18,29));draw=ImageDraw.Draw(canvas)
        labels=['TRUTH (evaluator only)',record.get('estimator_label','CAUSAL GP')+' (grey = unknown)']
        values_by_panel=[truth,gp]
        if has_world:
            side_branch=event and not event.get('source_worlds_used_for_routing',True)
            labels.append('OPTIONAL SOURCE W1 (analysis only)' if side_branch else 'CONDITIONAL WORLD W1 (prediction, not truth)');values_by_panel.append(conditional)
        for column,(label,values) in enumerate(zip(labels,values_by_panel)):
            offset=column*800;canvas.paste(panel(values),(offset,45))
            draw.text((offset+12,14),label,fill='white')
            for box in record['public']['obstacles']:
                a=point([box[0],box[3]],offset);b=point([box[2],box[1]],offset)
                draw.rectangle([a,b],fill=(90,97,105),outline=(220,225,229),width=2)
            for p,color in (([10,50],'lime'),([110,50],'white')):
                x,y=point(p,offset);draw.ellipse([x-6,y-6,x+6,y+6],fill=color)
            flown=[point(f['xy'],offset) for f in record['frames'][:index+1]]
            if len(flown)>1:draw.line(flown,fill='white',width=4)
            if event:
                selected=next(r for r in event['candidates'] if r['id']==event['selected'])
                draw.line([point(p,offset) for p in selected['xy']],fill=(220,220,140),width=2)
                if column>0:
                    for node in event['graph']['nodes']:
                        x,y=point(node['xy'],offset);draw.ellipse([x-3,y-3,x+3,y+3],fill=(235,155,73))
            x,y=point(frame['xy'],offset);draw.ellipse([x-7,y-7,x+7,y+7],fill=(242,232,112),outline='black',width=2)
            if column==0:
                for source in frame['sources']:
                    x,y=point(source['position_m'],offset);draw.line([x-7,y,x+7,y],fill='red',width=3);draw.line([x,y-7,x,y+7],fill='red',width=3)
        status=f"t={stamp:.2f}s   actual SINR={frame['actual_SINR_db']:.2f}dB   GP events={len(events)}   margin scale: -35 .. +5 dB"
        if index==len(record['frames'])-1:status+='   STOP='+record['metrics']['stop']
        draw.text((12,660),status,fill='white')
        if 'L_plus_power_ds' in record['metrics']:
            m=record['metrics'];kind='complete' if m['arrived'] else 'failure prefix'
            draw.text((812,660),f"{kind}: L={m['length_m']:.2f}m; L+power_ds={m['L_plus_power_ds']:.2f}m; compute={m['compute_wall_s']:.2f}s",fill='white')
        if model:draw.text((1612,660),f"issued={model['issued_s']:.1f}s   lead={stamp-model['issued_s']:.1f}s   model assumptions",fill='white')
        frames.append(canvas.convert('P',palette=Image.Palette.ADAPTIVE,colors=128))
    durations=[max(100,int(500*(b['t']-a['t']))) for a,b in zip(record['frames'],record['frames'][1:])]+[1500]
    frames[0].save(path,save_all=True,append_images=frames[1:],duration=durations,loop=0,optimize=False,disposal=2)
    return path


def export_saved(folder,out=None,*,html=False):
    """Read-only replay export; source flights and sealed deliveries stay intact."""
    from .replay import records,export as html_export
    folder=Path(folder);out=Path(out) if out else folder.with_name(folder.name+'_replay')
    values,_=records(folder)
    out.mkdir(parents=True,exist_ok=False)
    for scene,arms in values.items():
        for arm,record in arms.items():export(record,out/(scene+'_'+arm+'.gif'))
    if html:
        from .browser import audit
        html_export(folder,out);audit(folder,out)
    return out
