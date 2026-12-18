"""Post-flight checks/figures from saved records, never planner feedback."""
import math
import numpy as np
from PIL import Image
from matplotlib.figure import Figure
from matplotlib.colors import LinearSegmentedColormap,Normalize
from .io import ROOT,read,write,digest
from .onboard_replay import KNOTS,COLORS


def field_comparison(record,path,title):
    grids=np.asarray([f['truth_grid'] for f in record['frames']])-record['derived_loss_dbm']
    # Use the first saved snapshot; both panels contain exactly the same data.
    z=grids[0];grid=record['public']['grid'];z=z.reshape(grid['rows'],grid['cols'])
    figure=Figure(figsize=(13,5),layout='constrained');axes=figure.subplots(1,2)
    physical=LinearSegmentedColormap.from_list('physical',list(zip((KNOTS+30)/42.,COLORS/255.)))
    for ax,cmap,scale,label in zip(axes,['jet',physical],[(float(z.min()),float(z.max())),(-30.,12.)],
            ['Paper-style relative scale','Fixed physical scale; outage > 0 dB']):
        image=ax.imshow(z,origin='lower',extent=[0,120,0,100],cmap=cmap,norm=Normalize(*scale),aspect='equal')
        figure.colorbar(image,ax=ax,label='Interference margin (dB)')
        ax.set(title=label,xlabel='x (m)',ylabel='y (m)')
        if z.min()<0<z.max():ax.contour(np.linspace(0,120,z.shape[1]),np.linspace(0,100,z.shape[0]),z,levels=[0.],colors='white')
    figure.suptitle(f'{title}: same saved t={record["frames"][0]["t"]:.1f}s field\n'
        f'snapshot {z.min():.2f} to {z.max():.2f} dB; red in a relative scale is not an outage label')
    figure.savefig(path,dpi=130)
    return dict(saved_frames=len(grids),display_grid=grid,
        grid_margin_range_db=[float(grids.min()),float(grids.max())],
        percentiles_db=np.percentile(grids,[5,50,95]).tolist(),
        saved_grid_fraction_over_outage=float(np.mean(grids>0.)),
        saved_grid_fraction_at_least_minus9=float(np.mean(grids>=-9.)),
        first_snapshot_range_db=[float(z.min()),float(z.max())],
        field_source='saved synthetic propagation field, not author dataset')


def verify(record,gif):
    executed=record['executed'];times=np.array([p['t'] for p in executed]);xy=np.array([p['xy'] for p in executed])
    margins=np.array([p['private_margin_db'] for p in executed]);speed=np.array([p['speed_mps'] for p in executed])
    assert times[0]==0. and np.all(np.diff(times)>0.) and np.all(np.diff(times)<=.05+1e-7)
    assert speed.max()<=5.+1e-6
    if len(speed)>1:assert np.max(abs(np.diff(speed)))<=.15+1e-5
    ds=np.linalg.norm(np.diff(xy,axis=0),axis=1);power=10**((margins+10.)/10.)
    length=float(ds.sum());integral=float(ds@(.5*(power[:-1]+power[1:])))
    metrics=record['metrics']
    assert math.isclose(metrics['length_m'],length,abs_tol=1e-6)
    assert math.isclose(metrics['L_plus_power_ds'],length+integral,abs_tol=1e-6)
    crossings=np.flatnonzero(margins>0.)
    if len(crossings):assert metrics['link_lost'] and crossings[0]==len(times)-1
    assert metrics['link_lost']==bool(len(crossings))
    assert (metrics['full_L_plus_power_ds'] is not None)==metrics['arrived']
    for observation in record['observations']:
        assert observation['t']==round(observation['t'])
        j=int(round(observation['t']/.05));assert np.allclose(xy[j],observation['xy'])
    assert len({p['t'] for p in record['observations']})==len(record['observations'])
    for event in record['events']:
        assert 0<=event['branch_resources']['samples']<=384
        assert event['all_public_routes_preserved']
        assert all(abs(c['common_window_s']-event['common_window_s'])<1e-7 for c in event['candidates'])
    with Image.open(gif) as image:
        count=image.n_frames
        for j in range(count):image.seek(j);image.load()
        assert count==len(record['frames']) and image.size==(1600,900)
    triggers=[c for c in record['controls'] if c['kind']=='onboard_retreat']
    return dict(status='passed',executed_points=len(times),natural_measurements=len(record['observations']),GIF_frames=count,
        max_executed_step_s=float(np.diff(times).max()) if len(times)>1 else 0.,
        max_speed_mps=float(speed.max()),max_point_step_margin_change_db=float(abs(np.diff(margins)).max()) if len(times)>1 else 0.,
        max_absolute_1s_executed_margin_change_db=float(abs(np.diff(margins[::20])).max()) if len(times)>20 else 0.,
        first_protection_s=triggers[0]['t'] if triggers else None,
        first_outage_s=float(times[crossings[0]]) if len(crossings) else None,
        protection_to_end_s=float(times[-1]-triggers[0]['t']) if triggers else None,
        recomputed_length_m=length,recomputed_power_integral_ds=integral,
        executed_margin_range_db=[float(margins.min()),float(margins.max())],
        LLM_notifications_saved=len(record['notifications']),LLM_notifications_delivered=0)


def timeline(record,path):
    rows=record['executed'];t=[r['t'] for r in rows]
    fig=Figure(figsize=(12,5),layout='constrained');axes=fig.subplots(2,1,sharex=True)
    axes[0].plot(t,[r['private_margin_db'] for r in rows],label='Executed truth: evaluation only',color='steelblue')
    observations=record['observations']
    axes[0].scatter([o['t'] for o in observations],[o['margin_db'] for o in observations],s=12,color='black',label='Actual noisy 1 Hz reading')
    axes[0].axhline(0.,color='red',label='Strict outage threshold')
    axes[0].axhline(-9.,color='orange',ls='--',label='Local point protection trigger')
    axes[0].set(ylabel='Interference margin (dB)',title=record['arm']);axes[0].legend(fontsize=8,ncol=2)
    axes[1].plot(t,[r['speed_mps'] for r in rows],color='black');axes[1].set(xlabel='Physical time (s)',ylabel='Speed (m/s)')
    for a,b in zip(rows,rows[1:]):
        color={'probe':'orchid','retreat':'orange','brake_abort':'orange'}.get(b['mode'])
        if color:
            for ax in axes:ax.axvspan(a['t'],b['t'],color=color,alpha=.15,lw=0.)
    fig.savefig(path,dpi=130)


def deliver(out,records,source=None,require_current_source=True):
    source=out if source is None else source
    reports={}
    for record in records:
        arm=record['arm'];reports[arm]=verify(record,source/(arm+'.gif'))
        reports[arm]['field']=field_comparison(record,out/(arm+'_field_scales.png'),arm)
        timeline(record,out/(arm+'_response.png'))
    old=ROOT/'outputs/paper_gp_adaptation_v2_20261208/flights/paper_gp_adaptation_v2_20261208-dev-000_numeric_gp.json'
    if old.exists():
        before=digest(old.read_bytes())
        reports['old_saved_field']=field_comparison(read(old),out/'previous_field_scales.png','Previous 30m scene')
        assert digest(old.read_bytes())==before
        reports['old_saved_field']['source_sha256']=before
    frozen=read(source/'registration.json')['implementation'];changed={}
    for name,sha in frozen.items():
        assert digest((source/'frozen_source'/name).read_bytes())==sha
        active=digest((ROOT/name).read_bytes())
        if active!=sha:changed[name]=dict(frozen_sha256=sha,current_sha256=active)
    if require_current_source:assert not changed
    reports['source_check']=dict(frozen_copy_verified=True,active_changes=changed)
    write(out/'verification.json',reports)
    return reports


def review(folder,out):
    from pathlib import Path
    folder,out=Path(folder),Path(out);out.mkdir(parents=True,exist_ok=False)
    inputs=[folder/'registration.json',folder/'results.json',folder/'closed.json',
        *sorted((folder/'flights').glob('*.json')),*sorted(folder.glob('*.gif'))]
    hashes={str(p):digest(p.read_bytes()) for p in inputs}
    write(out/'registration.json',dict(schema='uav.onboard_saved_audit.v1',flight_rerun=False,
        new_truth_queries=0,original_inputs=hashes,
        reason='correct audit: RRT sample count is an upper budget, zero-sampling incumbent events are legal',
        audit_source_sha256=digest((ROOT/'src/uav_em/onboard_audit.py').read_bytes())))
    records=[read(folder/'flights'/(arm+'.json')) for arm in ('branch_retreat','paper_probe_retreat')]
    deliver(out,records,folder,require_current_source=False)
    for path,sha in hashes.items():assert digest(Path(path).read_bytes())==sha
    write(out/'closed.json',dict(status='passed',original_evidence_unchanged=True))
    return out
