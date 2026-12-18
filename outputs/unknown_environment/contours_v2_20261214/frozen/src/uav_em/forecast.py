"""Causal, model-conditional space/time extrapolation over frozen source fits.

This is a bounded MAP motion layer, not source identification or a calibrated
Bayesian posterior. Raw point likelihood and explicit motion priors are kept
separate from the GP-derived spatial compression.
"""
from copy import deepcopy
import numpy as np
from scipy.optimize import least_squares
from .source_kernel import predict

SETTINGS = dict(horizon_s=30., velocity_bound_mps=.6, slope_bound_dbps=.25,
                velocity_prior_sd=.3, slope_prior_sd=.12, observation_sd_db=2.,
                risk_growth_dbps=.35, max_nfev=24)


def moving_dbm(parameters, motion, xy, times, issued_s):
    xy=np.asarray(xy,float).reshape(-1,2);times=np.broadcast_to(times,(len(xy),))
    dt=times-issued_s;motion=np.asarray(motion,float).reshape(2,3)
    power=np.full(len(xy),1.e-10)
    p=np.asarray(parameters,float)
    for j in range(2):
        k=6*j;center=p[k:k+2]+dt[:,None]*motion[j,:2]
        d=xy-center;c=np.cos(p[k+4]);s=np.sin(p[k+4])
        u=c*d[:,0]+s*d[:,1];v=-s*d[:,0]+c*d[:,1]
        power+=10.**((p[k+5]+dt*motion[j,2])/10.)*np.exp(-.5*((u/p[k+2])**2+(v/p[k+3])**2))
    return 10.*np.log10(power)


def attach(worlds, history, now, charge=lambda **kw:None):
    """Fit only velocities/power slopes; the 12D DE and its budget stay fixed."""
    if not history or any(r['time_seconds']>now for r in history):raise ValueError('nonempty causal observations required')
    xy=np.asarray([r['position_m'] for r in history]);ts=np.asarray([r['time_seconds'] for r in history])
    y=np.asarray([r['interference_dbm'] for r in history]);result=deepcopy(worlds)
    cfg=SETTINGS;bounds=np.tile([cfg['velocity_bound_mps']]*2+[cfg['slope_bound_dbps']],2)
    prior=np.tile([cfg['velocity_prior_sd']]*2+[cfg['slope_prior_sd']],2)
    temporal=bool(len(ts)>=6 and np.ptp(ts)>=5.)
    for i,world in enumerate(result):
        p=world['model']['parameters'];calls=0
        def residual(m):
            nonlocal calls
            calls+=1;charge(forecast_receivers=len(xy))
            return np.r_[(moving_dbm(p,m,xy,ts,now)-y)/cfg['observation_sd_db'],m/prior]
        initial=np.zeros(6)
        # Different starts retain explicit alternatives when motion is weakly identified.
        if i:initial[[1,4]]=(.15 if i%2 else -.15)
        fit=least_squares(residual,initial,bounds=(-bounds,bounds),max_nfev=cfg['max_nfev']) if temporal else None
        motion=fit.x if fit is not None else initial
        world['model']['forecast']=dict(schema='conditional.motion.v1',issued_s=now,
            valid_until_s=now+cfg['horizon_s'],motion=motion.reshape(2,3).tolist(),
            motion_columns=['vx_mps','vy_mps','peak_slope_dbps'],settings=dict(cfg),
            causal_points=len(ts),history_span_s=float(np.ptp(ts)),fit_residual_calls=calls,
            temporal_evidence='confounded_single_trajectory_MAP' if temporal else 'prior_only_insufficient_temporal_evidence',
            likelihood_uses='raw noisy point observations only; GP is not independent data',
            calibrated=False,source_identification_claimed=False)
        world['model']['semantics']+='; future = frozen spatial snapshot plus bounded source-motion correction; heuristic uncertainty grows with lead; not calibrated'
    return result


def correction(model, xy, times):
    f=model['forecast'];xy=np.asarray(xy,float).reshape(-1,2);times=np.broadcast_to(times,(len(xy),))
    if not np.isfinite(times).all() or np.any(times<f['issued_s']-1e-8) or np.any(times>f['valid_until_s']+1e-8):
        raise ValueError('receiver outside frozen conditional forecast horizon')
    p=model['parameters']
    delta=moving_dbm(p,f['motion'],xy,times,f['issued_s'])-predict(p,xy)[0]
    # Bounded scenario correction, explicitly distinct from measured support.
    delta=np.clip(delta,-12.,12.)
    return delta, np.maximum(0.,times-f['issued_s'])*f['settings']['risk_growth_dbps']


def public_summary(model):
    return deepcopy(model.get('forecast'))
