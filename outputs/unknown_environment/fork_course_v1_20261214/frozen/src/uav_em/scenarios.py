"""Private evaluator: small local sources. No decision builder imports fields."""
import numpy as np
from .environment import Measurement
from .mission import geometry
class LocalWorld:
    def __init__(self,spec):
        self.spec=spec;self.random=np.random.default_rng(spec['seed']);self.geometry=geometry()
    def source_state(self,s,t):
        center=np.asarray(s['center'])+float(t)*np.asarray(s['velocity'])
        d=s.get('dynamics')
        peak=s['peak_dbm'];angle=s.get('angle_rad',0.)
        if d:
            phase=d['phase_rad'];omega=2*np.pi/d['period_s']
            center=center+np.asarray(d['orbit_m'])*(np.sin(omega*t+phase)-np.sin(phase))
            peak+=d['power_amplitude_db']*np.sin(omega*t+phase)
            angle+=d['rotation_radps']*t
        return center,peak,angle
    def truth(self,xy,t):
        values=np.asarray(xy,float);shape=values.shape[:-1];points=values.reshape(-1,2)
        power=np.full(len(points),10.**(self.spec['background_dbm']/10.))
        for s in self.spec['sources']:
            center,peak,angle=self.source_state(s,t);d=points-center
            u=np.cos(angle)*d[:,0]+np.sin(angle)*d[:,1]
            v=-np.sin(angle)*d[:,0]+np.cos(angle)*d[:,1]
            q=(u/s['sigma'])**2+(v/(s['sigma']*s.get('axis_ratio',1.)))**2
            # Smooth non-elliptical modulation: private simulator assumption,
            # not a calibrated urban propagation or SINR measurement dataset.
            ripple=s.get('ripple_db',0.)*np.sin(points[:,0]/7.+points[:,1]/9.+t*.15)
            power+=10.**((peak+ripple)/10.)*np.exp(-.5*q)
        result=(10.*np.log10(power)).reshape(shape)
        return float(result) if not shape else result
    def observe(self,xy,t):
        if not self.geometry.free(xy) or t<0:raise ValueError('illegal natural sensor point')
        return Measurement(tuple(xy),float(t),float(self.truth(xy,t)+self.random.normal(0.,self.spec['measurement_noise_db'])))
    def source_positions_for_evaluation(self,t):
        return [dict(id=s['id'],position_m=self.source_state(s,t)[0].tolist(),peak_dbm=self.source_state(s,t)[1]) for s in self.spec['sources']]

def scene_specifications(run_id,seeds):
    specs={}
    for i,seed in enumerate(seeds):
        rng=np.random.default_rng(seed)
        centers=[(rng.uniform(40,45),rng.uniform(59,64)),(rng.uniform(82,90),rng.uniform(43,49))]
        if i%2:centers=[(centers[0][0],100-centers[0][1]),(centers[1][0],100-centers[1][1])]
        sources=[dict(id=f'S{j+1}',center=[float(x),float(y)],sigma=float(rng.uniform(4.5,5.5)),peak_dbm=float(rng.uniform(-68,-66)),velocity=[0.,0.]) for j,(x,y) in enumerate(centers)]
        name=f'{run_id}-dev-{i:03d}'
        specs[name]=dict(scene=name,seed=seed,background_dbm=-100.,measurement_noise_db=1.,sources=sources)
    return specs


def dynamic_specifications(run_id,seeds):
    specs=scene_specifications(run_id,seeds)
    for i,spec in enumerate(specs.values()):
        rng=np.random.default_rng(spec['seed']+19031);mirror=1. if i%2==0 else -1.
        spec['scenario_family']='synthetic_dynamic_v1_not_ray_tracing'
        spec['sources'].append(dict(id='S3',center=[94.,70. if mirror>0 else 30.],sigma=4.,peak_dbm=-73.,velocity=[-.1,0.]))
        for j,s in enumerate(spec['sources']):
            s.update(velocity=[float(rng.uniform(-.16,.16)),float(mirror*rng.uniform(-.22,.22))],
                axis_ratio=float(rng.uniform(.85,1.3)),angle_rad=float(rng.uniform(-1.,1.)),ripple_db=1.5,
                dynamics=dict(phase_rad=float(rng.uniform(0.,2*np.pi)),period_s=float(rng.uniform(14.,22.)),
                    orbit_m=[1.5,2.],power_amplitude_db=2.,rotation_radps=float(rng.uniform(-.035,.035))))
    return specs
