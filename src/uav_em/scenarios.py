"""Private evaluator: small local sources. No decision builder imports fields."""
import numpy as np
from .environment import Measurement
from .mission import geometry
class LocalWorld:
    def __init__(self,spec):
        self.spec=spec;self.random=np.random.default_rng(spec['seed']);self.geometry=geometry()
    def truth(self,xy,t):
        values=np.asarray(xy,float);shape=values.shape[:-1];points=values.reshape(-1,2)
        power=np.full(len(points),10.**(self.spec['background_dbm']/10.))
        for s in self.spec['sources']:
            center=np.asarray(s['center'])+float(t)*np.asarray(s['velocity'])
            q=np.sum((points-center)**2,axis=1)/s['sigma']**2
            power+=10.**(s['peak_dbm']/10.)*np.exp(-.5*q)
        result=(10.*np.log10(power)).reshape(shape)
        return float(result) if not shape else result
    def observe(self,xy,t):
        if not self.geometry.free(xy) or t<0:raise ValueError('illegal natural sensor point')
        return Measurement(tuple(xy),float(t),float(self.truth(xy,t)+self.random.normal(0.,self.spec['measurement_noise_db'])))
    def source_positions_for_evaluation(self,t):
        return [dict(id=s['id'],position_m=(np.asarray(s['center'])+t*np.asarray(s['velocity'])).tolist()) for s in self.spec['sources']]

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
