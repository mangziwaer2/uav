"""Private evaluator with free-space path loss and Gudmundson shadowing.

Fixed transmitter positions with time-varying powers. Not a ray tracer or a
model of moving-source urban propagation; no world object enters GP/planners.
"""
import numpy as np
from scipy.interpolate import RegularGridInterpolator

from .scenarios import LocalWorld
from .mission import geometry,settings


def specification(run_id,seed):
    random=np.random.default_rng(seed)
    xy=geometry().grid().reshape(-1,2)
    covariance=10.*np.exp2(-np.linalg.norm(xy[:,None]-xy[None,:],axis=-1)/50.)
    factor=np.linalg.cholesky(covariance+np.eye(len(xy))*1e-8)
    sources=[]
    for index,(center,power) in enumerate((([45.,65.],-8.),([88.,40.],-9.))):
        sources.append(dict(id=f'TX{index+1}',position_m=[*(np.asarray(center)+random.uniform(-2.,2.,2)).tolist(),0.],
            transmit_power_dbm=power,power_amplitude_db=3.,period_s=float(random.uniform(16.,24.)),
            phase_rad=float(random.uniform(0.,2*np.pi)),
            shadow_db=(factor@random.normal(size=len(xy))).reshape(26,31).tolist()))
    return dict(scene=run_id+'-dev-000',seed=seed,scenario_family='paper_pathloss_gudmundson_dynamic_power_v1',
        background_dbm=-100.,measurement_noise_db=1.,frequency_hz=2.4e9,receiver_height_m=settings()[1].altitude_m,
        sources=sources,shadow_variance_db2=10.,shadow_half_correlation_m=50.,
        assumptions='fixed-site power variation; free-space gain plus fixed spatial shadowing; geometry used for flight only')


class RadioWorld(LocalWorld):
    def __init__(self,spec):
        self.spec=spec;self.random=np.random.default_rng(spec['seed']);self.geometry=geometry()
        axes=(np.arange(26)*4.,np.arange(31)*4.)
        self._shadow=[RegularGridInterpolator(axes,np.asarray(s['shadow_db']),bounds_error=True)
            for s in spec['sources']]

    @staticmethod
    def tx_power(source,t):
        return source['transmit_power_dbm']+source['power_amplitude_db']*np.sin(
            2*np.pi*t/source['period_s']+source['phase_rad'])

    def components(self,xy,t):
        values=np.asarray(xy,float);shape=values.shape[:-1];points=values.reshape(-1,2)
        wavelength=299792458./self.spec['frequency_hz'];result=[]
        for source,shadow in zip(self.spec['sources'],self._shadow):
            delta=points-np.asarray(source['position_m'][:2])
            distance=np.sqrt(np.sum(delta**2,axis=1)+(self.spec['receiver_height_m']-source['position_m'][2])**2)
            gain_db=20*np.log10(wavelength/(4*np.pi*np.maximum(distance,1.)))
            dbm=self.tx_power(source,t)+gain_db-shadow(points[:,::-1])
            result.append(dbm.reshape(shape))
        return result

    def truth(self,xy,t):
        shape=np.asarray(xy).shape[:-1]
        power=np.full(shape,10.**(self.spec['background_dbm']/10.))
        for component in self.components(xy,t):power+=10.**(component/10.)
        value=10*np.log10(power)
        return float(value) if not shape else value

    def source_positions_for_evaluation(self,t):
        return [dict(id=s['id'],position_m=s['position_m'][:2],peak_dbm=float(self.tx_power(s,t)),
            displayed_power_kind='transmit power, not received peak') for s in self.spec['sources']]


def response_specification(run_id,seed):
    """Independent elevated-transmitter test family, declared before scene draws.

    Receiver remains at 30m; elevated stationary emitters at 28m produce local
    high-power zones. Slow continuous power variation gives no artificial
    grace period, and does not imply every approach admits a safe escape.
    """
    from scipy.ndimage import gaussian_filter
    spec=specification(run_id,seed)
    spec['scenario_family']='paper_rooftop_response_v1'
    for source,center,power in zip(spec['sources'],([50.,66.],[85.,43.]),(-17.,-18.)):
        old=np.asarray(source['position_m'][:2]);jitter=old-np.asarray([45.,65.] if source['id']=='TX1' else [88.,40.])
        source.update(position_m=[*(np.asarray(center)+jitter).tolist(),28.],transmit_power_dbm=power,
            power_amplitude_db=2.,period_s=source['period_s']+16.,
            shadow_db=gaussian_filter(np.asarray(source['shadow_db']),.75,mode='reflect').tolist())
    spec.update(shadow_smoothing_grid_sigma=.75,
        assumptions='synthetic elevated stationary emitters at 28m, receiver unchanged at 30m; free-space plus spatially smoothed Gudmundson shadow; slow smooth power variation; no outage grace interval')
    return spec
