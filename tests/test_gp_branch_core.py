from copy import deepcopy
from dataclasses import replace
import math,numpy as np,pytest
from src.uav_em import gp_pricing as gp

class Posterior:
    def __init__(self,unknown=False):self.now=4.;self.unknown=unknown
    def predict(self,xy,t):
        xy=np.asarray(xy);r=np.linalg.norm(xy-[60.,35.],axis=1)
        mu=-95.+35.*np.exp(-.5*(r/7.)**2)
        code=np.where(xy[:,1]<20,2,1).astype('uint8') if self.unknown else np.ones(len(t),dtype='uint8')
        mu[code==2]=np.nan  # This sentinel must never enter a scored I.
        return mu,np.ones(len(t)),code

def pricing(**kwargs):
    return gp.GPPricing([],4.,[30.,35.],20.,[[30.,35.],[80.,35.],[110.,50.]],posterior=Posterior(**kwargs))

def test_unknown_inside_common_window_is_unpriced_not_zero_or_prior():
    p=pricing(unknown=True)
    a=p.describe([[30.,35.],[55.,12.],[110.,50.]])
    assert math.isinf(a['proxy']) and a['reason']=='unknown_inside_common_window'
    b=p.describe([[30.,35.],[60.,23.],[110.,50.]])
    assert math.isfinite(b['proxy']) and not b['unknown_I_used']
    assert b['compared_s']==p.horizon==6.
    assert b['unpriced_future_s']>0

def test_routes_share_exact_clock_window_and_keep_full_time_and_spent_cap():
    p=pricing()
    a=p.describe([[30.,35.],[80.,35.],[110.,50.]])
    b=p.describe([[30.,35.],[60.,23.],[110.,50.]])
    assert a['compared_s']==b['compared_s']==6.
    assert b['travel_s']>a['travel_s'] and b['gp_I']<a['gp_I']
    assert b['proxy']<a['proxy']
    assert math.isinf(p.describe([[30.,35.],[10.,10.],[110.,50.]])['proxy'])

def test_no_unknown_domain_is_not_replaced_with_a_number():
    class Unknown(Posterior):
        def predict(self,xy,t):return np.full(len(t),-90.),np.ones(len(t)),np.full(len(t),2)
    with pytest.raises(ValueError,match='no comparable GP window'):
        gp.GPPricing([],4.,[30.,35.],20.,[[30.,35.],[80.,35.],[110.,50.]],posterior=Unknown())
