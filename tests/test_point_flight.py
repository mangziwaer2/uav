import json
import numpy as np
import pytest
from src.uav_em.point_belief import Belief, information_fraction
from src.uav_em.point_branches import feasible, decide
from src.uav_em.point_flight import accounting, validate_answer, NOMINAL, LIMIT


def test_outage_is_strict_and_recoverable():
    points = [dict(xy=[110.,50.], t=i*.05, truth_dbm=db)
              for i,db in enumerate([-70.,-69.,-70.])]
    points[0]['xy'] = points[1]['xy'] = [109.95,50.]
    a = accounting(dict(executed=points))
    assert a['strict']['stop_reason']=='link_lost' and a['strict']['T']==.05
    assert a['intervals']==[[.05,.1]] and a['arrived']
    assert a['T_I']==pytest.approx(.1+.05*(10+10**1.1))
    assert LIMIT==-70.


def test_causal_joint_and_information():
    history = [dict(t=0., xy=[10.,50.], received=0., dbm=-80.)]
    with pytest.raises(ValueError):
        Belief([dict(history[0],received=1.)],0.)
    b=Belief(history,0.)
    q=[[12.,56.,3.],[12.,44.,3.]]
    _,sd,_,_,cov=b.predict(q,True)
    np.testing.assert_allclose(sd**2,cov.diagonal())
    assert 0 < information_fraction(b, [q[0]], q) < 1
    assert information_fraction(b, [[12.,50.,1.]], q)<1e-10
    assert b.predict([[10.,50.,0.]])[1][0]<1.


def test_invalid_slots():
    valid=dict(choice=['x','y'],shape='unknown',state='uncertain',reason='pilot')
    for bad in ['broken',json.dumps(dict(valid,choice=['x','x'])),json.dumps(dict(valid,choice=['x','z']))]:
        assert not validate_answer(bad,['x','y'])
    assert validate_answer(json.dumps(valid),['x','y'])==['x','y']


def test_nominal_and_proposals():
    motion=feasible(NOMINAL,0.,0.)
    assert motion is not None
    p=[dict(t=0., xy=[10.,50.],received=0.,dbm=-75.)]
    b=Belief(p,0.)
    new,e=decide(b,p,motion,0.,b.warning(motion))
    assert new.route[-1]==[110.,50.]
    assert e['chosen']['predicted_T_I']<=e['scored'][0]['predicted_T_I']
    assert len(e['scored'])<=18


def test_coast_keeps_heading_until_feasible_stop():
    from src.uav_em.point_branches import library
    from src.uav_em.cooperative import Trajectory
    m = Trajectory([[70.,50.],[110.,50.]],5.,3.,0.)
    routes, _ = library(m, 3., 70.)
    start, v, _ = m.state(3.)
    assert len(routes['coast']) > 1
    for c in routes['coast']:
        assert c.route[1][1] == start[1]
        assert c.route[1][0] - start[0] >= v**2/6 - 1e-7
        assert c.state(3.)[1] == v
