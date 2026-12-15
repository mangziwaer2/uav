import json
import numpy as np
import pytest
from src.uav_em.contour_bank import Bank
from src.uav_em.contour_replay import probability_map
from src.uav_em.contour_trial import packet, shortlist
from src.uav_em.fork_course import geometry,layout
from src.uav_em.fork_planner import expand,route_ok


def inputs():
    public=layout('A')
    m=route_ok(geometry(public),public['initial'],0.,0.,0.)
    pts=[dict(xy=m.state(i)[0],t=i,received=i,dbm=-90.+i) for i in range(9)]
    return public,m,pts


def test_causality_and_contours():
    public,m,pts=inputs()
    with pytest.raises(ValueError):
        Bank(public,pts,7.)
    with pytest.raises(ValueError):
        Bank(public,[dict(pts[0],received=1.)],0.)
    b=Bank(public,pts,8.)
    assert b.weights.size==810 and abs(b.weights.sum()-1.)<1e-8
    np.testing.assert_allclose(b.powers(4.),b.powers(3.))
    q=np.array([[56.,40.],[56.,60.]])
    values=b.probability(q)
    assert (values>=0.).all() and (values<=1.).all()
    assert (values>=b.probability(q,threshold=-70.)).all()
    assert not np.allclose(values[0],values[1])
    assert probability_map(np.full(3111,.3)).size==(480,400)


def test_public_actions_and_budget():
    public,m,pts=inputs()
    options,_=expand(public,geometry(public),m,8.,28.)
    b=Bank(public,pts,8.)
    msg=packet(b,public,m,options)
    assert set(msg)=={'t','observed_until','block','xy','stored','fields','seconds'}
    for word in ('gp','source_id','true','front','truth','observations'):
        assert word not in json.dumps(msg)
    class Actor:
        def ask(self,p,actions):
            assert p==msg
            return dict(valid=True,choice=['south','north'])
    indices,_,costs=shortlist(b,public,m,options,'guided',Actor(),True)
    assert 0 in indices and len(indices)<=6 and len(costs)==2


def test_linear_mixture():
    public,m,pts=inputs()
    b=Bank(public,pts,8.)
    q=np.array([pts[0]['xy'],pts[1]['xy']])
    preds=b.exposure(q,np.array([0.,3.]))
    for i,dt in enumerate((0,3)):
        db=b.offsets(q)[i,:,None]+b.powers(dt)
        assert preds[i]==pytest.approx(np.sum(b.weights*10**((db+80.)/10.)))


@pytest.mark.parametrize("arm",["source","blend","budget"])
def test_contour_node(arm):
    from src.uav_em.contour_trial import plan
    from src.uav_em.point_belief import Belief
    public,m,pts=inputs()
    b=Belief(pts,8.)
    new,e=plan(public,geometry(public),arm,b,pts,m,28.,b.warning(m),[])
    assert new.route[-1]==[110.,50.]
    assert e["chosen"]==min(e["scored"],key=lambda r:r["predicted_T_I"])
    assert all(abs(r["time"]+r["window_I"]+r["tail_I"]-r["predicted_T_I"])<1e-7
               for r in e["scored"])
