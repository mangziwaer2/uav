import numpy as np
from src.uav_em.alarm_trial import Controller,parse
from src.uav_em.alarm_models import Discounted, Equivalent
from src.uav_em.alarm_tree import menu,search
from src.uav_em.point_branches import feasible
from src.uav_em.point_belief import Belief
from src.uav_em.mission import NOMINAL


def history(t=0):
    flight=feasible(NOMINAL,0.,0.)
    return [dict(t=i,received=i,xy=flight.state(i)[0],dbm=-85.+i) for i in range(t+1)]


def test_diagnostic():
    p=history(5)
    m=Discounted(p,5.)
    assert len(m.x)==len(p)
    assert np.isclose(m.w.sum(),1.)
    assert np.isfinite(Equivalent(p).predict([40.,50.],7.))
    assert not np.allclose(m.w,Belief(p,5.).w)


def test_search_repeats_with_same_seed():
    p=history(11)
    b=Belief(p,11.)
    m=feasible(NOMINAL,0.,0.)
    paths,rows,_=menu(b,m,35.)
    a=search(b,paths,rows,[],123)
    assert a==search(b,paths,rows,[],123)
    assert sum(a['visits'])==96 and min(a['visits'])>=1
    assert len(a['simulations'])==96
    assert search(b,paths,rows,['keep','late'],123)['prior']!=a['prior']


def test_no_call_when_offline(tmp_path):
    c=Controller(tmp_path,'guided')
    p=history()
    m=feasible(NOMINAL,0.,0.)
    assert c.step(Belief(p,0.),p,m,0.,False,dict(alert=True))==(m,None)
    c.deferred=('placeholder',)
    flight,event=c.step(Belief(p,0.),p,m,0.,False,dict(alert=True))
    assert flight is m and event['kind']=='offline'
    assert not c.receipts


def test_response_contract():
    raw='{"shape":"wide","trend":"unknown","reason":"weak","choice":[0,1]}'
    assert parse(raw,[0,1,2])
    assert parse(raw,['0','1']) is None
    assert parse(raw.replace('0,1','1,1'),[0,1]) is None
    assert parse(raw.replace('0,1','false,1'),[0,1]) is None
    assert parse('invalid',[0,1]) is None
