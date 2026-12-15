import numpy as np
from PIL import Image
import pytest
from scipy.special import ndtr

from src.uav_em.contour_bank import Bank
from src.uav_em.contour_memory import memory_rows, predictions
from src.uav_em.contour_replay import (CURRENT_TITLES, PREVIOUS_TITLES, gif_name,
                                       observation_color, pair)
from src.uav_em.contour_review import run
from src.uav_em.contour_trial import ARMS, plan
from src.uav_em.fork_course import geometry, layout
from src.uav_em.fork_planner import Footprint, route_ok
from src.uav_em.fork_trial import ARMS as OLD
from src.uav_em.point_belief import Belief
from src.uav_em.point_replay import COLORS


def samples(n):
    return [dict(t=i,received=i,xy=[10.+i,50.],dbm=-90.+i/2.) for i in range(n)]


def test_replay_labels_and_points():
    assert set(CURRENT_TITLES)==set(ARMS)|{'guided'}
    assert set(PREVIOUS_TITLES)==set(OLD)|{'guided'}
    names = [gif_name(k,old) for old, titles in ((True,PREVIOUS_TITLES),(False,CURRENT_TITLES))
             for k in titles]
    assert len(set(names))==len(names)
    assert all(name.endswith('.gif') and name!='pair.gif' for name in names)
    assert gif_name('blend',False)=='GP等效源融合.gif'
    public = layout('A')
    start = dict(t=0., xy=public['initial'][0], speed=0., online=True)
    flight = dict(initial=public['initial'],events=[],points=[],executed=[start])
    panel = Image.new('RGB',(480,400),'white')
    out = pair(public,flight,start,panel,panel,[])
    assert out.size==(964,400)
    assert np.all(np.asarray(out)[:20]==255)
    assert observation_color(-80.)==tuple(COLORS[3])
    assert observation_color(-120.)==tuple(COLORS[0])
    assert observation_color(-60.)==tuple(COLORS[-1])


def test_causal_memory_and_linear_dbm_distinction():
    class World:
        def truth(self,q,t):
            return np.full(len(q),-85.)
    public = layout('A')
    points = samples(19)
    rows = memory_rows(public,points,World())
    assert rows[:1]==memory_rows(public,points[:7],World())
    assert [r['age'] for r in rows if r['t']==18]==[6,12,18]
    assert rows[-1]['dbm']['carry']==points[0]['dbm']
    bank = Bank(public,points,18.)
    q = [[10.,50.]]
    expected = np.sum((bank.level+bank.offsets(q)[0,:,None])*bank.weights)
    assert rows[-1]['dbm']['bank_full']==pytest.approx(expected)
    changed = [dict(points[0],dbm=-68.),*points[1:]]
    old = predictions(public,points,18.,q)
    new = predictions(public,changed,18.,q)
    for key in ('bank','gp'):
        assert old[key+'_six'][0]==new[key+'_six'][0]
        assert old[key+'_full'][0]!=new[key+'_full'][0]


def test_radial_control_matches_conditioned_bank():
    public, points = layout('B'), samples(9)
    bank = Bank(public,points,8.)
    radial = Footprint(public,points)
    q = np.array([[21.,52.],[40.,69.]])
    weights = bank.weights[::5,1]
    np.testing.assert_allclose(weights/weights.sum(),radial.w)
    np.testing.assert_allclose(ndtr((bank.level[::5,1]+bank.offsets(q)[:,::5]+80.)/bank.level_sd),
                               ndtr((radial.level+radial.offsets(q)+80.)/bank.level_sd))


def test_repricing_same_candidates():
    from src.uav_em.contour_memory import route_rows
    public = layout('A')
    geo = geometry(public)
    motion = route_ok(geo,public['initial'],0.,0.,0.)
    points = samples(9)
    for p in points:
        p['xy'] = motion.state(p['t'])[0]
    length = np.linalg.norm(np.diff([p['xy'] for p in points],axis=0),axis=1).sum()
    model = Belief(points,8.)
    _,event = plan(public,geo,'blend',model,points,motion,length,model.warning(motion),[])
    rows = route_rows(public,dict(events=[event],executed=points,points=points))
    assert rows[0]['full']['choice']==event['chosen']['id']
    assert len(rows[0]['six']['costs'])==len(event['scored'])
    event['scored'][0]['predicted_T_I'] += 1
    with pytest.raises(ValueError,match='pricing'):
        route_rows(public,dict(events=[event],executed=points,points=points))


def test_no_path_escape():
    with pytest.raises(ValueError,match='invalid directory name'):
        run('source','../path','render')
