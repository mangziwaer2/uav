import numpy as np
import pytest
from src.uav_em.cooperative import Trajectory
from src.uav_em.point_belief import Belief
from src.uav_em.point_recourse import evaluate, groups, future_cost


def test_braking_separates_prefix_even_on_same_line():
    paths = [Trajectory([[0,0], [x,0], [30,5]], 5., 3., 0., 5.) for x in (5., 10., 12.)]
    assert groups(paths, 0.) == [[0], [1,2]]


def test_link_mass_and_linear_expectation():
    m = Trajectory([[10,50],[35,50]],5.,3.,0.,5.)
    b = Belief([dict(t=0., received=0., xy=[10,50], dbm=-70.)],0.)
    y = np.arange(-160.,-10.,.1)
    _, offline, prob, err = future_cost(b, m, y, .1)
    pout = b.predict([[15.,50.,1.]])[3][0]
    assert 0 < offline and err < 1e-7
    assert prob.sum() == pytest.approx(1-pout, abs=1e-8)
    assert evaluate(b, [m, m], dy=.1)['gain_s'] == pytest.approx(0., abs=1e-8)


def test_observation_switch_for_common_prefix():
    b = Belief([dict(t=0.,received=0.,xy=[10,50],dbm=-78.)],0.)
    routes = [Trajectory([[10,50],[x,50],[60,55]],5.,3.,0.,5.) for x in (20.,39.)]
    result = evaluate(b, routes, dy=.1)
    assert result['gain_s'] > 0.
    assert result['decision_s'] < result['fixed_s']
    assert {r['route'] for r in result['groups'][0]['online_policy']} == {0,1}
