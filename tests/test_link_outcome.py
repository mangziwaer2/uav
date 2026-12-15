"""Noisy measurements are not used as physical outage labels; no real worlds."""
import pytest
from src.uav_em.outcome import MissionRules,MissionTracker,summarize_arrivals,execute_committed_segment


def test_loss_at_goal_stops_immediately_and_cannot_continue_or_charge_twice():
    tracker=MissionTracker()
    tracker.observe_executed(0.,[0,0],-2.)
    state=tracker.observe_executed(.05,[1,0],.1,goal_reached=True)
    assert state['terminal'] and state['stop_reason']=='link_lost'
    metrics=tracker.metrics()
    assert not metrics['arrived'] and metrics['full_T_plus_I'] is None
    assert metrics['reward'] < -tracker.rules.failure_penalty
    with pytest.raises(ValueError,match='terminal'):tracker.observe_executed(.1,[2,0],-5.)
    with pytest.raises(ValueError):tracker.terminate('policy_invalid')


def test_initial_position_is_checked_before_any_planning_or_motion():
    tracker=MissionTracker();tracker.observe_executed(0.,[0,0],.5)
    assert tracker.metrics()['prefix_T_plus_I']==0.
    assert tracker.metrics()['reward']==-1000.


def test_stage_rewards_telescope_to_actual_complete_J_and_equality_is_allowed():
    tracker=MissionTracker()
    tracker.observe_executed(0.,[0,0],-10.)
    tracker.observe_executed(.05,[1,0],0.)
    tracker.observe_executed(.1,[2,0],-10.,goal_reached=True)
    metrics=tracker.metrics()
    assert metrics['arrived'] and metrics['full_T_plus_I']==pytest.approx(.65)
    assert metrics['reward']==pytest.approx(-.65/100.)


def test_penalty_dominates_success_bound_and_failures_are_not_short_successes():
    with pytest.raises(ValueError,match='dominate'):
        MissionRules(failure_penalty=1.)
    rules=MissionRules(maximum_seconds=.1)
    success=MissionTracker(rules);success.observe_executed(0.,[0,0],0.)
    success.observe_executed(.05,[1,0],0.);success.observe_executed(.1,[2,0],0.,goal_reached=True)
    failed=MissionTracker(rules);failed.observe_executed(0.,[0,0],1.)
    assert failed.metrics()['reward']<success.metrics()['reward']
    with pytest.raises(ValueError,match='initial'):
        MissionTracker().observe_executed(.1,[1,0],-2.)
    gap=MissionTracker();gap.observe_executed(0.,[0,0],-2.)
    with pytest.raises(ValueError,match='step'):
        gap.observe_executed(.1,[1,0],-2.)


def test_registered_arrival_denominator_and_infrastructure_are_explicit():
    success=MissionTracker();success.observe_executed(0.,[0,0],-2.,goal_reached=True)
    lost=MissionTracker();lost.observe_executed(0.,[0,0],2.)
    interrupted=MissionTracker();interrupted.observe_executed(0.,[0,0],-2.)
    interrupted.terminate('infrastructure_interrupted')
    assert interrupted.metrics()['reward'] is None and not interrupted.metrics()['trainable']
    summary=summarize_arrivals([success.metrics(),lost.metrics(),interrupted.metrics()])
    assert summary['registered']==3 and summary['arrival_rate']==pytest.approx(1/3)
    assert summary['link_loss_count']==1 and summary['infrastructure_interrupted']==1
    assert summarize_arrivals([])['arrival_rate'] is None


def test_execution_queries_only_flown_positions_and_stops_before_reaching_goal():
    tracker=MissionTracker();tracker.observe_executed(0.,[0,0],-2.)
    visited=[];receivers=[]
    def physics(xy,t):
        visited.append((xy,t))
        return 1. if t>=.12 else -2.
    result=execute_committed_segment(tracker,[1.,0.],1.,physics,
        charge=lambda **amounts:receivers.append(amounts),reaches_goal=True)
    assert result['stop_reason']=='link_lost' and result['time_s']==pytest.approx(.15)
    assert len(visited)==3 and len(receivers)==3 and max(t for xy,t in visited)<1.
    assert tracker.last_position_m==pytest.approx([.15,0.])
    with pytest.raises(ValueError):execute_committed_segment(tracker,[2.,0.],1.,physics)
    assert len(visited)==3


def test_distance_objective_integrates_linear_power_over_actual_distance_not_elapsed_time():
    tracker=MissionTracker(MissionRules(objective='distance_power',reward_scale=500.))
    tracker.observe_executed(0.,[0.,0.],-10.)
    # P/P_ref goes from 1 to 10: trapezoid in linear power, not dB.
    tracker.observe_executed(.05,[.25,0.],0.)
    tracker.observe_executed(.10,[.25,0.],-10.,goal_reached=True)
    m=tracker.metrics()
    assert m['length_m']==pytest.approx(.25)
    assert m['power_integral_ds_m']==pytest.approx(.25*5.5)
    assert m['full_L_plus_power_ds']==pytest.approx(.25*6.5)
    assert m['reward']==pytest.approx(-m['full_L_plus_power_ds']/500.)
    assert m['I']>m['power_integral_ds_m']/5.  # hover costs time, no distance
