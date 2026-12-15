import pytest
from src.uav_em.fork_course import layout, geometry, side
from src.uav_em.fork_planner import expand, route_ok
from src.uav_em.fork_replay import visible
from src.uav_em.fork_trial import rank, ARMS, CASES


@pytest.mark.parametrize('name,heading',[('A','north'),('B','south')])
def test_public_two_channels(name,heading):
    public=layout(name)
    geo=geometry(public)
    route=public['initial']
    assert side(route,public)==heading
    m=route_ok(geo,route,0.,0.,0.)
    assert m
    opts,_=expand(public,geo,m,8.,28.)
    assert {side(path.suffix(8.),public) for _,path in opts}=={'north','south'}
    assert all(path.end_s<=90 and path.state(8.)[0]==m.state(8.)[0] for _,path in opts)


def test_selected_is_visible_before_other_direction():
    options=[dict(xy=[[float(i),0.]],predicted_T_I=i,channel=('south' if i==7 else 'north'))
             for i in range(8)]
    show=visible(dict(scored=options,chosen=options[5]))
    assert show[0]==options[5] and options[7] in show
    assert len(show)<=4


def test_failure_cant_win():
    table={c:{a:dict(arrived=True,T_I=5.,offline_s=0.,wall_s=1.,initial_side='north',
                     actual_side='south') for a in ARMS} for c in CASES}
    table[CASES[0]]['rolling'].update(arrived=False,T_I=None)
    assert rank(table)[-1]['arm']=='rolling'
