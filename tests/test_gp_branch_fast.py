from src.uav_em.gp_pricing import MemoizedGeometry


def test_static_geometry_is_exact_cached_and_new_version_is_fresh():
    class Geometry:
        def __init__(self):self.calls=[]
        def free(self,p):self.calls.append(('point',tuple(p)));return 0<=p[0]<=10 and 0<=p[1]<=10
        def edge_free(self,a,b):self.calls.append(('edge',tuple(a),tuple(b)));return self.free(a) and self.free(b)
    raw=Geometry();g=MemoizedGeometry(raw)
    assert g.free([2.,3.]) and g.free([2.,3.])
    assert not g.free([-1.,3.]) and not g.free([-1.,3.])
    assert g.edge_free([2.,3.],[5.,6.]) and g.edge_free([2.,3.],[5.,6.])
    assert g.statistics==dict(free_requests=4,free_actual=2,edge_requests=2,edge_actual=1)
    assert g.free([2.,3.0000000001]) and g.statistics['free_actual']==3
    fresh=MemoizedGeometry(raw);fresh.free([2.,3.]);assert fresh.statistics['free_actual']==1
