import numpy as np
import pytest
from src.uav_em.gp_pricing import MemoizedPosterior


class Predictor:
    now=4.
    def __init__(self):self.calls=[]
    def predict(self,xy,t):
        self.calls.append((xy.copy(),t.copy()))
        return xy[:,0]+2*xy[:,1]+3*t,np.ones(len(t)),np.where(xy[:,0]<0,2,1)


def test_arrival_time_and_version_are_not_aliased_or_rounded():
    p=Predictor();m=MemoizedPosterior(p)
    xy=np.array([[1.,2.],[1.,2.],[-1.,2.]])
    t=np.array([4.,4.,5.]);a=m.predict(xy,t);b=m.predict(xy,t)
    assert m.requested==6 and m.evaluated==2 and m.hits==4
    for x,y in zip(a,b):assert np.array_equal(x,y)
    assert a[2][-1]==2
    m.predict([[1.,2.]],[4.000000001]);assert m.evaluated==3
    other=MemoizedPosterior(Predictor());other.predict([[1.,2.]],[4.]);assert other.evaluated==1
    with pytest.raises(ValueError):m.predict([[1.,2.]],[3.])
