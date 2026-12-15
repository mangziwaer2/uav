"""Two elliptical Gaussian interference components; numerical kernel."""
import math
import numpy as np
BOUNDS=np.array([[0,120],[0,100],[3,20],[3,20],[-math.pi/2,math.pi/2],[-95,-62]]*2,float)


POPULATION=32; GENERATIONS=24


ACTIONS=((.45,.4),(.6,.7),(.8,.9),(.95,.5),(.55,.95),(.85,.3))


def predict(parameters,xy):
 p=np.asarray(parameters,float).reshape(-1,12);xy=np.asarray(xy,float).reshape(-1,2)
 power=np.full((len(p),len(xy)),1.e-10)
 for j in (0,6):
  d=xy[None,:,:]-p[:,None,j:j+2];c=np.cos(p[:,j+4,None]);s=np.sin(p[:,j+4,None])
  u=c*d[:,:,0]+s*d[:,:,1];v=-s*d[:,:,0]+c*d[:,:,1]
  power+=10.**(p[:,j+5,None]/10.)*np.exp(-.5*((u/p[:,j+2,None])**2+(v/p[:,j+3,None])**2))
 return 10*np.log10(power)
