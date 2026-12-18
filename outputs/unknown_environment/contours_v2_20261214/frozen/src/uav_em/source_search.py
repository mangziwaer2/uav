"""P11 explicit LLM population/direction and power-preserving adaptive worlds.

Decision-only: causal measurements/GP, no field, labels or model backend.
"""
from copy import deepcopy
import json,math,re
import numpy as np
from . import source_kernel as old
BOUNDS=old.BOUNDS;POPULATION=32;GENERATIONS=24;EVALUATIONS=800

def unwrap(text):
 m=re.fullmatch(r'\s*```(?:json)?\s*([\s\S]*?)\s*```\s*',text)
 return m.group(1).strip() if m and '```' not in m.group(1) else text

def parse_initial(text):
 try:
  o=json.loads(unwrap(text))
  if set(o)!={'population'} or not isinstance(o['population'],list) or not 1<=len(o['population'])<=8:raise ValueError('population: 1..8 twelve-number source genomes')
  a=np.asarray(o['population'],float)
  if a.shape!=(len(o['population']),12) or not np.isfinite(a).all() or (a<BOUNDS[:,0]).any() or (a>BOUNDS[:,1]).any():raise ValueError('12 parameters each; finite and inside published bounds')
  return dict(schema_valid=True,population=a.tolist())
 except (ValueError,TypeError,KeyError) as e:return dict(schema_valid=False,error=str(e),bounds=BOUNDS.tolist())

def parse_direction(text):
 try:
  o=json.loads(unwrap(text))
  if set(o)!={'direction','operator_weights','focus'}:raise ValueError('return direction(12),operator_weights(6),focus')
  d=np.asarray(o['direction'],float);w=np.asarray(o['operator_weights'],float)
  if d.shape!=(12,) or w.shape!=(6,) or not np.isfinite(d).all() or not np.isfinite(w).all() or (np.abs(d)>1).any() or (np.abs(w)>4).any():raise ValueError('12 normalized directions [-1,1], 6 weights [-4,4]')
  if o['focus'] not in ('boundary','route','uniform'):raise ValueError('focus boundary/route/uniform')
  return dict(schema_valid=True,policy=o)
 except (ValueError,TypeError,KeyError) as e:return dict(schema_valid=False,error=str(e))

def numeric_population(history,rng,warm=()):
 pop=rng.uniform(BOUNDS[:,0],BOUNDS[:,1],(32,12));xy=np.array([p['position_m'] for p in history]);y=np.array([p['interference_dbm'] for p in history])
 # Strong public initialization at separate measured peaks, not random-only.
 high=int(np.argmax(y));distance=np.linalg.norm(xy-xy[high],axis=1);other=int(np.argmax(y+np.minimum(distance,25)*.5))
 for i in range(12):
  for j,k in ((0,high),(6,other)):
   pop[i,j:j+2]=np.clip(xy[k]+rng.normal(0,4+i/4,2),[0,0],[120,100]);pop[i,j+2:j+4]=[5+i%4,5+(i+1)%4];pop[i,j+4]=0.;pop[i,j+5]=np.clip(y[k]+2+i%4,-95,-62)
 for i,p in enumerate(warm[:4]):pop[12+i]=p
 return pop

class Fitness:
 def __init__(self,history,posterior,now):
  if any(p['time_seconds']>now for p in history):raise ValueError('future history')
  self.xy=np.array([p['position_m'] for p in history]);self.y=np.array([p['interference_dbm'] for p in history])
  grid=np.array([[x,y] for y in np.linspace(0,100,9) for x in np.linspace(0,120,9)])
  mu,sd,code=posterior.predict(grid,np.full(len(grid),now));valid=code<2
  self.probes=grid[valid];self.mu=mu[valid];self.sd=sd[valid];self.calls=0
 def __call__(self,genomes):
  p=old.predict(genomes,self.xy);raw=np.mean((p-self.y)**2,axis=1);self.calls+=len(p)
  if len(self.probes):
   prior=old.predict(genomes,self.probes);penalty=np.mean(((prior-self.mu)/np.maximum(self.sd,3))**2,axis=1)
  else:penalty=0.
  # GP term is a bounded regularizer, not an independent measurement likelihood.
  return raw+.5*penalty,raw

def generation(pop,scores,raw,rng,fitness,action,direction=None):
 f,cr=old.ACTIONS[action];children=[];controlled=[]
 for i in range(32):
  a,b,c=rng.choice([j for j in range(32) if j!=i],3,replace=False);mutant=pop[a]+f*(pop[b]-pop[c])
  guided=direction is not None and i<16
  if guided:mutant+=.04*(BOUNDS[:,1]-BOUNDS[:,0])*np.asarray(direction)
  mutant=np.clip(mutant,BOUNDS[:,0],BOUNDS[:,1]);mask=rng.random(12)<cr;mask[rng.integers(12)]=True
  children.append(np.where(mask,mutant,pop[i]));controlled.append(guided)
 cs,rr=fitness(np.array(children));accept=cs<scores
 return np.where(accept[:,None],children,pop),np.minimum(scores,cs),np.where(accept,rr,raw),dict(action=f'O{action}',accepted=int(accept.sum()),direction_trial_slots=sum(controlled),accepted_direction_children=int(np.sum(accept&controlled)),best=float(np.minimum(scores,cs).min()))

def burnin(history,posterior,now,seed,initial=None,warm=()):
 rng=np.random.default_rng(seed);fitness=Fitness(history,posterior,now);pop=numeric_population(history,rng,warm)
 initial_rows=[] if initial is None else initial['population']
 # Both arms retain 24 common slots; up to 8 actor slots replace the same tail.
 for i,p in enumerate(initial_rows):pop[24+i]=p
 scores,raw=fitness(pop);trace=[]
 for g in range(8):pop,scores,raw,t=generation(pop,scores,raw,rng,fitness,g%6);trace.append(t)
 order=np.argsort(scores)[:4]
 return dict(population=pop.tolist(),scores=scores.tolist(),raw=raw.tolist(),trace=trace,rng_state=rng.bit_generator.state,initial_actor_genomes=initial_rows,
  summary=dict(now=now,best_fit=float(scores.min()),best_measured_mse=float(raw[np.argmin(scores)]),best_genomes=pop[order].tolist(),bounds=BOUNDS.tolist(),actions=[dict(id=f'O{i}',F=f,CR=cr) for i,(f,cr) in enumerate(old.ACTIONS)],evaluations=288),now=now,history=deepcopy(history))

def finish(checkpoint,posterior,seed,policy=None):
 fitness=Fitness(checkpoint['history'],posterior,checkpoint['now']);rng=np.random.default_rng();rng.bit_generator.state=checkpoint['rng_state']
 pop=np.array(checkpoint['population']);scores=np.array(checkpoint['scores']);raw=np.array(checkpoint['raw']);trace=deepcopy(checkpoint['trace']);reward=np.zeros(6);count=np.zeros(6)
 previous_best=pop[np.argmin(scores)].copy()
 for g in range(8,24):
  if policy is not None:
   w=np.array(policy['operator_weights']);prob=np.exp(w-w.max());prob/=prob.sum();action=int(rng.choice(6,p=prob));direction=policy['direction']
  else:
   action=g%6 if g<14 else int(np.argmax(reward/np.maximum(count,1)+np.sqrt(2*np.log(g+1)/np.maximum(count,1))))
   direction=np.clip((pop[np.argmin(scores)]-pop.mean(0))/(BOUNDS[:,1]-BOUNDS[:,0]),-1,1).tolist()
  before=float(scores.min());pop,scores,raw,t=generation(pop,scores,raw,rng,fitness,action,direction);count[action]+=1;reward[action]+=max(0,before-float(scores.min()));trace.append(t)
 # Predictively different, similarly fitted alternatives; mutually exclusive.
 order=np.argsort(scores);selected=[int(order[0])]
 for k in order[1:]:
  if scores[k]>scores[order[0]]+9.:continue
  distance=min(float(np.linalg.norm((pop[k]-pop[j])/(BOUNDS[:,1]-BOUNDS[:,0]))) for j in selected)
  if distance>.12:selected.append(int(k))
  if len(selected)==3:break
 return dict(now=checkpoint['now'],worlds=[dict(id=f'W{i+1}',parameters=pop[k].tolist(),fitness=float(scores[k]),point_mse=float(raw[k])) for i,k in enumerate(selected)],
  evaluations=800,continuation_evaluations=fitness.calls,initial_actor_genomes=checkpoint['initial_actor_genomes'],LLM_direction=policy,controlled_generations=16 if policy is not None else 0,
  direction_trial_slots=sum(t['direction_trial_slots'] for t in trace[8:]),accepted_direction_children=sum(t['accepted_direction_children'] for t in trace[8:]),trace=trace,validation_points=0)

def adaptive_world(parameters,posterior,now,route,focus='boundary',max_leaves=64):
 xs=np.linspace(0,120,33);ys=np.linspace(0,100,33);xy=np.array([[x,y] for y in ys for x in xs]);mu,std,code=posterior.predict(xy,np.full(len(xy),now));base=old.predict(parameters,xy)[0];known=code<2
 mean=np.where(known,mu,base);risk=np.where(known,mu+1.281551565545*std,base+6.)
 # Work in linear power. Unknown GP is not inserted as a prior or zero:
 # outside support these are explicitly conditional source-model predictions.
 p=10.**((mean+80)/10);q=10.**((risk+80)/10)
 cells=[dict(bounds=[0.,0.,120.,100.],depth=0,id='Q')];leaves=[];route=np.asarray(route,float)
 def ids(c):
  x0,y0,x1,y1=c['bounds'];return np.flatnonzero((xy[:,0]>=x0)&(xy[:,0]<=x1)&(xy[:,1]>=y0)&(xy[:,1]<=y1))
 def priority(c):
  idx=ids(c);v=mean[idx];mix=known[idx].any() and not known[idx].all();spread=float(np.ptp(v));peak=float(v.max())
  center=np.array([(c['bounds'][0]+c['bounds'][2])/2,(c['bounds'][1]+c['bounds'][3])/2]);proximity=1/(1+float(np.linalg.norm(route-center,axis=1).min())/12)
  return spread+8*mix+max(0,peak+84)*.5+(8*proximity if focus=='route' else 0)
 while cells:
  c=max(cells,key=priority);cells.remove(c);idx=ids(c)
  if c['depth']<5 and len(idx)>4 and priority(c)>7 and len(cells)+len(leaves)+4<=max_leaves:
   x0,y0,x1,y1=c['bounds'];xm=(x0+x1)/2;ym=(y0+y1)/2
   for j,b in enumerate(([x0,y0,xm,ym],[xm,y0,x1,ym],[x0,ym,xm,y1],[xm,ym,x1,y1])):cells.append(dict(bounds=b,depth=c['depth']+1,id=c['id']+str(j)))
  else:
   k=known[idx];leaves.append(dict(c,support='GP_supported' if k.all() else 'mixed_model_assumption' if k.any() else 'source_model_assumption',supported_fraction=float(k.mean()),
    power_mean=float(p[idx].mean()),power_peak=float(p[idx].max()),risk_power=float(q[idx].max()),mean_dbm=float(10*np.log10(p[idx].mean())-80),peak_dbm=float(mean[idx].max()),risk_dbm=float(risk[idx].max()),supported_min_dbm=float(mu[idx[k]].min()) if k.any() else None,supported_max_dbm=float(mu[idx[k]].max()) if k.any() else None))
 return dict(format='P11.adaptive_world.v1',issued_s=now,parameters=parameters,leaves=leaves,stencil_points=1089,max_leaf_count=max_leaves,
  semantics='full static model-conditional world; GP outside support stays unknown; source assumptions fill model only; risk is heuristic, not a safety certificate',unknown_is_safe=False,validation_points=0)

def evaluate_world(model,xy,kind='risk_power',times=None):
 xy=np.asarray(xy,float).reshape(-1,2);values=np.full(len(xy),np.nan);area=np.full(len(xy),np.inf)
 for c in model['leaves']:
  x0,y0,x1,y1=c['bounds'];a=(x1-x0)*(y1-y0);inside=(xy[:,0]>=x0)&(xy[:,0]<=x1)&(xy[:,1]>=y0)&(xy[:,1]<=y1)&(a<area)
  values[inside]=c[kind];area[inside]=a
 if not np.isfinite(values).all():raise ValueError('world coverage missing; never fill zero')
 if times is not None and model.get('forecast'):
  from .forecast import correction
  delta,growth=correction(model,xy,times)
  values*=10.**((delta+(growth if kind=='risk_power' else 0.))/10.)
 return values

def compact_worlds(worlds):
 return [dict(id=w['id'],issued_s=w['model']['issued_s'],columns=['id','x0','y0','x1','y1','support','mean_dBm','peak_dBm','risk_dBm'],cells=[[c['id'],*c['bounds'],c['support'],round(c['mean_dbm'],2),round(c['peak_dbm'],2),round(c['risk_dbm'],2)] for c in w['model']['leaves']],forecast=deepcopy(w['model'].get('forecast')),assumption=w['model']['semantics']) for w in worlds]
