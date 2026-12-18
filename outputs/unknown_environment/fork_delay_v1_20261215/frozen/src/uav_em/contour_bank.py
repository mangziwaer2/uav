"""Competing equivalent fields conditioned on received point measurements."""
import numpy as np
from scipy.special import ndtr, softmax

REFERENCE = -80.
SHAPES = ('round','east','north','diagonal','other_diagonal')


class Bank:
    """One active footprint per hypothesis. Angles describe axes, not velocities."""

    def __init__(self, public, points, now):
        if not points or any(p['t']>p['received'] or p['received']>now for p in points):
            raise ValueError('expected only received on-board points')
        self.t = now
        self.sites = np.array([[x,y] for a,b,c,d in public['walls']
                               for x in np.linspace(a+1,c-1,3) for y in np.linspace(b+1,d-1,3)])
        self.xy = np.repeat(self.sites,len(SHAPES),axis=0)
        self.slopes = np.array([-.35,0.,.35])
        self.calls = 0
        # Marginalize an unknown scale with a weak normal prior. Half of the
        # orientation prior is isotropic. No access to emitter parameters.
        age = np.array([p['t'] for p in points])-now
        w = np.exp(age/6.)
        offsets = self.offsets(np.array([p['xy'] for p in points]))
        z = np.array([p['dbm'] for p in points])[:,None]-offsets
        res = z[:,:,None]-age[:,None,None]*self.slopes
        self.level = ((w[:,None,None]*res).sum(axis=0)-.25*55.)/(w.sum()+.25)
        sse = (w[:,None,None]*(res-self.level)**2).sum(axis=0)+.25*(self.level+55.)**2
        prior = np.tile([.5,.125,.125,.125,.125],len(self.sites))[:,None]*[.2,.6,.2]
        self.weights=softmax(np.log(prior)-sse/(2*2.5**2))
        self.level_sd=2.5/np.sqrt(w.sum()+.25)

    def offsets(self, query):
        delta=np.asarray(query)[:,None,:]-self.sites[None,:,:]
        x,y=delta[:,:,0],delta[:,:,1]
        a,b=x*x,y*y
        c,d=.5*(x+y)**2,.5*(x-y)**2
        radii=np.stack((a+b,.5*a+2*b,2*a+.5*b,.5*c+2*d,2*c+.5*d),axis=2)
        return -10*np.log10(16.+radii.reshape(len(query),-1))

    def powers(self, horizon):
        return self.level+self.slopes*np.clip(horizon,0.,3.)

    def exposure(self, xy, dt):
        self.calls+=len(xy)
        # Keep the same plug-in amplitude convention as the old radial planner.
        strength=10**((self.level+80.)/10.)*self.weights
        trend=10**(np.outer(np.clip(dt,0.,3.),self.slopes)/10.)
        return np.sum((10**(self.offsets(xy)/10.))*(trend@strength.T),axis=1)

    def probability(self, xy, dt=0., threshold=REFERENCE):
        # The strength posterior is Gaussian conditionally on site, axis and slope.
        base=self.offsets(xy)
        level=self.powers(dt)
        p=np.zeros(len(xy))
        for j in range(len(self.slopes)):
            p+=ndtr((base+level[:,j]-threshold)/self.level_sd)@self.weights[:,j]
        return p

    def describe(self, public):
        a,b,c,d=public['center']
        north=self.sites[:,1]>(b+d)/2
        central=(self.sites[:,0]>=a)&(self.sites[:,0]<=c)&(self.sites[:,1]>=b)&(self.sites[:,1]<=d)
        mass=self.weights.reshape(len(self.sites),-1).sum(axis=1)
        def group(mask):
            indices=np.nonzero(mask)[0]
            i=indices[np.argmax(mass[indices])]
            # Radius of the -80 dBm contour of the modal geometry in this group.
            ii=slice(i*5,i*5+5)
            k=i*5+int(self.weights[ii].sum(axis=1).argmax())
            scale=1. if k%5==0 else np.sqrt(2.)
            radii=[]
            for delay in (0,3):
                level=np.average(self.powers(delay)[k],weights=self.weights[k])
                r=np.sqrt(max(0.,10**((level-REFERENCE)/10.)-16.))
                radii.append([round(float(r*scale),1),round(float(r/scale),1)])
            return [round(float(mass[mask].sum()),4), *self.sites[i].tolist(),
                    SHAPES[k%5],*radii]
        return dict(north=group(central&north),south=group(central&~north),
                    elsewhere=group(~central),
                    falling_flat_rising=np.round(self.weights.sum(axis=0),4).tolist(),
                    shapes=np.round(self.weights.reshape(-1,5,3).sum(axis=(0,2)),4).tolist())
