"""Fit at 500 points, then reevaluate the same 400 controls at 1 m spacing."""
import numpy as np
from scipy.optimize import lsq_linear

def run():
    nodes=np.linspace(0.,10000.,400)
    for shape,expected in (("Gaussian",(.9998,.9922)),("square",(.9191,.9052))):
        for n,score in zip((500,10001),expected):
            x=np.linspace(0.,10000.,n)
            z=(x-4200.)/20.
            y=.12*((np.abs(z)<=2) if shape=="square" else np.exp(-.5*z**2))
            if n==500:
                basis=np.maximum(1.-np.abs(x[:,None]-nodes[None,:])/(nodes[1]-nodes[0]),0.)
                used=basis.T@y>1e-16
                sol=lsq_linear(basis[:,used],y,bounds=(0.,.22),method="bvls",tol=1e-12)
                assert sol.success
                coef=np.zeros_like(nodes)
                coef[used]=sol.x
            estimate=np.interp(x,nodes,coef)
            nse=1-np.mean((y-estimate)**2)/np.var(y)
            assert round(nse,4)==score
            print(shape,n,"evaluation points, NSE",round(nse,7))

if __name__=="__main__":
    run()
