"""HW4 Q1(a), analytical benchmark, independent pilots and coupled grid study."""
import csv
import json
import math
from pathlib import Path
import sys
import numpy as np
from cev import S0, K, R, SIGMA, A, T, STEPS, D, X, U, METHODS, advance, exact, batch


def analytical():
    # CEV noncentral chi-square call formula. Discounted stock has time change U.
    y = (K*D)**.4/(.04**2*U)
    try:
        import scipy
        from scipy.stats import ncx2
        c = S0*ncx2.sf(y,7,X) - K*D*ncx2.cdf(X,5,y)
        engine = "scipy "+scipy.__version__+" ncx2"
    except ImportError:
        # Independent fallback for the two odd degrees of freedom. Start from
        # (sqrt(lambda)+Z)^2, then raise df in steps of 2 using the Bessel recurrence.
        def f(x, k, lam):
            t, u = math.sqrt(x), math.sqrt(lam)
            a, b = math.exp(-.5*(t-u)**2), math.exp(-.5*(t+u)**2)
            result = .5*(math.erfc((u-t)/math.sqrt(2))-math.erfc((t+u)/math.sqrt(2)))
            prev, cur = (a+b)/math.sqrt(2*math.pi*t*u), (a-b)/math.sqrt(2*math.pi*t*u)
            for j in range(1,k,2):
                result -= (t/u)**(j/2)*cur
                prev, cur = cur, prev-j*cur/(t*u)
            return result
        c = S0*(1-f(y,7,X))-K*D*f(X,5,y)
        engine = "odd df recursion"
    if abs(c-4.825783186576892)>1.e-9:
        raise ValueError("Unexpected analytical value")
    return dict(price=float(c), engine=engine, spot=S0, strike=K, r=R,
                sigma=SIGMA, a=A, years=T, time_change=U, x=X, y=y,
                initial_relative_volatility=SIGMA*S0**(A-1))


def pilots():
    # Only the slope is estimated on the independent pilot. Freeze it for all benchmarks.
    beta = {}
    for method, label in enumerate(METHODS):
        s, t = batch(32768, method, 1, 420017, 0)
        for anti in (0,1):
            x, y = D*s, D*np.maximum(s-K,0.)
            if anti:
                x = .5*(x+D*t)
                y = .5*(y+D*np.maximum(t-K,0.))
            cov = np.cov(x, y, ddof=1)
            beta[label+str(anti)] = float(cov[0,1]/cov[0,0])
    return beta


def paths(prefix):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.ticker import StrMethodFormatter
    rng = np.random.default_rng(5010)
    t = np.linspace(0., T, STEPS+1)
    s = np.empty((5000, STEPS+1))
    s[:,0] = S0
    for i in range(STEPS):
        s[:,i+1] = advance(s[:,i],rng.standard_normal(len(s)),1./STEPS,0)
    if not (np.isfinite(s).all() and s.min()>=0 and np.all(s[:,0]==S0)):
        raise ValueError("Bad paths")
    np.savez_compressed(prefix+'paths.npz', time=t, stock=s, seed=5010)
    q = np.percentile(s,[5,50,95],axis=0)
    np.savetxt(prefix+'path_summary.csv', np.column_stack((t,s.mean(0),S0*np.exp(R*t),*q)),
               delimiter=',',header='years,mean,continuous_mean,p05,median,p95',comments='')
    ink, teal, orange = '#15364B','#00746F','#C24D19'
    fig, ax = plt.subplots(figsize=(10.5,6.25))
    fig.subplots_adjust(left=.091,right=.97,bottom=.18,top=.80)
    fig.text(.09,.935,"MATH G5010    /    HOMEWORK 4     •     QUESTION 1(a)",weight='bold',
             color=teal,fontsize=10)
    fig.text(.09,.86,"5,000 paths of the constant elasticity of variance process",
             color=ink,weight='bold',fontsize=18)
    # Rasterize only the dense path layer so the PDF stays portable.
    curves = np.stack((np.broadcast_to(t,s.shape),s),axis=-1)
    ax.add_collection(LineCollection(curves,colors='#116176',linewidths=.35,
                                    alpha=.042,rasterized=True))
    ax.plot(t,S0*np.exp(R*t),color='white',lw=3.2)
    ax.plot(t,S0*np.exp(R*t),color=orange,lw=1.7,label=r'$E[X_t]=100e^{0.03t}$')
    ax.set_axisbelow(True)
    ax.set_xlim(0,1)
    ax.set_ylim(5*math.floor(s.min()/5), 5*math.ceil(s.max()/5))
    ax.set_xlabel('Time (years)',color=ink)
    ax.set_ylabel('Stock price (USD)',color=ink)
    ax.yaxis.set_major_formatter(StrMethodFormatter('{x:.0f}'))
    ax.grid(color='#DDE6EB',lw=.6)
    for edge in ax.spines.values():
        edge.set_visible(False)
    ax.tick_params(colors=ink,length=0,pad=6)
    ax.legend(loc='upper left', frameon=False)
    fig.text(.09,.042,r'$dX_t=0.03X_t\,dt+0.20X_t^{0.8}\,dW_t$      |      $X_0=100$      |      Euler–Maruyama, 250 steps      |      Seed 5010',
             fontsize=10,color=ink)
    for ext in ('pdf','png'):
        fig.savefig(prefix+'paths.'+ext,dpi=220)
    plt.close(fig)


def convergence(prefix, price, quick):
    # Couple each coarse grid to the SAME 500-step Brownian path by summing increments.
    # Reference is fine Milstein, a proxy for strong error, not exact simulation.
    rng = np.random.default_rng(73177)
    sizes = (5,10,25,50,125,250,500)
    n = 4000 if quick else 100000
    data = {(m,k):[] for k in sizes for m in range(2)}
    for start in range(0,n,4000):
        z = rng.standard_normal((500, min(4000,n-start)))
        for k in sizes:
            coarse = z.reshape(k,500//k,-1).sum(axis=1)/math.sqrt(500//k)
            for m in range(2):
                s = np.full(z.shape[1], S0)
                for w in coarse:
                    s = advance(s,w,1./k,m)
                data[m,k].append(s)
    ref = np.concatenate(data[1,500])
    with open(prefix+'convergence.csv','w',newline='') as f:
        out = csv.writer(f)
        out.writerow(['method','steps','paths','seed','price','se','error_vs_analytical',
                      'rms_stock_gap_vs_Milstein500','paired_price_gap_vs_Milstein500','gap_se'])
        for (method,k),v in data.items():
            s = np.concatenate(v)
            y = D*np.maximum(s-K,0.)
            diff = y-D*np.maximum(ref-K,0.)
            out.writerow([METHODS[method],k,n,73177,y.mean(),y.std(ddof=1)/math.sqrt(n),
                          y.mean()-price,np.sqrt(np.mean((s-ref)**2)),diff.mean(),
                          diff.std(ddof=1)/math.sqrt(n)])


if __name__ == '__main__':
    prefix, task = sys.argv[1:3]
    if task=='prepare':
        np.testing.assert_allclose(advance(np.array([0.,100.]),np.zeros(2),.004),[0.,100.012])
        assert exact(np.full((7,1),100.),True)[0][0] == 0.
        info = analytical()
        info.update(pilot_beta=pilots(),pilot_seed=420017,pilot_pairs=32768)
        Path(prefix+'model.json').write_text(json.dumps(info,indent=2),encoding='utf8')
        print("Analytical call = %.10f"%info['price'])
    elif task=='paths':
        paths(prefix)
    else:
        convergence(prefix, analytical()['price'], task=='quick')

