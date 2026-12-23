"""HW4 Q1(b). NumPy CPU and CuPy CUDA simulation. Run via Run_HW4.cmd.
Standalone: python cev.py serial 1 1000000 3 2026 0
Progress goes to stderr. Each stdout row contains timings and sufficient statistics.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter as clock
import math
import sys
import numpy as np

S0, K, R, SIGMA, A, T = 100., 100., .03, .2, .8, 1.
STEPS = 250
D = math.exp(-R*T)
U = -math.expm1(-.012)/.012
X = S0**.4 / (.04**2 * U)
METHODS = ("Euler", "Milstein", "Exact")
HERE = Path(__file__).resolve().parent


def advance(s, z, dt, method=0):
    """Euler or scalar Milstein step, absorbing at zero."""
    f = np.power(s, A)
    ans = s + (R*dt)*s + (SIGMA*math.sqrt(dt))*f*z
    if method == 1:
        # f^2/s = s^0.6. Set the correction to zero at the absorbing state.
        c = np.divide(f*f, s, out=np.zeros_like(f), where=s > 0.)
        ans += (.5*A*SIGMA**2*dt) * c * (z*z-1.)
    return np.maximum(ans, 0., out=ans)


def exact(z, anti):
    """Terminal CEV law. The first 5 normals mix two conditional normals."""
    h = X - np.sum(z[:5]*z[:5], axis=0)
    w = np.sqrt(np.maximum(h, 0.))
    v = z[6]*z[6]

    def terminal(b):
        y = ((w+b)**2 + v)/X
        return np.where(h > 0., (S0/D)*y*y*np.sqrt(y), 0.)

    return (terminal(z[5]), terminal(-z[5]) if anti else None)


def batch(m, method, anti, seed, stream):
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, stream])))
    if method == 2:
        return exact(rng.standard_normal((7, m)), anti)
    s = np.full(m, S0)
    other = s.copy() if anti else None
    for _ in range(STEPS):
        z = rng.standard_normal(m)
        s = advance(s, z, 1./STEPS, method)
        if anti:
            other = advance(other, -z, 1./STEPS, method)
    return s, other


def statistics(s, anti):
    """Reduce individual draws or independent pair means on the host."""
    if not np.isfinite(s).all() or s.min() < 0:
        raise ValueError("Invalid terminal value")
    x = D*s - S0
    y = D*np.maximum(s-K, 0.)
    if anti:
        x = .5*(x[::2]+x[1::2])
        y = .5*(y[::2]+y[1::2])
    return (x.sum(), y.sum(), (x*x).sum(), (y*y).sum(), (x*y).sum(),
            s.size-np.count_nonzero(s))


class CUDA:
    def __init__(self, n, seed):
        import cupy as cp
        self.cp = cp
        cp.cuda.Device(0).use()
        self.data = cp.empty(max(131072, n), dtype=cp.float64)
        code = '#define HW4_CUDA 1\n'+(HERE/'cev_core.h').read_text(encoding='ascii')
        self.kernel = cp.RawKernel(code, 'simulate', options=('--std=c++17',))
        print("CuPy", cp.__version__, cp.cuda.runtime.getDeviceProperties(0)['name'],
              file=sys.stderr, flush=True)
        ref = np.loadtxt(HERE/'hw4_probe.csv', delimiter=',').reshape(3, 256)
        for method in range(3):
            test = np.empty(256)
            self.compute(test, 0, 128, seed, method, 1)
            np.testing.assert_allclose(test, ref[method], atol=1e-7, rtol=0.)

    def compute(self, dst, start, count, seed, method, anti):
        for i in range(0, count, 65536):
            q = min(65536, count-i)
            k = i*(1+anti)
            size = q*(1+anti)
            args = (self.data, np.uint32(start+i), np.uint32(seed), np.int32(method),
                    np.int32(anti), np.uint32(q))
            self.kernel(((q+127)//128,), (128,), args)
            self.data[:size].get(out=dst[k:k+size], blocking=True)


def trial(n, method, anti, seed, host, pool=None, gpu=None):
    stride = 1+anti
    m = n//stride
    cpu = m if gpu is None else (m//10 if pool else 0)

    def fill(j, a, b):
        p, q = batch(b-a, method, anti, seed, j)
        host[stride*a:stride*b:stride] = p
        if anti:
            host[2*a+1:2*b:2] = q

    jobs = []
    # Fixed partitioning makes the NumPy samples independent of worker scheduling.
    if cpu:
        blocks = 26 if gpu is None else 15
        for j in range(blocks):
            args = (j, j*cpu//blocks, (j+1)*cpu//blocks)
            if pool:
                jobs.append(pool.submit(fill, *args))
            else:
                fill(*args)
    if gpu:
        gpu.compute(host[stride*cpu:n], cpu, m-cpu, seed, method, anti)
    for job in jobs:
        job.result()
    return statistics(host[:n], anti)


def main(mode, workers, n, reps, base, fixed):
    started = clock()
    gpu = CUDA(n, base) if mode in ('gpu','hybrid') else None
    pool = ThreadPoolExecutor(workers) if mode in ('cpu','hybrid') else None
    host = np.empty(n)
    setup = clock()-started
    try:
        for method, name in enumerate(METHODS):
            for anti in (0, 1):
                mark = clock()
                trial(min(20000,n), method, anti, 42, host, pool, gpu)
                warm = clock()-mark
                for j in range(reps):
                    seed = base if fixed else base+j
                    mark = clock()
                    stats = trial(n, method, anti, seed, host, pool, gpu)
                    sec = clock()-mark
                    price = stats[1]/(n//(1+anti))
                    print(f"Python {mode} {name} {'paired' if anti else 'plain'} "
                          f"run {j+1} C={price:.7f}  {sec:.6f} s", file=sys.stderr, flush=True)
                    print(method,anti,j+1,seed,sec,setup,warm,*stats,sep=',',flush=True)
    finally:
        if pool:
            pool.shutdown()


if __name__ == '__main__':
    if len(sys.argv)!=7 or sys.argv[1] not in ('serial','cpu','gpu','hybrid'):
        raise SystemExit("usage: python cev.py MODE WORKERS PATHS REPS SEED FIXED")
    main(sys.argv[1], *map(int,sys.argv[2:]))

