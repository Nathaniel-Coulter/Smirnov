"""HW3 / 250step. Each run prices both European calls from one shared sample.
CPU: NumPy on worker threads. GPU: CUDA C++ via CuPy RawKernel.
Timing repeats reuse seed 2026. Hybrid assigns a fixed fraction of every
checkpoint to the CPU so that all runs use exactly the requested path count.
"""
import argparse
import csv
import math
import os
import platform
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median
import numpy as np

STEPS = 250
SPOT, RATE, SIGMA, YEARS = 50., .04, .20, 1.
DT = YEARS / STEPS
DRIFT, SCALE = (RATE - SIGMA**2/2)*DT, SIGMA*math.sqrt(DT)
K = (50., 51.)
PV = math.exp(-RATE*YEARS)
COUNTS = (20_000, 40_000, 60_000, 10_000_000)
SEED = 2026
CUDA_CODE = r"""
typedef unsigned int u32;
typedef unsigned long long u64;
typedef struct { u32 a,b,c,d; } Words;

static __device__ __forceinline__ Words random4(u32 path, u32 group, u32 key) {
    u32 a=path, b=group, c=0, d=0, second=0;
    for (int round=0; round<10; ++round) {
        u64 left=(u64)a*0xd2511f53u, right=(u64)c*0xcd9e8d57u;
        a=(u32)(right>>32) ^ key ^ b;
        c=(u32)(left>>32) ^ second ^ d;
        b=(u32)right;
        d=(u32)left;
        key+=0x9e3779b9u;
        second+=0xbb67ae85u;
    }
    Words w={a,b,c,d};
    return w;
}

// Two independent standard normals from Box-Muller. Use open-interval uniforms.
static __device__ __forceinline__ double advance2(double s, u32 a, u32 b, double muStep, double volStep) {
    double u=((double)a+0.5)/4294967296.0;
    double v=((double)b+0.5)/4294967296.0;
    double radius=sqrt(-2.0*log(u)), angle=6.2831853071795864769*v;
    s*=exp(muStep+volStep*(radius*cos(angle)));
    s*=exp(muStep+volStep*(radius*sin(angle)));
    return s;
}

static __device__ __forceinline__ double simulatePath(u32 id, u32 key, double start, double muStep,
                                  double volStep, int nSteps) {
    double s=start;
    for (int j=0; j<nSteps; j+=4) {
        Words z=random4(id,(u32)(j/4),key);
        s=advance2(s,z.a,z.b,muStep,volStep);
        if (j+2<nSteps) s=advance2(s,z.c,z.d,muStep,volStep);
    }
    return s;
}

// Direct GBM law. Each Box-Muller pair now supplies two separate paths.
static __device__ __forceinline__ void terminalPair(double* dst,u32 a,u32 b,double start,double muT,double sigT) {
    double radius=sqrt(-2.0*log(((double)a+0.5)/4294967296.0));
    double angle=6.2831853071795864769*((double)b+0.5)/4294967296.0;
    dst[0]=start*exp(muT+sigT*(radius*cos(angle)));
    dst[1]=start*exp(muT+sigT*(radius*sin(angle)));
}
static __device__ __forceinline__ void terminal4(double* dst,u32 first,u32 key,double start,double muT,double sigT) {
    Words z=random4(first/4,0,key);
    terminalPair(dst,z.a,z.b,start,muT,sigT);
    terminalPair(dst+2,z.c,z.d,start,muT,sigT);
}
extern "C" __global__ void prices(double* out, u32 offset, u32 n, u32 key,
                                  double start, double drift, double scale, int steps) {
    u32 i=blockIdx.x*blockDim.x+threadIdx.x;
    if(steps==1) {
        if(i>=n/4) return;
        terminal4(out+4*i,offset+4*i,key,start,drift,scale);
    } else if(i<n) {
        out[i]=simulatePath(offset+i,key,start,drift,scale,steps);
    }
}

"""


def bs(k):
    def phi(x):
        return 0.5*math.erfc(-x/math.sqrt(2))
    d = (math.log(SPOT/k)+(RATE+SIGMA**2/2)*YEARS)/(SIGMA*math.sqrt(YEARS))
    return SPOT*phi(d) - k*PV*phi(d-SIGMA*math.sqrt(YEARS))


def transform(x):
    """Each row represents one independent trajectory. Reuse the shock buffer."""
    x *= SCALE
    x += DRIFT
    np.exp(x, out=x)
    if STEPS == 250:
        np.cumprod(x, axis=1, out=x)
    return SPOT*x[:, -1]


def stats(s):
    a = np.maximum(s-K[0], 0.)*PV
    b = np.maximum(s-K[1], 0.)*PV
    return np.array([a.sum(), (a*a).sum(), b.sum(), (b*b).sum()])


def cpu_chunk(job):
    # Streams depend on chunk IDs, never worker count or completion order.
    first, size = job
    rng = np.random.Generator(np.random.PCG64([SEED, first]))
    batch = 2000 if STEPS == 250 else 100_000
    work = np.empty((min(size, batch), STEPS))
    result = np.zeros(4)
    for offset in range(0, size, batch):
        z = work[:min(batch, size-offset)]
        rng.standard_normal(out=z)
        result += stats(transform(z))
    return result


def reference(path):
    """Scalar reference for the embedded GPU code, independent of the CUDA compiler."""
    mask = 2**32-1
    def uniforms(group):
        a, b, c, d = (path if STEPS==250 else path//4), group, 0, 0
        k, h = SEED, 0
        for _ in range(10):
            u, v = a*0xD2511F53, c*0xCD9E8D57
            a, b, c, d = (v>>32)^b^k, v&mask, (u>>32)^d^h, u&mask
            k, h = (k+0x9E3779B9)&mask, (h+0xBB67AE85)&mask
        return [(x+0.5)/2**32 for x in (a,b,c,d)]
    factors = []
    for group in range((STEPS+3)//4):
        uv = uniforms(group)
        for i in (0,2):
            r, theta = math.sqrt(-2*math.log(uv[i])), 2*math.pi*uv[i+1]
            factors.extend((r*math.cos(theta), r*math.sin(theta)))
    shocks = factors[:250] if STEPS==250 else [factors[path%4]]
    return SPOT*math.exp(DRIFT*STEPS + SCALE*sum(shocks))


class GPU:
    def __init__(self, device):
        try:
            import cupy as cp
        except ImportError as exc:
            raise SystemExit("GPU mode needs CuPy. See the Windows instructions.") from exc
        self.cp = cp
        cp.cuda.Device(device).use()
        self.name = cp.cuda.runtime.getDeviceProperties(device)['name']
        if isinstance(self.name, bytes):
            self.name = self.name.decode()
        self.kernel = cp.RawKernel(CUDA_CODE, "prices", options=("--std=c++17",))
        self.capacity = 256_000
        self.data = cp.empty(self.capacity, dtype=cp.float64)
        self.host = np.empty(self.capacity)
        for base in (0, 9_999_984):
            x = self.stock(base, 16)
            np.testing.assert_allclose(x, [reference(i) for i in range(base,base+16)],
                                       rtol=1e-9, atol=1e-8)
        self.sync()

    def sync(self):
        self.cp.cuda.get_current_stream().synchronize()

    def stock(self, first, size):
        assert first%4 == size%4 == 0
        threads = size//4 if STEPS == 1 else size
        self.kernel(((threads+255)//256,), (256,), (self.data, np.uint32(first),
                    np.uint32(size), np.uint32(SEED), np.float64(SPOT),
                    np.float64(DRIFT), np.float64(SCALE), np.int32(STEPS)))
        # Blocking host transfer, followed by the same payoff reduction as CPU.
        self.data[:size].get(out=self.host[:size], blocking=True)
        return self.host[:size]

    def chunk(self, first, n):
        result = np.zeros(4)
        for i in range(0,n,self.capacity):
            result += stats(self.stock(first+i, min(n-i,self.capacity)))
        return result


def simulate(counts, pool, gpu, share):
    prefix, start, cpu_n = np.zeros(4), 0, 0
    rows = []
    for stop in counts:
        n = stop-start
        on_cpu = n if gpu is None else int(n*share/4)*4
        cpu_n += on_cpu
        futures = []
        if pool:
            stride = 20_000 if STEPS==250 else 100_000
            for i in range(0,on_cpu,stride):
                futures.append(pool.submit(cpu_chunk, (start+i,min(on_cpu-i,stride))))
        if gpu:
            prefix += gpu.chunk(start+on_cpu,n-on_cpu)
        for future in futures:
            prefix += future.result()
        for j,k in enumerate(K):
            a,b = prefix[2*j:2*j+2]
            m = a/stop
            se = math.sqrt((b-m*a)/(stop-1)/stop)
            rows.append((stop,int(k),float(m),se))
        start = stop
    if gpu:
        gpu.sync()
    return rows,cpu_n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    select = parser.add_mutually_exclusive_group()
    for mode in ('cpu','gpu','hybrid'):
        select.add_argument('--'+mode, dest='mode', action='store_const', const=mode)
    parser.set_defaults(mode='cpu')
    parser.add_argument('--threads',type=int,default=10)
    parser.add_argument('--repeat',type=int,default=3)
    parser.add_argument('--quick',action='store_true',help='Stop at 60,000 paths')
    parser.add_argument('--device',type=int,default=0)
    parser.add_argument('--cpu-share',type=float,default=.02,help='Hybrid CPU fraction')
    parser.add_argument('--out',type=Path,default=Path(__file__).resolve().parent.parent/'outputs')
    args = parser.parse_args()
    if not (1<=args.threads<=256 and 1<=args.repeat<=100 and .001<=args.cpu_share<=.999):
        parser.error("threads 1..256, repeat 1..100, cpu-share 0.001..0.999")
    args.out.mkdir(parents=True, exist_ok=True)
    counts = COUNTS[:3] if args.quick else COUNTS
    total = counts[-1]
    workers = 0 if args.mode=='gpu' else args.threads
    print(f"Python {STEPS} step(s), {args.mode}, {workers} CPU workers, {total:,} paths",flush=True)
    setup = time.perf_counter()
    np.testing.assert_allclose([bs(k) for k in K],[4.962526858637219,4.462856677501851],
                               rtol=0,atol=1e-11)
    test = np.random.default_rng(9).standard_normal((5,STEPS))
    expected = SPOT*np.exp(DRIFT*STEPS+SCALE*test.sum(axis=1))
    np.testing.assert_allclose(transform(test),expected,rtol=1e-12)
    gpu = GPU(args.device) if args.mode!='cpu' else None
    pool = ThreadPoolExecutor(workers) if workers else None
    if gpu:
        print(f"CUDA device {gpu.name}. CPU reference checks passed.",flush=True)
    share = args.cpu_share if args.mode=='hybrid' else 0.
    try:
        if pool:
            list(pool.map(cpu_chunk, [(i*2000,2000) for i in range(workers)]))
        simulate(COUNTS[:3],pool,gpu,share)
        setup_s = time.perf_counter()-setup
        tag = f'py_{STEPS}_{args.mode}_{workers}_{time.time_ns()}_{os.getpid()}'
        times, prices = [], []
        for r in range(1,args.repeat+1):
            print(f"Starting timed run {r}/{args.repeat}",flush=True)
            t0 = time.perf_counter()
            rows,ncpu = simulate(counts,pool,gpu,share)
            wall = time.perf_counter()-t0
            prefix = [tag,r,'python',STEPS,args.mode,workers,total,SEED]
            backend = {'cpu':'PCG64','gpu':'Philox','hybrid':'PCG64+Philox'}[args.mode]
            times.append(prefix+[backend,ncpu,total-ncpu,setup_s,wall,total/wall,
                platform.python_version(),np.__version__,gpu.cp.__version__ if gpu else '',
                gpu.name if gpu else ''])
            print(f"  {wall:.6f} s | {total/wall:,.0f} paths/s | CPU {ncpu:,} GPU {total-ncpu:,}")
            for n,k,m,se in rows:
                if not (math.isfinite(m) and math.isfinite(se) and m>0 and se>0):
                    raise ArithmeticError('Invalid estimate')
                ref = bs(k)
                prices.append(prefix+[n,k,m,se,ref,m-ref,m-1.96*se,m+1.96*se])
                if r==1 or n==total:
                    print(f"  {n:>10,}  K={k}  price={m:.9f}  SE={se:.8f}  BS={ref:.9f}")
    finally:
        if pool:
            pool.shutdown()
    common = 'session,run,language,steps,mode,threads,total_paths,seed,'
    for label,fields,data in [
        ('timing','rng,cpu_paths,gpu_paths,setup_seconds,wall_seconds,paths_per_second,version,numpy,cupy,gpu_name',times),
        ('prices','paths,strike,estimate,std_error,black_scholes,mc_minus_bs,ci_low,ci_high',prices)]:
        dest = args.out / f'{tag}_{label}.csv'
        with dest.open('x', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow((common+fields).split(','))
            writer.writerows(data)
        print(dest)
    print(f"Median {median(t[12] for t in times):.6f} s | setup and warm-up {setup_s:.4f} s")


if __name__ == '__main__':
    main()
