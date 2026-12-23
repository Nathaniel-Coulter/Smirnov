"""Single launcher for HW4. Does not install software or change system settings."""
import argparse
import csv
from datetime import datetime
import json
import math
import os
from pathlib import Path
import platform
import shutil
from statistics import mean, median, variance
import subprocess as sp
import sys
import time
import zipfile

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
OUT = ROOT/'outputs'
EXE = SRC/('hw4_cev.exe' if os.name=='nt' else 'hw4_cev')
os.chdir(SRC)
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
os.environ['PYTHONUNBUFFERED']='1'
ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument('scope',nargs='?',choices=('full','cpu','gpu','quick'),default='full')
ap.add_argument('--workers',type=int,default=13)
ap.add_argument('--hybrid-workers',type=int,default=15)
ap.add_argument('--reps',type=int,default=3)
ap.add_argument('--fixed-seed',action='store_true')
ap.add_argument('--label',default='',help='Optional hardware/settings note')
args = ap.parse_args()
if not (1<=args.workers<=256 and 1<=args.hybrid_workers<=256 and 1<=args.reps<=1000):
    ap.error('Invalid worker or repetition count')
quick = args.scope=='quick'
N, REPS = (20000,1) if quick else (1000000,args.reps)
BASE = 2026
OUT.mkdir(exist_ok=True)
stamp = 'HW4_'+args.scope+'_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_'
prefix = str(OUT/stamp)
meta = dict(start=datetime.now().astimezone().isoformat(),system=platform.platform(),
            processor=platform.processor(),logical_cpus=os.cpu_count(),settings=vars(args),
            paths=N,repetitions=REPS,seed=BASE,errors=[],complete=False)
rows = []
prices = []
methods = ['Euler','Milstein','Exact']
series = {'serial':1,'cpu':args.workers,'gpu':0,'hybrid':args.hybrid_workers}
if args.scope=='gpu':
    series = {m:series[m] for m in ('gpu','hybrid')}
if args.scope=='cpu':
    series = {m:series[m] for m in ('serial','cpu')}
expected = 2*len(series)*3*2*REPS
meta['expected_timings']=expected


def record_error(msg):
    print('WARNING:',msg,flush=True)
    meta['errors'].append(str(msg))


def info(cmd):
    try:
        p=sp.run(cmd,capture_output=True,text=True,errors='replace',timeout=45)
        return p.stdout.strip() if p.returncode==0 else ''
    except (OSError, sp.TimeoutExpired):
        return ''


def environment():
    candidates=[Path(sys.executable)]
    for folder in [ROOT,ROOT.parent]:
        for env in ['.venv','.hw3env','.hw4env']:
            candidates.append(folder/env/'Scripts'/'python.exe')
    if shutil.which('python'):
        candidates.append(Path(shutil.which('python')))
    normal = plot = cuda = None
    for p in dict.fromkeys(candidates):
        if not p.is_file():
            continue
        deps = info([p,'-c','import numpy as n,sys; print(sys.version.split()[0],n.__version__)'])
        if not deps:
            continue
        if normal is None:
            normal = str(p)
            meta['cpu_python_numpy']=deps
        if plot is None and info([p,'-c','import matplotlib; print(matplotlib.__version__)']):
            plot = str(p)
        if 'gpu' in series and cuda is None:
            dev = info([p,'-c','import cupy as c,numpy as n,sys; assert c.cuda.runtime.getDeviceCount()>0; print(sys.version.split()[0],n.__version__,c.__version__,c.cuda.runtime.getDeviceProperties(0)["name"])'])
            if dev:
                cuda = str(p)
                meta['cuda_python_numpy_cupy_gpu']=dev
        if normal and plot and ('gpu' not in series or cuda):
            break
    if normal is None:
        raise RuntimeError('NumPy unavailable. Activate your environment and run python -m pip install numpy matplotlib')
    if not plot:
        record_error('Matplotlib unavailable. To plot, install matplotlib in the active environment.')
    if 'gpu' in series and not cuda:
        record_error('No working CuPy CUDA device in the active, .venv, .hw3env or .hw4env environments. See README.')
    return normal,plot,cuda


def write_csv(suffix,records,append=False):
    if not records:
        return
    dest=Path(prefix+suffix+'.csv')
    first=not append or not dest.exists()
    with dest.open('a' if append else 'w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        if first:
            w.writeheader()
        w.writerows(records)


def save_run(lang,mode,workers,line,model):
    method,av,rep,seed,wall,setup,warm,sx,sy,sxx,syy,sxy,zeros=map(float,line.strip().split(','))
    method,av,rep,seed,zeros=map(int,(method,av,rep,seed,zeros))
    if not (0<wall and all(map(math.isfinite,[wall,setup,warm,sx,sy,sxx,syy,sxy]))):
        raise ArithmeticError("Invalid timing or sample moment")
    m=N//(1+av)
    name=methods[method]
    cpu={'serial':N,'cpu':N,'hybrid':N//10,'gpu':0}[mode]
    backend=('OpenCL' if lang=='cpp' else 'CUDA') if mode in ('gpu','hybrid') else 'CPU'
    rng='Philox' if lang=='cpp' or mode=='gpu' else ('PCG64+Philox' if mode=='hybrid' else 'PCG64')
    key=dict(language=lang,mode=mode,backend=backend,cpu_workers=workers,method=name,
             steps=1 if method==2 else 250,antithetic=av,repeat=rep,seed=seed,
             paths=N,observations=m,cpu_paths=cpu,gpu_paths=N-cpu,rng=rng)
    t=dict(**key,wall_seconds=wall,wall_milliseconds=1000*wall,paths_per_second=N/wall,
           process_setup_s=setup,warmup_s=warm,absorbed_paths=zeros,
           discounted_stock=100+sx/m,raw_price=sy/m,sum_x=sx,sum_y=sy,sum_x2=sxx,sum_y2=syy,sum_xy=sxy)
    rows.append(t)
    write_csv('timings',[t],True)
    vx=(sxx-sx*sx/m)/(m-1)
    vy=(syy-sy*sy/m)/(m-1)
    cov=(sxy-sx*sy/m)/(m-1)
    # For Euler and Milstein, center on the discretized deterministic drift.
    # The benchmark does not use clipped paths as valid stock-control runs.
    target=0. if method==2 else 100*math.expm1(250*math.log1p(.03/250)-.03)
    if zeros and method!=2:
        raise ArithmeticError("Grid path crossed zero. Stock-control centering needs review.")
    for use_cv in (0,1):
        b=model['pilot_beta'][name+str(av)] if use_cv else 0.
        est=sy/m-b*(sx/m-target)
        sample_var=vy-2*b*cov+b*b*vx
        if not (sample_var>0. and vx>0.):
            raise ArithmeticError('Invalid sample variance')
        se=math.sqrt(sample_var/m)
        err=est-model['price']
        z=err/se
        estimator=('AV+CV' if av else 'CV') if use_cv else ('AV' if av else 'plain')
        p=dict(**key,estimator=estimator,price=est,analytical=model['price'],error=err,
               abs_error=abs(err),se=se,z=z,ci_low=est-1.96*se,ci_high=est+1.96*se,
               covered95=int(abs(z)<=1.96),beta=b,discounted_stock_target=100+target,
               correlation=cov/math.sqrt(vx*vy),sample_variance=sample_var,
               estimator_variance=sample_var/m,variance_time=se*se*wall,
               efficiency=1/(se*se*wall),wall_seconds=wall,wall_milliseconds=wall*1000)
        prices.append(p)
        write_csv('prices',[p],True)
        if abs(z)>7.:
            record_error(f'Outlier z={z:.2f} in {lang} {mode} {name} {estimator} seed {seed}')


def summarize():
    groups={}
    for p in prices:
        key=tuple(p[k] for k in ('language','mode','method','estimator'))
        groups.setdefault(key,[]).append(p)
    result=[]
    for key,g in groups.items():
        w=[p['wall_seconds'] for p in g]
        md=median(w)
        mse=mean(p['error']**2 for p in g)
        num=len(set(p['seed'] for p in g))
        result.append(dict(language=key[0],mode=key[1],method=key[2],estimator=key[3],
                       paths=N,repetitions=len(w),distinct_seeds=num,
                       median_s=md,median_ms=1000*md,mean_s=mean(w),
                       sample_time_variance_s2=variance(w) if len(w)>1 else '',
                       min_s=min(w),max_s=max(w),paths_per_s=N/md,
                       mean_price=mean(p['price'] for p in g),mean_se_per_run=mean(p['se'] for p in g),
                       max_abs_z=max(abs(p['z']) for p in g),covered95=sum(p['covered95'] for p in g),
                       mse=mse if num>1 else '',rmse=math.sqrt(mse) if num>1 else '',
                       mse_time_efficiency=1/(mse*md) if num>1 and mse>0 else '',
                       median_variance_time_efficiency=median(p['efficiency'] for p in g)))
    write_csv('summary',result)
    print('\nQ1(b,c) | Euler, 250 steps, plain | %s paths'%format(N,','))
    for row in result:
        if row['method']=='Euler' and row['estimator']=='plain':
            print("  {language:6} {mode:7}  median {median_s:.6f} s  ({median_ms:.3f} ms)  mean C={mean_price:.7f}".format(**row))
    # Compare shared draws within the matching implementation families.
    shared={}
    for p in prices:
        if p['rng'] not in ('Philox','PCG64'):
            continue
        k=tuple(p[f] for f in ('rng','method','estimator','seed'))
        shared.setdefault(k,[]).append(p['price'])
    gap=max((max(v)-min(v) for v in shared.values()),default=0.)
    meta['max_shared_stream_price_gap']=gap
    if gap>1.e-7:
        record_error('Matching streams differ by more than 1e-7')
    meta.update(timings=len(rows),estimates=len(prices))
    meta['complete']=not meta['errors'] and len(rows)==expected and len(prices)==2*expected
    meta['end']=datetime.now().astimezone().isoformat()
    Path(prefix+'environment.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
    archive=Path(prefix+'results.zip')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(OUT.glob(stamp+'*')):
            if f.suffix in ('.json','.csv','.pdf','.png','.log','.npz'):
                z.write(f,f.name)
    print('\n%s | %d/%d timings, %d estimator records'%('COMPLETE' if meta['complete'] else 'PARTIAL',len(rows),expected,len(prices)))
    print('Results:',archive)


def main():
    print(f'Q1 | {N:,} paths | {REPS} run(s) per case | {expected} timed simulations')
    print('Output prefix:',prefix)
    py,plot,cu=environment()
    meta['gpu_info']=info(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv,noheader'])
    print('CPU Python / NumPy:',meta['cpu_python_numpy'])
    print('GPU:',meta['gpu_info'] or 'nvidia-smi unavailable')
    compiler=shutil.which('g++')
    cpp_ok=False
    if compiler:
        meta['compiler']=info([compiler,'--version']).split('\n')[0]
        flags=['-O3','-std=c++17','-pthread','-march=native']
        meta['compiler_flags']=flags
        print('Compiling with',meta['compiler'])
        rc=sp.call([compiler,*flags,'cev.cpp','-o',str(EXE)]+([] if os.name=='nt' else ['-ldl']))
        cpp_ok=(rc==0)
        if cpp_ok:
            with open('hw4_probe.csv','w') as f:
                sp.run([EXE,'probe','1','2000','1',str(BASE),'0'],stdout=f,check=True)
    if not cpp_ok:
        record_error('g++ missing or compile failed. C++ and CUDA checks unavailable.')
    sp.run([py,'studies.py',prefix,'prepare'],check=True)
    model=json.loads(Path(prefix+'model.json').read_text(encoding='utf8'))
    cmds={'cpp':[str(EXE)],'python':[py,'cev.py']}
    ready={'cpp':cpp_ok,'python':bool(cu and cpp_ok)}
    if 'gpu' in series:
        for lang in cmds:
            if not ready[lang]:
                continue
            cmd=cmds[lang] if lang=='cpp' else [cu,'cev.py']
            print(f'Checking {lang} GPU path agreement ...')
            test=sp.run(cmd+['gpu','0','2000','1',str(BASE),'0'],capture_output=True,text=True,errors='replace')
            Path(prefix+lang+'_gpu_check.log').write_text(test.stderr,encoding='utf8')
            ready[lang]=test.returncode==0
            if not ready[lang]:
                print(test.stderr[-1800:])
                record_error(lang+' GPU test failed. See GPU check log. Other backends will continue.')
            else:
                print('GPU check passed.')
    if plot:
        print('Rendering all 5,000 trajectories ...')
        if sp.call([plot,'studies.py',prefix,'paths']):
            record_error('Path plot failed.')
    for mode,workers in series.items():
        device=mode in ('gpu','hybrid')
        for lang,cmd in cmds.items():
            if (device and not ready[lang]) or (lang=='cpp' and not cpp_ok):
                continue
            if device and lang=='python':
                cmd=[cu,'cev.py']
            print(f'\n{lang} {mode}, {workers} CPU workers | {len(rows)}/{expected} timings saved')
            start=len(rows)
            with sp.Popen(cmd+[mode,str(workers),str(N),str(REPS),str(BASE),str(int(args.fixed_seed))],
                          stdout=sp.PIPE,text=True) as proc:
                for line in proc.stdout:
                    save_run(lang,mode,workers,line,model)
            if proc.returncode or len(rows)-start!=6*REPS:
                record_error(f'Incomplete worker {lang} {mode} (exit {proc.returncode})')
    print('\nRunning coupled grid comparison ...')
    if sp.call([py,'studies.py',prefix,'quick' if quick else 'full']):
        record_error('Grid study failed.')


if __name__=='__main__':
    started=time.perf_counter()
    try:
        main()
    except (Exception,KeyboardInterrupt) as exc:
        record_error(repr(exc))
        raise
    finally:
        meta['suite_seconds_before_packaging']=time.perf_counter()-started
        summarize()
    sys.exit(0 if meta['complete'] else 1)

