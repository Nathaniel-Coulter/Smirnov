"""Development-only frozen latent probe; no model refit or test dates.
Prediction origin: close of PREVIOUS second; hidden corresponds to preceding
19 bins. Target: maximum absolute last-trade displacement over next 20 seconds.
Raw control has preceding 19 scored states, not all original token inputs.
Fixed ridge penalty, standardized from training dates only.
"""
import argparse,json,os,hashlib
os.environ.setdefault("OPENBLAS_NUM_THREADS","2")
os.environ.setdefault("OMP_NUM_THREADS","2")
import numpy as np
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent

def data(folder,day,horizon):
    with np.load(folder/f"scores_{day}.npz",allow_pickle=False) as a:
        t=a["close_us"]; x=a["state"].astype(float); h=a["pre_event_hidden"].astype(float)
    if x.shape!=(len(t),9) or h.shape!=(len(t),128) or np.any(np.diff(t)<=0):
        raise ValueError("Unexpected source arrays")
    # Anchor j-1; context j-19..j-1; target j..j+horizon-1.
    j=np.arange(19,len(t)-horizon+1)
    j=j[(t[j+horizon-1]-t[j-19])==(horizon+18)*1_000_000]
    base=np.column_stack((x[:,1],abs(x[:,1]),np.log1p(x[:,2]),np.log1p(x[:,3]),
        np.log1p(x[:,4]),x[:,5],x[:,6],np.log1p(x[:,7]),np.log1p(x[:,8])))
    hist=base[j[:,None]+np.arange(-19,0)]
    # First return includes a pre-context price: exclude it at earliest bin.
    hist[:,0,:2]=0
    raw=np.column_stack((hist.reshape(len(j),-1),hist.mean(1),hist.std(1),
        hist[:,-3:].mean(1),x[j-1,0]-x[j-19,0]))
    future=x[j[:,None]+np.arange(horizon),0]
    y=abs(future-x[j-1,0,None]).max(1)
    return raw,h[j],y

def stats(A,y):
    n=len(A);s=A.sum(0); yy=np.log1p(y)
    return n,s,A.T@A,A.T@yy,yy.sum()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--score-dir",type=Path,default=ROOT/"outputs/shockfm_training_v2/pilot02_e30/dense_scores_best")
    p.add_argument("--out",type=Path);p.add_argument("--horizon",type=int,default=20)
    a=p.parse_args(); folder=a.score_dir; out=a.out or folder/"latent_probe_v1.json"
    if out.exists():raise FileExistsError(out)
    s=json.loads((folder/"score_summary.json").read_text())
    if s["test_scored"]:raise ValueError("Unexpected test scores")
    train=[r["day"] for r in s["per_day"] if r["split"]=="train"]
    val=[r["day"] for r in s["per_day"] if r["split"]=="val"]
    total=None
    for day in train:
        raw,h,y=data(folder,day,a.horizon);A=np.column_stack((raw,h))
        t=stats(A,y)
        total=t if total is None else tuple(x+z for x,z in zip(total,t))
    n,sx,xx,xy,sy=total; mu=sx/n; my=sy/n
    cov=xx/n-np.outer(mu,mu); sd=np.sqrt(np.maximum(cov.diagonal(),0))
    sd[sd<1e-10]=1
    cov=cov/sd[:,None]/sd[None,:]; rhs=(xy/n-mu*my)/sd
    nr=raw.shape[1];nh=h.shape[1]
    eig=np.linalg.eigvalsh(cov[nr:,nr:]);eig=np.maximum(eig,0)
    pe=eig/eig.sum(); pr=float(1/(pe@pe)); effective=float(np.exp(-np.sum(pe[pe>0]*np.log(pe[pe>0]))))
    # Fixed ridge: minimize average squared log-target error + .01 ||beta||^2.
    models={"train_mean":(np.array([],int),np.array([]))}
    for name,idx in {"raw_history":np.arange(nr),"latent":np.arange(nr,nr+nh),"raw_plus_latent":np.arange(nr+nh)}.items():
        models[name]=(idx,np.linalg.solve(cov[np.ix_(idx,idx)]+.01*np.eye(len(idx)),rhs[idx]))
    reports=[]
    for day in val:
        raw,h,y=data(folder,day,a.horizon);A=(np.column_stack((raw,h))-mu)/sd; z=np.log1p(y)
        report={"day":day,"n":len(y),"all_mean_excursion":float(y.mean()),"models":{}}
        for name,(idx,beta) in models.items():
            pred=A[:,idx]@beta+my;err=z-pred;k=max(1,len(y)//100)
            chosen=np.argsort(-pred,kind="stable")[:k]
            report["models"][name]={"log_rmse":float(np.sqrt(np.mean(err**2))),
               "log_r2_vs_validation_mean":float(1-np.sum(err**2)/np.sum((z-z.mean())**2)),
               "top1pct_mean_excursion":float(y[chosen].mean()) if len(idx) else None,
               "top1pct_count":k if len(idx) else None,
               "log_correlation":float(np.corrcoef(pred,z)[0,1]) if len(idx) else None}
        reports.append(report)
    result={"scope":"Exploratory development; same validation days used for checkpoint selection; no test scored",
        "horizon":a.horizon,"time_origin":"previous scored second close; forecast includes scored target second",
        "raw_control":"19 prior scored states: returns (earliest return zeroed), log1p trade/message counts and sizes, spread and OBI; raw history and summary moments; not all source token features",
        "ridge_penalty":.01,"train_n":int(n),"raw_dimensions":nr,"latent_dimensions":nh,
        "standardized_latent_covariance_eigen_effective_rank":effective,"standardized_latent_covariance_participation_ratio":pr,
        "largest_10_eigenvalues":eig[-10:][::-1].tolist(),"train_dates":train,"validation":reports,
        "source_score_summary_sha256":hashlib.sha256((folder/"score_summary.json").read_bytes()).hexdigest()}
    out.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=="__main__":main()
