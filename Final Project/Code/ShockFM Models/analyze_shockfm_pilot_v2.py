"""Exploratory comparison of detector-independent dense ShockFM scores.
Uses train scores for calibration, validation for descriptive comparisons.
No test data, engineered labels, P&L or external data.
"""
from __future__ import annotations
import argparse,json,csv,hashlib
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent.parent

def load_day(folder, day):
    with np.load(folder/f"scores_{day}.npz",allow_pickle=False) as a:
        t=a["close_us"];s=a["surprisal"].astype(float);m=a["markov_nll"];x=a["state"]
        h=a["pre_event_hidden"]
    if not (len(t)==len(s)==len(m)==len(x)==len(h) and s.shape==m.shape
            and x.shape[1]==9 and np.all(np.diff(t)>0)):
        raise ValueError("Invalid source score arrays")
    if not all(np.isfinite(z).all() for z in (s,m,x,h)):
        raise ValueError("Nonfinite score arrays")
    return t,s,m,x,h

def raw_features(t,x):
    """At target close, all features are known; first or gap row is invalid."""
    adjacent=np.r_[False,np.diff(t)==1_000_000]
    depth=x[:,7]+x[:,8]
    return np.column_stack([x[:,2],x[:,3],abs(x[:,1]),x[:,5],
                abs(np.diff(depth,prepend=depth[:1])),abs(np.diff(x[:,6],prepend=x[:1,6]))]),adjacent

def tail_score(v,sorted_train):
    # Conservative empirical upper-tail score for ties, with finite-sample smoothing.
    return -np.log((len(sorted_train)-np.searchsorted(sorted_train,v,side="left")+1)/(len(sorted_train)+1))

def future_excursion(t,x,horizon):
    price=x[:,0]
    out=np.full(len(t),np.nan)
    if len(t)<=horizon:return out
    windows=np.lib.stride_tricks.sliding_window_view(price,horizon+1)
    # A true uninterrupted horizon; no crossing gaps/day boundary.
    ok=t[horizon:]-t[:-horizon]==horizon*1_000_000
    out[:len(ok)]=np.where(ok,abs(windows[:,1:]-windows[:,:1]).max(axis=1),np.nan)
    return out

def peak_indices(t,score,n,min_gap=15):
    chosen=[]
    for j in np.argsort(-score,kind="stable"):
        if not np.isfinite(score[j]):continue
        if all(abs(int(t[j])-int(t[k]))>=min_gap*1_000_000 for k in chosen):
            chosen.append(j)
        if len(chosen)==n:break
    return np.array(chosen,dtype=int)

def summarize(x,f,ix):
    y=x[ix];z=f[ix]
    return {"n":len(ix),"no_trade_fraction":float(np.mean(y[:,4]==0)),
            "zero_last_trade_return_fraction":float(np.mean(y[:,1]==0)),
            "mean_event_count":float(np.mean(y[:,2])),"mean_traded_volume":float(np.mean(y[:,3])),
            "mean_absolute_return":float(np.mean(abs(y[:,1]))),
            "spread_two_ticks_or_more_fraction":float(np.mean(y[:,5]>=.5)),
            "median_l1_total_depth":float(np.median(y[:,7]+y[:,8])),
            "mean_abs_obi":float(np.mean(abs(y[:,6]))),
            "future_complete_n":int(np.isfinite(z).sum()),
            "mean_future_max_abs_displacement":float(np.mean(z[np.isfinite(z)])) if np.isfinite(z).any() else None,
            "future_ge_half_point_n":int(np.sum(z>=.5)),
            "future_ge_half_point_fraction":float(np.mean(z[np.isfinite(z)]>=.5)) if np.isfinite(z).any() else None}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-name",default="pilot01a_e30")
    p.add_argument("--score-dir",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--horizon",type=int,default=20)
    args=p.parse_args()
    if args.horizon<1: p.error("Positive horizon required")
    folder=args.score_dir or ROOT/"outputs/shockfm_training_v2"/args.run_name/"dense_scores_best"
    out=args.out or folder/"exploratory_analysis_v1"
    if out.exists():raise FileExistsError(out)
    meta=json.loads((folder/"score_summary.json").read_text())
    train=[r for r in meta["per_day"] if r["split"]=="train"];val=[r for r in meta["per_day"] if r["split"]=="val"]
    if not train or not val:raise ValueError("Missing train/validation score days")
    rawtrain=[];s_train=[];m_train=[];grouptrain=[]
    for r in train:
        t,s,m,x,h=load_day(folder,r["day"])
        a,adj=raw_features(t,x)
        rawtrain.append(a[adj]);s_train.append(s.sum(1));m_train.append(m.sum(1));grouptrain.append(s)
    rawtrain=np.sort(np.concatenate(rawtrain),axis=0)
    grouptrain=np.sort(np.concatenate(grouptrain),axis=0)
    threshold={"shockfm":float(np.quantile(np.concatenate(s_train),.99)),
               "markov":float(np.quantile(np.concatenate(m_train),.99))}
    records=[];rows=[]
    for r in val:
        t,s,m,x,h=load_day(folder,r["day"]);s1=s.sum(1);m1=m.sum(1)
        a,adj=raw_features(t,x)
        raw=sum(tail_score(a[:,j],rawtrain[:,j]) for j in range(a.shape[1]))
        balanced=sum(tail_score(s[:,j],grouptrain[:,j]) for j in range(s.shape[1]))
        scores={"shockfm":s1,"markov":m1,"shockfm_minus_markov":s1-m1,
                "event_count":x[:,2],"absolute_return":abs(x[:,1]),
                "raw_tail_sum":raw,"group_tail_sum":balanced}
        f=future_excursion(t,x,args.horizon);elig=np.flatnonzero(adj & np.isfinite(f))
        n=max(1,int(len(elig)*.01))
        if not len(elig):raise ValueError("No eligible validation seconds")
        top={k:elig[np.argsort(-v[elig],kind="stable")[:n]] for k,v in scores.items()}
        peaks={k:peak_indices(t,np.where(adj,v,-np.inf),30) for k,v in scores.items()}
        report={"day":r["day"],"n":len(t),"pearson_total_score":float(np.corrcoef(s1,m1)[0,1]),
                "dense_mean_shockfm":float(s1.mean()),"dense_mean_markov":float(m1.mean()),
                "train99_exceedances":{"shockfm":int(np.sum(s1>threshold["shockfm"])),"markov":int(np.sum(m1>threshold["markov"]))},
                "all_eligible":summarize(x,f,elig),
                "matched_top_one_percent":{},"retrospective_peaks":{}}
        for k in scores:
            report["matched_top_one_percent"][k]={**summarize(x,f,top[k]),
                "exact_overlap_with_shockfm":len(set(top[k])&set(top["shockfm"])),
                "exact_overlap_with_markov":len(set(top[k])&set(top["markov"]))}
            report["retrospective_peaks"][k]={**summarize(x,f,peaks[k]),
                "exact_overlap_with_shockfm":len(set(peaks[k])&set(peaks["shockfm"])),
                "exact_overlap_with_markov":len(set(peaks[k])&set(peaks["markov"]))}
            for rank,j in enumerate(peaks[k],1):
                rows.append({"day":r["day"],"ranking":k,"rank":rank,
                  "close_ts_raw":str(np.datetime64(int(t[j]),"us")),"ranking_score":float(scores[k][j]),
                  "shockfm_nll":float(s1[j]),"markov_nll":float(m1[j]),
                  "event_count":float(x[j,2]),"traded_volume":float(x[j,3]),"price_change":float(x[j,1]),
                  "spread":float(x[j,5]),"obi":float(x[j,6]),"l1_bid":float(x[j,7]),"l1_ask":float(x[j,8]),
                  "future_max_abs_displacement":float(f[j]) if np.isfinite(f[j]) else ""})
        records.append(report)
    result={"scope":"DESCRIPTIVE DEVELOPMENT ONLY; same validation dates were used in checkpoint selection; rankings retrospective",
        "horizon_seconds":args.horizon,"train_score_99_thresholds":threshold,
        "raw_tail_features":["event_count","volume_sum","abs_ret_1","spread","abs_change_l1_total_depth","abs_change_obi"],
        "tail_method":"sum of conservative train-only empirical negative log upper-tail probabilities",
        "top_budget":"floor 1% of common eligible validation seconds, complete future horizon and past adjacency; ties stable by time",
        "peaks":"30 retrospectively ranked per day/method, 15s separation; not causal real-time alerts",
        "future_measure":"max absolute last-trade price displacement in following horizon; not execution or directional returns",
        "no_test_scored":True,"source_score_summary_sha256":hashlib.sha256((folder/"score_summary.json").read_bytes()).hexdigest(),
        "validation":records}
    out.mkdir(parents=True,exist_ok=False)
    (out/"analysis_summary.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    with (out/"comparison_peaks.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(json.dumps(result,indent=2))
    print("COMPLETE",out)

if __name__=="__main__":main()
