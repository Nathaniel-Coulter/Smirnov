"""Convert V2 250ms dataset to exact native one-second bars, preserving splits.
Reads only trade columns from raw Parquet to recover exact within-second range.
Does not rebuild order book state or change source artifacts.
"""
from __future__ import annotations
import argparse,json,hashlib,time
from datetime import datetime,timedelta
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent.parent
COUNTS=["event_count","volume_sum","buy_count","sell_count","bid_event_count",
        "ask_event_count","book_event_count","trade_event_count"]
STATES=["price_last","best_bid","best_ask","spread","mid","microprice",
        "l1_bid_size","l1_ask_size","l1_obi"]

def sha(path):
    with path.open("rb") as f:
        h=hashlib.sha256()
        for block in iter(lambda:f.read(1024*1024),b""):h.update(block)
    return h.hexdigest()

def raw_trade_ranges(path,start,end):
    import polars as pl
    # Naive integer microseconds are merely converted to the original naive clock.
    epoch=datetime(1970,1,1)
    left=epoch+timedelta(microseconds=int(start));right=epoch+timedelta(microseconds=int(end))
    df=(pl.scan_parquet(path)
        .filter((pl.col("ts")>=left)&(pl.col("ts")<right)&(pl.col("level")==1)&(pl.col("type")==2)
                &pl.col("price").cast(pl.Float64).is_finite()&(pl.col("price")>0)
                &pl.col("volume").cast(pl.Float64).is_finite()&(pl.col("volume")>0))
        .group_by(pl.col("ts").dt.truncate("1s").alias("second"))
        .agg(pl.len().alias("n"), pl.col("volume").cast(pl.Float64).sum().alias("volume"),
             pl.col("price").max().alias("high"),pl.col("price").min().alias("low"))
        .sort("second").collect())
    close=df["second"].cast(pl.Int64).to_numpy()+1_000_000
    n=(end-start)//1_000_000
    i=(close-start)//1_000_000-1
    if len(i) and (i.min()<0 or i.max()>=n or len(np.unique(i))!=len(i)):
        raise ValueError("Raw trade groups outside expected seconds")
    ct=np.zeros(n,dtype=np.float64);vol=np.zeros(n,dtype=np.float64);rg=np.zeros(n,dtype=np.float64)
    ct[i]=df["n"].to_numpy();vol[i]=df["volume"].to_numpy()
    rg[i]=df["high"].to_numpy()-df["low"].to_numpy()
    return ct,vol,rg

def aggregate(bars,valid,ages,close,features,counts,volume,ranges):
    ix={f:i for i,f in enumerate(features)}
    if len(bars)!=len(valid) or len(close)!=len(valid) or len(ages)!=len(close):
        raise ValueError("Source lengths differ")
    if np.any(np.diff(close)!=250_000) or (int(close[0])-250_000)%1_000_000:
        raise ValueError("Source not aligned to whole-second 250ms grid")
    n=len(bars)//4
    q=bars[:4*n].reshape(n,4,len(features))
    b=q[:,-1].copy()
    for f in COUNTS:b[:,ix[f]]=q[:,:,ix[f]].sum(axis=1)
    nt=b[:,ix["trade_event_count"]];vol=b[:,ix["volume_sum"]]
    np.testing.assert_array_equal(nt,counts,err_msg="Raw trade count mismatch")
    np.testing.assert_array_equal(vol,volume,err_msg="Raw traded volume mismatch")
    if not np.isfinite(ranges).all() or np.any(ranges<0) or np.any(ranges[nt==0]!=0):
        raise ValueError("Invalid exact trade range")
    # A full-second range cannot be smaller than any constituent quarter range.
    if np.any(ranges+1e-10<q[:,:,ix["bar_range"]].max(axis=1)):
        raise ValueError("Raw range smaller than quarter range")
    b[:,ix["bar_range"]]=ranges
    b[:,ix["avg_size"]]=np.divide(vol,nt,out=np.zeros(n),where=nt>0)
    buys=b[:,ix["buy_count"]];sells=b[:,ix["sell_count"]]
    b[:,ix["side_imbalance"]]=np.divide(buys-sells,buys+sells,out=np.zeros(n),where=buys+sells>0)
    px=b[:,ix["price_last"]];ret=np.diff(px,prepend=np.nan)
    b[:,ix["ret_1"]]=ret;b[:,ix["abs_ret_1"]]=abs(ret);b[:,ix["ret_from_start"]]=np.nan
    return b,valid[:4*n].reshape(n,4).all(axis=1),ages[3:4*n:4],close[3:4*n:4]

def windows(b,valid,close,features,warmup):
    ix={f:i for i,f in enumerate(features)}
    first=int(np.ceil(warmup/10))*10
    starts=np.arange(first,len(b)-19,10,dtype=np.int64)
    bad=np.r_[0,np.cumsum(~valid)]
    starts=starts[(bad[starts+20]-bad[starts])==0]
    x=b[starts[:,None]+np.arange(20)].copy()
    x[:,0,ix["ret_1"]]=x[:,0,ix["abs_ret_1"]]=0
    px=x[:,:,ix["price_last"]]
    x[:,:,ix["ret_from_start"]]=px-px[:,:1]
    if not np.isfinite(x).all():raise ValueError("Nonfinite valid sequence")
    return x.astype(np.float32),close[starts]-1_000_000

def self_test():
    from build_shockfm_sequence_dataset_v2 import FEATURES
    ix={f:i for i,f in enumerate(FEATURES)}
    b=np.zeros((8,len(FEATURES)),dtype=float)
    b[:,ix["price_last"]]=[100,101,100,99,99,99,99,99]
    b[:,ix["trade_event_count"]]=[1,2,1,1,0,0,0,0]
    b[:,ix["volume_sum"]]=[1,5,2,3,0,0,0,0]
    b[:,ix["bar_range"]]=[0,.5,0,0,0,0,0,0]
    b[:,ix["buy_count"]]=[1,2,0,0,0,0,0,0]
    b[:,ix["sell_count"]]=[0,0,1,1,0,0,0,0]
    a,v,ag,t=aggregate(b,np.ones(8,bool),np.zeros((8,3)),250_000*np.arange(1,9),
                       FEATURES,np.array([5,0]),np.array([11,0]),np.array([2.5,0]))
    assert a[0,ix["price_last"]]==99 and a[0,ix["bar_range"]]==2.5
    assert a[0,ix["avg_size"]]==2.2 and np.isclose(a[0,ix["side_imbalance"]],.2)
    assert a[1,ix["trade_event_count"]]==a[1,ix["bar_range"]]==0
    assert t.tolist()==[1000000,2000000]
    print("PASS: multi-quarter activity, exact range, volume, imbalance, empty second, closing state.")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",type=Path,default=ROOT/"data/processed/shockfm_dataset_v2/pilot02")
    p.add_argument("--out",type=Path)
    p.add_argument("--raw-root",type=Path)
    p.add_argument("--self-test",action="store_true")
    args=p.parse_args()
    self_test()
    if args.self_test:return
    import polars as pl
    src=args.dataset;out=args.out or src.with_name(src.name+"_1s")
    if out.exists():raise FileExistsError(out)
    schema=json.loads((src/"shockfm_schema.json").read_text(encoding="utf-8"))
    if (schema["step_ms"],schema["seq_len"],schema["lookback_s"],schema["stride_s"])!=(250,80,20,10):
        raise ValueError("Expected V2 250ms source")
    if schema["max_rows_per_day"]!=0:raise ValueError("Row-capped inputs are not supported")
    raw=args.raw_root or Path(schema["raw_source"])
    fs=schema["sequence_features"];ix={f:i for i,f in enumerate(fs)}
    source_x=np.load(src/"shockfm_sequences.npy",mmap_mode="r",allow_pickle=False)
    source_meta=pl.read_parquet(src/"shockfm_meta.parquet")
    if list(source_x.shape)!=schema["shape"] or source_meta.height!=len(source_x):
        raise ValueError("Source sequence/meta mismatch")
    out.mkdir(parents=True,exist_ok=False)
    xs=[];reports=[];offset=0
    for r in schema["per_day"]:
        begun=time.perf_counter();day=r["day"];y,m,d=day.split("-")
        path=raw/f"year={y}"/f"month={m}"/f"day={d}"/"part-000.parquet"
        if path.stat().st_size!=r["source_size"]:raise ValueError(f"Raw size changed: {day}")
        with np.load(src/f"bars_{day}.npz",allow_pickle=False) as f:
            b=f["bars"];v=f["valid"];age=f["age_seconds"];t=f["close_us"]
        start=int(t[0])-250_000;end=int(t[(len(t)//4)*4-1])
        ct,vol,rg=raw_trade_ranges(path,start,end)
        b1,v1,a1,t1=aggregate(b,v,age,t,fs,ct,vol,rg)
        x,starts=windows(b1,v1,t1,fs,schema["warmup_s"])
        n=r["windows"];mm=source_meta.slice(offset,n)
        if len(x)!=n:raise ValueError(f"Window count mismatch {day}: {len(x)} vs {n}")
        np.testing.assert_array_equal(starts,mm["start_us"].to_numpy(),err_msg=f"{day} starts")
        np.testing.assert_array_equal(starts+20_000_000,mm["end_us"].to_numpy(),err_msg=f"{day} ends")
        if mm["date_ymd"].to_list()!=[day]*n or mm["split"].to_list()!=[r["split"]]*n:
            raise ValueError("Date/split mismatch")
        # Reconcile all existing window state and summed counts, not just totals.
        old=source_x[offset:offset+n].reshape(n,20,4,len(fs))
        for f in STATES:np.testing.assert_array_equal(x[:,:,ix[f]],old[:,:,-1,ix[f]],err_msg=f"{day} {f}")
        for f in COUNTS:np.testing.assert_array_equal(x[:,:,ix[f]],old[:,:,:,ix[f]].sum(axis=2),err_msg=f"{day} {f}")
        offset+=n;xs.append(x)
        np.savez(out/f"bars_{day}.npz",bars=b1,valid=v1,age_seconds=a1,close_us=t1)
        q=b[:len(b1)*4,ix["event_count"]].reshape(-1,4)
        rep={"day":day,"split":r["split"],"windows":n,"bars":len(b1),"valid_bars":int(v1.sum()),
             "empty_bars":int(np.sum(b1[:,ix["event_count"]]==0)),
             "raw_trade_count_complete_seconds":int(ct.sum()),"raw_traded_volume_complete_seconds":int(vol.sum()),
             "quarter_phase_message_counts":q.sum(0).astype(int).tolist(),
             "raw_range_max":float(rg.max()),"elapsed_s":round(time.perf_counter()-begun,3)}
        reports.append(rep);print(json.dumps(rep),flush=True)
    if offset!=len(source_x):raise ValueError("Source total row mismatch")
    X=np.concatenate(xs);np.save(out/"shockfm_sequences.npy",X)
    source_meta.write_parquet(out/"shockfm_meta.parquet")
    tr=X[:schema["splits"]["train"][1]]
    stats={}
    for j,f in enumerate(fs):
        z=tr[:,:,j].ravel()
        stats[f]={"min":float(z.min()),"max":float(z.max()),"std":float(z.std(dtype=np.float64)),
                  "zero_fraction":float(np.mean(z==0)),"quantiles_01_50_99":np.quantile(z,[.01,.5,.99]).tolist()}
    s={**schema,"version":"pilot-native-1s-v2","step_ms":1000,"seq_len":20,"shape":list(X.shape),
       "bar_range":"exact raw trade maximum minus minimum within each complete second; zero without trades",
       "bar_validity":"all four constituent 250ms bars valid; conservative source gating",
       "per_day":reports,"training_feature_stats":stats,"parent_schema_sha256":sha(src/"shockfm_schema.json"),
       "parent_dataset":str(src),"script_sha256":sha(Path(__file__))}
    (out/"shockfm_schema.json").write_text(json.dumps(s,indent=2),encoding="utf-8")
    print("COMPLETE",X.shape,out,"All source windows and state/count channels reconciled.",flush=True)

if __name__=="__main__":main()
