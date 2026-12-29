"""Canonical01 final numerical freeze and holdout v2: separate freeze and digest-approved evaluate commands.

Freeze: verify development provenance, replay training calibration, preserve
all scoring fits, specify primary contrast. No test bar or token reads.
Evaluate: only the twenty reserved dates, fixed parameters, daily resumable
outputs; no model training, fit, threshold tuning, or changed source files.
Requires existing Canonical01 scripts and completed representation ablation.
"""
from __future__ import annotations
import argparse, csv, json, os, time, math
from collections import defaultdict
import audit_shockfm_canonical01_preholdout_v1 as audit
import analyze_shockfm_statistical_baselines_v1 as stat
import analyze_shockfm_engineered_comparison_v1_1 as va
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
import analyze_shockfm_representation_ablation_v1 as ab
import analyze_shockfm_native_events_v1 as nat
import analyze_shockfm_transitions_v2 as v2
import score_shockfm_v3 as sc1
import score_shockfm_250ms_v4 as sc4
import fit_shockfm_tokenizer_v3 as tok

ROOT=Path(__file__).resolve().parent.parent
SEEDS=ab.SEEDS
OUT=v2.OUTCOMES
POLICIES=ab.POLICIES
SEC=1_000_000
TEST=('2024-10-15', '2024-10-16', '2024-10-17', '2024-10-18', '2024-10-21', '2024-10-22', '2024-10-23', '2024-10-24', '2024-10-25', '2024-10-28', '2024-10-29', '2024-10-30', '2024-10-31', '2024-11-01', '2024-11-04', '2024-11-05', '2024-11-06', '2024-11-07', '2024-11-08', '2024-11-11')
FAMILIES={"native_block":["native_block"],"pca":["pca"],
          "random_projection":[f"rp_{s}" for s in SEEDS],
          "random_transformer":[f"random_transformer_{s}" for s in SEEDS]}
LINEAR=["pca",*[f"rp_{s}" for s in SEEDS]]
NEW=LINEAR+FAMILIES["random_transformer"]
PROTOCOL={
 "version":"canonical01-holdout-v2",
 "status":"Prospective for Canonical01 reserved test dates only; chosen using development results, not a preregistration of the whole research project.",
 "model_selection":"Width 128, seed 2026, both resolutions, original checkpoints; width256 is development-only capacity ablation. Seed 17/29 are development robustness, not independently replicated test samples. Retain original Pilot03 endpoint; do not select the larger observed 1s effect as primary.",
 "primary":{"resolution":"250ms","policy":"retrospective_equal_budget",
    "outcome":"activity_shift5","contrast":"trained minus arithmetic mean of three random Transformer seeds; paired equal-weight date-level refined matched differences"},
 "key_secondary":{"resolution":"250ms","policy":"retrospective_equal_budget",
    "outcome":"post_to_late_activity","contrast":"same paired trained-minus-random-Transformer contrast"},
 "supporting":"1s replication, chronological thresholds, native/PCA/random projection, all individual seeds, other existing outcomes, absolute and matched outcomes, coverage and rates. No positive price-excursion requirement.",
 "interpretation":"Report primary magnitude, sign, date-level coverage and uncertainty without post-hoc endpoint switching. Positive mean and majority of available paired dates supports directional replication; not proof of significance, causality or economic returns. Missing pairs disclosed, no imputation. If no matched days, inconclusive.",
 "uncertainty":"Descriptive percentile interval from 10000 paired date resamples, RNG 2026; assumes exchangeable dates and is fragile with twenty potentially serially dependent dates. No independent-event inference or multiplicity-adjusted significance claims.",
 "context":"Exact existing 19-second rolling context, common whole-second decision grid; no within-target information in hidden at t-1; adjacent hidden difference known at close t. Eligibility requires full observed history and future outcome coverage; retrospective common universe.",
 "score":"Existing full 128d centered correlation Mahalanobis RMS with ridge .05; native per-position 20d block metric. Frozen training-only projections, moments, thresholds, matching cuts.",
 "selection":"Strict score > training threshold in chronological order, 20s cooldown; separate retrospective equal-budget ranked selection (not executable online), round(eligible seconds / 3600 * 12.5) per day, stable ties.",
 "matching":"Existing refined strata (date, raw-clock hour, current event-count quartiles, past 5s activity tertiles, absolute return bin, early-to-recent state-change tertile); exclude unselected controls strictly within 20s of any picked event; >=20 controls per stratum; no causal effect claim.",
 "test_dates":list(TEST),"random_seeds":list(SEEDS),
 "test_policy":"No test token NLL or predictive regression evaluation in this script. One frozen event evaluation. Resume interrupted execution only under identical frozen inputs and code. No tuning, retraining or changing endpoints after test access. No production use.",
 "scope_decision":"Historical engineered comparison remains development-only because prior project exposure and archive completeness are unresolved. No historical archive payload is read. Forecasting probes remain development-only. Clock remains native naive microsecond; timezone/DST and contract/roll unverified.",
 "statistical_controls":list(stat.BASELINES),
 "statistical_calibration":"Replay the original training-only V-B.1 moments and thresholds including CUSUM count shortfall; preserve exact prior fits.",
 "trajectory":"All selected methods, both policies; offsets -10 through +20, six V-B.1 state variables; equal-date means and pointwise IID-date intervals, both absolute levels and per-date offset -10 differences.",
 "block_uncertainty":"Noncircular overlapping moving blocks of length 3 and 5 dates; 10000 resamples, seed 2026, truncate to n. No block intervals if any dates missing. Descriptive.",
 "development_replay":"Replay all training metric moments, matching cuts and thresholds; replay all 20 validation dates from caches; full independent model forward and outcome/selection smoke test on first validation date. No new development selection."
}



AUDIT_SHA = "089b606e99632a62a07eb86e6fc71f72ade0b0b2a5757e736fa5dcf5a70d4238"
AUDIT_SOURCE_SHA = "d3f8b1c8d8c62e0c886c81535f7fa58fca2b4c55012e72d4dd84e40913ca623e"
STATDIR = ROOT/"outputs/shockfm_statistical_baselines_canonical01_v1"

def audited_inputs(a, rehash=True, allow_own_marker=False):
    require(v2.sha(a.audit_report)==AUDIT_SHA,"Audit report differs from reviewed copy")
    require(v2.sha(Path(audit.__file__))==AUDIT_SOURCE_SHA,"Audit source mismatch")
    r=read(a.audit_report)
    require(r["status"]=="PASS_METADATA_AND_HASH_AUDIT" and not r["errors"]
            and not r["authorizes_test_access"] and not r["test_content_read"]
            and len(r["checks"])==1244 and all(c["status"]=="PASS" for c in r["checks"]),
            "Preholdout audit did not pass")
    require(r["dates"]==audit.DATES and tuple(r["dates"]["test"])==TEST
            and not r["known_holdout_markers"],"Audit split/marker mismatch")
    require(len(r["file_hashes"])==898,"Audit file count mismatch")
    files={str(a.audit_report.resolve()):AUDIT_SHA,str(Path(audit.__file__).resolve()):AUDIT_SOURCE_SHA}
    for rel,rec in r["file_hashes"].items():
        p=audit.content_path(ROOT,rel)
        if rehash:require(v2.sha(p)==rec["sha256"],f"Audited bytes changed: {rel}")
        files[str(p)]=rec["sha256"]
    require(len(r["raw_partition_metadata"])==160 and len(r["reserved_bar_metadata"])==40,"Audit metadata coverage")
    for rec in r["raw_partition_metadata"]+r["reserved_bar_metadata"]:
        p=audit.resolved(ROOT,rec["path"])
        st=p.stat()
        require((st.st_size,st.st_mtime_ns)==(rec["bytes"],rec["mtime_ns"]),f"Audited metadata changed: {p}")
    for folder in (ROOT/"outputs").glob("*canonical01*holdout*"):
        if allow_own_marker and folder.resolve()==a.out.resolve():continue
        for name in ("EVALUATION_STARTED.json","holdout_summary.json","freeze_manifest.json"):
            require(not (folder/name).exists(),f"Existing holdout artifact: {folder/name}")
    for day in TEST:
        for _,sf,_ in paths(a).values():
            require(not (sf/f"scores_{day}.npz").exists(),"Unexpected reserved score in development directory")
    return r,files

def add_moment(acc,k,z):
    m=v2.moments(z)
    acc[k]=m if k not in acc else tuple(u+v for u,v in zip(acc[k],m))

def match_strata(tt,xx,past,y,m):
    return (((tt//(3600*SEC)%24)*36+np.searchsorted(m["activity_cuts"],xx[:,2],side="right")*9+
        np.searchsorted(m["past_activity_cuts"],past,side="right")*3+np.where(abs(xx[:,1])==0,0,np.where(abs(xx[:,1])<=.25,1,2)))*3+
        np.searchsorted(m["prechange_cuts"],v2.prechange_strength(y[:,v2.PRECHANGE_SLICE],np.array(m["prechange_scale"])),side="right"))

def frozen_stat_fits(record):
    return {k:tuple(np.asarray(v[z],dtype=float) for z in ("mean","sd","invsqrt"))
            for k,v in record["statistical_calibration"].items()}

def event_record(tt,y,strata,score,threshold,budget):
    events={}
    for pol,ix in zip(POLICIES,(nat.chronological(tt,score,threshold),nat.ranked_events(tt,score,budget))):
        nat.check_spacing(tt,ix)
        if pol=="retrospective_equal_budget":require(len(ix)==budget,"Equal budget unavailable")
        events[pol]={"n":len(ix),"events_per_eligible_hour":len(ix)*3600/len(tt),
                     "outcome":dict(zip(OUT,y[ix].mean(0).tolist())) if len(ix) else None,
                     "matched_refined":nat.matched_events(y,tt,ix,strata)}
    return events

def block_ci(dd,ordered,L):
    if set(dd)!=set(ordered) or len(ordered)<L:return None
    z=np.array([dd[d] for d in ordered]); n=len(z)
    rng=np.random.default_rng(2026)
    starts=rng.integers(0,n-L+1,(10000,math.ceil(n/L)))
    ix=(starts[:,:,None]+np.arange(L)).reshape(10000,-1)[:,:n]
    return np.quantile(z[ix].mean(1),[.025,.975]).tolist()

def uncertainty(dd,ordered):
    z=np.array(list(dd.values()),float)
    return {"descriptive_date_bootstrap_95_interval":stat.bootstrap(z),
            "moving_block_3_95_interval":block_ci(dd,ordered,3),
            "moving_block_5_95_interval":block_ci(dd,ordered,5)}

def require(ok,msg):
    if not ok: raise ValueError(msg)


def read(p):return ab.read_json(p)
def write(p,x):ab.write_json(p,x)


def paths(a):
    return {"1s":(a.one_data,a.one_dir,1000),"250ms":(a.quarter_data,a.quarter_dir,250)}


def get_inputs(a):
    old=read(a.ablation/"representation_ablation_summary.json")
    prior=read(a.native_summary)
    m=old["manifest"]
    require(m==read(a.ablation/"manifest.json"),"Ablation manifest mismatch")
    require(not m["linear_only"] and m["dim"]==128 and m["seeds"]==list(SEEDS),"Incomplete ablation")
    require(m["native_summary_sha256"]==v2.sha(a.native_summary),"Native summary changed")
    require(m["ablation_script_sha256"]==v2.sha(Path(ab.__file__)),"Ablation code changed")
    require(m["source_hashes"]==prior["source_hashes"],"Native provenance mismatch")
    s,r,train,val=v2.read_meta(a.one_dir,a.quarter_dir)
    require(len(train)==120 and len(val)==20 and [d[0] for d in train]==m["train_dates"]
        and [d[0] for d in val]==m["validation_dates"],"Canonical01 development split mismatch")
    require(prior["events_per_hour_target"]==12.5 and prior["cooldown_seconds"]==20,"Unexpected event policy")
    require(all(n==old["train_target_events"] for n in old["training_event_counts"].values()),"Training counts mismatch")
    meta={"1s":s,"250ms":r}; inputs={}; files={}
    def note(p):
        p=p.resolve();files[str(p)]=v2.sha(p);return files[str(p)]
    for k,mod in (("transition_v2",v2),("script",nat)):
        require(note(Path(mod.__file__))==m["source_hashes"][k],"Development script mismatch")
    for mod in (tok,sc1,sc4):
        require(note(Path(mod.__file__))==m["code_hashes"][Path(mod.__file__).name],"Scoring source mismatch")
    note(Path(__file__));note(Path(ab.__file__))
    note(a.native_summary);note(a.ablation/"manifest.json")
    require(note(a.ablation/"representation_ablation_summary.json")=="d94b44c10f59d5e2a5f71f415b343d8f92fba2d4f8131c14b394256ed6bdb205","Width128 development result changed")
    require(note(a.width_summary)=="beed22c96887c846701384c86ed2ac563806f7d354abae1326cc14f48e006e6d","Width256 selection evidence changed")
    require(note(a.seed_summary)=="db761c60b72565e3f955686ca49014b87374096d2fca9bfb96ce35cf6a9949b7","Seed robustness evidence changed")
    for res in ("1s","250ms"):
        info=m["model_info"][res]
        cfg=info["config"]
        require(info["training_seed"]==2026 and (cfg["d_model"],cfg["n_layers"],cfg["n_heads"],cfg["d_ff"])==(128,3,4,512),"Frozen canonical architecture/seed mismatch")
    require(train[0][0]=="2024-04-01" and train[-1][0]=="2024-09-16" and val[0][0]=="2024-09-17" and val[-1][0]=="2024-10-14","Unexpected canonical calendar")
    for res,(folder,sf,step) in paths(a).items():
        schema,prov=nat.load_source(folder,meta[res],train+val,step)
        require([x["day"] for x in schema["per_day"] if x["split"]=="test"]==list(TEST),"Reserved test date mismatch")
        for k in ("schema_sha256","token_schema_sha256","token_sha256"):
            require(prov[k]==prior["source_datasets"][res][k],"Native dataset provenance mismatch")
        assert all(x["split"] in ("train","val","test") for x in schema["per_day"])
        spec_path=folder/f"tokens_{res}_v2/token_schema.json";spec=read(spec_path)
        note(folder/"shockfm_schema.json");note(spec_path)
        require(note(sf/"score_summary.json")==m["source_hashes"]["one" if res=="1s" else "quarter"],"Score summary changed")
        require(note(sf.parent/"shockfm_best.pt")==m["model_info"][res]["checkpoint_sha256"],"Checkpoint changed")
        note(sf.parent/"run_config.json")
        note(a.ablation/f"linear_basis_{res}.npz");note(a.ablation/f"metric_{res}.npz")
        inputs[res]=(folder,sf,schema,spec,meta[res])
    import shockfm_model
    require(note(Path(shockfm_model.__file__))==m["model_info"]["1s"]["model_source_sha256"]==m["model_info"]["250ms"]["model_source_sha256"],"Model source changed")
    require(np.__version__==m["numpy"],"NumPy version differs from ablation")
    # Verify existing train/validation files only. No test data are opened here.
    for day,_,_ in train+val:
        known=m["inputs"][day]
        for res,(folder,sf,_,_,_) in inputs.items():
            for p in (folder/f"bars_{day}.npz",sf/f"scores_{day}.npz"):
                require(note(p)==known[str(p.resolve())],f"Changed development input {p}")
    print("PASS: development file, model, dataset and script provenance; test dates still sealed.",flush=True)
    return old,prior,train,val,inputs,files


def read_fits(a,res,rawdim):
    with np.load(a.ablation/f"linear_basis_{res}.npz",allow_pickle=False) as f:
        sd=f["sd"];basis=[f[n] for n in LINEAR]
    require(sd.shape==(rawdim,) and np.all(sd>0) and all(b.shape==(rawdim,128) for b in basis),"Linear fit shape")
    proj=np.concatenate([b/sd[:,None] for b in basis],axis=1).astype(np.float32)
    with np.load(a.ablation/f"metric_{res}.npz",allow_pickle=False) as f:
        fits={f"{res}_{n}":tuple(f[f"{res}_{n}_{k}"] for k in ("mu","sd","invsqrt")) for n in NEW+["trained"]}
    require(all(f[0].shape==(128,) and f[1].shape==(128,) and f[2].shape==(128,128)
            and np.all(f[1]>0) and all(np.isfinite(x).all() for x in f) for f in fits.values()),"Invalid metric fit")
    return proj,fits


def mahal(d,fits,threads):
    # Previous ablation used two BLAS threads for trained scoring.
    out={};rest={}
    for k,z in d.items():
        if k.endswith("_trained"):
            with threadpool_limits(limits=2):
                out.update(v2.shift_scores({k:z},fits))
        else:rest[k]=z
    with threadpool_limits(limits=threads):out.update(v2.shift_scores(rest,fits))
    return {k:z for k,z in out.items() if k.endswith("_mahal")}


def load_model_set(a,inputs,old):
    models={}
    for res,(_,sf,_,sp,meta) in inputs.items():
        model=ab.load_models(a,sf,meta,sp,res)
        require(model[-1]==old["manifest"]["model_info"][res],"Inference environment differs from ablation; use same GPU/PyTorch")
        models[res]=model
    return models


def model_deltas(bars,c,j,schema,spec,models,res,batch,trained=True):
    """Use exact original random prefix path and original trained scorer path.
    Trained row i is pre-target, so h[j+1]-h[j] is known at close t[j].
    """
    torch,device,model,random,_=models
    q=1000//schema["step_ms"]
    idx=np.union1d(j,j+1);u=np.searchsorted(idx,j);v=np.searchsorted(idx,j+1)
    r=np.empty((len(idx),len(random),128),np.float32)
    h=np.empty((len(idx),128),np.float32) if trained else None
    for lo in range(0,len(idx),batch):
        sub=idx[lo:lo+batch]; ends=c[sub]-q
        z=ab.prefix_tokens(bars,ends,schema,spec)
        if lo==0:
            starts=c[sub]-20*q+1
            exact=(sc1.window_tokens(bars,starts,schema,spec)[0] if q==1
                   else sc4.window_tokens(bars,starts,schema,spec))
            np.testing.assert_array_equal(z,exact[:,:19*q])
        for k,net in enumerate(random.values()):
            r[lo:lo+len(sub),k]=ab.infer(z,net,torch,device,spec["groups"])
        if trained:
            if q==1:
                h[lo:lo+len(sub)]=ab.infer(z,model,torch,device,spec["groups"])
            else:
                # Reproduce the original 250ms scorer's full causal pass:
                # final_norm position 75 sees only the preceding 19 seconds.
                # Check against strictly prefix-only inference on first batch.
                starts=c[sub]-80+1
                full=sc4.window_tokens(bars,starts,schema,spec)
                tensor=torch.from_numpy(full.astype(np.int64)).to(device)
                captured=[]
                hook=model.final_norm.register_forward_hook(
                    lambda mod,inp,output:captured.append(output[:,75,:].detach()))
                try:
                    with torch.inference_mode():
                        model({g:tensor[:,:79,k] for k,g in enumerate(spec["groups"])})
                finally:hook.remove()
                require(len(captured)==1,"Unexpected full-pass hook count")
                hv=captured[0].float().cpu().numpy()
                if lo==0:
                    np.testing.assert_allclose(hv,ab.infer(z,model,torch,device,spec["groups"]),rtol=1e-3,atol=2e-4)
                h[lo:lo+len(sub)]=hv
    d={f"{res}_{n}":(r[v,k]-r[u,k]).astype(float) for k,n in enumerate(random)}
    if trained:
        require(np.isfinite(h).all(),"Nonfinite trained hidden")
        d[f"{res}_trained"]=h[v].astype(float)-h[u]
    return d,h,idx


def state_from_bars(bars,starts,schema,spec,batch):
    xs=[]
    for i in range(0,len(starts),batch):
        _,d=sc1.window_tokens(bars,starts[i:i+batch],schema,spec)
        xs.append(np.stack([d[f][:,-1] for f in v2.STATE],axis=1))
    return np.concatenate(xs).astype(float)


def freeze(a):
    require(not a.out.exists(),"Output exists; preserve it. Do not refreeze after test access.")
    print("Freezing width128 seed2026; no test bar or token reads.",flush=True)
    audit_record,audit_files=audited_inputs(a)
    old,prior,train,val,inputs,files=get_inputs(a)
    files.update(audit_files)
    require([d[0] for d in train]==audit_record["dates"]["train"] and [d[0] for d in val]==audit_record["dates"]["val"],"Audit date lists differ")
    stats=read(STATDIR/"statistical_baselines_summary.json")
    require(stats["train_dates"]==audit_record["dates"]["train"] and stats["validation_dates"]==audit_record["dates"]["val"],"Statistical dates differ")
    require(v2.sha(Path(stat.__file__))==audit_record["file_hashes"]["src/analyze_shockfm_statistical_baselines_v1.py"]["sha256"],"Stat source mismatch")
    require(v2.sha(Path(va.__file__))==audit_record["file_hashes"]["src/analyze_shockfm_engineered_comparison_v1_1.py"]["sha256"],"Profile source mismatch")
    statcal=defaultdict(list);statmom={};act=[];pact=[];pre=[]
    matching={k:prior[k] for k in ("activity_cuts","past_activity_cuts","prechange_scale","prechange_cuts")}
    statfits=frozen_stat_fits({"statistical_calibration":stats["calibration"]})
    for spec0 in train:
        day=spec0[0];t,x,h,j=ab.data(a,spec0)
        _,_,y,past=v2.parts(t,x,h,j)
        act.append(x[j,2]);pact.append(past);pre.append(y[:,v2.PRECHANGE_SLICE].copy())
        u,_=stat.primitives(x,j)
        for k in ("change","innovation","increments"):add_moment(statmom,k,u[k])
        for k,z in stat.baseline_scores(x,j,statfits).items():statcal[k].append((t[j],z))
        print("MATCH AND STAT FIT",day,flush=True)
    require(sum(map(len,act))==prior["train_eligible_n"]==stats["train_eligible_n"],"Training eligibility mismatch")
    scale,cuts=v2.fit_prechange(np.concatenate(pre))
    for k,z in [("activity_cuts",np.quantile(np.concatenate(act),[.25,.5,.75])),
                ("past_activity_cuts",np.quantile(np.concatenate(pact),[1/3,2/3])),
                ("prechange_scale",scale),("prechange_cuts",cuts)]:
        np.testing.assert_allclose(z,matching[k],rtol=1e-10,atol=1e-12,err_msg=k)
    del act,pact,pre
    for k,mom in statmom.items():
        for got,want in zip(v2.metric(mom),statfits[k]):
            np.testing.assert_allclose(got,want,rtol=1e-7,atol=1e-9,err_msg="stat fit "+k)
    stat_replay={}
    for k,ds in statcal.items():
        th,n=nat.calibrate_event_threshold(ds,stats["train_target"])
        saved=stats["thresholds"][k]
        np.testing.assert_allclose(th,saved,rtol=1e-7,atol=1e-9,err_msg=k)
        fixed=sum(len(nat.chronological(t,z,saved)) for t,z in ds)
        require(n==fixed==stats["baseline_train_counts"][k],"Statistical calibration count differs: "+k)
        stat_replay[k]={"frozen_threshold":saved,"reconstructed_threshold":th,"training_events":n}
    del statcal
    print("PASS: original matching strata and conventional fits/thresholds",flush=True)
    models=load_model_set(a,inputs,old)
    m=old["manifest"]; batch=m["batch_size"];threads=m["threads"]
    fits_native={}; replay={}
    for res,(folder,sf,schema,spec,_) in inputs.items():
        rawdim=19*(1000//schema["step_ms"])*len(nat.CHANNELS)
        proj,fits=read_fits(a,res,rawdim)
        mom=nat.NativeMoments(); metric_mom={}
        # The native block moments were not saved in the preceding study.
        # Reconstruct the identical training-only fit; never use validation or test.
        with threadpool_limits(limits=2):
            for day_spec in train:
                day=day_spec[0];t,x,h,j=ab.data(a,day_spec)
                bars,c=nat.read_native(folder,schema,day,t,x)
                for d in nat.native_deltas(bars,c,j,schema,512):mom.add(d)
                with np.load(a.ablation/"cache"/f"{res}_{day}.npz",allow_pickle=False) as f:
                    np.testing.assert_array_equal(f["t"],t[j]);z=f["delta"]
                require(z.shape==(len(j),len(NEW),128) and np.isfinite(z).all(),"Cache mismatch")
                dd={f"{res}_{n}":z[:,k].astype(float) for k,n in enumerate(NEW)}
                h0=h[0 if res=="1s" else 1]
                dd[f"{res}_trained"]=h0[j+1].astype(float)-h0[j]
                for k,d in dd.items():
                    with threadpool_limits(limits=2 if k.endswith("_trained") else threads):add_moment(metric_mom,k,d)
                print("NATIVE FIT",res,day,flush=True)
            fit=mom.fit()
        fits_native[res]=fit
        require(mom.n==prior["train_eligible_n"],"Native moment count mismatch")
        for k,m0 in metric_mom.items():
            with threadpool_limits(limits=2 if k.endswith("_trained") else threads):
                replay_fit=v2.metric(m0)
            for got,want in zip(replay_fit,fits[k]):
                np.testing.assert_allclose(got,want,rtol=1e-6,atol=1e-8,err_msg=k+" fit")
        del metric_mom
        scores={};native_name=f"{res}_native_block_mahal"
        for i,day_spec in enumerate(train):
            day=day_spec[0];t,x,h,j=ab.data(a,day_spec)
            bars,c=nat.read_native(folder,schema,day,t,x)
            cp=a.ablation/"cache"/f"{res}_{day}.npz"
            files[str(cp.resolve())]=v2.sha(cp)
            with np.load(cp,allow_pickle=False) as f:
                np.testing.assert_array_equal(f["t"],t[j]);z=f["delta"]
            require(z.shape==(len(j),len(NEW),128) and np.isfinite(z).all(),"Cache mismatch")
            if i==0:
                # Recreate initial random weights, token prefixes and deltas
                # before opening test paths; validate against actual ablation cache.
                jj=j[:batch]
                new,hh,idx=model_deltas(bars,c,jj,schema,spec,models[res],res,batch)
                k=0 if res=="1s" else 1
                np.testing.assert_allclose(hh,h[k][idx],rtol=1e-3,atol=2e-4)
                for n in FAMILIES["random_transformer"]:
                    np.testing.assert_allclose(new[f"{res}_{n}"],z[:len(jj),NEW.index(n)],rtol=1e-3,atol=4e-4)
                raw=next(nat.native_deltas(bars,c,jj,schema,batch)).reshape(len(jj),rawdim)
                np.testing.assert_allclose((raw.astype(np.float32)@proj).reshape(len(jj),4,128),
                    z[:len(jj),:4],rtol=1e-4,atol=1e-5)
                print("PASS: frozen linear projections, randomized initializations and trained hidden reproduced.",flush=True)
            d={f"{res}_{n}":z[:,k].astype(float) for k,n in enumerate(NEW)}
            h0=h[0 if res=="1s" else 1]
            d[f"{res}_trained"]=h0[j+1].astype(float)-h0[j]
            zz=mahal(d,fits,threads);raw=[]
            with threadpool_limits(limits=2):
                for delta in nat.native_deltas(bars,c,j,schema,512):raw.append(nat.native_scores(delta,fit)[1])
            zz[native_name]=np.concatenate(raw)
            for name,s in zz.items():scores.setdefault(name,[]).append((t[j],s))
            print("TRAIN REPLAY",res,day,flush=True)
        for name,ds in scores.items():
            th,n=nat.calibrate_event_threshold(ds,old["train_target_events"])
            saved=old["thresholds"][name]
            np.testing.assert_allclose(th,saved,rtol=1e-7,atol=1e-9,err_msg=name)
            require(n==old["training_event_counts"][name],"Training recalibration count mismatch")
            fixed_count=sum(len(nat.chronological(t,s,saved)) for t,s in ds)
            require(abs(fixed_count-n)<=1,"Frozen training threshold replay differs by >1 event")
            replay[name]={"frozen_threshold":saved,"reconstructed_threshold":th,
                          "training_events_at_frozen_threshold":fixed_count,"reconstructed_training_events":n}
        del scores
    # All validation dates: exact historical cache-based event replay.
    vchecks=0
    old_by={r["day"]:r for r in old["validation"]}
    with (STATDIR/"statistical_baselines_daily_metrics.csv").open(newline="",encoding="utf-8-sig") as fh:
        statrows={(r["day"],r["method"],r["policy"],r["outcome"]):r for r in csv.DictReader(fh)}
    require(len(statrows)==5440,"Stat daily table size mismatch")
    for spec0 in val:
        day=spec0[0];t,x,h,j=ab.data(a,spec0);tt=t[j]
        _,_,y,past=v2.parts(t,x,h,j)
        strata=match_strata(tt,x[j],past,y,matching)
        r0=old_by[day];budget=r0["retrospective_budget"]
        require(len(j)==r0["eligible_n"] and budget==round(len(j)/3600*12.5),"Validation grid mismatch")
        zz={}
        for res,(folder,sf,schema,spec,_) in inputs.items():
            rawdim=19*(1000//schema["step_ms"])*len(nat.CHANNELS)
            proj,fits=read_fits(a,res,rawdim)
            with np.load(a.ablation/"cache"/f"{res}_{day}.npz",allow_pickle=False) as f:
                np.testing.assert_array_equal(f["t"],tt);z=f["delta"]
            h0=h[0 if res=="1s" else 1]
            dd={f"{res}_{n}":z[:,k].astype(float) for k,n in enumerate(NEW)}
            dd[f"{res}_trained"]=h0[j+1].astype(float)-h0[j]
            zz.update(mahal(dd,fits,threads))
            bars,c=nat.read_native(folder,schema,day,t,x)
            with threadpool_limits(limits=2):
                zz[f"{res}_native_block_mahal"]=np.concatenate([nat.native_scores(d,fits_native[res])[1] for d in nat.native_deltas(bars,c,j,schema,512)])
        for k,z in zz.items():
            events=event_record(tt,y,strata,z,old["thresholds"][k],budget)
            for pol in POLICIES:
                # Native results may have archive-only fields; compare exact common event fields.
                prev=r0["methods"][k]["events"][pol]
                va.equivalent({u:prev[u] for u in events[pol]},events[pol],day+"/"+k+"/"+pol)
                vchecks+=1
        for k,z in stat.baseline_scores(x,j,statfits).items():
            events=event_record(tt,y,strata,z,stats["thresholds"][k],budget)
            for pol,e in events.items():
                for outcome in OUT:
                    row=statrows[day,k,pol,outcome];match=e["matched_refined"]
                    require(int(row["selected"])==e["n"] and int(row["matched"])==match["matched_n"],"Stat validation count mismatch")
                    for col,v in [("selected_mean",e["outcome"]),("matched_observed",match["observed"]),("matched_reference",match["control"]),("matched_difference",match["difference"])]:
                        want=None if row[col]=="" else float(row[col])
                        got=None if v is None else v[outcome]
                        va.equivalent(want,got,day+"/"+k+"/"+pol+"/"+outcome+"/"+col)
                    vchecks+=1
        print("VALIDATION CACHE REPLAY",day,flush=True)
    require(vchecks==20*(18*2+6*2*len(OUT)),"Replay check count mismatch")
    # Freeze has still never opened a test bar file.
    a.out.mkdir(parents=True,exist_ok=False)
    p=a.out/"native_fits.npz"
    np.savez(p,**{f"{res}_{k}":v for res,fit in fits_native.items() for k,v in zip(("mu","sd","w"),fit)})
    files[str(p.resolve())]=v2.sha(p)
    record={"protocol":PROTOCOL,"source_paths":{k:str(v.resolve()) for k,v in vars(a).items() if isinstance(v,Path)},
        "development_inputs_sha256":files,"threshold_replay":replay,"thresholds":old["thresholds"],
        "statistical_thresholds":{k:stats["thresholds"][k] for k in stat.BASELINES},
        "statistical_calibration":stats["calibration"],"statistical_threshold_replay":stat_replay,
        "validation_replay_checks":vchecks,"audit_sha256":AUDIT_SHA,
        "authorizes_test_access":False,"status":"FROZEN_PENDING_AUTHOR_REVIEW",
        "matching":{"activity_cuts":prior["activity_cuts"],"past_activity_cuts":prior["past_activity_cuts"],
                    "prechange_scale":prior["prechange_scale"],"prechange_cuts":prior["prechange_cuts"]},
        "environment":{"batch_size":batch,"threads":threads,"device":a.device,"numpy":np.__version__,
                       "model_info":m["model_info"]},"test_bar_files_opened":False,
        "created_utc":__import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat()}
    smoke_day=val[0][0]
    # Full independent inference through the actual eventual test path.
    smoke,alerts=eval_day(a,smoke_day,record,inputs,models,allowed={smoke_day})
    prev=old_by[smoke_day]
    require(smoke["eligible_n"]==prev["eligible_n"] and smoke["retrospective_budget"]==prev["retrospective_budget"],"Smoke grid mismatch")
    for name,method in smoke["methods"].items():
        if name in stat.BASELINES:
            for pol,e in method["events"].items():
                for outcome in OUT:
                    r=statrows[smoke_day,name,pol,outcome]
                    require(int(r["selected"])==e["n"] and int(r["matched"])==e["matched_refined"]["matched_n"],"Smoke stat count")
                    for col,v in [("selected_mean",e["outcome"]),("matched_difference",e["matched_refined"]["difference"])]:
                        va.equivalent(None if r[col]=="" else float(r[col]),None if v is None else v[outcome],name+"/"+pol+"/"+outcome)
        else:
            for pol,e in method["events"].items():
                p0=prev["methods"][name]["events"][pol]
                va.equivalent({u:p0[u] for u in e if u!="profile"},{u:v for u,v in e.items() if u!="profile"},"independent smoke "+name+"/"+pol)
    write(a.out/"validation_smoke.json",smoke)
    record["validation_smoke"]={"day":smoke_day,"methods":len(smoke["methods"]),
        "result":"PASS", "sha256":v2.sha(a.out/"validation_smoke.json")}
    record["development_inputs_sha256"][str((a.out/"validation_smoke.json").resolve())]=record["validation_smoke"]["sha256"]
    write(a.out/"freeze_manifest.json",record)
    print("FROZEN",a.out/"freeze_manifest.json",flush=True)
    print("SHA256",v2.sha(a.out/"freeze_manifest.json"),flush=True)
    print("No test bar files opened. Run --evaluate only after reviewing the freeze.",flush=True)


def load_frozen(a):
    fp=a.out/"freeze_manifest.json"
    require(a.approve_sha256==v2.sha(fp),"Supply the exact reviewed freeze digest")
    audited_inputs(a,rehash=False,allow_own_marker=True)
    f=read(fp);require(f["protocol"]==PROTOCOL and f["status"]=="FROZEN_PENDING_AUTHOR_REVIEW" and f["validation_smoke"]["result"]=="PASS","Protocol mismatch")
    require(f["source_paths"]=={k:str(v.resolve()) for k,v in vars(a).items() if isinstance(v,Path)},"Paths differ from freeze")
    require(f["environment"]["device"]==a.device and f["environment"]["numpy"]==np.__version__,"Environment differs from freeze")
    for p,h in f["development_inputs_sha256"].items():require(v2.sha(Path(p))==h,f"Frozen input changed: {p}")
    old=read(a.ablation/"representation_ablation_summary.json")
    s,r,train,val=v2.read_meta(a.one_dir,a.quarter_dir);inputs={}
    for res,(folder,sf,step) in paths(a).items():
        meta=s if res=="1s" else r
        schema,_=nat.load_source(folder,meta,train+val,step)
        spec=read(folder/f"tokens_{res}_v2/token_schema.json")
        require([x["day"] for x in schema["per_day"] if x["split"]=="test"]==list(TEST),"Test dates changed")
        inputs[res]=(folder,sf,schema,spec,meta)
    models=load_model_set(a,inputs,old)
    return f,inputs,models,v2.sha(fp)


def eval_day(a,day,f,inputs,models,allowed=None):
    if allowed is not None:
        require(day in allowed and day not in TEST,"Smoke test must be development only")
    else:
        require(day in TEST and (a.out/"EVALUATION_STARTED.json").exists(),"Reserved access not authorized")
    batch=f["environment"]["batch_size"];threads=f["environment"]["threads"]
    folder,_,schema,spec,_=inputs["1s"]
    with np.load(folder/f"bars_{day}.npz",allow_pickle=False) as b:
        bars=b["bars"];valid=b["valid"];close=b["close_us"]
    starts=sc1.valid_starts(valid,schema["warmup_s"],1000);t=close[starts+19]
    require(np.all(t.astype("datetime64[us]").astype("datetime64[D]")==np.datetime64(day)),"Raw-clock date mismatch")
    x=state_from_bars(bars,starts,schema,spec,batch);j=v2.indices(t)
    require(len(j)>0 and np.isfinite(x).all(),"No eligible state")
    # Outcomes are independent of hidden arrays; V2 parts also computes
    # unused latent differences, so use zero placeholders for those only.
    h0=np.zeros((len(t),128),np.float32)
    _,_,y,past=v2.parts(t,x,[h0,h0],j)
    tt=t[j];xx=x[j];m=f["matching"]
    strata=((tt//(3600*SEC)%24)*36+np.searchsorted(m["activity_cuts"],xx[:,2],side="right")*9+
        np.searchsorted(m["past_activity_cuts"],past,side="right")*3+np.where(abs(xx[:,1])==0,0,np.where(abs(xx[:,1])<=.25,1,2)))
    strata=strata*3+np.searchsorted(m["prechange_cuts"],v2.prechange_strength(y[:,v2.PRECHANGE_SLICE],np.array(m["prechange_scale"])),side="right")
    budget=round(len(j)/3600*12.5);scores={}
    for res,(folder,_,schema,spec,_) in inputs.items():
        bars,c=nat.read_native(folder,schema,day,t,x)
        rawdim=19*(1000//schema["step_ms"])*len(nat.CHANNELS)
        proj,fits=read_fits(a,res,rawdim)
        with np.load(a.out/"native_fits.npz",allow_pickle=False) as z:
            rawfit=tuple(z[f"{res}_{k}"] for k in ("mu","sd","w"))
        projected=[];raw=[]
        for delta in nat.native_deltas(bars,c,j,schema,batch):
            with threadpool_limits(limits=threads):
                projected.append((delta.reshape(len(delta),rawdim).astype(np.float32)@proj).reshape(len(delta),4,128))
            with threadpool_limits(limits=2):raw.append(nat.native_scores(delta,rawfit)[1])
        pp=np.concatenate(projected)
        d={f"{res}_{n}":pp[:,k].astype(float) for k,n in enumerate(LINEAR)}
        d1,_,_=model_deltas(bars,c,j,schema,spec,models[res],res,batch)
        d.update(d1);scores.update(mahal(d,fits,threads))
        scores[f"{res}_native_block_mahal"]=np.concatenate(raw)
    require(set(scores)==set(f["thresholds"]) and all(np.isfinite(z).all() for z in scores.values()),"Score methods mismatch")
    scores.update(stat.baseline_scores(x,j,frozen_stat_fits(f)))
    thresholds={**f["thresholds"],**f["statistical_thresholds"]}
    def means(ix):return dict(zip(OUT,y[ix].mean(0).tolist())) if len(ix) else None
    report={"day":day,"eligible_n":len(j),"retrospective_budget":budget,"all":means(np.arange(len(j))),"methods":{}}
    rows=[]
    for name,score in scores.items():
        top=np.argsort(-score,kind="stable")[:max(1,len(j)//100)]
        method={"top1_n":len(top),"top1":means(top),"top1_matched_refined":v2.matched(y,top,strata),"events":{}}
        for pol,ix in zip(POLICIES,(nat.chronological(tt,score,thresholds[name]),nat.ranked_events(tt,score,budget))):
            nat.check_spacing(tt,ix)
            if pol=="retrospective_equal_budget":require(len(ix)==budget,"Equal budget unavailable")
            method["events"][pol]={"n":len(ix),"events_per_eligible_hour":len(ix)*3600/len(j),"outcome":means(ix),
                "matched_refined":nat.matched_events(y,tt,ix,strata)}
            method["events"][pol]["profile"]=va.close_profile(x,j,ix)
            for i in ix:rows.append({"day":day,"method":name,"policy":pol,
                "close_ts_raw":str(np.datetime64(int(tt[i]),"us")),"score":float(score[i]),**dict(zip(OUT,y[i].tolist()))})
        report["methods"][name]=method
    return report,rows


def aggregate(reports):
    metrics=[];contrasts=[]
    for res in ("1s","250ms"):
        for policy in POLICIES:
            for n in ["trained",*NEW,"native_block"]:
                name=f"{res}_{n}_mahal";es=[r["methods"][name]["events"][policy] for r in reports]
                for k in OUT:
                    vals=[e["matched_refined"]["difference"][k] for e in es if e["matched_refined"]["difference"] is not None]
                    un=[e["outcome"][k] for e in es if e["outcome"] is not None]
                    metrics.append({"resolution":res,"method":name,"policy":policy,"outcome":k,
                      "events":sum(e["n"] for e in es),"matched_events":sum(e["matched_refined"]["matched_n"] for e in es),
                      "days_matched":len(vals),"mean_day_matched_difference":float(np.mean(vals)) if vals else None,
                      "mean_day_unconditional":float(np.mean(un)) if un else None})
            for family,ns in FAMILIES.items():
                for k in OUT:
                    dd={}
                    for r in reports:
                        es=r["methods"]
                        x=es[f"{res}_trained_mahal"]["events"][policy]["matched_refined"]["difference"]
                        cs=[es[f"{res}_{n}_mahal"]["events"][policy]["matched_refined"]["difference"] for n in ns]
                        if x is not None and all(c is not None for c in cs):dd[r["day"]]=float(x[k]-np.mean([c[k] for c in cs]))
                    v=np.array(list(dd.values()))
                    ci=None
                    if len(v)>=2:
                        rng=np.random.default_rng(2026)
                        ci=np.quantile(v[rng.integers(len(v),size=(10000,len(v)))].mean(1),[.025,.975]).tolist()
                    contrasts.append({"resolution":res,"policy":policy,"control_family":family,"outcome":k,
                      "paired_days":len(v),"positive_days":int((v>0).sum()),"mean_paired_day_difference":float(v.mean()) if len(v) else None,
                      "day_differences":dd,**uncertainty(dd,[r["day"] for r in reports])})
    return metrics,contrasts


def secondary_reports(reports):
    metrics=[];contrasts=[];daily=[];profiles=[];profile_mean=[]
    days=[r["day"] for r in reports]
    names=list(reports[0]["methods"])
    for name in names:
        for policy in POLICIES:
            es=[r["methods"][name]["events"][policy] for r in reports]
            for day,e in zip(days,es):
                m=e["matched_refined"]
                for k in OUT:
                    daily.append({"day":day,"method":name,"policy":policy,"outcome":k,"selected":e["n"],"matched":m["matched_n"],
                        "selected_mean":None if e["outcome"] is None else e["outcome"][k],
                        "matched_observed":None if m["observed"] is None else m["observed"][k],
                        "matched_reference":None if m["control"] is None else m["control"][k],
                        "matched_difference":None if m["difference"] is None else m["difference"][k]})
                if e["profile"] is not None:
                    for state,vals in e["profile"].items():
                        for i,z in enumerate(vals):
                            profiles.append({"day":day,"method":name,"policy":policy,"state":state,"offset_s":i-10,
                                             "mean":z,"relative_to_minus10":z-vals[0],"events":e["n"]})
            if name in stat.BASELINES:
                for k in OUT:
                    vals=[e["matched_refined"]["difference"][k] for e in es if e["matched_refined"]["difference"] is not None]
                    raw=[e["outcome"][k] for e in es if e["outcome"] is not None]
                    metrics.append({"method":name,"policy":policy,"outcome":k,"events":sum(e["n"] for e in es),
                        "matched_events":sum(e["matched_refined"]["matched_n"] for e in es),"days_matched":len(vals),
                        "mean_day_matched_difference":float(np.mean(vals)) if vals else None,
                        "mean_day_unconditional":float(np.mean(raw)) if raw else None})
    for res in ("1s","250ms"):
        name=res+"_trained_mahal"
        for k in stat.BASELINES:
            for pol in POLICIES:
                for o in OUT:
                    dd={}
                    for r in reports:
                        a=r["methods"][name]["events"][pol]["matched_refined"]["difference"]
                        b=r["methods"][k]["events"][pol]["matched_refined"]["difference"]
                        if a is not None and b is not None:dd[r["day"]]=float(a[o]-b[o])
                    z=np.array(list(dd.values()))
                    contrasts.append({"resolution":res,"baseline":k,"policy":pol,"outcome":o,
                        "paired_days":len(z),"positive_days":int((z>0).sum()),"mean_paired_day_difference":float(z.mean()) if len(z) else None,
                        "day_differences":dd,**uncertainty(dd,days)})
    g=defaultdict(list)
    for r in profiles:g[(r["method"],r["policy"],r["state"],r["offset_s"])].append(r)
    for key,rs in sorted(g.items()):
        for field in ("mean","relative_to_minus10"):
            z=np.array([r[field] for r in rs]);ci=stat.bootstrap(z)
            profile_mean.append(dict(zip(("method","policy","state","offset_s"),key),normalization=field,
                mean_equal_date=float(z.mean()),days=len(z),events=sum(r["events"] for r in rs),
                date_bootstrap95_low=ci[0] if ci else None,date_bootstrap95_high=ci[1] if ci else None))
    return metrics,contrasts,daily,profiles,profile_mean


def csv_write(p,rows):
    require(bool(rows),f"No rows for {p}")
    tmp=p.with_suffix(".tmp")
    with tmp.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    os.replace(tmp,p)


def evaluate(a):
    f,inputs,models,digest=load_frozen(a)
    if (a.out/"holdout_summary.json").exists():
        raise FileExistsError("Frozen holdout already completed; do not rerun or tune.")
    # Record the test-access boundary before reading even one test bar.
    marker=a.out/"EVALUATION_STARTED.json"
    if marker.exists():
        require(a.resume and read(marker)["freeze_sha256"]==digest,"Evaluation already started. Only --resume with same freeze is allowed.")
    else:
        require(not a.resume,"No started evaluation to resume.")
        with marker.open("x",encoding="utf-8") as fh:
            json.dump({"freeze_sha256":digest,"test_dates":list(TEST),"test_access_authorized":True},fh,indent=2)
            fh.flush();os.fsync(fh.fileno())
    cache=a.out/"holdout_daily";cache.mkdir(exist_ok=True)
    reports=[];rows=[];test_hashes={}
    for day in TEST:
        # Hash only now, after freeze and explicit evaluate command.
        hashes={str((folder/f"bars_{day}.npz").resolve()):v2.sha(folder/f"bars_{day}.npz")
                for folder,*_ in inputs.values()}
        p=cache/f"{day}.json"
        if p.exists():
            d=read(p);require(d["freeze_sha256"]==digest and d["test_inputs_sha256"]==hashes,"Resume input mismatch")
            r,z=d["report"],d["alerts"]
        else:
            start=time.perf_counter();r,z=eval_day(a,day,f,inputs,models)
            write(p,{"freeze_sha256":digest,"test_inputs_sha256":hashes,"report":r,"alerts":z})
            print("HOLDOUT DAY COMPLETE",day,f"{time.perf_counter()-start:.1f}s",flush=True)
        reports.append(r);rows.extend(z);test_hashes.update(hashes)
    metrics,contrasts=aggregate(reports)
    sm,sc,dm,dp,mp=secondary_reports(reports)
    def endpoint(k):
        return next(c for c in contrasts if c["resolution"]=="250ms" and c["policy"]=="retrospective_equal_budget"
                    and c["control_family"]=="random_transformer" and c["outcome"]==k)
    summary={"protocol":PROTOCOL,"freeze_sha256":digest,"test_inputs_sha256":test_hashes,"test_scored":True,
      "test_dates":list(TEST),"primary":endpoint("activity_shift5"),"key_secondary":endpoint("post_to_late_activity"),
      "validation_semantics":"These are held-out test results, not validation. Prior validation selected checkpoints and hypotheses.",
      "holdout":reports,"mean_day_metrics":metrics,"paired_day_contrasts":contrasts,"statistical_metrics":sm,"statistical_contrasts":sc,
      "total_eligible_n":sum(r["eligible_n"] for r in reports),
      "total_alerts":len(rows),"no_training_or_refit_on_test":True}
    csv_write(a.out/"holdout_daily_metrics.csv",dm)
    csv_write(a.out/"holdout_daily_profiles.csv",dp)
    csv_write(a.out/"holdout_mean_profiles.csv",mp)
    csv_write(a.out/"holdout_statistical_metrics.csv",sm)
    csv_write(a.out/"holdout_metrics.csv",metrics)
    csv_write(a.out/"holdout_alerts.csv",rows)
    write(a.out/"holdout_summary.json",summary)
    print("COMPLETE",a.out,flush=True)


def self_test():
    ab.self_test(); stat.self_test()
    dd={str(i):2.0 for i in range(20)}
    assert block_ci(dd,list(dd),3)==[2.,2.] and block_ci(dd,list(dd),5)==[2.,2.]
    assert block_ci({"0":2.},list(dd),3) is None
    assert len(TEST)==20 and TEST[0]=="2024-10-15" and TEST[-1]=="2024-11-11"
    # Paired day contrast, empty matching, all comparison families.
    reports=[]
    for i in range(3):
        r={"day":str(i),"methods":{}}
        for res in ("1s","250ms"):
            for n in ["trained",*NEW,"native_block"]:
                v=2+i if n=="trained" else 1
                e={"n":10,"outcome":dict.fromkeys(OUT,3.),"matched_refined":{"matched_n":5,"difference":dict.fromkeys(OUT,float(v))}}
                r["methods"][f"{res}_{n}_mahal"]={"events":{k:e for k in POLICIES}}
        reports.append(r)
    m,c=aggregate(reports)
    assert len(m)==612 and len(c)==272 and all(x["mean_paired_day_difference"]==2 for x in c)
    assert all(x["positive_days"]==3 for x in c)
    # Exercise the new secondary reporting path and normalization.
    for r in reports:
        for k in stat.BASELINES:
            e={"n":10,"outcome":dict.fromkeys(OUT,3.),
               "matched_refined":{"matched_n":5,"difference":dict.fromkeys(OUT,1.),
                                 "observed":dict.fromkeys(OUT,3.),"control":dict.fromkeys(OUT,2.)}}
            r["methods"][k]={"events":{pol:dict(e) for pol in POLICIES}}
        for m0 in r["methods"].values():
            for e in m0["events"].values():
                e["matched_refined"].update(observed=dict.fromkeys(OUT,3.),control=dict.fromkeys(OUT,2.))
                e["profile"]={"log1p_depth":list(map(float,range(31)))}
    sm,sc,dm,dp,mp=secondary_reports(reports)
    assert len(sm)==204 and len(sc)==408 and len(dm)==3*24*2*17
    assert len(dp)==3*24*2*31 and len(mp)==24*2*31*2
    assert all(r["mean_equal_date"]==0 for r in mp if r["normalization"]=="relative_to_minus10" and r["offset_s"]==-10)
    # Refuse any holdout read in development mode, even with empty input paths.
    try:eval_day(None,TEST[0],{},None,None,allowed={TEST[0]})
    except ValueError:pass
    else:raise AssertionError("Reserved smoke path accepted")
    print("PASS: frozen paired-date aggregation, block sensitivity, secondary metrics, profiles and reserved-path denial.",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--freeze",action="store_true");g.add_argument("--evaluate",action="store_true");g.add_argument("--self-test",action="store_true")
    p.add_argument("--resume",action="store_true");p.add_argument("--device",choices=["cuda","cpu"],default="cuda")
    p.add_argument("--one-dir",type=Path,default=ROOT/"outputs/shockfm_training_v2/canonical01_1s_e30_s2026/dense_scores_best")
    p.add_argument("--quarter-dir",type=Path,default=ROOT/"outputs/shockfm_training_v2/canonical01_250ms_e30_s2026/dense_scores_best_1s_aligned")
    p.add_argument("--one-data",type=Path,default=ROOT/"data/processed/shockfm_dataset_v2/canonical01_1s")
    p.add_argument("--quarter-data",type=Path,default=ROOT/"data/processed/shockfm_dataset_v2/canonical01")
    p.add_argument("--native-summary",type=Path,default=ROOT/"outputs/shockfm_native_events_canonical01/native_event_summary.json")
    p.add_argument("--ablation",type=Path,default=ROOT/"outputs/shockfm_representation_ablation_canonical01")
    p.add_argument("--width-summary",type=Path,default=ROOT/"outputs/shockfm_representation_ablation_canonical02_width256/representation_ablation_summary.json")
    p.add_argument("--seed-summary",type=Path,default=ROOT/"outputs/shockfm_seed_robustness_canonical01/seed_robustness_summary.json")
    p.add_argument("--out",type=Path,default=ROOT/"outputs/shockfm_canonical01_holdout_v2")
    p.add_argument("--audit-report",type=Path,default=ROOT/"outputs/shockfm_canonical01_preholdout_audit_v1/preholdout_audit.json")
    p.add_argument("--approve-sha256",default="")
    a=p.parse_args()
    if not a.self_test:
        require(a.out.resolve()==(ROOT/"outputs/shockfm_canonical01_holdout_v2").resolve(),"Fixed output directory required")
        for arg in ("one_dir","quarter_dir","one_data","quarter_data","native_summary","ablation","width_summary","seed_summary","audit_report"):
            require(getattr(a,arg).resolve()==p.get_default(arg).resolve(),"Canonical path override prohibited: "+arg)
    if a.evaluate:require(len(a.approve_sha256)==64,"Explicit approved freeze digest required")
    elif a.approve_sha256:raise ValueError("Approval digest is for evaluation only")
    if a.resume and not a.evaluate:p.error("--resume requires --evaluate")
    with threadpool_limits(limits=4):
        self_test()
        if a.freeze:freeze(a)
        elif a.evaluate:evaluate(a)


if __name__=="__main__":main()
