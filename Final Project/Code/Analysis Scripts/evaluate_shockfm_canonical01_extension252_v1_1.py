"""ShockFM: fixed 252-date chronological extension of the completed Canonical01 holdout.
Place in futures_research/src. No training, fitting or writes to original experiment.
--freeze inventories file metadata only for new dates; --evaluate requires reviewed digest.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, os, sys, time, gc
from datetime import date, timedelta, datetime, timezone
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
SRC = Path(__file__).resolve().parent
ORIGINAL = ROOT / "outputs/shockfm_canonical01_holdout_v2"
PARENT = ROOT / "outputs/shockfm_canonical01_extension252_v1"
OUT = ROOT / "outputs/shockfm_canonical01_extension252_v1_1"
PARENT_SHA = "666a49bce573c78cd6d727d1c50eca2290797c136db398bf2dc51ff3ea20abb3"
PARENT_SOURCE_SHA = "593605c7cbb4142fc1d793686e4b61c140db2e84bd234bca2447db148df3af7a"
RAW = ROOT / "data/processed/es_t2_parquet"
PLAN = ROOT / "outputs/shockfm_canonical01/canonical01_plan.json"
FROZEN_SHA = "f5a3ef3f710e4e0fe3ab202a313e7abd48c07ce68ca6ed9659d9acef04658920"
ORIGINAL_SUMMARY_SHA = "5a3e0f35cc4b73ec4298f50966123b9bb9d25e7e25b9aa6b6de4a4d661218bc1"
ORIGINAL_MARKER_SHA = "ab03ed81ce5f287d477f99c91a86a25206d5faca8d078e78fe97867cf0e7fe63"
EVALUATOR_SHA = "2e5dd3126669d6947b810ceb64cf10974b25f80853d5425912671704f76c345f"
CUTOFF = "2024-11-11"
N = 252
EARLY = 80
BLOCK = 20
PREVIOUS80 = ROOT / "outputs/shockfm_canonical01_extension80_v1"

def require(ok, msg):
    if not ok: raise RuntimeError(msg)

def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
    return h.hexdigest()

def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))

def write(p, x):
    p = Path(p)
    tmp = p.with_suffix(p.suffix+".tmp")
    with tmp.open("w",encoding="utf-8") as f:
        json.dump(x,f,indent=2,allow_nan=False)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp,p)

def exclusive(p,x):
    with p.open("x",encoding="utf-8") as f:
        json.dump(x,f,indent=2,allow_nan=False)
        f.flush();os.fsync(f.fileno())

def now(): return datetime.now(timezone.utc).isoformat()

def metadata(p):
    st=p.stat()
    return {"bytes":st.st_size,"mtime_ns":st.st_mtime_ns}

def choose(raw, cutoff=CUTOFF, n=N):
    found={}
    for p in raw.glob("year=*/month=*/day=*/part-000.parquet"):
        try:
            y,m,d=(int(z.name.split("=")[1]) for z in (p.parent.parent.parent,p.parent.parent,p.parent))
            dt=date(y,m,d)
        except (ValueError,IndexError):continue
        day=dt.isoformat()
        if day>cutoff and dt.weekday()<5 and p.is_file() and p.stat().st_size>0:
            require(day not in found,"Duplicate raw date "+day)
            # Original builder uses zero-padded path components.
            require(p==raw/f"year={y:04d}"/f"month={m:02d}"/f"day={d:02d}"/"part-000.parquet",
                    "Noncanonical partition path "+str(p))
            found[day]=p
    days=sorted(found)[:n]
    require(len(days)==n,f"Only {len(days)} candidate partitions; no silent shortening")
    return [{"day":d,"path":str(found[d].resolve()),**metadata(found[d])} for d in days]

def missing_weekdays(records):
    seen={r["day"] for r in records}
    dt=date.fromisoformat(CUTOFF)+timedelta(days=1)
    last=date.fromisoformat(records[-1]["day"]);missing=[]
    while dt<=last:
        if dt.weekday()<5 and dt.isoformat() not in seen:missing.append(dt.isoformat())
        dt+=timedelta(days=1)
    return missing

def original_inputs():
    fp=ORIGINAL/"freeze_manifest.json";sp=ORIGINAL/"holdout_summary.json";mp=ORIGINAL/"EVALUATION_STARTED.json"
    for path,h in ((fp,FROZEN_SHA),(sp,ORIGINAL_SUMMARY_SHA),(mp,ORIGINAL_MARKER_SHA),
                   (SRC/"evaluate_shockfm_canonical01_holdout_v2.py",EVALUATOR_SHA)):
        require(sha(path)==h,"Original artifact changed: "+str(path))
    f=read(fp);s=read(sp);m=read(mp)
    require(f["status"]=="FROZEN_PENDING_AUTHOR_REVIEW" and f["validation_smoke"]["result"]=="PASS",
            "Original freeze invalid")
    require(s["test_scored"] and s["no_training_or_refit_on_test"] and
            s["freeze_sha256"]==m["freeze_sha256"]==FROZEN_SHA and m["test_access_authorized"],
            "Original holdout not authenticated")
    require(f["protocol"]==s["protocol"] and s["test_dates"]==m["test_dates"]==f["protocol"]["test_dates"]
            and len(s["test_dates"])==20 and s["test_dates"][-1]==CUTOFF and
            [r["day"] for r in s["holdout"]]==s["test_dates"],"Original date/protocol mismatch")
    require(len(f["development_inputs_sha256"])==903,"Original frozen inputs count mismatch")
    for p,h in f["development_inputs_sha256"].items():
        require(sha(p)==h,"Frozen input changed: "+p)
    # These 40 files were already evaluated; never write to them.
    require(len(s["test_inputs_sha256"])==40,"Original test hash count")
    for p,h in s["test_inputs_sha256"].items():
        require(sha(p)==h,"Original evaluated input changed: "+p)
    a=SimpleNamespace(**{k:Path(v) for k,v in f["source_paths"].items()},
                      device=f["environment"]["device"],approve_sha256=FROZEN_SHA)
    require(a.out.resolve()==ORIGINAL.resolve(),"Original path mismatch")
    plan=read(PLAN)
    require(plan["clock_bounds"]==["12:00","20:00"] and plan["warmup_s"]==60
            and plan["max_gap_s"]==60 and plan["dates"]["test"]==s["test_dates"],"Plan mismatch")
    return f,s,a,plan

def empty_bars(nfeatures):
    import numpy as np
    return {"bars":np.empty((0,nfeatures),np.float64),
            "valid":np.empty(0,bool),"age_seconds":np.empty((0,3),np.float64),
            "close_us":np.empty(0,np.int64)}

def empty_pair_info(t, b, day, reason):
    pair={r:empty_bars(len(b.FEATURES)) for r in ("250ms","1s")}
    return pair,{"day":day,"raw_rows":int(len(t)),
                 "raw_first":b.iso(t[0]) if len(t) else None,
                 "raw_last":b.iso(t[-1]) if len(t) else None,
                 "bar_counts":{r:0 for r in pair},"valid_counts":{r:0 for r in pair},
                 "no_eligible_reason":reason}

def build_pair(path, day, plan, allow_empty=False):
    import numpy as np
    import build_shockfm_sequence_dataset_v2 as b
    import prepare_shockfm_1s_dataset_v2 as one
    start,end=(b.us(day+"T"+v) for v in plan["clock_bounds"])
    t,raw=b.read_raw(path,start,end,0)
    if allow_empty:
        if not len(t):
            return empty_pair_info(t,b,day,"no_raw_rows_in_frozen_clock_window")
        # Never turn malformed data into an ordinary no-coverage case.
        require(not np.any(t[1:]<t[:-1]),"Raw timestamps decrease "+day)
        require(t[0]>=start and t[-1]<end and start%b.STEP_US==0,"Raw clock bounds invalid "+day)
        if min((end-start)//b.STEP_US,(int(t[-1])-start)//b.STEP_US)<=0:
            return empty_pair_info(t,b,day,"no_complete_quarter_second_buckets")
    bars,valid,ages,counts=b.build_bars(t,raw,start,end,plan["max_gap_s"])
    close=start+b.STEP_US*np.arange(1,len(bars)+1,dtype=np.int64)
    if allow_empty and len(close)<4:
        pair={"250ms":{"bars":bars,"valid":valid,"age_seconds":ages,"close_us":close},
              "1s":empty_bars(len(b.FEATURES))}
        return pair,{"day":day,"raw_first":b.iso(t[0]),"raw_last":b.iso(t[-1]),**counts,
                     "bar_counts":{k:len(v["valid"]) for k,v in pair.items()},
                     "valid_counts":{k:int(v["valid"].sum()) for k,v in pair.items()},
                     "no_eligible_reason":"no_complete_whole_second_bucket"}
    require(len(close)>=4,"Too few quarter bars "+day)
    exact_end=int(close[len(close)//4*4-1])
    ct,vol,ranges=one.raw_trade_ranges(path,start,exact_end)
    b1,v1,a1,t1=one.aggregate(bars,valid,ages,close,b.FEATURES,ct,vol,ranges)
    pair={"250ms":{"bars":bars,"valid":valid,"age_seconds":ages,"close_us":close},
          "1s":{"bars":b1,"valid":v1,"age_seconds":a1,"close_us":t1}}
    info={"day":day,"raw_first":b.iso(t[0]),"raw_last":b.iso(t[-1]),**counts,
          "bar_counts":{k:len(v["valid"]) for k,v in pair.items()},
          "valid_counts":{k:int(v["valid"].sum()) for k,v in pair.items()}}
    return pair,info

def smoke(a,plan):
    import numpy as np
    import build_shockfm_sequence_dataset_v2 as b
    import prepare_shockfm_1s_dataset_v2 as one
    b.self_test();one.self_test()
    day=plan["dates"]["val"][0]
    path=b.day_path(RAW,day)
    pair,info=build_pair(path,day,plan)
    for res,folder in (("1s",a.one_data),("250ms",a.quarter_data)):
        with np.load(folder/f"bars_{day}.npz",allow_pickle=False) as z:
            for k,v in pair[res].items():
                np.testing.assert_array_equal(v,z[k],err_msg=f"Preprocessing replay {res} {k}")
    print("PASS: exact original validation-day bar replay",day,flush=True)
    return {"result":"PASS","day":day,"arrays_compared":8, "quality":info}

def cohorts(days):
    require(len(days)==N and days==sorted(set(days)),"Invalid extension chronology")
    return {"extension80":days[:EARLY], "late172":days[EARLY:],
            "extension252":days}

def blocks(days):
    return [{"label":f"extension_{i+1:03d}_{min(i+BLOCK,len(days)):03d}",
             "dates":days[i:i+BLOCK]} for i in range(0,len(days),BLOCK)]

def check_previous80(records):
    # An unexecuted old freeze is harmless, but an already-opened extension
    # must not be described as prospective again.
    require(not (PREVIOUS80/"EVALUATION_STARTED.json").exists(),
            "Earlier 80-day extension was opened; preserve it and review exposure before proceeding")
    fp=PREVIOUS80/"extension_freeze.json"
    if fp.exists():
        old=read(fp)
        require(old["original_freeze_sha256"]==FROZEN_SHA and old["new_partitions"]==records[:EARLY],
                "Earlier 80-day inventory differs; review before proceeding")
        return sha(fp)
    return None

def parent_freeze():
    require(not (PARENT/"EVALUATION_STARTED.json").exists(),
            "Prior extension opened; do not upgrade prospectively")
    require(not (PARENT/"extension_summary.json").exists(),"Prior extension completed")
    fp=PARENT/"extension_freeze.json"
    require(sha(fp)==PARENT_SHA,"Parent extension manifest changed")
    parent=read(fp)
    require(parent["extension_source_sha256"]==PARENT_SOURCE_SHA and
            parent["version"]=="canonical01-extension252-v1" and
            not parent["new_partition_payload_read"] and
            parent["preprocessing_smoke"]["result"]=="PASS","Parent extension invalid")
    return parent

def freeze():
    require(not OUT.exists(),"Extension directory already exists; preserve it")
    f,s,a,plan=original_inputs()
    parent=parent_freeze()
    records=choose(RAW)
    require(records==parent["new_partitions"],"Frozen date inventory differs from parent")
    require(f["protocol"]==parent["protocol"],"Parent protocol mismatch")
    old80=check_previous80(records)
    days=[r["day"] for r in records]
    require(not set(r["day"] for r in records)&set(sum([plan["dates"][k] for k in ("train","val","test")],[])),
            "Date overlap")
    import numpy as np
    import polars as pl
    require(np.__version__==f["environment"]["numpy"],"NumPy differs")
    replay=smoke(a,plan)
    manifest={"version":"canonical01-extension252-v1.1","created_utc":now(),
              "parent_extension_freeze_sha256":PARENT_SHA,
              "coverage_policy":"Retain all 252 fixed dates; dates with zero eligible seconds have zero selections, null outcomes, no imputation and no replacement. Missing date pairs excluded from contrasts; original block interval policy unchanged. Other errors fail closed.",
              "original_freeze_sha256":FROZEN_SHA,"original_summary_sha256":ORIGINAL_SUMMARY_SHA,
              "original_marker_sha256":ORIGINAL_MARKER_SHA,"extension_source_sha256":sha(__file__),
              "protocol":f["protocol"],"date_rule":"First 252 existing nonempty weekday partition files strictly after 2024-11-11; metadata only; no exchange calendar or outcome screening; no replacements after freeze.",
              "scientific_status":"Additional chronological replication planned after seeing original 20-day test; not part of original confirmatory test. First 80 and subsequent 172 dates reported separately; full 252-date extension and pooled 100/272 dates reported, pooled estimates supporting only.",
              "historical_exposure":"Prior engineered research may cover these dates; independence is relative to canonical learned-model training, validation and known event evaluation. Clock/timezone and contract rolls remain unverified.",
              "new_partitions":records,"missing_weekdays_in_range":missing_weekdays(records),
              "previous_unopened80_freeze_sha256":old80,
              "cohorts":cohorts(days),"chronological_blocks":blocks(days),
              "durability_protocol":{"training_end":plan["dates"]["train"][-1],
                 "block_size":BLOCK,"final_partial_block":N%BLOCK,
                 "outcomes":["activity_shift5","post_to_late_activity"],
                 "resolutions":["250ms","1s"],"policies":["retrospective_equal_budget","train_calibrated"],
                 "contrast":"trained minus mean of three untrained Transformers",
                 "interpretation":"Descriptive temporal generalization; no model selection, alpha/return measurement or fitted decay-law claim."},
              "environment":{"numpy":np.__version__,"polars":pl.__version__},
              "preprocessing_smoke":replay,"new_partition_payload_read":False,
              "no_training_or_refit":True}
    require(manifest["cohorts"]==parent["cohorts"] and manifest["chronological_blocks"]==parent["chronological_blocks"],
            "Parent cohorts or blocks changed")
    OUT.mkdir(parents=True,exist_ok=False)
    fp=OUT/"extension_freeze.json";exclusive(fp,manifest)
    print("EXTENSION FROZEN:",records[0]["day"],"through",records[-1]["day"],len(records),"dates")
    print("Missing weekday partition labels:",manifest["missing_weekdays_in_range"])
    print("APPROVE SHA256:",sha(fp),flush=True)

def endpoint(cs,outcome):
    return next(c for c in cs if c["resolution"]=="250ms" and c["policy"]=="retrospective_equal_budget"
                and c["control_family"]=="random_transformer" and c["outcome"]==outcome)

def durability_tables(ev, original, reports, training_end):
    import numpy as np
    end=date.fromisoformat(training_end)
    require(len(original)==20 and len(reports)==N,"Durability date count")
    groups=[("original20",original)]
    groups += [(b["label"],reports[i:i+BLOCK])
               for i,b in zip(range(0,N,BLOCK),blocks([r["day"] for r in reports]))]
    agg=[];daily=[]
    for label,subset in groups:
        dates=[r["day"] for r in subset]
        for res in ("250ms","1s"):
            for policy in ("retrospective_equal_budget","train_calibrated"):
                for outcome in ("activity_shift5","post_to_late_activity"):
                    dd={};selected=matched=0
                    for r in subset:
                        day=r["day"]
                        methods=r["methods"]
                        t=methods[f"{res}_trained_mahal"]["events"][policy]
                        u=[methods[f"{res}_random_transformer_{seed}_mahal"]["events"][policy]
                           for seed in (2026,17,29)]
                        x=t["matched_refined"]["difference"]
                        cs=[c["matched_refined"]["difference"] for c in u]
                        control=None if any(c is None for c in cs) else float(np.mean([c[outcome] for c in cs]))
                        v=None if x is None or control is None else float(x[outcome]-control)
                        if v is not None:dd[day]=v
                        selected+=t["n"];matched+=t["matched_refined"]["matched_n"]
                        daily.append({"block":label,"day":day,
                          "days_since_training_end":(date.fromisoformat(day)-end).days,
                          "resolution":res,"policy":policy,"outcome":outcome,
                          "trained_enrichment":None if x is None else x[outcome],
                          "mean_untrained_enrichment":control,"contrast":v,
                          "trained_selected":t["n"],"trained_matched":t["matched_refined"]["matched_n"],
                          "eligible_n":r["eligible_n"]})
                    vals=np.array(list(dd.values()),float)
                    ci=ev.uncertainty(dd,dates)
                    row={"block":label,"first_date":dates[0],"last_date":dates[-1],
                         "first_days_since_training_end":(date.fromisoformat(dates[0])-end).days,
                         "last_days_since_training_end":(date.fromisoformat(dates[-1])-end).days,
                         "resolution":res,"policy":policy,"outcome":outcome,
                         "dates":len(dates),"paired_dates":len(vals),"positive_dates":int((vals>0).sum()),
                         "mean_contrast":float(vals.mean()) if len(vals) else None,
                         "trained_selected":selected,"trained_matched":matched}
                    for k,v in ci.items():
                        row[k+"_low"]=None if v is None else v[0]
                        row[k+"_high"]=None if v is None else v[1]
                    agg.append(row)
    return agg,daily

def eligible_count(ev, pair, schema):
    # Exactly the original evaluator's common whole-second eligibility.
    import numpy as np
    b=pair["1s"]
    starts=ev.sc1.valid_starts(b["valid"],schema["warmup_s"],1000)
    t=b["close_us"][starts+19]
    return len(ev.v2.indices(t))

def no_coverage_report(ev, f, day):
    def matched():
        return {"matched_n":0,"observed":None,"control":None,"difference":None}
    names=list(f["thresholds"])+list(f["statistical_thresholds"])
    require(len(names)==len(set(names))==24,"Missing frozen detector keys")
    return {"day":day,"eligible_n":0,"retrospective_budget":0,"all":None,
            "methods":{name:{"top1_n":0,"top1":None,"top1_matched_refined":matched(),
                             "events":{policy:{"n":0,"events_per_eligible_hour":None,
                                               "outcome":None,"matched_refined":matched(),"profile":None}
                                       for policy in ev.POLICIES}} for name in names}}

def evaluate(approval,resume):
    import numpy as np
    import polars as pl
    from threadpoolctl import threadpool_limits
    fp=OUT/"extension_freeze.json";digest=sha(fp)
    require(approval==digest,"Supply reviewed extension_freeze digest")
    m=read(fp)
    require(m["extension_source_sha256"]==sha(__file__) and m["original_freeze_sha256"]==FROZEN_SHA
            and m["original_summary_sha256"]==ORIGINAL_SUMMARY_SHA and not m["new_partition_payload_read"]
            and m["preprocessing_smoke"]["result"]=="PASS" and m["version"]=="canonical01-extension252-v1.1","Extension freeze mismatch")
    parent=parent_freeze()
    require(m["parent_extension_freeze_sha256"]==PARENT_SHA and m["new_partitions"]==parent["new_partitions"],"Parent inventory differs")
    require(m["environment"]=={"numpy":np.__version__,"polars":pl.__version__},"Environment changed")
    records=m["new_partitions"];days=[r["day"] for r in records]
    require(len(days)==N and days==sorted(set(days)) and days[0]>CUTOFF,"Extension dates invalid")
    require(choose(RAW)==records,"Partition inventory or metadata changed since extension freeze; do not replace dates")
    require(check_previous80(records)==m["previous_unopened80_freeze_sha256"],"Earlier extension freeze/access changed")
    require(m["cohorts"]==cohorts(days) and m["chronological_blocks"]==blocks(days),"Cohorts or blocks changed")
    require(not (OUT/"extension_summary.json").exists(),"Extension already complete")
    f,s,a,plan=original_inputs()
    require(m["protocol"]==f["protocol"],"Original protocol differs")
    import evaluate_shockfm_canonical01_holdout_v2 as ev
    require(sha(ev.__file__)==EVALUATOR_SHA,"Imported wrong evaluator")
    # Reuse original authenticated model loader and all its original guard checks.
    # a.out remains the ORIGINAL directory exclusively for reading frozen fits.
    with threadpool_limits(limits=4):
        ff,inputs,models,fd=ev.load_frozen(a)
        require(ff==f and fd==FROZEN_SHA,"Model load freeze mismatch")
        require(set(inputs)=={"250ms","1s"},"Native inputs missing")
        marker=OUT/"EVALUATION_STARTED.json"
        mark={"extension_freeze_sha256":digest,"original_freeze_sha256":fd,"dates":days,"test_access_authorized":True}
        if marker.exists():
            require(resume and read(marker)==mark,"Only identical --resume is permitted")
        else:
            require(not resume,"No prior extension access marker")
            exclusive(marker,mark)
        cache=OUT/"daily";cache.mkdir(exist_ok=True)
        folders={res:OUT/"bars"/res for res in inputs}
        for folder in folders.values():folder.mkdir(parents=True,exist_ok=True)
        # Keep schemas, token specifications, score folders and metadata original;
        # change only the directory from which eval_day reads daily bar NPZs.
        ext_inputs={res:(folders[res],*v[1:]) for res,v in inputs.items()}
        reports=[];raw_records=[];total_alerts=0
        for rec in records:
            day=rec["day"];path=Path(rec["path"]);cp=cache/f"{day}.json"
            require(metadata(path)=={k:rec[k] for k in ("bytes","mtime_ns")},"Raw metadata changed: "+day)
            raw_hash=sha(path)
            files={res:folder/f"bars_{day}.npz" for res,folder in folders.items()}
            if cp.exists():
                require(resume,"Unexpected daily cache")
                d=read(cp)
                require(d["extension_freeze_sha256"]==digest and d["raw_sha256"]==raw_hash
                        and d["report"]["day"]==day and d["bar_sha256"]=={r:sha(p) for r,p in files.items()},
                        "Resume hash/date mismatch "+day)
            else:
                begun=time.perf_counter()
                pair,quality=build_pair(path,day,plan,allow_empty=True)
                eligible=eligible_count(ev,pair,inputs["1s"][2])
                require(sha(path)==raw_hash,"Raw source changed during preprocessing "+day)
                for res,p in files.items():
                    # Safe recovery of a partial day: only extension outputs may be replaced.
                    tmp=p.with_suffix(".tmp.npz");np.savez(tmp,**pair[res]);os.replace(tmp,p)
                del pair
                # The original eval_day's explicit allowed-set branch accepts non-original-test
                # dates (originally for validation replay). Extension access is independently
                # guarded by the immutable manifest + marker above. No mutation of ev.TEST.
                if eligible==0:
                    quality.setdefault("no_eligible_reason","no_complete_eligible_history_and_outcome_window")
                    report,rows=no_coverage_report(ev,f,day),[]
                    print("NO ELIGIBLE OBSERVATIONS (retained date)",day,quality["no_eligible_reason"],flush=True)
                else:
                    report,rows=ev.eval_day(a,day,f,ext_inputs,models,allowed=set(days))
                require(report["day"]==day and report["eligible_n"]==eligible and len(report["methods"])==24,
                        "Incomplete extension day "+day)
                d={"extension_freeze_sha256":digest,"raw_sha256":raw_hash,
                   "bar_sha256":{r:sha(p) for r,p in files.items()},"quality":quality,
                   "report":report,"alerts":rows}
                write(cp,d)
                print("EXTENSION DAY COMPLETE",day,report["eligible_n"],
                      f"{time.perf_counter()-begun:.1f}s",flush=True)
            reports.append(d["report"]);total_alerts+=len(d["alerts"])
            raw_records.append({"day":day,"raw_sha256":raw_hash,"bar_sha256":d["bar_sha256"],
                                "daily_cache_sha256":sha(cp),"quality":d["quality"]})
        require([r["day"] for r in reports]==days,"Incomplete extension")
        # The expensive full extension report is generated once. Early and late
        # cohorts use the exact same evaluator aggregation, with no refits.
        hashes={}
        def emit(name,rows):
            ev.csv_write(OUT/name,rows);hashes[name]=sha(OUT/name)

        cohort_results={}
        for label,subset in (("extension252",reports),
                             ("extension80",reports[:EARLY]),
                             ("late172",reports[EARLY:])):
            print("AGGREGATING",label,len(subset),"dates",flush=True)
            metrics,contrasts=ev.aggregate(subset)
            sm,sc,dm,dp,mp=ev.secondary_reports(subset)
            prefix="extension" if label=="extension252" else label
            emit(prefix+"_metrics.csv",metrics)
            emit(prefix+"_statistical_metrics.csv",sm)
            emit(prefix+"_mean_profiles.csv",mp)
            if label=="extension252":
                # Daily files cover all 252 dates. Cohort membership is fixed
                # in the manifest, so no duplicate daily files are necessary.
                emit("extension_daily_metrics.csv",dm)
                emit("extension_daily_profiles.csv",dp)
            cohort_results[label]={"dates":[r["day"] for r in subset],
                    "eligible_n":sum(r["eligible_n"] for r in subset),
                    "primary":endpoint(contrasts,"activity_shift5"),
                    "key_secondary":endpoint(contrasts,"post_to_late_activity"),
                    "representation_metrics":metrics,"representation_contrasts":contrasts,
                    "statistical_metrics":sm,"statistical_contrasts":sc}
            del dm,dp,mp
            gc.collect()

        # Keep original+80 and original+252 estimates separate. Neither is a
        # redefinition of the original prospective confirmatory experiment.
        pooled_results={}
        for label,subset in (("pooled100",s["holdout"]+reports[:EARLY]),
                             ("pooled272",s["holdout"]+reports)):
            pm,pc=ev.aggregate(subset)
            require(len(subset)==int(label[6:]),"Pooled date count")
            emit(label+"_representation_metrics.csv",pm)
            pooled_results[label]={"status":"Supporting, not original confirmatory test",
                          "dates":[r["day"] for r in subset],
                          "eligible_n":sum(r["eligible_n"] for r in subset),
                          "primary":endpoint(pc,"activity_shift5"),
                          "key_secondary":endpoint(pc,"post_to_late_activity"),
                          "representation_contrasts":pc}
        durability,daily_durability=durability_tables(ev,s["holdout"],reports,
                                                         m["durability_protocol"]["training_end"])
        emit("durability_blocks.csv",durability)
        emit("durability_daily.csv",daily_durability)
        # Stream private alerts from committed daily caches rather than retain
        # more than a million wide Python dictionaries simultaneously.
        target=OUT/"PRIVATE_extension_alerts.csv"
        tmp=target.with_suffix(".tmp")
        n_written=0
        with tmp.open("w",newline="",encoding="utf-8") as stream:
            w=None
            for day in days:
                rows=read(cache/f"{day}.json")["alerts"]
                if rows:
                    if w is None:
                        w=csv.DictWriter(stream,fieldnames=list(rows[0]));w.writeheader()
                    w.writerows(rows);n_written+=len(rows)
        require(n_written==total_alerts and n_written>0,"Alert export count mismatch")
        os.replace(tmp,target);hashes[target.name]=sha(target)
        full=cohort_results["extension252"]
        summary={"version":m["version"],"extension_freeze_sha256":digest,"original_freeze_sha256":fd,
                 "protocol":m["protocol"],"scientific_status":m["scientific_status"],
                 "historical_exposure":m["historical_exposure"],"extension_dates":days,
                 "primary":full["primary"],"key_secondary":full["key_secondary"],
                 "original20_primary":s["primary"],"original20_key_secondary":s["key_secondary"],
                 "cohorts":cohort_results,"pooled":pooled_results,
                 "durability_protocol":m["durability_protocol"],"durability_blocks":durability,
                 "total_eligible_n":full["eligible_n"],"total_alerts":total_alerts,
                 "parent_extension_freeze_sha256":PARENT_SHA,
                 "no_eligible_dates":[r["day"] for r in reports if r["eligible_n"]==0],
                 "coverage_policy":m["coverage_policy"],
                 "raw_and_bar_provenance":raw_records,
                 "outputs_sha256":hashes,"no_training_or_refit":True,
                 "extension_scored":True}
        # Commit summary last; if interrupted earlier, resume regenerates aggregate files only.
        write(OUT/"extension_summary.json",summary)
        print("COMPLETE",OUT,flush=True)

def self_test():
    import tempfile
    import numpy as np
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        for day in ("2024-11-11","2024-11-12","2024-11-13","2024-11-14","2024-11-16","2024-11-18"):
            y,m,d=day.split("-");p=root/f"year={y}"/f"month={m}"/f"day={d}"/"part-000.parquet"
            p.parent.mkdir(parents=True);p.write_bytes(b"" if day=="2024-11-13" else b"x")
        a=choose(root,n=3)
        assert [x["day"] for x in a]==["2024-11-12","2024-11-14","2024-11-18"]
        assert missing_weekdays(a)==["2024-11-13","2024-11-15"]
        try:choose(root,n=4)
        except RuntimeError:pass
        else:raise AssertionError("short inventory accepted")
        p=root/"marker.json";exclusive(p,{"days":[1]})
        try:exclusive(p,{"days":[2]})
        except FileExistsError:pass
        else:raise AssertionError("marker overwritten")
        assert read(p)=={"days":[1]}
        write(root/"test.json",{"x":1});assert read(root/"test.json")=={"x":1}
        assert sha(root/"test.json")==hashlib.sha256((root/"test.json").read_bytes()).hexdigest()
    days=[(date(2025,1,1)+timedelta(days=i)).isoformat() for i in range(N)]
    cs=cohorts(days);bs=blocks(days)
    assert len(cs["extension80"])==80 and len(cs["late172"])==172
    assert cs["extension80"]+cs["late172"]==cs["extension252"]==days
    assert [len(b["dates"]) for b in bs]==[20]*12+[12]
    assert [d for b in bs for d in b["dates"]]==days
    # Test block aggregation with synthetic complete and missing matched cases.
    def report(day,i):
        methods={}
        for res in ("250ms","1s"):
            for n in ("trained",*(f"random_transformer_{s}" for s in (2026,17,29))):
                val=(i+1)*.001 if n=="trained" else 0.
                methods[f"{res}_{n}_mahal"]={"events":{pol:{"n":10,
                     "matched_refined":{"matched_n":8,"difference":
                      {"activity_shift5":val,"post_to_late_activity":val/2}}}
                     for pol in ("retrospective_equal_budget","train_calibrated")}}
        return {"day":day,"methods":methods,"eligible_n":28800}
    old=[report((date(2024,10,1)+timedelta(days=i)).isoformat(),i) for i in range(20)]
    new=[report(d,i) for i,d in enumerate(days)]
    new[0]["methods"]["250ms_trained_mahal"]["events"]["retrospective_equal_budget"]["matched_refined"]={"matched_n":0,"difference":None}
    stub=SimpleNamespace(uncertainty=lambda dd,ds:{"test_interval":None})
    ar,dr=durability_tables(stub,old,new,"2024-09-16")
    assert len(ar)==14*8 and len(dr)==272*8
    first=ar[8]
    assert first["paired_dates"]==19 and first["positive_dates"]==19
    np.testing.assert_allclose(first["mean_contrast"],np.arange(2,21).mean()*.001)
    assert ar[-1]["dates"]==12
    fake=SimpleNamespace(POLICIES=("train_calibrated","retrospective_equal_budget"))
    fake_f={"thresholds":{str(i):0 for i in range(18)},
            "statistical_thresholds":{str(i):0 for i in range(18,24)}}
    blank=no_coverage_report(fake,fake_f,days[0])
    assert blank["eligible_n"]==0 and blank["all"] is None and len(blank["methods"])==24
    for z in blank["methods"].values():
        assert z["top1_n"]==0
        for evt in z["events"].values():
            assert evt["n"]==0 and evt["matched_refined"]["difference"] is None and evt["profile"] is None
    assert empty_bars(20)["bars"].shape==(0,20)
    print("SELF-TEST PASS: chronological metadata selection, missing labels, insufficient inventory, immutable marker, atomic JSON, cohort boundaries, durability aggregation, zero-coverage report",flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--self-test",action="store_true");g.add_argument("--freeze",action="store_true");g.add_argument("--evaluate",action="store_true")
    p.add_argument("--approve-sha256",default="");p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    if a.evaluate:require(len(a.approve_sha256)==64,"Explicit approved digest required")
    else:require(not a.resume and not a.approve_sha256,"Approval/resume only for evaluation")
    self_test()
    if a.freeze:freeze()
    elif a.evaluate:evaluate(a.approve_sha256,a.resume)
if __name__=="__main__":main()
