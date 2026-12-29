"""ShockFM Phase V-A: historical detector archive vs Canonical01 (development only).

Place in futures_research/src beside the existing transition, native-event and
v3 tokenizer scripts. No training, checkpoint inference, detector rerun, or test
partition access. Reconstruct saved latent scores with the original train-only
metric; reconcile prior results before comparing verified historical events.
Outputs are PRIVATE research artifacts, not a public release.
Revision 1.1 fixes unordered reference times in proximity labels; parent metrics
and sorted overlap calculations are unchanged. Writes to a new output directory.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent.parent
SEC = 1_000_000
COOLDOWN = 20 * SEC
TOLS = (0, 2, 5, 10, 20)
RES = ('250ms', '1s')
POLICIES = ('retrospective_equal_budget', 'train_calibrated')
# Exact historical source artifacts recovered from the Canonical01 run.
EXPECTED = {
    'plan': 'a5e36777bb9df05b2014308e762e1fe27b4fe5b3fd22600cf474683fa2aac25a',
    'native': '48110079a5ba03fd6663a311cd3a9c03f50dea3817154bf9d84f146780aaf5b5',
    'ablation': 'd94b44c10f59d5e2a5f71f415b343d8f92fba2d4f8131c14b394256ed6bdb205',
}
# These are the two historical detector names verified in the earlier archive.
KNOWN_MODELS = ('velocity_x_intensity', 'vol_normalized')


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def jread(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def jwrite(p, x):
    Path(p).write_text(json.dumps(x, indent=2, allow_nan=False), encoding='utf-8')


def write_csv(p, rows):
    rows = list(rows)
    if not rows:
        Path(p).write_text('', encoding='utf-8')
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with Path(p).open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def timestamp_day(t):
    return str(np.datetime64(int(t), 'us').astype('datetime64[D]'))


def close_us(t):
    # Half-open raw bucket [t-1s,t): a trade exactly on a second boundary
    # is first available at the NEXT close, not at that boundary.
    return (int(t) // SEC + 1) * SEC


def lookup(grid, times):
    times = np.asarray(times, dtype=np.int64)
    if not len(grid):
        return np.full(len(times), -1, dtype=int)
    i = np.searchsorted(grid, times)
    safe = np.minimum(i, len(grid)-1)
    return np.where((i < len(grid)) & (grid[safe] == times), i, -1)


def nearest_signed(a, b):
    """For each a, return nearest b minus a; ties choose earlier b."""
    a = np.asarray(a, dtype=np.int64); b = np.sort(np.asarray(b, dtype=np.int64))
    if not len(a) or not len(b):
        return np.empty(0, dtype=np.int64)
    k = np.searchsorted(b, a)
    left = b[np.maximum(k-1, 0)] - a
    right = b[np.minimum(k, len(b)-1)] - a
    return np.where(np.abs(left) <= np.abs(right), left, right)


def one_to_one(a, b, tol):
    """Maximum-cardinality ordered 1:1 matching; not minimum-distance pairing."""
    i = j = 0; pairs = []
    while i < len(a) and j < len(b):
        d = int(b[j]) - int(a[i])
        if d < -tol: j += 1
        elif d > tol: i += 1
        else:
            pairs.append((i, j)); i += 1; j += 1
    return pairs


def stats_lag(z):
    if not len(z): return None
    z = np.asarray(z, dtype=float) / SEC
    return {'n': len(z), 'mean_seconds': float(z.mean()),
            'median_seconds': float(np.median(z)),
            'p10_seconds': float(np.quantile(z,.1)),
            'p90_seconds': float(np.quantile(z,.9)),
            'negative': int((z<0).sum()), 'zero': int((z==0).sum()),
            'positive': int((z>0).sum())}


def overlap(e, l):
    e = np.sort(np.unique(e)); l = np.sort(np.unique(l))
    de = nearest_signed(e, l); dl = nearest_signed(l, e)
    rows=[]
    for tol in TOLS:
        a = int((np.abs(de)<=tol*SEC).sum()); b = int((np.abs(dl)<=tol*SEC).sum())
        pairs = one_to_one(e,l,tol*SEC)
        rows.append({'tolerance_s':tol, 'engineered_n':len(e),'learned_n':len(l),
                     'engineered_near_learned':a,'learned_near_engineered':b,
                     'engineered_fraction':a/len(e) if len(e) else None,
                     'learned_fraction':b/len(l) if len(l) else None,
                     'one_to_one_n':len(pairs),
                     'one_to_one_signed_lag':stats_lag([int(l[j])-int(e[i]) for i,j in pairs])})
    return rows


def spaced(t, ix):
    keep=[]; last=None
    for i in np.sort(np.unique(ix)):
        if last is None or t[i]-last>=COOLDOWN:
            keep.append(i); last=t[i]
    return np.asarray(keep,dtype=int)


def mark_subset(t, ix, other, tol=5):
    d=nearest_signed(t[ix],t[other])
    return np.abs(d)<=tol*SEC if len(other) else np.zeros(len(ix),bool)


def close_profile(x, j, ix):
    """Per-second event-aligned levels, not a causal effect or onset label."""
    if not len(ix): return None
    off=np.arange(-10,21); a=x[j[ix,None]+off]
    # Each curve uses means over selected events within each date.
    series={'log1p_messages':np.log1p(a[:,:,2]),
            'log1p_depth':np.log1p(a[:,:,7]+a[:,:,8]),
            'spread_points':a[:,:,5], 'imbalance':a[:,:,6],
            'absolute_imbalance':np.abs(a[:,:,6]),
            'absolute_price_displacement':np.abs(a[:,:,0]-x[j[ix],0,None])}
    return {k:v.mean(0).tolist() for k,v in series.items()}


def matches_with_exclusion(v2, y,t,ix,strata,exclude):
    """Subgroup reference excludes ALL parent-method/other-method alerts.
    Standard parent comparisons use original native.matched_events instead.
    """
    include=np.ones(len(t),bool)
    for i in np.unique(exclude):
        lo=np.searchsorted(t,t[i]-COOLDOWN,side='right')
        hi=np.searchsorted(t,t[i]+COOLDOWN,side='left')
        include[lo:hi]=False
    include[ix]=True
    sel=np.zeros(len(t),bool); sel[ix]=True
    return v2.matched(y[include],np.flatnonzero(sel[include]),strata[include])


def equivalent(a,b,label):
    if isinstance(a,dict):
        require(isinstance(b,dict) and set(a)==set(b),f'{label}: keys')
        for k in a: equivalent(a[k],b[k],label+'/'+k)
    elif a is None or b is None:
        require(a is None and b is None,f'{label}: missing')
    else:
        np.testing.assert_allclose(a,b,rtol=1e-7,atol=1e-9,err_msg=label)


def archive_extract(path, allowed):
    """Only dev-labeled rows; project no forward outcomes or feature inputs.
    Count date-label mismatch before reading event prices/scores for valid dates.
    Parquet can physically share row groups across dates, but no reserved rows
    are returned by the filtered query or evaluated by this program.
    """
    import polars as pl
    before=path.stat(); lf=pl.scan_parquet(path); schema=lf.collect_schema()
    require(schema['ts']==pl.Datetime('us') and schema['shock_anchor_ts']==pl.Datetime('us'),
            'Expected raw naive microsecond timestamps in v9')
    require(schema['date_ymd']==pl.String,'Expected string date_ymd')
    dev=lf.filter(pl.col('date_ymd').is_in(sorted(allowed)))
    valid=(pl.col('ts').is_not_null() & (pl.col('ts').dt.strftime('%Y-%m-%d')==pl.col('date_ymd'))).fill_null(False)
    rejected=dev.filter(~valid).group_by('date_ymd').len().collect().to_dicts()
    rows=(dev.filter(valid).select('date_ymd','model_name','direction','event_price','shock_anchor_price','model_trigger_score',
        pl.col('ts').cast(pl.Int64).alias('ts_us'),pl.col('shock_anchor_ts').cast(pl.Int64).alias('anchor_us')).collect().to_dicts())
    after=path.stat();require((before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns),'Archive changed during read')
    rows.sort(key=lambda r:(r['date_ymd'],r['ts_us'],str(r['model_name']),str(r['direction']),str(r['anchor_us']),str(r['event_price']),str(r['shock_anchor_price']),str(r['model_trigger_score'])))
    digest=hashlib.sha256(json.dumps(rows,sort_keys=True,default=str).encode()).hexdigest()
    return rows,{r['date_ymd']:int(r['len']) for r in rejected}, {'path':str(path.resolve()),'size_bytes':before.st_size,'mtime_ns':before.st_mtime_ns,'development_projection_sha256':digest}


def raw_trade_index(path, requested, meta):
    import polars as pl
    before=path.stat()
    require(before.st_size==meta['size_bytes'] and before.st_mtime_ns==meta['mtime_ns'],f'Raw partition metadata changed: {path}')
    lf=pl.scan_parquet(path);s=lf.collect_schema()
    require(s['ts']==pl.Datetime('us'),f'Unexpected raw clock: {path}')
    rows=(lf.filter(pl.col('ts').cast(pl.Int64).is_in(sorted(requested))).select(pl.col('ts').cast(pl.Int64).alias('ts_us'),'type','price').collect().to_dicts())
    after=path.stat();require((before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns),'Raw partition changed')
    idx=defaultdict(list)
    for r in rows: idx[int(r['ts_us'])].append((r['type'],r['price']))
    return idx


def trade_status(idx,t,p):
    if t is None or p is None: return 'missing'
    try: p=float(p)
    except (TypeError,ValueError): return 'invalid_price'
    if not math.isfinite(p) or p<=0:return 'invalid_price'
    found=idx.get(int(t),[])
    if not found:return 'timestamp_absent'
    tr=[float(v) for typ,v in found if typ==2 and v is not None and math.isfinite(float(v)) and float(v)>0]
    if not tr:return 'no_valid_trade'
    return 'exact_trade' if any(abs(v-p)<=1e-8 for v in tr) else 'trade_price_mismatch'


def audit_day(day, rows, t, tt, raw_path, raw_meta):
    requested=set()
    for r in rows:
        require(timestamp_day(r['ts_us'])==day,'Forbidden or inconsistent archive date')
        requested.add(int(r['ts_us']))
        a=r['anchor_us']
        if a is not None and timestamp_day(a)==day: requested.add(int(a))
    idx=raw_trade_index(raw_path,requested,raw_meta) if requested else {}
    details=[]; verified=[]
    for r in rows:
        z=dict(r); et=int(z['ts_us']); a=z['anchor_us']; c=close_us(et)
        z['close_us']=c; z['score_grid_present']=bool(lookup(t,[c])[0]>=0)
        z['eligible']=bool(lookup(tt,[c])[0]>=0)
        z['event_status']=trade_status(idx,et,z['event_price'])
        z['anchor_status']=('missing' if a is None else 'cross_partition_not_audited' if timestamp_day(a)!=day else 'anchor_after_event' if a>et else trade_status(idx,a,z['shock_anchor_price']))
        z['verified']=z['event_status']=='exact_trade' and z['anchor_status']=='exact_trade'
        # Keep inconsistent direction/model as an explicit audit concern, not a guessed label.
        z['valid_direction']=z['direction'] in ('up','down')
        if z['verified'] and z['valid_direction']:verified.append(z)
        details.append(z)
    eligible=[r for r in verified if r['eligible']]
    report={'day':day,'source_same_date_rows':len(rows),'raw_verified_rows':len(verified),
            'verified_grid_rows':sum(r['score_grid_present'] for r in verified),'verified_eligible_rows':len(eligible),
            'verified_eligible_distinct_ts_direction':len({(r['ts_us'],r['direction']) for r in eligible}),
            'verified_eligible_seconds':len({r['close_us'] for r in eligible}),
            'eligible_unverified_rows':sum(r['eligible'] and not (r['verified'] and r['valid_direction']) for r in details),
            'event_status_counts':dict(Counter(r['event_status'] for r in details)),
            'anchor_status_counts':dict(Counter(r['anchor_status'] for r in details)),
            'models_eligible_rows':dict(Counter(r['model_name'] for r in eligible)),
            'eligible_seconds':len(tt), 'verified_eligible_events_per_hour':len({r['close_us'] for r in eligible})*3600/len(tt)}
    return details,eligible,report


def source_digest_for(manifest,day,folder):
    suffix='/'+folder.parent.name+'/'+folder.name+'/scores_'+day+'.npz'
    found=[v for k,v in manifest['inputs'][day].items() if k.replace('\\','/').endswith(suffix)]
    require(len(found)==1,f'Missing unique prior digest for {day} {folder}')
    return found[0]


def summarize_metrics(rows, outcomes):
    groups=defaultdict(list)
    for r in rows: groups[(r['resolution'],r['comparison'],r['population'])].append(r)
    out=[]
    for (res,comp,pop),g in sorted(groups.items()):
        for y in outcomes:
            valid=[r for r in g if r['matched_refined']['difference'] is not None]
            v=[r['matched_refined']['difference'][y] for r in valid]
            out.append({'resolution':res,'comparison':comp,'population':pop,'outcome':y,'days_total':len(g),'days_matched':len(v),'selected':sum(r['n'] for r in g),'matched':sum(r['matched_refined']['matched_n'] for r in g),'mean_day_selected':float(np.mean([r['outcome'][y] for r in g if r['n']])) if any(r['n'] for r in g) else None,'mean_day_matched_difference':float(np.mean(v)) if v else None})
    return out


def paired_metrics(rows, outcomes):
    group=defaultdict(dict)
    for r in rows:
        if r['population'] in ('engineered','learned'):
            group[(r['resolution'],r['comparison'])][(r['day'],r['population'])]=r
    out=[]
    for (res,comp),g in sorted(group.items()):
        for y in outcomes:
            ds={}
            for day in sorted({k[0] for k in g}):
                e=g[(day,'engineered')]['matched_refined']['difference'];l=g[(day,'learned')]['matched_refined']['difference']
                if e is not None and l is not None:ds[day]=float(l[y]-e[y])
            z=np.array(list(ds.values()))
            ci=None
            if len(z)>=2:
                rng=np.random.default_rng(2026); b=z[rng.integers(0,len(z),(10000,len(z)))].mean(1);ci=np.quantile(b,[.025,.975]).tolist()
            out.append({'resolution':res,'comparison':comp,'outcome':y,'paired_days':len(z),'mean_learned_minus_engineered':float(z.mean()) if len(z) else None,'positive_days':int((z>0).sum()),'descriptive_date_bootstrap95':ci,'day_differences':ds})
    return out


def run(a):
    import analyze_shockfm_transitions_v2 as v2
    import analyze_shockfm_native_events_v1 as native
    for key,p in [('plan',a.plan),('native',a.native_summary),('ablation',a.ablation_summary)]:
        require(sha(p)==EXPECTED[key],f'Unexpected {key} artifact hash. Stop and reconcile; do not substitute another run.')
    plan=jread(a.plan); old=jread(a.native_summary); abl=jread(a.ablation_summary); man=abl['manifest']
    m1,m4,train,val=v2.read_meta(a.one_dir,a.quarter_dir)
    tr=[s[0] for s in train]; va=[s[0] for s in val]; allowed=set(tr+va); reserved=set(plan['dates']['test'])
    require(tr==plan['dates']['train']==old['train_dates']==man['train_dates'] and va==plan['dates']['val']==old['validation_dates']==man['validation_dates'] and len(tr)==120 and len(va)==20 and len(reserved)==20 and not allowed&reserved,'Canonical date allowlist mismatch')
    require(not plan['test_scored'] and man['dim']==128 and not man['linear_only'],'Unexpected source scope')
    require(man['native_summary_sha256']==sha(a.native_summary),'Prior native summary mismatch')
    hashes={'one':sha(a.one_dir/'score_summary.json'),'quarter':sha(a.quarter_dir/'score_summary.json'),'transition_v2':sha(Path(v2.__file__)),'script':sha(Path(native.__file__))}
    require(hashes==old['source_hashes']==man['source_hashes'],'Prior code/score summary provenance mismatch')
    for res,meta in [('1s',m1),('250ms',m4)]:
        require(man['model_info'][res]['training_seed']==2026 and man['model_info'][res]['checkpoint_sha256']==meta['checkpoint_sha256'],'Wrong model or seed')
    require(old['cooldown_seconds']==20 and old['events_per_hour_target']==12.5 and old['outcome_columns']==list(v2.OUTCOMES),'Evaluation contract mismatch')
    require(not a.out.exists(),f'Output already exists: {a.out}; choose new --out')
    rows,quarantine,archive_meta=archive_extract(a.archive,allowed)
    archive_by_day=defaultdict(list)
    for r in rows:archive_by_day[r['date_ymd']].append(r)
    print('ARCHIVE',len(rows),'same-date development rows;',sum(quarantine.values()),'date mismatches/null timestamps quarantined',flush=True)
    old_by={r['day']:r for r in old['validation']}; ab_by={r['day']:r for r in abl['validation']}
    cuts=np.asarray(old['activity_cuts']);pcuts=np.asarray(old['past_activity_cuts']);scale=np.asarray(old['prechange_scale']);precuts=np.asarray(old['prechange_cuts'])
    def read(spec):
        day,split,n=spec
        require(day in allowed and day not in reserved,'Forbidden score day')
        for folder in (a.one_dir,a.quarter_dir):
            p=folder/f'scores_{day}.npz';require(sha(p)==source_digest_for(man,day,folder),f'Score bytes changed: {p}')
        t,x,h,_,_=v2.read_day(a.one_dir,a.quarter_dir,day,n);j=v2.indices(t)
        require(len(j)>0,f'No eligible rows: {day}')
        return t,x,h,j
    def audit(spec,t,j):
        day,split,_=spec; meta=plan['raw_partition_metadata'][day]
        yy,mm,dd=day.split('-');p=a.raw_root/f'year={yy}'/f'month={mm}'/f'day={dd}'/'part-000.parquet'
        detail,e,r=audit_day(day,archive_by_day[day],t,t[j],p,meta)
        r.update(split=split,quarantined_date_mismatch_rows=quarantine.get(day,0),source_rows=len(detail)+quarantine.get(day,0))
        return detail,e,r
    moments={}; audit_rows=[]; coverage=[]; total=0
    # Identical floating-point accumulation order to the old native experiment.
    for spec in train:
        day=spec[0];t,x,h,j=read(spec);total+=len(j)
        for res,k in [('1s',0),('250ms',1)]:
            d=h[k][j+1].astype(float)-h[k][j].astype(float);m=v2.moments(d)
            moments[res]=m if res not in moments else tuple(b+c for b,c in zip(moments[res],m))
        detail,e,r=audit(spec,t,j);audit_rows.extend(detail);coverage.append(r)
        print('FIT/AUDIT',day,len(j),'verified archive seconds',r['verified_eligible_seconds'],flush=True)
    require(total==old['train_eligible_n'],'Training eligibility differs')
    fits={res:v2.metric(m) for res,m in moments.items()}
    metric_rows=[]; overlap_rows=[]; lag_rows=[]; profile_rows=[]; selection_rows=[]; all_checks=0
    def event_result(day,res,comp,pop,ix,y,tt,strata,profile_x,j,exclude=None):
        ix=np.asarray(ix,dtype=int)
        # Preserve original selection order for matched parent calculations.
        m=native.matched_events(y,tt,ix,strata) if exclude is None else matches_with_exclusion(v2,y,tt,ix,strata,exclude)
        r={'day':day,'resolution':res,'comparison':comp,'population':pop,'n':len(ix),'outcome':dict(zip(v2.OUTCOMES,y[ix].mean(0).tolist())) if len(ix) else None,'matched_refined':m}
        metric_rows.append(r)
        profile=close_profile(profile_x,j,ix)
        if profile:
            for k,z in profile.items():
                for off,value in zip(range(-10,21),z):profile_rows.append({'day':day,'resolution':res,'comparison':comp,'population':pop,'offset_s':off,'state':k,'mean':value,'events':len(ix)})
        return r
    for spec in val:
        day=spec[0];t,x,h,j=read(spec);tt=t[j]
        d,_,y,past=v2.parts(t,x,h,j);xx=x[j]
        r0=old_by[day];r1=ab_by[day]
        require(len(j)==r0['eligible_n']==r1['eligible_n'],'Validation eligibility mismatch')
        strata=((tt//(3600*SEC)%24)*36+np.searchsorted(cuts,xx[:,2],side='right')*9+np.searchsorted(pcuts,past,side='right')*3+np.where(abs(xx[:,1])==0,0,np.where(abs(xx[:,1])<=.25,1,2)))
        strata=strata*3+np.searchsorted(precuts,v2.prechange_strength(y[:,v2.PRECHANGE_SLICE],scale),side='right')
        detail,e,r=audit(spec,t,j);audit_rows.extend(detail);coverage.append(r)
        # Union is a timestamp-second union, not a pool of incomparable detector scores.
        eix=lookup(tt,sorted({z['close_us'] for z in e}));require(np.all(eix>=0),'Archive lookup failed')
        e_sp=spaced(tt,eix)
        for res in RES:
            key=f'latent_{res}_shift';score=v2.shift_scores({key:d[key]},{key:fits[res]})[key+'_mahal']
            baseline={p:(native.ranked_events(tt,score,r0['retrospective_budget']) if p==POLICIES[0] else native.chronological(tt,score,old['training_thresholds'][key+'_mahal'])) for p in POLICIES}
            for p,lix in baseline.items():
                actual={'n':len(lix),'outcome':dict(zip(v2.OUTCOMES,y[lix].mean(0).tolist())) if len(lix) else None,'matched_refined':native.matched_events(y,tt,lix,strata)}
                for prior in (r0['methods'][key+'_mahal']['events'][p],r1['methods'][res+'_trained_mahal']['events'][p]):
                    equivalent({k:prior[k] for k in actual},actual,f'{day}/{res}/{p}')
                    all_checks+=1
                native.check_spacing(tt,lix)
            # Equal-count comparison uses actual spaced archived frequency, not the
            # original fixed budget. No score ranking across unlike detectors.
            l_equal=native.ranked_events(tt,score,len(e_sp));require(len(l_equal)==len(e_sp),'Cannot achieve matched count')
            comparisons=[('natural_vs_'+p,eix,lix) for p,lix in baseline.items()]
            comparisons.append(('archive_earliest20s_vs_latent_rank_equal_count',e_sp,l_equal))
            # Optional within-model ranks: do not mix scale-incompatible scores.
            # Explicitly distinguish these historical event-only rankings from
            # continuous detector scores and from the union comparison.
            for model in KNOWN_MODELS:
                er=[z for z in e if z['model_name']==model]
                if any(z['model_trigger_score'] is None or not math.isfinite(float(z['model_trigger_score'])) for z in er):
                    print('SKIP within-model rank: invalid trigger scores',day,model,flush=True);continue
                best={}
                for z in er:best[z['close_us']]=max(best.get(z['close_us'],-math.inf),float(z['model_trigger_score']))
                ix=lookup(tt,sorted(best)); vals=np.array([best[int(tt[i])] for i in ix]); sel=native.ranked_events(tt[ix],vals,r0['retrospective_budget']) if len(ix) else np.empty(0,int)
                ei=ix[sel];li=native.ranked_events(tt,score,len(ei));require(len(ei)==len(li),'Within-model budget mismatch')
                comparisons.append(('within_model_rank_'+model,ei,li))
            for comp,ei,li in comparisons:
                # Private selection trace, including proximity to the entire
                # same-date archive (also unverified/ineligible rows). This
                # guards against claiming novelty from thinned comparators.
                all_archive_closes=np.array(sorted({z['close_us'] for z in detail}),dtype=np.int64)
                for pop,ix,other in [('engineered',ei,li),('learned',li,ei)]:
                    near_selected=mark_subset(tt,ix,other)
                    near_full=mark_subset(tt,ix,eix)
                    near_any=nearest_signed(tt[ix],all_archive_closes)
                    for k,i in enumerate(ix):
                        selection_rows.append({'day':day,'resolution':res,'comparison':comp,'population':pop,
                            'close_us':int(tt[i]),'latent_score':float(score[i]),
                            'near_selected_other_5s':bool(near_selected[k]),
                            'near_full_verified_eligible_archive_5s':bool(near_full[k]),
                            'near_any_same_date_archive_5s':bool(abs(near_any[k])<=5*SEC) if len(near_any) else False})
                event_result(day,res,comp,'engineered',ei,y,tt,strata,x,j)
                event_result(day,res,comp,'learned',li,y,tt,strata,x,j)
                comparison_overlap = overlap(tt[ei],tt[li])
                for z in comparison_overlap:overlap_rows.append({'day':day,'resolution':res,'comparison':comp,**z})
                es=mark_subset(tt,ei,li);ls=mark_subset(tt,li,ei);union=np.union1d(ei,li)
                ov5 = next(z for z in comparison_overlap if z['tolerance_s']==5)
                require(int(es.sum())==ov5['engineered_near_learned'] and int(ls.sum())==ov5['learned_near_engineered'],
                        f'Subgroup proximity mismatch: {day}/{res}/{comp}')
                require(len(np.unique(ei))==len(ei) and len(np.unique(li))==len(li),'Duplicate selection indices')
                for pop,ix in [('engineered_near_learned_5s',ei[es]),('engineered_not_near_learned_5s',ei[~es]),('learned_near_engineered_5s',li[ls]),('learned_not_near_engineered_5s',li[~ls])]:
                    event_result(day,res,comp,pop,ix,y,tt,strata,x,j,exclude=union)
                # Compare exact raw event timestamps to learned closes, not just
                # close-to-close alignment. Dedup timestamp/direction keys.
                selected_e=set(tt[ei].tolist());ets=sorted({(z['ts_us'],z['direction']) for z in e if z['close_us'] in selected_e and (not comp.startswith('within_model_rank_') or z['model_name']==comp.removeprefix('within_model_rank_'))})
                rawt=np.array([z[0] for z in ets],dtype=np.int64); lt=np.sort(tt[li]); dl=nearest_signed(rawt,lt)
                k=np.searchsorted(lt,rawt,side='left')-1
                prior5=int(((k>=0)&(rawt-lt[np.maximum(k,0)]<=5*SEC)).sum()) if len(lt) else 0
                lag_rows.append({'day':day,'resolution':res,'comparison':comp,'distinct_engineered_ts_direction':len(rawt),'strictly_prior_learned_within5s':prior5,'nearest_learned_minus_raw_event_within20s':stats_lag(dl[np.abs(dl)<=20*SEC]),'nearest_learned_minus_raw_event_all':stats_lag(dl)})
        print('VALIDATE',day,'prior replay PASS; eligible',len(j),'verified archive seconds',len(eix),flush=True)
    require(all_checks==160,f'Unexpected replay count {all_checks}')
    metrics=summarize_metrics(metric_rows,v2.OUTCOMES);pairs=paired_metrics(metric_rows,v2.OUTCOMES)
    agg=[]
    for key in sorted({(r['resolution'],r['comparison'],r['tolerance_s']) for r in overlap_rows}):
        g=[r for r in overlap_rows if (r['resolution'],r['comparison'],r['tolerance_s'])==key];en=sum(r['engineered_n'] for r in g);ln=sum(r['learned_n'] for r in g);e=sum(r['engineered_near_learned'] for r in g);l=sum(r['learned_near_engineered'] for r in g)
        agg.append({'resolution':key[0],'comparison':key[1],'tolerance_s':key[2],'days':len(g),'engineered_n':en,'learned_n':ln,'engineered_near_learned':e,'learned_near_engineered':l,'engineered_fraction_pooled':e/en if en else None,'learned_fraction_pooled':l/ln if ln else None,'one_to_one_n':sum(r['one_to_one_n'] for r in g), 'exact_jaccard':e/(en+ln-e) if key[2]==0 and en+ln-e else None})
    a.out.mkdir(parents=True,exist_ok=False)
    flat=[]
    for r in metric_rows:
        for y in v2.OUTCOMES:
            m=r['matched_refined'];flat.append({**{k:r[k] for k in ('day','resolution','comparison','population','n')},'outcome':y,'matched_n':m['matched_n'],'selected_mean':r['outcome'][y] if r['outcome'] else None,'matched_observed':m['observed'][y] if m['observed'] else None,'matched_reference':m['control'][y] if m['control'] else None,'matched_difference':m['difference'][y] if m['difference'] else None})
    write_csv(a.out/'engineered_comparison_daily_metrics.csv',flat)
    write_csv(a.out/'engineered_comparison_metrics.csv',metrics)
    write_csv(a.out/'engineered_comparison_overlap.csv',overlap_rows)
    write_csv(a.out/'engineered_comparison_profiles.csv',profile_rows)
    write_csv(a.out/'engineered_comparison_coverage.csv',coverage)
    write_csv(a.out/'PRIVATE_archive_alignment_rows.csv',audit_rows)
    write_csv(a.out/'PRIVATE_comparison_selected_events.csv',selection_rows)
    # Equal-date profile aggregation, retaining the number of contributing
    # dates and selected events for each population/offset.
    pg=defaultdict(list)
    for r in profile_rows:pg[(r['resolution'],r['comparison'],r['population'],r['offset_s'],r['state'])].append(r)
    profile_mean=[dict(zip(('resolution','comparison','population','offset_s','state'),k),
        mean_equal_date=float(np.mean([r['mean'] for r in g])),days=len(g),events=sum(r['events'] for r in g)) for k,g in sorted(pg.items())]
    write_csv(a.out/'engineered_comparison_mean_profiles.csv',profile_mean)
    summary={'version':'engineered-comparison-v1.1','subgroup_proximity_fix':'Sort reference timestamps before nearest-neighbor search; assert subgroup counts against independent overlap aggregation.','scope':'Canonical01 development only; no reserved test partition opened or outcome used; no training/inference/detector rerun.',
        'interpretation':['Historical v9 positives audited against raw trades; archive completeness is not established. Not near archived events does not establish absence of engineered shocks.','Natural archived events may cluster and overlap forward windows. Equal-count comparisons use common 20s separation but archive chronological selection and retrospective learned ranking differ. Within-model rankings use event-only trigger scores, not a common continuous score.','All outcomes recomputed on original eligible whole-second grid. Same second is not simultaneous raw event time. Positive learned-minus-raw lag means learned AFTER raw. Nearest-neighbor overlap can be many-to-one; maximum-cardinality ordered pairing additionally reported.','Subgroup profiles use common exclusion of both methods within each comparison. Shared subgroups are represented at their own decision closes; not independent samples. Exclusive labels mean no nearby event in the selected comparator, not proof of a new shock class.','Date bootstrap descriptive; dates and overlapping observations dependent. No trading or causal claims.','Archive dates with no verified eligible events remain in coverage and counts; paired matched differences only on common matched days. No event absence imputed as zero effect.'],
        'source_hashes':{**hashes,**EXPECTED,'script':sha(Path(__file__))},'archive':archive_meta,'train_dates':tr,'validation_dates':va,'reserved_dates_metadata_only':sorted(reserved),'train_eligible_n':total,'prior_replay_checks':all_checks,'coverage_totals_by_split':{split:{k:sum(r[k] for r in coverage if r['split']==split) for k in ('source_rows','quarantined_date_mismatch_rows','raw_verified_rows','verified_grid_rows','verified_eligible_rows','verified_eligible_distinct_ts_direction','verified_eligible_seconds','eligible_unverified_rows','eligible_seconds')} for split in ('train','val')},'outcomes':list(v2.OUTCOMES),'coverage':coverage,'mean_day_metrics':metrics,'paired_day_contrasts':pairs,'aggregate_overlap':agg,'raw_event_timing':lag_rows}
    jwrite(a.out/'engineered_comparison_summary.json',summary)
    print('COMPLETE',a.out,flush=True)


def self_test():
    import analyze_shockfm_transitions_v2 as v2
    import analyze_shockfm_native_events_v1 as native
    assert close_us(0)==SEC and close_us(SEC-1)==SEC and close_us(SEC)==2*SEC
    t=np.arange(100,dtype=np.int64)*SEC
    assert lookup(t,[0,SEC+1,99*SEC,100*SEC]).tolist()==[0,-1,99,-1]
    assert spaced(t,[0,1,19,20,39,40]).tolist()==[0,20,40]
    assert nearest_signed(np.array([5*SEC]),np.array([3*SEC,7*SEC])).tolist()==[-2*SEC]
    e=np.array([1,2,3])*SEC;l=np.array([2])*SEC
    o=overlap(e,l);assert o[1]['engineered_near_learned']==3 and o[1]['one_to_one_n']==1
    assert overlap([],l)[0]['learned_near_engineered']==0
    # Regression: ranked_events returns score order, not chronological order.
    # Reference timestamps must be sorted without changing query order.
    assert nearest_signed(np.array([5,1,9])*SEC,np.array([9,1,5])*SEC).tolist()==[0,0,0]
    a=np.array([10,50,90]); b=np.array([90,10,50])
    assert mark_subset(t,a,b).tolist()==[True,True,True]
    assert mark_subset(t,b,a).tolist()==[True,True,True]
    rng=np.random.default_rng(17)
    for _ in range(200):
        a=rng.integers(0,1000,size=30,dtype=np.int64)*SEC
        b=rng.integers(0,1000,size=25,dtype=np.int64)*SEC
        brute=np.array([min(b,key=lambda z:(abs(int(z)-int(q)),int(z)))-q for q in a])
        assert np.array_equal(nearest_signed(a,b),brute)
    assert mark_subset(t,a[:0].astype(int),np.array([1,2])).size==0
    assert mark_subset(t,np.array([1,2]),np.empty(0,int)).tolist()==[False,False]
    assert trade_status({10:[(0,100),(2,101)]},10,101)=='exact_trade'
    assert trade_status({10:[(0,100),(2,101)]},10,100)=='trade_price_mismatch'
    assert trade_status({},10,101)=='timestamp_absent'
    y=np.ones((100,len(v2.OUTCOMES)));y[10]=4;y[11]=100;st=np.zeros(100,int)
    m=matches_with_exclusion(v2,y,t,np.array([10]),st,np.array([10,11]));assert m['matched_n']==1 and abs(m['difference']['activity_shift5']-3)<1e-12
    assert native.ranked_events(t,np.arange(100),3).size==3
    # Exact outcome and feature-grid contract from original v2 implementation.
    x=np.zeros((100,9));x[:,0]=100;x[:,2]=3;x[:,7:9]=4
    h=[np.zeros((100,128)),np.zeros((100,128))];j=v2.indices(t);_,_,Y,_=v2.parts(t,x,h,j)
    assert Y.shape==(len(j),17) and np.all(Y==0)
    assert len(close_profile(x,j,np.array([0]))['log1p_messages'])==31
    print('SELF-TEST PASS: boundary alignment, overlap denominators, spacing, raw trade status, subgroup exclusion, outcome/profile contract',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',type=Path,default=ROOT/'outputs/shockfm_canonical01/canonical01_plan.json')
    p.add_argument('--native-summary',type=Path,default=ROOT/'outputs/shockfm_native_events_canonical01/native_event_summary.json')
    p.add_argument('--ablation-summary',type=Path,default=ROOT/'outputs/shockfm_representation_ablation_canonical01/representation_ablation_summary.json')
    p.add_argument('--one-dir',type=Path,default=ROOT/'outputs/shockfm_training_v2/canonical01_1s_e30_s2026/dense_scores_best')
    p.add_argument('--quarter-dir',type=Path,default=ROOT/'outputs/shockfm_training_v2/canonical01_250ms_e30_s2026/dense_scores_best_1s_aligned')
    p.add_argument('--archive',type=Path,default=ROOT/'data/processed/shock_events/shock_event_features_v9.parquet')
    p.add_argument('--raw-root',type=Path,default=ROOT/'data/processed/es_t2_parquet')
    p.add_argument('--out',type=Path,default=ROOT/'outputs/shockfm_engineered_comparison_canonical01_v1_1')
    p.add_argument('--self-test',action='store_true')
    a=p.parse_args();self_test()
    if not a.self_test:run(a)

if __name__=='__main__':
    with threadpool_limits(limits=2): main()
