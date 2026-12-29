"""ShockFM Phase V-B.1: causal conventional change-detector benchmarks.

Development only. Uses the original Canonical01 whole-second state grid and
saved compact latent representations. No raw parquet read, model training,
inference, archive rerun, or reserved test access. All baseline fit/threshold
choices are fixed here before validation; no outcome-driven baseline tuning.
Requires analyze_shockfm_engineered_comparison_v1_1.py and its existing modules.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
import analyze_shockfm_engineered_comparison_v1_1 as va
import analyze_shockfm_transitions_v2 as v2
import analyze_shockfm_native_events_v1 as native

ROOT = Path(__file__).resolve().parent.parent
BASELINES = ('activity_innovation5','depth_change5','imbalance_change5',
             'state_change5_mahal','ewma_innovation_mahal','bounded_cusum')
LATENTS = ('latent_250ms_shift_mahal','latent_1s_shift_mahal')
METHODS = LATENTS + BASELINES
ALPHA = .2
DRIFT = .5
OFFSETS = tuple(range(-10,21))

def primitives(x,j):
    """All inputs are at or before j; 19 observed seconds, no outcome inputs."""
    z=np.column_stack((np.log1p(x[:,2]),x[:,5],
                       np.log1p(x[:,7]+x[:,8]),x[:,6]))
    early=v2.state_summary(x[j[:,None]+np.arange(-9,-4)])
    recent=v2.state_summary(x[j[:,None]+np.arange(-4,1)])
    past=v2.state_summary(x[j[:,None]+np.arange(-5,0)])
    w=(1-ALPHA)**np.arange(17,-1,-1)
    w=w/w.sum()
    ewma=np.einsum('ntd,t->nd',z[j[:,None]+np.arange(-18,0)],w)
    return {'change':recent-early,'innovation':z[j]-ewma,
            'increments':z[j]-z[j-1],
            'activity':np.abs(z[j,0]-past[:,0])},z

def cusum(z,j,mu,sd):
    """Two-sided Page-type CUSUM on standardized signed increments.
    Reset at t-18 for each candidate; score maximum final excursion across
    channels/signs. No state carried from outside the same 19-second context."""
    pos=np.zeros((len(j),z.shape[1]));neg=pos.copy()
    for k in range(-17,1):
        r=(z[j+k]-z[j+k-1]-mu)/sd
        pos=np.maximum(0,pos+r-DRIFT)
        neg=np.maximum(0,neg-r-DRIFT)
    return np.maximum(pos,neg).max(1)

def baseline_scores(x,j,fits):
    a,z=primitives(x,j)
    s={'activity_innovation5':a['activity'],
       'depth_change5':np.abs(a['change'][:,2]),
       'imbalance_change5':np.abs(a['change'][:,3]),
       'state_change5_mahal':v2.shift_scores({'change':a['change']},{'change':fits['change']})['change_mahal'],
       'ewma_innovation_mahal':v2.shift_scores({'innovation':a['innovation']},{'innovation':fits['innovation']})['innovation_mahal'],
       'bounded_cusum':cusum(z,j,*fits['increments'][:2])}
    va.require(all(np.isfinite(u).all() and len(u)==len(j) for u in s.values()),'Invalid score')
    return s

def latent_deltas(h,j):
    return {'latent_1s_shift':h[0][j+1].astype(float)-h[0][j],
            'latent_250ms_shift':h[1][j+1].astype(float)-h[1][j]}

def merge_moments(acc,k,a):
    m=v2.moments(a)
    acc[k]=m if k not in acc else tuple(u+v for u,v in zip(acc[k],m))

def bootstrap(z):
    if len(z)<2:return None
    rng=np.random.default_rng(2026)
    return np.quantile(z[rng.integers(0,len(z),(10000,len(z)))].mean(1),[.025,.975]).tolist()

def self_test():
    rng=np.random.default_rng(17)
    x=np.zeros((100,9));x[:,0]=5000
    x[:,2]=rng.integers(0,100,100);x[:,5]=rng.uniform(.25,.5,100)
    x[:,6]=rng.uniform(-1,1,100);x[:,7:9]=rng.integers(1,100,(100,2))
    j=np.arange(19,80)
    a,z=primitives(x,j)
    fits={k:v2.metric(v2.moments(a[k])) for k in ('change','innovation','increments')}
    s=baseline_scores(x,j,fits)
    for k in (19,40,79):
        xx=x.copy();xx[k+1:]=0
        ss=baseline_scores(xx,np.array([k]),fits)
        for name in BASELINES:np.testing.assert_allclose(ss[name],s[name][k-19:k-18],rtol=1e-12,atol=1e-12)
    # Exact trailing-window test: a step in depth at decision close.
    a0=np.zeros((100,9));a0[:,0]=5000;a0[:,7:9]=5;a0[40,7:9]=10
    q,_=primitives(a0,np.array([40]))
    np.testing.assert_allclose(q['change'][0,2],np.log(13)-np.log(11))
    zz=np.arange(100,dtype=float)[:,None]
    np.testing.assert_allclose(cusum(zz,np.array([40]),np.array([0.]),np.array([1.])),[9.])
    assert cusum(np.zeros((100,4)),np.array([40]),np.zeros(4),np.ones(4))[0]==0
    assert len(native.ranked_events(np.arange(100)*va.SEC,np.arange(100),3))==3
    print('SELF-TEST PASS: causal perturbation, signed state windows, bounded CUSUM, event budget',flush=True)

def run(a):
    va.require(not a.out.exists(),'Output exists; use a new --out')
    for key,path in [('plan',a.plan),('native',a.native_summary),('ablation',a.ablation_summary)]:
        va.require(va.sha(path)==va.EXPECTED[key],f'Unexpected {key} hash')
    old=va.jread(a.native_summary);abl=va.jread(a.ablation_summary);man=abl['manifest'];plan=va.jread(a.plan)
    prev=va.jread(a.engineered_summary)
    va.require(prev['version']=='engineered-comparison-v1.1' and prev['prior_replay_checks']==160,'Expected corrected Phase V-A')
    va.require(prev['source_hashes']['script']==va.sha(Path(va.__file__)),'Phase V-A script hash mismatch')
    one,quarter,tr,vl=v2.read_meta(a.one_dir,a.quarter_dir)
    train=[q[0] for q in tr];val=[q[0] for q in vl];reserved=set(plan['dates']['test'])
    va.require(train==plan['dates']['train']==old['train_dates']==man['train_dates']==prev['train_dates'] and val==plan['dates']['val']==old['validation_dates']==man['validation_dates']==prev['validation_dates'] and len(train)==120 and len(val)==len(reserved)==20 and not set(train+val)&reserved,'Wrong or forbidden date scope')
    va.require(not plan['test_scored'] and man['dim']==128 and not man['linear_only'],'Wrong canonical source')
    hashes={'one':va.sha(a.one_dir/'score_summary.json'),'quarter':va.sha(a.quarter_dir/'score_summary.json'),'transition_v2':va.sha(Path(v2.__file__)),'script':va.sha(Path(native.__file__))}
    va.require(hashes==old['source_hashes']==man['source_hashes'],'Prior source provenance mismatch')
    va.require(man['native_summary_sha256']==va.sha(a.native_summary),'Wrong native source')
    for res,meta in [('1s',one),('250ms',quarter)]:
        va.require(man['model_info'][res]['training_seed']==2026 and man['model_info'][res]['checkpoint_sha256']==meta['checkpoint_sha256'],'Wrong seed/checkpoint')
    va.require(old['cooldown_seconds']==20 and old['events_per_hour_target']==12.5 and old['outcome_columns']==list(v2.OUTCOMES),'Wrong event contract')
    allowed=set(train+val)
    def read(spec):
        day,split,n=spec
        va.require(day in allowed and day not in reserved and split in ('train','val'),'Forbidden score partition')
        for folder in (a.one_dir,a.quarter_dir):
            f=folder/f'scores_{day}.npz'
            va.require(va.sha(f)==va.source_digest_for(man,day,folder),f'Score hash changed {f}')
        t,x,h,_,_=v2.read_day(a.one_dir,a.quarter_dir,day,n);j=v2.indices(t)
        va.require(len(j)>0,f'No eligible seconds: {day}')
        return t,x,h,j
    acc={};total=0
    for spec in tr:
        t,x,h,j=read(spec);total+=len(j)
        u,_=primitives(x,j)
        for k in ('change','innovation','increments'):merge_moments(acc,k,u[k])
        for k,z in latent_deltas(h,j).items():merge_moments(acc,k,z)
        print('FIT',spec[0],len(j),flush=True)
    va.require(total==old['train_eligible_n']==prev['train_eligible_n'],'Training eligibility mismatch')
    fits={k:v2.metric(m) for k,m in acc.items()}
    def score(x,h,j):
        z=baseline_scores(x,j,fits)
        zz=v2.shift_scores(latent_deltas(h,j),fits)
        z.update({k:zz[k] for k in LATENTS})
        return z
    cal=defaultdict(list)
    for spec in tr:
        t,x,h,j=read(spec);z=score(x,h,j)
        for k in BASELINES:cal[k].append((t[j],z[k]))
        print('CALIBRATE',spec[0],flush=True)
    target=round(total*old['events_per_hour_target']/3600)
    thresholds={};train_counts={}
    for k in BASELINES:
        thresholds[k],train_counts[k]=native.calibrate_event_threshold(cal[k],target)
        print('THRESHOLD',k,thresholds[k],train_counts[k],flush=True)
    del cal
    for k in LATENTS:thresholds[k]=old['training_thresholds'][k]
    cuts=np.asarray(old['activity_cuts']);pcuts=np.asarray(old['past_activity_cuts']);scale=np.asarray(old['prechange_scale']);precuts=np.asarray(old['prechange_cuts'])
    old_by={r['day']:r for r in old['validation']};ab_by={r['day']:r for r in abl['validation']}
    rows=[];profiles=[];ov=[];selected=[]; checks=0
    for spec in vl:
        day=spec[0];t,x,h,j=read(spec);tt=t[j]
        _,_,y,past=v2.parts(t,x,h,j);xx=x[j];scores=score(x,h,j)
        r0=old_by[day];r1=ab_by[day]
        va.require(len(j)==r0['eligible_n']==r1['eligible_n'],'Validation eligibility mismatch')
        st=((tt//(3600*va.SEC)%24)*36+np.searchsorted(cuts,xx[:,2],side='right')*9+np.searchsorted(pcuts,past,side='right')*3+np.where(abs(xx[:,1])==0,0,np.where(abs(xx[:,1])<=.25,1,2)))
        st=st*3+np.searchsorted(precuts,v2.prechange_strength(y[:,v2.PRECHANGE_SLICE],scale),side='right')
        for policy in va.POLICIES:
            picks={}
            for k in METHODS:
                ix=native.ranked_events(tt,scores[k],r0['retrospective_budget']) if policy==va.POLICIES[0] else native.chronological(tt,scores[k],thresholds[k])
                if policy==va.POLICIES[0]:va.require(len(ix)==r0['retrospective_budget'],'Equal budget not achieved')
                native.check_spacing(tt,ix);picks[k]=ix
                match=native.matched_events(y,tt,ix,st)
                obs=dict(zip(v2.OUTCOMES,y[ix].mean(0).tolist())) if len(ix) else None
                actual={'n':len(ix),'outcome':obs,'matched_refined':match}
                if k in LATENTS:
                    res='250ms' if '250ms' in k else '1s'
                    for prior in (r0['methods'][k]['events'][policy],r1['methods'][res+'_trained_mahal']['events'][policy]):
                        va.equivalent({u:prior[u] for u in actual},actual,f'{day}/{k}/{policy}')
                        checks+=1
                for outcome in v2.OUTCOMES:
                    rows.append({'day':day,'method':k,'policy':policy,'outcome':outcome,'selected':len(ix),'matched':match['matched_n'],'selected_mean':obs[outcome] if obs else None,'matched_observed':match['observed'][outcome] if match['observed'] else None,'matched_reference':match['control'][outcome] if match['control'] else None,'matched_difference':match['difference'][outcome] if match['difference'] else None})
                prof=va.close_profile(x,j,ix)
                if prof:
                    for state,z in prof.items():
                        for off,value in zip(OFFSETS,z):profiles.append({'day':day,'method':k,'policy':policy,'state':state,'offset_s':off,'mean':value,'events':len(ix)})
                for i in ix:selected.append({'day':day,'method':k,'policy':policy,'close_us':int(tt[i]),'score':float(scores[k][i])})
            for l in LATENTS:
                for b in BASELINES:
                    for z in va.overlap(tt[picks[b]],tt[picks[l]]):
                        # overlap() labels are historical; here engineered means conventional baseline.
                        ov.append({'day':day,'latent':l,'baseline':b,'policy':policy,'tolerance_s':z['tolerance_s'],'baseline_n':z['engineered_n'],'latent_n':z['learned_n'],'baseline_near_latent':z['engineered_near_learned'],'latent_near_baseline':z['learned_near_engineered'],'one_to_one_n':z['one_to_one_n']})
        print('VALIDATE',day,'prior replay PASS',len(j),flush=True)
    va.require(checks==160,'Prior replay incomplete')
    groups=defaultdict(list)
    for r in rows:groups[(r['method'],r['policy'],r['outcome'])].append(r)
    agg=[]
    for k,g in sorted(groups.items()):
        obs=[r['selected_mean'] for r in g if r['selected_mean'] is not None]
        z=np.array([r['matched_difference'] for r in g if r['matched_difference'] is not None])
        agg.append(dict(zip(('method','policy','outcome'),k),days_total=len(g),days_matched=len(z),selected=sum(r['selected'] for r in g),matched=sum(r['matched'] for r in g),mean_day_selected=float(np.mean(obs)) if obs else None,mean_day_matched_difference=float(z.mean()) if len(z) else None,descriptive_date_bootstrap95=bootstrap(z)))
    contrasts=[]
    for l in LATENTS:
        for b in BASELINES:
            for policy in va.POLICIES:
                for outcome in v2.OUTCOMES:
                    x={r['day']:r['matched_difference'] for r in groups[(l,policy,outcome)] if r['matched_difference'] is not None}
                    y={r['day']:r['matched_difference'] for r in groups[(b,policy,outcome)] if r['matched_difference'] is not None}
                    ds={day:x[day]-y[day] for day in sorted(x.keys()&y.keys())};z=np.array(list(ds.values()))
                    contrasts.append({'latent':l,'baseline':b,'policy':policy,'outcome':outcome,'paired_days':len(z),'mean_latent_minus_baseline':float(z.mean()) if len(z) else None,'positive_days':int((z>0).sum()),'descriptive_date_bootstrap95':bootstrap(z),'day_differences':ds})
    pg=defaultdict(list)
    for r in profiles:pg[(r['method'],r['policy'],r['state'],r['offset_s'])].append(r)
    means=[]
    for k,g in sorted(pg.items()):
        z=np.array([r['mean'] for r in g]);ci=bootstrap(z)
        means.append(dict(zip(('method','policy','state','offset_s'),k),mean_equal_date=float(z.mean()),days=len(z),events=sum(r['events'] for r in g),date_bootstrap95_low=ci[0] if ci else None,date_bootstrap95_high=ci[1] if ci else None))
    a.out.mkdir(parents=True,exist_ok=False)
    va.write_csv(a.out/'statistical_baselines_daily_metrics.csv',rows)
    va.write_csv(a.out/'statistical_baselines_metrics.csv',agg)
    va.write_csv(a.out/'statistical_baselines_overlap.csv',ov)
    va.write_csv(a.out/'statistical_baselines_daily_profiles.csv',profiles)
    va.write_csv(a.out/'statistical_baselines_mean_profiles.csv',means)
    va.write_csv(a.out/'PRIVATE_statistical_baselines_selected_events.csv',selected)
    va.jwrite(a.out/'statistical_baselines_summary.json',{'version':'statistical-baselines-v1','scope':'Canonical01 development only; no reserved test partition read, no model training or inference','source_hashes':{**hashes,'analysis_script':va.sha(Path(__file__)),'phase_va_script':va.sha(Path(va.__file__)),'phase_va_summary':va.sha(a.engineered_summary),**va.EXPECTED},'train_dates':train,'validation_dates':val,'reserved_dates_metadata_only':sorted(reserved),'train_eligible_n':total,'prior_replay_checks':checks,'train_target':target,'baseline_train_counts':train_counts,'thresholds':thresholds,'baseline_definitions':{'activity_innovation5':'absolute current log1p message count minus log1p mean message count in previous 5 seconds','depth_change5':'absolute change in log1p mean displayed depth between t-9:t-5 and t-4:t','imbalance_change5':'absolute change in mean signed OBI over same windows','state_change5_mahal':'regularized train-fitted Mahalanobis RMS of signed 4-channel change over those windows','ewma_innovation_mahal':'current four-channel state minus normalized lagged 18-second EWMA, alpha=.2, train-fitted Mahalanobis RMS','bounded_cusum':'two-sided CUSUM on train standardized signed one-second state increments, drift .5, reset at t-18, max final component'},'calibration':{k:{'mean':fits[k][0].tolist(),'sd':fits[k][1].tolist(),'invsqrt':fits[k][2].tolist()} for k in ('change','innovation','increments')},'interpretation':['All baseline inputs are available by decision close. Shared eligibility also requires complete outcome coverage.','Baselines use common one-second state observations, not all 250ms native channels; no claim of information-matched superiority over all conventional methods.','Primary historical matching includes prechange bins, which are related to some comparator scores; report coverage and unmatched averages.','Retrospective ranks are not deployable; chronological thresholds fixed on training.','Profile intervals are pointwise descriptive date bootstrap, not simultaneous bands or causal estimates.','No tuning based on validation outcomes; no trading claim.'],'mean_day_metrics':agg,'paired_day_contrasts':contrasts})
    print('COMPLETE',a.out,flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',type=Path,default=ROOT/'outputs/shockfm_canonical01/canonical01_plan.json')
    p.add_argument('--native-summary',type=Path,default=ROOT/'outputs/shockfm_native_events_canonical01/native_event_summary.json')
    p.add_argument('--ablation-summary',type=Path,default=ROOT/'outputs/shockfm_representation_ablation_canonical01/representation_ablation_summary.json')
    p.add_argument('--engineered-summary',type=Path,default=ROOT/'outputs/shockfm_engineered_comparison_canonical01_v1_1/engineered_comparison_summary.json')
    p.add_argument('--one-dir',type=Path,default=ROOT/'outputs/shockfm_training_v2/canonical01_1s_e30_s2026/dense_scores_best')
    p.add_argument('--quarter-dir',type=Path,default=ROOT/'outputs/shockfm_training_v2/canonical01_250ms_e30_s2026/dense_scores_best_1s_aligned')
    p.add_argument('--out',type=Path,default=ROOT/'outputs/shockfm_statistical_baselines_canonical01_v1')
    p.add_argument('--self-test',action='store_true')
    a=p.parse_args();self_test()
    if not a.self_test:run(a)

if __name__=='__main__':
    with threadpool_limits(limits=2):main()
