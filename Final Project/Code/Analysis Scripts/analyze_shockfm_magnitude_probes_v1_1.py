"""ShockFM V-B.3: prespecified magnitude-aware incremental probes.
Development only; no new neural training/inference or reserved data.
Replays V-B.2 E and E+signed regressions, then evaluates the same train-fitted
Mahalanobis magnitudes used for discovery with a fixed four-term spline basis.
The conventional score reference receives identical nonlinear transformations.
Revision 1.1: keep fitted spline knots separate from matching-stratum cuts;
add validation-path regression tests. No change to the experimental design.
"""
from __future__ import annotations
import argparse, hashlib, json, csv
from pathlib import Path
from collections import defaultdict
import numpy as np
from threadpoolctl import threadpool_limits
import analyze_shockfm_engineered_comparison_v1_1 as va
import analyze_shockfm_transitions_v2 as v2
import analyze_shockfm_native_events_v1 as native
import analyze_shockfm_statistical_baselines_v1 as vb1
import fit_shockfm_tokenizer_v3 as tok

ROOT=Path(__file__).resolve().parent.parent
SEEDS=(2026,17,29)
CACHED=('pca',)+tuple(f'rp_{s}' for s in SEEDS)+tuple(f'random_transformer_{s}' for s in SEEDS)
RES=('1s','250ms')
TRAIN_PER_DAY=512
BATCH=512
RIDGE=.01
FUTURE=tuple(v2.OUTCOMES[:-4])
TARGETS=FUTURE+tuple(f'{period}_level_{name}' for period in ('post','late') for name in v2.CHANGE_FEATURES)
EXPECTED_STAT='2b380109a306f3111083a71bfef734e3a082444885bb2add3b7bca37b5dd6747'
EXPECTED_PROBE='0ec4dce2c4682e7203740b79b4006f35dc5a71350f3ece26530b96b4468c79d9'
EXPECTED_DAILY='859b0b67eab65e17aef2f4b4e4da470bc97e26b43d8701fc5c126428f973cdb2'
RADIAL=('trained',)+CACHED
QUANTILES=(.90,.99,.995)

def basis(logscore,cuts=None):
    logscore=np.asarray(logscore,float)
    return np.column_stack((logscore, np.zeros((len(logscore),3)) if cuts is None
                            else np.maximum(0,logscore[:,None]-np.asarray(cuts)[None,:])))

def fill_bases(X,sl,cuts=None):
    # X is an independent array. Fit only on the fixed training sample.
    keys={k for k in sl if k.startswith(('radial_', 'flex_'))}
    if cuts is not None:
        require(isinstance(cuts,dict) and set(cuts)==keys,
                'Expected training-fitted spline knot dictionary, not matching cuts')
        for k in keys:
            v=np.asarray(cuts[k],float)
            require(v.shape==(len(QUANTILES),) and np.isfinite(v).all() and
                    np.all(np.diff(v)>=0),f'Invalid spline knots: {k}')
    fitted={} if cuts is None else cuts
    for k in sl:
        if k in keys:
            z=X[:,sl[k][0]].astype(float)
            if cuts is None: fitted[k]=np.quantile(z,QUANTILES).tolist()
            X[:,sl[k]]=basis(z,fitted[k])
    return fitted

def require(b,msg):
    if not b: raise ValueError(msg)

def boot(z):
    z=np.asarray(z,float)
    if len(z)<2:return None
    rng=np.random.default_rng(2026)
    return np.quantile(z[rng.integers(0,len(z),(10000,len(z)))].mean(1),[.025,.975]).tolist()

def targets(x,j):
    # Same 13 forward-dependent outcomes; no early-to-recent outcome labels.
    past=x[j[:,None]+np.arange(-5,0)]
    recent=x[j[:,None]+np.arange(-4,1)]
    post=x[j[:,None]+np.arange(1,6)]
    late=x[j[:,None]+np.arange(6,11)]
    f=x[j[:,None]+np.arange(1,21),0]
    y=np.column_stack((np.abs(f-x[j,0,None]).max(1),
                        v2.state_change(past,post),v2.state_change(recent,post),
                        v2.state_change(post,late),v2.state_summary(post),
                        v2.state_summary(late)))
    require(y.shape==(len(j),len(TARGETS)) and np.isfinite(y).all(),'Target shape/finite failure')
    return y

def summaries(old,new,q,stat):
    # Summaries on exactly the same transformed native contexts as raw comparator.
    # q = native bins per second. Both 19s contexts are observed at decision close.
    def one(z):
        parts=[z[:,-1],z[:,0],z.std(1),z.min(1),z.max(1),
               np.abs(np.diff(z,axis=1)).mean(1)]
        for h in (1,5,10,19):
            parts.append(z[:,-h*q:].mean(1))
        parts.append(z[:,-5*q:].mean(1)-z[:,-10*q:-5*q].mean(1))
        return np.column_stack(parts)
    u=one(old);v=one(new)
    return np.column_stack((v,u,v-u,stat))

def make_blocks(old,new,trained,cache,stat,q,metric_fits,res):
    E=summaries(old,new,q,stat)
    out={'E':E,'trained':trained}
    for i,k in enumerate(CACHED):out[k]=cache[:,i,:]
    for k in RADIAL:
        name=f'{res}_{k}'
        sc=v2.shift_scores({name:out[k].astype(float)},metric_fits)[name+'_mahal']
        out['radial_'+k]=basis(np.log1p(sc))
    for i,k in enumerate(vb1.BASELINES):
        require(np.all(stat[:,i]>=0),'Conventional score must be nonnegative')
        out['flex_'+k]=basis(np.log1p(stat[:,i]))
    require(all(np.isfinite(v).all() for v in out.values()),'Nonfinite features')
    return out

def designs():
    flex=('E',)+tuple('flex_'+k for k in vb1.BASELINES)
    d={'E':('E',),'E_trained':('E','trained'),'E_flex':flex,
       'E_flex_signed':flex+('trained',)}
    for k in RADIAL:
        d['E_flex_radial_'+k]=flex+('radial_'+k,)
    d['E_flex_signed_radial']=flex+('trained','radial_trained')
    return d

def layout(blocks):
    slices={};n=0
    for k,z in blocks.items():
        slices[k]=np.arange(n,n+z.shape[1]);n+=z.shape[1]
    return slices

def fit_models(X,Y,slices):
    # Standardize using TRAIN ONLY; intercept unpenalized by centering.
    # One common Gram matrix, separate submatrix fits for each design.
    X=np.asarray(X,dtype=np.float64,order='C')
    mu=X.mean(0);sd=X.std(0)
    sd[sd<1e-10]=1.
    X-=mu;X/=sd
    ym=Y.mean(0);yc=Y-ym
    gram=X.T@X/len(X);cross=X.T@yc/len(X)
    fits={}
    for name,keys in designs().items():
        i=np.concatenate([slices[k] for k in keys])
        g=gram[np.ix_(i,i)].copy()
        g.flat[::len(i)+1]+=RIDGE
        w=np.linalg.solve(g,cross[i])
        # Convert back to original units for fast validation.
        coef=w/sd[i,None]
        intercept=ym-mu[i]@coef
        require(np.isfinite(coef).all(),'Invalid ridge fit')
        fits[name]=(i,coef,intercept)
    return fits,ym

def matching_strata(reference,tt,xx,y0,past):
    # Isolate the archive-matching boundaries from the regression spline knots.
    activity_cuts=np.asarray(reference['activity_cuts'])
    past_activity_cuts=np.asarray(reference['past_activity_cuts'])
    scale=np.asarray(reference['prechange_scale'])
    prechange_cuts=np.asarray(reference['prechange_cuts'])
    st=((tt//(3600*va.SEC)%24)*36+
        np.searchsorted(activity_cuts,xx[:,2],side='right')*9+
        np.searchsorted(past_activity_cuts,past,side='right')*3+
        np.where(abs(xx[:,1])==0,0,np.where(abs(xx[:,1])<=.25,1,2)))
    return st*3+np.searchsorted(prechange_cuts,
        v2.prechange_strength(y0[:,v2.PRECHANGE_SLICE],scale),side='right')


def self_test():
    rng=np.random.default_rng(19);q=1;n=150
    old=rng.normal(size=(n,19,3));new=rng.normal(size=old.shape)
    h=rng.normal(size=(n,128));cache=rng.normal(size=(n,7,128));ss=np.abs(rng.normal(size=(n,6)))
    mf={f'1s_{k}':(np.zeros(128),np.ones(128),np.eye(128)) for k in RADIAL}
    b=make_blocks(old,new,h,cache,ss,q,mf,'1s');sl=layout(b);X=np.column_stack(list(b.values()))
    reverse=make_blocks(old,new,-h,-cache,ss,q,mf,'1s')
    for k in RADIAL:np.testing.assert_allclose(b['radial_'+k],reverse['radial_'+k])
    cuts=fill_bases(X,sl)
    test=np.column_stack(list(b.values()));fill_bases(test,sl,cuts)
    np.testing.assert_allclose(test,X)
    assert np.all(basis(np.array([0.,2.]),[1.,2.,3.])==np.array([[0.,0.,0.,0.],[2.,1.,0.,0.]]))
    Y=np.column_stack((h[:,0]+.1*rng.normal(size=n),np.ones(n)))
    fits,ym=fit_models(X.copy(),Y,sl)
    for name,(i,w,ic) in fits.items():
        z=X[:,i];z0=z-z.mean(0);sd=z0.std(0);sd[sd<1e-10]=1
        zz=z0/sd
        direct=np.linalg.solve(zz.T@zz/n+RIDGE*np.eye(len(i)),zz.T@(Y-Y.mean(0))/n)
        np.testing.assert_allclose(z@w+ic,zz@direct+Y.mean(0),atol=1e-9)
    x=np.zeros((80,9));x[:,0]=5000;x[:,2]=rng.integers(0,30,80)
    x[:,5]=.25;x[:,6]=rng.uniform(-1,1,80);x[:,7:9]=rng.integers(1,20,(80,2))
    j=np.arange(20,50);y=targets(x,j)
    t=np.arange(80)*v2.SEC;hh=[np.zeros((80,128))]*2
    _,_,y0,past=v2.parts(t,x,hh,j)
    np.testing.assert_allclose(y[:,:13],y0[:,:13])
    # Exercise the same matching-stratum helper used inside validation, then
    # apply frozen spline knots to multiple fresh validation batches.
    reference={'activity_cuts':[5,10,20],'past_activity_cuts':[5,20],
               'prechange_scale':np.ones(y0[:,v2.PRECHANGE_SLICE].shape[1]),
               'prechange_cuts':[.5,1.]}
    saved=json.dumps(cuts,sort_keys=True)
    for ii in (np.arange(0,30),np.arange(30,60)):
        st=matching_strata(reference,t[j],x[j],y0,past)
        assert st.shape==(len(j),)
        vb=make_blocks(old[ii],new[ii],h[ii],cache[ii],ss[ii],q,mf,'1s')
        vx=np.column_stack(list(vb.values()))
        fill_bases(vx,sl,cuts)
        np.testing.assert_allclose(vx,X[ii])
        for name,(ix,w,ic) in fits.items():
            np.testing.assert_allclose(vx[:,ix]@w+ic,X[ii][:,ix]@w+ic,atol=1e-10)
        assert json.dumps(cuts,sort_keys=True)==saved
    try:
        fill_bases(test,sl,np.array([5,10,20]))
    except ValueError as exc:
        assert 'spline knot dictionary' in str(exc)
    else:
        raise AssertionError('Matching boundaries accepted as spline knots')
    print('SELF-TEST PASS: radial symmetry, fixed spline basis, ridge equivalence, outcome alignment, matching-to-validation regression',flush=True)

def digest_for(man,day,folder,filename):
    suffix='/'+folder.name+'/'+filename
    a=[v for k,v in man['inputs'][day].items() if k.replace('\\','/').endswith(suffix)]
    require(len(a)==1,f'Missing unique provenance digest {day} {folder} {filename}')
    return a[0]

def run(a):
    require(not a.out.exists(),'Output already exists; choose a new --out')
    for k,path in [('plan',a.plan),('native',a.native_summary),('ablation',a.ablation_summary)]:
        require(va.sha(path)==va.EXPECTED[k],f'Unexpected {k} hash')
    require(va.sha(a.stat_summary)==EXPECTED_STAT,'Unexpected Phase V-B.1 summary hash')
    require(va.sha(a.prior_probe)==EXPECTED_PROBE,'Unexpected V-B.2 summary hash')
    prior_probe=va.jread(a.prior_probe)
    daily_path=a.prior_probe.parent/'incremental_probe_daily_metrics.csv'
    require(va.sha(daily_path)==EXPECTED_DAILY,'Unexpected V-B.2 daily metrics hash')
    with daily_path.open(newline='',encoding='utf-8-sig') as f:
        prior_daily={(r['resolution'],r['day'],r['probe'],r['outcome']):r
                     for r in csv.DictReader(f) if r['probe'] in ('E','E_trained','train_mean')}
    require(len(prior_daily)==2520,'Incomplete prior daily reference')
    old_hashes={k.replace('\\','/').rsplit('/',1)[-1]:v for k,v in
                prior_probe['cache_and_metric_hashes_recorded_this_run'].items()}
    require(len(old_hashes)==282,'Prior cache digest list incomplete')
    def checked_cache(f):
        h=va.sha(f)
        require(h==old_hashes.get(f.name),f'V-B.2 cache digest mismatch: {f}')
        return h
    plan=va.jread(a.plan);old=va.jread(a.native_summary)
    prior=va.jread(a.ablation_summary);man=prior['manifest'];stat=va.jread(a.stat_summary)
    one,quarter,tr,vl=v2.read_meta(a.one_dir,a.quarter_dir)
    train=[z[0] for z in tr];val=[z[0] for z in vl];reserved=set(plan['dates']['test'])
    require(train==plan['dates']['train']==man['train_dates']==old['train_dates']==stat['train_dates'] and
            val==plan['dates']['val']==man['validation_dates']==old['validation_dates']==stat['validation_dates'] and
            len(train)==120 and len(val)==len(reserved)==20 and not set(train+val)&reserved and
            not plan['test_scored'] and man['dim']==128 and not man['linear_only'] and man['seeds']==list(SEEDS),
            'Incorrect development scope')
    hashes={'one':va.sha(a.one_dir/'score_summary.json'),'quarter':va.sha(a.quarter_dir/'score_summary.json'),
            'transition_v2':va.sha(Path(v2.__file__)),'script':va.sha(Path(native.__file__))}
    require(hashes==man['source_hashes']==old['source_hashes'],'Score/analysis provenance mismatch')
    require(va.sha(Path(vb1.__file__))==stat['source_hashes']['analysis_script'] and
            va.sha(Path(va.__file__))==stat['source_hashes']['phase_va_script'] and
            va.sha(Path(tok.__file__))==man['code_hashes'][Path(tok.__file__).name],
            'Dependent source changed')
    require(va.jread(a.ablation_summary.parent/'manifest.json')==man,'Prior cache manifest mismatch')
    fits_stat={k:tuple(np.asarray(v[z],float) for z in ('mean','sd','invsqrt'))
               for k,v in stat['calibration'].items()}
    require(set(fits_stat)=={'change','innovation','increments'},'Wrong statistical fits')
    allowed=set(train+val)
    previous={r['day']:r for r in prior['validation']}
    old_by={r['day']:r for r in old['validation']}
    all_daily=[];records={};replay_count=0;counts={};basis_cuts={};probe_replay=0
    # All cache files are development-only; their bytes are recorded here but
    # earlier cache manifests did not contain independent cache-content hashes.
    # Reproduce prior validation event metrics using saved metrics as a further audit.
    for res,meta,folder,hi in [('1s',one,a.one_data,0),('250ms',quarter,a.quarter_data,1)]:
        require(man['model_info'][res]['training_seed']==2026 and
                man['model_info'][res]['checkpoint_sha256']==meta['checkpoint_sha256'],'Wrong model')
        schema,prov=native.load_source(folder,meta,tr+vl,1000 if res=='1s' else 250)
        for k in ('schema_sha256','token_schema_sha256','token_sha256'):
            require(prov[k]==old['source_datasets'][res][k],'Native source mismatch')
        q=1000//schema['step_ms']
        mf=a.ablation_summary.parent/f'metric_{res}.npz'
        require(mf.is_file(),f'Missing original ablation fit: {mf}')
        records[str(mf)]=checked_cache(mf)
        with np.load(mf,allow_pickle=False) as f:
            cache_fits={f'{res}_{k}':tuple(f[f'{res}_{k}_{v}'] for v in ('mu','sd','invsqrt')) for k in RADIAL}
        def read(spec):
            day,split,n=spec
            require(day in allowed and day not in reserved and split in ('train','val'),'Forbidden partition')
            for sf in (a.one_dir,a.quarter_dir):
                f=sf/f'scores_{day}.npz'
                require(va.sha(f)==va.source_digest_for(man,day,sf),f'Score digest mismatch {f}')
            f=folder/f'bars_{day}.npz'
            require(va.sha(f)==digest_for(man,day,folder,f.name),f'Bars digest mismatch {f}')
            t,x,h,_,_=v2.read_day(a.one_dir,a.quarter_dir,day,n);j=v2.indices(t)
            bars,ends=native.read_native(folder,schema,day,t,x)
            cf=a.ablation_summary.parent/'cache'/f'{res}_{day}.npz'
            require(cf.is_file(),f'Missing old ablation cache; recover it before this probe: {cf}')
            records[str(cf)]=checked_cache(cf)
            with np.load(cf,allow_pickle=False) as f:
                np.testing.assert_array_equal(f['t'],t[j]);z=f['delta']
            require(z.shape==(len(j),len(CACHED),128) and np.isfinite(z).all(),'Invalid prior delta cache')
            return t,x,h,j,bars,ends,z
        def blocks(x,h,j,bars,ends,z,ii):
            jj=j[ii]
            new=native.native_context(bars,ends[jj],schema)
            oldc=native.native_context(bars,ends[jj]-q,schema)
            latent=h[hi][jj+1].astype(float)-h[hi][jj]
            scores=vb1.baseline_scores(x,jj,fits_stat)
            ss=np.column_stack([scores[k] for k in vb1.BASELINES])
            return make_blocks(oldc,new,latent,z[ii],ss,q,cache_fits,res)
        xs=[];ys=[];sl=None;train_n=0
        for spec in tr:
            day=spec[0];t,x,h,j,bars,ends,z=read(spec);train_n+=len(j)
            # Date-uniform fixed random sample; no score/outcome-dependent sampling.
            rng=np.random.default_rng(2026+int(day.replace('-','')))
            ii=np.sort(rng.choice(len(j),min(TRAIN_PER_DAY,len(j)),replace=False))
            b=blocks(x,h,j,bars,ends,z,ii)
            this=layout(b)
            if sl is None:sl=this
            else:
                for k in sl:np.testing.assert_array_equal(sl[k],this[k])
            xs.append(np.column_stack(list(b.values())).astype(np.float32))
            ys.append(targets(x,j[ii]))
            print('FIT SAMPLE',res,day,len(ii),flush=True)
        require(train_n==old['train_eligible_n']==stat['train_eligible_n'],'Training eligible count mismatch')
        X=np.concatenate(xs);Y=np.concatenate(ys);del xs,ys
        spline_cuts=fill_bases(X,sl);basis_cuts[res]=spline_cuts
        fitted,ym=fit_models(X,Y,sl);nfit=len(X);del X,Y
        counts[res]={'train_eligible':train_n,'train_sample':nfit,'validation_eligible':0,
                     'feature_dimensions':{k:len(v) for k,v in sl.items()},
                     'design_dimensions':{k:len(v[0]) for k,v in fitted.items()}}
        for spec in vl:
            day=spec[0];t,x,h,j,bars,ends,z=read(spec);tt=t[j]
            counts[res]['validation_eligible']+=len(j)
            require(len(j)==previous[day]['eligible_n']==old_by[day]['eligible_n'],'Validation eligibility changed')
            # Verify old random/PCA/RP caches against previous retrospective result.
            _,_,y0,past=v2.parts(t,x,h,j);xx=x[j]
            st=matching_strata(old,tt,xx,y0,past)
            for k in RADIAL:
                delta=(h[hi][j+1].astype(float)-h[hi][j] if k=='trained'
                       else z[:,CACHED.index(k),:].astype(float))
                name=f'{res}_{k}';sc=v2.shift_scores({name:delta},cache_fits)[name+'_mahal']
                ix=native.ranked_events(tt,sc,old_by[day]['retrospective_budget'])
                actual={'n':len(ix),'outcome':dict(zip(v2.OUTCOMES,y0[ix].mean(0).tolist())),
                        'matched_refined':native.matched_events(y0,tt,ix,st)}
                ref=previous[day]['methods'][name+'_mahal']['events']['retrospective_equal_budget']
                va.equivalent({u:ref[u] for u in actual},actual,f'{res}/{day}/{k} cache replay')
                replay_count+=1
            sums={k:np.zeros((2,len(TARGETS))) for k in fitted}
            sums['train_mean']=np.zeros((2,len(TARGETS)))
            for lo in range(0,len(j),BATCH):
                ii=np.arange(lo,min(lo+BATCH,len(j)));y=targets(x,j[ii])
                b=blocks(x,h,j,bars,ends,z,ii);X=np.column_stack(list(b.values()))
                fill_bases(X,sl,spline_cuts)
                for k,(idx,w,ic) in fitted.items():
                    e=X[:,idx]@w+ic-y
                    sums[k][0]+=(e*e).sum(0);sums[k][1]+=np.abs(e).sum(0)
                e=ym-y;sums['train_mean'][0]+=(e*e).sum(0);sums['train_mean'][1]+=abs(e).sum(0)
            for k,v in sums.items():
                for ix,o in enumerate(TARGETS):
                    mse,mae=v[:,ix]/len(j);ref=sums['train_mean'][0,ix]/len(j)
                    row={'resolution':res,'day':day,'probe':k,'outcome':o,'n':len(j),
                         'mse':float(mse),'mae':float(mae),
                         'r2_vs_train_mean':float(1-mse/ref) if ref>0 else None}
                    if k in ('E','E_trained','train_mean'):
                        prev=prior_daily[res,day,k,o]
                        require(int(prev['n'])==row['n'],'Prior n mismatch')
                        for field in ('mse','mae','r2_vs_train_mean'):
                            np.testing.assert_allclose(row[field],float(prev[field]),rtol=1e-6,atol=1e-8,
                                err_msg=f'V-B.2 replay {res} {day} {k} {o} {field}')
                        probe_replay+=1
                    all_daily.append(row)
            print('VALIDATE',res,day,len(j),'cache replay PASS',flush=True)
    require(replay_count==320 and probe_replay==2520,'Incomplete cache/probe replay')
    require(all(v['validation_eligible']==573259 for v in counts.values()),'Validation coverage mismatch')
    groups=defaultdict(dict)
    for r in all_daily:groups[(r['resolution'],r['probe'],r['outcome'])][r['day']]=r
    agg=[];contrasts=[]
    for (res,k,o),g in sorted(groups.items()):
        vals=[g[d] for d in val]
        r2=[r['r2_vs_train_mean'] for r in vals if r['r2_vs_train_mean'] is not None]
        agg.append({'resolution':res,'probe':k,'outcome':o,'days':len(vals),'n':sum(r['n'] for r in vals),
                    'mean_date_mse':float(np.mean([r['mse'] for r in vals])),
                    'mean_date_mae':float(np.mean([r['mae'] for r in vals])),
                    'mean_date_r2_vs_train_mean':float(np.mean(r2)) if r2 else None})
    for res in RES:
        for o in TARGETS:
            # Positive difference means the augmented/learned probe has lower MSE.
            pairs=[('E_trained','E'),('E_flex','E'),
                   ('E_flex_signed','E_flex'),('E_flex_signed_radial','E_flex_signed'),
                   ('E_flex_signed_radial','E_flex'),('E_flex_radial_trained','E_flex')]
            pairs += [('E_flex_radial_'+k,'E_flex') for k in CACHED]
            pairs += [('E_flex_radial_trained','E_flex_radial_'+k) for k in CACHED]
            for k,ref in pairs:
                z=np.array([groups[res,ref,o][d]['mse']-groups[res,k,o][d]['mse'] for d in val])
                denom=np.array([groups[res,ref,o][d]['mse'] for d in val])
                contrasts.append({'resolution':res,'outcome':o,'probe':k,'reference':ref,
                                  'mean_date_mse_reduction':float(z.mean()),'positive_days':int((z>0).sum()),
                                  'relative_mean_mse_reduction':float(z.mean()/denom.mean()) if denom.mean()>0 else None,
                                  'date_bootstrap95':boot(z),'day_differences':dict(zip(val,z.tolist()))})
            for family,ks in [('random_transformer',[f'E_flex_radial_random_transformer_{s}' for s in SEEDS]),
                              ('random_projection',[f'E_flex_radial_rp_{s}' for s in SEEDS])]:
                denom=np.array([np.mean([groups[res,k,o][d]['mse'] for k in ks]) for d in val])
                z=denom-np.array([groups[res,'E_flex_radial_trained',o][d]['mse'] for d in val])
                contrasts.append({'resolution':res,'outcome':o,'probe':'E_flex_radial_trained','reference':family+'_radial_mean_loss',
                                  'mean_date_mse_reduction':float(z.mean()),'positive_days':int((z>0).sum()),
                                  'relative_mean_mse_reduction':float(z.mean()/denom.mean()) if denom.mean()>0 else None,
                                  'date_bootstrap95':boot(z),'day_differences':dict(zip(val,z.tolist()))})
    a.out.mkdir(parents=True,exist_ok=False)
    va.write_csv(a.out/'magnitude_probe_daily_metrics.csv',all_daily)
    va.write_csv(a.out/'magnitude_probe_metrics.csv',agg)
    va.write_csv(a.out/'magnitude_probe_contrasts.csv',[{k:v for k,v in r.items() if k!='day_differences'} for r in contrasts])
    va.jwrite(a.out/'magnitude_probe_summary.json',{
        'version':'magnitude-probes-v1.1','scope':'development only; no reserved bars/tokens/outcomes read or neural inference/training',
        'train_dates':train,'validation_dates':val,'reserved_dates_metadata_only':sorted(reserved),
        'counts':counts,'ridge':RIDGE,'train_sample_per_day':TRAIN_PER_DAY,'targets':list(TARGETS),
        'designs':{k:list(v) for k,v in designs().items()},'cache_replay_checks':replay_count,
        'prior_probe_replay_checks':probe_replay,'spline_quantiles':list(QUANTILES),'spline_cuts_log_score':basis_cuts,
        'source_hashes':{**hashes,**va.EXPECTED,'stat_summary':va.sha(a.stat_summary),
                         'script_probe':va.sha(Path(__file__)),'vb1':va.sha(Path(vb1.__file__)),
                         'prior_probe':va.sha(a.prior_probe),'prior_daily':va.sha(daily_path)},
        'cache_and_metric_hashes_recorded_this_run':records,
        'interpretation':['E and signed trained probe replay V-B.2; no raw history refit in this focused experiment.',
                          'Radial score is original train-fitted regularized Mahalanobis RMS of adjacent latent or control deltas.',
                          'Four-term basis: log1p(score) and positive-part hinges at training-sample 90%, 99%, 99.5% quantiles.',
                          'E_flex adds identical basis construction for all six conventional scores already present in E.',
                          'Fixed ridge, fixed train sample, all eligible validation seconds, no validation tuning.',
                          'Scores and spline columns are causal; future labels are used only for regression fitting/evaluation.',
                          'Rare events can be diluted in global MSE; this is not a tail-conditioned or distributional forecast.',
                          'No causal or trading claim; no reserved test data read.'],
        'mean_date_metrics':agg,'paired_date_contrasts':contrasts})
    print('COMPLETE',a.out,flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',type=Path,default=ROOT/'outputs/shockfm_canonical01/canonical01_plan.json')
    p.add_argument('--native-summary',type=Path,default=ROOT/'outputs/shockfm_native_events_canonical01/native_event_summary.json')
    p.add_argument('--ablation-summary',type=Path,default=ROOT/'outputs/shockfm_representation_ablation_canonical01/representation_ablation_summary.json')
    p.add_argument('--stat-summary',type=Path,default=ROOT/'outputs/shockfm_statistical_baselines_canonical01_v1/statistical_baselines_summary.json')
    p.add_argument('--one-dir',type=Path,default=ROOT/'outputs/shockfm_training_v2/canonical01_1s_e30_s2026/dense_scores_best')
    p.add_argument('--quarter-dir',type=Path,default=ROOT/'outputs/shockfm_training_v2/canonical01_250ms_e30_s2026/dense_scores_best_1s_aligned')
    p.add_argument('--one-data',type=Path,default=ROOT/'data/processed/shockfm_dataset_v2/canonical01_1s')
    p.add_argument('--quarter-data',type=Path,default=ROOT/'data/processed/shockfm_dataset_v2/canonical01')
    p.add_argument('--prior-probe',type=Path,default=ROOT/'outputs/shockfm_incremental_probes_canonical01_v1/incremental_probe_summary.json')
    p.add_argument('--out',type=Path,default=ROOT/'outputs/shockfm_magnitude_probes_canonical01_v1_1')
    p.add_argument('--self-test',action='store_true')
    a=p.parse_args()
    with threadpool_limits(limits=4):
        self_test()
        if not a.self_test:run(a)

if __name__=='__main__':main()
