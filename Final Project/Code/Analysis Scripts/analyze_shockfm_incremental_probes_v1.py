"""ShockFM V-B.2: fixed linear incremental-information probes, DEVELOPMENT ONLY.

Uses saved Canonical01 scores and existing representation-ablation delta caches.
No neural training/inference, raw tick replay, v9 archive, or reserved test reads.
Fits ridge probes on fixed uniform train-date samples and evaluates all eligible
validation seconds. Compact causal summaries are NOT the full historical v9
feature system. All results are private exploratory development measurements.
"""
from __future__ import annotations
import argparse, hashlib, json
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

def make_blocks(old,new,trained,cache,stat,q):
    E=summaries(old,new,q,stat)
    out={'E':E,'raw':np.column_stack((old.reshape(len(E),-1),new.reshape(len(E),-1))),
         'trained':trained}
    for i,k in enumerate(CACHED):out[k]=cache[:,i,:]
    require(all(np.isfinite(v).all() for v in out.values()),'Nonfinite features')
    return out

def designs():
    d={'E':('E',),'trained_only':('trained',),'E_trained':('E','trained'),
       'E_raw':('E','raw'),'E_raw_trained':('E','raw','trained')}
    for k in CACHED:d['E_'+k]=('E',k)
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

def self_test():
    rng=np.random.default_rng(19);q=1;n=150
    old=rng.normal(size=(n,19,3));new=rng.normal(size=old.shape)
    h=rng.normal(size=(n,128));cache=rng.normal(size=(n,7,128));ss=rng.normal(size=(n,6))
    b=make_blocks(old,new,h,cache,ss,q);sl=layout(b);X=np.column_stack(list(b.values()))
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
    np.testing.assert_allclose(y[:,:13],v2.parts(t,x,hh,j)[2][:,:13])
    print('SELF-TEST PASS: direct ridge equivalence, constant target, original outcome alignment',flush=True)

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
    all_daily=[];records={};replay_count=0;counts={}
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
        records[str(mf)]=va.sha(mf)
        with np.load(mf,allow_pickle=False) as f:
            cache_fits={f'{res}_{k}':tuple(f[f'{res}_{k}_{v}'] for v in ('mu','sd','invsqrt')) for k in CACHED}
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
            records[str(cf)]=va.sha(cf)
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
            return make_blocks(oldc,new,latent,z[ii],ss,q)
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
            cuts=np.asarray(old['activity_cuts']);pcuts=np.asarray(old['past_activity_cuts'])
            scale=np.asarray(old['prechange_scale']);precuts=np.asarray(old['prechange_cuts'])
            st=((tt//(3600*va.SEC)%24)*36+np.searchsorted(cuts,xx[:,2],side='right')*9+
                np.searchsorted(pcuts,past,side='right')*3+
                np.where(abs(xx[:,1])==0,0,np.where(abs(xx[:,1])<=.25,1,2)))
            st=st*3+np.searchsorted(precuts,v2.prechange_strength(y0[:,v2.PRECHANGE_SLICE],scale),side='right')
            for i,k in enumerate(CACHED):
                name=f'{res}_{k}';sc=v2.shift_scores({name:z[:,i,:].astype(float)},cache_fits)[name+'_mahal']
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
                for k,(idx,w,ic) in fitted.items():
                    e=X[:,idx]@w+ic-y
                    sums[k][0]+=(e*e).sum(0);sums[k][1]+=np.abs(e).sum(0)
                e=ym-y;sums['train_mean'][0]+=(e*e).sum(0);sums['train_mean'][1]+=abs(e).sum(0)
            for k,v in sums.items():
                for ix,o in enumerate(TARGETS):
                    mse,mae=v[:,ix]/len(j);ref=sums['train_mean'][0,ix]/len(j)
                    all_daily.append({'resolution':res,'day':day,'probe':k,'outcome':o,'n':len(j),
                                      'mse':float(mse),'mae':float(mae),
                                      'r2_vs_train_mean':float(1-mse/ref) if ref>0 else None})
            print('VALIDATE',res,day,len(j),'cache replay PASS',flush=True)
    require(replay_count==280,'Incomplete cache replay')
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
            pairs=[('E_trained','E'),('E_raw_trained','E_raw'),('E_trained','E_raw')]
            pairs += [('E_trained','E_'+k) for k in CACHED]
            for k,ref in pairs:
                z=np.array([groups[res,ref,o][d]['mse']-groups[res,k,o][d]['mse'] for d in val])
                denom=np.array([groups[res,ref,o][d]['mse'] for d in val])
                contrasts.append({'resolution':res,'outcome':o,'probe':k,'reference':ref,
                                  'mean_date_mse_reduction':float(z.mean()),'positive_days':int((z>0).sum()),
                                  'relative_mean_mse_reduction':float(z.mean()/denom.mean()) if denom.mean()>0 else None,
                                  'date_bootstrap95':boot(z),'day_differences':dict(zip(val,z.tolist()))})
            for family,ks in [('random_transformer',[f'E_random_transformer_{s}' for s in SEEDS]),
                              ('random_projection',[f'E_rp_{s}' for s in SEEDS])]:
                denom=np.array([np.mean([groups[res,k,o][d]['mse'] for k in ks]) for d in val])
                z=denom-np.array([groups[res,'E_trained',o][d]['mse'] for d in val])
                contrasts.append({'resolution':res,'outcome':o,'probe':'E_trained','reference':family+'_mean_loss',
                                  'mean_date_mse_reduction':float(z.mean()),'positive_days':int((z>0).sum()),
                                  'relative_mean_mse_reduction':float(z.mean()/denom.mean()) if denom.mean()>0 else None,
                                  'date_bootstrap95':boot(z),'day_differences':dict(zip(val,z.tolist()))})
    a.out.mkdir(parents=True,exist_ok=False)
    va.write_csv(a.out/'incremental_probe_daily_metrics.csv',all_daily)
    va.write_csv(a.out/'incremental_probe_metrics.csv',agg)
    va.write_csv(a.out/'incremental_probe_contrasts.csv',[{k:v for k,v in r.items() if k!='day_differences'} for r in contrasts])
    va.jwrite(a.out/'incremental_probe_summary.json',{
        'version':'incremental-probes-v1','scope':'development only; no reserved bars/tokens/outcomes read or neural inference/training',
        'train_dates':train,'validation_dates':val,'reserved_dates_metadata_only':sorted(reserved),
        'counts':counts,'ridge':RIDGE,'train_sample_per_day':TRAIN_PER_DAY,'targets':list(TARGETS),
        'designs':{k:list(v) for k,v in designs().items()},'cache_replay_checks':replay_count,
        'source_hashes':{**hashes,**va.EXPECTED,'stat_summary':va.sha(a.stat_summary),
                         'script_probe':va.sha(Path(__file__)),'vb1':va.sha(Path(vb1.__file__))},
        'cache_and_metric_hashes_recorded_this_run':records,
        'interpretation':['E is compact causal summary of both native contexts plus six prior statistical scores, not all historical engineered features.',
                          'Raw comparator concatenates exact transformed continuous old and new 19-second contexts; these overlap in time. It does not contain fitted discrete tokens explicitly.',
                          'Trained and untrained controls are deltas, not hidden levels. Family reference is mean of individual seed losses, not ensemble predictions.',
                          'Fixed ridge and fixed uniform train sample; no validation tuning. All eligible validation seconds evaluated; serial dependence, overlapping windows and repeated dates limit inference.',
                          'Predicting an absolute change relative to known history is distinct from predicting strictly future level/change. Report all future levels and post-to-late targets.',
                          'A gain is evidence of predictive accessibility for these probe designs, not newly created information, causal discovery, or profit.',
                          'Prior cache manifest did not bind content hashes; current bytes recorded and previous validation alert metrics reproduced. Training cache cannot be independently regenerated without inference.'],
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
    p.add_argument('--out',type=Path,default=ROOT/'outputs/shockfm_incremental_probes_canonical01_v1')
    p.add_argument('--self-test',action='store_true')
    a=p.parse_args()
    with threadpool_limits(limits=4):
        self_test()
        if not a.self_test:run(a)

if __name__=='__main__':main()
