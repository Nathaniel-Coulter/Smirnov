"""ShockFM Phase V-C.1: read-only development provenance preflight.

Does not train, run neural inference, compute test outcomes, freeze fitted
parameters or authorize test access. Standard library only. All test-day
paths are metadata-only. Do not run the old holdout evaluator.
"""
from __future__ import annotations
import argparse
import datetime as dt
import hashlib
import json
import math
import os
import platform
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXPECTED = {'outputs/shockfm_canonical01/canonical01_plan.json': 'a5e36777bb9df05b2014308e762e1fe27b4fe5b3fd22600cf474683fa2aac25a', 'outputs/shockfm_canonical01/prepared_manifest.json': '442502858d360bbb9db748120e3fcc7187be1e384888466f258c5e2af6fa33cc', 'outputs/shockfm_native_events_canonical01/native_event_summary.json': '48110079a5ba03fd6663a311cd3a9c03f50dea3817154bf9d84f146780aaf5b5', 'outputs/shockfm_representation_ablation_canonical01/representation_ablation_summary.json': 'd94b44c10f59d5e2a5f71f415b343d8f92fba2d4f8131c14b394256ed6bdb205', 'outputs/shockfm_representation_ablation_canonical02_width256/representation_ablation_summary.json': 'beed22c96887c846701384c86ed2ac563806f7d354abae1326cc14f48e006e6d', 'outputs/shockfm_seed_robustness_canonical01/seed_robustness_summary.json': 'db761c60b72565e3f955686ca49014b87374096d2fca9bfb96ce35cf6a9949b7', 'outputs/shockfm_engineered_comparison_canonical01_v1_1/engineered_comparison_summary.json': '2d1a442e40f9d0454532207f899fd95e2a0e02768fb8fa9d4cd93b2572638339', 'outputs/shockfm_statistical_baselines_canonical01_v1/statistical_baselines_summary.json': '2b380109a306f3111083a71bfef734e3a082444885bb2add3b7bca37b5dd6747', 'outputs/shockfm_incremental_probes_canonical01_v1/incremental_probe_summary.json': '0ec4dce2c4682e7203740b79b4006f35dc5a71350f3ece26530b96b4468c79d9', 'outputs/shockfm_magnitude_probes_canonical01_v1_1/magnitude_probe_summary.json': 'f8f899d3651b61158eca43f99729bf78b3fa13a775825d534466ddd3071cd8a6', 'outputs/shockfm_training_v2/canonical01_1s_e30_s2026/dense_scores_best/score_summary.json': '142794af11f612593a291b6a73fb26d66ee03ca852efa2cc4405736bde5d954c', 'outputs/shockfm_training_v2/canonical01_1s_e30_s2026/run_config.json': 'df6482a1e7bd92d1af16caac76384253fe94b664daf01359101d30f2492e4387', 'outputs/shockfm_training_v2/canonical01_1s_e30_s2026/training_log.jsonl': '22fe7302be5d382ee696bd0cb8dc38b80a90d5efabb58dc54ad3ad42e7865886', 'outputs/shockfm_training_v2/canonical01_250ms_e30_s2026/dense_scores_best_1s_aligned/score_summary.json': '25b6525246bcd35531ce147013386988ebdee978fd55a30b2b8bb46e609ac953', 'outputs/shockfm_training_v2/canonical01_250ms_e30_s2026/run_config.json': 'b85e801608f592a5051596038039b4becf09b2e8a421b971372f393264c2480f', 'outputs/shockfm_training_v2/canonical01_250ms_e30_s2026/training_log.jsonl': '791ebc7cea8263f487abd648ffae3cb55b5330528e88d999975606ee53b0c5a3', 'outputs/shockfm_engineered_comparison_canonical01_v1_1/engineered_comparison_metrics.csv': 'f4d42a05d125703277577f86cc5f1ce97e59189b0a1c4c4a2b0cf802618c3b69', 'outputs/shockfm_engineered_comparison_canonical01_v1_1/engineered_comparison_daily_metrics.csv': '27eed6cc49f52d7462d5fe710fb128d1189ba78c2e508b53d35bcb9832ded179', 'outputs/shockfm_engineered_comparison_canonical01_v1_1/engineered_comparison_overlap.csv': '850beed2936875a3e993f79cb62e4629cf46819b3c3571a343688b8420282b3b', 'outputs/shockfm_engineered_comparison_canonical01_v1_1/engineered_comparison_coverage.csv': 'd5731d1262ddb584cc2a9fbb0441e94a0e6eabdf5cac21ac0839be9140b08b1f', 'outputs/shockfm_engineered_comparison_canonical01_v1_1/engineered_comparison_mean_profiles.csv': 'b65546a799319555a403f61050d57964e16dca205cc475cea35654c0f727fd47', 'outputs/shockfm_statistical_baselines_canonical01_v1/statistical_baselines_metrics.csv': '97eb673c66a1c5e78edd6a532e4c98103b5a2b0bc4e837e3173f1bd29149c5f7', 'outputs/shockfm_statistical_baselines_canonical01_v1/statistical_baselines_daily_metrics.csv': '1d2e89bf1e4c8f50bc0f9a0d3fda8048548949443578a20ecff625d0bdaf8313', 'outputs/shockfm_statistical_baselines_canonical01_v1/statistical_baselines_overlap.csv': '0d7a1aae8d8f7384b5ec73b3db20ea272b116fb469e4ec9a2023e1127f3f9b3d', 'outputs/shockfm_statistical_baselines_canonical01_v1/statistical_baselines_mean_profiles.csv': '9a14a7c02cdb0bb68e6cf756e0cfbf9c1c2816f058bd3e5a98ac35d2db56db07', 'outputs/shockfm_statistical_baselines_canonical01_v1/statistical_baselines_daily_profiles.csv': 'c67fbaa3d293a8521a109df38d5a53ac637a54c6402817e7b28be47e7b1ead05', 'outputs/shockfm_incremental_probes_canonical01_v1/incremental_probe_metrics.csv': '521b84e0f52a7a15cd8950bf7034f5b2fc85fb85ffb1c7e51bfbe4bb2942f2e3', 'outputs/shockfm_incremental_probes_canonical01_v1/incremental_probe_daily_metrics.csv': '859b0b67eab65e17aef2f4b4e4da470bc97e26b43d8701fc5c126428f973cdb2', 'outputs/shockfm_incremental_probes_canonical01_v1/incremental_probe_contrasts.csv': 'c2ed6704d513d4703043d8535018ebd006f1f8e421cc90e10114be90e858f09d', 'outputs/shockfm_magnitude_probes_canonical01_v1_1/magnitude_probe_metrics.csv': 'a8e7234ff0760c07bb7b2c0296f2cfacdeaa94d2bd989ef8d46c4bdeb1768d76', 'outputs/shockfm_magnitude_probes_canonical01_v1_1/magnitude_probe_daily_metrics.csv': 'f41bfbc65c49080ba6a1070fb9bcc23e0d964270d80ae37594964520668179b6', 'outputs/shockfm_magnitude_probes_canonical01_v1_1/magnitude_probe_contrasts.csv': 'c3e573deef513e1e9628df63dd17bed3ebfaf2644b3ed32254806c65f66cae48'}
DATES = {'train': ['2024-04-01', '2024-04-02', '2024-04-03', '2024-04-04', '2024-04-05', '2024-04-08', '2024-04-09', '2024-04-10', '2024-04-11', '2024-04-12', '2024-04-15', '2024-04-16', '2024-04-17', '2024-04-18', '2024-04-19', '2024-04-22', '2024-04-23', '2024-04-24', '2024-04-25', '2024-04-26', '2024-04-29', '2024-04-30', '2024-05-01', '2024-05-02', '2024-05-03', '2024-05-06', '2024-05-07', '2024-05-08', '2024-05-09', '2024-05-10', '2024-05-13', '2024-05-14', '2024-05-15', '2024-05-16', '2024-05-17', '2024-05-20', '2024-05-21', '2024-05-22', '2024-05-23', '2024-05-24', '2024-05-27', '2024-05-28', '2024-05-29', '2024-05-30', '2024-05-31', '2024-06-03', '2024-06-04', '2024-06-05', '2024-06-06', '2024-06-07', '2024-06-10', '2024-06-11', '2024-06-12', '2024-06-13', '2024-06-14', '2024-06-17', '2024-06-18', '2024-06-19', '2024-06-20', '2024-06-21', '2024-06-24', '2024-06-25', '2024-06-26', '2024-06-27', '2024-06-28', '2024-07-01', '2024-07-02', '2024-07-03', '2024-07-04', '2024-07-05', '2024-07-08', '2024-07-09', '2024-07-10', '2024-07-11', '2024-07-12', '2024-07-15', '2024-07-16', '2024-07-17', '2024-07-18', '2024-07-19', '2024-07-22', '2024-07-23', '2024-07-24', '2024-07-25', '2024-07-26', '2024-07-29', '2024-07-30', '2024-07-31', '2024-08-01', '2024-08-02', '2024-08-05', '2024-08-06', '2024-08-07', '2024-08-08', '2024-08-09', '2024-08-12', '2024-08-13', '2024-08-14', '2024-08-15', '2024-08-16', '2024-08-19', '2024-08-20', '2024-08-21', '2024-08-22', '2024-08-23', '2024-08-26', '2024-08-27', '2024-08-28', '2024-08-29', '2024-08-30', '2024-09-03', '2024-09-04', '2024-09-05', '2024-09-06', '2024-09-09', '2024-09-10', '2024-09-11', '2024-09-12', '2024-09-13', '2024-09-16'], 'val': ['2024-09-17', '2024-09-18', '2024-09-19', '2024-09-20', '2024-09-23', '2024-09-24', '2024-09-25', '2024-09-26', '2024-09-27', '2024-09-30', '2024-10-01', '2024-10-02', '2024-10-03', '2024-10-04', '2024-10-07', '2024-10-08', '2024-10-09', '2024-10-10', '2024-10-11', '2024-10-14'], 'test': ['2024-10-15', '2024-10-16', '2024-10-17', '2024-10-18', '2024-10-21', '2024-10-22', '2024-10-23', '2024-10-24', '2024-10-25', '2024-10-28', '2024-10-29', '2024-10-30', '2024-10-31', '2024-11-01', '2024-11-04', '2024-11-05', '2024-11-06', '2024-11-07', '2024-11-08', '2024-11-11']}

PLAN = 'outputs/shockfm_canonical01/canonical01_plan.json'
PREP = 'outputs/shockfm_canonical01/prepared_manifest.json'
NATIVE = 'outputs/shockfm_native_events_canonical01/native_event_summary.json'
ABL = 'outputs/shockfm_representation_ablation_canonical01/representation_ablation_summary.json'
ENG = 'outputs/shockfm_engineered_comparison_canonical01_v1_1/engineered_comparison_summary.json'
STAT = 'outputs/shockfm_statistical_baselines_canonical01_v1/statistical_baselines_summary.json'
PROBE = 'outputs/shockfm_incremental_probes_canonical01_v1/incremental_probe_summary.json'
MAG = 'outputs/shockfm_magnitude_probes_canonical01_v1_1/magnitude_probe_summary.json'
ABDIR = 'outputs/shockfm_representation_ablation_canonical01'
DEV = set(DATES['train'] + DATES['val'])
TEST = set(DATES['test'])
ALL = DEV | TEST
DATE_RE = re.compile(r'\d{4}-\d{2}-\d{2}')
HEX_RE = re.compile(r'[0-9a-f]{64}')

def require(ok, msg):
    if not ok:
        raise ValueError(msg)

def relative(s):
    """Normalize only a recorded path below futures_research, not arbitrary paths."""
    s = str(s).replace('\\','/')
    if '/futures_research/' in s:
        s = s.split('/futures_research/',1)[1]
    elif s.startswith('futures_research/'):
        s = s[len('futures_research/'):]
    q = Path(s)
    require(not q.is_absolute() and ':' not in s and '..' not in q.parts,
            f'Unsafe path: {s}')
    return q.as_posix()

def resolved(root, rel):
    q = (root / relative(rel)).resolve()
    require(q.is_relative_to(root.resolve()), f'Outside project: {q}')
    return q

def content_path(root, rel):
    rel = relative(rel)
    q = resolved(root, rel)
    # Mixed-split arrays are deliberately prohibited. Only JSON metadata
    # in dataset folders is permitted outside explicitly dated dev bars.
    for name in ('tokens.npy','active_mask.npy','shockfm_sequences.npy',
                 'shockfm_meta.parquet'):
        require(q.name != name, f'Mixed-split input prohibited: {rel}')
    require(not any(d in rel or d in q.as_posix() for d in TEST),
            f'Reserved date content prohibited: {rel}')
    require(q.suffix.lower() in ('.json','.jsonl','.csv','.py','.npz','.pt'),
            f'Unexpected content type: {rel}')
    if q.suffix == '.npz' and DATE_RE.search(q.name):
        require(DATE_RE.search(q.name).group() in DEV, f'Not a dev NPZ: {rel}')
    return q

def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024), b''):
            h.update(b)
    return h.hexdigest()

def jread(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))

def json_write(p, obj):
    tmp = p.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n', encoding='utf-8')
    os.replace(tmp,p)

def score_dir(res):
    leaf = 'dense_scores_best' if res=='1s' else 'dense_scores_best_1s_aligned'
    return f'outputs/shockfm_training_v2/canonical01_{res}_e30_s2026/{leaf}'

def dataset_dir(res):
    return 'data/processed/shockfm_dataset_v2/canonical01'+('_1s' if res=='1s' else '')

class Audit:
    def __init__(self,root):
        self.root=root.resolve()
        self.checks=[]
        self.hashes={}
        self.errors=[]
        self.warnings=[]
        self.raw_metadata=[]
        self.reserved_metadata=[]
        self.extra_fits={}
    def check(self,name,fn):
        try:
            value=fn()
            self.checks.append({'check':name,'status':'PASS','detail':value})
            return value
        except Exception as e:
            msg=f'{name}: {type(e).__name__}: {e}'
            self.errors.append(msg)
            self.checks.append({'check':name,'status':'FAIL','detail':msg})
            print('FAIL',msg,flush=True)
            return None
    def hash(self,rel,expected=None):
        rel=relative(rel)
        q=content_path(self.root,rel)
        if expected is not None:
            require(HEX_RE.fullmatch(expected) is not None,'Invalid expected SHA256')
        if rel not in self.hashes:
            before=q.stat()
            h=sha(q)
            after=q.stat()
            require((before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns),
                    f'File changed during hashing: {rel}')
            self.hashes[rel]={'sha256':h,'bytes':before.st_size,
                              'mtime_ns':before.st_mtime_ns,'verified_expected':None}
        h=self.hashes[rel]['sha256']
        if expected is not None:
            require(h==expected,f'{rel}: SHA256 differs: expected {expected}, got {h}')
            self.hashes[rel]['verified_expected']=expected
        return h
    def read(self,rel):
        # JSON reads require a successful preceding byte-hash audit.
        rel=relative(rel)
        require(rel in self.hashes,'Unverified JSON read')
        return jread(content_path(self.root,rel))

def verify_split_metadata(plan,prep,native,abl,eng,stat,probe,mag):
    require(plan['dates']==DATES,'Date calendar changed')
    require(len(ALL)==160 and len(DEV)==140 and not DEV&TEST,'Invalid frozen calendar')
    require(plan['test_scored'] is False and prep['test_scored'] is False,'Unexpected test state')
    require(prep['plan_sha256']==EXPECTED[PLAN],'Prepared manifest ancestry mismatch')
    for name,s in [('native',native),('ablation',abl['manifest']),('engineered',eng),
                   ('statistical',stat),('incremental',probe),('magnitude',mag)]:
        require(s['train_dates']==DATES['train'] and s['validation_dates']==DATES['val'],
                f'{name} date scope mismatch')
        if 'reserved_dates_metadata_only' in s:
            require(s['reserved_dates_metadata_only']==DATES['test'],f'{name} reserved dates mismatch')
    require(abl['manifest']['dim']==128 and not abl['manifest']['linear_only'],'Wrong ablation')
    require(abl['manifest']['seeds']==[2026,17,29],'Wrong random seeds')
    require(native['train_eligible_n']==3392828,'Training count mismatch')
    require(eng['version']=='engineered-comparison-v1.1' and eng['prior_replay_checks']==160,
            'Wrong engineered revision')
    require(mag['version']=='magnitude-probes-v1.1' and mag['cache_replay_checks']==320
            and mag['prior_probe_replay_checks']==2520,'Wrong magnitude revision')
    require(probe['cache_replay_checks']==280 and stat['prior_replay_checks']==160,'Wrong replay checks')
    for res in ('1s','250ms'):
        require(mag['counts'][res]['validation_eligible']==573259 and
                mag['counts'][res]['train_sample']==61440,'Probe population changed')
        require(prep['datasets'][res]['splits']=={'train':[0,339868],'val':[339868,397285],
                                                 'test':[397285,454725]},'Prepared split offsets changed')
    return '120 train / 20 validation / 20 reserved; metadata only for reserved'

def run(root,out):
    A=Audit(root)
    require(not out.exists(),f'Output already exists: {out}. Use --out with a new directory.')
    require(out.resolve().is_relative_to(root.resolve()),'Output must be inside project')
    out.mkdir(parents=True,exist_ok=False)
    print('PHASE V-C.1 | NO TEST CONTENT | read-only audit',flush=True)
    for rel,h in EXPECTED.items():
        A.check('historical artifact '+rel,lambda rel=rel,h=h:A.hash(rel,h))
    critical=(PLAN,PREP,NATIVE,ABL,ENG,STAT,PROBE,MAG)
    if all(A.hashes.get(k,{}).get('verified_expected')==EXPECTED[k] for k in critical):
        plan,prep,native,abl,eng,stat,probe,mag=[A.read(k) for k in critical]
        m=abl['manifest']
        A.check('canonical metadata and scope',lambda:verify_split_metadata(plan,prep,native,abl,eng,stat,probe,mag))
        # The plan is already pinned by its uploaded hash. Check exact code
        # referenced by it and every later development manifest.
        code={}
        for path,h in plan['script_hashes'].items():
            code[relative(path)]=h
        for name,h in m['code_hashes'].items():code['src/'+name]=h
        code['src/analyze_shockfm_representation_ablation_v1.py']=m['ablation_script_sha256']
        code['src/analyze_shockfm_native_events_v1.py']=m['source_hashes']['script']
        code['src/analyze_shockfm_transitions_v2.py']=m['source_hashes']['transition_v2']
        code['src/analyze_shockfm_engineered_comparison_v1_1.py']=eng['source_hashes']['script']
        code['src/analyze_shockfm_statistical_baselines_v1.py']=stat['source_hashes']['analysis_script']
        code['src/analyze_shockfm_incremental_probes_v1.py']=probe['source_hashes']['script_probe']
        code['src/analyze_shockfm_magnitude_probes_v1_1.py']=mag['source_hashes']['script_probe']
        for rel,h in sorted(code.items()):
            A.check('source '+rel,lambda rel=rel,h=h:A.hash(rel,h))
        for path,h in prep['file_hashes'].items():
            rel=relative(path)
            if rel.endswith('.json'):
                A.check('prepared metadata '+rel,lambda rel=rel,h=h:A.hash(rel,h))
            else:
                A.warnings.append('Mixed-split data content deliberately not rehashed: '+rel)
        A.check('ablation standalone manifest',lambda: (A.hash(ABDIR+'/manifest.json'),
            require(A.read(ABDIR+'/manifest.json')==m,'Standalone manifest differs from summary'))[0])
        for res in ('1s','250ms'):
            sd=score_dir(res); dd=dataset_dir(res); model=m['model_info'][res]
            cp=sd.rsplit('/',1)[0]+'/shockfm_best.pt'
            A.check('checkpoint '+res,lambda cp=cp,model=model:A.hash(cp,model['checkpoint_sha256']))
            def model_metadata(res=res,sd=sd,dd=dd,model=model):
                meta=A.read(sd+'/score_summary.json')
                cfg=A.read(sd.rsplit('/',1)[0]+'/run_config.json')
                schema=A.read(dd+'/shockfm_schema.json')
                tok=A.read(dd+f'/tokens_{res}_v2/token_schema.json')
                require(meta['test_scored'] is False,'Score metadata test flag')
                require([(x['day'],x['split']) for x in meta['per_day']]==[(d,s) for s in ('train','val') for d in DATES[s]],'Dense score scope mismatch')
                require([(x['day'],x['split']) for x in schema['per_day']]==[(d,s) for s in ('train','val','test') for d in DATES[s]],'Dataset date metadata mismatch')
                require(cfg['config']==model['config'] and cfg['args']['seed']==model['training_seed']==2026,'Model config mismatch')
                require((cfg['config']['d_model'],cfg['config']['n_layers'],cfg['config']['n_heads'],cfg['config']['d_ff'])==(128,3,4,512),'Architecture mismatch')
                require(meta['checkpoint_sha256']==model['checkpoint_sha256'],'Checkpoint metadata mismatch')
                require(cfg['token_schema']==tok and meta['token_sha256']==tok['token_sha256'],'Token metadata mismatch')
                require(meta['epoch']==(27 if res=='1s' else 26),'Unexpected chosen epoch')
                log=content_path(A.root,sd.rsplit('/',1)[0]+'/training_log.jsonl')
                require(A.hashes[sd.rsplit('/',1)[0]+'/training_log.jsonl']['verified_expected'] is not None,'Unverified training log')
                records=[json.loads(x) for x in log.read_text(encoding='utf-8-sig').splitlines() if x.strip()]
                require([x['epoch'] for x in records]==list(range(1,31)),'Training log epoch mismatch')
                best=min(records,key=lambda x:x['val']['sum_group_nll'])
                require(best['epoch']==meta['epoch'],'Not best validation epoch')
                return {'epoch':best['epoch'],'validation_nll':best['val']['sum_group_nll'],
                        'checkpoint':model['checkpoint_sha256'],'training_seed':2026}
            A.check('model and token metadata '+res,model_metadata)
            rel=ABDIR+f'/linear_basis_{res}.npz'
            # Original development summary lacks a byte digest for this fit.
            # Pin current bytes; numerical replay is still required.
            h=A.check('record current linear basis '+res,lambda rel=rel:A.hash(rel))
            A.extra_fits[res]={'linear_basis_current_sha256':h,
                              'status':'current digest only; numerical replay required before freeze'}
        require(set(m['inputs'])==DEV,'Unexpected ablation inputs calendar')
        for day in DATES['train']+DATES['val']:
            rows=m['inputs'][day]
            want={f'{score_dir(r)}/scores_{day}.npz' for r in ('1s','250ms')}|{f'{dataset_dir(r)}/bars_{day}.npz' for r in ('1s','250ms')}
            found={relative(k):v for k,v in rows.items()}
            A.check('development allowlist '+day,lambda found=found,want=want:require(set(found)==want,'Wrong input list'))
            for rel in sorted(want):
                A.check('development input '+rel,lambda rel=rel,found=found:A.hash(rel,found[rel]))
            print('DEV HASH',day,flush=True)
        caches={relative(k):v for k,v in mag['cache_and_metric_hashes_recorded_this_run'].items()}
        expected_caches={ABDIR+f'/metric_{r}.npz' for r in ('1s','250ms')}|{ABDIR+f'/cache/{r}_{d}.npz' for r in ('1s','250ms') for d in DEV}
        A.check('cache allowlist',lambda:require(set(caches)==expected_caches,'Unexpected cache list'))
        for rel in sorted(expected_caches):
            A.check('cached development representation '+rel,lambda rel=rel:A.hash(rel,caches[rel]))
        # Check metadata only for raw parquet and reserved prepared files.
        for day in DATES['train']+DATES['val']+DATES['test']:
            def raw_stat(day=day):
                rec=plan['raw_partition_metadata'][day]
                rel=relative(rec['path'])
                yy,mm,dd=day.split('-')
                require(rel==f'data/processed/es_t2_parquet/year={yy}/month={mm}/day={dd}/part-000.parquet','Raw path mismatch')
                st=resolved(A.root,rel).stat()
                row={'day':day,'split':'reserved' if day in TEST else 'development',
                     'path':rel,'bytes':st.st_size,'mtime_ns':st.st_mtime_ns,
                     'size_matches':st.st_size==rec['size_bytes'],'mtime_matches':st.st_mtime_ns==rec['mtime_ns'],
                     'content_read':False}
                A.raw_metadata.append(row)
                require(row['size_matches'] and row['mtime_matches'],'Raw metadata changed')
                return row
            A.check('raw partition metadata '+day,raw_stat)
        for day in DATES['test']:
            for res in ('1s','250ms'):
                def reserved_stat(day=day,res=res):
                    rel=f'{dataset_dir(res)}/bars_{day}.npz'
                    st=resolved(A.root,rel).stat()
                    A.reserved_metadata.append({'day':day,'resolution':res,'path':rel,
                                                'bytes':st.st_size,'mtime_ns':st.st_mtime_ns,'content_read':False})
                    require(st.st_size>0,'Empty reserved bar file')
                    require(not resolved(A.root,f'{score_dir(res)}/scores_{day}.npz').exists(),
                            'Reserved score file unexpectedly exists; do not open it')
                A.check('reserved file metadata '+day+' '+res,reserved_stat)
        def archive_stat():
            rec=eng['archive'];rel=relative(rec['path'])
            st=resolved(A.root,rel).stat()
            require(st.st_size==rec['size_bytes'] and st.st_mtime_ns==rec['mtime_ns'],'Historical archive metadata changed')
            return {'path':rel,'bytes':st.st_size,'mtime_ns':st.st_mtime_ns,'content_read':False}
        A.check('historical archive metadata',archive_stat)
    else:
        A.errors.append('Critical historical artifact mismatch; skipped dependent content audit.')
    # Existing output folders are checked by name only, not by content.
    markers=[]
    for folder in (A.root/'outputs').glob('*canonical01*holdout*'):
        for name in ('EVALUATION_STARTED.json','holdout_summary.json','freeze_manifest.json'):
            if (folder/name).exists(): markers.append(str((folder/name).relative_to(A.root)))
    A.check('known holdout directory markers',lambda:require(not markers,'Existing holdout artifact(s): '+str(markers)))
    A.warnings.extend([
      'Absence of known marker files is not proof of no earlier test access.',
      'Raw timestamps are naive microseconds; time zone, DST convention and contract/roll treatment require independent provenance review.',
      'The historical engineered archive spans the reserved period. Earlier feature construction/optimization exposure must be documented from historical records, not inferred from file dates.',
      'No test payload, mixed-split token array or historical archive rows were read. Test contents are not authenticated by this metadata-only audit.',
      'Numerical replay of calibration and new evaluator validation-day smoke tests remain mandatory before the final freeze.',
    ])
    report={'version':'canonical01-preholdout-audit-v1','created_utc':dt.datetime.now(dt.timezone.utc).isoformat(),
            'status':'PASS_METADATA_AND_HASH_AUDIT' if not A.errors else 'BLOCKED',
            'authorizes_test_access':False,'test_content_read':False,
            'dates':DATES,'checks':A.checks,'errors':A.errors,'warnings':A.warnings,
            'file_hashes':A.hashes,'newly_recorded_fits':A.extra_fits,
            'raw_partition_metadata':A.raw_metadata,'reserved_bar_metadata':A.reserved_metadata,
            'known_holdout_markers':markers,'environment':{'python':sys.version,'platform':platform.platform()},
            'audit_script_sha256':sha(Path(__file__))}
    json_write(out/'preholdout_audit.json',report)
    print(report['status'],len(A.checks),'checks',len(A.errors),'errors',flush=True)
    print('REPORT',out/'preholdout_audit.json',flush=True)
    print('TEST ACCESS NOT AUTHORIZED',flush=True)
    return int(bool(A.errors))

def self_test():
    with tempfile.TemporaryDirectory() as td:
        r=Path(td).resolve()
        a=Audit(r)
        p=r/'dev.json';p.write_text('{}')
        h=hashlib.sha256(b'{}').hexdigest()
        assert a.hash('dev.json',h)==h
        assert a.read('dev.json')=={}
        for bad in ('../x.json','C:/outside.json','tokens.npy','active_mask.npy',
                    'bars_2024-10-15.npz','scores_2024-11-11.npz','bars_2024-03-01.npz',
                    'archive.parquet'):
            try:content_path(r,bad)
            except ValueError:pass
            else:raise AssertionError('Unsafe path accepted '+bad)
        try:a.hash('dev.json','0'*64)
        except ValueError:pass
        else:raise AssertionError('Wrong digest accepted')
        assert relative(r'C:\Users\hocke\Desktop\quant_portfolio_scaffold\futures_research\src\shockfm_model.py')=='src/shockfm_model.py'
        assert len(DEV)==140 and len(TEST)==20 and not DEV&TEST
    print('SELF-TEST PASS: path restrictions, test-date denial, mixed-array denial, hash mismatch, split cardinality',flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--out',type=Path)
    p.add_argument('--self-test',action='store_true')
    a=p.parse_args();self_test()
    if a.self_test:return
    root=a.root.resolve();out=a.out or root/'outputs/shockfm_canonical01_preholdout_audit_v1'
    sys.exit(run(root,out.resolve()))

if __name__=='__main__':main()
