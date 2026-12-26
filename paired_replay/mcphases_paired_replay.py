#!/usr/bin/env python3
r"""OFFLINE fixed-setting reproduction for POST HOC paired comparisons.

This is a separate replay, NOT a new model-development experiment. It refits
20 already selected final R1 pipelines (core Ridge, HR-only Ridge, Elastic Net,
RBF-SVR, Random Forest; two targets/two cohorts). It never calls an original
main(), CV search or tuning function, expands a grid, recalibrates on R2,
changes eligibility, adds an algorithm or overwrites a completed analysis.

The unchanged original modules supply cleaning, exact d-7..d-1 histories,
36-column core features, participant weights, imputation/scaling, estimators,
back-transformation, zero truncation and participant-bootstrap summaries.
All 20 final pipelines must be frozen before any R2 scoring. Four saved loss
metrics for every model/constant must reproduce the completed results before
any new paired interval is released. Mismatch stops; do not retune to match.

10,000 PAIRED test-participant resamples; descriptive 95% intervals only.
Bootstrap DOES NOT refit models or repeat model selection. Training/selection
uncertainty, assay equivalence, clinical utility and prospective validation
are not established. Original 97.5% primary intervals/decision are unchanged.
No R2-fitted oracle, new endpoint, calendar predictor or surge label is added.

Only aggregate CSV/JSON, source code and a ZIP are written. No participant
identifiers, person-level tables, predictions, trajectories, coefficients,
fitted models, data cache or network call is exported. Raw files remain local
and read-only. DuckDB spill is disabled; OS virtual memory is outside Python's
control. Use a local output drive outside cloud-synchronised folders.

--self-test uses synthetic arithmetic/data only; no estimator is fitted.
Actual reproduction requires the explicit --run-fixed-replay flag.
"""
from __future__ import annotations
import argparse,collections,datetime as dt,hashlib,importlib.metadata,importlib.util
import inspect,json,os,shutil,sys,traceback,warnings,zipfile
from pathlib import Path

for _name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ.setdefault(_name,'1')
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
SPEC_SHA='47a991a326fe0efd87eefe94fd599f16d5e787c5c29b0de48ddf12f734190420'
SEED=20261008
NBOOT=10000
REPRO_RTOL=2e-7
REPRO_ATOL=2e-8
MODELS=('ridge_core','ridge_hr_only','elastic_net','rbf_svr','random_forest')
SERIES=('constant_median','intercept_only_log')+MODELS

class ReplayStop(Exception):pass

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def load_package():
    path=HERE/'frozen_replay_spec.json'
    if not path.is_file() or digest(path)!=SPEC_SHA:raise ReplayStop('Frozen replay specification is missing or changed.')
    spec=json.loads(path.read_text())
    for name,value in spec['source_code_sha256'].items():
        p=HERE/'reference'/name
        if not p.is_file() or digest(p)!=value:raise ReplayStop('An unchanged original reference module is missing or changed.')
    p=HERE/'reference'/'mcphases_posthoc_robustness_checked.py'
    source=importlib.util.spec_from_file_location('_original_robustness_replay',p)
    module=importlib.util.module_from_spec(source);source.loader.exec_module(module)
    base=module.load_original(HERE/'reference'/'mcphases_frozen_analysis.py')
    if spec['seed']!=SEED or spec['bootstrap_draws']!=NBOOT or spec['CI_level']!=.95:
        raise ReplayStop('Replay seed or bootstrap specification differs.')
    for case in spec['cases']:
        for name,config in case['alternative_models'].items():
            if config['fixed_parameters']!=module.FIXED[name]:raise ReplayStop('Original estimator fixed settings differ.')
            if config['parameters'] not in module.candidates(name):raise ReplayStop('Saved parameters are not an original candidate.')
            if 'sample_weight' not in inspect.signature(module.make_estimator(name,config['parameters']).fit).parameters:
                raise ReplayStop('Estimator API lacks the original explicit sample weights.')
    return spec,base,module

SPEC,F,R=load_package()
np,pd=F.np,F.pd

def csv_out(rows,path):
    frame=rows if isinstance(rows,pd.DataFrame) else pd.DataFrame(rows)
    forbidden={'id','_id','_r','_d','participant_id','subject_id','y','prediction','predictions','pred','timestamp','day_in_study'}
    if any(str(c).lower() in forbidden for c in frame.columns):raise ReplayStop('Aggregate export guard rejected a row-level column.')
    F.atomic_csv(frame,Path(path))

def json_safe(value):
    if isinstance(value,dict):return {k:json_safe(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [json_safe(v) for v in value]
    if isinstance(value,np.generic):value=value.item()
    if isinstance(value,float) and not np.isfinite(value):return None
    return value

def save_manifest(state,out):F.atomic_json(json_safe(state),out/'run_manifest.json')

def make_jobs(cohorts,histories,members,only):
    jobs={};foldrows=[]
    maps={'temporal':F.foldmap(members['R1']),'independent':F.foldmap(only)}
    for case in SPEC['cases']:
        e,t=case['experiment'],case['target'];data=cohorts[t]
        matrix,missing=F.features(histories[t],F.DAILY_CORE,7)
        if matrix.columns.tolist()!=SPEC['core_feature_names'] or matrix.shape[1]!=36:
            raise ReplayStop('Original feature names, order or count differ; no fit allowed.')
        hrcols=[i for i,c in enumerate(matrix) if c.startswith(('hr_median_','hr_iqr_'))]
        if len(hrcols)!=24 or not all(matrix[c].nunique()==1 for c in missing):
            raise ReplayStop('Original complete-history descriptors or HR-only columns differ.')
        tr=(data._r=='R1')&(data._id.isin(only) if e=='independent' else True)
        te=data._r=='R2';train=data.loc[tr];test=data.loc[te].reset_index(drop=True)
        actual=dict(train_days=len(train),train_participants=train._id.nunique(),test_days=len(test),test_participants=test._id.nunique())
        if any(int(case[key])!=int(value) for key,value in actual.items()):raise ReplayStop('A case differs from the completed cohort counts.')
        ids=train._id.to_numpy();y=train.y.to_numpy(float)
        if e=='independent' and set(ids)&set(test._id):raise ReplayStop('Participant-independent train/test overlap.')
        median=F.wmedian(y,ids);constant=float(np.maximum(0,np.expm1(np.average(np.log1p(y),weights=F.weights(ids)))))
        if not np.isclose(median,case['baseline_median'],rtol=1e-10,atol=1e-10):raise ReplayStop('Training-median constant differs; no fit allowed.')
        if not np.isclose(constant,case['intercept_only_log'],rtol=2e-9,atol=2e-9):raise ReplayStop('Training log-intercept constant differs; no fit allowed.')
        fold=np.array([maps[e][pid] for pid in ids])
        for k in range(5):
            a,b=fold!=k,fold==k
            if not a.any() or not b.any() or set(ids[a])&set(ids[b]):raise ReplayStop('Original participant fold separation failed.')
            foldrows.append(dict(experiment=e,target=t,fold=k,train_days=int(a.sum()),validation_days=int(b.sum()),
                train_participants=len(set(ids[a])),validation_participants=len(set(ids[b])),participant_overlap=0))
        jobs[e,t]=dict(case=case,Xtrain=matrix.to_numpy(float)[tr],Xtest=matrix.to_numpy(float)[te],hrcols=hrcols,
            ytrain=y,ids=ids,test=test,median=median,constant=constant)
    columns=list(SPEC['original_fold_counts'][0])
    expected=sorted(tuple(str(row[c]) for c in columns) for row in SPEC['original_fold_counts'])
    actual=sorted(tuple(str(row[c]) for c in columns) for row in foldrows)
    if expected!=actual:raise ReplayStop('Reconstructed original fold aggregate counts differ; no fit allowed.')
    for target in ('LH','E3G'):
        if not jobs['temporal',target]['test'].equals(jobs['independent',target]['test']):
            raise ReplayStop('The two experiments do not contain identical original R2 observations.')
    return jobs,foldrows

def fit_all(jobs):
    diagnostics=[];finished=0
    for (e,t),job in jobs.items():
        job['models']={};case=job['case']
        for name in MODELS:
            X=job['Xtrain'][:,job['hrcols']] if name=='ridge_hr_only' else job['Xtrain']
            if name in ('ridge_core','ridge_hr_only'):
                alpha=case['core_alpha'] if name=='ridge_core' else case['HR_only_alpha']
                pipe=F.Pipeline(alpha)
                with warnings.catch_warnings(record=True) as found:
                    warnings.simplefilter('always');pipe.fit(X,job['ytrain'],job['ids'])
                if found:raise ReplayStop('A fixed Ridge fit issued a warning; replay stopped.')
                diagnostic=dict(status='OK',warning_count=0)
            else:
                pipe=R.ExploratoryPipeline(F,name,case['alternative_models'][name]['parameters'])
                pipe.fit(X,job['ytrain'],job['ids']);diagnostic=pipe.diagnostic
                if diagnostic.get('warning_count',0):raise ReplayStop('An exploratory fit issued a warning; replay stopped.')
            # This finite-prediction check uses R1 only. R2 scoring starts AFTER all 20 fits.
            if not np.isfinite(pipe.predict(X)).all():raise ReplayStop('Nonfinite R1 replay prediction.')
            job['models'][name]=pipe;finished+=1
            diagnostics.append(dict(diagnostic,experiment=e,target=t,estimator=name,features=X.shape[1],
                fit_role='R1_FINAL_FIXED_SETTING_REPRODUCTION',train_days=len(X)))
            print(f'Fixed R1 replay fits completed: {finished}/20 ({e}, {t}, {name}).',flush=True)
    if finished!=20:raise ReplayStop('Not all 20 final replay fits completed.')
    return diagnostics

def predict_and_verify(jobs):
    checks=[];passed=True
    for (e,t),job in jobs.items():
        n=len(job['test']);series={'constant_median':np.full(n,job['median']),'intercept_only_log':np.full(n,job['constant'])}
        for name,pipe in job['models'].items():
            X=job['Xtest'][:,job['hrcols']] if name=='ridge_hr_only' else job['Xtest']
            series[name]=pipe.predict(X)
        job['series']=series;job['summaries']={}
        y=job['test'].y.to_numpy(float);ids=job['test']._id.to_numpy()
        for name,p in series.items():
            if len(p)!=n or not np.isfinite(p).all() or (p<0).any():raise ReplayStop('Invalid R2 replay predictions.')
            s=F.summaries(y,p,ids);job['summaries'][name]=s
            point=F.from_summaries(s,np.ones((1,len(s))))
            for metric,expected in job['case']['expected_metrics'][name].items():
                actual=float(point[metric][0]);ok=bool(np.isclose(actual,expected,rtol=REPRO_RTOL,atol=REPRO_ATOL))
                checks.append(dict(experiment=e,target=t,estimator=name,metric=metric,archived_value=expected,
                    reproduced_value=actual,absolute_difference=abs(actual-expected),gate='PASS' if ok else 'FAIL'))
                passed=passed and ok
    return checks,passed

def aggregate_evaluation(jobs):
    metrics=[];pairs=[];error_distributions=[];spread=[]
    for (e,t),job in jobs.items():
        y=job['test'].y.to_numpy(float);ids=job['test']._id.to_numpy();people=sorted(set(ids));n=len(people)
        mult=np.random.default_rng(SEED).multinomial(n,np.ones(n)/n,size=NBOOT)
        for name,p in job['series'].items():
            s=job['summaries'][name];point=F.from_summaries(s,np.ones((1,n)));boot=F.from_summaries(s,mult)
            if np.ptp(p)==0:
                for metric in ['calibration_intercept','calibration_slope']:
                    point[metric][:]=np.nan;boot[metric][:]=np.nan
            for metric,values in point.items():
                lo,hi,valid=F.interval(boot[metric],.95)
                metrics.append(dict(experiment=e,target=t,estimator=name,metric=metric,value=float(values[0]),
                    CI_level=.95,CI_low=lo,CI_high=hi,valid_bootstrap_draws=valid,test_participants=n,test_days=len(y),
                    analysis_role='posthoc_fixed_setting_reproduction',bootstrap_refits_models=False))
            errors=s[:,0]
            pred_sd=np.asarray([0. if np.ptp(p[ids==pid])==0 else np.std(p[ids==pid],ddof=0) for pid in people])
            error_distributions.append(dict(experiment=e,target=t,estimator=name,participants=n,
                mean_participant_MAE=float(errors.mean()),SD_participant_MAE=float(errors.std(ddof=1)),
                min_participant_MAE=float(errors.min()),Q1_participant_MAE=float(np.quantile(errors,.25)),
                median_participant_MAE=float(np.median(errors)),Q3_participant_MAE=float(np.quantile(errors,.75)),
                max_participant_MAE=float(errors.max()),note='Distribution only; no person-level row or identifier exported'))
            spread.append(dict(experiment=e,target=t,estimator=name,participants=n,
                globally_constant_predictions=bool(np.ptp(p)==0),constant_prediction_participants=int((pred_sd==0).sum()),
                mean_within_participant_prediction_SD=float(pred_sd.mean()),median_within_participant_prediction_SD=float(np.median(pred_sd)),
                min_within_participant_prediction_SD=float(pred_sd.min()),max_within_participant_prediction_SD=float(pred_sd.max()),
                PB_mean_abs_prediction_minus_log_intercept=F.pbmae(p,np.full(len(p),job['constant']),ids),
                Spearman_included_participants=int(np.isfinite(s[:,8]).sum()),Spearman_excluded_participants=int((~np.isfinite(s[:,8])).sum())))
        comparisons=[('ridge_core',name) for name in MODELS if name!='ridge_core']
        comparisons += [(constant,name) for constant in ['constant_median','intercept_only_log'] for name in MODELS]
        for reference,candidate in comparisons:
            diff=job['summaries'][reference][:,0]-job['summaries'][candidate][:,0]
            boot=(mult@diff)/n;lo,hi,valid=F.interval(boot,.95)
            pairs.append(dict(experiment=e,target=t,reference=reference,candidate=candidate,
                comparison='reference_minus_candidate_PB_MAE',improvement=float(diff.mean()),CI_level=.95,CI_low=lo,CI_high=hi,
                valid_bootstrap_draws=valid,test_participants=n,test_days=len(y),
                interpretation='Positive values favor candidate; descriptive paired 95% CI, conditional on fitted pipelines',
                bootstrap_refits_models=False,analysis_role='posthoc_fixed_setting_reproduction'))
    return metrics,pairs,error_distributions,spread

def self_test():
    # No estimator fit, CV search, real data or study scoring occurs in this test.
    ids=np.array(['synthetic_A','synthetic_A','synthetic_B'],dtype=object)
    w=F.weights(ids);assert np.allclose(w,[.75,.75,1.5])
    y=np.array([0.,2.,4.]);p=np.array([0.,0.,0.]);q=np.array([1.,1.,3.])
    assert np.isclose(F.pbmae(y,p,ids),2.5) and np.isclose(F.pbmae(y,q,ids),1.)
    a=F.summaries(y,p,ids);b=F.summaries(y,q,ids)
    mult=np.array([[2,0],[1,1],[0,2]])
    assert np.allclose((mult@(a[:,0]-b[:,0]))/2,[0.,1.5,3.])
    assert np.allclose((mult@(a[:,0]-a[:,0]))/2,0.)
    daily=pd.DataFrame([('synthetic_A','R1',d,float(d),1.,2.) for d in range(1,10)],columns=['_id','_r','_d']+F.DAILY_CORE)
    targets=pd.DataFrame([('synthetic_A','R1',8),('synthetic_A','R2',8)],columns=['_id','_r','_d'])
    history=F.histories(daily,targets,F.DAILY_CORE)
    assert np.array_equal(history[0,:,0],np.arange(1,8)) and np.isnan(history[1]).all()
    x,_=F.features(history,F.DAILY_CORE,7)
    assert x.columns.tolist()==SPEC['core_feature_names'] and x.shape[1]==36
    assert sum(c.startswith(('hr_median_','hr_iqr_')) for c in x)==24
    assert len(SPEC['cases'])==4 and all(set(c['expected_metrics'])==set(SERIES) for c in SPEC['cases'])
    assert len([(b,m) for b in SERIES[:2] for m in MODELS])+4==14
    # A constant represented with inexact binary decimals must still have ZERO
    # within-person variation and undefined calibration in every bootstrap draw.
    fake_ids=np.array(['synthetic_A']*12+['synthetic_B']*13,dtype=object)
    fake_y=np.arange(1.,26.);constant=np.full(25,4.014889029)
    frame=pd.DataFrame({'_id':fake_ids,'y':fake_y})
    fake_series={name:constant.copy() for name in SERIES}
    fake_job=dict(test=frame,constant=float(constant[0]),series=fake_series,
        summaries={name:F.summaries(fake_y,values,fake_ids) for name,values in fake_series.items()})
    mr,pr,dr,sr=aggregate_evaluation({('synthetic','LH'):fake_job})
    assert len(pr)==14 and all(row['improvement']==0 and row['CI_low']==0 and row['CI_high']==0 for row in pr)
    assert all(row['constant_prediction_participants']==2 and row['mean_within_participant_prediction_SD']==0 for row in sr)
    assert all(np.isnan(row['value']) and row['valid_bootstrap_draws']==0 for row in mr if row['metric'].startswith('calibration_'))
    print('PASS: source/config integrity, exact lagging, round isolation, feature order, participant weights, paired arithmetic and frozen references. No estimator was fitted or restricted data read.',flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data',type=Path,default=Path(r'D:\New paper\mcphases'))
    ap.add_argument('--memory',default='4GB')
    ap.add_argument('--self-test',action='store_true')
    ap.add_argument('--run-fixed-replay',action='store_true',help='Refit 20 saved final R1 configurations; no tuning.')
    args=ap.parse_args()
    if args.self_test:self_test();return
    if not args.run_fixed_replay:raise ReplayStop('Use --self-test first. Actual local refitting requires --run-fixed-replay.')
    self_test();root=args.data.resolve()
    if not root.is_dir():raise ReplayStop('Dataset directory is unavailable.')
    out=root.parent/('revision_paired_replay_'+dt.datetime.now().strftime('%Y%m%d_%H%M%S'))
    if out.exists() or root==out or root in out.parents:raise ReplayStop('Choose a new output location outside the dataset.')
    out.mkdir();(out/'reference').mkdir()
    for name in SPEC['source_code_sha256']:shutil.copyfile(HERE/'reference'/name,out/'reference'/name)
    shutil.copyfile(HERE/'frozen_replay_spec.json',out/'frozen_replay_spec.json')
    shutil.copyfile(Path(__file__),out/'mcphases_paired_replay.py')
    versions={name:importlib.metadata.version(name) for name in SPEC['versions']}
    state=dict(status='STARTED',analysis_role=SPEC['role'],script_sha256=digest(Path(__file__)),spec_sha256=SPEC_SHA,
        source_code_sha256=SPEC['source_code_sha256'],versions=versions,python=sys.version.split()[0],
        seed=SEED,bootstrap_draws=NBOOT,CI_level=.95,expected_final_fits=20,hyperparameter_searches=0,
        original_results_modified=False,primary_eligibility_changed=False,participant_level_exports=False,
        predictions_or_models_exported=False,bootstrap_refits_models=False,R2_used_for_model_development=False,
        original_primary_decision_replaced=False,reproduction_rtol=REPRO_RTOL,reproduction_atol=REPRO_ATOL)
    save_manifest(state,out);con=None;paths=collections.defaultdict(list)
    try:
        if versions!=SPEC['versions'] or state['python']!=SPEC['python']:
            raise ReplayStop('Runtime versions differ from the completed runs; replay stopped before fitting.')
        for p in root.rglob('*'):
            if p.is_file() and p.name.lower().endswith(('.csv','.csv.gz')):paths[F.stem(p)].append(p)
        fingerprints=[]
        for saved in SPEC['inputs']:
            name=saved['table']
            if len(paths[name])!=1:raise ReplayStop('A core input table is missing or ambiguous; no fit allowed.')
            p=paths[name][0];actual=digest(p);ok=actual==saved['sha256'] and p.stat().st_size==int(saved['bytes'])
            fingerprints.append(dict(table=name,bytes=p.stat().st_size,sha256=actual,gate='PASS' if ok else 'FAIL'))
        csv_out(fingerprints,out/'00_input_fingerprints.csv')
        if any(x['gate']!='PASS' for x in fingerprints):raise ReplayStop('A raw input differs from the original analyzed file; no fit allowed.')
        con=F.connect(args.memory,2);targets,members,target_audit=F.hormones(con,paths)
        hr,qa=F.wearable(con,paths,'heart_rate');steps,qb=F.wearable(con,paths,'steps')
        daily=hr.merge(steps,on=['_id','_r','_d'],how='outer',validate='one_to_one')
        cohorts,history,counts,only,passed=R.count_gate(F,targets,members,daily)
        for target,data in cohorts.items():
            r1=data[data._r=='R1'];returners=set(r1._id)&members['R2']
            ok=r1._id.nunique()==41 and len(returners)==19;passed=passed and ok
            counts.append(dict(target=target,cohort='eligible_R1_returners',participants=len(returners),expected_participants=19,count_gate='PASS' if ok else 'FAIL'))
        csv_out(counts,out/'01_eligibility_counts.csv');csv_out(qa+qb,out/'02_cleaning_aggregates.csv');csv_out(target_audit,out/'03_target_integrity.csv')
        if not passed:raise ReplayStop('Original 2981/2980/1451/1677 and 41/22/20/19 counts do not match; no fit allowed.')
        jobs,foldrows=make_jobs(cohorts,history,members,only);csv_out(foldrows,out/'04_original_fold_aggregate_counts.csv')
        state['status']='ALL_PRE_FIT_GATES_PASS';save_manifest(state,out)
        diagnostics=fit_all(jobs);csv_out(diagnostics,out/'05_fixed_fit_diagnostics.csv')
        state['final_fits_completed']=20;state['status']='ALL_20_FIXED_R1_PIPELINES_FROZEN_BEFORE_R2_SCORING';save_manifest(state,out)
        checks,passed=predict_and_verify(jobs);csv_out(checks,out/'06_reproduction_checks.csv')
        if not passed:raise ReplayStop('Archived loss metrics did not reproduce. No new paired intervals were released; do not retune.')
        state['status']='ARCHIVED_LOSS_METRICS_REPRODUCED';save_manifest(state,out)
        metrics,pairs,dist,spread=aggregate_evaluation(jobs)
        csv_out(metrics,out/'07_reproduced_metrics_descriptive95.csv');csv_out(pairs,out/'08_paired_model_comparisons_descriptive95.csv')
        csv_out(dist,out/'09_participant_MAE_distribution_summaries.csv');csv_out(spread,out/'10_prediction_variation_summaries.csv')
        stability=[dict(table=x['table'],unchanged=digest(paths[x['table']][0])==x['sha256']) for x in fingerprints]
        stability += [dict(table='reference_'+name,unchanged=digest(HERE/'reference'/name)==value) for name,value in SPEC['source_code_sha256'].items()]
        stability.append(dict(table='replay_specification',unchanged=digest(HERE/'frozen_replay_spec.json')==SPEC_SHA))
        csv_out(stability,out/'11_readonly_stability_checks.csv')
        if not all(x['unchanged'] for x in stability):raise ReplayStop('An input or reference changed during execution; replay invalid.')
        state.update(status='COMPLETE_POSTHOC_FIXED_REPLAY',paired_comparisons=len(pairs),
            interpretation='Descriptive paired test-participant intervals, conditional on already selected pipelines; not training/selection uncertainty or independent confirmation.')
        save_manifest(state,out)
        with zipfile.ZipFile(out.with_suffix('.zip'),'x',zipfile.ZIP_DEFLATED) as z:
            for p in sorted(out.rglob('*')):
                if p.is_file():z.write(p,p.relative_to(out).as_posix())
        print('COMPLETE. Send only the NEW revision_paired_replay_YYYYMMDD_HHMMSS.zip AGGREGATE archive.',flush=True)
        print('No original output was modified; all 20 final configurations were fixed, with zero CV searches.',flush=True)
    except Exception as error:
        state['status']='STOPPED_NO_PROTOCOL_ADAPTATION'
        state['safe_error']=dict(exception_class=type(error).__name__,raw_message_exported=False,
            code_locations=[dict(file=Path(x.filename).name,line=x.lineno,function=x.name) for x in traceback.extract_tb(error.__traceback__)[-6:]])
        save_manifest(state,out)
        print('STOPPED. Send only run_manifest.json and, if present, 06_reproduction_checks.csv from the NEW output folder. Do not alter rules to force a match.',flush=True)
        raise SystemExit(1) from None
    finally:
        if con is not None:con.close()

if __name__=='__main__':
    try:main()
    except ReplayStop as error:raise SystemExit(str(error))
    except KeyboardInterrupt:raise SystemExit('Stopped by user. No row-level output was exported.')
    except Exception:raise SystemExit('Setup failed; raw exception suppressed. Check the package and existing Python environment.')
