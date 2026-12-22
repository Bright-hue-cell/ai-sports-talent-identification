import os, json, warnings
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error
from scipy.stats import spearmanr

OUT='/mnt/data/ai_sports_research'
os.makedirs(OUT, exist_ok=True)
N_SEEDS=30
N_TRAIN=3000
N_TEST=1200
FEATURES=['sprint','endurance','agility','technical','consistency']
WEIGHTS=np.array([0.24,0.20,0.18,0.25,0.13])

# Generate synthetic profiles using a common latent ability signal and feature noise.
def make_data(seed):
    rng=np.random.default_rng(seed)
    def profiles(n):
        latent=rng.normal(0,1,n)
        X=np.clip(70 + 9*latent[:,None] + rng.normal(0,12,(n,len(FEATURES))),0,100)
        y=X @ WEIGHTS + rng.normal(0,3,n)
        return X,y
    Xtr,ytr=profiles(N_TRAIN)
    Xte,yte=profiles(N_TEST)
    # Random labels; they do not encode ability or demographic identity.
    groups=rng.integers(0,2,N_TEST) # 0 higher access, 1 lower access
    return rng,Xtr,ytr,Xte,yte,groups

def mask_groups(rng,X,groups,p_high=0.10,p_low=0.45):
    Xm=X.copy()
    for g,p in [(0,p_high),(1,p_low)]:
        ix=np.where(groups==g)[0]
        m=rng.random((len(ix),X.shape[1]))<p
        block=Xm[ix].copy(); block[m]=np.nan; Xm[ix]=block
    return Xm

def rf_pipeline(imputer='median'):
    imp=SimpleImputer(strategy='median') if imputer=='median' else KNNImputer(n_neighbors=5, weights='uniform')
    return Pipeline([('imputer',imp),('model',RandomForestRegressor(n_estimators=80,min_samples_leaf=4,random_state=0,n_jobs=1))])

def ridge_pipeline():
    return Pipeline([('imputer',SimpleImputer(strategy='median')),('scale',StandardScaler()),('model',Ridge(alpha=1.0))])

def ci_mean(x, confidence=0.95):
    x=np.asarray(x,dtype=float); n=len(x); m=float(np.mean(x)); se=stats.sem(x)
    if n<2: return m,np.nan,np.nan
    lo,hi=stats.t.interval(confidence,n-1,loc=m,scale=se)
    return m,float(lo),float(hi)

def paired_test(a,b):
    a=np.asarray(a); b=np.asarray(b); d=a-b
    t,p=stats.ttest_rel(a,b)
    m,lo,hi=ci_mean(d)
    return {'mean_paired_difference_a_minus_b':m,'95ci_low':lo,'95ci_high':hi,'t_statistic':float(t),'p_value':float(p)}

model_rows=[]; sweep_rows=[]; impute_rows=[]; perturb_rows=[]; primary_rows=[]
for seed in range(N_SEEDS):
    rng,Xtr,ytr,Xte,yte,groups=make_data(20261222+seed)
    Xmiss=mask_groups(rng,Xte,groups,0.10,0.45)
    # Fit each predictive model once per seed. Imputers are fitted on complete training data.
    rf_model=RandomForestRegressor(n_estimators=80,min_samples_leaf=4,random_state=seed,n_jobs=1)
    rf_model.fit(Xtr,ytr)
    ridge_model=Pipeline([('scale',StandardScaler()),('model',Ridge(alpha=1.0))])
    ridge_model.fit(Xtr,ytr)
    median_imp=SimpleImputer(strategy='median').fit(Xtr)
    knn_imp=KNNImputer(n_neighbors=5,weights='uniform').fit(Xtr)
    # Primary model comparison under 10% / 45% asymmetric missingness.
    for model_name,model,imp in [('Random Forest',rf_model,median_imp),('Ridge',ridge_model,median_imp)]:
        pred_complete=model.predict(Xte)
        pred_missing=model.predict(imp.transform(Xmiss))
        threshold=np.quantile(pred_complete,0.80)
        for g,gname in [(0,'Higher data access'),(1,'Lower data access')]:
            ix=groups==g
            mae_c=mean_absolute_error(yte[ix],pred_complete[ix])
            mae_m=mean_absolute_error(yte[ix],pred_missing[ix])
            sr_c=float(np.mean(pred_complete[ix]>=threshold)); sr_m=float(np.mean(pred_missing[ix]>=threshold))
            model_rows.append({'seed':seed,'model':model_name,'group':gname,'mae_complete':mae_c,'mae_missing':mae_m,'mae_increase':mae_m-mae_c,'selection_rate_complete':sr_c,'selection_rate_missing':sr_m,'selection_rate_change':sr_m-sr_c})
            if model_name=='Random Forest':
                primary_rows.append({'seed':seed,'group':gname,'mae_complete':mae_c,'mae_missing':mae_m,'mae_increase':mae_m-mae_c,'selection_rate_complete':sr_c,'selection_rate_missing':sr_m,'selection_rate_change':sr_m-sr_c})
    # Missingness sweep: higher-access group fixed at 10%; lower-access group varied.
    pc=rf_model.predict(Xte); threshold=np.quantile(pc,0.80)
    for p_low in [0.10,0.20,0.35,0.50]:
        Xm=mask_groups(rng,Xte,groups,0.10,p_low)
        pm=rf_model.predict(median_imp.transform(Xm))
        for g,gname in [(0,'Higher data access'),(1,'Lower data access')]:
            ix=groups==g
            sweep_rows.append({'seed':seed,'lower_access_missing_rate':p_low,'group':gname,'mae':mean_absolute_error(yte[ix],pm[ix]),'selection_rate':float(np.mean(pm[ix]>=threshold)),'selection_rate_change':float(np.mean(pm[ix]>=threshold)-np.mean(pc[ix]>=threshold))})
    # Imputation comparison using the same fitted Random Forest and identical missing test matrix.
    for imp_name,imp in [('median',median_imp),('knn',knn_imp)]:
        pm=rf_model.predict(imp.transform(Xmiss))
        for g,gname in [(0,'Higher data access'),(1,'Lower data access')]:
            ix=groups==g
            impute_rows.append({'seed':seed,'imputer':imp_name,'group':gname,'mae':mean_absolute_error(yte[ix],pm[ix])})
    # Perturbation robustness: 10% of test profiles, two randomly selected features shifted +/-25.
    Xp=Xte.copy(); npert=int(0.10*N_TEST); rows=rng.choice(N_TEST,npert,replace=False)
    for r in rows:
        cols=rng.choice(len(FEATURES),2,replace=False); shifts=rng.choice([-25,25],2)
        Xp[r,cols]=np.clip(Xp[r,cols]+shifts,0,100)
    p_orig=rf_model.predict(Xte); p_pert=rf_model.predict(Xp); th=np.quantile(p_orig,0.80)
    perturb_rows.append({'seed':seed,'mean_abs_prediction_shift_perturbed':float(np.mean(np.abs(p_pert[rows]-p_orig[rows]))),'top20_flip_rate_perturbed':float(np.mean((p_orig[rows]>=th)!=(p_pert[rows]>=th)))})

# Persist seed-level data
pd.DataFrame(model_rows).to_csv(f'{OUT}/model_comparison_by_seed.csv',index=False)
pd.DataFrame(sweep_rows).to_csv(f'{OUT}/missingness_sweep_by_seed.csv',index=False)
pd.DataFrame(impute_rows).to_csv(f'{OUT}/imputation_comparison_by_seed.csv',index=False)
pd.DataFrame(perturb_rows).to_csv(f'{OUT}/perturbation_robustness_by_seed.csv',index=False)
pd.DataFrame(primary_rows).to_csv(f'{OUT}/primary_rf_group_results_by_seed.csv',index=False)

# Summaries
model_df=pd.DataFrame(model_rows)
model_summary=model_df.groupby(['model','group']).agg({c:['mean','std'] for c in ['mae_complete','mae_missing','mae_increase','selection_rate_missing','selection_rate_change']}).reset_index()
model_summary.to_csv(f'{OUT}/model_comparison_summary.csv',index=False)
sweep_df=pd.DataFrame(sweep_rows)
sweep_summary=sweep_df.groupby(['lower_access_missing_rate','group']).agg({'mae':['mean','std'],'selection_rate':['mean','std'],'selection_rate_change':['mean','std']}).reset_index()
sweep_summary.to_csv(f'{OUT}/missingness_sweep_summary.csv',index=False)
imp_df=pd.DataFrame(impute_rows)
imp_summary=imp_df.groupby(['imputer','group']).agg({'mae':['mean','std']}).reset_index()
imp_summary.to_csv(f'{OUT}/imputation_comparison_summary.csv',index=False)
pert_df=pd.DataFrame(perturb_rows)
pert_summary=pert_df[['mean_abs_prediction_shift_perturbed','top20_flip_rate_perturbed']].agg(['mean','std']).T
pert_summary.to_csv(f'{OUT}/perturbation_robustness_summary.csv')

# Paired statistical tests across seed-level results.
primary=pd.DataFrame(primary_rows)
wide=primary.pivot(index='seed',columns='group',values='mae_increase')
stats_out={
 'n_seeds':N_SEEDS,
 'rf_mae_increase_higher_access':ci_mean(wide['Higher data access']),
 'rf_mae_increase_lower_access':ci_mean(wide['Lower data access']),
 'paired_test_mae_increase_lower_minus_higher':paired_test(wide['Lower data access'],wide['Higher data access']),
}
# Model comparison paired differences in MAE increase, low access group.
low=model_df[model_df.group=='Lower data access'].pivot(index='seed',columns='model',values='mae_increase')
stats_out['paired_test_rf_minus_ridge_mae_increase_lower_access']=paired_test(low['Random Forest'],low['Ridge'])
# Median vs KNN comparison, lower access group.
lowi=imp_df[imp_df.group=='Lower data access'].pivot(index='seed',columns='imputer',values='mae')
stats_out['paired_test_median_minus_knn_mae_lower_access']=paired_test(lowi['median'],lowi['knn'])
# CIs for group-level metrics and perturbation
for g in ['Higher data access','Lower data access']:
    sub=primary[primary.group==g]
    stats_out[f'{g}_mae_missing_mean_ci']=ci_mean(sub.mae_missing)
    stats_out[f'{g}_selection_rate_missing_mean_ci']=ci_mean(sub.selection_rate_missing)
stats_out['perturbation_prediction_shift_mean_ci']=ci_mean(pert_df.mean_abs_prediction_shift_perturbed)
stats_out['perturbation_flip_rate_mean_ci']=ci_mean(pert_df.top20_flip_rate_perturbed)
with open(f'{OUT}/robustness_statistical_tests.json','w') as f: json.dump(stats_out,f,indent=2)

# Compact readable summary table
summary_lines=[]
summary_lines.append('ROBUSTNESS EXPERIMENTS — 30 REPEATED SYNTHETIC SIMULATIONS')
summary_lines.append('All results are simulation-specific, not real-athlete evidence.')
summary_lines.append('\nMODEL COMPARISON (mean MAE under missingness):')
summary_lines.append(model_df.groupby(['model','group']).mae_missing.mean().to_string())
summary_lines.append('\nMISSINGNESS SWEEP (mean MAE):')
summary_lines.append(sweep_df.groupby(['lower_access_missing_rate','group']).mae.mean().to_string())
summary_lines.append('\nIMPUTATION COMPARISON (mean MAE):')
summary_lines.append(imp_df.groupby(['imputer','group']).mae.mean().to_string())
summary_lines.append('\nPERTURBATION:')
summary_lines.append(pert_summary.to_string())
summary_lines.append('\nPAIRED TESTS AND 95% CIs:')
summary_lines.append(json.dumps(stats_out,indent=2))
with open(f'{OUT}/robustness_report.txt','w') as f: f.write('\n'.join(summary_lines))
print('\n'.join(summary_lines))
