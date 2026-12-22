from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer

OUT=Path(__file__).resolve().parent
N_SEEDS=30; N_TRAIN=3000; N_TEST=1200
FEATURES=['sprint','endurance','agility','technical','consistency']
WEIGHTS=np.array([0.24,0.20,0.18,0.25,0.13])

def make_data(seed):
    rng=np.random.default_rng(seed)
    def profiles(n):
        latent=rng.normal(0,1,n)
        X=np.clip(70+9*latent[:,None]+rng.normal(0,12,(n,len(FEATURES))),0,100)
        y=X@WEIGHTS+rng.normal(0,3,n)
        return X,y
    Xtr,ytr=profiles(N_TRAIN); Xte,yte=profiles(N_TEST)
    groups=rng.integers(0,2,N_TEST)
    return rng,Xtr,ytr,Xte,yte,groups

def mask_groups(rng,X,groups,p_high=.10,p_low=.45):
    Xm=X.copy()
    for g,p in [(0,p_high),(1,p_low)]:
        ix=np.where(groups==g)[0]
        m=rng.random((len(ix),X.shape[1]))<p
        block=Xm[ix].copy(); block[m]=np.nan; Xm[ix]=block
    return Xm

def spearman(a,b):
    return float(stats.spearmanr(a,b).statistic)

def topk_metrics(base,changed,k):
    a=set(np.argsort(base)[-k:]); b=set(np.argsort(changed)[-k:])
    return len(a&b)/k, len(a^b)/(2*k), len(a^b)/k

rows=[]
for seed in range(N_SEEDS):
    rng,Xtr,ytr,Xte,yte,groups=make_data(20261222+seed)
    Xmiss=mask_groups(rng,Xte,groups,.10,.45)
    model=RandomForestRegressor(n_estimators=80,min_samples_leaf=4,random_state=seed,n_jobs=1)
    model.fit(Xtr,ytr)
    imp=SimpleImputer(strategy='median').fit(Xtr)
    pred_complete=model.predict(Xte)
    pred_missing=model.predict(imp.transform(Xmiss))
    k=int(round(.20*N_TEST))
    overlap,flip, symmetric_diff=topk_metrics(pred_complete,pred_missing,k)
    row={'seed':seed,'scope':'All test profiles','n':N_TEST,'spearman_complete_vs_missing':spearman(pred_complete,pred_missing),'top20_overlap':overlap,'top20_membership_flip_rate':flip,'top20_symmetric_difference_fraction':symmetric_diff}
    rows.append(row)
    for g,gname in [(0,'Higher data access'),(1,'Lower data access')]:
        ix=np.where(groups==g)[0]
        kg=max(1,int(round(.20*len(ix))))
        ov,fl,sd=topk_metrics(pred_complete[ix],pred_missing[ix],kg)
        rows.append({'seed':seed,'scope':gname,'n':len(ix),'spearman_complete_vs_missing':spearman(pred_complete[ix],pred_missing[ix]),'top20_overlap':ov,'top20_membership_flip_rate':fl,'top20_symmetric_difference_fraction':sd})

df=pd.DataFrame(rows)
df.to_csv(OUT / 'ranking_stability_by_seed.csv',index=False)
summary=df.groupby('scope').agg({c:['mean','std'] for c in ['spearman_complete_vs_missing','top20_overlap','top20_membership_flip_rate','top20_symmetric_difference_fraction']})
summary.to_csv(OUT / 'ranking_stability_summary.csv')
# Paired group contrasts across seeds; paired t intervals
wide=df[df.scope!='All test profiles'].pivot(index='seed',columns='scope',values='spearman_complete_vs_missing')
diff=wide['Lower data access']-wide['Higher data access']
t,p=stats.ttest_rel(wide['Lower data access'],wide['Higher data access'])
ci=stats.t.interval(.95,len(diff)-1,loc=diff.mean(),scale=stats.sem(diff))
wide_flip=df[df.scope!='All test profiles'].pivot(index='seed',columns='scope',values='top20_membership_flip_rate')
diff_flip=wide_flip['Lower data access']-wide_flip['Higher data access']
tf,pf=stats.ttest_rel(wide_flip['Lower data access'],wide_flip['Higher data access'])
cif=stats.t.interval(.95,len(diff_flip)-1,loc=diff_flip.mean(),scale=stats.sem(diff_flip))
report={
 'n_seeds':N_SEEDS,
 'configuration':{'random_forest_trees':80,'min_samples_leaf':4,'training_profiles':N_TRAIN,'test_profiles':N_TEST,'imputation':'training-fitted median imputation','higher_access_missingness':.10,'lower_access_missingness':.45,'top_k_fraction':.20},
 'spearman_lower_minus_higher':{'mean_difference':float(diff.mean()),'95ci':[float(ci[0]),float(ci[1])],'t':float(t),'p':float(p)},
 'top20_flip_lower_minus_higher':{'mean_difference':float(diff_flip.mean()),'95ci':[float(cif[0]),float(cif[1])],'t':float(tf),'p':float(pf)},
 'interpretation_note':'All values are conditional on this synthetic generator and simulation configuration; groups are random data-access labels, not real demographic groups.'
}
import json
with open(OUT / 'ranking_stability_statistics.json','w') as f: json.dump(report,f,indent=2)
print('MEAN AND SD BY SCOPE')
print(summary.to_string())
print('\nPAIRED CONTRASTS')
print(json.dumps(report,indent=2))
