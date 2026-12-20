"""Independent paired pre-consensus reader agreement, QIMS revision.

Run with Python plus numpy, pandas, openpyxl, scikit-learn.
Input: original author-supplied Ratings sheet; no model/consensus labels changed.
"""
from pathlib import Path
import argparse, hashlib, json, shutil, sys
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix

def scores(c):
    c = np.asarray(c, dtype=float)
    n = c.sum(axis=(-2,-1))
    po = np.trace(c, axis1=-2, axis2=-1)/n
    expected = c.sum(axis=-1)[..., :, None]*c.sum(axis=-2)[..., None, :]/n[...,None,None]
    pe = np.trace(expected,axis1=-2,axis2=-1)/n
    w = (np.arange(5)[:,None]-np.arange(5)[None,:])**2
    return np.stack([po,(po-pe)/(1-pe),1-(c*w).sum(axis=(-2,-1))/(expected*w).sum(axis=(-2,-1))],axis=-1)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--input',required=True); ap.add_argument('--output',required=True)
    ap.add_argument('--replicates',type=int,default=5000);ap.add_argument('--seed',type=int,default=20261101)
    a=ap.parse_args(); source=Path(a.input); out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    df=pd.read_excel(source,sheet_name='Ratings').dropna(axis=1,how='all')
    assert list(df.columns)==['Case_ID','Cohort','M.P.','P.G.','Consensus']
    assert len(df)==754 and df.Case_ID.is_unique and not df.isna().any().any()
    for col in ['M.P.','P.G.','Consensus']:
        assert df[col].isin(range(5)).all()
        df[col]=df[col].astype(int)
    expected={'Lodz':[145,176,129,107,46],'Konskie':[37,44,32,27,11]}
    assert set(df.Cohort)==set(expected)
    for cohort,counts in expected.items():
        assert df[df.Cohort==cohort].Consensus.value_counts().reindex(range(5),fill_value=0).tolist()==counts
    df.to_csv(out/'reader_ratings.csv',index=False)
    rng=np.random.default_rng(a.seed); boot_mats={}; mats={}; rows=[]; checks=[]
    for cohort in ['Lodz','Konskie']:
        sub=df[df.Cohort==cohort];x=sub['M.P.'].to_numpy();y=sub['P.G.'].to_numpy();n=len(sub)
        code=5*x+y;c=np.bincount(code,minlength=25).reshape(5,5);mats[cohort]=c
        # Each replicate samples whole patient pairs; these counts are exactly
        # distributed as resampling observed pairs with replacement.
        bm=rng.multinomial(n,c.ravel()/n,size=a.replicates).reshape(-1,5,5)
        boot_mats[cohort]=bm
    mats['Pooled']=mats['Lodz']+mats['Konskie']
    boot_mats['Pooled']=boot_mats['Lodz']+boot_mats['Konskie']
    for cohort in ['Lodz','Konskie','Pooled']:
        sub=df if cohort=='Pooled' else df[df.Cohort==cohort]
        c=mats[cohort]; point=scores(c); samples=scores(boot_mats[cohort]); valid=np.isfinite(samples).all(axis=1)
        assert valid.all()
        lo,hi=np.percentile(samples,[2.5,97.5],axis=0)
        row={'cohort':cohort,'n':len(sub),'exact_n':int(np.trace(c)), 'adjacent_disagreement_n':int((np.abs(sub['M.P.']-sub['P.G.'])==1).sum()),'disagreement_gt1_n':int((np.abs(sub['M.P.']-sub['P.G.'])>1).sum()),'valid_bootstrap_replicates':int(valid.sum())}
        for j,name in enumerate(['exact_agreement','unweighted_kappa','quadratic_weighted_kappa']):
            row.update({name:float(point[j]),name+'_ci_low':float(lo[j]),name+'_ci_high':float(hi[j])})
        rows.append(row)
        x=sub['M.P.'].to_numpy();y=sub['P.G.'].to_numpy()
        assert np.array_equal(c,confusion_matrix(x,y,labels=list(range(5))))
        assert np.allclose(point,[np.mean(x==y),cohen_kappa_score(x,y,labels=list(range(5))),cohen_kappa_score(x,y,labels=list(range(5)),weights='quadratic')],atol=1e-12)
        checks.append({'cohort':cohort,'independent_sklearn_crosscheck':'passed','matrix_total':int(c.sum())})
        pd.DataFrame(c,index=pd.Index(range(5),name='MP_grade'),columns=[f'PG_grade_{i}' for i in range(5)]).to_csv(out/f'confusion_matrix_{cohort}.csv')
        np.save(out/f'bootstrap_{cohort}.npy',samples)
    result=pd.DataFrame(rows);result.to_csv(out/'reader_agreement.csv',index=False)
    grade=[]
    for cohort in ['Lodz','Konskie','Pooled']:
        sub=df if cohort=='Pooled' else df[df.Cohort==cohort]
        for g in range(5):
            z=sub[sub.Consensus==g];grade.append({'cohort':cohort,'consensus_grade':g,'n':len(z),'exact_n':int((z['M.P.']==z['P.G.']).sum()),'exact_agreement':float((z['M.P.']==z['P.G.']).mean())})
    pd.DataFrame(grade).to_csv(out/'agreement_by_consensus_grade.csv',index=False)
    metadata={'source_filename':source.name,'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'author_confirmation':'Author confirmed on 2026-11-01 that M.P. and P.G. are actual independent grades recorded before consensus. This is author-reported provenance, not an independent source-record audit.','analysis_status':'post hoc','bootstrap_replicates':a.replicates,'bootstrap_seed':a.seed,'bootstrap_method':'Paired patient resampling within centre; pooled estimates preserve centre sample sizes 603 and 151. Percentile 95% intervals. Fixed five-category support 0-4.','software':{'python':sys.version.split()[0],'numpy':np.__version__,'pandas':pd.__version__},'model_comparison':'Not performed: no verified case-ID to image-path crosswalk supplied; no prediction or consensus label changed.','results':rows,'checks':checks}
    (out/'summary.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    print(result.to_string(index=False))

if __name__=='__main__': main()
