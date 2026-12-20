"""Post hoc joint-level grade 0–1 vs 2–4; no retraining or threshold fitting.
Run: python analyze_binary.py /path/to/extracted/results /path/to/output
Requires numpy, pandas, scikit-learn. CSV paths identify images, not verified patient IDs.
One image per patient follows the authors' confirmation.
"""
from pathlib import Path
import argparse, json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

def run(source, output):
    source, output = Path(source), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    arches=['YOLO26x','DenseNet121']; records=[]; arrays={}; keys=None; grades=None; exported=[]
    for arch in arches:
        preds=[]
        for seed in range(1,6):
            d=pd.read_csv(source/f'{arch}_seed{seed}/predictions_test.csv').sort_values('path').reset_index(drop=True)
            assert len(d)==151 and d.path.is_unique
            if keys is None:keys=d.path.tolist();grades=d.grade.to_numpy(dtype=int)
            assert d.path.tolist()==keys and np.array_equal(d.grade,grades)
            prob=d[[f'p{i}' for i in range(5)]].to_numpy(float)
            assert np.isfinite(prob).all() and np.allclose(prob.sum(1),1,atol=1e-5)
            assert np.array_equal(prob.argmax(1),d.prediction)
            y=grades>=2;p=d.prediction.to_numpy(int)>=2;preds.append(p)
            tp=int((p&y).sum());tn=int((~p&~y).sum());fp=int((p&~y).sum());fn=int((~p&y).sum())
            records.append(dict(architecture=arch,seed=seed,TP=tp,TN=tn,FP=fp,FN=fn,
                sensitivity=tp/(tp+fn),specificity=tn/(tn+fp),accuracy=(tp+tn)/len(y),
                PPV=tp/(tp+fp),NPV=tn/(tn+fn),F1=2*tp/(2*tp+fp+fn),
                AUC_probability_sum=roc_auc_score(y,prob[:,2:].sum(1))))
            e=d[['path','grade','prediction']].copy();e['architecture']=arch;e['seed']=seed
            e['positive_probability']=prob[:,2:].sum(1);exported.append(e)
        arrays[arch]=np.array(preds)
    per=pd.DataFrame(records);per.to_csv(output/'binary_per_run.csv',index=False)
    pd.concat(exported,ignore_index=True).to_csv(output/'binary_predictions.csv',index=False)
    # Shared resampled patients, independently resampled fitted runs across architectures.
    rng=np.random.default_rng(1);B=2000;N=len(grades)
    weights=rng.multinomial(N,np.ones(N)/N,size=B)
    boot={};rows=[];y=(grades>=2)
    for arch in arches:
        p=arrays[arch];runw=rng.multinomial(5,np.ones(5)/5,size=B)
        counts={k:weights@v.T for k,v in {'TP':p&y,'TN':~p&~y,'FP':p&~y,'FN':~p&y}.items()}
        tp,tn,fp,fn=(counts[k] for k in ['TP','TN','FP','FN'])
        metrics=dict(sensitivity=tp/(tp+fn),specificity=tn/(tn+fp),accuracy=(tp+tn)/N,
                     PPV=tp/(tp+fp),NPV=tn/(tn+fn),F1=2*tp/(2*tp+fp+fn))
        boot[arch]={k:(v*runw).sum(1)/5 for k,v in metrics.items()}
        for k,v in boot[arch].items():
            vals=per.loc[per.architecture==arch,k]
            rows.append(dict(architecture=arch,metric=k,mean=vals.mean(),SD_between_runs=vals.std(ddof=1),
                             CI_low=np.quantile(v,.025),CI_high=np.quantile(v,.975),bootstraps=B,n_patients=N))
    pd.DataFrame(rows).to_csv(output/'binary_summary_95CI.csv',index=False)
    diff=[]
    for k in boot[arches[0]]:
        v=boot[arches[0]][k]-boot[arches[1]][k]
        diff.append(dict(metric=k,difference=per.loc[per.architecture==arches[0],k].mean()-per.loc[per.architecture==arches[1],k].mean(),
                         CI_low=np.quantile(v,.025),CI_high=np.quantile(v,.975)))
    pd.DataFrame(diff).to_csv(output/'binary_architecture_differences_95CI.csv',index=False)
    manifest=pd.read_csv(source/'image_manifest.csv')
    audit=dict(images=len(manifest),dimensions=manifest.groupby(['width','height']).size().reset_index(name='n').to_dict('records'),
               evaluation='Resize shorter edge to 640 then CenterCrop 640: with recorded 640x640 input dimensions there is no spatial truncation at evaluation.',
               limitation='Manifest dimensions do not certify complete joint coverage at the earlier manual preparation stage.',
               test_patients=N,positive_reference=int(y.sum()),negative_reference=int((~y).sum()),
               definition='Positive iff original 5-class argmax prediction >=2; AUC uses p2+p3+p4. No binary probability threshold chosen.',
               status='Post hoc secondary analysis. Not a patient-level modified New York classification. No ensemble. No retraining.')
    (output/'analysis_and_crop_audit.json').write_text(json.dumps(audit,indent=2))
    print(pd.DataFrame(rows).to_string(index=False))
    print('DIMENSIONS',audit['dimensions'])

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('source');a.add_argument('output');v=a.parse_args();run(v.source,v.output)
