"""Post hoc descriptive stability of five fitted models, on one fixed external cohort.
Usage: python analyze_stability.py extracted_results output_dir
No ensemble classifier, thresholds, retraining or new predictions are produced.
"""
from pathlib import Path
import argparse,json,math
import pandas as pd
import numpy as np

def wilson(k,n):
    z=1.959963984540054;p=k/n;v=1+z*z/n
    c=(p+z*z/(2*n))/v;h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/v
    return c-h,c+h

def run(source,out):
    source,out=Path(source),Path(out);out.mkdir(parents=True,exist_ok=True)
    all_cases=[];summaries=[];grades=[];pairs=[];identity=None;truth=None
    for arch in ['YOLO26x','DenseNet121']:
        data=[pd.read_csv(source/f'{arch}_seed{s}/predictions_test.csv').sort_values('path').reset_index(drop=True) for s in range(1,6)]
        if identity is None:identity=data[0].path.tolist();truth=data[0].grade.to_numpy(int)
        for d in data:
            assert len(d)==151 and d.path.is_unique and d.path.tolist()==identity
            assert np.array_equal(truth,d.grade.to_numpy(int))
        p=np.stack([d.prediction.to_numpy(int) for d in data])
        votes=np.stack([(p==g).sum(0) for g in range(5)])
        ncorrect=(p==truth).sum(0);unanimous=votes.max(0)==5
        c=pd.DataFrame({'path':identity,'grade':truth,'architecture':arch,
            'correct_runs':ncorrect,'largest_same_grade_count':votes.max(0),
            'unanimous':unanimous,'unanimous_correct':unanimous&(ncorrect==5),
            'unanimous_wrong':unanimous&(ncorrect==0),'wrong_in_all_five':ncorrect==0,
            'binary_0_1_vs_2_4_unanimous':((p>=2).sum(0)==0)|((p>=2).sum(0)==5),
            'largest_prediction_gap':p.max(0)-p.min(0)})
        for i in range(5):c[f'prediction_seed_{i+1}']=p[i]
        all_cases.append(c)
        summary={'architecture':arch,'n_patients':len(c)}
        for k in ['unanimous','unanimous_correct','unanimous_wrong','wrong_in_all_five','binary_0_1_vs_2_4_unanimous']:
            n=int(c[k].sum());lo,hi=wilson(n,len(c));summary.update({k+'_n':n,k+'_fraction':n/len(c),k+'_Wilson_low':lo,k+'_Wilson_high':hi})
        summary['nonunanimous_n']=int((~unanimous).sum())
        summary['unanimous_subset_correct_fraction']=float(c.unanimous_correct.sum()/c.unanimous.sum())
        for k in range(6):summary[f'correct_in_{k}_runs_n']=int((ncorrect==k).sum())
        summaries.append(summary)
        for g in range(5):
            sub=c[c.grade==g]
            grades.append(dict(architecture=arch,grade=g,n=len(sub),unanimous=int(sub.unanimous.sum()),
                all_correct=int(sub.unanimous_correct.sum()),all_wrong=int(sub.wrong_in_all_five.sum()),same_wrong_grade_all_five=int(sub.unanimous_wrong.sum())))
        for i in range(5):
            for j in range(i+1,5):
                conf=np.zeros((5,5),int);np.add.at(conf,(p[i],p[j]),1)
                w=(np.arange(5)[:,None]-np.arange(5)[None,:])**2
                exp=np.outer(conf.sum(1),conf.sum(0))/len(c)
                pairs.append(dict(architecture=arch,seed_A=i+1,seed_B=j+1,n_disagree=int((p[i]!=p[j]).sum()),
                    agreement_fraction=float((p[i]==p[j]).mean()),QWK=float(1-(conf*w).sum()/(exp*w).sum())))
    pd.concat(all_cases,ignore_index=True).to_csv(out/'per_case_stability.csv',index=False)
    pd.DataFrame(summaries).to_csv(out/'stability_summary.csv',index=False)
    pd.DataFrame(grades).to_csv(out/'stability_by_grade.csv',index=False)
    pd.DataFrame(pairs).to_csv(out/'pairwise_training_agreement.csv',index=False)
    print(pd.DataFrame(summaries)[['architecture','n_patients','unanimous_n','unanimous_correct_n','unanimous_wrong_n','wrong_in_all_five_n','nonunanimous_n','binary_0_1_vs_2_4_unanimous_n']].to_string(index=False))
    print(pd.DataFrame(grades).to_string(index=False))
    # Different summaries partition cases, so overlap is explicit rather than summing incorrectly.
    for c in all_cases:
        assert c.unanimous.sum()==c.unanimous_correct.sum()+c.unanimous_wrong.sum()
        assert c.correct_runs.between(0,5).all()
    (out/'scope.json').write_text(json.dumps({'status':'post hoc descriptive analysis','patients':151,'runs_per_architecture':5,
        'scope':'Stability across five fitted training runs on one fixed split and cohort.',
        'not_measured':['inter-operator cropping reproducibility','background robustness','new-cohort generalisation','clinical utility of abstention'],
        'intervals':'Wilson intervals over patient-level indicators, conditional on the five fitted models. No inferential testing of pairwise training comparisons.'},indent=2))

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('source');a.add_argument('output');v=a.parse_args();run(v.source,v.output)
