"""Additional descriptive grade-specific slopes, explored after the pooled analysis.
No hypothesis tests or model selection. The intervals condition on the five fitted runs.
"""
from pathlib import Path
import numpy as np
import pandas as pd

def main():
    r=Path(__file__).resolve().parent/'results'
    d=pd.read_csv(r/'joined_test_geometry_predictions.csv');rows=[];rng=np.random.default_rng(20261105)
    for arch in ['YOLO26x','DenseNet121']:
        for grade,t in d.groupby('grade'):
            a=t.area_fraction.to_numpy();p=t[[f'{arch}_seed{s}_error' for s in range(1,6)]].to_numpy()
            ac=a-a.mean();e=p-p.mean(0);sl=.1*(ac@e)/(ac@ac);boot=[]
            for _ in range(5000):
                idx=rng.integers(0,len(t),len(t));x=a[idx]-a[idx].mean();z=p[idx]-p[idx].mean(0)
                boot.append((.1*(x@z)/(x@x)).mean())
            lo,hi=np.quantile(boot,[.025,.975])
            rows.append(dict(architecture=arch,grade=grade,n=len(t),mean_slope_per_0_10=sl.mean(),patient_only_CI_low=lo,patient_only_CI_high=hi,per_run_min=sl.min(),per_run_max=sl.max()))
    pd.DataFrame(rows).to_csv(r/'descriptive_grade_specific_slopes.csv',index=False)

if __name__=='__main__': main()
