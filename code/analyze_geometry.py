"""Post hoc geometry associations in ten fixed neural-network runs.
Run from this directory: python analyze_geometry.py --analysis-root .. --output results
Only saved grades and geometry are used; there is no training, new inference or selection.
"""
from pathlib import Path
import argparse, hashlib, json, platform
import numpy as np
import pandas as pd
import scipy
from scipy.stats import rankdata

def centre(x, y):
    x=np.asarray(x,float).copy()
    for g in np.unique(y):
        m=y==g; x[m]-=x[m].mean(axis=0)
    return x

def adjusted_rank(x,z,y):
    a=centre(rankdata(x,axis=0),y); b=centre(rankdata(z,axis=0),y)
    if a.ndim==1:a=a[:,None]
    if b.ndim==1:b=b[:,None]
    den=np.sqrt((a*a).sum(axis=0)*(b*b).sum(axis=0))
    return np.divide((a*b).sum(axis=0),den,out=np.full(den.shape,np.nan),where=den>0)

def slopes(x,e,y):
    a=centre(x,y); b=centre(e,y)
    return .10*(a@b)/(a@a)

def phi(a,b,y):
    a=centre(a,y);b=centre(b,y)
    den=np.sqrt((a*a).sum(axis=0)*(b*b).sum(axis=0))
    return np.divide((a*b).sum(axis=0),den,out=np.full(np.shape(den),np.nan),where=den>0)

def kappa(a,b):
    a=np.asarray(a);b=np.asarray(b)
    # Binary or signed-error categories; fixed category set prevents zero-count drift.
    cats=[-1,0,1] if ((a<0).any() or (b<0).any()) else [0,1]
    obs=np.mean(a==b);chance=sum(np.mean(a==g)*np.mean(b==g) for g in cats)
    return (obs-chance)/(1-chance) if chance<1 else np.nan

def holm(p):
    p=np.asarray(p);order=np.argsort(p);out=np.empty(len(p));v=0.
    for j,k in enumerate(order):v=max(v,(len(p)-j)*p[k]);out[k]=min(v,1.)
    return out

def ci(a):return np.nanquantile(a,[.025,.975],axis=0)

def main(root,out,B=5000,P=9999):
    out.mkdir(parents=True,exist_ok=True)
    paths={
      'geometry':root/'qims_silhouette_controls/results/shape_geometry.csv',
      'mask_manifest':root/'qims_silhouette_controls/results/image_and_mask_manifest.csv',
      'svm_predictions':root/'qims_silhouette_controls/results/test_predictions.csv',
      'network_predictions':root/'qims_steps_1_3/binary_predictions.csv',
      'independent_network_export':root/'qims_training_stability/per_case_stability.csv'}
    geom=pd.read_csv(paths['geometry']); geom['split']=geom.path.str.split('/').str[0]
    geom['grade']=geom.path.str.extract(r'grade (\d)').astype(int)
    full_manifest=pd.read_csv(paths['mask_manifest'])
    svm=pd.read_csv(paths['svm_predictions']).sort_values('path').reset_index(drop=True)
    t=geom[geom.split=='test'].sort_values('path').reset_index(drop=True)
    assert len(t)==151 and t.path.is_unique and t.path.tolist()==svm.path.tolist()
    assert np.array_equal(t.grade,svm.grade)
    assert len(geom)==754
    b=pd.read_csv(paths['network_predictions']); stability=pd.read_csv(paths['independent_network_export'])
    keys=[];pred=[]
    for arch in ['YOLO26x','DenseNet121']:
        ss=stability[stability.architecture==arch].sort_values('path')
        assert ss.path.tolist()==t.path.tolist() and np.array_equal(ss.grade,t.grade)
        for seed in range(1,6):
            d=b[(b.architecture==arch)&(b.seed==seed)].sort_values('path')
            assert len(d)==151 and d.path.tolist()==t.path.tolist()
            assert np.array_equal(d.grade,t.grade)
            assert d.prediction.tolist()==ss[f'prediction_seed_{seed}'].tolist()
            keys.append((arch,seed));pred.append(d.prediction.to_numpy(int))
    pred=np.stack(pred,axis=1);y=t.grade.to_numpy(int);err=pred-y[:,None]
    area=t.area_fraction.to_numpy();width=t.bbox_width_fraction.to_numpy()
    groups=[np.flatnonzero(y==g) for g in range(5)]
    slope=slopes(area,err,y);rho=adjusted_rank(area,err,y)
    wslope=slopes(width,err,y);wrho=adjusted_rank(width,err,y)
    bs=np.zeros((B,10));br=np.zeros((B,10));bw=np.zeros((B,10));bwr=np.zeros((B,10));combined=np.zeros((B,2))
    controls=['silhouette_map_SVM','morphometry_SVM']
    k=np.zeros((10,2));sr=np.zeros((10,2));ph=np.zeros((10,2))
    bk=np.zeros((B,10,2));bph=np.zeros((B,10,2));bsr=np.zeros((B,10,2))
    over=(err>0).astype(float);se=np.stack([svm[c].to_numpy(int)-y for c in controls],axis=1);so=(se>0).astype(float)
    for c in range(2):
        ph[:,c]=phi(over,so[:,c,None],y);sr[:,c]=adjusted_rank(err,se[:,c,None],y)
        for j in range(10):k[j,c]=kappa(over[:,j],so[:,c])
    rng=np.random.default_rng(20261103)
    for bidx in range(B):
        idx=np.concatenate([rng.choice(g,len(g),replace=True) for g in groups]);yy=y[idx]
        bs[bidx]=slopes(area[idx],err[idx],yy);br[bidx]=adjusted_rank(area[idx],err[idx],yy)
        bw[bidx]=slopes(width[idx],err[idx],yy);bwr[bidx]=adjusted_rank(width[idx],err[idx],yy)
        for a in range(2):combined[bidx,a]=bs[bidx,a*5+rng.integers(0,5,5)].mean()
        for c in range(2):
            bph[bidx,:,c]=phi(over[idx],so[idx,c,None],yy);bsr[bidx,:,c]=adjusted_rank(err[idx],se[idx,c,None],yy)
            for j in range(10):bk[bidx,j,c]=kappa(over[idx,j],so[idx,c])
    print('Bootstrap complete',flush=True)
    rng=np.random.default_rng(20261104);perm_s=np.zeros((P,10));perm_r=np.zeros((P,10));perm_ph=np.zeros((P,10,2))
    for p in range(P):
        idx=np.arange(151)
        for g in groups:idx[g]=rng.permutation(g)
        perm_s[p]=slopes(area[idx],err,y);perm_r[p]=adjusted_rank(area[idx],err,y)
        for c in range(2):perm_ph[p,:,c]=phi(over,so[idx,c,None],y)
    def p2(null,obs):return (1+(np.abs(null)>=np.abs(obs)-1e-14).sum(axis=0))/(len(null)+1)
    ps=p2(perm_s,slope);pr=p2(perm_r,rho);pp=p2(perm_ph,ph)
    low,high=ci(bs);rl,rh=ci(br);wl,wh=ci(bw);wrl,wrh=ci(bwr)
    rows=[]
    for j,(arch,seed) in enumerate(keys):
        rows.append(dict(architecture=arch,seed=seed,n=151,area_slope_per_0_10=slope[j],slope_CI_low=low[j],slope_CI_high=high[j],
          slope_P=ps[j],slope_P_Holm=holm(ps)[j],adjusted_rank_r=rho[j],rank_CI_low=rl[j],rank_CI_high=rh[j],rank_P=pr[j],rank_P_Holm=holm(pr)[j],
          width_slope_per_0_10=wslope[j],width_slope_CI_low=wl[j],width_slope_CI_high=wh[j],width_adjusted_rank_r=wrho[j],width_rank_CI_low=wrl[j],width_rank_CI_high=wrh[j]))
    run_df=pd.DataFrame(rows);run_df.to_csv(out/'per_run_geometry_associations.csv',index=False)
    means=slope.reshape(2,5).mean(axis=1);pm=p2(perm_s.reshape(P,2,5).mean(axis=2),means);cl,ch=ci(combined);pl,pu=ci(bs.reshape(B,2,5).mean(axis=2))
    arch_df=pd.DataFrame([dict(architecture=a,n_patients=151,n_runs=5,mean_area_slope_per_0_10=means[j],combined_CI_low=cl[j],combined_CI_high=ch[j],patient_only_CI_low=pl[j],patient_only_CI_high=pu[j],conditional_permutation_P=pm[j],P_Holm_2=holm(pm)[j],mean_adjusted_rank_r=rho[j*5:j*5+5].mean()) for j,a in enumerate(['YOLO26x','DenseNet121'])]);arch_df.to_csv(out/'architecture_mean_area_slopes.csv',index=False)
    assoc=[];kl,kh=ci(bk);ql,qh=ci(bph);sl,sh=ci(bsr);adjp=holm(pp.ravel()).reshape(10,2)
    for j,(arch,seed) in enumerate(keys):
        for c,control in enumerate(controls):
            a=over[:,j].astype(bool);z=so[:,c].astype(bool);both=(err[:,j]!=0)&(se[:,c]!=0)
            assoc.append(dict(architecture=arch,seed=seed,control=control,n=151,
              both_over=int((a&z).sum()),network_only_over=int((a&~z).sum()),svm_only_over=int((~a&z).sum()),neither_over=int((~a&~z).sum()),
              over_agreement=np.mean(a==z),over_kappa=k[j,c],kappa_CI_low=kl[j,c],kappa_CI_high=kh[j,c],
              grade_adjusted_over_phi=ph[j,c],phi_CI_low=ql[j,c],phi_CI_high=qh[j,c],grade_adjusted_over_P=pp[j,c],over_P_Holm_20=adjp[j,c],
              grade_adjusted_signed_error_rank_r=sr[j,c],error_rank_CI_low=sl[j,c],error_rank_CI_high=sh[j,c],
              both_wrong=int(both.sum()),same_error_direction_both_wrong=int((np.sign(err[:,j][both])==np.sign(se[:,c][both])).sum()),
              three_category_agreement=np.mean(np.sign(err[:,j])==np.sign(se[:,c])),three_category_kappa=kappa(np.sign(err[:,j]),np.sign(se[:,c]))))
    assoc_df=pd.DataFrame(assoc);assoc_df.to_csv(out/'network_silhouette_error_agreement.csv',index=False)
    by=[]
    for split in ['train','val','test','all']:
        g=geom if split=='all' else geom[geom.split==split]
        for grade,ss in g.groupby('grade'):
            by.append(dict(split=split,grade=grade,n=len(ss),area_mean=ss.area_fraction.mean(),area_SD=ss.area_fraction.std(ddof=1),area_median=ss.area_fraction.median(),width_mean=ss.bbox_width_fraction.mean(),width_SD=ss.bbox_width_fraction.std(ddof=1)))
    pd.DataFrame(by).to_csv(out/'geometry_by_split_and_grade.csv',index=False)
    joined=t.copy()
    for j,(a,s) in enumerate(keys):joined[f'{a}_seed{s}_prediction']=pred[:,j];joined[f'{a}_seed{s}_error']=err[:,j]
    for c in controls:joined[c]=svm[c]
    joined.to_csv(out/'joined_test_geometry_predictions.csv',index=False)
    np.savez_compressed(out/'resampling_distributions.npz',bootstrap_slopes=bs,bootstrap_ranks=br,bootstrap_width_slopes=bw,bootstrap_combined_means=combined,permutation_slopes=perm_s,permutation_ranks=perm_r,bootstrap_over_kappa=bk,bootstrap_over_phi=bph,permutation_over_phi=perm_ph)
    versions=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__)
    summary=dict(versions=versions,bootstrap_replicates=B,permutations=P,bootstrap_seed=20261103,permutation_seed=20261104,
      source_sha256={k:hashlib.sha256(v.read_bytes()).hexdigest() for k,v in paths.items()},n_test=151,n_predictions=1510,
      original_predictions_crosschecked_against_stability_export=True,all_labels_and_paths_match=True,
      combined_intervals='stratified patients plus resampled runs; marginal percentile 95% intervals',
      no_new_neural_inference_or_training=True,primary_mean_slopes=arch_df.to_dict('records'))
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    print(arch_df.to_string(index=False));print(run_df[['architecture','seed','area_slope_per_0_10','slope_CI_low','slope_CI_high','slope_P_Holm','adjusted_rank_r']].to_string(index=False))
    print(assoc_df[['architecture','seed','control','over_kappa','grade_adjusted_over_phi','over_P_Holm_20','grade_adjusted_signed_error_rank_r']].to_string(index=False))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--analysis-root',type=Path,default=Path(__file__).resolve().parent.parent);p.add_argument('--output',type=Path,default=Path(__file__).resolve().parent/'results');args=p.parse_args();main(args.analysis_root,args.output)
