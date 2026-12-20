"""Post hoc silhouette controls. Input: the author's final PNG archive.

No radiographic intensities enter classifier features. Do not use this audit
to claim that a previously trained radiograph model relies on crop contours.
"""
from __future__ import annotations
import argparse, hashlib, io, json, pickle, platform, sys, time, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as ndi
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.svm import SVC
from sklearn.metrics import cohen_kappa_score
import sklearn, scipy, PIL
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

CLASSES = np.arange(5)
CS = (0.01, 0.1, 1.0, 10.0, 100.0)
GAMMA_MULTIPLIERS = (0.1, 1.0, 10.0)

def silhouette(rgb, threshold=250):
    """Largest 8-connected non-white component, with all interior holes filled."""
    arr=np.asarray(rgb, dtype=np.uint8)
    components,n=ndi.label(arr.min(axis=2)<threshold,structure=np.ones((3,3)))
    if n==0:raise ValueError('Image contains no recoverable foreground')
    counts=np.bincount(components.ravel());counts[0]=0
    return ndi.binary_fill_holes(components==int(counts.argmax()))

def geometry(mask):
    y,x=np.nonzero(mask);h,w=mask.shape
    bw=x.max()-x.min()+1;bh=y.max()-y.min()+1
    xx=x/w;yy=y/h
    vx=float(np.var(xx));vy=float(np.var(yy))
    cv=float(np.mean((xx-xx.mean())*(yy-yy.mean())))
    eig=np.linalg.eigvalsh(np.array([[vx,cv],[cv,vy]]))
    boundary=mask & ~ndi.binary_erosion(mask,structure=np.ones((3,3)),border_value=0)
    return np.array([mask.mean(),bw/w,bh/h,bw/bh,
        (x.min()+x.max())/(2*w),(y.min()+y.max())/(2*h),
        xx.mean(),yy.mean(),np.sqrt(vx),np.sqrt(vy),cv,
        len(x)/(bw*bh),boundary.sum()/mask.sum(),eig[0],eig[1]],dtype=np.float64)

GEOMETRY_NAMES=['area_fraction','bbox_width_fraction','bbox_height_fraction',
    'bbox_aspect_ratio','bbox_centre_x','bbox_centre_y','centroid_x','centroid_y',
    'std_x','std_y','covariance_xy','bbox_fill_fraction','boundary_pixel_fraction',
    'coordinate_covariance_eigenvalue_min','coordinate_covariance_eigenvalue_max']

def metrics(y,p):
    cm=np.bincount(np.asarray(y)*5+np.asarray(p),minlength=25).reshape(5,5)
    n=cm.sum();t=cm.sum(axis=1);q=cm.sum(axis=0);diag=np.diag(cm)
    if n==0:raise ValueError('Empty sample')
    recall=np.divide(diag,t,out=np.full(5,np.nan),where=t>0)
    f1=np.divide(2*diag,t+q,out=np.zeros(5,dtype=float),where=(t+q)>0)
    weights=(CLASSES[:,None]-CLASSES[None,:])**2
    observed=float((weights*cm).sum()/n)
    expected=float((weights*np.outer(t,q)).sum()/(n*n))
    return dict(QWK=float(1-observed/expected) if expected else np.nan,
        accuracy=float(diag.sum()/n),balanced_accuracy=float(np.nanmean(recall)),
        macro_F1=float(np.mean(f1)),MAE=float(np.mean(np.abs(np.asarray(y)-np.asarray(p)))))

def validate_helpers():
    # A texture change within the same contour must not alter any model input.
    m=np.zeros((80,80),bool);m[15:65,25:55]=True
    a=np.full((80,80,3),255,np.uint8);b=a.copy()
    a[m]=50;b[m]=np.random.default_rng(42).integers(0,240,(m.sum(),3),dtype=np.uint8)
    a[30:40,35:45]=255  # internal white anatomy must be filled, not encoded
    assert np.array_equal(silhouette(a),silhouette(b))
    assert np.array_equal(geometry(silhouette(a)),geometry(silhouette(b)))
    rng=np.random.default_rng(71)
    for _ in range(20):
        y=rng.integers(0,5,151);p=rng.integers(0,5,151)
        assert abs(metrics(y,p)['QWK']-cohen_kappa_score(y,p,labels=CLASSES,weights='quadratic'))<1e-12

def freeze_control(X,y,split,out,name,standardise):
    tr=np.flatnonzero(split=='train');va=np.flatnonzero(split=='val')
    scaler=StandardScaler().fit(X[tr]) if standardise else None
    Z=scaler.transform(X) if scaler is not None else X.astype(np.float64)
    base_gamma=1.0/(Z.shape[1]*float(Z[tr].var()))
    dtr=euclidean_distances(Z[tr],Z[tr],squared=True)
    dva=euclidean_distances(Z[va],Z[tr],squared=True)
    trials=[];best=None
    for multiplier in GAMMA_MULTIPLIERS:
        gamma=base_gamma*multiplier
        ktr=np.exp(-gamma*np.maximum(dtr,0));kva=np.exp(-gamma*np.maximum(dva,0))
        for C in CS:
            model=SVC(C=C,kernel='precomputed',class_weight=None,probability=False)
            model.fit(ktr,y[tr]);p=model.predict(kva);m=metrics(y[va],p)
            row=dict(model=name,C=C,gamma=gamma,gamma_multiplier=multiplier,**m)
            trials.append(row)
            rank=(m['QWK'],m['accuracy'],-C,-multiplier)
            if best is None or rank>best[0]:best=(rank,model,row)
    pd.DataFrame(trials).to_csv(out/f'{name}_validation_grid.csv',index=False)
    bundle=dict(model=best[1],settings=best[2],scaler=scaler,training_features=Z[tr])
    file=out/f'{name}_frozen.pkl';file.write_bytes(pickle.dumps(bundle))
    digest=hashlib.sha256(file.read_bytes()).hexdigest()
    print(f'Frozen {name}: validation QWK={best[2]["QWK"]:.3f}',flush=True)
    return bundle,Z,digest

def main(argv=None):
    parser=argparse.ArgumentParser()
    parser.add_argument('--archive',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--reference-manifest',type=Path)
    parser.add_argument('--bootstrap',type=int,default=2000)
    parser.add_argument('--permutations',type=int,default=9999)
    args=parser.parse_args(argv)
    validate_helpers();out=args.output;out.mkdir(parents=True,exist_ok=True)
    protocol=dict(analysis='post hoc shape-only classifier controls',white_threshold=250,
        foreground='largest 8-connected non-white component; interior holes filled',
        features_primary='64 by 64 silhouette occupancy map; no intensity features',
        features_secondary=GEOMETRY_NAMES,
        classifier='RBF support vector classifier, no class weights, no probability fitting',
        Cs=CS,gamma_multipliers=GAMMA_MULTIPLIERS,
        fit_split='train only; no train+val refit',selection='validation QWK; ties accuracy then smaller C then smaller gamma multiplier',
        primary_endpoint='test QWK of silhouette-map classifier',
        secondary_endpoints=['accuracy','balanced_accuracy','macro_F1','MAE'],
        bootstrap='paired ordinary test-image percentile bootstrap, conditional on fitted models',
        permutations='fixed-prediction test-label permutation; one-sided QWK association test, not refitting',
        interpretation='information in recovered silhouette; not a causal test of the original YOLO or DenseNet',
        patient_assumption='one image per patient, as reported by the authors; not verified by image hashes',
        split_provenance='provided archive split retained; this analysis does not establish its selection history or institutional provenance',
        mask_limitation='mask recovered from PNG whiteness, not an independently stored original manual contour; whole foreground silhouette includes size and position',
        bootstrap_replicates=args.bootstrap,permutation_replicates=args.permutations,analysis_seed=20261101)
    (out/'protocol_before_test.json').write_text(json.dumps(protocol,indent=2))
    archive_hash=hashlib.sha256(args.archive.read_bytes()).hexdigest()
    records=[];maps=[];geoms=[];previews=[];all_masks=[]
    with zipfile.ZipFile(args.archive) as z:
        names=sorted(n for n in z.namelist() if Path(n).suffix.lower()=='.png' and not n.startswith('__MACOSX/'))
        for i,n in enumerate(names):
            parts=Path(n).parts;split=parts[-3];grade=int(parts[-2].split()[-1])
            if split not in ('train','val','test') or grade not in CLASSES:raise ValueError(n)
            data=z.read(n);image=Image.open(io.BytesIO(data)).convert('RGB')
            if image.size!=(640,640):raise ValueError(f'Unexpected canvas size: {n}')
            mask=silhouette(image);g=geometry(mask)
            map64=np.asarray(Image.fromarray(mask.astype(np.uint8)*255).resize((64,64),Image.Resampling.BOX),dtype=np.float32)/255
            records.append(dict(path='/'.join(parts[-3:]),archive_path=n,split=split,grade=grade,
                source_sha256=hashlib.sha256(data).hexdigest(),mask_sha256=hashlib.sha256(mask.astype(np.uint8).tobytes()).hexdigest(),
                mask_area_fraction=float(mask.mean()),mask_qc_flag=bool(mask.mean()<0.005 or mask.mean()>0.90)))
            maps.append(map64.ravel());geoms.append(g);all_masks.append(mask)
            if split=='train' and sum(a[0]==grade for a in previews)<3:previews.append((grade,np.asarray(image),mask))
            if (i+1)%150==0:print(f'Masks {i+1}/{len(names)}',flush=True)
    df=pd.DataFrame(records)
    expected={'train':490,'val':113,'test':151}
    if df.split.value_counts().to_dict()!=expected:raise ValueError('Dataset counts differ from 490/113/151')
    if df.source_sha256.nunique()!=len(df):raise ValueError('Duplicate source files in archive')
    reference_match=None
    if args.reference_manifest:
        ref=pd.read_csv(args.reference_manifest)
        joined=df.merge(ref[['source_sha256','split','grade']],on='source_sha256',validate='one_to_one',suffixes=('','_reference'))
        reference_match=bool(len(joined)==754 and (joined.split==joined.split_reference).all() and (joined.grade==joined.grade_reference).all())
        if not reference_match:raise ValueError('Image hashes, labels or splits differ from original experiment manifest')
    df.to_csv(out/'image_and_mask_manifest.csv',index=False)
    pd.DataFrame(geoms,columns=GEOMETRY_NAMES).assign(path=df.path).to_csv(out/'shape_geometry.csv',index=False)
    np.savez_compressed(out/'silhouette_maps_64.npz',X=np.array(maps),y=df.grade.values,split=df.split.values.astype(str))
    fig,axs=plt.subplots(5,6,figsize=(12,12))
    for grade in CLASSES:
        for j,(_,image,mask) in enumerate([a for a in previews if a[0]==grade]):
            axs[grade,j*2].imshow(image);axs[grade,j*2+1].imshow(mask,cmap='gray',vmin=0,vmax=1)
            axs[grade,j*2].set_title(f'Grade {grade}: input');axs[grade,j*2+1].set_title('Recovered silhouette')
    for ax in axs.flat:ax.axis('off')
    fig.tight_layout();fig.savefig(out/'mask_quality_train_only.png',dpi=170);plt.close(fig)
    # All silhouettes can be reviewed without exposing radiographic textures.
    for start in range(0,len(all_masks),80):
        fig,axs=plt.subplots(8,10,figsize=(12,10))
        for j,ax in enumerate(axs.flat):
            if start+j<len(all_masks):
                ax.imshow(all_masks[start+j],cmap='gray',vmin=0,vmax=1)
                ax.set_title(f'{start+j:03d}',fontsize=7)
            ax.axis('off')
        fig.tight_layout();fig.savefig(out/f'all_masks_{start:03d}.png',dpi=110);plt.close(fig)
    split=df.split.values;y=df.grade.to_numpy();te=np.flatnonzero(split=='test');tr=np.flatnonzero(split=='train')
    controls={};selection={}
    for name,X,std in [('silhouette_map_SVM',np.array(maps),False),('morphometry_SVM',np.array(geoms),True)]:
        bundle,Z,digest=freeze_control(X,y,split,out,name,std)
        controls[name]=(bundle,Z);selection[name]=dict(**bundle['settings'],checkpoint_sha256=digest)
    # Both models frozen and documented before any test-score calculation.
    (out/'frozen_selection_before_test.json').write_text(json.dumps(selection,indent=2))
    predictions={}
    for name,(bundle,Z) in controls.items():
        distance=euclidean_distances(Z[te],bundle['training_features'],squared=True)
        kernel=np.exp(-bundle['settings']['gamma']*np.maximum(distance,0))
        predictions[name]=bundle['model'].predict(kernel).astype(int)
    majority=int(np.bincount(y[tr],minlength=5).argmax())
    predictions['majority_train_baseline']=np.full(len(te),majority)
    yt=y[te];estimates={name:metrics(yt,p) for name,p in predictions.items()}
    result_df=df.iloc[te][['path','source_sha256','grade']].copy()
    for name,p in predictions.items():result_df[name]=p
    result_df.to_csv(out/'test_predictions.csv',index=False)
    rng=np.random.default_rng(20261101)
    boot={name:[] for name in predictions}
    for _ in range(args.bootstrap):
        idx=rng.integers(0,len(te),len(te))
        for name,p in predictions.items():boot[name].append(metrics(yt[idx],p[idx]))
    rows=[]
    for name,point in estimates.items():
        frame=pd.DataFrame(boot[name]);frame.to_csv(out/f'{name}_patient_bootstrap.csv',index=False)
        for metric,value in point.items():
            lo,hi=np.nanquantile(frame[metric],[.025,.975])
            rows.append(dict(model=name,metric=metric,estimate=value,CI_low=float(lo),CI_high=float(hi)))
    pd.DataFrame(rows).to_csv(out/'test_metrics_95CI.csv',index=False)
    differences=[]
    for name in controls:
        for metric in estimates[name]:
            diff=np.array([a[metric]-b[metric] for a,b in zip(boot[name],boot['majority_train_baseline'])])
            lo,hi=np.nanquantile(diff,[.025,.975])
            differences.append(dict(model=name,metric=metric,difference=estimates[name][metric]-estimates['majority_train_baseline'][metric],CI_low=float(lo),CI_high=float(hi)))
    pd.DataFrame(differences).to_csv(out/'paired_difference_vs_majority_95CI.csv',index=False)
    rng=np.random.default_rng(20261102)
    null={name:[] for name in controls}
    for _ in range(args.permutations):
        yp=rng.permutation(yt)
        for name in controls:null[name].append(metrics(yp,predictions[name])['QWK'])
    pvalues={name:float((1+np.count_nonzero(np.array(vals)>=estimates[name]['QWK']))/(args.permutations+1)) for name,vals in null.items()}
    pd.DataFrame(null).to_csv(out/'test_label_permutation_QWK.csv',index=False)
    summary=dict(archive_sha256=archive_hash,n_images=len(df),split_counts=expected,
        matching_original_experiment_manifest=reference_match,mask_qc_flags=int(df.mask_qc_flag.sum()),
        estimates=estimates,permutation_P_QWK_one_sided=pvalues,
        primary_control='silhouette_map_SVM',secondary_control='morphometry_SVM',
        multiplicity='Only primary silhouette-map QWK test is primary; secondary morphometry test exploratory',
        main_radiograph_networks_retrained=False,model_selection=selection,protocol=protocol,
        environment=dict(python=sys.version,platform=platform.platform(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,Pillow=PIL.__version__))
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for ax,(name,p) in zip(axes,predictions.items()):
        cm=np.bincount(yt*5+p,minlength=25).reshape(5,5)
        ax.imshow(cm,cmap='Blues',vmin=0,vmax=max(1,cm.max()))
        for i in CLASSES:
            for j in CLASSES:ax.text(j,i,str(cm[i,j]),ha='center',va='center')
        ax.set(xticks=CLASSES,yticks=CLASSES,xlabel='Predicted grade',ylabel='Consensus grade',title=name.replace('_',' '))
    fig.tight_layout();fig.savefig(out/'shape_only_confusion_matrices.png',dpi=220);plt.close(fig)
    print(json.dumps({'estimates':estimates,'permutation_P':pvalues,'mask_qc_flags':summary['mask_qc_flags']},indent=2),flush=True)
    return summary

if __name__=='__main__':main()
