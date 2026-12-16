"""Evaluate frozen B's SPIDER out-of-fold masks plus an MRI-only grader.

The B collect output must include folds.csv. Each fold's grader fits expert
training features from other patients only, then receives predicted regions
for held-out patients. Expert masks enter spatial matching/scoring only.
"""
import argparse,csv,json
from collections import Counter
from pathlib import Path
import numpy as np
from .disc_pipeline import FEATURES,VERSION,read_pair,predict_instances,matched_scores


def validate_fold_manifest(cases,rows):
    from .multidataset import assign_folds
    expected={c.source_id:int(f) for c,f in zip(cases,assign_folds(cases))}
    observed={}
    for r in rows:
        if r['dataset']!='spider':continue
        if r['name'] in observed:raise ValueError('Duplicate SPIDER prediction in fold manifest')
        observed[r['name']]=int(r['fold'])
    if observed!=expected:
        raise ValueError('Prediction fold manifest does not match frozen B patient folds')
    return expected


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--predictions',type=Path,required=True,help='spinebench-b-oof folder containing folds.csv')
    parser.add_argument('--features',type=Path,required=True,help='private/disc_features.csv from train_disc_pipeline')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    from .multidataset import spider_cases
    from .disc_grading_replication import grade_table,match_grades
    from .labelmaps import B_CLASSES
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import cohen_kappa_score
    cases,problems=spider_cases(args.root)
    if problems or len(cases)!=210:raise ValueError('Complete 210-patient source cohort required')
    with (args.predictions/'folds.csv').open(newline='') as handle:fold_rows=list(csv.DictReader(handle))
    fold_of=validate_fold_manifest(cases,fold_rows)
    for case in cases:
        if not (args.predictions/'spider'/(case.source_id+'.nii.gz')).is_file():
            raise FileNotFoundError('Incomplete B predictions; do not report a selected subset')
    with args.features.open(newline='') as handle:features=list(csv.DictReader(handle))
    if any(r.get('reference_roi')!='image_estimated_posterior' for r in features):
        raise ValueError('Use features from the MRI-only pipeline, not the expert-canal experiment')
    patient_fold={str(int(c.source_id.split('_')[0])):fold_of[c.source_id] for c in cases}
    if set(r['patient'] for r in features)!=set(patient_fold):
        raise ValueError('Feature cohort and prediction cohort differ')
    models={}
    for f in range(5):
        train=[r for r in features if patient_fold[r['patient']]!=f]
        model=make_pipeline(StandardScaler(),LogisticRegression(C=1,class_weight='balanced',max_iter=5000))
        model.fit([[float(r[k]) for k in FEATURES] for r in train],[int(r['grade']) for r in train])
        models[f]=dict(model=model,features=list(FEATURES),feature_protocol=VERSION)
    grades=grade_table(args.root/'radiological_gradings.csv')
    cm=np.zeros((5,6),int);per_scan=[];truth_all=[];pred_all=[];extra=0;matches=0
    disc_values=[v for v,n in enumerate(B_CLASSES) if n.startswith('disc_')]
    for number,case in enumerate(cases,1):
        predicted_path=args.predictions/'spider'/(case.source_id+'.nii.gz')
        image,predicted,spacing,_=read_pair(case.image,predicted_path)
        instances,records=predict_instances(image,predicted,spacing,disc_values,models[fold_of[case.source_id]])
        _,truth,_,_=read_pair(case.image,case.label)
        patient=str(int(case.source_id.split('_')[0]))
        values=[int(v) for v in np.unique(truth) if 201<=v<=225]
        mapping,_=match_grades(patient,grades[patient],values)
        mapping={v:g for v,g in mapping.items() if v in values and g is not None}
        result=matched_scores(truth,instances,mapping,records,spacing)
        matrix=np.array(result['confusion_5x6']);cm+=matrix;extra+=result['extra_predicted_instances'];matches+=result['matched_discs']
        for i in range(5):
            for j in range(5):
                truth_all += [i+1]*int(matrix[i,j]);pred_all += [j+1]*int(matrix[i,j])
        per_scan.append(dict(patient=patient,fold=fold_of[case.source_id],**result))
        if number%20==0 or number==len(cases):print(f'Evaluated {number}/{len(cases)} held-out predictions',flush=True)
    total=int(cm.sum());graded=int(cm[:,:5].sum())
    if total!=1454:raise ValueError('Reference count differs from the 1454-disc matched cohort')
    kappa=float(cohen_kappa_score(truth_all,pred_all,labels=[1,2,3,4,5],weights='quadratic')) if graded and len(set(truth_all))>1 else None
    summary=dict(patients=210,reference_discs=total,matched_discs=matches,graded_matches=graded,
        extra_predicted_instances=extra,grade_coverage=graded/total,
        exact_grade_accuracy_all_reference_discs=float(np.trace(cm[:,:5])/total),
        quadratic_kappa_matched_only=kappa,confusion_5x6=cm.tolist(),
        confusion_columns=[1,2,3,4,5,'missed_or_ungradable'],
        mean_disc_union_dice=float(np.mean([r['disc_union_dice'] for r in per_scan])),
        feature_protocol=VERSION,segmentation='frozen B; collect validation masks, fold manifest checked',
        classifier='one model per B fold; training on expert features of other patients only',
        patient_overlap=0,anatomical_lumbar_naming_validated=False)
    (args.output/'aggregate').mkdir(parents=True,exist_ok=True);(args.output/'private').mkdir(exist_ok=True)
    (args.output/'aggregate/summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    (args.output/'private/per_patient_results.json').write_text(json.dumps(per_scan,indent=2,allow_nan=False))
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
