"""Fit the MRI-only posterior-reference grader on expert training masks.

Cross-validation here tests feature/classifier feasibility with expert disc
geometry. It is not an end-to-end segmentation-plus-grading performance claim.
"""
import argparse,csv,json,hashlib
import importlib.metadata,platform
from collections import Counter
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
from .disc_pipeline import measurements,read_pair,FEATURES,VERSION
from .disc_grading_replication import grade_table,match_grades,evaluate


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args()
    private=args.output/'private';aggregate=args.output/'aggregate'
    private.mkdir(parents=True,exist_ok=True);aggregate.mkdir(parents=True,exist_ok=True)
    grades=grade_table(args.root/'radiological_gradings.csv')
    scans=list(csv.DictReader((args.root/'overview.csv').open(encoding='utf-8-sig')))
    scans=[r['new_file_name'] for r in scans if r['new_file_name'].endswith('_t2')]
    rows=[];excluded=[]
    def folder(name):
        base=args.root/name
        return base/name if (base/name).is_dir() else base
    for number,scan in enumerate(scans,1):
        image,mask,spacing,_=read_pair(folder('images')/(scan+'.mha'),folder('masks')/(scan+'.mha'))
        patient=str(int(scan.split('_')[0]));labels=[int(v) for v in np.unique(mask) if 201<=v<=225]
        mapping,_=match_grades(patient,grades[patient],labels)
        floor=float(np.nanmin(image))
        for label in sorted(set(labels)|set(mapping)):
            if label not in labels or mapping.get(label) is None:
                excluded.append('missing mask or grade');continue
            try:
                feature=measurements(image,mask==label,spacing,floor)
            except ValueError as exc:
                excluded.append(str(exc));continue
            rows.append(dict(patient=patient,scan=scan,mask_label=label,grade=mapping[label],**feature))
        if number%20==0 or number==len(scans):
            print(f'Measured {number}/{len(scans)} scans, {len(rows)} usable discs',flush=True)
    if len(scans)!=210:
        raise ValueError('Expected the complete 210-scan conventional-T2 cohort')
    summary,folds,predictions,_=evaluate(rows)
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    import joblib
    model=make_pipeline(StandardScaler(),LogisticRegression(C=1,class_weight='balanced',max_iter=5000))
    model.fit([[r[k] for k in FEATURES] for r in rows],[r['grade'] for r in rows])
    payload=dict(model=model,features=list(FEATURES),feature_protocol=VERSION,
                 training_patients=sorted({r['patient'] for r in rows}),
                 purpose='Research deployment grader; requires held-out predicted-mask evaluation')
    joblib.dump(payload,private/'disc_grader.joblib')
    for filename,data in [('disc_features.csv',rows),('out_of_fold_predictions.csv',predictions)]:
        with (private/filename).open('w',newline='',encoding='utf-8') as handle:
            writer=csv.DictWriter(handle,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
    summary.update(feature_protocol=VERSION,scope='expert-disc geometry, MRI-estimated posterior fluid ROI',
        end_to_end_validated=False,exclusions_by_reason=dict(Counter(excluded)),
        created_utc=datetime.now(timezone.utc).isoformat(),
        grader_sha256=hashlib.sha256((private/'disc_grader.joblib').read_bytes()).hexdigest())
    summary['software']={name:importlib.metadata.version(name) for name in
                         ('numpy','scipy','scikit-learn','SimpleITK','joblib')}
    summary['software']['python']=platform.python_version()
    (aggregate/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    (aggregate/'folds.json').write_text(json.dumps(folds,indent=2,allow_nan=False))
    print(json.dumps({k:summary[k] for k in ['patients','discs','accuracy','quadratic_weighted_kappa','end_to_end_validated']}),flush=True)


if __name__=='__main__':main()
