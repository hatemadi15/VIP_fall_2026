"""MRI to predicted disc instances and Pfirrmann grades.

This new pipeline uses an image-estimated posterior fluid-reference ROI, so
it does not require an expert canal mask at inference. It needs its own grader
and validation; the earlier expert-canal grading scores do not apply to it.
Unverified B level names never become lumbar anatomical labels here.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy import ndimage

FEATURES = ("disc_to_csf_signal", "disc_height_mm", "disc_volume_ml")
VERSION = "posterior-fluid-roi-v1"


def instances(mask, disc_values, spacing, minimum_ml=.05):
    """6-connected disc regions, ordered inferior to superior on closest-LPS grid."""
    labels, count = ndimage.label(np.isin(mask, list(disc_values)))
    found = []
    for value, box in enumerate(ndimage.find_objects(labels), 1):
        if box is None:
            continue
        part = labels[box] == value
        volume = float(part.sum()*np.prod(spacing)/1000)
        if volume < minimum_ml:
            continue
        z = float(np.argwhere(part)[:, 2].mean()+box[2].start)
        found.append((z, value))
    out = np.zeros(mask.shape, np.uint16)
    for ordinal, (_, value) in enumerate(sorted(found), 1):
        out[labels == value] = ordinal
    return out


def height(plane, spacing):
    points = np.argwhere(plane)*np.asarray(spacing)
    if len(points) < 12:
        raise ValueError("disc plane too small")
    points -= points.mean(0)
    eig, axes = np.linalg.eigh(np.cov(points, rowvar=False))
    if eig[0] <= 0:
        raise ValueError("degenerate disc geometry")
    ap, normal = points @ axes[:,1], points @ axes[:,0]
    lo, hi = np.quantile(ap,[.25,.75]); width = float(min(spacing))
    bins = np.floor((ap-lo)/width).astype(int)
    central = (ap>=lo)&(ap<=hi)
    voxel = float(np.abs(axes[:,0]) @ np.asarray(spacing))
    thickness = [float(np.ptp(normal[central&(bins==b)])+voxel) for b in np.unique(bins[central])
                 if (central&(bins==b)).sum()>=2]
    if len(thickness)<3:
        raise ValueError("insufficient height bins")
    return float(np.median(thickness))


def measurements(image, part, spacing, floor=None):
    """Disc geometry plus a deterministic MRI-only CSF signal surrogate.

    The ROI lies 2–15 mm posterior to the disc's posterior 95th-percentile
    boundary, on three central slices and +/-10 mm superior/inferior. It is
    a bright-fluid surrogate, not a segmentation or clinical measurement of CSF.
    """
    coords = np.argwhere(part)
    if len(coords)<30:
        raise ValueError("disc too small")
    mid = int(np.argmax(part.sum((1,2))))
    measured_height = height(part[mid],spacing[1:])
    if measured_height>25:
        raise ValueError("possible merged discs: height exceeds 25 mm")
    floor = float(np.nanmin(image)) if floor is None else float(floor)
    disc = image[part]-floor
    if not np.isfinite(disc).all():
        raise ValueError("nonfinite disc signal")
    posterior = float(np.quantile(coords[:,1],.95))
    y0 = int(np.ceil(posterior+2/spacing[1]));y1 = int(np.ceil(posterior+15/spacing[1]))
    pad = int(np.ceil(10/spacing[2]))
    roi = image[max(0,mid-1):mid+2,max(0,y0):min(image.shape[1],y1),
                max(0,int(coords[:,2].min())-pad):min(image.shape[2],int(coords[:,2].max())+pad+1)]-floor
    signal = roi[np.isfinite(roi)]
    if len(signal)<50:
        raise ValueError("posterior reference ROI is outside field of view")
    bright = signal[signal>=np.quantile(signal,.75)]
    reference = float(np.median(bright))
    if reference<=0:
        raise ValueError("no usable posterior fluid reference")
    return {"disc_to_csf_signal":float(np.median(disc)/reference),
            "disc_height_mm":measured_height,
            "disc_volume_ml":float(part.sum()*np.prod(spacing)/1000),
            "reference_roi":"image_estimated_posterior", "reference_voxels":len(bright)}


def read_pair(image_path,mask_path):
    import SimpleITK as sitk
    image,mask = sitk.ReadImage(str(image_path)),sitk.ReadImage(str(mask_path))
    if image.GetDimension()!=3 or mask.GetDimension()!=3:
        raise ValueError("3D image and mask required")
    image,mask = sitk.DICOMOrient(image,"LPS"),sitk.DICOMOrient(mask,"LPS")
    for get in ("GetSize","GetSpacing","GetDirection","GetOrigin"):
        if not np.allclose(getattr(image,get)(),getattr(mask,get)(),atol=1e-5,rtol=0):
            raise ValueError("image and mask grids differ")
    direction = np.array(image.GetDirection()).reshape(3,3)
    if not np.allclose(direction.T@direction,np.eye(3),atol=1e-5):
        raise ValueError("nonorthogonal grid")
    a,b = sitk.GetArrayFromImage(image).transpose(2,1,0),sitk.GetArrayFromImage(mask).transpose(2,1,0)
    if not np.allclose(b,np.rint(b)):
        raise ValueError("integer segmentation required")
    return a.astype(float),np.rint(b).astype(np.int32),np.asarray(image.GetSpacing()),image


def predict_instances(image,mask,spacing,disc_values,grader):
    if grader.get("feature_protocol")!=VERSION or grader.get("features")!=list(FEATURES):
        raise ValueError("Grader must use this pipeline's image-only reference protocol")
    segmented = instances(mask,disc_values,spacing)
    floor = float(np.nanmin(image));records=[]
    for value in range(1,int(segmented.max())+1):
        row={"disc_instance":value,"label":f"Visible disc {value} (inferior to superior)",
             "anatomical_level":None,"status":"ungradable"}
        try:
            features=measurements(image,segmented==value,spacing,floor)
            x=np.array([[features[k] for k in FEATURES]])
            probabilities=grader["model"].predict_proba(x)[0]
            row.update(features,status="graded",grade=int(grader["model"].classes_[np.argmax(probabilities)]),
                       model_probability=float(max(probabilities)))
        except ValueError as exc:
            row["reason"]=str(exc)
        records.append(row)
    return segmented,records


def matched_scores(truth, predicted, truth_grades, records, spacing, minimum_iou=.1):
    """Match spatial overlap for scoring only; predictions never read expert masks.

    Exact-grade accuracy counts every graded reference disc, including missed
    and ungradable discs. Weighted kappa is conditional on matched graded discs
    and must always be reported with the matching coverage.
    """
    from scipy.optimize import linear_sum_assignment
    from sklearn.metrics import cohen_kappa_score
    t=sorted(truth_grades);p=sorted(int(v) for v in np.unique(predicted) if v)
    overlap=np.zeros((len(t),len(p)))
    for i,a in enumerate(t):
        for j,b in enumerate(p):
            ta,pb=truth==a,predicted==b
            overlap[i,j]=np.logical_and(ta,pb).sum()/max(1,np.logical_or(ta,pb).sum())
    matches={}
    if t and p:
        ii,jj=linear_sum_assignment(-overlap)
        matches={t[i]:p[j] for i,j in zip(ii,jj) if overlap[i,j]>=minimum_iou}
    by_id={r["disc_instance"]:r for r in records}
    cm=np.zeros((5,6),int);ys=[];yh=[]
    for value,grade in truth_grades.items():
        row=by_id.get(matches.get(value),{})
        prediction=row.get("grade") if row.get("status")=="graded" else None
        cm[grade-1,prediction-1 if prediction else 5]+=1
        if prediction:
            ys.append(grade);yh.append(prediction)
    correct=int(sum(cm[i,i] for i in range(5)))
    truth_disc=np.isin(truth,t);prediction_disc=predicted>0
    dice=2*np.logical_and(truth_disc,prediction_disc).sum()/max(1,truth_disc.sum()+prediction_disc.sum())
    kappa=None
    if ys and len(set(ys))>1:
        kappa=float(cohen_kappa_score(ys,yh,labels=[1,2,3,4,5],weights="quadratic"))
    return {"reference_discs":len(t),"matched_discs":len(matches),"graded_matches":len(ys),
            "extra_predicted_instances":len(p)-len(matches),"disc_union_dice":float(dice),
            "exact_grade_accuracy_all_reference_discs":correct/len(t) if t else None,
            "quadratic_kappa_matched_only":kappa,"confusion_5x6":cm.tolist(),
            "confusion_columns":[1,2,3,4,5,"missed_or_ungradable"]}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image",required=True,type=Path)
    parser.add_argument("--grader",required=True,type=Path)
    parser.add_argument("--model",type=Path,help="B nnU-Net model folder")
    parser.add_argument("--predicted-mask",type=Path,help="Already predicted B mask, never an expert mask")
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--device",default="cpu")
    args=parser.parse_args()
    if bool(args.model)==bool(args.predicted_mask):
        parser.error("Choose a model or a precomputed predicted mask")
    import joblib,SimpleITK as sitk
    args.output.mkdir(parents=True,exist_ok=True)
    if args.model:
        from .app.predictors import NnUNetPredictor
        segmenter=NnUNetPredictor(args.model,device=args.device)
        model_input=args.output/'input_for_model.nii.gz'
        sitk.WriteImage(sitk.ReadImage(str(args.image)),str(model_input))
        mask=segmenter.predict(model_input,args.output/'segmentation')
        disc_values=[v for v,n in segmenter.labels.items() if n.startswith('disc_')]
    else:
        from .labelmaps import B_CLASSES
        mask=args.predicted_mask
        disc_values=[v for v,n in enumerate(B_CLASSES) if n.startswith('disc_')]
    image,prediction,spacing,reference=read_pair(args.image,mask)
    segmented,rows=predict_instances(image,prediction,spacing,disc_values,joblib.load(args.grader))
    output=sitk.GetImageFromArray(segmented.transpose(2,1,0));output.CopyInformation(reference)
    sitk.WriteImage(output,str(args.output/'disc_instances_LPS.nii.gz'))
    (args.output/'disc_grades.json').write_text(json.dumps({"feature_protocol":VERSION,
        "level_policy":"relative visible disc order; anatomical names not verified",
        "status":"research inference; end-to-end performance requires separate held-out validation",
        "discs":rows},indent=2))
    print(f"Detected {len(rows)} discs; graded {sum(r['status']=='graded' for r in rows)}. Outputs stay private.")


if __name__=="__main__":
    main()
