"""Opt-in lumbar supervision for a new B dataset; frozen dataset 201 is unchanged.

Only reviewed, usual-anatomy L5 anchors receive exact names. Ambiguous or
transitional studies retain the original level-agnostic SPIDER protocol.
"""
from __future__ import annotations
import csv
from dataclasses import replace
from pathlib import Path


def reviewed_anchors(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    result = {}
    for row in rows:
        name = row["source_id"].strip()
        if name in result:
            raise ValueError("Duplicate source in lumbar anchor manifest")
        reviewed = row.get("reviewed", "").lower() == "true"
        if reviewed and (not row.get("reviewer", "").strip() or
                         row.get("anatomy_status") != "usual_confirmed" or
                         row.get("lowest_vertebra") != "L5"):
            raise ValueError("Exact lumbar supervision requires a reviewer-confirmed usual L5 anchor")
        result[name] = reviewed
    return result


def lumbar_protocol():
    from . import multidataset as md
    from .levels import VERTEBRAE, DISCS
    sets = {"background": md.PROTOCOLS["spider"].sets["background"]}
    values = {0: "background", 100: "background"}
    # Numbering counts up from L5 / L5-S1. Sacrum remains unannotated.
    for index, level in enumerate(reversed(VERTEBRAE[1:VERTEBRAE.index("L5")+1]), 1):
        name = f"vertebra {level}"
        sets[name] = md.vertebra(level)
        values[index] = name
    for index, level in enumerate(reversed(DISCS), 1):
        name = f"disc {level}"
        sets[name] = frozenset({md.DISC[level]})
        values[200+index] = name
    return md.Protocol("spider-lumbar-reviewed", "spider", .75, sets, values,
                       "Reviewed usual-anatomy L5/L5-S1 anchor; never infer it from disc order alone")


def training_inputs(cases, anchors_path):
    from . import multidataset as md
    anchors = reviewed_anchors(anchors_path)
    source_names = {c.source_id for c in cases if c.dataset == "spider" and c.split == "train"}
    if set(anchors)-source_names:
        raise ValueError("Anchor manifest does not match the SPIDER training cohort")
    selected = {name for name, checked in anchors.items() if checked}
    if not selected:
        raise ValueError("No verified lumbar anchors: do not spend GPU quota on unchanged supervision")
    protocol = lumbar_protocol()
    protocols = {**md.PROTOCOLS, protocol.name: protocol}
    updated = [replace(c, protocol=protocol.name) if c.dataset == "spider" and c.split == "train"
               and c.source_id in selected else c for c in cases]
    if md.assign_folds(updated) != md.assign_folds(cases):
        raise AssertionError("Changing supervision must not change the patient folds")
    return updated, protocols


def prepare(cases, anchors_path, out_root, dataset_id=203, **kwargs):
    from . import multidataset as md
    if dataset_id in (201, 202):
        raise ValueError("Use a new dataset ID; frozen B and naive pooling must remain unchanged")
    updated, protocols = training_inputs(cases, anchors_path)
    return md.write_b_dataset(updated, Path(out_root), dataset_id=dataset_id,
                              name="SpineBLumbarReviewed", protocols=protocols, **kwargs)


def write_anchor_worklist(cases, destination):
    """Private review worklist; unreviewed rows never become training anchors."""
    with Path(destination).open('w',newline='',encoding='utf-8') as handle:
        fields=['source_id','lowest_vertebra','anatomy_status','reviewed','reviewer']
        writer=csv.DictWriter(handle,fieldnames=fields);writer.writeheader()
        for case in cases:
            if case.dataset=='spider' and case.split=='train':
                writer.writerow(dict(source_id=case.source_id,lowest_vertebra='',
                                     anatomy_status='unreviewed',reviewed='false',reviewer=''))
