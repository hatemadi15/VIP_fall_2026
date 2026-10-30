"""Command line for spinebench. Run python -m spinebench <command> --help for each command's options.

  splits     write the patient-level split manifest (Section 5.1) from the Kaggle copy and the pinned
             False Confidence split files
  points     the level-point annotation kit (Section 5.5): template, worklist, check, compare, merge
  nnunet     write an nnU-Net v2 raw dataset for an in-domain reference (gold, mix, development, ...)
  evaluate   score one tool's outputs on the test exams (Section 5.2)
  summarize  per-tool means with patient-level bootstrap intervals
  compare    paired comparison of two tools, with the non-inferiority test (Section 5.6)
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path


def run_splits(args: argparse.Namespace) -> int:
    from . import splits

    summary = splits.build(args.data_root, args.provenance, args.annotation_file, args.mr_series, args.fc_dir,
                           args.cache_dir, args.out_dir, args.practice)
    print(json.dumps(summary, indent=2))
    print(f"Manifest: {args.out_dir / 'cspineseg_split_manifest.tsv'} (keep it with the data; record its SHA-256)")
    return 0


def write_rows(rows: list[dict], path: Path | None) -> None:
    if not rows:
        print("(no rows)")
        return
    handle = path.open("w", newline="", encoding="utf-8") if path else sys.stdout
    try:
        columns = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    finally:
        if path:
            handle.close()


def run_points(args: argparse.Namespace) -> int:
    from . import annotation, splits

    if args.points_command == "template":
        annotation.write_template(args.output)
        print(f"Wrote {args.output}")
        return 0
    if args.points_command == "worklist":
        rows = annotation.worklist(splits.read_manifest(args.manifest), args.annotator, args.role)
        write_rows(rows, args.output)
        return 0
    if args.points_command == "check":
        affine = shape = reference = None
        if args.image:
            import nibabel as nib
            import numpy as np

            image = nib.load(str(args.image))
            affine, shape = image.affine, image.shape[:3]
            if args.reference:
                reference = np.rint(np.asarray(nib.load(str(args.reference)).dataobj)).astype(np.int16)
        issues = annotation.check_points(annotation.read_points(args.points), affine, shape, reference)
        write_rows(issues, None)
        return 1 if any(i["severity"] == "error" for i in issues) else 0
    a, b = annotation.read_points(args.first), annotation.read_points(args.second)
    if args.points_command == "compare":
        rows = annotation.compare_annotators(a, b, args.tolerance)
        print(json.dumps(annotation.agreement_summary(rows)), file=sys.stderr)
        write_rows(rows, args.output)
        return 0
    adjudicated = annotation.read_points(args.adjudicated) if args.adjudicated else None
    merged, unresolved = annotation.merge_points(a, b, adjudicated, args.tolerance)
    if args.output and args.output.name.endswith(".mrk.json"):
        annotation.write_points(args.output, merged)
    else:
        write_rows([{"label": p.label, "r": p.ras[0], "a": p.ras[1], "s": p.ras[2]} for p in merged], args.output)
    if unresolved:
        print(f"Unresolved, need adjudication: {', '.join(unresolved)}", file=sys.stderr)
        return 1
    return 0


def load_labels(path: Path):
    import nibabel as nib
    import numpy as np

    image = nib.load(str(path))
    return np.rint(np.asarray(image.dataobj)).astype(np.int32), image.affine


def resample_nearest(labels, affine, shape, target_affine):
    """Labels on another grid, moved onto the target grid by nearest-neighbour lookup."""

    import numpy as np
    from scipy import ndimage

    grid = np.indices(shape).reshape(3, -1)
    world = target_affine @ np.vstack([grid, np.ones((1, grid.shape[1]))])
    source = np.linalg.solve(affine, world)[:3]
    return ndimage.map_coordinates(labels, source, order=0, mode="constant", cval=0).reshape(shape)


def run_evaluate(args: argparse.Namespace) -> int:
    import numpy as np

    from . import annotation, evaluate, labelmaps, nnunet, splits

    if args.tool not in labelmaps.TOOLS:
        raise SystemExit(f"Unknown --tool {args.tool!r}; choose from {', '.join(sorted(labelmaps.TOOLS))}")
    labelmap = labelmaps.TOOLS[args.tool]
    if (args.tool == "spineps") != bool(args.semantic_pattern):
        raise SystemExit("SPINEPS needs --semantic-pattern (its seg-spine mask), and only SPINEPS takes it")
    rows = [r for r in splits.read_manifest(args.manifest) if r["role"] == args.role]
    references = nnunet.nifti_index(args.data_root)
    exams, points, levels = [], [], []
    for row in rows:
        stem = Path(row["image_file"]).name.split(".nii")[0]
        fields = {"stem": stem, "series": row["series_submitter_id"]}
        reference_path = references.get(Path(row["mask_file"]).name.split(".nii")[0])
        prediction_path = args.predictions / args.pattern.format(**fields)
        if reference_path is None or not prediction_path.exists():
            print(f"skip {stem}: {'reference' if reference_path is None else 'prediction'} not found", file=sys.stderr)
            continue
        reference, affine = load_labels(reference_path)
        labels, prediction_affine = load_labels(prediction_path)
        if args.semantic_pattern:
            semantic, _ = load_labels(args.predictions / args.semantic_pattern.format(**fields))
            labels = labelmaps.combine_spineps(labels, semantic, args.spineps_endplates)
        resampled = labels.shape != reference.shape or not np.allclose(prediction_affine, affine, atol=1e-3)
        if resampled:
            labels = resample_nearest(labels, prediction_affine, reference.shape, affine)
        canal = None
        if args.canal_pattern:
            canal_labels, canal_affine = load_labels(Path(args.canal_pattern.format(**fields)))
            if canal_labels.shape != reference.shape or not np.allclose(canal_affine, affine, atol=1e-3):
                canal_labels = resample_nearest(canal_labels, canal_affine, reference.shape, affine)
            canal = np.isin(canal_labels, args.canal_values) if args.canal_values else canal_labels > 0
        exam_points = None
        if args.points:
            points_path = args.points / args.points_pattern.format(**fields)
            exam_points = annotation.read_points(points_path) if points_path.exists() else None
        result = evaluate.evaluate_exam(labels, labelmap, reference, affine, exam_points, args.vertebra_rule,
                                        args.margin_mm, crop=not args.no_crop, canal=canal)
        ids = {"tool": args.tool, "series_submitter_id": row["series_submitter_id"], "patient_id": row["patient_id"]}
        exams.append({**ids, "resampled": resampled, **result["exam"]})
        points += [{**ids, **r} for r in result["points"]]
        levels += [{**ids, **r} for r in result["levels"]]
    args.out.mkdir(parents=True, exist_ok=True)
    for name, table in (("exams", exams), ("points", points), ("levels", levels)):
        if table:
            columns = list(dict.fromkeys(key for r in table for key in r))
            with (args.out / f"{name}.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
                writer.writeheader()
                writer.writerows(table)
    print(f"{len(exams)} of {len(rows)} {args.role} exams scored; results in {args.out}")
    return 0 if exams else 1


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def number(value: str) -> float:
    if value in ("True", "False"):
        return float(value == "True")
    try:
        return float(value)
    except ValueError:
        return float("nan")


SUMMARY_METRICS = ("macro_dice", "body_dice", "disc_dice", "macro_official_dice", "disc_surface_dice",
                   "body_hd95", "disc_hd95", "level_accuracy", "all_levels_correct")


def run_summarize(args: argparse.Namespace) -> int:
    from . import stats

    out = []
    for folder in args.results:
        exams = read_csv(folder / "exams.csv")
        patients = [r["patient_id"] for r in exams]
        for metric in SUMMARY_METRICS:
            if exams and metric in exams[0]:
                result = stats.bootstrap_ci([number(r[metric]) for r in exams], patients, seed=args.seed)
                out.append({"tool": exams[0]["tool"], "metric": metric, **result})
        if (folder / "points.csv").exists():
            points = read_csv(folder / "points.csv")
            result = stats.clustered_wilson([number(r["correct"]) for r in points], [r["patient_id"] for r in points])
            out.append({"tool": points[0]["tool"], "metric": "points_correct (Wilson, clustered)", **result})
    write_rows(out, args.output)
    return 0


def run_compare(args: argparse.Namespace) -> int:
    from . import stats

    new = {r["series_submitter_id"]: r for r in read_csv(args.new / "exams.csv")}
    out = []
    for spec in args.test:
        folder, metric, *margin = spec.split(":")
        reference = {r["series_submitter_id"]: r for r in read_csv(Path(folder) / "exams.csv")}
        shared = sorted(new.keys() & reference.keys())
        a = [number(new[s][metric]) for s in shared]
        b = [number(reference[s][metric]) for s in shared]
        patients = [new[s]["patient_id"] for s in shared]
        row = {"new": next(iter(new.values()))["tool"], "reference": next(iter(reference.values()))["tool"],
               "metric": metric, "exams": len(shared)}
        if margin:
            result = stats.noninferiority(a, b, patients, float(margin[0]), seed=args.seed)
            row.update({**result, "test": f"non-inferiority, margin {margin[0]}", "p": result["p_one_sided"]})
        else:
            result = stats.paired_difference(a, b, patients, seed=args.seed)
            row.update({**result, "test": "paired difference", "p": result["p_value"]})
            if metric == "all_levels_correct":
                exact = stats.mcnemar_exact([x == 1.0 for x in a], [x == 1.0 for x in b])
                row.update({"test": "exact McNemar", "p": exact["p_value"], **exact})
        out.append(row)
    for row, adjusted in zip(out, stats.holm([r["p"] for r in out])):
        row["p_holm"] = float(adjusted)
    write_rows(out, args.output)
    return 0


def run_nnunet(args: argparse.Namespace) -> int:
    from . import nnunet, splits

    summary = nnunet.write_dataset(splits.read_manifest(args.manifest), args.data_root, args.out, args.subset,
                                   args.dataset_id, args.name, check=not args.no_check)
    print(json.dumps(summary, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m spinebench", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    split = commands.add_parser("splits", help="Write the patient-level split manifest.")
    split.add_argument("--data-root", type=Path, help="The Kaggle CSpineSeg copy (searched for the tables).")
    split.add_argument("--provenance", type=Path, help="CSpineSeg_mask_provenance.csv, if not under --data-root.")
    split.add_argument("--annotation-file", type=Path, help="MIDRC's annotation_file_*.tsv (file name -> series).")
    split.add_argument("--mr-series", type=Path, help="MIDRC's mr_series_*.tsv (series -> patient).")
    split.add_argument("--fc-dir", type=Path, help="Folder holding False Confidence's split_gold.tsv and "
                       "split_mix.tsv; by default they are downloaded at the pinned commit.")
    split.add_argument("--cache-dir", type=Path, default=Path("data"))
    split.add_argument("--out-dir", type=Path, default=Path("outputs/splits"))
    split.add_argument("--practice", type=int, default=10, help="Development exams marked for annotator training.")
    split.set_defaults(func=run_splits)

    points = commands.add_parser("points", help="Level-point annotation kit.")
    sub = points.add_subparsers(dest="points_command", required=True)
    template = sub.add_parser("template", help="A Slicer point list with C2 ... T3 unplaced.")
    template.add_argument("output", type=Path)
    work = sub.add_parser("worklist", help="One annotator's exams, in their own fixed random order.")
    work.add_argument("--manifest", type=Path, required=True)
    work.add_argument("--annotator", required=True, help="Short initials, used in the points file names.")
    work.add_argument("--role", default="test", help="test (default) or practice.")
    work.add_argument("--output", type=Path)
    check = sub.add_parser("check", help="Check one points file; exits 1 on errors.")
    check.add_argument("points", type=Path)
    check.add_argument("--image", type=Path, help="The exam's NIfTI, to check bounds.")
    check.add_argument("--reference", type=Path, help="Its CSpineSeg mask, to check each point's structure.")
    for name, text in (("compare", "Compare two annotators' points for one exam."),
                       ("merge", "Merge two annotators' points, with an optional adjudication file.")):
        command = sub.add_parser(name, help=text)
        command.add_argument("first", type=Path)
        command.add_argument("second", type=Path)
        command.add_argument("--tolerance", type=float, default=5.0, help="Agreement distance in mm (default 5).")
        command.add_argument("--output", type=Path)
        if name == "merge":
            command.add_argument("--adjudicated", type=Path, help="The third member's points for disputed labels.")
    points.set_defaults(func=run_points)

    nn = commands.add_parser("nnunet", help="Write an nnU-Net v2 raw dataset.")
    nn.add_argument("--manifest", type=Path, required=True)
    nn.add_argument("--data-root", type=Path, required=True, help="The CSpineSeg copy holding the NIfTI files.")
    nn.add_argument("--out", type=Path, required=True, help="nnUNet_raw; use local disk such as /kaggle/temp.")
    nn.add_argument("--subset", required=True, choices=["gold", "mix", "development", "development+silver"])
    nn.add_argument("--dataset-id", type=int, required=True)
    nn.add_argument("--name")
    nn.add_argument("--no-check", action="store_true", help="Skip the header geometry check.")
    nn.set_defaults(func=run_nnunet)

    ev = commands.add_parser("evaluate", help="Score one tool's outputs on the test exams.")
    ev.add_argument("--tool", required=True, help="Which label map the outputs use: cspineseg (any model in "
                    "CSpineSeg's protocol, such as the nnU-Net references), or a tool name from labelmaps.TOOLS.")
    ev.add_argument("--manifest", type=Path, required=True)
    ev.add_argument("--data-root", type=Path, required=True, help="The CSpineSeg copy, for the expert masks.")
    ev.add_argument("--predictions", type=Path, required=True)
    ev.add_argument("--pattern", default="{stem}.nii.gz",
                    help="Output file under --predictions; {stem} is the exam's image name, {series} its series ID.")
    ev.add_argument("--semantic-pattern", help="SPINEPS only: its semantic (subregion) mask, e.g. "
                    "'{stem}_seg-spine_msk.nii.gz'; --pattern is then the instance mask.")
    ev.add_argument("--points", type=Path, help="Folder of adjudicated level points.")
    ev.add_argument("--points-pattern", default="{stem}_final.mrk.json")
    ev.add_argument("--role", default="test", help="Manifest role to score (default test; use development to tune).")
    ev.add_argument("--vertebra-rule", default="canal", choices=["canal", "whole"],
                    help="How whole-vertebra outputs become bodies (default canal; whole is descriptive only).")
    ev.add_argument("--margin-mm", type=float, default=0.0, help="The canal rule's margin, fixed on development exams.")
    ev.add_argument("--canal-pattern", help="A canal mask from another tool, for whole-vertebra outputs with no canal "
                    "or cord (MRSegmentator, vertebrae_mr); a full path with {stem} or {series}.")
    ev.add_argument("--canal-values", type=int, nargs="*", help="Which values of that mask are canal (default: any "
                    "non-zero), e.g. 1 2 for TotalSpineSeg's cord and canal.")
    ev.add_argument("--spineps-endplates", default="disc", choices=["disc", "background"],
                    help="SPINEPS only: endplates join the disc they bound (CSpineSeg's protocol) or are dropped.")
    ev.add_argument("--no-crop", action="store_true", help="Skip the craniocaudal extent rule.")
    ev.add_argument("--out", type=Path, required=True)
    ev.set_defaults(func=run_evaluate)

    summ = commands.add_parser("summarize", help="Per-tool means with patient-level bootstrap intervals.")
    summ.add_argument("results", type=Path, nargs="+", help="evaluate --out folders.")
    summ.add_argument("--seed", type=int, default=0)
    summ.add_argument("--output", type=Path)
    summ.set_defaults(func=run_summarize)

    comp = commands.add_parser("compare", help="Paired tests of one model against others, Holm-adjusted together.")
    comp.add_argument("--new", type=Path, required=True, help="evaluate --out folder of the new model (B).")
    comp.add_argument("--test", action="append", required=True, metavar="FOLDER:METRIC[:MARGIN]",
                      help="One comparison; with MARGIN it is a non-inferiority test. Repeat for each member of "
                           "the family, e.g. --test results/tss:level_accuracy --test results/gold:macro_dice:0.01")
    comp.add_argument("--seed", type=int, default=0)
    comp.add_argument("--output", type=Path)
    comp.set_defaults(func=run_compare)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
