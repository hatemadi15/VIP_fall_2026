"""Command line for spinebench. Run python -m spinebench <command> --help for each command's options.

  splits     write the patient-level split manifest (Section 5.1) from the Kaggle copy and the pinned
             False Confidence split files
  points     the level-point annotation kit (Section 5.5): template, worklist, check, compare, merge, and
             for all exams at once: package, review, finalize
  nnunet     write an nnU-Net v2 raw dataset for an in-domain reference (gold, mix, development, ...)
  run-tool   run a public tool on the expert exams, resumably, checking its label values
  tune       fix a tool's body-only rule on development exams, before any test score is read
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
    if args.points_command == "package":
        summary = annotation.package(splits.read_manifest(args.manifest), args.data_root, args.annotator, args.role,
                                     args.output)
        print(json.dumps(summary))
        return 0 if not summary["missing"] else 1
    if args.points_command == "review":
        tables = annotation.review(splits.read_manifest(args.manifest), args.data_root, args.points_dir,
                                   args.annotators, args.role, args.tolerance)
        write_tables(tables, args.out)
        errors = sum(i["severity"] == "error" for i in tables["issues"])
        print(f"{len(tables['agreement'])} exams compared; {errors} errors, {len(tables['adjudication'])} labels to "
              f"adjudicate; tables in {args.out}")
        return 0
    if args.points_command == "finalize":
        still_open = annotation.finalize(splits.read_manifest(args.manifest), args.points_dir, args.annotators,
                                         args.out, args.role, args.tolerance)
        write_rows(still_open, args.out / "still_open.csv" if still_open else None)
        print(f"{len(still_open)} exams still open" if still_open else "every exam has final points")
        return 1 if still_open else 0
    a, b = annotation.read_points(args.first), annotation.read_points(args.second)
    if args.points_command == "compare":
        rows = annotation.compare_annotators(a, b, args.tolerance)
        print(json.dumps(annotation.agreement_summary(rows)), file=sys.stderr)
        write_rows(rows, args.output)
        return 0
    adjudicated = annotation.read_points(args.adjudicated) if args.adjudicated else None
    rejected = annotation.read_unplaced(args.adjudicated) if args.adjudicated else None
    merged, unresolved = annotation.merge_points(a, b, adjudicated, args.tolerance, rejected)
    if args.output and args.output.name.endswith(".mrk.json"):
        annotation.write_points(args.output, merged)
    else:
        write_rows([{"label": p.label, "r": p.ras[0], "a": p.ras[1], "s": p.ras[2]} for p in merged], args.output)
    if unresolved:
        print(f"Unresolved, need adjudication: {', '.join(unresolved)}", file=sys.stderr)
        return 1
    return 0


def write_tables(tables: dict[str, list[dict]], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        if table:
            write_rows(table, out / f"{name}.csv")


def run_evaluate(args: argparse.Namespace) -> int:
    from . import evaluate, labelmaps, splits

    if args.tool not in labelmaps.TOOLS:
        raise SystemExit(f"Unknown --tool {args.tool!r}; choose from {', '.join(sorted(labelmaps.TOOLS))}")
    if (args.tool == "spineps") != bool(args.semantic_pattern):
        raise SystemExit("SPINEPS needs --semantic-pattern (its seg-spine mask), and only SPINEPS takes it")
    rows = [r for r in splits.read_manifest(args.manifest) if r["role"] == args.role]
    tables = evaluate.evaluate_tool(
        args.tool, rows, args.data_root, args.predictions, args.pattern, args.semantic_pattern, args.points,
        args.points_pattern, args.vertebra_rule, args.margin_mm, not args.no_crop, args.canal_pattern,
        args.canal_values, args.spineps_endplates)
    write_tables(tables, args.out)
    print(f"{len(tables['exams'])} of {len(rows)} {args.role} exams scored; results in {args.out}")
    return 0 if tables["exams"] else 1


def run_tool_command(args: argparse.Namespace) -> int:
    from . import splits, tools

    if args.tool not in tools.TOOL_RUNS:
        raise SystemExit(f"Unknown --tool {args.tool!r}; choose from {', '.join(sorted(tools.TOOL_RUNS))}")
    exams = tools.ordered_exams(splits.read_manifest(args.manifest), tuple(args.roles))
    counts = tools.run_tool(args.tool, exams, args.data_root, args.out, args.device, args.code_dir, args.limit,
                            args.timeout, args.quick)
    print(json.dumps(counts), f"log: {args.out / 'run_log.csv'}")
    return 0 if counts["failed"] == 0 else 1


def run_tune(args: argparse.Namespace) -> int:
    from . import evaluate, splits

    exams = [r for r in splits.read_manifest(args.manifest) if r["role"] == "development"][: args.limit]
    result = evaluate.tune_body_rule(args.tool, exams, args.data_root, args.predictions, args.pattern,
                                     args.semantic_pattern, tuple(args.margins), args.canal_pattern, args.canal_values)
    per_exam = result.pop("per_exam", [])
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / f"tuning_{args.tool}.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        write_rows(per_exam, args.out / f"tuning_{args.tool}_exams.csv")
    print(json.dumps(result, indent=2))
    return 0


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
    bundle = sub.add_parser("package", help="One annotator's zip: worklist, template and the role's images only.")
    bundle.add_argument("--manifest", type=Path, required=True)
    bundle.add_argument("--data-root", type=Path, required=True)
    bundle.add_argument("--annotator", required=True)
    bundle.add_argument("--role", default="test", help="test (default) or practice.")
    bundle.add_argument("--output", type=Path, required=True, help="The zip to write.")
    for name, text in (("review", "Check every points file and compare the annotators, for all exams of a role."),
                       ("finalize", "Write <stem>_final.mrk.json for every fully adjudicated exam.")):
        command = sub.add_parser(name, help=text)
        command.add_argument("--manifest", type=Path, required=True)
        command.add_argument("--points-dir", type=Path, required=True,
                             help="Folder holding <stem>_<annotator>.mrk.json (and <stem>_adj.mrk.json) files.")
        command.add_argument("--annotators", nargs=2, required=True, metavar=("FIRST", "SECOND"))
        command.add_argument("--role", default="test")
        command.add_argument("--tolerance", type=float, default=5.0)
        command.add_argument("--out", type=Path, required=True)
        if name == "review":
            command.add_argument("--data-root", type=Path, required=True, help="The CSpineSeg copy (images, masks).")
    points.set_defaults(func=run_points)

    runner = commands.add_parser("run-tool", help="Run a public tool on the expert exams, resumably.")
    runner.add_argument("--tool", required=True, help="totalspineseg, spineps, totalsegmentator-vertebrae_mr, "
                        "totalsegmentator-total_mr, mrsegmentator or vibesegmentator.")
    runner.add_argument("--manifest", type=Path, required=True)
    runner.add_argument("--data-root", type=Path, required=True)
    runner.add_argument("--out", type=Path, required=True, help="Outputs go here as <stem>.nii.gz, with run_log.csv.")
    runner.add_argument("--roles", nargs="+", default=["test", "development"], help="Default: test, then development.")
    runner.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    runner.add_argument("--code-dir", type=Path, help="VIBESegmentator only: its cloned repository.")
    runner.add_argument("--limit", type=int, help="Stop after this many exams (smoke tests).")
    runner.add_argument("--timeout", type=int, default=3600, help="Seconds per exam (default 3600).")
    runner.add_argument("--quick", action="store_true", help="Smoke tests only: a faster model where one exists.")
    runner.set_defaults(func=run_tool_command)

    tune = commands.add_parser("tune", help="Fix a tool's body-only rule on development exams.")
    tune.add_argument("--tool", required=True)
    tune.add_argument("--manifest", type=Path, required=True)
    tune.add_argument("--data-root", type=Path, required=True)
    tune.add_argument("--predictions", type=Path, required=True)
    tune.add_argument("--pattern", default="{stem}.nii.gz")
    tune.add_argument("--semantic-pattern", help="SPINEPS only: tunes its endplates option instead of a margin.")
    tune.add_argument("--margins", type=float, nargs="+", default=[-4, -3, -2, -1, 0, 1, 2, 3, 4])
    tune.add_argument("--canal-pattern")
    tune.add_argument("--canal-values", type=int, nargs="*")
    tune.add_argument("--limit", type=int, help="Use only the first N development exams.")
    tune.add_argument("--out", type=Path)
    tune.set_defaults(func=run_tune)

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
