"""python -m spinebench.app: serve the page, segment one scan, or package a trained model (docs/demo_app.md)."""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path


def _model_options(parser: argparse.ArgumentParser) -> None:
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--model", type=Path, help="a model folder: dataset.json, plans.json, fold_<k>/checkpoint")
    which.add_argument("--stub", action="store_true", help="no model: boxes only, to try the app")
    parser.add_argument("--folds", type=int, nargs="+", help="folds to ensemble (default: the model card's, or all)")
    parser.add_argument("--checkpoint", default="checkpoint_final.pth")
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu", "mps"))
    parser.add_argument("--tta", action="store_true", help="mirroring at test time: slower, often a little better")
    parser.add_argument("--threads", type=int, help="CPU threads (default: all)")
    parser.add_argument("--voxel-order", help="the voxel order the model was trained in, such as RAS, or 'stored' "
                                              "(default: the model card's, else RAS for B's trainers)")


def _predictor(args: argparse.Namespace):
    from .predictors import NnUNetPredictor, StubPredictor

    if args.stub:
        return StubPredictor()
    return NnUNetPredictor(args.model, folds=tuple(args.folds) if args.folds else None, checkpoint=args.checkpoint,
                           device=args.device, tta=args.tta, threads=args.threads, voxel_order=args.voxel_order)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m spinebench.app", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    serve = commands.add_parser("serve", help="the upload page")
    _model_options(serve)
    serve.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to reach it from other machines on the network")
    serve.add_argument("--port", type=int, default=7860)
    serve.add_argument("--share", action="store_true", help="a public gradio.live link; never with patients' scans")
    serve.add_argument("--max-upload-mb", type=int, default=2048)

    predict = commands.add_parser("predict", help="segment one scan, without the page")
    _model_options(predict)
    predict.add_argument("scan", type=Path)
    predict.add_argument("--out", type=Path, required=True, help="folder for the mask, summary.json and overlay.png")

    package = commands.add_parser("package", help="a model folder for the app, from a training output")
    package.add_argument("trained", type=Path, help="nnUNet_results/Dataset<id>_<name>/<trainer>__<plans>__<config>")
    package.add_argument("--out", type=Path, required=True)
    package.add_argument("--folds", type=int, nargs="+")
    package.add_argument("--checkpoint", default="checkpoint_final.pth")
    package.add_argument("--name", help="the model's name on the page")
    package.add_argument("--notes", default="")
    package.add_argument("--voxel-order", help="the voxel order the training images were stored in, such as RAS, or "
                                               "'stored' (default: RAS for B's trainers, else stored)")

    args = parser.parse_args(argv)
    if args.command == "package":
        from .package import package_model

        card = {"notes": args.notes, **({"name": args.name} if args.name else {}),
                **({"voxel_order": args.voxel_order} if args.voxel_order else {})}
        out = package_model(args.trained, args.out, tuple(args.folds) if args.folds else None, args.checkpoint, card)
        print(f"model folder for the app: {out}")
        return 0

    predictor = _predictor(args)
    if args.command == "serve":
        from .ui import serve as run

        run(predictor, host=args.host, port=args.port, share=args.share, max_upload_mb=args.max_upload_mb)
        return 0

    from .findings import headline
    from .report import levels_line
    from .scans import ScanError
    from .ui import COLUMNS, process

    # Windows refuses to delete a file that is still open; the outputs are copied out first, so that is harmless
    with tempfile.TemporaryDirectory(prefix="spinebench-app-", ignore_cleanup_errors=True) as work:
        try:
            result = process(predictor, args.scan, Path(work))
        except ScanError as error:
            print(f"This file cannot be used: {error}", file=sys.stderr)
            return 2
        args.out.mkdir(parents=True, exist_ok=True)
        for file in result["files"]:
            shutil.copy2(file, args.out / file.name)
    print(f"{result['scan'].describe()}; {result['info']['seconds']} s on {result['info'].get('device')}")
    print(levels_line(result["rows"]))
    for row in result["rows"]:
        print("  " + " | ".join(str(row[c]) for c in COLUMNS))
    analysis = result["analysis"]
    print(f"What it found: {headline(analysis)}")
    for finding in analysis.findings:
        print(f"  [{finding.severity}] {finding.title}. {finding.detail}")
    print(f"written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
