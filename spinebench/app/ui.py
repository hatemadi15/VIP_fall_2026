"""The app's page: upload a scan and the model segments it at once; scroll its sagittal slices; download the mask.

Uploads and results stay on the machine that runs the app, in a temporary folder deleted when it stops. The page
listens on 127.0.0.1 unless told otherwise. Gradio's usage analytics and its run history (which keeps past runs in
the browser and offers to copy them to Hugging Face) are off, and so is the page's API page.
"""

from __future__ import annotations

import atexit
import os
import shutil
import signal
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path

from . import findings
from .predictors import Predictor
from .report import default_slice, levels_line, load_case, render, summarize, write_outputs
from .scans import ENDINGS, ScanError, to_nifti

COLUMNS = ("structure", "level", "voxels", "volume_ml", "sagittal_slices")
HEADERS = ["Structure", "Level", "Voxels", "Volume (mL)", "Sagittal slices"]
DISCLAIMER = "A research prototype of the SpineBench project: not for clinical use."
PICKER = sorted({".gz", *(e for e in ENDINGS if e != ".nii.gz")})  # browsers match one suffix: .gz for .nii.gz


def process(predictor: Predictor, upload: str | Path, workroot: Path) -> dict:
    """One upload through the model: what the page shows, and the files to download."""

    workroot.mkdir(parents=True, exist_ok=True)
    workdir = Path(tempfile.mkdtemp(prefix="case-", dir=workroot))
    scan = to_nifti(Path(upload), workdir / "input")
    started = time.time()
    mask = predictor.predict(scan.path, workdir / "output")
    seconds = time.time() - started
    case = load_case(scan.path, mask, predictor.labels)
    rows = summarize(case)
    analysis = findings.analyze(case)
    case.highlight = frozenset(analysis.flagged)
    info = {**predictor.info(), "scan": scan.describe(), "seconds": round(seconds, 1)}
    found = {"headline": findings.headline(analysis), **analysis.as_dict()}
    files = [mask, *write_outputs(case, rows, info, workdir / "output", found)]
    return {"case": case, "rows": rows, "info": info, "files": files, "scan": scan, "analysis": analysis}


def build_app(predictor: Predictor, workroot: Path):
    import gradio as gr

    device = predictor.info().get("device")
    working = ("Segmenting" + (f" on {device}" if device and device != "none" else "") + "..."
               + (" On a CPU this takes a few minutes." if device == "cpu" else ""))

    def on_upload(upload):
        # levels, findings, table, measurements, view, slider, files
        blank = ("", "", [], [], None, gr.update(interactive=False), None)
        if upload is None:
            yield (None, "Upload a scan to start.", *blank)
            return
        yield (gr.skip(), working, *(gr.skip() for _ in blank))
        try:
            result = process(predictor, upload, workroot)
        except ScanError as error:
            yield (None, f"**This file cannot be used:** {error}", *blank)
            return
        except Exception as error:  # noqa: BLE001 - the page says it failed; the console keeps the details
            traceback.print_exc()
            yield (None, f"**The model failed on this scan** ({type(error).__name__}); the console has the details.",
                   *blank)
            return
        case, info = result["case"], result["info"]
        x = default_slice(case)
        device = info.get("device")
        where = f" on {device}" if device and device != "none" else ""
        status = f"Segmented in {info['seconds']:.1f} s{where}. {result['scan'].describe()}."
        table = [[row[c] for c in COLUMNS] for row in result["rows"]]
        analysis = result["analysis"]
        measured = [["" if row[c] is None else row[c] for c in findings.MEASUREMENT_COLUMNS]
                    for row in analysis.measurements]
        yield (case, status, f"**{levels_line(result['rows'])}**", findings.markdown(analysis), table, measured,
               render(case, x),
               gr.update(minimum=0, maximum=max(case.slices - 1, 1), value=x, step=1, interactive=True),
               [str(f) for f in result["files"]])

    def on_view(case, x, overlay):
        return None if case is None else render(case, int(x), overlay=bool(overlay))

    with gr.Blocks(title="SpineBench demo", analytics_enabled=False, delete_cache=(1800, 3600)) as app:
        gr.Markdown(f"# SpineBench: spine MRI segmentation\nModel: **{predictor.name}**. {DISCLAIMER}")
        with gr.Row():
            with gr.Column(scale=1):
                upload = gr.File(label="Spine MRI", file_types=PICKER, type="filepath")
                gr.Markdown(f"Accepted: {', '.join(ENDINGS)}. A .zip holds one DICOM series, or an .mhd with "
                            "its .raw. Best on sagittal T2 MRI of the cervical spine.")
                status = gr.Markdown("Upload a scan to start.")
                levels = gr.Markdown()
                found = gr.Markdown()
                files = gr.File(label="Downloads: the mask (NIfTI), summary.json, overlay.png",
                                file_count="multiple", interactive=False)
            with gr.Column(scale=2):
                view = gr.Image(label="Sagittal view: superior up, anterior left", type="pil",
                                interactive=False, format="png")
                slider = gr.Slider(label="Sagittal slice", minimum=0, maximum=1, step=1, value=0,
                                   interactive=False)
                overlay = gr.Checkbox(label="Show the segmentation", value=True)
                measurements = gr.Dataframe(headers=findings.MEASUREMENT_HEADERS, interactive=False, wrap=True,
                                            max_height=480, buttons=["copy"],
                                            label="Measurements per level, in each structure's mid-sagittal plane")
                table = gr.Dataframe(headers=HEADERS, interactive=False, wrap=True, max_height=480,
                                     buttons=["copy"], label="Structures")
        case = gr.State(None)
        upload.upload(on_upload, inputs=upload,
                      outputs=[case, status, levels, found, table, measurements, view, slider, files])
        for control in (slider, overlay):
            control.change(on_view, inputs=[case, slider, overlay], outputs=view, show_progress="hidden",
                           trigger_mode="always_last")
    return app


def serve(predictor: Predictor, host: str = "127.0.0.1", port: int = 7860, share: bool = False,
          max_upload_mb: int = 2048) -> None:
    workroot = Path(tempfile.mkdtemp(prefix="spinebench-app-"))
    atexit.register(shutil.rmtree, workroot, ignore_errors=True)
    if threading.current_thread() is threading.main_thread():  # stopped by a kill, too, the uploads are deleted
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
    os.environ.setdefault("GRADIO_TEMP_DIR", str(workroot / "uploads"))
    app = build_app(predictor, workroot)
    print(f"SpineBench demo with {predictor.name}: http://{host}:{port} (uploads stay in {workroot}, deleted on exit)")
    if share:
        print("--share: the page is reachable through a public gradio.live link, and uploads pass through "
              "Gradio's servers. Do not use it with patients' scans.")
    app.queue(default_concurrency_limit=1, api_open=False).launch(
        server_name=host, server_port=port, share=share, max_file_size=f"{max_upload_mb}mb",
        allowed_paths=[str(workroot)], inbrowser=False, footer_links=[], run_history=False)
