"""The report as an A4 PDF: python docs/report/build_pdf.py <out folder>. Needs pandoc and Node with Playwright's
Chromium (demo/submission/pdf.js); run make_figures.py first."""
import shutil
import subprocess
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
repo = here.parents[1]
out = Path(sys.argv[1]).resolve()
out.mkdir(parents=True, exist_ok=True)
shutil.copytree(here / "figures", out / "figures", dirs_exist_ok=True)
shutil.copy(here / "report.css", out / "style.css")
subprocess.run(["pandoc", str(here / "SpineBench_report.md"), "-f", "gfm", "-t", "html5", "--standalone",
                "--metadata", "pagetitle=SpineBench: semester report", "--css", "style.css",
                "-o", str(out / "SpineBench_report.html")], check=True)
subprocess.run(["node", str(repo / "demo" / "submission" / "pdf.js"), str(out / "SpineBench_report.html"),
                str(out / "SpineBench_report.pdf"), "SpineBench: semester report, VIP Fall 2026"], check=True)
