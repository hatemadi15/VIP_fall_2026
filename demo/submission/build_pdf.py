"""Build the submission PDF: docs/semester_submission.md, then docs/semester_writeup_draft.md and, when it
exists, docs/disc_grading.md, as one A4 document.

Usage: python demo/submission/build_pdf.py <figure folder> <out folder>
The figure folder holds figures.json ([{"src": file name, "caption": text}], as in cards/figures.json) and the
screenshots it names (shot.js). Needs pandoc and Node with Playwright's Chromium.
"""
import json
import subprocess
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
docs = here.parents[1] / "docs"
figures_dir, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
figures = json.loads((figures_dir / "figures.json").read_text(encoding="utf-8"))
front = (docs / "semester_submission.md").read_text(encoding="utf-8")
front = front.split("\n", 3)[3]  # drop the title and the repository note; the title comes back below
front = "# SpineBench: semester submission\n" + front
front = front.replace("<!-- figure: app -->", "\n".join(
    f'<figure><img src="{f["src"]}" alt="The demo app"><figcaption>{f["caption"]}</figcaption></figure>' for f in figures))
body = (docs / "semester_writeup_draft.md").read_text(encoding="utf-8")
body = body.replace("# SpineBench: Methods, Results and Limitations (semester draft)", "# Methods, Results and Limitations", 1)
body = body.replace("**Draft of 12 December 2026.** ", "**Written on 12 December 2026.** ", 1)
grading = docs / "disc_grading.md"  # added on 15 December: the disc degeneration grading, after the write-up
if grading.exists():
    body += '\n\n<div class="page-break"></div>\n\n' + grading.read_text(encoding="utf-8")
for f in figures:
    (out / f["src"]).write_bytes((figures_dir / f["src"]).read_bytes())
(out / "style.css").write_text((here / "style.css").read_text(encoding="utf-8"), encoding="utf-8")
(out / "combined.md").write_text(front + "\n\n" + body, encoding="utf-8")
subprocess.run(["pandoc", str(out / "combined.md"), "-f", "gfm", "-t", "html5", "--standalone",
                "--metadata", "pagetitle=SpineBench: semester submission", "--css", "style.css",
                "-o", str(out / "combined.html")], check=True)
subprocess.run(["node", str(here / "pdf.js"), str(out / "combined.html"), str(out / "SpineBench_semester_submission.pdf")],
               check=True)
