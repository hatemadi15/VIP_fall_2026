# The semester submission: the PDF and the product video

Hadi asked for the submission as it stands, with a video of the product, since no second reader can be found. Both were made on 14 December 2026 and given to Hatem:

- **`SpineBench_semester_submission.pdf`**, 13 pages: [the front pages](../../docs/semester_submission.md) (the summary, the claims, the app and two screenshots of it), then [the semester write-up](../../docs/semester_writeup_draft.md).
- **`SpineBench_demo.mp4`**, 2 min 47 s at 1440 × 900: the demo app on two public scans.

Both show MRI scans, so neither is in the repository. This folder holds what made them.

## The video

1. **On Kaggle, B segmented two public scans** (`kaggle_inputs.py`). It ran as the private notebook `hatemmadi/spinebench-demo-video-inputs`, version 2, on CPU on 14 December.
   - **The model:** the demo app's predictor with B, arm `b`, fold 0, from the Output of `hatemmadi/spinebench-demo-model`.
   - **The scans:** two sagittal T2w scans from the neck-positions set (OpenNeuro ds004507, CC0), which B never trained on. They belong to the first subject, in sorted order, with both a neutral and a head-down scan. The rule was fixed before any result was seen.
   - **Time:** 201 s and 195 s on Kaggle's CPU.
   - **Output:** the scans, B's masks and the app's `summary.json` and `overlay.png`. The model weights stayed on Kaggle.
   - Version 1 failed before segmenting. It looked for `.nii.gz` files, but Kaggle stores the set's files as `.nii`.
2. **The real app replays B's masks** (`replay_app.py`).
   - Its predictor matches an uploaded scan by the image's shape and affine and returns the mask B made for it on Kaggle. It refuses any other scan.
   - The app computes everything else live: the levels, the findings, the measurements and the view. Its status line says "a replay of B's run on Kaggle's CPU (201 s there)".
   - The replayed `summary.json` matches Kaggle's exactly: levels, findings, measurements, curve, notes and structures.
3. **The recording** (`record.js`, Playwright's Chromium) shows a title card, then each scan's upload with captions, the slider, the segmentation off and on, and the tables. It ends with a card of the results. The cards and captions are in `cards/`. The recording was converted to H.264 with `ffmpeg -c:v libx264 -preset slow -crf 20 -pix_fmt yuv420p -movflags +faststart -r 25`.

**What the app shows on the two scans:**
- **Levels.** Both times it found C1, the vertebral bodies C2 to T3, and the discs from C2-C3 to T1-T2 (neutral) or to T2-T3 (head down).
- **Its own checks.** They flag the result near the bottom of the image: T2 and T3 out of order on the neutral scan; with the head bent down, the C7 body, the C7–T1 disc and the T1 body in separate pieces.
- **No posterior elements.** B labelled none on either scan: it painted the spinous processes as part of their bodies, so the canal was not measured.
- **No possible issue is flagged,** as expected for a healthy volunteer.

The captions say all of this.

## The PDF

`build_pdf.py` joins the two markdown files. pandoc turns them into HTML with `style.css`, and Chromium prints that to A4 (`pdf.js`). The two figures are screenshots of the app at device scale 2 (`shot.js`), with the captions in `cards/figures.json`.

## To make them again

On Kaggle, run `kaggle_inputs.py` as its header says, and download the notebook's Output. Then, with the app's requirements, pandoc and Node with Playwright:

```bash
python demo/submission/replay_app.py <output>/demo_video "B (b), fold 0" &      # serves the app on :7860
# a working folder holding the four files of cards/, and upload/ with the two scans named as in scans.json
cd <working folder>
node <repo>/demo/submission/record.js .                                          # writes a .webm here
node <repo>/demo/submission/shot.js upload/neck_neutral.nii.gz "64 x 384 x 384" app_neutral.png
node <repo>/demo/submission/shot.js upload/neck_head_down.nii.gz "64 x 320 x 320" app_head_down.png
python <repo>/demo/submission/build_pdf.py . pdf/                                # figures.json and the screenshots here
```
