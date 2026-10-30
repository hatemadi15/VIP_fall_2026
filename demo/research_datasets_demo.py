#!/usr/bin/env python3
"""Demo of the datasets behind the proposed research directions A, B and D.

See docs/complementary_datasets_and_paper_direction.md for the plan. Commands:

  catalog  list each dataset with its role, licence, how to get it and label scheme
  fetch    download one sample subject, or the CSpineSeg bundles with your own MIDRC API key
  show     draw one dataset's sagittal slice with its labels mapped to level names
  compare  draw several datasets side by side to show how their labelling rules differ
  samples  build a folder of chosen samples with a README and CSV describing each one

show and compare read local downloads; pass each dataset's folder with --root.
Raw medical data and outputs stay out of Git.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import http.client
import io
import json
import os
import sys
import textwrap
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cspineseg_demo import (  # noqa: E402
    choose_pair,
    extract_case_id,
    find_pairs,
    nifti_paths,
    normalized_pair_key,
)

try:
    import nibabel as nib
    import numpy as np
except ImportError:  # catalog and fetch only need the standard library
    nib = np = None


OPENNEURO_S3 = "https://s3.amazonaws.com/openneuro.org"
MIDRC_GUPPY_URL = "https://data.midrc.org/guppy/graphql"
MIDRC_PROJECT = "Open-Duke-CSpineSeg"

VERTEBRAE = (
    *(f"C{i}" for i in range(1, 8)),
    *(f"T{i}" for i in range(1, 13)),
    *(f"L{i}" for i in range(1, 6)),
)
CERVICAL_REGION = {*(f"C{i}" for i in range(1, 8)), "T1", "T2", "C1 top", "C1-C2", "C7-T1", "T1-T2"}


# --------------------------------------------------------------------------
# Dataset catalog
# --------------------------------------------------------------------------

CATALOG: dict[str, dict[str, str]] = {
    "cspineseg": {
        "name": "CSpineSeg (Duke, MIDRC)",
        "roles": "A, B, D (target)",
        "data": "1,255 sagittal T2 cervical MRI; 491 expert + 764 model-generated masks",
        "labels": "1 = vertebral body only (C2-T1), 2 = disc; no level IDs",
        "license": "MIDRC data use agreement; login required",
        "cite": (
            "Zhou et al., Scientific Data 2025, doi:10.1038/s41597-025-05975-w; "
            "data doi:10.60701/H6K0-A61V"
        ),
        "get": (
            "Your own MIDRC account with the Data Use Agreement accepted, and an API key from "
            "https://data.midrc.org/identity. Then: python demo/research_datasets_demo.py fetch cspineseg "
            "--credentials credentials.json (or set MIDRC_API_KEY). All four bundles are 13.6 GB; show "
            "needs --bundles segmentation,annotation (5.2 GB)"
        ),
        "scheme_source": (
            "data descriptor and official code; --query-midrc checked against MIDRC's live API "
            "(491 expert masks)"
        ),
    },
    "whole-spine": {
        "name": "whole-spine (OpenNeuro ds005616)",
        "roles": "A, B",
        "data": (
            "59 healthy volunteers with images (62 participant rows), 2 sites; "
            "3D T2w covering the whole spine"
        ),
        "labels": "manually corrected whole vertebrae (with posterior elements) and discs with level IDs",
        "license": "CC0",
        "cite": "OpenNeuro ds005616, doi:10.18112/openneuro.ds005616.v1.1.6",
        "get": "python demo/research_datasets_demo.py fetch whole-spine",
        "scheme_source": (
            "the legacy TotalSegMRI r20240220 label map: vertebra 41 = C1 counting down, "
            "disc 224 = C2-C3 counting down, 92 = sacrum; it matched the data on 20 subjects "
            "from both sites"
        ),
    },
    "spine-generic": {
        "name": "spine-generic multi-subject",
        "roles": "A (level accuracy), B",
        "data": "267 participants, 43 sites, 3 vendors; 3D T2w cervical",
        "labels": (
            "TotalSpineSeg-generated (silver) whole vertebrae and discs with level IDs; "
            "manual disc points"
        ),
        "license": "CC BY 4.0",
        "cite": "Cohen-Adad et al., Scientific Data 2021, doi:10.1038/s41597-021-00941-8",
        "get": (
            "python demo/research_datasets_demo.py fetch spine-generic (or git clone + git annex get)"
        ),
        "scheme_source": (
            "TotalSpineSeg tss_map.json (C1 = 11, C2-C3 = 63, ...); real files for 4 subjects "
            "(Siemens, Philips, GE) contained no other values"
        ),
    },
    "neck-positions": {
        "name": "neck positions (OpenNeuro ds004507)",
        "roles": "B (posture robustness)",
        "data": "10 healthy subjects x flexion / neutral / extension; sagittal T2w 0.6 mm",
        "labels": "manual cord masks; manual disc points",
        "license": "CC0",
        "cite": "Bedard et al., Scientific Reports 2023, doi:10.1038/s41598-023-40731-3; OpenNeuro ds004507",
        "get": "python demo/research_datasets_demo.py fetch neck-positions",
        "scheme_source": "SCT disc-point convention (3 = C2-C3), checked visually on one subject",
    },
    "spider": {
        "name": "SPIDER (lumbar)",
        "roles": "B, D (grading source)",
        "data": "218 patients, 447 sagittal T1/T2/T2-SPACE series, 4 hospitals",
        "labels": (
            "vertebrae 1-25 and discs 201-225 numbered from the bottom (L5 = 1, L5/S1 = 201), "
            "canal 100, partial vertebrae 101-125; per-disc Pfirrmann, Modic, herniation"
        ),
        "license": "CC BY 4.0",
        "cite": (
            "van der Graaf et al., Scientific Data 2024, doi:10.1038/s41597-024-03090-w; "
            "Zenodo doi:10.5281/zenodo.10159290"
        ),
        "get": (
            "python demo/research_datasets_demo.py fetch spider (one scan). Full dataset: "
            "images.zip, masks.zip, overview.csv and radiological_gradings.csv from "
            "https://zenodo.org/records/10159290, both archives unzipped into one folder"
        ),
        "scheme_source": (
            "SPIDER dataset README and loader (github.com/cdoswald/SPIDER). On 5 real patients "
            "the graded discs matched disc mask values 201 and up, and vertebra masks "
            "include the posterior elements. Patients 107 and 152 number grades from 0 and are "
            "shifted by one to match their masks"
        ),
    },
    "rsna-lumbar": {
        "name": "RSNA 2024 lumbar degenerative (LumbarDISC)",
        "roles": "D (grading source)",
        "data": "about 2,700 lumbar MRI studies: sagittal T1, sagittal T2/STIR, axial T2",
        "labels": (
            "severity (normal/mild, moderate, severe) per condition and level L1/L2-L5/S1 with "
            "point coordinates; no masks"
        ),
        "license": "non-commercial research and education only; no redistribution",
        "cite": "RSNA LumbarDISC dataset, Radiology: Artificial Intelligence 2026, doi:10.1148/ryai.250480",
        "get": (
            "Accept the Kaggle competition rules and set KAGGLE_API_TOKEN, then: python "
            "demo/research_datasets_demo.py fetch rsna-lumbar (labels plus one study's slices). "
            "Full data: kaggle competitions download rsna-2024-lumbar-spine-degenerative-classification, "
            "or https://mira.rsna.org/dataset/6"
        ),
        "scheme_source": (
            "RSNA AI-Challenge-Data wiki; Kaggle and MIRA spellings both accepted. Real Kaggle "
            "files checked on 3 studies and all three condition types; grades match train.csv"
        ),
    },
}


def run_catalog(as_json: bool) -> int:
    if as_json:
        print(json.dumps(CATALOG, indent=2))
        return 0
    for key, item in CATALOG.items():
        print(f"{key}  -  {item['name']}  [{item['roles']}]")
        for field_name in ("data", "labels", "license", "get", "scheme_source"):
            wrapped = textwrap.fill(
                item[field_name], width=96, initial_indent="    ", subsequent_indent="      "
            )
            print(wrapped.replace("    ", f"    {field_name}: ", 1))
        print()
    return 0


# --------------------------------------------------------------------------
# Fetching the open OpenNeuro datasets
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class RemoteFile:
    path: str
    required: bool = True


def whole_spine_files(subject: str) -> list[RemoteFile]:
    labels = f"derivatives/labels/{subject}/anat/{subject}_T2w_label-spine_dseg"
    return [
        RemoteFile("dataset_description.json"),
        RemoteFile("participants.tsv"),
        RemoteFile(f"{subject}/anat/{subject}_T2w.nii.gz"),
        RemoteFile(f"{subject}/anat/{subject}_T2w.json", required=False),
        RemoteFile(f"{labels}.nii.gz"),
        RemoteFile(f"{labels}.json", required=False),
    ]


def neck_positions_files(subject: str) -> list[RemoteFile]:
    files = [RemoteFile("dataset_description.json"), RemoteFile("participants.tsv")]
    for session in ("ses-headNormal", "ses-headUp", "ses-headDown"):
        stem = f"{subject}_{session}_T2w"
        labels = f"derivatives/labels/{subject}/{session}/anat/{stem}"
        files += [
            RemoteFile(f"{subject}/{session}/anat/{stem}.nii.gz", required=False),
            RemoteFile(f"{subject}/{session}/anat/{stem}.json", required=False),
            RemoteFile(f"{labels}_seg-manual.nii.gz", required=False),
            RemoteFile(f"{labels}_labels-disc-manual.nii.gz", required=False),
        ]
    return files


OPENNEURO_DATASETS: dict[str, tuple[str, str, Callable[[str], list[RemoteFile]]]] = {
    "whole-spine": ("ds005616", "sub-amuMD", whole_spine_files),
    "neck-positions": ("ds004507", "sub-002", neck_positions_files),
}

SPINE_GENERIC_RAW = "https://raw.githubusercontent.com/spine-generic/data-multi-subject/master"
# Public copy of the dataset's git-annex objects (the "computecanada-public" remote).
SPINE_GENERIC_OBJECTS = (
    "https://object-arbutus.alliancecan.ca/4f21233170e74c7d8653d790029d4ce2:def-jcohen-data-multi-subject"
)
SPIDER_FILES = "https://zenodo.org/api/records/10159290/files"

SPINE_GENERIC_COMMANDS = """\
git clone https://github.com/spine-generic/data-multi-subject {dest}
cd {dest}
git annex init
git annex get {subject}/anat/{subject}_T2w.nii.gz \\
    derivatives/labels/{subject}/anat/{subject}_T2w_label-spine_dseg.nii.gz \\
    derivatives/labels/{subject}/anat/{subject}_T2w_label-discs_dlabel.nii.gz"""


TRANSIENT_HTTP_CODES = {429, 500, 502, 503, 504}


def with_retries(action: Callable[[], Any], attempts: int = 4) -> Any:
    """Retry dropped connections and rate-limit or server errors with backoff (1, 2, 4 s)."""

    for attempt in range(attempts):
        try:
            return action()
        except urllib.error.HTTPError as exc:
            if exc.code not in TRANSIENT_HTTP_CODES or attempt == attempts - 1:
                raise
        except (OSError, http.client.HTTPException):
            if attempt == attempts - 1:
                raise
        time.sleep(2**attempt)
    raise AssertionError("unreachable")


def read_url(url: str, headers: dict[str, str] | None = None, timeout: int = 300) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "VIP-Fall-2026-demo/1.0", **(headers or {})})

    def read() -> bytes:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.read()

    return with_retries(read)


def save_url(url: str, path: Path) -> None:
    data = read_url(url)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def annex_key(pointer: bytes) -> str | None:
    """Return the git-annex key from a pointer file or symlink target, else None."""

    text = pointer[:1024].decode("utf-8", "replace").strip()
    name = text.rsplit("/", 1)[-1]
    if "/annex/objects/" in text and name.startswith(("SHA256E-", "SHA256-", "MD5E-")):
        return name
    return None


def fetch_spine_generic(subject: str | None, target: Path) -> int:
    """Download one subject without git-annex: read each pointer from GitHub, then its object."""

    subject = subject or "sub-amu01"
    labels = f"derivatives/labels/{subject}/anat/{subject}_T2w"
    plan = [
        RemoteFile("participants.tsv"),
        RemoteFile("dataset_description.json"),
        RemoteFile(f"{subject}/anat/{subject}_T2w.nii.gz"),
        RemoteFile(f"{subject}/anat/{subject}_T2w.json", required=False),
        RemoteFile(f"{labels}_label-spine_dseg.nii.gz"),
        RemoteFile(f"{labels}_label-discs_dlabel.nii.gz", required=False),
    ]
    try:
        for remote in plan:
            local = target / remote.path
            if local.exists() and local.stat().st_size > 1024:
                continue
            try:
                content = read_url(f"{SPINE_GENERIC_RAW}/{remote.path}")
            except urllib.error.HTTPError as exc:
                if exc.code == 404 and not remote.required:
                    continue
                raise
            key = annex_key(content)
            if key:
                content = read_url(f"{SPINE_GENERIC_OBJECTS}/{key}")
            local.parent.mkdir(parents=True, exist_ok=True)
            local.write_bytes(content)
            print(f"  {remote.path}")
    except urllib.error.HTTPError as exc:
        print(f"Direct download failed ({exc.code}: {exc.url}). Use git-annex instead:\n")
        print(SPINE_GENERIC_COMMANDS.format(dest=target, subject=subject))
        return 1
    print(f"spine-generic: {subject} in {target}")
    print(f"Next: python demo/research_datasets_demo.py show spine-generic --root {target}")
    return 0


class HttpRangeReader(io.RawIOBase):
    """Seekable read-only file over HTTP range requests, so zipfile can pull out one member."""

    def __init__(self, url: str) -> None:
        request = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "VIP-Fall-2026-demo/1.0"})

        def head() -> tuple[str, int]:
            with urllib.request.urlopen(request, timeout=60) as response:
                return response.geturl(), int(response.headers["Content-Length"])

        self.url, self.size = with_retries(head)  # the final URL after redirects
        self.position = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}[whence]
        self.position = base + offset
        return self.position

    def readinto(self, buffer: Any) -> int:
        if self.position >= self.size or len(buffer) == 0:
            return 0
        end = min(self.size, self.position + len(buffer)) - 1
        data = read_url(self.url, {"Range": f"bytes={self.position}-{end}"})
        if len(data) != end - self.position + 1:
            raise OSError(f"server ignored the range request for {self.url}")
        buffer[: len(data)] = data
        self.position += len(data)
        return len(data)


def extract_remote_member(url: str, member: str, target: Path) -> Path:
    with zipfile.ZipFile(io.BufferedReader(HttpRangeReader(url), buffer_size=1 << 20)) as archive:
        names = archive.namelist()
        if member not in names:
            examples = ", ".join(sorted(n for n in names if n.endswith(".mha"))[:6])
            raise SystemExit(f"{member} is not in {url}. Examples: {examples}")
        return Path(archive.extract(member, target))


def fetch_spider(scan_id: str | None, target: Path) -> int:
    """Download the two CSVs and one scan's image and mask from the Zenodo record."""

    scan_id = scan_id or "1_t2"
    for name in ("overview.csv", "radiological_gradings.csv"):
        if not (target / name).exists():
            save_url(f"{SPIDER_FILES}/{name}/content", target / name)
            print(f"  {name}")
    for archive in ("images", "masks"):
        member = f"{archive}/{scan_id}.mha"
        if not (target / member).exists():
            extract_remote_member(f"{SPIDER_FILES}/{archive}.zip/content", member, target)
            print(f"  {member}")
    print(f"spider: {scan_id} in {target} (no full archive downloaded)")
    print(f"Next: python demo/research_datasets_demo.py show spider --root {target} --id {scan_id}")
    return 0


def kaggle_download(file_name: str, target: Path) -> None:
    """Download one competition file with the Kaggle client, unzipping if Kaggle zipped it."""

    import shutil
    import subprocess

    if shutil.which("kaggle") is None:
        raise SystemExit(
            "fetch rsna-lumbar needs the Kaggle client and your API token: pip install kaggle, then "
            "set KAGGLE_API_TOKEN (or ~/.kaggle/access_token) and accept the competition rules at "
            f"https://www.kaggle.com/competitions/{RSNA_COMPETITION}/rules"
        )
    folder = (target / file_name).parent
    folder.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        ["kaggle", "competitions", "download", RSNA_COMPETITION, "-f", file_name, "-p", str(folder)],
        capture_output=True, text=True, check=False,
    )
    zipped = folder / (Path(file_name).name + ".zip")
    if zipped.exists():
        with zipfile.ZipFile(zipped) as archive:
            archive.extractall(folder)
        zipped.unlink()
    if result.returncode != 0 or not (target / file_name).exists():
        detail = (result.stderr or result.stdout).strip().splitlines()[-1:] or ["no output"]
        hint = " Have you accepted the competition rules?" if "403" in detail[0] else ""
        raise SystemExit(f"Kaggle download of {file_name} failed: {detail[0]}.{hint}")


def fetch_rsna_lumbar(study_id: str | None, target: Path) -> int:
    """Download the three label tables and the slices `show` draws for one study."""

    for name in RSNA_TABLES:
        if not (target / name).exists():
            kaggle_download(name, target)
            print(f"  {name}")
    study_id = study_id or read_csv_rows(target / "train.csv")[0]["study_id"]
    for condition in RSNA_CONDITIONS:
        _, series_id, instance, _ = rsna_slice(target, study_id, condition)
        dicom = rsna_dicom_path(study_id, series_id, instance)
        if not (target / dicom).exists():
            kaggle_download(dicom, target)
            print(f"  {dicom}")
    print(f"rsna-lumbar: study {study_id} in {target} (non-commercial use; do not redistribute)")
    print(f"Next: python demo/research_datasets_demo.py show rsna-lumbar --root {target} --id {study_id}")
    return 0


# CSpineSeg comes from MIDRC, a Gen3 data commons. The user's own API key buys an access token, the
# token buys a short-lived signed URL per bundle, and each zip is checked against MIDRC's index.
MIDRC_URL = "https://data.midrc.org"  # --midrc-url or the MIDRC_URL environment variable override it
# The dataset's four download links (mds/metadata/H6K0-A61V, gen3_discovery.data_download_links),
# smallest first. What each holds is from the data descriptor.
CSPINESEG_BUNDLES = {
    "structured": "dg.MD1R/ee75bf02-33e9-4d89-ba0a-868dd4aec81c",  # Structured Data TSVs: 6 tables, 1 MB
    "segmentation": "dg.MD1R/cb8f608a-f67a-437b-a2e2-85679d13f79e",  # Segmentation Files: masks, 18 MB
    "annotation": "dg.MD1R/b6d85fe2-5b5c-4ccd-b172-75b37d32ded5",  # Annotation Files: NIfTI images, 5.2 GB
    "imaging": "dg.MD1R/c2364376-ff71-409c-ab74-76b3a0c7ec04",  # MRI Image Files: DICOM zips, 8.4 GB
}
MIDRC_KEY_HELP = f"""\
fetch cspineseg needs your own MIDRC API key. Every user needs their own MIDRC account and must
accept the MIDRC Data Use Agreement; do not share accounts, keys or downloaded data.
  1. Register and log in at {MIDRC_URL}, accepting the Data Use Agreement
     (https://www.midrc.org/midrc-data-use-agreement).
  2. On your profile page, {MIDRC_URL}/identity, click "Create API key". This downloads
     credentials.json, which holds your api_key and key_id.
  3. Run fetch cspineseg --credentials /path/to/credentials.json, or set MIDRC_API_KEY to the api_key.
Keep credentials.json and the data out of Git."""


def bundle_names(text: str) -> list[str]:
    """Parse --bundles (comma-separated names) into download order."""

    names = {name.strip() for name in text.split(",") if name.strip()}
    if not names or names - set(CSPINESEG_BUNDLES):
        raise argparse.ArgumentTypeError(f"expected names from {', '.join(CSPINESEG_BUNDLES)}; got {text!r}")
    return [name for name in CSPINESEG_BUNDLES if name in names]


def midrc_base(option: str | None) -> str:
    """--midrc-url, else $MIDRC_URL, else data.midrc.org. Plain http is accepted only for localhost tests."""

    base = (option or os.environ.get("MIDRC_URL") or MIDRC_URL).rstrip("/")
    parts = urllib.parse.urlsplit(base)
    local = parts.scheme == "http" and parts.hostname in ("127.0.0.1", "localhost")
    if parts.scheme != "https" and not local:
        raise SystemExit("--midrc-url and MIDRC_URL must start with https:// (http only for localhost)")
    return base


def midrc_api_key(credentials: Path | None) -> str:
    """The api_key from --credentials (credentials.json), else $MIDRC_API_KEY, else exit with setup steps."""

    if credentials is None:
        key: Any = os.environ.get("MIDRC_API_KEY", "")
    else:
        try:
            key = json.loads(credentials.read_text(encoding="utf-8")).get("api_key", "")
        except (OSError, ValueError, AttributeError) as exc:
            raise SystemExit(
                f"Cannot read an api_key from {credentials} ({type(exc).__name__}).\n\n{MIDRC_KEY_HELP}"
            ) from None
    if not isinstance(key, str) or not key.strip():
        raise SystemExit(MIDRC_KEY_HELP)
    return key.strip()


def midrc_json(url: str, token: str = "", body: dict[str, str] | None = None) -> Any:
    """GET a MIDRC endpoint, or POST it a JSON body, and parse the JSON reply (with retries)."""

    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(url, data=data, headers={"User-Agent": "VIP-Fall-2026-demo/1.0"})
    if body is not None:
        request.add_header("Content-Type", "application/json")
    if token:
        request.add_unredirected_header("Authorization", f"Bearer {token}")  # never sent on to a redirect

    def call() -> Any:
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.load(response)

    return with_retries(call)


def midrc_file_record(base: str, guid: str) -> tuple[str, int, str]:
    """A file's name, size and MD5 from MIDRC's public index (no login needed)."""

    record = midrc_json(f"{base}/index/index/{guid}")
    try:
        name, size, md5 = Path(record["file_name"]).name, int(record["size"]), str(record["hashes"]["md5"])
    except (KeyError, TypeError, ValueError):
        raise SystemExit(f"MIDRC's index has no file name, size and MD5 for {guid}.") from None
    if not name.endswith(".zip"):
        raise SystemExit(f"MIDRC's index names {guid} {name!r}; expected a zip.")
    return name, size, md5


class MidrcSession:
    """Swaps the user's API key for access tokens and asks MIDRC for signed download URLs."""

    def __init__(self, base: str, api_key: str) -> None:
        self.base, self.api_key, self.token = base, api_key, ""

    def renew_token(self) -> None:
        url = f"{self.base}/user/credentials/cdis/access_token"
        try:
            reply = midrc_json(url, body={"api_key": self.api_key})
        except urllib.error.HTTPError as exc:
            if exc.code not in (400, 401, 403):
                raise
            raise SystemExit(
                f"MIDRC rejected the API key (HTTP {exc.code}). Keys expire and can be revoked; "
                f"create a new one at {MIDRC_URL}/identity."
            ) from None
        self.token = reply.get("access_token", "") if isinstance(reply, dict) else ""
        if not self.token:
            raise SystemExit("MIDRC did not return an access token for the API key.")

    def signed_url(self, guid: str) -> str:
        """A new signed URL for one file. On HTTP 401/403 (the token lasts about an hour) renew it once."""

        url = f"{self.base}/user/data/download/{guid}?protocol=s3"
        for renewed in (False, True):
            if renewed or not self.token:
                self.renew_token()
            try:
                reply = midrc_json(url, token=self.token)
            except urllib.error.HTTPError as exc:
                if exc.code not in (401, 403):
                    raise
                if renewed:
                    raise SystemExit(
                        f"MIDRC refused the download (HTTP {exc.code}). Log in at {MIDRC_URL} with the "
                        "account that made the key and accept the Data Use Agreement."
                    ) from None
                continue
            signed = reply.get("url", "") if isinstance(reply, dict) else ""
            if not isinstance(signed, str) or not signed.startswith(("https://", "http://")):
                raise SystemExit(f"MIDRC returned no download URL for {guid}.")
            return signed
        raise AssertionError("unreachable")


def file_md5(path: Path) -> str:
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def download_bundle(session: MidrcSession, guid: str, size: int, md5: str, path: Path) -> None:
    """Stream one file into <path>.part, resuming a partial one, then check its size and MD5 and rename it.

    Each attempt asks for a new signed URL, because signed URLs expire.
    """

    part = path.with_name(path.name + ".part")

    def attempt() -> None:
        have = part.stat().st_size if part.exists() else 0
        if have == size:
            return
        request = urllib.request.Request(
            session.signed_url(guid), headers={"User-Agent": "VIP-Fall-2026-demo/1.0"}
        )
        if 0 < have < size:
            request.add_header("Range", f"bytes={have}-")
        with urllib.request.urlopen(request, timeout=300) as response:
            resume = 0 < have < size and response.status == 206  # 200: the server sent the whole file
            with part.open("ab" if resume else "wb") as handle:
                while chunk := response.read(1 << 20):
                    handle.write(chunk)
        if part.stat().st_size < size:
            raise ConnectionError("the download stopped early")  # retried from where it stopped

    with_retries(attempt)
    got = part.stat().st_size
    if got != size or file_md5(part) != md5:
        part.unlink()
        problem = "MD5" if got == size else f"size ({got:,} bytes, expected {size:,})"
        raise SystemExit(
            f"{path.name}: the {problem} does not match MIDRC's index, so the download was deleted. "
            "Run the same command to download it again."
        )
    part.replace(path)


def extract_bundle(archive_path: Path, target: Path) -> int:
    """Unzip a bundle into target, keeping its folders, and return the number of files.

    Refuses, before writing anything, members with absolute paths or '..' that would land outside target.
    """

    try:
        with zipfile.ZipFile(archive_path) as archive:
            names = archive.namelist()
            for name in names:
                member = PurePosixPath(name.replace("\\", "/"))
                if member.is_absolute() or ".." in member.parts or PureWindowsPath(name).drive:
                    raise SystemExit(
                        f"{archive_path.name} has an unsafe path ({name!r}); nothing was unzipped."
                    )
            archive.extractall(target)
    except zipfile.BadZipFile:
        raise SystemExit(f"{archive_path.name} is not a readable zip; delete it and fetch again.") from None
    return sum(not name.endswith("/") for name in names)


def request_error(exc: Exception) -> str:
    """Why a request failed, without its URL: a signed URL grants access to the data."""

    if isinstance(exc, urllib.error.HTTPError):
        return f"HTTP {exc.code}"
    if isinstance(exc, urllib.error.URLError):
        return str(exc.reason)
    return (str(exc) if isinstance(exc, OSError) else "") or type(exc).__name__


def fetch_cspineseg(target: Path, bundles: list[str] | None = None, credentials: Path | None = None,
                    midrc_url: str | None = None, extract: bool = True) -> int:
    """Download CSpineSeg's MIDRC bundles with the user's own API key, check them and unzip them."""

    api_key = midrc_api_key(credentials)
    session = MidrcSession(midrc_base(midrc_url), api_key)
    bundles = bundles or list(CSPINESEG_BUNDLES)
    step = "reading MIDRC's file index"
    try:
        records = {name: midrc_file_record(session.base, CSPINESEG_BUNDLES[name]) for name in bundles}
        total = sum(size for _, size, _ in records.values())
        print(f"cspineseg: {', '.join(bundles)} ({total / 1e9:.2f} GB) into {target}")
        target.mkdir(parents=True, exist_ok=True)
        for name, (file_name, size, md5) in records.items():
            step = f"fetching {name}"
            path, marker = target / file_name, target / f".extracted_{Path(file_name).stem}"
            head = f"  {name:<14}{size / 1e9:.2f} GB"
            if extract and marker.exists():
                print(f"{head}  skipped (already downloaded and unzipped)")
                continue
            if path.exists() and path.stat().st_size == size:
                print(f"{head}  skipped (already downloaded)")
            else:
                print(f"{head}  downloading", flush=True)
                download_bundle(session, CSPINESEG_BUNDLES[name], size, md5, path)
                print(f"{head}  done (size and MD5 match MIDRC's index)")
            if extract:
                print(f"  {name:<14}unzipping", flush=True)
                count = extract_bundle(path, target)
                marker.write_text(f"{file_name}\n", encoding="utf-8")
                print(f"  {name:<14}unzipped {count} files")
    except (OSError, http.client.HTTPException) as exc:
        raise SystemExit(
            f"fetch cspineseg stopped ({step}): {request_error(exc)}. Run the same command again; "
            "a partial download resumes where it stopped."
        ) from None
    print(f"cspineseg: {target} (MIDRC Data Use Agreement: keep the data out of Git and do not share it)")
    if extract:
        print(f"Next: python demo/research_datasets_demo.py show cspineseg --root {target} --query-midrc")
    return 0


def run_fetch(key: str, subject: str | None, dest: Path | None, *, bundles: list[str] | None = None,
              credentials: Path | None = None, midrc_url: str | None = None, extract: bool = True) -> int:
    if key == "cspineseg":
        if subject:
            raise SystemExit("fetch cspineseg downloads whole MIDRC bundles, so --id does not apply; "
                             "pick bundles with --bundles.")
        return fetch_cspineseg(dest or Path("data/cspineseg"), bundles, credentials, midrc_url, extract)
    if key == "spine-generic":
        return fetch_spine_generic(subject, dest or Path("data/spine-generic"))
    if key == "spider":
        return fetch_spider(subject, dest or Path("data/spider"))
    if key == "rsna-lumbar":
        return fetch_rsna_lumbar(subject, dest or Path("data/rsna-lumbar"))
    if key not in OPENNEURO_DATASETS:
        print(f"{CATALOG[key]['name']} cannot be fetched by this demo.")
        print(f"How to get it: {CATALOG[key]['get']}")
        print(f"Licence: {CATALOG[key]['license']}")
        return 0

    dataset_id, default_subject, plan = OPENNEURO_DATASETS[key]
    subject = subject or default_subject
    target = dest or Path("data") / key
    present: list[str] = []
    for remote in plan(subject):
        local = target / remote.path
        if not (local.exists() and local.stat().st_size > 0):
            url = f"{OPENNEURO_S3}/{dataset_id}/{remote.path}"
            try:
                save_url(url, local)
            except urllib.error.HTTPError as exc:
                if exc.code in (403, 404) and not remote.required:
                    continue  # not every scan has every label file
                raise SystemExit(f"Download failed ({exc.code}) for {url}") from exc
            print(f"  {remote.path}")
        present.append(remote.path)
    if not any(path.endswith("_T2w.nii.gz") for path in present):
        raise SystemExit(f"No T2w image was found for {subject} in {dataset_id}.")
    print(f"{key}: {len(present)} files for {subject} in {target}")
    print(f"Next: python demo/research_datasets_demo.py show {key} --root {target}")
    return 0


# --------------------------------------------------------------------------
# Label schemes: what each label value means
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Structure:
    kind: str  # vertebral_body, vertebra, partial_vertebra, disc, canal, cord, sacrum
    name: str | None = None  # level written on the figure, e.g. "C3" or "C3-C4"
    anatomical: bool = False  # False when the dataset only numbers structures relatively


def disc_between(upper: str) -> str:
    index = VERTEBRAE.index(upper)
    lower = VERTEBRAE[index + 1] if index + 1 < len(VERTEBRAE) else "S"
    return f"{upper}-{lower}"


def cspineseg_structure(value: int) -> Structure | None:
    return {1: Structure("vertebral_body"), 2: Structure("disc")}.get(value)


# TotalSpineSeg's published map (totalspineseg/resources/labels_maps/tss_map.json).
TSS_MAP = {
    "SC": 1, "CSF": 2,
    "C1": 11, "C2": 12, "C3": 13, "C4": 14, "C5": 15, "C6": 16, "C7": 17,
    "T1": 21, "T2": 22, "T3": 23, "T4": 24, "T5": 25, "T6": 26, "T7": 27, "T8": 28,
    "T9": 29, "T10": 30, "T11": 31, "T12": 32,
    "L1": 41, "L2": 42, "L3": 43, "L4": 44, "L5": 45, "L6": 46, "L7": 47, "sacrum": 50,
    "C2-C3": 63, "C3-C4": 64, "C4-C5": 65, "C5-C6": 66, "C6-C7": 67, "C7-T1": 71,
    "T1-T2": 72, "T2-T3": 73, "T3-T4": 74, "T4-T5": 75, "T5-T6": 76, "T6-T7": 77,
    "T7-T8": 78, "T8-T9": 79, "T9-T10": 80, "T10-T11": 81, "T11-T12": 82, "T12-L1": 91,
    "L1-L2": 92, "L2-L3": 93, "L3-L4": 94, "L4-L5": 95, "L5-S": 100,
}


def _tss_structure(name: str) -> Structure:
    if name == "SC":
        return Structure("cord")
    if name == "CSF":
        return Structure("canal")
    if name == "sacrum":
        return Structure("sacrum", "S", True)
    return Structure("disc" if "-" in name else "vertebra", name, True)


TSS_STRUCTURES = {value: _tss_structure(name) for name, value in TSS_MAP.items()}


def tss_structure(value: int) -> Structure | None:
    return TSS_STRUCTURES.get(value)


def whole_spine_structure(value: int) -> Structure | None:
    """whole-spine T2w labels count down from the top: vertebra 41 = C1, disc 224 = C2-C3."""

    if 41 - len(VERTEBRAE) < value <= 41:
        return Structure("vertebra", VERTEBRAE[41 - value], True)
    if 225 - len(VERTEBRAE) < value <= 224:
        return Structure("disc", disc_between(VERTEBRAE[225 - value]), True)
    if value == 92:  # one subject (sub-unfErssm020): vertebra-sized, directly below the L5-S disc
        return Structure("sacrum", "S", True)
    return None


def spider_structure(value: int) -> Structure | None:
    """SPIDER numbers from the bottom: V1 is usually L5 and D1 usually L5/S1."""

    if 1 <= value <= 25:
        return Structure("vertebra", f"V{value}")
    if value == 100:
        return Structure("canal")
    if 101 <= value <= 125:
        return Structure("partial_vertebra", f"V{value - 100}")
    if 201 <= value <= 225:
        return Structure("disc", f"D{value - 200}")
    return None


def cord_structure(value: int) -> Structure | None:
    return Structure("cord") if value == 1 else None


def sct_point_name(value: int) -> str | None:
    """Spinal Cord Toolbox disc points: 1 = top of C1, 2 = C1-C2, 3 = C2-C3, ..."""

    if value == 1:
        return "C1 top"
    if 2 <= value <= len(VERTEBRAE) + 1:
        return disc_between(VERTEBRAE[value - 2])
    return None


# --------------------------------------------------------------------------
# Volumes and panels
# --------------------------------------------------------------------------

@dataclass
class Volume:
    image: Any  # 3D array in RAS+ voxel order
    zooms: tuple[float, float, float]
    labels: Any = None  # 3D integer array, same grid
    points: list[tuple[int, int, int, int]] = field(default_factory=list)  # x, y, z, value


@dataclass
class Mark:
    row: float
    col: float
    text: str
    color: str = "#facc15"
    marker: str | None = None
    anchor: str = "left"  # "right" puts the text to the left of the point, ending at it


@dataclass
class Panel:
    key: str
    title: str
    image: Any  # 2D display array
    aspect: float
    footer: str
    labels: Any = None
    structures: dict[int, Structure] = field(default_factory=dict)
    marks: list[Mark] = field(default_factory=list)
    oriented: bool = True  # superior up, anterior left
    record: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def require_dependencies() -> None:
    if np is None or nib is None:
        raise SystemExit("This command needs the demo dependencies: pip install -r demo/requirements.txt")


def check_local_file(path: Path) -> Path:
    """Fail clearly on missing files and on git-annex files that were never downloaded."""

    if path.is_symlink() and not path.exists():
        raise SystemExit(f"{path} is a git-annex placeholder. Run: git annex get {path}")
    if not path.exists():
        raise SystemExit(f"Missing file: {path}")
    if path.stat().st_size < 1024 and path.read_bytes()[:15] == b"/annex/objects/":
        raise SystemExit(f"{path} is a git-annex pointer. Run: git annex get {path}")
    return path


def load_nifti_ras(path: Path) -> tuple[Any, tuple[float, float, float]]:
    image = nib.as_closest_canonical(nib.load(str(check_local_file(path))))
    zooms = tuple(float(v) for v in np.sqrt((image.affine[:3, :3] ** 2).sum(axis=0)))
    return image, zooms


def label_array(image: Any) -> Any:
    return np.rint(np.asarray(image.dataobj)).astype(np.int32)


def points_from_labels(labels: Any) -> list[tuple[int, int, int, int]]:
    return [(int(x), int(y), int(z), int(labels[x, y, z])) for x, y, z in np.argwhere(labels > 0)]


def sagittal_view(plane: Any) -> Any:
    """plane is volume[x] with axes (A, S); return rows S (top = superior), cols A (left = anterior)."""

    return plane.T[::-1, ::-1]


def display_range(image: Any) -> tuple[float, float]:
    finite = image[np.isfinite(image)]
    if not finite.size:
        return 0.0, 1.0
    low, high = np.percentile(finite, [1, 99.5])
    return (float(low), float(high)) if high > low else (float(finite.min()), float(finite.min()) + 1.0)


def map_values(
    values: Any, structure_of: Callable[[int], Structure | None]
) -> tuple[dict[int, Structure], list[int]]:
    structures: dict[int, Structure] = {}
    unexpected: list[int] = []
    for value in (int(v) for v in values if int(v) != 0):
        structure = structure_of(value)
        if structure is None:
            unexpected.append(value)
        else:
            structures[value] = structure
    return structures, unexpected


def sagittal_panel(
    key: str,
    title: str,
    volume: Volume,
    structure_of: Callable[[int], Structure | None],
    footer: str,
    point_name: Callable[[int], str | None] | None = None,
    suffixes: dict[int, str] | None = None,
) -> Panel:
    """Pick the sagittal slice with the most labelled voxels and map labels to level names."""

    n_x, n_y, n_z = volume.image.shape
    structures: dict[int, Structure] = {}
    warnings: list[str] = []
    x: int | None = None
    if volume.labels is not None:
        structures, unexpected = map_values(np.unique(volume.labels), structure_of)
        if unexpected:
            warnings.append(f"label values not in this dataset's scheme: {unexpected}")
        spinal = np.isin(volume.labels, [v for v, s in structures.items() if s.kind not in ("canal", "cord")])
        if spinal.any():
            x = int(np.argmax(spinal.reshape(n_x, -1).sum(axis=1)))
    if x is None and volume.points:
        x = int(np.median([p[0] for p in volume.points]))
    if x is None and volume.labels is not None and (volume.labels > 0).any():
        x = int(np.argmax((volume.labels > 0).reshape(n_x, -1).sum(axis=1)))
    if x is None:
        x = n_x // 2

    image2d = sagittal_view(volume.image[x].astype(np.float32))
    labels2d = sagittal_view(volume.labels[x]) if volume.labels is not None else None
    marks: list[Mark] = []
    if labels2d is not None:
        for value, structure in structures.items():
            rows, cols = np.nonzero(labels2d == value)
            if structure.name and rows.size >= 10:
                text = structure.name + ((suffixes or {}).get(value, ""))
                # Write the name just in front of the structure's anterior edge.
                marks.append(Mark(float(rows.mean()), float(cols.min()), text, anchor="right"))
    point_names: dict[int, str] = {}
    for px, py, pz, value in volume.points:
        name = point_name(value) if point_name else str(value)
        if name is None:
            warnings.append(f"point value {value} not in the disc-point convention")
            name = f"?{value}"
        point_names[value] = name
        marks.append(Mark(float(n_z - 1 - pz), float(n_y - 1 - py), name, "#f472b6", "+"))

    record = {
        "slice_index_left_right": x,
        "volume_shape_ras": [int(v) for v in volume.image.shape],
        "voxel_size_mm_ras": [round(v, 3) for v in volume.zooms],
        "label_values": {
            str(v): {"kind": s.kind, "level": s.name, "anatomical_level": s.anatomical}
            for v, s in sorted(structures.items())
        },
        "disc_points": {str(v): n for v, n in sorted(point_names.items())},
    }
    return Panel(
        key=key,
        title=title,
        image=image2d,
        aspect=volume.zooms[2] / volume.zooms[1],
        footer=footer,
        labels=labels2d,
        structures=structures,
        marks=marks,
        record=record,
        warnings=warnings,
    )


def connected_components_2d(mask: Any) -> list[Any]:
    """Return a list of (N, 2) row/col arrays, one per 4-connected component."""

    remaining = mask.copy()
    components = []
    for start in zip(*np.nonzero(mask)):
        if not remaining[start]:
            continue
        stack, pixels = [start], []
        remaining[start] = False
        while stack:
            r, c = stack.pop()
            pixels.append((r, c))
            for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                if 0 <= nr < mask.shape[0] and 0 <= nc < mask.shape[1] and remaining[nr, nc]:
                    remaining[nr, nc] = False
                    stack.append((nr, nc))
        components.append(np.array(pixels))
    return components


def number_discs_top_down(panel: Panel, disc_value: int = 2, min_pixels: int = 15) -> None:
    """Number disc components 1, 2, ... from the top. These are not level IDs."""

    if panel.labels is None:
        return
    components = [c for c in connected_components_2d(panel.labels == disc_value) if len(c) >= min_pixels]
    components.sort(key=lambda c: c[:, 0].mean())
    for index, pixels in enumerate(components, start=1):
        row, col = float(pixels[:, 0].mean()), float(pixels[:, 1].min())
        panel.marks.append(Mark(row, col, f"#{index}", anchor="right"))
    panel.record["discs_numbered_top_down"] = len(components)


# --------------------------------------------------------------------------
# Dataset loaders
# --------------------------------------------------------------------------

def read_participant(root: Path, subject: str) -> dict[str, str]:
    path = root / "participants.tsv"
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            row = {k.strip(): (v or "").strip() for k, v in row.items() if k}
            if row.get("participant_id") == subject:
                return {k: v for k, v in row.items() if v and v != "n/a"}
    return {}


def scanner_text(vendor: Any, model: Any = None, field_tesla: Any = None) -> str:
    parts = [str(v).replace("_", " ") for v in (vendor, model) if v not in (None, "", "n/a")]
    if field_tesla not in (None, "", "n/a"):
        try:
            parts.append(f"{float(field_tesla):g}T")
        except (TypeError, ValueError):
            parts.append(str(field_tesla))
    return " ".join(parts)


def nifti_file(path: Path) -> Path:
    """The file a `.nii.gz` path names, or Kaggle's copy of it.

    Kaggle stores uploaded `.nii.gz` files as `.nii`. When a file's gzip header stores a different name,
    Kaggle also puts the `.nii` inside a folder named after the original file. Returns the first of
    these that exists, else `path` unchanged.
    """

    if path.exists() or path.is_symlink() or not path.name.endswith(".nii.gz"):
        return path
    plain = path.with_name(path.name[: -len(".gz")])
    if plain.is_file():
        return plain
    inner = sorted(plain.glob("*.nii")) if plain.is_dir() else []
    return inner[0] if len(inner) == 1 else path


def sidecar_scanner(image_path: Path) -> str:
    if image_path.parent.name.endswith(".nii"):  # Kaggle's folder for a renamed file
        image_path = image_path.parent
    stem = image_path.name.removesuffix(".gz").removesuffix(".nii")
    sidecar = image_path.with_name(f"{stem}.json")
    if not sidecar.exists():
        return ""
    meta = json.loads(sidecar.read_text(encoding="utf-8"))
    return scanner_text(meta.get("Manufacturer"), meta.get("ManufacturersModelName"),
                        meta.get("MagneticFieldStrength"))


def pick_subject(root: Path, subject: str | None, image_for: Callable[[str], Path]) -> str:
    if subject:
        return subject
    for candidate in sorted(p.name for p in root.glob("sub-*") if p.is_dir()):
        path = image_for(candidate)
        if path.exists() or path.is_symlink():
            return candidate
    raise SystemExit(f"No subject folders with a T2w image were found under {root}")


def load_bids_spine(key: str, root: Path, subject: str | None) -> Panel:
    """whole-spine and spine-generic share BIDS names; only the label scheme differs."""

    def image_for(sub: str) -> Path:
        return nifti_file(root / sub / "anat" / f"{sub}_T2w.nii.gz")

    subject = pick_subject(root, subject, image_for)
    label_dir = root / "derivatives" / "labels" / subject / "anat"
    labels_path = nifti_file(label_dir / f"{subject}_T2w_label-spine_dseg.nii.gz")
    image, zooms = load_nifti_ras(image_for(subject))
    labels_image, _ = load_nifti_ras(labels_path)
    labels = label_array(labels_image)
    if labels.shape != image.shape:
        raise SystemExit(f"Image/label shape mismatch for {subject}: {image.shape} vs {labels.shape}")
    points: list[tuple[int, int, int, int]] = []
    disc_points = nifti_file(label_dir / f"{subject}_T2w_label-discs_dlabel.nii.gz")
    if key == "spine-generic" and (disc_points.exists() or disc_points.is_symlink()):
        points = points_from_labels(label_array(load_nifti_ras(disc_points)[0]))

    volume = Volume(np.asarray(image.dataobj, dtype=np.float32), zooms, labels, points)
    if key == "whole-spine":
        structure_of, footer = whole_spine_structure, (
            "whole vertebra incl. posterior elements; anatomical level IDs (manual). CC0."
        )
    else:
        structure_of, footer = tss_structure, (
            "whole vertebra; anatomical level IDs generated by TotalSpineSeg (silver); "
            "pink + = manual disc points. CC-BY 4.0."
        )
    panel = sagittal_panel(
        key, f"{CATALOG[key]['name']}\n{subject}", volume, structure_of, footer,
        point_name=sct_point_name,
    )
    participant = read_participant(root, subject)
    scanner = sidecar_scanner(image_for(subject)) or scanner_text(
        participant.get("manufacturer"), participant.get("manufacturers_model_name")
    )
    panel.record.update({
        "subject": subject,
        "participant": participant,
        "scanner": scanner,
        "files": [
            str(path.relative_to(root))
            for path in (image_for(subject), labels_path)
        ],
    })
    return panel


NECK_SESSIONS = ("ses-headUp", "ses-headNormal", "ses-headDown")


def load_neck_positions(
    root: Path, subject: str | None, sessions: tuple[str, ...] = NECK_SESSIONS
) -> list[Panel]:
    def image_for(sub: str, ses: str) -> Path:
        return nifti_file(root / sub / ses / "anat" / f"{sub}_{ses}_T2w.nii.gz")

    def any_session(sub: str) -> Path:
        found = [image_for(sub, ses) for ses in NECK_SESSIONS if image_for(sub, ses).exists()]
        return found[0] if found else image_for(sub, NECK_SESSIONS[0])

    subject = pick_subject(root, subject, any_session)
    panels = []
    for session in sessions:
        path = image_for(subject, session)
        if not path.exists():
            continue
        image, zooms = load_nifti_ras(path)
        label_dir = root / "derivatives" / "labels" / subject / session / "anat"
        stem = f"{subject}_{session}_T2w"
        cord_path = nifti_file(label_dir / f"{stem}_seg-manual.nii.gz")
        disc_path = nifti_file(label_dir / f"{stem}_labels-disc-manual.nii.gz")
        cord = label_array(load_nifti_ras(cord_path)[0]) if cord_path.exists() else None
        points = points_from_labels(label_array(load_nifti_ras(disc_path)[0])) if disc_path.exists() else []
        volume = Volume(np.asarray(image.dataobj, dtype=np.float32), zooms, cord, points)
        position = session.replace("ses-head", "head ").lower()
        panel = sagittal_panel(
            "neck-positions", f"{CATALOG['neck-positions']['name']}\n{subject}, {position}",
            volume, cord_structure,
            "manual cord mask (yellow) and disc points (pink +). Same person, different neck "
            "posture. CC0." if points else "manual cord mask; no disc points for this scan. CC0.",
            point_name=sct_point_name,
        )
        panel.record.update({"subject": subject, "session": session, "scanner": sidecar_scanner(path),
                             "participant": read_participant(root, subject),
                             "files": [str(path.relative_to(root))]})
        panels.append(panel)
    if not panels:
        raise SystemExit(f"No T2w scans found for {subject} under {root}")
    return panels


def read_expert_list(path: Path) -> set[str]:
    """One expert mask file name per line, a CSV/TSV with a file_name column, or the team Kaggle dataset's
    CSpineSeg_mask_provenance.csv (mask_file and mask_source columns)."""

    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if lines and "mask_source" in lines[0]:
        rows = csv.DictReader(lines, delimiter="\t" if "\t" in lines[0] else ",")
        return {row["mask_file"].strip() for row in rows if row["mask_source"].strip() == "expert"}
    if lines and "file_name" in lines[0]:
        delimiter = "\t" if "\t" in lines[0] else ","
        return {row["file_name"].strip() for row in csv.DictReader(lines, delimiter=delimiter)}
    return {Path(line).name for line in lines}


def query_midrc_expert_files() -> set[str]:
    """Expert (gold) mask file names from MIDRC's public metadata API; no login needed."""

    body = {
        "query": "query ($filter: JSON) { data_file(first: 10000, filter: $filter) { file_name } }",
        "variables": {"filter": {"AND": [
            {"eq": {"project_id": MIDRC_PROJECT}},
            {"eq": {"annotation_method": "Retrospective_expert"}},
        ]}},
    }
    request = urllib.request.Request(
        MIDRC_GUPPY_URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        payload = json.load(response)
    if "errors" in payload:
        raise SystemExit(f"MIDRC query failed: {payload['errors']}")
    return {row["file_name"] for row in payload["data"]["data_file"]}


def load_cspineseg(root: Path, case_id: str | None, experts: set[str] | None) -> Panel:
    pair_key, image_path, mask_path = choose_pair(find_pairs(nifti_paths(root)), case_id)
    image, zooms = load_nifti_ras(image_path)
    labels = label_array(load_nifti_ras(mask_path)[0])
    if experts is None:
        provenance = "unknown (pass --expert-list or --query-midrc)"
    # Match on the case key, not the file name: Kaggle's copy stores the masks as .nii, not .nii.gz.
    elif pair_key in {normalized_pair_key(name)[0] for name in experts}:
        provenance = "expert (gold)"
    else:
        provenance = "model-generated (silver)"
    volume = Volume(np.asarray(image.dataobj, dtype=np.float32), zooms, labels)
    panel = sagittal_panel(
        "cspineseg", f"{CATALOG['cspineseg']['name']}\n{extract_case_id(pair_key)}",
        volume, cspineseg_structure,
        f"vertebral body only (red) and disc (green); no level IDs. Mask: {provenance}.",
    )
    number_discs_top_down(panel)
    panel.record.update({"pair_key": pair_key, "provenance": provenance,
                         "files": [str(image_path.relative_to(root)), str(mask_path.relative_to(root))]})
    return panel


def sitk_to_ras(image: Any) -> tuple[Any, tuple[float, float, float]]:
    """Convert a SimpleITK image (LPS physical space) to a RAS-canonical nibabel image."""

    import SimpleITK as sitk

    array = np.transpose(sitk.GetArrayFromImage(image), (2, 1, 0))
    spacing = np.array(image.GetSpacing())
    direction = np.array(image.GetDirection()).reshape(3, 3)
    affine = np.eye(4)
    affine[:3, :3] = direction * spacing
    affine[:3, 3] = image.GetOrigin()
    affine = np.diag([-1.0, -1.0, 1.0, 1.0]) @ affine
    canonical = nib.as_closest_canonical(nib.Nifti1Image(array, affine))
    zooms = tuple(float(v) for v in np.sqrt((canonical.affine[:3, :3] ** 2).sum(axis=0)))
    return canonical, zooms


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return [{k.strip(): (v or "").strip() for k, v in row.items() if k} for row in csv.DictReader(handle)]


def load_spider(root: Path, scan_id: str | None) -> Panel:
    try:
        import SimpleITK as sitk
    except ImportError as exc:
        raise SystemExit("SPIDER needs SimpleITK: pip install -r demo/requirements.txt") from exc

    images, masks = root / "images", root / "masks"
    # The zips hold images/ and masks/ folders, so Kaggle's unpacked copy has images/images and masks/masks.
    images, masks = (
        folder / folder.name if (folder / folder.name).is_dir() else folder for folder in (images, masks)
    )
    if not images.is_dir() or not masks.is_dir():
        raise SystemExit(f"Expected {images} and {masks}; unzip images.zip and masks.zip into {root}")
    if scan_id is None:
        scans = sorted(p.stem for p in masks.glob("*.mha"))
        t2 = [s for s in scans if s.endswith("_t2")]
        if not scans:
            raise SystemExit(f"No .mha masks found in {masks}")
        scan_id = (t2 or scans)[0]
    image, zooms = sitk_to_ras(sitk.ReadImage(str(check_local_file(images / f"{scan_id}.mha"))))
    mask, _ = sitk_to_ras(sitk.ReadImage(str(check_local_file(masks / f"{scan_id}.mha"))))
    labels = label_array(mask)

    patient = scan_id.split("_")[0]
    grades: dict[str, dict[str, str]] = {}
    gradings_path = root / "radiological_gradings.csv"
    if gradings_path.exists():
        for row in read_csv_rows(gradings_path):
            if row.get("Patient") == patient and row.get("IVD label"):
                # Zenodo records 10159224 and 10159267 head the last column "Pfirrman"; 10159290 renamed it.
                grades[row["IVD label"]] = {("Pfirrman grade" if k == "Pfirrman" else k): v
                                            for k, v in row.items() if k not in ("Patient", "IVD label")}
    overview = {}
    overview_path = root / "overview.csv"
    if overview_path.exists():
        overview = next((r for r in read_csv_rows(overview_path) if r.get("new_file_name") == scan_id), {})

    # Grading "IVD label" k is disc mask value 200 + k (both count from the bottom). Two patients
    # (107, 152) number their grades from 0; with as many grades as masked discs, shift them by one.
    mask_discs = sorted(int(v) - 200 for v in np.unique(labels) if 201 <= v <= 225)
    graded = sorted(int(k) for k in grades if k.isdigit())
    offset = 0
    if graded and mask_discs and graded[0] == 0 and len(graded) == len(mask_discs):
        offset = mask_discs[0]
    by_disc = {f"D{int(k) + offset}": g for k, g in grades.items() if k.isdigit()}
    suffixes = {200 + int(k) + offset: f" Pf{g.get('Pfirrman grade') or '?'}"
                for k, g in grades.items() if k.isdigit()}
    volume = Volume(np.asarray(image.dataobj, dtype=np.float32), zooms, labels)
    panel = sagittal_panel(
        "spider", f"{CATALOG['spider']['name']}\n{scan_id}", volume, spider_structure,
        "whole vertebra; numbered from the bottom (V1 usually L5, D1 usually L5/S1); "
        "Pf = Pfirrmann grade per disc. CC BY 4.0.",
        suffixes=suffixes,
    )
    if offset:
        panel.warnings.append(
            f"this patient's gradings count discs from 0; shifted by {offset} to match the "
            f"{len(mask_discs)} masked discs"
        )
    unmatched = sorted(int(k) for k in grades if k.isdigit() and int(k) + offset not in mask_discs)
    if grades and unmatched:
        panel.warnings.append(f"gradings for IVD labels {unmatched} have no matching disc mask value")
    panel.record.update({
        "scan_id": scan_id,
        "scanner": scanner_text(overview.get("Manufacturer"), None, overview.get("MagneticFieldStrength"))
        + (f", series {overview['SeriesDescription']}" if overview.get("SeriesDescription") else ""),
        "files": [f"images/{scan_id}.mha", f"masks/{scan_id}.mha"],
        "gradings_by_ivd_label": grades,
        "gradings_by_disc": by_disc,
        "gradings_offset": offset,
        "overview": {k: overview[k] for k in ("subset", "Manufacturer", "MagneticFieldStrength",
                                              "SeriesDescription", "sex") if overview.get(k)},
    })
    return panel


SEVERITY_COLORS = {"normal_mild": "#22c55e", "moderate": "#f59e0b", "severe": "#ef4444"}


# Each condition is marked on one kind of series in the RSNA data.
RSNA_SERIES = {
    "spinal_canal_stenosis": ("sagittal", "t2"),
    "neural_foraminal_narrowing": ("sagittal", "t1"),
    "subarticular_stenosis": ("axial", "t2"),
}


def normalize_token(text: str) -> str:
    return "_".join(text.strip().lower().replace("/", " ").split())


def rsna_series_words(condition: str) -> tuple[str, ...]:
    for suffix, words in RSNA_SERIES.items():
        if condition.endswith(suffix):
            return words
    raise SystemExit(f"Unknown RSNA condition {condition!r}; expected one ending in {list(RSNA_SERIES)}")


RSNA_COMPETITION = "rsna-2024-lumbar-spine-degenerative-classification"
RSNA_TABLES = ("train.csv", "train_label_coordinates.csv", "train_series_descriptions.csv")
RSNA_CONDITIONS = ("spinal_canal_stenosis", "left_neural_foraminal_narrowing", "left_subarticular_stenosis")


def rsna_slice(
    root: Path, study_id: str | None, condition: str
) -> tuple[str, str, str, list[dict[str, str]]]:
    """Pick the study and the slice with the most points for this condition."""

    for name in RSNA_TABLES:
        if not (root / name).exists():
            raise SystemExit(f"Missing {root / name}; pass the unzipped competition folder as --root")
    words = rsna_series_words(condition)
    descriptions = {
        (r["study_id"], r["series_id"]): normalize_token(r["series_description"])
        for r in read_csv_rows(root / "train_series_descriptions.csv")
    }
    coordinates = [
        r for r in read_csv_rows(root / "train_label_coordinates.csv")
        if normalize_token(r["condition"]) == condition
        and all(word in descriptions.get((r["study_id"], r["series_id"]), "") for word in words)
        and (study_id is None or r["study_id"] == str(study_id))
    ]
    if not coordinates:
        raise SystemExit(
            f"No {condition} coordinates on a {' '.join(words)} series for study {study_id or '(any)'}"
        )
    study_id = coordinates[0]["study_id"]
    coordinates = [r for r in coordinates if r["study_id"] == study_id]
    per_slice = Counter((r["series_id"], r["instance_number"]) for r in coordinates)
    series_id, instance = per_slice.most_common(1)[0][0]
    return study_id, series_id, instance, coordinates


def rsna_dicom_path(study_id: str, series_id: str, instance: str) -> str:
    return f"train_images/{study_id}/{series_id}/{int(float(instance))}.dcm"


def load_rsna_lumbar(root: Path, study_id: str | None, condition: str = "spinal_canal_stenosis") -> Panel:
    try:
        import pydicom
    except ImportError as exc:
        raise SystemExit("RSNA lumbar needs pydicom: pip install -r demo/requirements.txt") from exc

    study_id, series_id, instance, coordinates = rsna_slice(root, study_id, condition)
    severities = next((r for r in read_csv_rows(root / "train.csv") if r["study_id"] == study_id), {})
    dicom_path = root / rsna_dicom_path(study_id, series_id, instance)
    dataset = pydicom.dcmread(str(check_local_file(dicom_path)))
    try:
        pixels = dataset.pixel_array.astype(np.float32)
    except Exception as exc:  # compressed pixel data needs an extra decoder
        raise SystemExit(
            f"Cannot decode {dicom_path}: {exc}. Try: pip install pylibjpeg pylibjpeg-libjpeg"
        ) from exc
    spacing = [float(v) for v in getattr(dataset, "PixelSpacing", [1.0, 1.0])]

    def level_name(token: str) -> str:
        return token.upper().replace("_", "/")

    # Grades for every level of this condition; only some are marked on the slice shown.
    levels = {
        level_name(column.removeprefix(f"{condition}_")): normalize_token(value) if value else "missing"
        for column, value in severities.items() if column.startswith(f"{condition}_")
    }
    marks, shown = [], []
    for row in coordinates:
        if (row["series_id"], row["instance_number"]) != (series_id, instance):
            continue
        level = level_name(normalize_token(row["level"]))
        severity = levels.get(level, "missing")
        shown.append(level)
        marks.append(Mark(float(row["y"]), float(row["x"]), f"{level} {severity.replace('_', '/')}",
                          SEVERITY_COLORS.get(severity, "#e5e7eb"), "o"))
    return Panel(
        key="rsna-lumbar",
        title=f"{CATALOG['rsna-lumbar']['name']}\nstudy {study_id}, {condition.replace('_', ' ')}",
        image=pixels,
        aspect=spacing[0] / spacing[1],
        footer="points with severity per level (green normal/mild, amber moderate, red severe); "
               "no masks. Non-commercial; no redistribution.",
        marks=marks,
        oriented=False,
        record={"study_id": study_id, "series_id": series_id, "instance_number": instance,
                "condition": condition, "severity_by_level": levels, "levels_on_slice": shown,
                "scanner": scanner_text(getattr(dataset, "Manufacturer", None), None,
                                        getattr(dataset, "MagneticFieldStrength", None)),
                "files": [rsna_dicom_path(study_id, series_id, instance)]},
    )


# --------------------------------------------------------------------------
# Drawing
# --------------------------------------------------------------------------

KIND_COLORS = {
    "vertebral_body": ("#ef4444", "#ef4444"),
    "vertebra": ("#ef4444", "#fca5a5"),
    "partial_vertebra": ("#fb923c", "#fdba74"),
    "disc": ("#22c55e", "#86efac"),
    "sacrum": ("#a855f7", "#a855f7"),
    "canal": ("#38bdf8", "#38bdf8"),
    "cord": ("#fde047", "#fde047"),
}
KIND_ALPHA = {"canal": 0.25, "cord": 0.35}


def overlay_rgba(panel: Panel) -> Any:
    from matplotlib.colors import to_rgba

    rgba = np.zeros((*panel.labels.shape, 4), dtype=np.float32)
    ordered = sorted(panel.structures.items(), key=lambda item: item[0])
    shade_index: Counter[str] = Counter()
    for value, structure in ordered:
        pixels = panel.labels == value
        if not pixels.any():
            continue
        first, second = KIND_COLORS.get(structure.kind, ("#e5e7eb", "#e5e7eb"))
        color = first if shade_index[structure.kind] % 2 == 0 else second
        shade_index[structure.kind] += 1
        rgba[pixels] = to_rgba(color, KIND_ALPHA.get(structure.kind, 0.5))
    return rgba


def crop_panel(panel: Panel, margin: float = 0.12) -> Panel:
    """Crop to the cervical region when levels are known, otherwise to all labels and marks."""

    rows: list[float] = []
    cols: list[float] = []
    if panel.labels is not None:
        anatomical = any(s.anatomical for s in panel.structures.values())
        keep = [
            v for v, s in panel.structures.items()
            if (s.name in CERVICAL_REGION if anatomical else s.kind not in ("canal", "cord"))
        ]
        if keep:
            r, c = np.nonzero(np.isin(panel.labels, keep))
            rows += r.tolist()
            cols += c.tolist()
    cervical_marks = [m for m in panel.marks if m.text in CERVICAL_REGION]
    for mark in cervical_marks or ([] if rows else panel.marks):
        rows.append(mark.row)
        cols.append(mark.col)
    if not rows:
        return panel
    height, width = panel.image.shape
    pad_r = max(10, int((max(rows) - min(rows)) * margin))
    pad_c = max(10, int((max(cols) - min(cols)) * margin * 2))
    r0, r1 = max(0, int(min(rows)) - pad_r), min(height, int(max(rows)) + pad_r + 1)
    c0, c1 = max(0, int(min(cols)) - pad_c), min(width, int(max(cols)) + pad_c + 1)
    min_width = int(0.6 * (r1 - r0) * panel.aspect)  # avoid very thin strips
    if c1 - c0 < min_width:
        extra = (min_width - (c1 - c0)) // 2
        c0, c1 = max(0, c0 - extra), min(width, c1 + extra)
    panel.image = panel.image[r0:r1, c0:c1]
    if panel.labels is not None:
        panel.labels = panel.labels[r0:r1, c0:c1]
    panel.marks = [
        Mark(m.row - r0, m.col - c0, m.text, m.color, m.marker, m.anchor)
        for m in panel.marks if r0 <= m.row < r1 and c0 <= m.col < c1
    ]
    return panel


def draw_panel(ax: Any, panel: Panel, overlay: bool = True, footer: bool = True) -> None:
    import matplotlib.patheffects as effects

    low, high = display_range(panel.image)
    ax.imshow(panel.image, cmap="gray", vmin=low, vmax=high, aspect=panel.aspect, interpolation="nearest")
    if overlay and panel.labels is not None and panel.structures:
        ax.imshow(overlay_rgba(panel), aspect=panel.aspect, interpolation="nearest")
    if overlay:
        outline = [effects.withStroke(linewidth=2, foreground="black")]
        for mark in panel.marks:
            if mark.marker:
                ax.plot(mark.col, mark.row, mark.marker, color=mark.color, ms=6, mew=1.5,
                        mfc="none" if mark.marker == "o" else mark.color)
            offset = -3 if mark.anchor == "right" else 4
            ax.text(mark.col + offset, mark.row, mark.text, color=mark.color, fontsize=6.5,
                    ha=mark.anchor, va="center", path_effects=outline)
    if panel.oriented:
        for x, y, letter in ((0.02, 0.5, "A"), (0.98, 0.5, "P"), (0.5, 0.98, "S"), (0.5, 0.02, "I")):
            ax.text(x, y, letter, transform=ax.transAxes, color="#94a3b8", fontsize=8,
                    ha="center", va="center")
    ax.set_title(panel.title, fontsize=8.5)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    if footer:
        ax.set_xlabel(textwrap.fill(panel.footer, 42), fontsize=7)


def legend_handles(panels: list[Panel]) -> list[Any]:
    from matplotlib.patches import Patch

    names = {"vertebral_body": "vertebral body", "partial_vertebra": "partial vertebra"}
    kinds = sorted({s.kind for p in panels for s in p.structures.values()} & KIND_COLORS.keys())
    by_color: dict[str, list[str]] = {}
    for kind in kinds:
        by_color.setdefault(KIND_COLORS[kind][0], []).append(names.get(kind, kind))
    return [Patch(color=color, label=" / ".join(labels)) for color, labels in by_color.items()]


def level_sort_key(name: str) -> tuple[float, str]:
    """Order level names top to bottom: C1, C1-C2, C2, ...; relative names (V1, D1) by number."""

    head = name.split("-")[0].split(" ")[0]
    if head in VERTEBRAE:
        return VERTEBRAE.index(head) + (0.5 if "-" in name else 0.0), name
    digits = "".join(ch for ch in name if ch.isdigit())
    return (100 + int(digits) if digits else 1000), name


def summary_lines(panel: Panel) -> list[str]:
    record = panel.record
    lines = [f"Dataset: {CATALOG[panel.key]['name']}", f"Roles: {CATALOG[panel.key]['roles']}"]
    for key in ("subject", "session", "pair_key", "scan_id", "study_id", "provenance"):
        if record.get(key):
            lines.append(f"{key}: {record[key]}")
    if "volume_shape_ras" in record:
        lines.append(f"shape (RAS): {tuple(record['volume_shape_ras'])}")
        lines.append(f"voxel size mm: {tuple(record['voxel_size_mm_ras'])}")
        lines.append(f"slice shown (L-R index): {record['slice_index_left_right']}")
    levels = sorted((v["level"] for v in record.get("label_values", {}).values() if v["level"]),
                    key=level_sort_key)
    if levels:
        lines.append("levels: " + ", ".join(levels[:12]) + (" ..." if len(levels) > 12 else ""))
    elif record.get("label_values"):
        lines.append("labels: " + ", ".join(sorted({v["kind"] for v in record["label_values"].values()})))
    participant = record.get("participant", {})
    preferred = ("pathology", "notes", "stenosis", "age", "sex", "manufacturer", "institution")
    for key in [k for k in preferred if k in participant][:6]:
        lines.append(textwrap.fill(f"{key}: {participant[key]}", 60, subsequent_indent="  "))
    if record.get("severity_by_level"):
        on_slice = set(record.get("levels_on_slice", []))
        lines += [f"{lvl}: {sev}" + ("" if lvl in on_slice else "  (marked on another slice)")
                  for lvl, sev in record["severity_by_level"].items()]
    for warning in panel.warnings:
        lines.append(f"WARNING: {warning}")
    lines.append("")
    lines.append(textwrap.fill("Label scheme source: " + CATALOG[panel.key]["scheme_source"], 44))
    return lines


def panel_height_ratio(panels: list[Panel]) -> float:
    """Displayed height / width of the tallest panel."""

    return max(p.image.shape[0] * p.aspect / p.image.shape[1] for p in panels)


def save_show_figure(panels: list[Panel], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    single = len(panels) == 1
    n_axes = (2 if single else len(panels)) + 1
    height = min(11.0, max(4.0, 3.6 * panel_height_ratio(panels))) + 1.4
    figure, axes = plt.subplots(1, n_axes, figsize=(3.6 * n_axes + 1.0, height), layout="constrained")
    if single:
        draw_panel(axes[0], panels[0], overlay=False, footer=False)
        draw_panel(axes[1], panels[0])
    else:
        for ax, panel in zip(axes, panels):
            draw_panel(ax, panel)
    axes[-1].axis("off")
    axes[-1].text(0, 1, "\n".join(summary_lines(panels[0])), va="top", family="monospace", fontsize=7.5)
    handles = legend_handles(panels)
    if handles:
        figure.legend(handles=handles, loc="outside lower center", ncol=len(handles), fontsize=8,
                      frameon=False)
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def save_compare_figure(panels: list[Panel], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    height = min(11.0, max(4.0, 3.2 * panel_height_ratio(panels))) + 1.6
    figure, axes = plt.subplots(1, len(panels), figsize=(3.4 * len(panels), height), squeeze=False,
                                layout="constrained")
    for ax, panel in zip(axes[0], panels):
        draw_panel(ax, panel)
    handles = legend_handles(panels)
    if handles:
        figure.legend(handles=handles, loc="outside lower center", ncol=len(handles), fontsize=8,
                      frameon=False)
    figure.suptitle("Datasets for directions A, B and D: same anatomy, different labelling rules",
                    fontsize=11)
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)


# --------------------------------------------------------------------------
# Sample collection
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Sample:
    dataset: str
    item: str
    why: str
    condition: str = "spinal_canal_stenosis"  # RSNA lumbar only


# Chosen to cover sites, vendors, field strengths, contrasts and findings. Each reason was
# checked against the dataset's own metadata.
SAMPLE_SET = (
    Sample("whole-spine", "sub-amuMD", "Site AMU; one scan from C1 to the lumbar spine"),
    Sample("whole-spine", "sub-amuAM", "Cervical stenosis recorded at C3-C4 and C4-C5"),
    Sample("whole-spine", "sub-unfErssm020",
           "Second site (UNF); oldest volunteer listed (56); stenosis at C5-C6 and C6-C7"),
    Sample("spine-generic", "sub-amu01", "Siemens; healthy control"),
    Sample("spine-generic", "sub-barcelona01", "Siemens; mild cord compression from a C4/5 disc protrusion"),
    Sample("spine-generic", "sub-tokyoIngenia02",
           "Philips; degenerative cervical myelopathy, compression C3-C7"),
    Sample("spine-generic", "sub-beijingGE04", "GE; mild cord compression from C5-C7 disc protrusions"),
    Sample("neck-positions", "sub-002", "Head up, neutral and down, each with manual disc points"),
    Sample("neck-positions", "sub-004", "Second person, all three positions with disc points"),
    Sample("spider", "1_t2", "Philips 3T, sagittal T2"),
    Sample("spider", "1_t1", "Same patient, sagittal T1 (T1 is needed to type Modic changes)"),
    Sample("spider", "2_t2", "Siemens 1.5T, sagittal T2"),
    Sample("spider", "4_t2", "Severe degeneration: Pfirrmann 5 with disc herniation"),
    Sample("spider", "107_t2_SPACE", "3D T2-SPACE, near-isotropic, instead of 2D T2"),
    Sample("rsna-lumbar", "4003253", "Canal normal or mild at every level", "spinal_canal_stenosis"),
    Sample("rsna-lumbar", "4646740", "Severe canal stenosis", "spinal_canal_stenosis"),
    Sample("rsna-lumbar", "13317052", "Severe left foraminal narrowing at L5/S1",
           "left_neural_foraminal_narrowing"),
)

RESTRICTED = {"rsna-lumbar", "cspineseg"}

DATASET_CAVEATS = {
    "cspineseg": "Body-only masks without level IDs. 491 masks are expert-reviewed and 764 are "
                 "model-generated; check each case with --query-midrc before using it as ground truth.",
    "whole-spine": "Healthy volunteers, 3D research protocol. Labels use the legacy TotalSegMRI r20240220 "
                   "numbering (C1 = 41 counting down), and TotalSpineSeg was trained on them, so do not "
                   "score TotalSpineSeg here.",
    "spine-generic": "Vertebra and disc masks were generated by TotalSpineSeg (silver); the pink disc "
                     "points are manual. The repository LICENSE is CC BY 4.0 while "
                     "dataset_description.json says CC0; follow CC BY and cite.",
    "neck-positions": "Cord masks and disc points only; no vertebra or disc masks.",
    "spider": "Lumbar. Levels are numbered from the bottom (V1 is usually L5), so they are relative, not "
              "anatomical. Grades come from one radiologist. Patients 107 and 152 number their grades from "
              "0 instead of 1; the demo shifts them to match the masks and says so in the record.",
    "rsna-lumbar": "Points and severity grades, no masks. Only one slice is drawn per sample; levels marked "
                   "on other slices are listed in the record.",
}


PATHOLOGY_NAMES = {
    "HC": "healthy control",
    "DCM": "degenerative cervical myelopathy",
    "MildCompression": "mild cord compression",
}


def level_span(names: list[str]) -> str:
    """Summarise level names as ranges, e.g. 'vertebrae C1-L3; discs C2-C3 to L2-L3'."""

    ordered = sorted(set(names), key=level_sort_key)
    discs = [n for n in ordered if "-" in n or n.startswith("D")]
    bones = [n for n in ordered if n not in discs and n != "C1 top"]
    parts = []
    for label, group in (("vertebrae", bones), ("discs", discs)):
        if group:
            parts.append(f"{label} {group[0]}" + (f" to {group[-1]}" if len(group) > 1 else ""))
    return "; ".join(parts) or "-"


def sample_findings(record: dict[str, Any]) -> str:
    participant = record.get("participant", {})
    if record.get("severity_by_level"):
        return "; ".join(f"{lvl} {sev.replace('_', '/')}" for lvl, sev in record["severity_by_level"].items())
    if record.get("gradings_by_disc"):
        grades = record["gradings_by_disc"]
        order = sorted(grades, key=lambda k: int(k[1:]))
        pfirrmann = ", ".join(f"{k} {grades[k].get('Pfirrman grade') or '?'}" for k in order)
        hernia = [k for k in order if grades[k].get("Disc herniation") == "1"]
        return f"Pfirrmann {pfirrmann}" + (f"; herniation at {', '.join(hernia)}" if hernia else "")
    pathology = participant.get("pathology", "")
    parts = [PATHOLOGY_NAMES.get(pathology, pathology), participant.get("notes", "")]
    if participant.get("stenosis"):
        parts.append(f"stenosis {participant['stenosis']}")
    return "; ".join(p for p in parts if p) or "none recorded"


def sample_row(sample: Sample, records: list[dict[str, Any]], figure: Path, out: Path) -> dict[str, str]:
    first = records[0]
    participant = first.get("participant", {})
    overview = first.get("overview", {})
    levels = [v["level"] for r in records for v in r.get("label_values", {}).values() if v["level"]]
    points = [n for r in records for n in r.get("disc_points", {}).values()]
    on_slice = first.get("levels_on_slice", [])
    age, sex = participant.get("age"), participant.get("sex") or overview.get("sex")
    subject = ", ".join(x for x in (age, sex) if x) or "not recorded"
    return {
        "dataset": sample.dataset,
        "id": sample.item if sample.dataset != "rsna-lumbar" else f"{sample.item} ({sample.condition})",
        "why_chosen": sample.why,
        "scanner": first.get("scanner") or "not recorded",
        "subject_age_sex": subject,
        "findings": sample_findings(first),
        "levels_labelled": level_span(levels) if levels else (
            f"points on this slice: {', '.join(on_slice)}" if on_slice else "-"),
        "disc_points": level_span(points) if points else "-",
        "voxel_mm": " x ".join(str(v) for v in first.get("voxel_size_mm_ras", [])) or "-",
        "source_files": "; ".join(first.get("files", [])),
        "warnings": "; ".join(w for r in records for w in r.get("warnings", [])) or "none",
        "figure": str(figure.relative_to(out)),
    }


def write_samples_readme(out: Path, rows: list[dict[str, str]], skipped: list[tuple[str, str]]) -> None:
    import datetime

    datasets = list(dict.fromkeys(row["dataset"] for row in rows))
    lines = [
        "# Research dataset samples",
        "",
        f"Generated on {datetime.date.today().isoformat()} by "
        f"`python demo/research_datasets_demo.py samples`: {len(rows)} samples from {len(datasets)} "
        "datasets. Each sample has a figure (PNG) and a record (JSON) with every label value, level name "
        "and metadata field. `samples.csv` has one row per sample.",
        "",
        "## Sharing rules",
        "",
        "- `open/`: CC0 or CC BY 4.0. Fine to share; cite the dataset (below).",
        "- `restricted/`: RSNA lumbar (non-commercial, no redistribution) and CSpineSeg (MIDRC data use "
        "agreement). Keep these to people who accepted the same terms. Do not commit them to Git or "
        "post them.",
        "",
        "## Reading the figures",
        "",
        "- Left: the image. Middle: labels with level names. Right: a summary of the record.",
        "- Superior is up and anterior is left (letters at the edges); RSNA slices are shown as stored.",
        "- Red: vertebra or vertebral body. Green: disc. Yellow: spinal cord. Blue: spinal canal. "
        "Pink +: manual disc points. Circles (RSNA): green normal/mild, amber moderate, red severe.",
        "",
    ]
    for key in datasets:
        item = CATALOG[key]
        lines += [
            f"## {item['name']}",
            "",
            f"- **Role:** {item['roles']}",
            f"- **Data:** {item['data']}",
            f"- **Labels:** {item['labels']}",
            f"- **Label scheme source:** {item['scheme_source']}",
            f"- **Licence:** {item['license']}",
            f"- **Cite:** {item['cite']}",
            f"- **Caveat:** {DATASET_CAVEATS[key]}",
            "",
            "| Sample | Why chosen | Scanner | Age, sex | Findings | Levels labelled | Figure |",
            "|---|---|---|---|---|---|---|",
        ]
        for row in (r for r in rows if r["dataset"] == key):
            levels = row["levels_labelled"]
            if levels == "-":
                levels = f"manual points: {row['disc_points']}"
            cells = [row["id"], row["why_chosen"], row["scanner"], row["subject_age_sex"], row["findings"],
                     levels, f"[png]({row['figure']})"]
            lines.append("| " + " | ".join(c.replace("|", "/") for c in cells) + " |")
        lines.append("")
    if skipped:
        lines += ["## Not included", ""]
        lines += [f"- **{name}:** {reason}" for name, reason in skipped]
        lines.append("")
    lines += [
        "## Regenerate",
        "",
        "```bash",
        "pip install -r demo/requirements.txt kaggle   # kaggle only for RSNA lumbar",
        "python demo/research_datasets_demo.py samples                # downloads small samples into data/",
        "python demo/research_datasets_demo.py samples --cspineseg /path/to/CSpineSeg --query-midrc",
        "```",
        "",
        "Each sample's `source_files` (in `samples.csv` and the JSON record) give the file paths inside the "
        "original dataset, so the same case can be found in a full download.",
        "",
    ]
    (out / "README.md").write_text("\n".join(lines), encoding="utf-8")


def run_samples(args: argparse.Namespace) -> int:
    require_dependencies()
    out, cache = args.output_dir, args.cache_dir
    wanted = set(args.dataset or CATALOG)
    rows: list[dict[str, str]] = []
    skipped: list[tuple[str, str]] = []
    plan = [s for s in SAMPLE_SET if s.dataset in wanted]
    for sample in plan:
        label = f"{sample.dataset} {sample.item}"
        print(f"== {label}")
        root = cache / sample.dataset
        options = argparse.Namespace(expert_list=None, query_midrc=False, condition=sample.condition)
        try:
            if not args.no_fetch and run_fetch(sample.dataset, sample.item, root) != 0:
                raise SystemExit("download failed")
            panels = [crop_panel(p) if p.key != "rsna-lumbar" else p
                      for p in load_panels(sample.dataset, root, sample.item, options)]
        except SystemExit as exc:
            skipped.append((label, str(exc).splitlines()[0] if str(exc) else "failed"))
            print(f"   skipped: {skipped[-1][1]}", file=sys.stderr)
            continue
        group = "restricted" if sample.dataset in RESTRICTED else "open"
        stem = sample.item if sample.dataset != "rsna-lumbar" else f"{sample.item}_{sample.condition}"
        folder = out / group / sample.dataset
        folder.mkdir(parents=True, exist_ok=True)
        save_show_figure(panels, folder / f"{stem}.png")
        records = [panel_record(p) for p in panels]
        (folder / f"{stem}.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
        rows.append(sample_row(sample, records, folder / f"{stem}.png", out))

    if "cspineseg" in wanted:
        if args.cspineseg:
            experts = query_midrc_expert_files() if args.query_midrc else None
            pairs = find_pairs(nifti_paths(args.cspineseg))[: args.cspineseg_cases]
            for pair_key, _, _ in pairs:
                panel = crop_panel(load_cspineseg(args.cspineseg, pair_key, experts))
                folder = out / "restricted" / "cspineseg"
                folder.mkdir(parents=True, exist_ok=True)
                save_show_figure([panel], folder / f"{pair_key}.png")
                record = panel_record(panel)
                (folder / f"{pair_key}.json").write_text(json.dumps([record], indent=2), encoding="utf-8")
                sample = Sample("cspineseg", pair_key, "First cases found in the local download")
                rows.append(sample_row(sample, [record], folder / f"{pair_key}.png", out))
        else:
            skipped.append(("CSpineSeg", "needs a MIDRC download (fetch cspineseg); rerun with "
                            "--cspineseg PATH --query-midrc. "
                            "Until then see the authors' published example at "
                            "https://github.com/JikaiZ/CSpineSeg/blob/main/assets/example.png"))

    out.mkdir(parents=True, exist_ok=True)
    if rows:
        with (out / "samples.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    write_samples_readme(out, rows, skipped)
    print(f"{len(rows)} samples in {out} ({len(skipped)} not included; see {out / 'README.md'})")
    return 0


# --------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------

def load_panels(key: str, root: Path, item_id: str | None, args: argparse.Namespace,
                compare: bool = False) -> list[Panel]:
    if not root.exists():
        raise SystemExit(f"--root does not exist: {root}")
    if key == "cspineseg":
        experts = None
        if args.expert_list:
            experts = read_expert_list(args.expert_list)
        elif args.query_midrc:
            experts = query_midrc_expert_files()
        return [load_cspineseg(root, item_id, experts)]
    if key in ("whole-spine", "spine-generic"):
        return [load_bids_spine(key, root, item_id)]
    if key == "neck-positions":
        if compare:  # one scan per dataset: the neutral position when it exists
            preferred = ("ses-headNormal", "ses-headUp", "ses-headDown")
            return load_neck_positions(root, item_id, preferred)[:1]
        return load_neck_positions(root, item_id, NECK_SESSIONS)
    if key == "spider":
        return [load_spider(root, item_id)]
    if key == "rsna-lumbar":
        return [load_rsna_lumbar(root, item_id, args.condition)]
    raise SystemExit(f"Unknown dataset {key}")


def panel_record(panel: Panel) -> dict[str, Any]:
    return {"dataset": panel.key, "name": CATALOG[panel.key]["name"], "roles": CATALOG[panel.key]["roles"],
            "label_scheme_source": CATALOG[panel.key]["scheme_source"], "warnings": panel.warnings,
            **panel.record}


def report_warnings(panels: list[Panel]) -> None:
    for panel in panels:
        for warning in panel.warnings:
            print(f"WARNING ({panel.key}): {warning}", file=sys.stderr)


def run_show(args: argparse.Namespace) -> int:
    require_dependencies()
    panels = load_panels(args.dataset, args.root, args.id, args)
    if not args.full_fov:
        panels = [crop_panel(p) if p.key != "rsna-lumbar" else p for p in panels]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    figure_path = args.output_dir / f"{args.dataset}_demo.png"
    record_path = args.output_dir / f"{args.dataset}_record.json"
    save_show_figure(panels, figure_path)
    record_path.write_text(json.dumps([panel_record(p) for p in panels], indent=2), encoding="utf-8")
    report_warnings(panels)
    print(f"Figure: {figure_path}")
    print(f"Record: {record_path}")
    return 0


def run_compare(args: argparse.Namespace) -> int:
    require_dependencies()
    roots = {key: getattr(args, key.replace("-", "_")) for key in CATALOG}
    roots = {key: root for key, root in roots.items() if root is not None}
    if len(roots) < 2:
        raise SystemExit("compare needs at least two datasets, e.g. --cspineseg PATH --whole-spine PATH")
    ids = {}
    for item in args.id or []:
        key, _, value = item.partition("=")
        if key not in CATALOG or not value:
            raise SystemExit(f"--id expects DATASET=ID with DATASET in {list(CATALOG)}; got {item!r}")
        ids[key] = value
    panels = []
    for key, root in roots.items():
        for panel in load_panels(key, root, ids.get(key), args, compare=True):
            panels.append(crop_panel(panel) if key != "rsna-lumbar" else panel)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    figure_path = args.output_dir / "research_datasets_comparison.png"
    record_path = args.output_dir / "research_datasets_comparison.json"
    save_compare_figure(panels, figure_path)
    record_path.write_text(json.dumps([panel_record(p) for p in panels], indent=2), encoding="utf-8")
    report_warnings(panels)
    print(f"Figure: {figure_path}")
    print(f"Record: {record_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)

    catalog = commands.add_parser("catalog", help="List the datasets and how to get them.")
    catalog.add_argument("--json", action="store_true", help="Print the catalog as JSON.")

    fetch = commands.add_parser(
        "fetch", help="Download one sample subject, or CSpineSeg's MIDRC bundles with your own API key."
    )
    fetch.add_argument("dataset", choices=list(CATALOG))
    fetch.add_argument(
        "--id", "--subject", dest="subject",
        help="Subject, scan or study: sub-amuMD (whole-spine), sub-002 (neck-positions), "
             "sub-amu01 (spine-generic), 1_t2 (SPIDER), 4003253 (RSNA lumbar).",
    )
    fetch.add_argument("--dest", type=Path, help="Download folder (default: data/<dataset>).")
    fetch.add_argument("--credentials", type=Path, metavar="JSON",
                       help="CSpineSeg: credentials.json from your MIDRC profile page "
                            "(default: $MIDRC_API_KEY).")
    fetch.add_argument(
        "--bundles", type=bundle_names, default=list(CSPINESEG_BUNDLES), metavar="NAMES",
        help="CSpineSeg: comma-separated bundles, default all four (13.6 GB): structured (tables, 1 MB), "
             "segmentation (masks, 18 MB), annotation (NIfTI images, 5.2 GB), imaging (DICOM, 8.4 GB).",
    )
    fetch.add_argument("--no-extract", action="store_true",
                       help="CSpineSeg: keep the downloaded zips without unzipping them.")
    fetch.add_argument("--midrc-url", metavar="URL",
                       help=f"CSpineSeg: MIDRC address (default: $MIDRC_URL or {MIDRC_URL}).")

    def add_common(sub: argparse.ArgumentParser) -> None:
        sub.add_argument("--output-dir", type=Path, default=Path("outputs"))
        sub.add_argument("--expert-list", type=Path,
                         help="CSpineSeg: file of expert mask names (one per line, or a file_name column).")
        sub.add_argument("--query-midrc", action="store_true",
                         help="CSpineSeg: look up expert masks in MIDRC's public metadata API.")
        sub.add_argument("--condition", default="spinal_canal_stenosis",
                         help="RSNA lumbar condition to plot (default: spinal_canal_stenosis).")

    show = commands.add_parser("show", help="Draw one dataset's sample with labels mapped to level names.")
    show.add_argument("dataset", choices=list(CATALOG))
    show.add_argument("--root", type=Path, required=True, help="Dataset folder.")
    show.add_argument("--id", help="Subject, case, scan or study ID (default: the first one found).")
    show.add_argument("--full-fov", action="store_true",
                      help="Show the whole field of view instead of cropping to the cervical spine.")
    add_common(show)

    samples = commands.add_parser("samples", help="Build a folder of chosen samples with a README and CSV.")
    samples.add_argument("--output-dir", type=Path, default=Path("samples"))
    samples.add_argument("--cache-dir", type=Path, default=Path("data"),
                         help="Where datasets are downloaded (default: data/).")
    samples.add_argument("--dataset", action="append", choices=list(CATALOG),
                         help="Only these datasets (repeatable). Default: all.")
    samples.add_argument("--no-fetch", action="store_true",
                         help="Use what is already in --cache-dir instead of downloading.")
    samples.add_argument("--cspineseg", type=Path, metavar="ROOT", help="Local CSpineSeg download.")
    samples.add_argument("--cspineseg-cases", type=int, default=3, help="CSpineSeg cases to draw.")
    samples.add_argument("--query-midrc", action="store_true",
                         help="Mark CSpineSeg masks as expert or model-generated via MIDRC.")

    compare = commands.add_parser("compare", help="Draw several datasets side by side.")
    for key in CATALOG:
        compare.add_argument(f"--{key}", type=Path, metavar="ROOT", help=f"{CATALOG[key]['name']} folder.")
    compare.add_argument("--id", action="append", metavar="DATASET=ID", help="Pick a subject per dataset.")
    add_common(compare)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "catalog":
        return run_catalog(args.json)
    if args.command == "fetch":
        return run_fetch(args.dataset, args.subject, args.dest, bundles=args.bundles,
                         credentials=args.credentials, midrc_url=args.midrc_url, extract=not args.no_extract)
    if args.command == "show":
        return run_show(args)
    if args.command == "samples":
        return run_samples(args)
    return run_compare(args)


if __name__ == "__main__":
    raise SystemExit(main())
