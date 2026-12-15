"""Fetch official SPIDER sagittal T2 images/masks, without downloading T1/SPACE.

Public release: https://zenodo.org/records/10159290 (CC BY 4.0).
Reuses the repository's HTTP ZIP range approach; validates CRC for each member.
Files stay under the requested local data directory, never in Git.
"""
import argparse
import concurrent.futures
import csv
import io
import struct
import time
import urllib.request
import zipfile
import zlib
from pathlib import Path

BASE = "https://zenodo.org/api/records/10159290/files"


def request(url, start=None, end=None):
    headers = {"User-Agent": "SpineBench-SPIDER-grading/1.0"}
    if start is not None:
        headers["Range"] = f"bytes={start}-{end}"
    for attempt in range(6):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=180) as r:
                data = r.read()
                if start is not None and (r.status != 206 or len(data) != end - start + 1):
                    raise OSError("Server did not honor the ZIP byte range")
                return data
        except Exception:
            if attempt == 5:
                raise
            time.sleep(min(2 ** attempt, 20))


class Ranges(io.RawIOBase):
    def __init__(self, url, size):
        self.url, self.size, self.pos = url, size, 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = [0, self.pos, self.size][whence] + offset
        return self.pos

    def readinto(self, buf):
        count = min(len(buf), self.size - self.pos)
        if count <= 0:
            return 0
        data = request(self.url, self.pos, self.pos + count - 1)
        buf[:count] = data
        self.pos += count
        return count


def extract(info, url, root):
    dest = root / info.filename
    dest.resolve().relative_to(root.resolve())
    if dest.exists() and dest.stat().st_size == info.file_size:
        if zlib.crc32(dest.read_bytes()) & 0xffffffff == info.CRC:
            return
    header = request(url, info.header_offset, info.header_offset + 29)
    fields = struct.unpack("<4s5H3I2H", header)
    if fields[0] != b"PK\x03\x04":
        raise ValueError("Invalid ZIP local header")
    start = info.header_offset + 30 + fields[-2] + fields[-1]
    content = request(url, start, start + info.compress_size - 1)
    if info.compress_type == zipfile.ZIP_DEFLATED:
        content = zlib.decompress(content, -15)
    elif info.compress_type != zipfile.ZIP_STORED:
        raise ValueError("Unsupported ZIP compression")
    if len(content) != info.file_size or zlib.crc32(content) & 0xffffffff != info.CRC:
        raise ValueError("SPIDER archive member failed size/CRC verification")
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_suffix(dest.suffix + ".part")
    temp.write_bytes(content)
    temp.replace(dest)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    import json
    metadata = json.loads(request("https://zenodo.org/api/records/10159290"))
    files = {entry["key"]: entry for entry in metadata["files"]}
    for name in ("overview.csv", "radiological_gradings.csv"):
        (args.root / name).write_bytes(request(files[name]["links"]["self"]))
    with (args.root / "overview.csv").open(encoding="utf-8-sig", newline="") as f:
        scans = {r["new_file_name"] for r in csv.DictReader(f) if r["new_file_name"].endswith("_t2")}
    jobs = []
    for name in ("images.zip", "masks.zip"):
        entry = files[name]
        url = entry["links"]["self"]
        with zipfile.ZipFile(io.BufferedReader(Ranges(url, entry["size"]))) as archive:
            infos = [i for i in archive.infolist() if Path(i.filename).stem in scans and i.filename.endswith(".mha")]
        if len(infos) != len(scans):
            raise ValueError(f"{name}: expected {len(scans)} T2 members, found {len(infos)}")
        jobs.extend((info, url) for info in infos)
    print(f"Fetching {len(scans)} T2 image/mask pairs; resumable verified downloads", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(extract, info, url, args.root) for info, url in jobs]
        for count, future in enumerate(concurrent.futures.as_completed(futures), 1):
            future.result()
            if count % 20 == 0 or count == len(jobs):
                print(f"Verified {count}/{len(jobs)} files", flush=True)
    (args.root / "source_record.json").write_text(json.dumps({
        "record": metadata["id"], "doi": metadata.get("doi"),
        "files": {name: {"size": f["size"], "checksum": f["checksum"]} for name, f in files.items()},
        "selection": "overview new_file_name ends with _t2; all 210 public sagittal T2 series",
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
