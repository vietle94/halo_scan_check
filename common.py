"""Shared helpers: Cloudnet API, .hpl header parsing, dataset.json, date ranges.

dataset.json is written by fetch_vad.py into RAWDIR and copied by process_vad.py /
wind_vad.py into their OUTDIR, so later steps know the site, instrument and
elevation without being told again.
"""
import datetime
import json
import re
import urllib.error
import urllib.request
from pathlib import Path

API = "https://cloudnet.fmi.fi/api"
DATASET = "dataset.json"
DAY_RE = re.compile(r"\d{4}-\d\d-\d\d")


def api(path, timeout=120):
    """GET a Cloudnet API path; a 4xx answer (e.g. unknown site) stops with its message."""
    try:
        return json.load(urllib.request.urlopen(f"{API}/{path}", timeout=timeout))
    except urllib.error.HTTPError as e:
        if 400 <= e.code < 500:
            try:
                msg = json.loads(e.read()).get("errors", e.reason)
            except Exception:
                msg = e.reason
            raise SystemExit(f"Cloudnet API {path.split('?')[0]}: {msg}")
        raise


def date(s):
    """argparse type: YYYY-MM-DD -> datetime.date."""
    try:
        return datetime.date.fromisoformat(s)
    except ValueError:
        raise ValueError(f"not a YYYY-MM-DD date: {s}")


def date_chunks(d0, d1, days=31):
    """Split [d0, d1] into windows of at most `days` days (keeps API answers small)."""
    while d0 <= d1:
        end = min(d1, d0 + datetime.timedelta(days=days - 1))
        yield d0, end
        d0 = end + datetime.timedelta(days=1)


def day_dirs(root, d0=None, d1=None):
    """Sorted YYYY-MM-DD subfolders of root, optionally within [d0, d1]."""
    if not Path(root).is_dir():
        raise SystemExit(f"{root} is not a folder")
    out = []
    for p in sorted(Path(root).iterdir()):
        if p.is_dir() and DAY_RE.fullmatch(p.name):
            d = datetime.date.fromisoformat(p.name)
            if (d0 is None or d >= d0) and (d1 is None or d <= d1):
                out.append(p)
    return out


def in_range(name, d0=None, d1=None):
    d = datetime.date.fromisoformat(name)
    return (d0 is None or d >= d0) and (d1 is None or d <= d1)


def parse_header(head):
    """(scan_type, elevation of the first ray or None) from the first bytes of a .hpl."""
    lines = head.decode(errors="replace").splitlines()
    scan, elev = "", None
    for i, line in enumerate(lines):
        if line.startswith("Scan type:"):
            scan = line.split(":", 1)[1].strip()
        elif line.startswith("****"):
            # first data line: decimal_time azimuth elevation [pitch roll]
            if i + 1 < len(lines):
                fields = lines[i + 1].split()
                if len(fields) >= 3:
                    try:
                        elev = float(fields[2])
                    except ValueError:
                        pass
            break
    return scan, elev


def is_scan_file(filename):
    """Raw Halo scan files: any .hpl except Stare* (vertical stare, no scanning).
    Prefixes differ by site: User*, VAD*, Wind*, RHI*, ..."""
    return filename.endswith(".hpl") and not filename.lower().startswith("stare")


def is_background_file(filename):
    return filename.startswith("Background")


def load_dataset(folder, required=True):
    p = Path(folder) / DATASET
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    if required:
        raise SystemExit(f"{p} not found: create RAWDIR with fetch_vad.py "
                         "(re-running it on an existing RAWDIR only writes this file)")
    return None


def save_dataset(folder, meta):
    """Write dataset.json; refuse if the folder already holds another dataset."""
    p = Path(folder) / DATASET
    old = load_dataset(folder, required=False)
    if old:
        for k in ("site", "instrument_pid", "elevation"):
            if old.get(k) != meta.get(k):
                raise SystemExit(f"{folder} holds {k}={old.get(k)!r}, not {meta.get(k)!r}; "
                                 "use another folder")
        meta = {**old, **meta}
    Path(folder).mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    return meta


def read_hpl(files):
    """doppy HaloHpl objects for these files; a file doppy cannot parse (truncated,
    corrupt) is reported and skipped instead of stopping the run."""
    import doppy
    try:
        return doppy.raw.HaloHpl.from_srcs(files)
    except Exception:
        out = []
        for f in files:
            try:
                out += doppy.raw.HaloHpl.from_srcs([f])
            except Exception as e:
                print(f"  skipped unreadable file {Path(f).name}: {e}")
        return out


def scan_rays(raw, elev, tol, min_azimuths=4):
    """Rays of one doppy HaloHpl at |elevation - elev| < tol, or None unless they
    cover at least min_azimuths distinct azimuths (so RHIs and stares are skipped;
    doppy's wind product uses the same rule)."""
    import numpy as np
    sub = raw[np.abs(raw.elevation - elev) < tol]
    if len(sub.time) == 0:
        return None
    if len(np.unique(np.round(sub.azimuth) % 360)) < min_azimuths:
        return None
    return sub

