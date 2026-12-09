"""Download raw Halo Doppler lidar scans at one elevation (+ background files) for one
Cloudnet site and a date range.

Which files: every .hpl except Stare* (vertical stare files, 6-50 MB/hour, never
scanning; checked at all Halo sites on 2026-11-20). Scan files are named differently
per site (User*, VAD*, Wind*, RHI*, ...). Background*.txt files are kept for the
background correction in process_vad.py.

Selection: the Cloudnet download endpoint ignores HTTP Range, but a download can be
stopped early. For every scan file the first HEAD_BYTES (8 kB) are read and the
connection is closed unless
  * the elevation of the first ray is within --tol of --elev,
  * the 'Scan type' header matches --pattern and does not match --exclude
    (regexes, case-insensitive; defaults: any name, but not RHI).
Only matching files are downloaded in full (via a .part file, renamed when complete).
Files already complete in RAWDIR are not downloaded again. The header info of every
file seen is cached in RAWDIR/headers.json (uuid -> [scan_type, elevation]), so a
re-run does not re-read known non-matches.

RAWDIR/dataset.json records site, instrument and elevation; the other scripts read it.
One RAWDIR holds one site, one instrument and one elevation; dates can be added by
running again with another range.

usage: python3 fetch_vad.py hyytiala data/hyytiala/el1 --elev 1 --from-date 2026-11-01 --to-date 2026-11-30
       python3 fetch_vad.py juelich data/juelich/el60 --elev 60 --from-date 2026-11-20
"""
import argparse
import json
import re
import shutil
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from common import (api, date, date_chunks, parse_header, is_scan_file,
                    is_background_file, save_dataset)

HEAD_BYTES = 8192
TIMEOUT = 60  # s, per network read
INSTRUMENT = "halo-doppler-lidar"
USABLE_STATUS = ("uploaded", "processed")


def list_files(site, d0, d1):
    """Raw-file records that hold data. Cloudnet also lists files whose upload never
    finished ('created', size 0) and files it rejected ('invalid'); those are dropped."""
    recs = []
    for a, b in date_chunks(d0, d1):
        recs += api(f"raw-files?site={site}&instrument={INSTRUMENT}"
                    f"&dateFrom={a}&dateTo={b}")
    good = [r for r in recs if r.get("status") in USABLE_STATUS and int(r["size"]) > 0]
    if len(good) < len(recs):
        print(f"{len(recs) - len(good)} listed files skipped (status created/invalid or empty)")
    return good


def pick_instrument(recs, pid):
    """Return (records of one instrument, its info). Stop if the choice is ambiguous."""
    instr = {r["instrument"]["pid"]: r["instrument"] for r in recs}
    if pid:
        if pid not in instr:
            raise SystemExit(f"--instrument-pid {pid} has no files here; found {list(instr)}")
    elif len(instr) > 1:
        n = Counter(r["instrument"]["pid"] for r in recs)
        lines = "\n".join(f"  {p}  {instr[p].get('name', '')}  ({n[p]} files)" for p in instr)
        raise SystemExit(f"several Halo lidars at this site; choose one with "
                         f"--instrument-pid:\n{lines}")
    else:
        pid = next(iter(instr))
    return [r for r in recs if r["instrument"]["pid"] == pid], instr[pid]


def retry(fn, tries=6):
    for i in range(tries):
        try:
            return fn()
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(2 ** i)


def local_path(rec, outdir):
    return outdir / rec["measurementDate"] / rec["filename"]


def is_complete(rec, outdir):
    dst = local_path(rec, outdir)
    return dst.exists() and dst.stat().st_size == int(rec["size"])


def fetch(rec, outdir, keep=None):
    """Stream rec from Cloudnet. If keep is given, read the header first and stop
    (closing the connection) when keep(scan, elev) is false. Otherwise or when kept,
    save the whole file. Return (scan, elev, saved)."""
    def attempt():
        with urllib.request.urlopen(rec["downloadUrl"], timeout=TIMEOUT) as resp:
            head = b""
            while len(head) < HEAD_BYTES:
                chunk = resp.read(HEAD_BYTES - len(head))
                if not chunk:
                    break
                head += chunk
            scan, el = parse_header(head)
            if keep is not None and not keep(scan, el):
                return scan, el, False
            dst = local_path(rec, outdir)
            dst.parent.mkdir(parents=True, exist_ok=True)
            part = dst.with_name(dst.name + ".part")
            with open(part, "wb") as f:
                f.write(head)
                shutil.copyfileobj(resp, f, 1 << 20)
            if part.stat().st_size != int(rec["size"]):
                raise IOError(f"{rec['filename']}: incomplete download")
            part.replace(dst)
            return scan, el, True
    return retry(attempt)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("site", help="Cloudnet site id, e.g. hyytiala (see cloudnet.fmi.fi/sites)")
    ap.add_argument("outdir", help="RAWDIR: one site, instrument and elevation")
    ap.add_argument("--elev", type=float, required=True, help="scan elevation, deg")
    ap.add_argument("--from-date", type=date, required=True, help="YYYY-MM-DD")
    ap.add_argument("--to-date", type=date, help="YYYY-MM-DD, inclusive; default --from-date")
    ap.add_argument("--tol", type=float, default=0.5, help="elevation tolerance, deg")
    ap.add_argument("--pattern", default="",
                    help="regex the 'Scan type' must match (case-insensitive); default any")
    ap.add_argument("--exclude", default="RHI",
                    help="regex the 'Scan type' must NOT match; '' = none; default RHI")
    ap.add_argument("--instrument-pid", help="needed only if the site has several Halo lidars")
    ap.add_argument("--workers", type=int, default=16, help="parallel downloads")
    a = ap.parse_args()
    d0, d1 = a.from_date, a.to_date or a.from_date
    if d1 < d0:
        raise SystemExit("--to-date is before --from-date")
    pat = re.compile(a.pattern, re.I)
    exc = re.compile(a.exclude, re.I) if a.exclude else None
    outdir = Path(a.outdir)

    recs = list_files(a.site, d0, d1)
    if not recs:
        raise SystemExit(f"no {INSTRUMENT} files for {a.site} {d0}..{d1}")
    recs, instr = pick_instrument(recs, a.instrument_pid)
    s = api(f"sites/{a.site}")
    meta = save_dataset(outdir, dict(
        site=a.site, name=s.get("humanReadableName", a.site),
        altitude=float(s["altitude"]), latitude=float(s["latitude"]),
        longitude=float(s["longitude"]), instrument_pid=instr["pid"],
        instrument_name=instr.get("name", ""), elevation=a.elev))

    scans = [r for r in recs if is_scan_file(r["filename"])]
    bgs = [r for r in recs if is_background_file(r["filename"])]
    n_stare = sum(r["filename"].lower().startswith("stare") for r in recs)
    print(f"{meta['name']} ({instr.get('name', '')}), {d0}..{d1}: {len(scans)} scan files, "
          f"{len(bgs)} background files ({n_stare} Stare files skipped)", flush=True)

    hfile = outdir / "headers.json"
    headers = json.loads(hfile.read_text()) if hfile.exists() else {}

    def wanted(scan, el):
        return (el is not None and abs(el - a.elev) < a.tol and bool(pat.search(scan))
                and not (exc and exc.search(scan)))

    def fetch_one(r):
        """Return (scan, elev, kept); download in full only if wanted."""
        if is_complete(r, outdir):
            with open(local_path(r, outdir), "rb") as f:
                scan, el = parse_header(f.read(HEAD_BYTES))
            return scan, el, wanted(scan, el)
        if r["uuid"] in headers and not wanted(*headers[r["uuid"]]):
            return (*headers[r["uuid"]], False)  # known non-match: no request
        return fetch(r, outdir, keep=wanted)

    def fetch_bg(r):
        if not is_complete(r, outdir):
            fetch(r, outdir)

    done = 0
    ex = ThreadPoolExecutor(a.workers)
    try:
        bg_jobs = [ex.submit(fetch_bg, r) for r in bgs]
        for r, (scan, el, keep) in zip(scans, ex.map(fetch_one, scans)):
            headers[r["uuid"]] = [scan, el]
            done += 1
            if done % 200 == 0:
                print(f"  {done}/{len(scans)} checked", flush=True)
        for j in bg_jobs:
            j.result()
    finally:
        # on Ctrl-C or an error: drop queued downloads instead of finishing them all,
        # and keep the header cache of the files checked so far
        ex.shutdown(wait=True, cancel_futures=True)
        hfile.write_text(json.dumps(headers))

    sel, summary = [], Counter()
    for r in scans:
        scan, el = headers[r["uuid"]]
        summary[f"{scan} @ {el:g} deg" if el is not None else f"{scan} @ ? deg"] += 1
        if wanted(scan, el):
            sel.append({"filename": r["filename"], "date": r["measurementDate"],
                        "scan_type": scan, "elevation": el, "uuid": r["uuid"]})
    print("scan types (all scan files):", json.dumps(dict(summary.most_common()), indent=1))
    print(f"selected {len(sel)} files at {a.elev:g} +- {a.tol:g} deg")
    with open(outdir / f"selection_{d0}_{d1}.json", "w") as f:
        json.dump({"from": str(d0), "to": str(d1), "elev": a.elev, "pattern": a.pattern,
                   "exclude": a.exclude, "scan_types": dict(summary), "files": sel},
                  f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit("\ninterrupted")
