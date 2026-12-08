"""Process raw Halo scans at one elevation with doppy, per day, into
OUTDIR/cache/YYYY-MM-DD.npz (input for average_vad.py).

Site, instrument and elevation come from RAWDIR/dataset.json (written by
fetch_vad.py); it is copied to OUTDIR so average_vad.py knows them too.

Steps per day (doppy 0.5.x, functions from doppy.product.stare, i.e. the same
chain doppy uses for its Stare product):
  1. doppy.raw.HaloHpl.from_srcs on every .hpl except Stare*; per file keep rays with
     |elev - ELEV| < TOL whose azimuths take >= 4 distinct values (a scan, not an RHI
     or stare; same rule as doppy's wind product), and whose 'Scan type' matches
     --pattern and not --exclude
  2. doppy.raw.HaloBg + stare._correct_background(FIT)  -> background-corrected intensity
     (Background*.txt of the day before, the day and the day after). Without
     background files (some sites upload none) this step is skipped and the cache
     records bg_corrected = False.
  3. stare._correct_intensity_noise_bias               -> SNR noise-floor correction
  4. stare._compute_beta                                -> attenuated backscatter
  5. noise mask: doppy base mask (range < 90 m, I < 1, non-finite) OR
     running mean of intensity over 7 range gates of the SAME ray < 1.0035.
     Single-gate noise SNR has sigma ~0.0025, so the 7-gate mean has sigma ~0.00095
     and the threshold is ~3.7 sigma. Smoothing is along range only: smoothing
     across neighbouring rays leaks signal into beams blocked by obstacles.
     doppy's own (21 ray x 3 gate) window and |v|>2 m/s velocity test are meant for
     vertical stare and are not used here (horizontal winds exceed 2 m/s).
If a day has scans with different range-gate layouts, the layout with the most
rays is kept and the others are reported. Rays keep their raw (instrument)
azimuth; average_vad.py detects the azimuth grid and bins them. Days already in
OUTDIR/cache are skipped.

usage: python3 process_vad.py RAWDIR OUTDIR [--from-date D --to-date D]
"""
import argparse
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import doppy
from doppy import defaults, options
from doppy.product import stare as S

from common import (date, day_dirs, is_scan_file, is_background_file,
                    load_dataset, save_dataset, scan_rays)

SNR_THR = 1.0035
SMOOTH = (1, 7)  # (rays, gates)


def bg_for(day_dir):
    """Background files of the day before, the day and the day after."""
    days = day_dirs(day_dir.parent)
    i = days.index(day_dir)
    files = []
    for d in days[max(0, i - 1): i + 2]:
        files += sorted(f for f in d.iterdir() if is_background_file(f.name))
    return files


def correct_background(raw, bgfiles):
    """(raw, background-corrected intensity, True), or the uncorrected intensity and
    False when no usable background profiles exist."""
    bgs = []
    if bgfiles:
        bgs = [b[:, : raw.header.ngates] for b in doppy.raw.HaloBg.from_srcs(bgfiles)]
        bgs = [b for b in bgs if b.ngates == raw.header.ngates]
    if bgs:
        bg = (doppy.raw.HaloBg.merge(bgs).sorted_by_time()
              .non_strictly_increasing_timesteps_removed())
        try:
            r2, ibg = S._correct_background(raw, bg, options.BgCorrectionMethod.FIT)
            if len(r2.time):
                return r2, ibg, True
        except Exception as e:  # e.g. no background profile near these rays
            print(f"  background correction failed ({e}); using raw intensity")
    return raw, np.array(raw.intensity, dtype=np.float64), False


def process_group(raws, bgfiles):
    raw = (doppy.raw.HaloHpl.merge(raws).sorted_by_time()
           .non_strictly_increasing_timesteps_removed().nans_removed())
    if len(raw.time) == 0:
        return None
    raw, ibg, bg_ok = correct_background(raw, bgfiles)
    intensity = S._correct_intensity_noise_bias(raw, ibg)
    snr = intensity - 1
    beta = S._compute_beta(
        snr=snr, radial_distance=raw.radial_distance,
        wavelength=defaults.Halo.wavelength, beam_energy=defaults.Halo.beam_energy,
        receiver_bandwidth=defaults.Halo.receiver_bandwidth,
        focus=raw.header.focus_range,
        effective_diameter=defaults.Halo.effective_diameter)
    mask = (~np.isfinite(intensity)) | (intensity < 1)
    mask[:, raw.radial_distance < 90] = True
    mask |= S._uniform_nanmean(intensity, SMOOTH) < SNR_THR
    mask |= ~np.isfinite(beta)
    return dict(time=raw.time, azimuth=raw.azimuth,
                elevation=raw.elevation, r=raw.radial_distance,
                v=raw.radial_velocity.astype(np.float32),
                snr=snr.astype(np.float32), beta=beta.astype(np.float32),
                mask=mask, scan_type=raw.header.scan_type, bg_corrected=bg_ok)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("rawdir", help="folder made by fetch_vad.py")
    ap.add_argument("outdir")
    ap.add_argument("--from-date", type=date, help="YYYY-MM-DD; default first day in RAWDIR")
    ap.add_argument("--to-date", type=date, help="YYYY-MM-DD; default last day in RAWDIR")
    ap.add_argument("--tol", type=float, default=0.5, help="elevation tolerance, deg")
    ap.add_argument("--pattern", default="",
                    help="regex the 'Scan type' must match (case-insensitive); default any")
    ap.add_argument("--exclude", default="RHI",
                    help="regex the 'Scan type' must NOT match; '' = none; default RHI")
    a = ap.parse_args()
    rawdir, outdir = Path(a.rawdir), Path(a.outdir)
    meta = load_dataset(rawdir)
    elev = float(meta["elevation"])
    save_dataset(outdir, meta)
    pat = re.compile(a.pattern, re.I)
    exc = re.compile(a.exclude, re.I) if a.exclude else None
    cache = outdir / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    for day in day_dirs(rawdir, a.from_date, a.to_date):
        out = cache / f"{day.name}.npz"
        if out.exists():
            continue
        hpl = sorted(f for f in day.iterdir() if is_scan_file(f.name))
        if not hpl:
            continue
        groups = defaultdict(list)
        for r in doppy.raw.HaloHpl.from_srcs(hpl):
            st = r.header.scan_type
            if not pat.search(st) or (exc and exc.search(st)):
                continue
            sub = scan_rays(r, elev, a.tol)
            if sub is not None:
                groups[r.header.mergeable_hash()].append(sub)
        parts = [p for g in groups.values() if (p := process_group(g, bg_for(day)))]
        if not parts:
            print(day.name, "no usable data")
            continue
        # one range-gate layout per day: keep the layout with the most rays
        layouts = defaultdict(list)
        for p in parts:
            layouts[(len(p["r"]), round(float(p["r"][0]), 2), round(float(p["r"][-1]), 2))].append(p)
        keep = max(layouts.values(), key=lambda g: sum(len(p["time"]) for p in g))
        if len(layouts) > 1:
            dropped = sum(len(p["time"]) for g in layouts.values() if g is not keep for p in g)
            print(f"  {day.name}: {len(layouts)} range-gate layouts, {dropped} rays of "
                  "the smaller ones dropped")
        parts = keep
        r0 = parts[0]["r"]
        cat = {k: np.concatenate([p[k] for p in parts])
               for k in ("time", "azimuth", "elevation", "v", "snr", "beta", "mask")}
        cat["scan_type"] = np.concatenate(
            [[p["scan_type"]] * len(p["time"]) for p in parts])
        bg_ok = all(p["bg_corrected"] for p in parts)
        np.savez_compressed(out, r=r0, elev=elev, bg_corrected=bg_ok, **cat)
        print(day.name, len(cat["time"]), "rays",
              sorted({p["scan_type"] for p in parts}),
              "" if bg_ok else "(no background correction)", flush=True)


if __name__ == "__main__":
    main()
