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
     running mean of intensity over 7 range gates of the SAME ray < 1 + 3.7 sigma7,
     sigma7 = robust std (1.4826 MAD) of that 7-gate mean over doppy's noise gates
     (stare._locate_noise), estimated per day and scan configuration. The noise
     depends on pulses per ray: Hyytiala HALO 46 has sigma7 = 0.0012 for its 1-deg
     VAD (10000 pulses, threshold 1.0045) and 0.0007 for its 5-deg VAD (30000
     pulses, 1.0025). With too few noise gates the fixed 1.0035 is used. Smoothing
     is along range only: smoothing across neighbouring rays leaks signal into beams
     blocked by obstacles.
     doppy's own (21 ray x 3 gate) window and |v|>2 m/s velocity test are meant for
     vertical stare and are not used here (horizontal winds exceed 2 m/s).
If a day has scans with different range-gate layouts, the layout with the most
rays is kept and the others are reported. Rays keep their raw (instrument)
azimuth; average_vad.py detects the azimuth grid and bins them. A day already in
OUTDIR/cache is skipped only if it was made from the same files (names and sizes,
background files included) with the same settings; otherwise it is redone.
Unreadable .hpl files are reported and skipped.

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
                    load_dataset, read_hpl, save_dataset, scan_rays)

SNR_THR_DEFAULT = 1.0035  # used when too few noise gates to estimate the noise
NOISE_K = 3.7             # threshold = 1 + NOISE_K * sigma of the 7-gate mean
MIN_NOISE_GATES = 10_000
SMOOTH = (1, 7)  # (rays, gates)
VERSION = 2      # bump when the processing changes, so old caches are redone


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


def noise_threshold(raw, intensity, smooth):
    """1 + NOISE_K * robust std of the 7-gate mean intensity over noise gates."""
    noise = S._locate_noise(intensity)
    noise[:, raw.radial_distance <= 90] = False
    x = smooth[noise & np.isfinite(smooth)]
    if x.size < MIN_NOISE_GATES:
        return SNR_THR_DEFAULT
    sigma7 = 1.4826 * np.median(np.abs(x - np.median(x)))
    return float(1 + NOISE_K * sigma7)


def source_key(hpl, bgfiles, a):
    """Fingerprint of a day's inputs and settings, to tell whether a cache is current."""
    files = ";".join(f"{f.name}:{f.stat().st_size}" for f in sorted(hpl + bgfiles))
    return f"v{VERSION}|tol={a.tol}|pattern={a.pattern}|exclude={a.exclude}|{files}"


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
    smooth = S._uniform_nanmean(intensity, SMOOTH)
    thr = noise_threshold(raw, intensity, smooth)
    mask = (~np.isfinite(intensity)) | (intensity < 1)
    mask[:, raw.radial_distance < 90] = True
    mask |= smooth < thr
    mask |= ~np.isfinite(beta)
    return dict(time=raw.time, azimuth=raw.azimuth,
                elevation=raw.elevation, r=raw.radial_distance,
                v=raw.radial_velocity.astype(np.float32),
                snr=snr.astype(np.float32), beta=beta.astype(np.float32),
                mask=mask, scan_type=raw.header.scan_type, bg_corrected=bg_ok,
                snr_threshold=thr)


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
        hpl = sorted(f for f in day.iterdir() if is_scan_file(f.name))
        if not hpl:
            continue
        bgfiles = bg_for(day)
        key = source_key(hpl, bgfiles, a)
        if out.exists():
            with np.load(out) as c:
                old = str(c["source_key"]) if "source_key" in c else None
            if old == key:
                continue
            print(f"{day.name}: inputs or settings changed since the cache was made; redoing")
        groups = defaultdict(list)
        n_type = n_noppi = 0
        for r in read_hpl(hpl):
            st = r.header.scan_type
            if not pat.search(st) or (exc and exc.search(st)):
                n_type += 1
                continue
            sub = scan_rays(r, elev, a.tol)
            if sub is None:
                n_noppi += 1
            else:
                groups[r.header.mergeable_hash()].append(sub)
        parts = [p for g in groups.values() if (p := process_group(g, bgfiles))]
        if not parts:
            print(f"{day.name} no usable data ({len(hpl)} files: {n_type} left out by "
                  f"--pattern/--exclude, {n_noppi} without rays at {elev:g} +- {a.tol:g} deg "
                  f"over >= 4 azimuths, e.g. RHI or stare)")
            out.unlink(missing_ok=True)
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
        thr = {p["scan_type"]: round(p["snr_threshold"], 4) for p in parts}
        tmp = out.with_name(out.stem + ".tmp.npz")
        np.savez_compressed(tmp, r=r0, elev=elev, bg_corrected=bg_ok, source_key=key,
                            snr_threshold=max(thr.values()), **cat)
        tmp.replace(out)  # never leave a half-written cache file
        print(day.name, len(cat["time"]), "rays, noise threshold", thr,
              "" if bg_ok else "(no background correction)", flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit("\ninterrupted")
