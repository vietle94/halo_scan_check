"""Compute the Cloudnet 'doppler-lidar-wind' product from Halo VAD scans at ANY
elevation (e.g. 1 or 5 deg), with exactly doppy's processing chain.

Cloudnet runs doppy.product.Wind.from_halo_data, which only accepts elevations in
[5, 85] deg and then picks the one closest to 75 deg; at Hyytiala that is the
70-deg VAD. This script runs the same doppy steps (doppy.product.wind) but on the
elevation you choose:
  1. parse every .hpl except Stare*; per file keep rays with |elev - ELEV| < TOL that
     cover >= 4 azimuths (no RHIs/stares), whose 'Scan type' matches --pattern and
     not --exclude; keep the scan configuration with the most rays
  2. merge, sort by time, drop non-increasing timesteps and NaNs
  3. _group_scans_by_azimuth_rotation  -> one group per full azimuth rotation
  4. _compute_wind per group: least-squares fit of u, v, w to the radial velocities
     of all rays (Paeschke et al. 2015), with RMSE per range gate
  5. mask, --mask doppy (installed doppy, 0.5.19: RMSE > noise-based threshold,
     neighbour difference > 20 m/s, isolated pixels) or --mask cloudnet (doppy 0.5.16,
     used for the Cloudnet files in Nov 2026: RMSE > 5 m/s, neighbour difference)
Option --fit uv (not in doppy; default "auto" = uv below 5 deg, uvw from 5 deg as
in doppy): fit only u and v with w = 0. w enters the radial
velocity as w * sin(elev) (0.017 at 1 deg), so a 3-parameter fit at 1 deg gives w
with a spread of ~80 m/s (2026-11-20). doppy's 20 m/s neighbour test also looks at
w, and at 1 deg it masks ~91% of the gates that pass the RMSE test.
Output is written like Cloudnet's file (uwind, vwind, uwind_raw, vwind_raw on
height above mean sea level = range * sin(elev) + site altitude, as in doppy and
Cloudnet but with the measured median elevation instead of whole degrees; Earth
curvature is ignored, ~+8.5 m at 12 km range, which matters at
1 deg where the top gate is ~209 m). Plots use cloudnetpy.plotting.generate_figure
without title/subtitle, like the images on cloudnet.fmi.fi.

Azimuths are the lidar's own (instrument) azimuths: Cloudnet's azimuth offset is
NOT applied (project choice). So "uwind"/"vwind" are the components along
instrument azimuth 90 / 0 deg, not true east / north, and differ from Cloudnet's
files unless the instrument happens to point north (Hyytiala HALO 46: offset 251).

Input : RAWDIR from fetch_vad.py (site, instrument, elevation in RAWDIR/dataset.json)
Output: OUTDIR/YYYYMMDD_<site>_wind_el<ELEV>[_uv].nc and ..._<variable>.png

usage: python3 wind_vad.py RAWDIR OUTDIR [--from-date D --to-date D] [--mask cloudnet]
"""
import argparse
import datetime
import re
from collections import defaultdict
from pathlib import Path

import netCDF4
import numpy as np
import doppy
from doppy.product import wind as W

from common import date, day_dirs, is_scan_file, load_dataset, read_hpl, save_dataset, scan_rays

PLOT_VARS = ["uwind", "vwind", "uwind_raw", "vwind_raw"]


def mask_0516(wind, rmse):
    """doppy 0.5.16 _compute_mask (the version in Cloudnet's files, Nov 2026)."""
    from scipy.ndimage import generic_filter
    def neighbour_diff(x):
        return np.max(np.abs(x - x[len(x) // 2]))
    neighbour = np.any(generic_filter(wind, neighbour_diff, size=(1, 3, 1)) > 20, axis=2)
    return np.array((rmse > 5) | neighbour, dtype=bool)


def fit_uv(raw):
    """Like doppy wind._compute_wind, but fits only u, v (w = 0)."""
    el, az = np.deg2rad(raw.elevation), np.deg2rad(raw.azimuth)
    A = np.c_[np.sin(az) * np.cos(el), np.cos(az) * np.cos(el)]
    uv = np.linalg.pinv(A) @ raw.radial_velocity
    rmse = np.sqrt(np.mean((A @ uv - raw.radial_velocity) ** 2, axis=0))
    wind = np.c_[uv.T, np.zeros(uv.shape[1])]
    elevation = np.round(raw.elevation)
    if not np.allclose(elevation, elevation[0]):
        raise ValueError("Elevations in the scan differ")
    return raw.time[len(raw.time) // 2], elevation[0], wind, rmse


def compute_wind(hpl_files, elev, tol, pattern, exclude=None, mask_kind="doppy", fit="uvw"):
    """doppy.product.Wind.from_halo_data with the elevation selection replaced."""
    groups = defaultdict(list)
    for r in read_hpl(hpl_files):
        st = r.header.scan_type
        if not pattern.search(st) or (exclude and exclude.search(st)):
            continue
        sub = scan_rays(r, elev, tol)
        if sub is not None:
            groups[r.header.mergeable_hash()].append(sub)
    if not groups:
        raise doppy.exceptions.NoDataError(f"no rays at {elev:g} deg")
    raws = max(groups.values(), key=lambda g: sum(len(r.time) for r in g))
    raw = (doppy.raw.HaloHpl.merge(raws).sorted_by_time()
           .non_strictly_increasing_timesteps_removed().nans_removed())

    scan = W._group_scans_by_azimuth_rotation(raw.time, raw.azimuth)
    time, winds, rmses, bad = [], [], [], 0
    for g in np.unique(scan):
        pick = scan == g
        if pick.sum() < W.MIN_PROFILES_PER_SCAN:
            continue
        try:
            t, _, w, rm = (fit_uv if fit == "uv" else W._compute_wind)(raw[pick])
        except ValueError:
            # doppy rounds elevations to whole degrees and refuses a rotation whose
            # rays round differently (e.g. 4.49 / 4.51 deg); skip that rotation
            bad += 1
            continue
        time.append(t); winds.append(w[None]); rmses.append(rm[None])
    if bad:
        print(f"  {bad} rotations skipped (elevations round to different whole degrees)")
    if not time:
        raise doppy.exceptions.NoDataError("no complete azimuth rotation")
    wind, rmse = np.concatenate(winds), np.concatenate(rmses)
    # height from the measured elevation (doppy uses the elevation rounded to whole
    # degrees: the same at 70 deg, but ~10 % off at e.g. 4.5 deg)
    el_used = float(np.round(np.median(raw.elevation), 2))
    if mask_kind == "cloudnet":
        mask = mask_0516(wind, rmse)
    else:
        mask = W._compute_mask(wind, rmse, W._estimate_rmse_threshold(raw))
    return W.Wind(time=np.array(time),
                  height=raw.radial_distance * np.sin(np.deg2rad(el_used)),
                  zonal_wind=wind[:, :, 0], meridional_wind=wind[:, :, 1],
                  vertical_wind=wind[:, :, 2], mask=mask,
                  system_id=raw.header.system_id,
                  options=None), rmse


def write_nc(wind, rmse, path, day, meta, elev):
    """doppy's writer, then the metadata Cloudnet adds (height a.s.l., location)."""
    wind.write_to_netcdf(path)
    with netCDF4.Dataset(path, "a") as nc:
        nc["height"][:] = nc["height"][:] + meta["altitude"]
        nc["height"].long_name = "Height above mean sea level"
        nc["height"].standard_name = "height_above_mean_sea_level"
        for k in ("altitude", "latitude", "longitude"):
            v = nc.createVariable(k, "f4")
            v[:] = meta[k]
            v.units = "m" if k == "altitude" else ("degree_north" if k == "latitude"
                                                    else "degree_east")
        v = nc.createVariable("rmse", "f4", ("time", "height"))
        v[:] = rmse
        v.units, v.long_name = "m s-1", "RMSE of the radial velocity fit"
        v = nc.createVariable("elevation", "f4")
        v[:] = elev
        v.units, v.long_name = "degrees", "VAD elevation angle"
        y, m, d = day.split("-")
        nc.setncatts(dict(year=y, month=m, day=d, location=meta["name"],
                          cloudnet_file_type="doppler-lidar-wind",
                          title=f"Wind from {elev:g}-deg scans, {meta['name']}",
                          source=f"HALO Doppler lidar {meta.get('instrument_name', '')}".strip(),
                          instrument_pid=meta.get("instrument_pid", ""),
                          azimuth_reference="instrument azimuth, no north offset applied: "
                                            "uwind/vwind are along instrument 90/0 deg",
                          history=f"{datetime.datetime.now(datetime.UTC):%Y-%m-%d %H:%M:%S} "
                                  f"+00:00 - wind_vad.py (doppy {doppy.__version__}), "
                                  f"elevation {elev:g} deg"))


def plot(path, outdir, max_y):
    from cloudnetpy.plotting import generate_figure, PlotParameters
    opts = PlotParameters(max_y=max_y, title=False, subtitle=False)
    for var in PLOT_VARS:
        png = outdir / f"{path.stem}_{var}.png"
        generate_figure(path, [var], show=False, output_filename=png, options=opts)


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
    ap.add_argument("--mask", choices=["doppy", "cloudnet"], default="doppy",
                    help="doppy: installed doppy's mask; cloudnet: doppy 0.5.16 mask")
    ap.add_argument("--fit", choices=["auto", "uvw", "uv"], default="auto",
                    help="uvw: doppy's fit; uv: w = 0; auto: uv below 5 deg, else uvw")
    ap.add_argument("--max-y", type=float,
                    help="plot top, km above ground; default from the data")
    ap.add_argument("--no-plot", action="store_true")
    a = ap.parse_args()
    rawdir, outdir = Path(a.rawdir), Path(a.outdir)
    meta = load_dataset(rawdir)
    save_dataset(outdir, meta)
    elev = float(meta["elevation"])
    fit = a.fit if a.fit != "auto" else ("uv" if elev < W.MIN_VAD_ELEVATION_DEG else "uvw")
    pat = re.compile(a.pattern, re.I)
    exc = re.compile(a.exclude, re.I) if a.exclude else None
    print(f"{meta['name']} {meta.get('instrument_name', '')}, {elev:g} deg, fit {fit}, "
          f"mask {a.mask}", flush=True)
    for day in day_dirs(rawdir, a.from_date, a.to_date):
        hpl = sorted(f for f in day.iterdir() if is_scan_file(f.name))
        if not hpl:
            print(day.name, "no files"); continue
        try:
            wind, rmse = compute_wind(hpl, elev, a.tol, pat, exc, a.mask, fit)
        except doppy.exceptions.NoDataError as e:
            print(day.name, "no wind:", e); continue
        except Exception as e:  # one bad day should not stop the others
            print(day.name, f"failed: {type(e).__name__}: {e}"); continue
        nc = outdir / (f"{day.name.replace('-', '')}_{meta['site']}_wind_el{elev:g}"
                       f"{'_uv' if fit == 'uv' else ''}.nc")
        write_nc(wind, rmse, nc, day.name, meta, elev)
        valid = ~wind.mask
        print(f"{day.name}: {len(wind.time)} profiles, "
              f"valid {valid.mean():.1%}, max height {wind.height.max():.0f} m AGL", flush=True)
        if not a.no_plot:
            top = wind.height.max() / 1000  # km; whole km like Cloudnet's 12 km when high
            plot(nc, outdir, a.max_y or (np.ceil(top) if top > 2 else np.ceil(top * 10) / 10))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit("\ninterrupted")
