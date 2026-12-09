# halo_scan_check
Check blocked beams in Halo Doppler lidar scans, for any Cloudnet site and elevation.

## Workflow

One raw folder per site, instrument and elevation. Run with the project's `.venv`
(numpy, doppy, cloudnetpy).

```
python fetch_vad.py   hyytiala data/hyytiala/el1 --elev 1 --from-date 2026-11-01 --to-date 2026-11-30
python process_vad.py data/hyytiala/el1 data/hyytiala/el1_result
python average_vad.py data/hyytiala/el1_result
python wind_vad.py    data/hyytiala/el1 data/hyytiala/el1_wind
```

Only `fetch_vad.py` takes the site and elevation. It writes `dataset.json` (site,
name, altitude, coordinates, instrument, elevation) into the raw folder;
`process_vad.py` and `wind_vad.py` copy it to their output folder, so the later
steps need no `--site` or `--elev`. A folder that already holds another site,
instrument or elevation is refused.

All steps accept `--from-date` / `--to-date` (YYYY-MM-DD, inclusive). Running
`fetch_vad.py` again with another range adds days to the same raw folder.

## Scripts

- `fetch_vad.py SITE RAWDIR --elev E --from-date D [--to-date D]`
  - Downloads every `.hpl` except `Stare*` (vertical stares, never scanning; checked
    at all Halo sites) plus `Background*.txt`. Scan files are named differently per
    site (`User*`, `VAD*`, `Wind*`, `RHI*`, ...).
  - Reads only the first 8 kB of each file and keeps it if the first ray is within
    `--tol` (0.5°) of `--elev` and the scan name matches `--pattern` (default any) and
    not `--exclude` (default `RHI`).
  - If a site has several Halo lidars it stops and lists them: pick one with
    `--instrument-pid`.
  - Only files Cloudnet lists as `uploaded` or `processed` (size > 0) are used;
    `created`/`invalid` entries are empty or broken.
  - `headers.json` remembers every file's scan name and elevation, so re-runs are fast.
  - Downloads go through a `.part` file, so Ctrl-C (or a lost connection) never leaves
    a truncated file behind; just run again.
- `process_vad.py RAWDIR OUTDIR` — doppy's Stare processing chain per day
  (background correction, noise-bias correction, β, noise mask) into
  `OUTDIR/cache/YYYY-MM-DD.npz`. Files whose rays at the elevation cover fewer than 4
  azimuths (RHIs, stares) are skipped. Sites without background files are processed
  without background correction (recorded in the cache).
  - The noise threshold is set per scan type from the data, as `1 + 3.7·σ` of the
    7-gate mean intensity in noise gates, per day (typically 1.002–1.005; it depends
    on the pulse count of the scan). Each day prints its threshold.
  - A day's cache records its input files and settings; when they change (new
    files, other `--tol`/`--pattern`/`--exclude`, new processing version) the day is
    redone, otherwise it is skipped. Unreadable files are skipped and reported.
- `average_vad.py OUTDIR` — pools the selected days per azimuth and range and
  classifies every azimuth from its SNR ratio to the clear directions
  (SNR / SNR of clear directions beyond the obstacle: blocked < 0.1, partial 0.1–0.5,
  otherwise clear), finds the obstacle range and hard targets (strong, non-moving
  returns), and writes `<tag>_blockage.csv/.png` plus mean fields. The azimuth grid
  (5° at 1°, 15° at 5°, ...) is detected from the data; off-grid rays are dropped.
  Default tag: `<site>_el<elev>_<first day>_<last day>` (one date for a single day).
  - Days are read one at a time, so memory does not grow with the period (about
    0.6 GB at 1° for a month). Medians come from fine histograms: velocity within
    0.1 m/s, SNR and β within 3 % (log-spaced bins; for an even count the two middle
    values are averaged in log units).
- `wind_vad.py RAWDIR OUTDIR` — Cloudnet's `doppler-lidar-wind` chain (doppy) at the
  dataset's elevation (Cloudnet itself only uses elevations 5–85°, closest to 75°),
  written and plotted like Cloudnet (`cloudnetpy.plotting`). `--fit auto` fits u, v
  only below 5° (w is not resolvable there); `--mask cloudnet` reproduces the mask of
  doppy 0.5.16 used in Cloudnet's Nov 2026 files.
  - Height = range · sin(measured median elevation) (doppy rounds to whole degrees),
    plus the site altitude for height above sea level.
  - A scan rotation doppy cannot fit is skipped and counted; a day that fails is
    reported and the other days go on. Output files go directly into OUTDIR.
- `common.py` — shared helpers (Cloudnet API, header parsing, `dataset.json`, dates).

## Azimuths

All azimuths are the lidar's own (instrument) azimuths; Cloudnet's north offset is not
applied anywhere. In `wind_vad.py` output, `uwind`/`vwind` are therefore along
instrument azimuth 90°/0°, not east/north, and differ from Cloudnet's files.
