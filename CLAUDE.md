# Notes for Claude (and future me)

Goal: find which azimuths of a Halo Doppler lidar's low-elevation scans are blocked
(trees, buildings, masts), from raw files on the Cloudnet API. Workflow and scripts are
described in README.md.

## Setup
```
python -m venv .venv && .venv/bin/pip install -r requirements.txt
```
Always run with `.venv/bin/python`; the system python has no numpy. The code calls
doppy's private functions (`_correct_background`, `_compute_wind`, ...), so keep the
pinned doppy version unless deliberately upgrading and re-checking results.

## Decisions (keep these)
- **Instrument azimuth only.** Never apply Cloudnet's azimuth (north) offset anywhere.
  Blockage must be in the lidar's own angles. Wind u/v are therefore along instrument
  90°/0°, not east/north.
- **No dB.** Show SNR as plain values and ratios (log-scaled axes are fine, but tick
  labels as 0.01, 0.1, 1). Blockage: SNR ratio to clear directions, blocked < 0.1,
  partial 0.1–0.5.
- **File selection:** every `.hpl` except `Stare*`. Scan file names differ per site
  (User*, VAD*, Wind*, RHI*, Processed*); Stare* were checked to be vertical-only at all
  18 Cloudnet Halo sites on 2026-11-20. RHIs are excluded by default (`--exclude RHI`).
- Only `fetch_vad.py` takes the site; it writes `dataset.json`, which the other scripts
  read. One raw folder = one site, instrument and elevation. Dates via
  `--from-date/--to-date`, not months.
- Cloudnet's download endpoint ignores HTTP Range: headers are read by streaming the
  first 8 kB and closing. Only raw files with status uploaded/processed and size > 0.
- Azimuth grid is detected from the data (1° scan at Hyytiälä: 5° steps; 5° scan: 15°
  steps). Don't assume a step.
- Wind below 5° elevation: fit u, v only (w = 0). A 3-parameter fit amplifies w by
  1/sin(el), about 57× at 1°. Cloudnet itself only makes wind from 5–85° scans
  (Hyytiälä: the 70° scan).
- Noise threshold is estimated per day and scan type (1 + 3.7·σ of the 7-gate mean),
  because it depends on the pulse count; a fixed 1.0035 was wrong for some scans.

## Reference results (to check against after changes)
Hyytiälä FMI HALO 46, 2026-11-03..30, instrument azimuth:
- 1° scan: blocked 30, 115, 125, 145, 195, 220–230, 245–305; partial 135, 155–160, 310;
  hard targets 140–165 (~550–800 m), 200, 240.
- 5° scan: blocked 195, 285–300.
