"""Average processed scan rays over a period per azimuth bin and range gate, and find
blocked beams.

Inputs : OUTDIR/cache/YYYY-MM-DD.npz and OUTDIR/dataset.json written by process_vad.py
         (one site, instrument and elevation). --from-date/--to-date select days;
         default all. Days with a different range-gate layout than the majority of
         rays are left out (reported).

Azimuth grid: detected from the data, so 5-deg steps (1-deg VAD), 15-deg steps (5-deg
VAD) and scans that skip azimuths all work. Step = smallest spacing between azimuths
that are scanned often (>= 10 % of the most common one), snapped so that 360/step is
an integer; origin = circular mean of azimuth mod step. Rays farther than step/4 from
a grid azimuth are dropped (reported); grid azimuths never scanned are listed as
"not scanned" and left out of the plots. --az-step overrides the detected step.
Outputs (TAG default: <site>_el<elev>_<first day>_<last day>):
         OUTDIR/<tag>_blockage.csv       (one row per azimuth: clear / partial / blocked)
         OUTDIR/<tag>_blockage.png       (which azimuths are blocked, and from what range)
         OUTDIR/<tag>_az_range_mean.csv  (one row per azimuth x range gate)
         OUTDIR/<tag>_az_summary.csv     (one row per azimuth, gates RMIN..RMAX pooled)
         OUTDIR/<tag>_ppi.png, OUTDIR/<tag>_az_profiles.png

Blocked-beam detection (per azimuth bin, all selected days pooled):
  SNR ratio        snr_mean_all / reference (1 = as strong as clear directions, 0.1 =
                   a tenth of it), reference = 75th percentile
                   over azimuths of snr_mean_all at the same range (the "clear" level;
                   robust while fewer than 1/4 of the azimuths are clear). Only gates
                   with r >= MIN_R and reference > REF_MIN_SNR are used (the "signal
                   window", where clear directions are well above the noise).
  obstacle_range_m first gate of the window from which >= 80 % of the remaining window
                   gates have SNR ratio < 0.5. If it is the first window gate, the beam
                   is already blocked closer than that (inside the near field).
  snr_ratio        median SNR ratio from obstacle_range_m on (whole window if clear)
  status           blocked: snr_ratio < 0.1; partial: 0.1..0.5; clear otherwise
  hard_target_fraction  fraction of rays with SNR > 0.1 and |v| < 0.3 m/s at a gate:
                   a fixed, strong, non-moving return (trees, buildings, masts). Wind
                   alone gives ~5 %; a peak > 20 % marks an obstacle at that range.
                   Meant for low elevations: in steep scans (e.g. 75 deg) clouds also
                   give strong returns with small radial velocity.
All azimuths are the lidar's own (instrument) azimuths; no north offset is applied.

Variables (radial velocity positive away from the lidar, Halo convention):
  n_rays           rays at this azimuth over the selected days
  n_valid          rays where the gate passed the noise mask
  valid_fraction   n_valid / n_rays
  v_mean, v_median, v_std   radial velocity over valid gates [m s-1]
  snr_mean_all     mean bias-corrected SNR over ALL gates, mask ignored (noise averages
                   to ~0, so this shows weak mean signal beyond the single-ray limit)
  snr_median_valid     median SNR over valid gates
  beta_median_valid    median attenuated backscatter over valid gates [m-1 sr-1]
usage: python3 average_vad.py OUTDIR [--tag TAG] [--from-date D --to-date D] [--az-step 5]
"""
import argparse
from pathlib import Path

from common import DAY_RE, date, in_range, load_dataset

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, Normalize
from matplotlib.ticker import FuncFormatter

PLAIN = FuncFormatter(lambda x, _: f"{x:g}")  # log axes labelled 0.01, 0.1, 1, not 10^-2

AZ_STEP, NAZ, ELEV = 5.0, 72, 1.0  # detected from the data / read from the cache
AZ_ORIGIN = 0.0              # grid azimuths are AZ_ORIGIN + k * AZ_STEP
GRID_TOL = 0.25              # rays farther than GRID_TOL * AZ_STEP from the grid: dropped
FREQ_SHARE = 0.1             # azimuths used for step detection: >= this x most common
SITE = ""                    # title text, from dataset.json
RMIN, RMAX = 100.0, 1500.0   # range window pooled in the per-azimuth summary
# blocked-beam detection
HARD_SNR, HARD_V = 0.1, 0.3  # hard target: SNR above, |v| [m s-1] below
HARD_FRAC = 0.2              # peak hard-target fraction that flags an obstacle
REF_PCT = 75                 # percentile over azimuths used as the clear reference
REF_MIN_SNR = 0.01           # signal window: reference mean SNR above this
MIN_R = 90.0                 # m, nearer gates are unreliable (same as process_vad)
PARTIAL_RATIO, BLOCKED_RATIO = 0.5, 0.1   # SNR / clear reference
TAIL_FRAC, MIN_TAIL = 0.8, 5
MIN_RAY_SHARE = 0.1          # bins with fewer rays than this x median are not judged
STATUS_COLOR = {"clear": "#c2c2c2", "partial": "#f18a59", "blocked": "#dc3c3d"}
# histogram bins for the medians (accurate to half a bin)
# (SNR and beta in log10 bins, so the accuracy is relative: 0.0125 in log10 = 3 %;
# valid single gates reach SNR 2e-8 and beta 1e-12 because the noise mask uses the
# 7-gate mean; values outside the edges fall into the end bins)
V_EDGES = np.arange(-40, 40.0001, 0.2)         # radial velocity, m s-1
LOGSNR_EDGES = np.arange(-8, 2.0001, 0.025)    # log10 SNR
LOGBETA_EDGES = np.arange(-13, -1.0001, 0.02)  # log10 beta, m-1 sr-1


def layout_key(r):
    return (len(r), round(float(r[0]), 2), round(float(r[-1]), 2))


def scan_cache(outdir, d0=None, d1=None):
    """Pass 1: read only light arrays of each cached day. Keep the days with the
    range-gate layout that has the most rays. Return (r, elev, files, azimuths,
    scan-type ray counts)."""
    files = [f for f in sorted((outdir / "cache").glob("*.npz"))
             if DAY_RE.fullmatch(f.stem) and in_range(f.stem, d0, d1)]
    if not files:
        raise SystemExit(f"no cache files in {outdir / 'cache'} for the chosen dates; "
                         "run process_vad.py first")
    info = []
    for f in files:
        with np.load(f) as z:
            if "elev" not in z:
                raise SystemExit(f"{f} has no elev: re-run process_vad.py")
            info.append(dict(f=f, elev=float(z["elev"]), r=z["r"], az=z["azimuth"],
                             st=z["scan_type"], bg=bool(z["bg_corrected"])
                             if "bg_corrected" in z else True))
    elevs = {i["elev"] for i in info}
    if len(elevs) > 1:
        raise SystemExit(f"cache mixes elevations {sorted(elevs)}")
    rays = {}
    for i in info:
        k = layout_key(i["r"])
        rays[k] = rays.get(k, 0) + len(i["az"])
    main_layout = max(rays, key=rays.get)
    skipped = [i["f"].stem for i in info if layout_key(i["r"]) != main_layout]
    if skipped:
        print(f"range-gate layout {main_layout} used; days with another layout left out: "
              f"{skipped}")
    info = [i for i in info if layout_key(i["r"]) == main_layout]
    no_bg = [i["f"].stem for i in info if not i["bg"]]
    if no_bg:
        print(f"{len(no_bg)} days without background correction: {no_bg[:5]}"
              + (" ..." if len(no_bg) > 5 else ""))
    st, cnt = np.unique(np.concatenate([i["st"] for i in info]), return_counts=True)
    return (info[0]["r"], elevs.pop(), [i["f"] for i in info],
            np.concatenate([i["az"] for i in info]), dict(zip(st.tolist(), cnt.tolist())))


def hist_index(x, edges):
    """Histogram bin of each value (values outside the edges go to the end bins)."""
    return np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(edges) - 2)


def hist_median(h, edges):
    """Median from histograms h[..., bins]; NaN where empty. Like numpy, an even count
    averages the two middle values, so the result is within half a bin of the exact
    median even when the distribution has a gap at the middle."""
    tot = h.sum(-1)
    cum = np.cumsum(h, -1)
    mid = (edges[:-1] + edges[1:]) / 2
    lo_rank = (np.maximum(tot, 1) - 1) // 2   # 0-based ranks of the middle values
    hi_rank = np.maximum(tot, 1) // 2
    lo = np.argmax(cum > lo_rank[..., None], axis=-1)
    hi = np.argmax(cum > hi_rank[..., None], axis=-1)
    return np.where(tot > 0, (mid[lo] + mid[hi]) / 2, np.nan)


class Accumulator:
    """Per (azimuth bin, gate) sums, counts and histograms, filled day by day so that
    memory does not grow with the number of days."""

    def __init__(self, nbin, nr):
        self.nr = nr
        z = lambda: np.zeros((nbin, nr))
        self.n, self.nv, self.sv, self.sv2 = z(), z(), z(), z()
        self.snr_sum, self.snr_cnt, self.hard = z(), z(), z()
        self.hv = np.zeros((nbin, nr, len(V_EDGES) - 1), np.int32)
        self.hs = np.zeros((nbin, nr, len(LOGSNR_EDGES) - 1), np.int32)
        self.hb = np.zeros((nbin, nr, len(LOGBETA_EDGES) - 1), np.int32)

    def _hist(self, target, a, values, ok, edges):
        nb = len(edges) - 1
        idx = np.arange(self.nr)[None, :] * nb + hist_index(values, edges)
        target[a] += np.bincount(idx[ok], minlength=self.nr * nb).reshape(self.nr, nb)

    def add(self, a, v, snr, beta, mask):
        valid = ~mask & np.isfinite(v)
        fin = np.isfinite(snr)
        self.n[a] += len(v)
        self.nv[a] += valid.sum(0)
        vv = np.where(valid, v, 0.0)
        self.sv[a] += vv.sum(0)
        self.sv2[a] += (vv.astype(np.float64) ** 2).sum(0)
        self.snr_sum[a] += np.where(fin, snr, 0.0).sum(0)
        self.snr_cnt[a] += fin.sum(0)
        self.hard[a] += ((snr > HARD_SNR) & (np.abs(v) < HARD_V)).sum(0)
        self._hist(self.hv, a, v, valid & np.isfinite(v), V_EDGES)
        with np.errstate(all="ignore"):
            ls = np.log10(snr)
            lb = np.log10(beta)
        self._hist(self.hs, a, ls, valid & (snr > 0), LOGSNR_EDGES)
        self._hist(self.hb, a, lb, valid & (beta > 0), LOGBETA_EDGES)


def azimuth_grid(azimuth, step=None):
    """Detect the scan's azimuth grid. Return (step, origin, n_bins, bin index per ray
    with -1 for off-grid rays)."""
    a = np.asarray(azimuth, dtype=float) % 360
    u, c = np.unique(np.round(a, 1) % 360, return_counts=True)
    freq = u[c >= FREQ_SHARE * c.max()]
    if step is None:
        if len(freq) < 2:
            raise SystemExit(f"only one azimuth scanned ({freq}); give --az-step")
        d = np.diff(np.append(freq, freq[0] + 360))
        d = d[d >= 1.0]                       # ignore pointing jitter below 1 deg
        step = 360 / round(360 / d.min())     # snap: 360/step must be an integer
    nbin = int(round(360 / step))
    if abs(360 / step - nbin) > 1e-6:
        raise SystemExit(f"--az-step {step} does not divide 360")
    phase = np.exp(2j * np.pi * freq / step)
    origin = float(np.round(np.angle(phase.mean()) / (2 * np.pi) * step, 3)) % step
    k = np.rint((a - origin) / step)
    resid = a - origin - k * step
    idx = np.where(np.abs(resid) <= GRID_TOL * step, k.astype(int) % nbin, -1)
    return step, origin, nbin, idx


def main():
    global AZ_STEP, NAZ, ELEV, SITE, AZ_ORIGIN
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("outdir", help="OUTDIR of process_vad.py")
    ap.add_argument("--tag", help="prefix for the output files; "
                                  "default <site>_el<elev>_<first day>_<last day>")
    ap.add_argument("--from-date", type=date, help="YYYY-MM-DD; default first cached day")
    ap.add_argument("--to-date", type=date, help="YYYY-MM-DD; default last cached day")
    ap.add_argument("--az-step", type=float,
                    help="azimuth bin width, deg; default: detected from the data")
    a = ap.parse_args()
    outdir = Path(a.outdir)
    meta = load_dataset(outdir)
    SITE = f"{meta.get('name', meta['site'])} {meta.get('instrument_name', '')}".strip()
    r, ELEV, files, azimuths, scan_types = scan_cache(outdir, a.from_date, a.to_date)
    days = [f.stem for f in files]
    period = days[0] if days[0] == days[-1] else f"{days[0]}_{days[-1]}"
    tag = a.tag or f"{meta['site']}_el{ELEV:g}_{period}"
    print(f"{SITE}, {ELEV:g} deg, {days[0]} to {days[-1]} ({len(days)} days) -> {outdir}/{tag}_*")
    AZ_STEP, AZ_ORIGIN, NAZ, idx_all = azimuth_grid(azimuths, a.az_step)
    n_off = int((idx_all < 0).sum())
    n_scanned = len(np.unique(idx_all[idx_all >= 0]))
    print(f"azimuth grid: step {AZ_STEP:g} deg, origin {AZ_ORIGIN:.2f} deg, {NAZ} bins, "
          f"{n_scanned} scanned; {n_off} off-grid rays dropped"
          + (f" (azimuths {np.unique(np.round(azimuths[idx_all < 0] % 360, 1))[:10]})"
             if n_off else ""))
    nr = len(r)
    acc = Accumulator(NAZ, nr)
    start = 0
    for f in files:  # pass 2: one day at a time
        with np.load(f) as z:
            v, snr, beta, mask = z["v"], z["snr"], z["beta"], z["mask"]
        idx = idx_all[start:start + len(v)]
        start += len(v)
        for k in np.unique(idx[idx >= 0]):
            sel = idx == k
            acc.add(k, v[sel], snr[sel], beta[sel], mask[sel])
    n, nv = acc.n, acc.nv
    with np.errstate(all="ignore"):
        v_mean = acc.sv / nv
        out = dict(
            v_mean=v_mean,
            v_median=hist_median(acc.hv, V_EDGES),
            v_std=np.sqrt(np.maximum(acc.sv2 / nv - v_mean ** 2, 0)),
            snr_mean_all=acc.snr_sum / acc.snr_cnt,
            snr_median_valid=10 ** hist_median(acc.hs, LOGSNR_EDGES),
            beta_median_valid=10 ** hist_median(acc.hb, LOGBETA_EDGES),
            hard_target_fraction=np.where(n > 0, acc.hard / np.maximum(n, 1), np.nan))
    rw = (r >= RMIN) & (r <= RMAX)
    summ = []
    for k in range(NAZ):
        if n[k, 0] == 0:
            continue
        nvw = nv[k, rw].sum()
        with np.errstate(all="ignore"):
            vm = acc.sv[k, rw].sum() / nvw
            fr = nv[k] / n[k]
            summ.append(dict(
                azimuth_deg=AZ_ORIGIN + k * AZ_STEP, n_rays=int(n[k, 0]),
                n_valid_gates=int(nvw), v_mean=vm,
                v_median=float(hist_median(acc.hv[k, rw].sum(0), V_EDGES)),
                v_std=float(np.sqrt(max(acc.sv2[k, rw].sum() / nvw - vm ** 2, 0))),
                snr_mean_all=float(acc.snr_sum[k, rw].sum() / acc.snr_cnt[k, rw].sum()),
                valid_fraction=float(nvw / (n[k, 0] * rw.sum())),
                max_range_valid50_m=float(r[fr >= 0.5].max()) if (fr >= 0.5).any()
                else np.nan))
    az = AZ_ORIGIN + np.arange(NAZ) * AZ_STEP
    A, R = np.meshgrid(az, r, indexing="ij")
    df = pd.DataFrame(dict(azimuth_deg=A.ravel(), range_m=R.ravel(),
                           height_m=(R * np.sin(np.deg2rad(ELEV))).ravel(),
                           n_rays=n.ravel().astype(int), n_valid=nv.ravel().astype(int),
                           valid_fraction=np.where(n > 0, nv / np.maximum(n, 1), np.nan).ravel(),
                           **{k: v.ravel() for k, v in out.items()}))
    df = df[df.n_rays > 0]
    df.to_csv(outdir / f"{tag}_az_range_mean.csv", index=False, float_format="%.6g")
    sdf = pd.DataFrame(summ)
    sdf.to_csv(outdir / f"{tag}_az_summary.csv", index=False, float_format="%.5g")
    nrays = int(n[:, 0].sum())
    print("days:", days[0], "to", days[-1], len(days), "days; rays:", nrays)
    print("scan types (rays):", scan_types)
    print(sdf.to_string())
    plot(outdir, tag, r, az, n, nv, out, sdf, days, nrays)

    frac = np.where(n > 0, nv / np.maximum(n, 1), np.nan)
    blk, loss, win = blockage(r, az, n[:, 0], out["snr_mean_all"],
                              out["hard_target_fraction"], frac)
    blk.to_csv(outdir / f"{tag}_blockage.csv", index=False, float_format="%.4g")
    if not win.any():
        print(f"\nno range where the clear directions have mean SNR > {REF_MIN_SNR}: "
              "too little signal to judge blockage; use more days")
        return
    print(f"\nblockage (signal window {r[win].min():.0f}-{r[win].max():.0f} m, "
          "instrument azimuth):")
    print(blk.to_string(index=False))
    for st, txt in (("blocked", f"blocked (SNR ratio < {BLOCKED_RATIO:g})"),
                    ("partial", f"partial ({BLOCKED_RATIO:g}..{PARTIAL_RATIO:g})"),
                    ("hard_target", f"hard target (> {HARD_FRAC:.0%} of rays)")):
        print(f"{txt:28s}:", ", ".join(sectors(blk, st)) or "none")
    plot_blockage(outdir, tag, r, az, blk, loss, win, frac, out["hard_target_fraction"],
                  days, nrays)


def blockage(r, az, nrays, snr_mean_all, hard, frac):
    """Per-azimuth blockage table, SNR ratio to the clear reference (az x range) and
    the signal window."""
    have = nrays >= MIN_RAY_SHARE * np.median(nrays[nrays > 0])
    with np.errstate(all="ignore"):
        ref = np.nanpercentile(snr_mean_all[have], REF_PCT, axis=0)
        ratio = np.clip(snr_mean_all, 1e-4, None) / np.clip(ref, 1e-4, None)
    win = (r >= MIN_R) & (ref > REF_MIN_SNR)
    gi = np.where(win)[0]
    rows = []
    for k in range(len(az)):
        row = dict(azimuth_deg=az[k])
        row["n_rays"] = int(nrays[k])
        if not have[k] or len(gi) == 0:
            rows.append(dict(row, status="not scanned" if nrays[k] == 0 else "too few rays"))
            continue
        x = ratio[k, gi]
        below = (x < PARTIAL_RATIO).astype(float)
        tail = np.cumsum(below[::-1])[::-1] / np.arange(len(x), 0, -1)  # share below, j..end
        cand = np.where((tail >= TAIL_FRAC) & (np.arange(len(x)) <= len(x) - MIN_TAIL))[0]
        if len(cand):
            j = cand[0]
            att = float(np.median(x[j:]))
            status = "blocked" if att < BLOCKED_RATIO else "partial"
            obst = float(r[gi[j]])
        else:
            att, status, obst = float(np.median(x)), "clear", np.nan
        near = (r >= MIN_R)
        hk = np.argmax(np.where(near, hard[k], -1))
        reach = r[frac[k] >= 0.5]
        is_hard = bool(hard[k, hk] > HARD_FRAC)
        rows.append(dict(row, status=status, snr_ratio=att, obstacle_range_m=obst,
                         obstacle_in_near_field=bool(len(cand) and j == 0),
                         hard_target=is_hard,
                         hard_target_frac_max=float(hard[k, hk]),
                         hard_target_range_m=float(r[hk]) if is_hard else np.nan,
                         reach_valid50_m=float(reach.max()) if len(reach) else 0.0))
    return pd.DataFrame(rows), ratio, win


def sectors(blk, status):
    """Contiguous azimuth sectors with this status, as text (wraps through 0/360)."""
    on = ((blk.hard_target if status == "hard_target" else blk.status == status)
          .fillna(False).to_numpy(dtype=bool))
    if not on.any():
        return []
    if on.all():
        return ["all azimuths"]
    a = blk["azimuth_deg"].to_numpy()
    start = int(np.argmin(on))           # an 'off' bin: start scanning after it
    order = np.roll(np.arange(len(on)), -start)
    out, run = [], []
    for i in order:
        if on[i]:
            run.append(a[i])
        elif run:
            out.append(run); run = []
    if run:
        out.append(run)
    return [f"{g[0]:g}" if len(g) == 1 else f"{g[0]:g}-{g[-1]:g}" for g in out]


def plot_blockage(outdir, tag, r, az, blk, loss, win, frac, hard, days, nrays):
    th_c = np.deg2rad(az)
    width = np.deg2rad(AZ_STEP) * 0.9
    judged = blk.status.isin(list(STATUS_COLOR)).to_numpy()
    colors = [STATUS_COLOR.get(s, "#ffffff") for s in blk.status]
    rmax = max(float(r[win].max()) if win.any() else 3000.0,
               float(np.nanmax(blk.get("obstacle_range_m", pd.Series([0])).fillna(0))))
    rmax_km = np.ceil(rmax / 500) * 0.5
    k = r <= rmax_km * 1000

    fig = plt.figure(figsize=(12, 12.5), constrained_layout=True)
    gs = fig.add_gridspec(3, 2, height_ratios=[1.5, 0.75, 0.75])

    # (a) status rose: bar length = range with >= 50 % valid gates
    ax = fig.add_subplot(gs[0, 0], projection="polar")
    reach = blk.get("reach_valid50_m", pd.Series(np.zeros(len(blk)))).fillna(0) / 1000
    ax.bar(th_c[judged], np.maximum(reach[judged], rmax_km * 0.12), width=width,
           color=np.array(colors, dtype=object)[judged], edgecolor="white", linewidth=0.6)
    obst = blk.get("obstacle_range_m", pd.Series(np.full(len(blk), np.nan))) / 1000
    near = blk.get("obstacle_in_near_field", pd.Series(np.zeros(len(blk)))).fillna(False)
    ok = np.isfinite(obst).to_numpy() & ~near.to_numpy(dtype=bool)
    ax.scatter(th_c[ok], obst[ok], s=14, color="#0b0b0b", zorder=3)
    ax.set_title("Valid range (>= 50 % of rays) by azimuth\n"
                 "stub = blocked within ~100 m; dot = loss starts farther out", fontsize=11)
    ax.set_ylim(0, rmax_km)
    _polar_style(ax)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in STATUS_COLOR.values()]
    handles.append(plt.Line2D([], [], marker="o", ls="", color="#0b0b0b", markersize=4))
    ax.legend(handles, ["clear", f"partial (SNR ratio {BLOCKED_RATIO:g}-{PARTIAL_RATIO:g})",
                        f"blocked (SNR ratio < {BLOCKED_RATIO:g})",
                        "loss starts (obstacle range)"],
              loc="upper left", bbox_to_anchor=(-0.12, -0.04), ncol=2, fontsize=9, frameon=False)

    # (b) SNR ratio map
    ax = fig.add_subplot(gs[0, 1], projection="polar")
    th_e = np.deg2rad(np.append(az - AZ_STEP / 2, az[-1] + AZ_STEP / 2))
    th_e = np.unwrap(th_e)
    redge = np.append(r[k] - (r[1] - r[0]) / 2, r[k][-1] + (r[1] - r[0]) / 2) / 1000
    z = np.where(win[k][None, :] & judged[:, None], loss[:, k], np.nan)
    m = ax.pcolormesh(th_e, redge, z.T, cmap="RdBu", norm=LogNorm(0.01, 100), shading="flat")
    ax.set_ylim(0, rmax_km)
    ax.set_title("SNR / SNR of clear directions\n(red = signal lost)", fontsize=11)
    _polar_style(ax)
    cb = fig.colorbar(m, ax=ax, shrink=0.7, pad=0.1, label="SNR ratio")
    cb.set_ticks([0.01, 0.1, 0.5, 1, 2, 10, 100]); cb.ax.yaxis.set_major_formatter(PLAIN)

    order = np.argsort(az)
    x = az[order]
    # (c) attenuation per azimuth
    ax = fig.add_subplot(gs[1, :])
    att = blk["snr_ratio"].to_numpy()[order] if "snr_ratio" in blk else np.ones(len(az))
    att = np.clip(att, 0.003, None)
    ax.bar(x, att - 1, bottom=1, width=AZ_STEP * 0.85,   # bars grow from ratio 1
           color=np.array(colors, dtype=object)[order])
    for y in (PARTIAL_RATIO, BLOCKED_RATIO):
        ax.axhline(y, color="#c2c2c2", lw=0.8, ls="--")
    ax.axhline(1, color="#474747", lw=0.8)
    ax.set_yscale("log")
    ax.set_ylim(0.003, max(2.0, float(np.nanmax(att)) * 1.2))
    ax.set_yticks([0.01, 0.1, 0.5, 1])
    ax.yaxis.set_major_formatter(PLAIN)
    ax.set_ylabel("SNR ratio\nbeyond obstacle")
    ax.set_xlim(-AZ_STEP / 2, 360 - AZ_STEP / 2)
    ax.set_xticks(np.arange(0, 361, 30))
    ax.grid(axis="y", color="#e7e7e7", lw=0.5)
    ax.set_title("Signal loss per azimuth (median over the signal window beyond the obstacle)",
                 fontsize=11, loc="left")

    # (d) hard-target fraction, peak over range
    ax = fig.add_subplot(gs[2, :])
    hf = blk["hard_target_frac_max"].to_numpy()[order] if "hard_target_frac_max" in blk else np.zeros(len(az))
    hr = blk["hard_target_range_m"].to_numpy()[order] if "hard_target_range_m" in blk else np.zeros(len(az))
    ax.bar(x, hf, width=AZ_STEP * 0.85, color="#7a7a7a")
    ax.axhline(HARD_FRAC, color="#c2c2c2", lw=0.8, ls="--")
    for xi, f, rr in zip(x, hf, hr):
        if f > HARD_FRAC:
            ax.text(xi, f + 0.02, f"{rr:.0f} m", rotation=90, ha="center", va="bottom", fontsize=8)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("hard-target\nfraction (peak)")
    ax.set_xlabel("instrument azimuth [deg]")
    ax.set_xlim(-AZ_STEP / 2, 360 - AZ_STEP / 2)
    ax.set_xticks(np.arange(0, 361, 30))
    ax.grid(axis="y", color="#e7e7e7", lw=0.5)
    ax.set_title(f"Rays with SNR > {HARD_SNR} and |v| < {HARD_V} m/s at one range "
                 "(fixed obstacle; label = its range)", fontsize=11, loc="left")

    fig.suptitle(f"{SITE}, {ELEV:g}° scan: blocked beams, "
                 f"{days[0]} to {days[-1]} ({nrays} rays; instrument azimuth)", fontsize=13)
    fig.savefig(outdir / f"{tag}_blockage.png", dpi=130)
    plt.close(fig)


def _polar_style(ax):
    ax.set_theta_zero_location("N"); ax.set_theta_direction(-1)
    ax.set_rlabel_position(112); ax.tick_params(labelsize=8)
    ax.grid(color="0.6", lw=0.4, alpha=0.6)


def plot(outdir, tag, r, az, n, nv, out, sdf, days, nrays):
    frac = np.where(n > 0, nv / np.maximum(n, 1), np.nan)
    rmax_km = 6.0
    k = r <= rmax_km * 1000
    th = np.unwrap(np.deg2rad(np.append(az - AZ_STEP / 2, az[-1] + AZ_STEP / 2)))
    redge = np.append(r[k] - 15, r[k][-1] + 15) / 1000
    vlim = np.nanpercentile(np.abs(np.where(frac[:, k] > 0.1, out["v_mean"][:, k], np.nan)), 98)
    snr_all = np.clip(out["snr_mean_all"][:, k], 1e-4, None)  # noise can average below 0
    panels = [
        ("Valid-gate fraction", frac[:, k], "Blues", Normalize(0, 1), ""),
        ("Mean radial velocity (valid gates)",
         np.where(frac[:, k] > 0.05, out["v_mean"][:, k], np.nan), "RdBu_r",
         Normalize(-vlim, vlim), "m s$^{-1}$  (+ away)"),
        ("Median SNR of valid gates", out["snr_median_valid"][:, k], "viridis",
         LogNorm(0.003, 1), "SNR"),
        ("Mean SNR, all gates (no mask)", snr_all, "viridis", LogNorm(1e-4, 0.1), "SNR"),
    ]
    fig, axs = plt.subplots(2, 2, figsize=(11, 10.5), subplot_kw=dict(projection="polar"),
                            constrained_layout=True)
    for ax, (title, z, cmap, norm, unit) in zip(axs.ravel(), panels):
        ax.set_theta_zero_location("N"); ax.set_theta_direction(-1)
        m = ax.pcolormesh(th, redge, z.T, cmap=cmap, norm=norm, shading="flat")
        ax.set_ylim(0, rmax_km); ax.set_title(title, fontsize=11, pad=12)
        ax.set_rlabel_position(112); ax.tick_params(labelsize=8)
        ax.grid(color="0.6", lw=0.4, alpha=0.6)
        cb = fig.colorbar(m, ax=ax, shrink=0.75, pad=0.08, label=unit)
        if isinstance(norm, LogNorm):
            cb.ax.yaxis.set_major_formatter(PLAIN)
    fig.suptitle(f"{SITE}, {ELEV:g}° elevation scan, mean per azimuth\n"
                 f"{days[0]} to {days[-1]}, {nrays} rays; radius = range [km] "
                 f"(height = range × sin {ELEV:g}° ≈ {rmax_km*1000*np.sin(np.deg2rad(ELEV)):.0f} m at "
                 f"{rmax_km:.0f} km)", fontsize=12)
    fig.savefig(outdir / f"{tag}_ppi.png", dpi=130)
    plt.close(fig)

    fig, axs = plt.subplots(3, 1, figsize=(9, 9.5), sharex=True, constrained_layout=True)
    order = np.argsort(az)
    az_x = az[order]
    gates = [300, 600, 1200, 2400]
    cols = ["#2a6fdb", "#e07b00", "#1a9e6a", "#8a4fd0"]
    for g, c in zip(gates, cols):
        i = np.argmin(np.abs(r - g))
        ok = frac[:, i] > 0.05
        axs[0].plot(az_x, np.where(ok, out["v_mean"][:, i], np.nan)[order], "-o", ms=3, lw=1.6,
                    color=c, label=f"{r[i]:.0f} m")
        axs[1].plot(az_x, frac[order, i], "-", lw=1.6, color=c)
        axs[2].plot(az_x, np.where(ok, out["snr_median_valid"][:, i], np.nan)[order], "-",
                    lw=1.6, color=c)
    axs[0].axhline(0, color="0.5", lw=0.6)
    axs[0].set_ylabel("mean radial velocity\n[m s$^{-1}$, + away]")
    axs[0].legend(title="range", ncol=4, fontsize=8, frameon=False)
    axs[1].set_ylabel("valid-gate fraction")
    axs[2].set_ylabel("median SNR, valid gates")
    axs[2].set_yscale("log"); axs[2].yaxis.set_major_formatter(PLAIN)
    axs[2].set_xlabel("instrument azimuth [deg]"); axs[2].set_xticks(np.arange(0, 361, 45))
    for ax in axs:
        ax.grid(color="0.85", lw=0.5)
    axs[0].set_title(f"{ELEV:g}° scan, mean over {days[0]} to {days[-1]} vs azimuth at selected ranges", fontsize=11)
    fig.savefig(outdir / f"{tag}_az_profiles.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit("\ninterrupted")
