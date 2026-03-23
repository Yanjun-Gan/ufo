#!/usr/bin/env python3
"""
Improvement in O−F Statistics by Day and Night (Per-Station Analysis)
=====================================================================

This script evaluates the impact of SnowAnalysis relative to a Control
experiment on near-surface (2-m) atmospheric observations by comparing
Observation-minus-Forecast (O−F) statistics.

Two variables are analyzed:
  • 2-m air temperature (T)
  • 2-m specific humidity (q)

For each station, observations from the Control and SnowAnalysis
experiments are matched using location (lat/lon) and time.

Statistics:
  1. Δ|mean O−F| = |O−F|_Control − |O−F|_SnowAnalysis
  2. Δ std(O−F)  = std(Control) − std(SnowAnalysis) per station

Interpretation:
  Positive → SnowAnalysis improves
  Negative → SnowAnalysis degrades

Day/Night split (Local Solar Time):
  Day   : 12–18 LST
  Night : 00–06 LST

Filtering:
  • Assimilation-used obs only
  • 2-m obs (T:181, q:192)
  • Northern Hemisphere land

Author: Yanjun Gan
"""

from datetime import datetime, timedelta
from multiprocessing import Pool
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import netCDF4 as nc
import numpy as np
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import FixedLocator
from cartopy.mpl.gridliner import LATITUDE_FORMATTER, LONGITUDE_FORMATTER
from shapely.geometry import Point
from shapely.ops import unary_union
from shapely.prepared import prep

# ======================================================
# SETTINGS
# ======================================================
expe_name_ctrl = "test3"
expe_name_snow = "test4"

start_time = datetime(2022, 10, 1)
end_time = datetime(2022, 12, 31)
cycle_hours = [0, 6, 12, 18]

base_dir_ctrl = Path(f"/gpfs/f6/drsa-precip4/scratch/Yanjun.Gan/gfs/rotdir/{expe_name_ctrl}")
base_dir_snow = Path(f"/gpfs/f6/drsa-precip4/scratch/Yanjun.Gan/gfs/rotdir/{expe_name_snow}")

plot_dir = Path("./plots")
plot_dir.mkdir(exist_ok=True)

VAR_CONFIG = {
    # q2m diagnostics are typically in `q`, but some systems may emit humidity-like
    # diagnostics under other tags (for example `tv`).
    "t": {"obs_types": {181}, "diag_tags": ("t",)},
    # Include both 188 and 192 to accommodate workflow-dependent coding.
    "q": {"obs_types": {188, 192}, "diag_tags": ("q", "tv")},
}
DAY_LST = (12, 18)
NITE_LST = (0, 6)

DOT_SIZE = 5
DOT_ALPHA = 0.75
CMAP = "RdBu_r"

proj = ccrs.PlateCarree()
_land_geom = prep(unary_union(list(cfeature.NaturalEarthFeature("physical", "land", "110m").geometries())))


# ======================================================
# FILEPATH HELPER
# ======================================================
def diag_filepath(base_dir, init_time, tag):
    return (
        base_dir
        / f"enkfgdas.{init_time:%Y%m%d}/{init_time:%H}/ensstat/analysis/atmos/"
        f"diag_conv_{tag}_ges.{init_time:%Y%m%d%H}_ensmean.nc4"
    )


# ======================================================
# LOAD ONE DAY OF DATA
# ======================================================
def load_day(args):
    day, tag, obs_types, base_dir = args

    lat_all, lon_all, omf_all, lst_all = [], [], [], []
    missing_count = 0

    for h in cycle_hours:
        t = day + timedelta(hours=h)
        f = diag_filepath(base_dir, t, tag)
        if not f.exists():
            missing_count += 1
            continue

        try:
            ds = nc.Dataset(f)

            lat = ds["Latitude"][:]
            lon = ds["Longitude"][:]
            omf = ds["Obs_Minus_Forecast_adjusted"][:]
            time = ds["Time"][:]

            obs_type = ds["Observation_Type"][:] if "Observation_Type" in ds.variables else np.ones(len(lat))
            flag = ds["Analysis_Use_Flag"][:] if "Analysis_Use_Flag" in ds.variables else np.ones(len(lat))

            m = np.isin(obs_type, list(obs_types)) & (flag == 1)

            lat, lon, omf, time = lat[m], lon[m], omf[m], time[m]
            ds.close()

            if len(lat) == 0:
                continue

            lon = ((lon + 180) % 360) - 180
            lst = (t.hour + time + lon / 15.0) % 24

            valid = np.isfinite(omf) & (lat >= 0)
            lat, lon, omf, lst = lat[valid], lon[valid], omf[valid], lst[valid]

            # land mask
            land = np.array([_land_geom.contains(Point(lo, la)) for la, lo in zip(lat, lon)])
            lat_all.append(lat[land])
            lon_all.append(lon[land])
            omf_all.append(omf[land])
            lst_all.append(lst[land])
        except Exception as e:  # pylint: disable=broad-exception-caught
            print(f"Error reading {f}: {e}")

    if missing_count > 0 and not lat_all:
        print(f"No usable files for {day:%Y-%m-%d} (tag='{tag}', missing cycles={missing_count}/{len(cycle_hours)})")

    if not lat_all:
        return None

    return {
        "lat": np.concatenate(lat_all),
        "lon": np.concatenate(lon_all),
        "omf": np.concatenate(omf_all),
        "lst": np.concatenate(lst_all),
    }


# ======================================================
# SPLIT DAY/NIGHT
# ======================================================
def split_day_night(lat, lon, omf, lst):
    out = {}
    for name, (lmin, lmax) in {"day": DAY_LST, "nite": NITE_LST}.items():
        m = (lst >= lmin) & (lst < lmax)
        out[name] = {"lat": lat[m], "lon": lon[m], "omf": omf[m]} if m.sum() else None
    return out


# ======================================================
# COMPUTE PER-STATION IMPROVEMENT
# ======================================================
def group_station_values(lat, lon, omf, resolution_deg=0.01):
    """Group O−F values by rounded station location."""
    grouped = {}
    lat_r = np.round(lat / resolution_deg) * resolution_deg
    lon_r = np.round(lon / resolution_deg) * resolution_deg
    for la, lo, val in zip(lat_r, lon_r, omf):
        key = (float(la), float(lo))
        grouped.setdefault(key, []).append(float(val))
    return grouped


def compute_improvement(ctrl, snow):
    out = {}
    for p in ["day", "nite"]:
        dc, ds = ctrl[p], snow[p]
        if dc is None or ds is None:
            out[p] = None
            continue

        g_ctrl = group_station_values(dc["lat"], dc["lon"], dc["omf"])
        g_snow = group_station_values(ds["lat"], ds["lon"], ds["omf"])
        common_keys = sorted(set(g_ctrl).intersection(g_snow))
        if len(common_keys) == 0:
            out[p] = None
            continue

        lat, lon, delta_abs = [], [], []
        std_lat, std_lon, std_val = [], [], []
        for la, lo in common_keys:
            vals_c = np.asarray(g_ctrl[(la, lo)], dtype=float)
            vals_s = np.asarray(g_snow[(la, lo)], dtype=float)
            if len(vals_c) == 0 or len(vals_s) == 0:
                continue

            # Station-level metric: |mean O−F|_Control − |mean O−F|_SnowAnalysis
            lat.append(la)
            lon.append(lo)
            delta_abs.append(np.abs(np.mean(vals_c)) - np.abs(np.mean(vals_s)))

            # Station-level spread metric (require >=2 samples in both experiments)
            if len(vals_c) >= 2 and len(vals_s) >= 2:
                std_lat.append(la)
                std_lon.append(lo)
                std_val.append(np.std(vals_c) - np.std(vals_s))

        out[p] = {
            "lat": np.asarray(lat),
            "lon": np.asarray(lon),
            "delta_absmean": np.asarray(delta_abs),
            "std_lat": np.array(std_lat),
            "std_lon": np.array(std_lon),
            "delta_std": np.array(std_val),
        }
    return out


# ======================================================
# SAFE CONCAT HELPER
# ======================================================
def cat(r, label=""):
    if not r:
        raise ValueError(f"No data loaded for {label}")
    out = []
    for k in ["lat", "lon", "omf", "lst"]:
        arrays = [x[k] for x in r if x is not None and len(x[k]) > 0]
        if not arrays:
            raise ValueError(f"No valid '{k}' data for {label}")
        out.append(np.concatenate(arrays))
    return tuple(out)


def try_cat(r, label=""):
    """Safe wrapper returning None instead of raising when no data are available."""
    try:
        return cat(r, label)
    except ValueError as e:
        print(f"Skipping: {e}")
        return None


def resolve_diag_tag(base_dir, days, diag_tags):
    """Return first diagnostic tag with at least one file available."""
    for tag in diag_tags:
        for d in days:
            for h in cycle_hours:
                t = d + timedelta(hours=h)
                if diag_filepath(base_dir, t, tag).exists():
                    return tag
    return None


def to_numpy(a):
    """Convert ndarray or MaskedArray to plain ndarray for robust stats/plotting."""
    return np.ma.filled(np.asarray(a), np.nan)


def available_obs_types(base_dir, days, tag, max_files=8):
    """Inspect a few existing files and return sorted unique Observation_Type values."""
    found = set()
    scanned = 0
    for d in days:
        for h in cycle_hours:
            t = d + timedelta(hours=h)
            f = diag_filepath(base_dir, t, tag)
            if not f.exists():
                continue
            try:
                with nc.Dataset(f) as ds:
                    if "Observation_Type" in ds.variables:
                        vals = np.asarray(ds["Observation_Type"][:]).astype(int)
                        found.update(np.unique(vals).tolist())
            except Exception:  # pylint: disable=broad-exception-caught
                continue
            scanned += 1
            if scanned >= max_files:
                return sorted(found)
    return sorted(found)


# ======================================================
# PLOT FIGURE
# ======================================================
def plot_figure(impr, title, outfile):
    fig, axes = plt.subplots(2, 2, figsize=(15, 8), subplot_kw={"projection": proj}, constrained_layout=False)
    fig.subplots_adjust(left=0.04, right=0.99, top=0.90, bottom=0.10, wspace=0.02, hspace=0.03)

    panels = [
        ("day", "delta_absmean", "(a) Δ|mean| day"),
        ("day", "delta_std", "(b) Δstd day"),
        ("nite", "delta_absmean", "(c) Δ|mean| night"),
        ("nite", "delta_std", "(d) Δstd night"),
    ]

    # Pre-compute robust color ranges for each metric so panel colors are comparable.
    vals_abs, vals_std = [], []
    for period in ["day", "nite"]:
        d = impr.get(period)
        if d is None:
            continue
        if len(d["delta_absmean"]) > 0:
            vals_abs.append(d["delta_absmean"])
        if len(d["delta_std"]) > 0:
            vals_std.append(d["delta_std"])

    def robust_scale(values):
        if not values:
            return (-1.0, 1.0)
        merged = to_numpy(np.concatenate(values))
        vmax = np.nanpercentile(np.abs(merged), 98)
        vmax = float(vmax) if np.isfinite(vmax) and vmax > 0 else 1.0
        return (-vmax, vmax)

    vmin_abs, vmax_abs = robust_scale(vals_abs)
    vmin_std, vmax_std = robust_scale(vals_std)
    norm_abs = TwoSlopeNorm(vmin=vmin_abs, vcenter=0.0, vmax=vmax_abs)
    norm_std = TwoSlopeNorm(vmin=vmin_std, vcenter=0.0, vmax=vmax_std)
    sc_abs = None
    sc_std = None

    for ax, (p, stat, t) in zip(axes.flat, panels):
        ax.set_extent([-180, 180, 0, 90], crs=proj)
        # Keep lon/lat geometry proportional for PlateCarree (better map ratio).
        ax.set_aspect("equal", adjustable="box")
        # When using equal aspect, maps can be shorter than subplot cells.
        # Anchor top-row maps downward and bottom-row maps upward to shrink middle whitespace.
        ax.set_anchor("S" if p == "day" else "N")
        ax.add_feature(cfeature.LAND, facecolor="#f0f0f0", edgecolor="none", zorder=0)
        ax.add_feature(cfeature.OCEAN, facecolor="white", edgecolor="none", zorder=0)
        ax.coastlines(linewidth=0.6)
        gl = ax.gridlines(draw_labels=True, linewidth=0.25, color="gray", alpha=0.35, linestyle="--")
        gl.xlocator = FixedLocator([-150, -90, -30, 30, 90, 150])
        gl.ylocator = FixedLocator([10, 30, 50, 70])
        gl.xformatter = LONGITUDE_FORMATTER
        gl.yformatter = LATITUDE_FORMATTER
        gl.xlabel_style = {"size": 8}
        gl.ylabel_style = {"size": 8}
        gl.top_labels = False
        gl.right_labels = False
        gl.bottom_labels = p in ["nite"]
        gl.left_labels = stat == "delta_absmean"
        ax.set_title(t, fontsize=10)

        d = impr[p]
        if d is None:
            ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center", va="center", fontsize=9, color="gray")
            continue
        if stat == "delta_absmean":
            lat, lon, val = d["lat"], d["lon"], d["delta_absmean"]
            norm = norm_abs
        else:
            lat, lon, val = d["std_lat"], d["std_lon"], d["delta_std"]
            norm = norm_std

        val = to_numpy(val)

        if len(lat) == 0:
            ax.text(0.5, 0.5, "No stations", transform=ax.transAxes, ha="center", va="center", fontsize=9, color="gray")
            continue

        sc = ax.scatter(
            lon,
            lat,
            c=val,
            cmap=CMAP,
            norm=norm,
            s=DOT_SIZE,
            alpha=DOT_ALPHA,
            linewidths=0,
            transform=proj,
        )
        if stat == "delta_absmean":
            sc_abs = sc
        else:
            sc_std = sc

    # Fixed-position colorbars keep panel geometry aligned between columns.
    fig.canvas.draw()
    pos_left = axes[1, 0].get_position()
    pos_right = axes[1, 1].get_position()
    cbar_h = 0.020
    cbar_y = max(0.03, pos_left.y0 - 0.050)

    if sc_abs is not None:
        cax_abs = fig.add_axes([pos_left.x0 + 0.02, cbar_y, pos_left.width - 0.04, cbar_h])
        cbar_abs = fig.colorbar(sc_abs, cax=cax_abs, orientation="horizontal")
        cbar_abs.set_label("Δ|O−F| (Control − SnowAnalysis)")
    if sc_std is not None:
        cax_std = fig.add_axes([pos_right.x0 + 0.02, cbar_y, pos_right.width - 0.04, cbar_h])
        cbar_std = fig.colorbar(sc_std, cax=cax_std, orientation="horizontal")
        cbar_std.set_label("Δstd(O−F) (Control − SnowAnalysis)")

    fig.suptitle(title, fontsize=13, fontweight="bold")
    plt.savefig(outfile, dpi=300)
    plt.close()


# ======================================================
# MAIN
# ======================================================
if __name__ == "__main__":
    days = [start_time + timedelta(days=i) for i in range((end_time - start_time).days + 1)]

    for var, cfg in VAR_CONFIG.items():
        obs_types = cfg["obs_types"]
        print(f"\nProcessing variable: {var}")

        tag_ctrl = resolve_diag_tag(base_dir_ctrl, days, cfg["diag_tags"])
        tag_snow = resolve_diag_tag(base_dir_snow, days, cfg["diag_tags"])
        tag = tag_ctrl or tag_snow

        if tag is None:
            print(
                f"Skipping variable '{var}': no diagnostic files found for tags {cfg['diag_tags']} "
                f"in either experiment."
            )
            continue

        if tag_ctrl != tag_snow:
            print(
                f"Warning: resolved diag tags differ (Control={tag_ctrl}, SnowAnalysis={tag_snow}). "
                f"Using '{tag}'."
            )
        else:
            print(f"Using diagnostic tag '{tag}' for variable '{var}'.")

        def load_all(base, label):
            with Pool(4) as p:
                r = p.map(load_day, [(d, tag, obs_types, base) for d in days])
            r = [x for x in r if x]
            print(f"{label}: loaded {len(r)} days")
            return r

        ctrl = load_all(base_dir_ctrl, "Control")
        snow = load_all(base_dir_snow, "SnowAnalysis")

        if not ctrl:
            obs_found = available_obs_types(base_dir_ctrl, days, tag)
            print(
                f"Control has no usable '{var}' obs for requested types {sorted(obs_types)} "
                f"with tag '{tag}'. Available Observation_Type samples: {obs_found[:20]}"
            )
        if not snow:
            obs_found = available_obs_types(base_dir_snow, days, tag)
            print(
                f"SnowAnalysis has no usable '{var}' obs for requested types {sorted(obs_types)} "
                f"with tag '{tag}'. Available Observation_Type samples: {obs_found[:20]}"
            )

        ctrl_cat = try_cat(ctrl, "Control")
        snow_cat = try_cat(snow, "SnowAnalysis")

        if ctrl_cat is None or snow_cat is None:
            print(f"Skipping variable '{var}' because one or both experiments have no usable data.")
            continue

        lat_c, lon_c, omf_c, lst_c = ctrl_cat
        lat_s, lon_s, omf_s, lst_s = snow_cat

        split_c = split_day_night(lat_c, lon_c, omf_c, lst_c)
        split_s = split_day_night(lat_s, lon_s, omf_s, lst_s)

        impr = compute_improvement(split_c, split_s)

        plot_figure(impr, f"{var.upper()} O-F Improvement", plot_dir / f"{var}_improvement.png")

    print("Done.")
