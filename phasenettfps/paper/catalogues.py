"""Plot delay selection, MCMC histograms and earthquake/station maps."""

import argparse
import json
import subprocess
from pathlib import Path

import h5py
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

from . import CACHE, CATALOGUES, DATA, OUTPUT, pdf
from .prepare import times


def relief():
    grid = CACHE / "relief.nc"
    if not grid.exists():
        CACHE.mkdir(exist_ok=True)
        subprocess.run(
            ["gmt", "grdcut", "@earth_relief_02m_g", "-R174/191/-28/-10", "-Grelief.nc"],
            cwd=CACHE,
            check=True,
        )
    with h5py.File(grid) as nc:
        return tuple(nc[k][:] for k in ("lon", "lat", "z"))


mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.linewidth": 0.72,
        "axes.edgecolor": "#141414",
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "axes.labelsize": 10.5,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "axes.labelcolor": "#121212",
        "text.color": "#121212",
        "xtick.color": "#121212",
        "ytick.color": "#121212",
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
    }
)
NAMES = ["Manual", "Iteration 1", "Iteration 2", "Iteration 3", "After QC3"]
INK = "#101010"


def manual():
    a = pd.read_csv(DATA / "catalog/tonga_picks_updated_2023_0426.csv").dropna(
        subset="arrival_time_PS"
    )
    e = pd.read_csv(DATA / "catalog/tonga_catalog_updated_2023_0426.csv")
    a = a.merge(e[["originid", "longitude", "latitude", "depth"]], on="originid", validate="m:1")
    st = {
        k.split(".")[1]: v
        for k, v in json.loads((DATA / "stations/stations.json").read_text()).items()
    }
    # https://ds.iris.edu/mda/YL/F01/--/ 2009-11-21 to 2010-11-24, LDEO Deep OBS F01.
    st["F01"] = {"longitude": -173.913193, "latitude": -20.795}
    a["SLAT"] = a.stacode.map({k: v["latitude"] for k, v in st.items()})
    a["SLON"] = a.stacode.map({k: v["longitude"] for k, v in st.items()})
    a["delay"] = (times(a.arrival_time_PS) - times(a.arrival_time_P)).dt.total_seconds()
    a["sp"] = (times(a.arrival_time_S) - times(a.arrival_time_P)).dt.total_seconds()
    if not a[["SLAT", "SLON", "latitude", "longitude", "depth"]].notna().all().all():
        raise ValueError("Missing coordinates for manual picks")
    return a.rename(
        columns={
            "stacode": "STATION",
            "originid": "EVENT_ID",
            "longitude": "ELON",
            "latitude": "ELAT",
            "depth": "EDEP",
        }
    )


def distance(t):
    # 3-D straight-line distance. Stations at sea level as in original Fig. 3.
    a, b, c, d = np.deg2rad([t.ELAT, t.SLAT, t.ELON, t.SLON])
    h = np.sin((a - b) / 2) ** 2 + np.cos(a) * np.cos(b) * np.sin((c - d) / 2) ** 2
    return np.sqrt(t.EDEP**2 + 4 * 6371 * (6371 - t.EDEP) * h)


def title(ax, i, extra):
    ax.set_title("(" + chr(97 + i) + ")  " + NAMES[i], loc="left", weight="bold", color=INK, pad=9)
    ax.set_title(extra, loc="right", fontsize=10, color="#181818", pad=9)


# Exact PDF colours. Separate the two documented QC1 stages.
palette = ["#ff00ff", "#000000", "#00ff00", "#0000ff", "#ff0000"]
sym = ["+", "o", "o", "o", "o"]
labels = [
    "S−P",
    "X−P removed by QC1 (depth)",
    "X−P removed by QC1 (energy step)",
    "X−P not retained by QC2",
    "Final X−P",
]


def plot_delays():
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 9.1), sharex=True, sharey=True)
    fig.subplots_adjust(
        left=0.069, right=0.982, bottom=0.073, top=0.952, hspace=0.176, wspace=0.082
    )
    for i, ax in enumerate(axes.flat):
        if i:
            f = pd.read_csv(CACHE / f"flow{i}.csv").rename(columns={"sta": "STATION"})
        else:
            f = manual()
            f["class"] = "saved"
        f["km"] = distance(f)
        sk = f.drop_duplicates(["EVENT_ID", "STATION"]).dropna(subset=["sp"])
        sk = sk[sk.sp > 0]
        ax.set(
            xlim=(0, 1200),
            ylim=(0, 100),
            xticks=np.arange(0, 1201, 200),
            yticks=np.arange(0, 101, 20),
        )
        ax.tick_params(direction="in", top=True, right=True, length=4)
        ax.minorticks_on()
        ax.tick_params(which="minor", direction="in", top=True, right=True, length=2)
        ax.scatter(sk.km, sk.sp, marker="+", s=11, c=palette[0], linewidths=0.58, rasterized=True)
        keep = f["class"] == "saved"
        pre = f["class"] == "before"
        masks = {
            1: pre & (f.EDEP < 50),
            2: pre & (f.EDEP >= 50),
            3: f["class"].isin(["no_score", "low"]),
            4: keep,
        }
        assert (sum(s.astype(int) for s in masks.values()) == (f["class"] != "merged")).all()
        for k in (1, 2, 3, 4):
            v = f[masks[k]]
            if k == 4:
                ax.scatter(
                    v.km,
                    v.delay,
                    marker="o",
                    s=3.4,
                    lw=0.54,
                    edgecolors=palette[k],
                    facecolors="none",
                    rasterized=True,
                )
            elif len(v):
                ax.scatter(
                    v.km,
                    v.delay,
                    marker="o",
                    s=[0, 2.35, 4.6, 3.35][k],
                    facecolors=palette[k],
                    edgecolors="none",
                    rasterized=True,
                )
        title(ax, i, f"{int(keep.sum()):,} " + ("saved" if i else "PS picks"))
        if i % 2 == 0:
            ax.set_ylabel("Differential traveltime (s)")
        if i >= 2:
            ax.set_xlabel("Hypocentral distance (km)")
        items = labels if i else ["S−P", "Manual PS−P"]
        keys = [
            Line2D(
                [],
                [],
                color=palette[j],
                marker=sym[j],
                markerfacecolor="none" if j == 4 else palette[j],
                ms=7 if not j else 4.7,
                ls="none",
                markeredgewidth=1 if j in (0, 4) else 0,
            )
            for j in (range(5) if i else [0, 4])
        ]
        box = ax.legend(
            keys,
            items,
            loc="upper left",
            fontsize=9.1,
            facecolor="white",
            edgecolor="black",
            framealpha=1,
            fancybox=False,
            borderaxespad=0.65,
            borderpad=0.52,
            labelspacing=0.34,
            handlelength=0.84,
            handletextpad=0.48,
        )
        box.get_frame().set_linewidth(0.72)
    fig.savefig(pdf(3), dpi=500)
    plt.close(fig)


def plot_histograms():
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2), sharex=True)
    fig.subplots_adjust(left=0.083, bottom=0.103, right=0.977, top=0.954, wspace=0.19, hspace=0.226)
    edges = np.arange(21) / 20
    for i, ax in enumerate(axes.flat):
        s = np.load(CACHE / f"scores{i}.npy")
        counts = np.histogram(s, edges)[0]
        assert counts.sum() == len(s)
        assert counts[10:].sum() == (s >= 0.5).sum()
        ax.bar(
            edges[:-1],
            counts,
            width=0.05,
            align="edge",
            facecolor="none",
            edgecolor="black",
            linewidth=1.45,
            clip_on=True,
        )
        ax.tick_params(direction="in", right=True, top=True, length=4)
        ax.minorticks_on()
        ax.tick_params(direction="in", right=True, top=True, which="minor", length=2)
        ax.set(
            xlim=(0, 1),
            ylim=(0, 1850 if not i else 12750),
            yticks=np.arange(0, 1800, 500) if not i else np.arange(0, 12500, 2500),
            xticks=np.arange(6) / 5,
        )
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.text(
            0.023,
            0.953,
            "(" + chr(97 + i) + ")",
            va="top",
            ha="left",
            size=14,
            transform=ax.transAxes,
        )
        ax.text(
            0.977,
            0.949,
            NAMES[i],
            va="top",
            ha="right",
            size=13,
            color="#ff0000",
            transform=ax.transAxes,
        )
        ax.text(0.024, 0.813, f"n = {len(s):,}", size=10.5, ha="left", transform=ax.transAxes)
        if i:
            ax.axvline(0.5, color="#ff0000", lw=1.6, ls=(0, (4, 3)), zorder=5)
            ax.text(
                0.468,
                0.915,
                "0.5",
                transform=ax.transAxes,
                ha="right",
                va="center",
                color="#e00",
                weight="bold",
            )
            ax.text(
                0.911,
                0.814,
                f"{sum(s >= 0.5):,} pass",
                transform=ax.transAxes,
                ha="right",
                size=10.4,
                color="black",
            )
        if i % 2 == 0:
            ax.set_ylabel("Count", fontsize=12)
        if i >= 2:
            ax.set_xlabel("Posterior mean trustworthiness", fontsize=11.5)
    fig.savefig(pdf(4))
    plt.close(fig)


def depth_palette(levels=1401):
    return LinearSegmentedColormap.from_list(
        "jet_reversed",
        [
            (0, "#7f0000"),
            (0.125, "#ff0000"),
            (0.375, "#ffff00"),
            (0.625, "#00ffff"),
            (0.875, "#0000ff"),
            (1, "#00007f"),
        ],
        N=levels,
    )


def plot_maps(final_catalogue):
    # The original GMT matlab/jet.cpt, reversed, and gray.cpt, reversed.
    lon, lat, z = relief()
    groups = (
        [manual()]
        + [
            pd.read_csv(CATALOGUES / f"TongaML_final_catalog_picks_with_pstime_iter{i}.csv").dropna(
                subset="PSTIME"
            )
            for i in range(1, 4)
        ]
        + [pd.read_csv(final_catalogue)]
    )
    fig, axes = plt.subplots(2, 3, figsize=(13.1, 12.7))
    fig.subplots_adjust(left=0.047, right=0.991, top=0.96, bottom=0.044, wspace=0.088, hspace=0.136)
    ec = depth_palette()
    en = Normalize(vmin=0, vmax=700, clip=True)
    sc = mpl.colormaps["gray_r"]
    sn = Normalize(vmin=0, vmax=3100)
    net = {
        k.split(".")[1]: k.split(".")[0]
        for k in json.loads((DATA / "stations/stations.json").read_text())
    }
    net["F01"] = "YL"
    marker = {"YL": "v", "Z1": "^", "II": "s"}

    def sea(ax):
        ax.set_facecolor("white")
        ax.contour(
            lon, lat, z, levels=[-6000, -4000, -2000], colors="#d1d1d1", linewidths=0.33, zorder=0
        )
        ax.contour(
            lon,
            lat,
            z,
            levels=[-10000, -9000, -8000, -7000],
            colors="#9c9c9c",
            linewidths=0.48,
            zorder=0,
        )
        ax.contourf(lon, lat, z, levels=[0, 3000], colors="#c9c9c9", zorder=0)
        ax.contour(lon, lat, z, levels=[0], colors="#909090", linewidths=0.42, zorder=0)

    def markers(ax, st):
        # One station symbol at the original position, halo drawn before any station markers.
        for halo in [True, False]:
            for k, s in st.groupby("net"):
                size = {"YL": 19, "Z1": 30, "II": 21}[k]
                ax.scatter(
                    s.SLON,
                    s.SLAT,
                    marker=marker[k],
                    s=size,
                    facecolors="white" if halo else sc(sn(s.n.to_numpy())),
                    linewidths=2.2 if halo else 0.87,
                    edgecolors="white" if halo else "black",
                    zorder=4 if halo else 5,
                )

    size_per_pick = 4.4
    networks = set()
    for i, (ax, t) in enumerate(zip(axes.flat, groups)):
        t = t.assign(ELON=t.ELON % 360, SLON=t.SLON % 360)
        ev = (
            t.groupby("EVENT_ID")
            .agg(
                ELON=("ELON", "first"),
                ELAT=("ELAT", "first"),
                depth=("EDEP", "first"),
                n=("STATION", "size"),
            )
            .sort_values("n", ascending=False)
        )
        st = (
            t.groupby("STATION")
            .agg(SLON=("SLON", "first"), SLAT=("SLAT", "first"), n=("EVENT_ID", "size"))
            .sort_values("n")
        )
        st["net"] = st.index.map(net)
        assert not st.net.isna().any()
        networks.update(st.net)
        for x, y in [(ev.ELON, ev.ELAT), (st.SLON, st.SLAT)]:
            assert x.between(177.55, 189.28).all() and y.between(-26.35, -10.98).all()
            assert not ((x < 184.8) & (y > -15)).any()
        assert (st.n.sum() == ev.n.sum() == len(t)) and not t.duplicated(
            ["EVENT_ID", "STATION"]
        ).any()
        sea(ax)
        ax.scatter(
            ev.ELON,
            ev.ELAT,
            c=ev.depth,
            cmap=ec,
            norm=en,
            s=size_per_pick * ev.n,
            linewidths=0,
            alpha=0.9,
            zorder=2,
            rasterized=True,
        )
        markers(ax, st)
        ax.set(
            xlim=(177.55, 189.28),
            ylim=(-26.35, -10.98),
            xticks=[178, 181, 184, 187],
            yticks=[-24, -21, -18, -15, -12],
        )
        ax.set_aspect(1 / np.cos(np.deg2rad(19)), adjustable="box")
        ax.set_xticklabels(["178°E", "179°W", "176°W", "173°W"])
        ax.set_yticklabels([f"{k}°S" for k in (24, 21, 18, 15, 12)] if i % 3 == 0 else [""] * 5)
        ax.tick_params(direction="in", right=True, top=True, pad=6)
        ax.minorticks_on()
        ax.tick_params(which="minor", direction="in", right=True, top=True, length=2)
        ax.text(
            0.036,
            0.962,
            "(" + chr(97 + i) + ")  " + NAMES[i],
            transform=ax.transAxes,
            ha="left",
            va="top",
            weight="bold",
            fontsize=13.5,
            bbox={"fc": "white", "ec": "none", "pad": 1},
        )
        ax.text(
            0.037,
            0.90,
            f"{len(t):,} PS picks\n{len(ev):,} events, {len(st)} stations",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=10.6,
            linespacing=1.4,
            bbox={"fc": "white", "ec": "none", "pad": 1},
        )
        ax.text(178.58, -17.61, "Fiji", ha="center", fontsize=10.8, weight="bold")
        ax.text(
            187.38, -23.2, "Tonga Trench", ha="center", rotation=65, fontsize=10.5, weight="bold"
        )
    key = axes.flat[5]
    key.set(xlim=(0, 1), ylim=(0, 1))
    key.axis("off")

    def label(x, y, t, bold=False, size=11):
        key.text(
            x,
            y,
            t,
            ha="left",
            va="center",
            fontsize=size,
            weight="bold" if bold else "normal",
            color="black",
        )

    label(0.065, 0.942, "Earthquakes", True, 14)
    label(0.065, 0.87, "PS picks per event  (circle area)")
    for x, n in zip(np.linspace(0.095, 0.91, 5), [1, 3, 6, 12, 23]):
        key.scatter(x, 0.80, s=size_per_pick * n, c="black", edgecolor="none")
        key.text(x, 0.746, str(n), ha="center", va="center")
    label(0.065, 0.666, "Earthquake depth (km)", True)
    label(0.065, 0.423, "Stations", True, 14)
    y = 0.348
    for k, name in [
        ("YL", "Ocean-bottom station (YL)"),
        ("Z1", "Island station (Z1)"),
        ("II", "GSN station (II)"),
    ]:
        if k not in networks:
            continue
        key.scatter(0.088, y, s=49, c="white", marker=marker[k], edgecolor="black", linewidth=0.95)
        label(0.153, y, name, size=10.7)
        y -= 0.057
    label(0.065, 0.168, "PS picks per station", True)
    for y, cm, norm, ticks in [
        (0.582, ec, en, [0, 100, 200, 300, 400, 500, 600, 700]),
        (0.083, sc, sn, [0, 500, 1000, 1500, 2000, 2500, 3000]),
    ]:
        cb = fig.colorbar(
            mpl.cm.ScalarMappable(norm=norm, cmap=cm),
            cax=key.inset_axes([0.074, y, 0.845, 0.04]),
            orientation="horizontal",
            ticks=ticks,
            extend="max" if cm == ec else "neither",
        )
        cb.outline.set_linewidth(0.72)
        cb.ax.tick_params(labelsize=9)
    fig.savefig(pdf(8), dpi=460)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "final_catalogue", type=Path, help="Final PS CSV after the last quality-control step"
    )
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    plot_delays()
    plot_histograms()
    plot_maps(args.final_catalogue)


if __name__ == "__main__":
    main()
