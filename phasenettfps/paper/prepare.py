"""Prepare the arrivals and posterior scores for the PS delay and histogram plots."""

import argparse
import json
import pickletools
from collections import defaultdict
from io import BytesIO
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from . import CACHE, CATALOGUES, DATA, MANUAL_TRACES

PAIR = ["EVENT_ID", "STATION"]


def times(values):
    return pd.to_datetime(values, format="mixed", utc=True).dt.tz_localize(None)


def arrival_indices(path):
    # The archived maps are plain integer dictionaries. Decode only this format.
    numbers = []
    for op, value, _ in pickletools.genops(path.read_bytes()):
        if op.name in ("BININT1", "BININT2", "BININT"):
            numbers.append(value)
        elif op.name not in (
            "PROTO",
            "FRAME",
            "EMPTY_DICT",
            "MEMOIZE",
            "MARK",
            "SETITEMS",
            "SETITEM",
            "STOP",
            "BINPUT",
            "LONG_BINPUT",
        ):
            raise ValueError(f"Unexpected index map in {path}")
    if numbers[::2] != list(range(len(numbers) // 2)):
        raise ValueError(f"Non-consecutive indices in {path}")
    return numbers[1::2]


def posterior_means(folder, parts):
    """Group the per-part posterior means by the original beamforming row."""
    grouped = defaultdict(list)
    for part in range(parts):
        ids = arrival_indices(folder / f"idx2trueidx_{part}.pkl")
        # Read each trace sequentially to avoid many small HDF5 reads on network storage.
        path = folder / f"trace_{part}.nc"
        with BytesIO(path.read_bytes()) as raw, h5py.File(raw, "r") as trace:
            # R axes are chain, draw and arrival. The label notebooks round
            # each mean to two decimals before combining overlapping subsets.
            means = trace["posterior/R"][...].mean(axis=(0, 1)).round(2)
        if len(ids) != len(means):
            raise ValueError(f"Trace and index lengths differ in part {part}")
        for index, score in zip(ids, means):
            grouped[index].append(float(score))
    return grouped


def scores(folder, parts):
    return pd.Series(
        {idx: sum(values) / len(values) for idx, values in posterior_means(folder, parts).items()}
    )


def prepare_iteration(archive, number, word, base, stations):
    predictions = archive / "notebook" / "data" / f"{word}_round_phasenettf_predictions.csv"
    picks = pd.read_csv(predictions, usecols=["phase", "sta", "time"])
    picks = picks.loc[picks.phase == "PS", ["sta", "time"]].copy()
    picks["time"] = times(picks.time)
    associated = pd.merge_asof(
        picks.sort_values("time"),
        base,
        by="sta",
        left_on="time",
        right_on="pt",
        tolerance=pd.Timedelta(seconds=30),
        direction="backward",
    ).dropna(subset=["pt"])
    associated["EVENT_ID"] = associated.EVENT_ID.astype("int64")
    folder = archive / f"iter{number}"
    beam = pd.read_csv(folder / "bf_result" / "arrival_info.csv")
    beam["time"] = times(beam.PSTIME)
    beam["sta"] = beam.STATION
    flow = associated.merge(
        beam[["EVENT_ID", "sta", "time", "INDEX"]],
        on=["EVENT_ID", "sta", "time"],
        how="left",
        validate="1:1",
    )
    if flow.INDEX.count() != len(beam) or not beam.INDEX.is_unique:
        raise ValueError(f"Cannot match beamforming indices for iteration {number}")

    score = scores(folder / ("mcmc_result_delta" if number == 1 else "mcmc_result"), 40)
    flow["score"] = flow.INDEX.map(score)
    if flow.score.count() != len(score):
        raise ValueError(f"Unmatched posterior scores for iteration {number}")
    # The label builder overwrites earlier candidates for the same pair.
    # Only the actual saved picks supply the plotted PS times.
    selected = beam[beam.INDEX.map(score) >= 0.5].drop_duplicates(PAIR, keep="last")
    saved = pd.read_csv(
        CATALOGUES / f"TongaML_final_catalog_picks_with_pstime_iter{number}.csv",
        usecols=PAIR + ["PTIME", "PSTIME"],
    ).dropna(subset=["PSTIME"])
    matched = saved.merge(
        selected[PAIR + ["INDEX", "PTIME", "PSTIME"]],
        on=PAIR,
        validate="1:1",
        suffixes=("", "_raw"),
    )
    delay = (times(matched.PSTIME) - times(matched.PTIME)).dt.total_seconds()
    raw_delay = (times(matched.PSTIME_raw) - times(matched.PTIME_raw)).dt.total_seconds()
    if len(matched) != len(saved) or not np.allclose(delay * 40, (raw_delay * 40).astype(int)):
        raise ValueError(f"Saved PS labels differ from candidate delays for iteration {number}")

    flow["class"] = np.select(
        [flow.INDEX.isna(), flow.score.isna(), flow.score < 0.5],
        ["before", "no_score", "low"],
        default="merged",
    )
    flow["delay"] = (flow.time - flow.pt).dt.total_seconds()
    flow["sp"] = (flow.st - flow.pt).dt.total_seconds()
    retained = flow.INDEX.isin(matched.INDEX)
    flow.loc[retained, "class"] = "saved"
    flow.loc[retained, "delay"] = flow.loc[retained, "INDEX"].map(
        pd.Series(delay.to_numpy(), index=matched.INDEX)
    )
    for field, coord in [("SLON", "longitude"), ("SLAT", "latitude")]:
        flow[field] = flow[field].fillna(flow.sta.map({k: v[coord] for k, v in stations.items()}))
    if flow[["SLON", "SLAT", "delay"]].isna().any().any():
        raise ValueError("Missing station coordinates or delays")
    columns = [
        "EVENT_ID",
        "sta",
        "ELON",
        "ELAT",
        "EDEP",
        "SLON",
        "SLAT",
        "sp",
        "delay",
        "class",
        "score",
    ]
    flow[columns].to_csv(CACHE / f"flow{number}.csv", index=False)
    np.save(CACHE / f"scores{number}.npy", score.to_numpy())
    print(f"Iteration {number} counts", flow["class"].value_counts().to_dict(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive", type=Path, help="Directory containing notebook/ and iter1/ to iter3/"
    )
    args = parser.parse_args()
    CACHE.mkdir(exist_ok=True)
    stations = {
        k.split(".")[1]: v
        for k, v in json.loads((DATA / "stations/stations.json").read_text()).items()
    }
    src = pd.read_csv(CATALOGUES / "TongaML_final_catalog_picks.csv")
    base = src[["EVENT_ID", "ELON", "ELAT", "EDEP", "SLON", "SLAT"]].copy()
    base["pt"] = times(src.PTIME)
    base["st"] = times(src.STIME)
    base["sta"] = src.STATION
    base.sort_values("pt", inplace=True)
    np.save(CACHE / "scores0.npy", scores(MANUAL_TRACES, 5).to_numpy())
    for i, word in enumerate(("first", "second", "third"), 1):
        prepare_iteration(args.archive, i, word, base, stations)


if __name__ == "__main__":
    main()
