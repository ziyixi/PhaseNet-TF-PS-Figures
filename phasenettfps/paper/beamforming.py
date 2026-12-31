"""Recompute the three FONI slowness maxima used for the beamforming annotations."""

import numpy as np
import pandas as pd
from numba import njit

from phasenettfps.beamforming.core.bf import FreqBF
from phasenettfps.beamforming.utils.io import generate_waveforms, read_time_info

from . import MANUAL_TRACES
from .prepare import posterior_means


@njit
def grid(bf, t, a, v):
    powers = np.zeros((len(t), len(a), len(v)))
    for k, h in enumerate(t):
        for j, u in enumerate(a):
            for i, w in enumerate(v):
                powers[k, j, i] = bf.get_power_s(h, u, w)
    return powers


def peak(sample, phase):
    arrivals, xyz = read_time_info(sample, phase_key=phase)
    waveforms = generate_waveforms(arrivals)
    coord = np.array([xyz[k] for k in waveforms])
    waves = np.array([w.data for w in waveforms.values()])
    model = FreqBF(waves, coord)
    ta = np.arange(-90, 90, 2)
    az = np.arange(0, 360, 2)
    v = np.arange(5.5, 11.5, 0.1)
    power = grid(model, ta, az, v)
    k, j, i = np.unravel_index(power.argmax(), power.shape)
    opt = [round(float(v[i]), 1), int(az[j]), int(ta[k])]
    return opt, float(power[k, j, i])


def foni_peaks():
    arrivals = pd.read_csv(MANUAL_TRACES / "arrival_info.csv", index_col=0)
    for field in ("PTIME", "PSTIME", "ORIGIN_TIME"):
        arrivals[field] = pd.to_datetime(arrivals[field], format="mixed")
    means = posterior_means(MANUAL_TRACES, 5)
    # This illustration uses the stricter manual example criteria.
    keep = {j for j, z in means.items() if np.mean(z) >= 0.95 and np.ptp(z) <= 0.1}
    whole = arrivals[
        (arrivals.STATION == "FONI")
        & (abs(arrivals.ELAT + 17.94) < 0.6)
        & (abs(arrivals.ELON - 182.04) < 0.6)
        & (abs(arrivals.EDEP - 561.31) < 60)
    ]
    sub = whole[whole.INDEX.isin(keep)]
    if (len(whole), len(sub)) != (63, 40):
        raise ValueError("The picks do not match the archived FONI example")
    return [peak(sub, "PS"), peak(whole, "PS"), peak(whole, "P")]
