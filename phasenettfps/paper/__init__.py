"""Figures for the Tonga PS manuscript."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "phasenettfps" / "data"
CATALOGUES = DATA / "mcmc202601"
MANUAL_TRACES = DATA / "mcmc" / "mcmcbf_manual_filtered__v_takeoff_1_3_15_45"
CACHE = DATA / "paper"
ARCHIVED = ROOT / "fig" / "thesis_use" / "compress"
OUTPUT = ROOT / "fig" / "paper"

# Use the same basenames as the manuscript.
FIGURES = {
    1: "tonga_ray_paths_and_array.pdf",
    2: "manual_reference_predictions.pdf",
    3: "arrival_delays_by_iteration.pdf",
    4: "mcmc_trustworthiness_distributions.pdf",
    5: "foni_beamforming_profiles.pdf",
    6: "semi_supervised_picking_workflow.pdf",
    7: "continuous_waveform_predictions.pdf",
    8: "ps_catalogue_maps.pdf",
}


def pdf(number):
    return OUTPUT / FIGURES[number]


def archived_pdf(number):
    return next(ARCHIVED.glob(f"fig{number}_*.pdf"))
