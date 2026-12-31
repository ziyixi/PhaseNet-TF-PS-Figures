# PhaseNet-TF-PS-Figures

Plotting code for the Tonga PS manuscript. The current figures are built by
`phasenettfps.paper`. The original `run.py` commands and archived figures are
still available for earlier analyses.

## Current manuscript

Run from the repository root with GMT and Poppler's `pdftoppm` on the path.
Install the Python dependencies with Poetry, then run the commands in the
project environment.

```sh
poetry install
poetry run python -m phasenettfps.paper.prepare /path/to/MCMC
poetry run python -m phasenettfps.paper.panels
poetry run python -m phasenettfps.paper.catalogues /path/to/final_retained_PS.csv
poetry run python -m phasenettfps.paper.workflow "$RETAINED" "$REVIEWED"
```

Set `RETAINED` and `REVIEWED` to the two counts from the QC3 classification.
The last command uses the other panels to draw the workflow.
[Figures 1–8](fig/paper/) use the PDF filenames referenced in the manuscript.
The [editable Figure 6](fig/paper/semi_supervised_picking_workflow.drawio)
opens in diagrams.net. The SVG export and derived data in
`phasenettfps/data/paper/` stay local.

## Inputs

A fresh clone requires the separate research data to reproduce all panels.

- **Figures 1, 2 and 7** use the archived vector artwork and waveform panels in
  `fig/thesis_use/compress/`. These steps preserve the original model outputs.
- **Figures 3 and 4** use the three rounds of PS candidates in
  `MCMC/notebook/data/`, each round's `bf_result/arrival_info.csv` and the
  posterior traces and row maps in `iter1/mcmc_result_delta/`,
  `iter2/mcmc_result/` and `iter3/mcmc_result/`.
- **Figure 5** uses the FONI example in the archived PDF. The script recomputes
  the peak positions from the manual picks and the five trace partitions in
  `phasenettfps/data/mcmc/mcmcbf_manual_filtered__v_takeoff_1_3_15_45/`.
  The same manual traces supply the reference histogram in Figure 4.
- **Figures 3, 6 and 8** use `TongaML_final_catalog_picks.csv` and the three
  `TongaML_final_catalog_picks_with_pstime_iter*.csv` files in
  `phasenettfps/data/mcmc202601/`. Figure 8 also uses the final PS catalogue
  after QC3. GMT supplies the regional 2 arc-minute relief grid on first use.
- **Figure 6** reuses the waveform excerpt embedded in the archived workflow
  and reads the new panels from `fig/paper/`.
