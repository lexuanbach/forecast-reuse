# Forecast reuse: reproduction artifact

Code, frozen configurations, model weights and measurements for *When Forecast Reuse Pays: An Empirical Study of Streaming Forecasting Services*. `supplement.pdf` supplies the supporting scientific details. The article and its LaTeX sources are distributed separately.

## Download the complete artifact

The code repository is https://github.com/lexuanbach/forecast-reuse . Download `forecast-reuse-v1.0.0.tar.gz` and its SHA-256 file from [release v1.0.0](https://github.com/lexuanbach/forecast-reuse/releases/tag/v1.0.0), verify the archive digest, then extract it. The release archive includes data, weights and measured results; the Git checkout contains the smaller code and documentation subset. Run the commands below from the extracted directory.

```sh
shasum -a 256 -c forecast-reuse-v1.0.0.tar.gz.sha256
tar -xzf forecast-reuse-v1.0.0.tar.gz
cd forecast-reuse-v1.0.0
```

## Run

The recorded environment is Python 3.12.15 on an Apple M5 Max Mac, macOS 26.5.2, one PyTorch/BLAS thread. Install the pinned packages in `requirements.txt` in a Python environment, then run from this directory:

```sh
python reproduce.py verify
python reproduce.py smoke
python reproduce.py contract --output /tmp/forecast-contract
python reproduce.py reanalyze --output /tmp/forecast-reanalysis
python reproduce.py run --stage transfer --cell ETTh1 24 0 --output /tmp/forecast-new-run
```

Use a new empty output directory each time. `verify` checks packaged input digests. `smoke` executes four streaming policies twice, checks deterministic predictions and finite intervals, and executes the bundled Chronos model offline. `reanalyze` rebuilds numerical summaries and conditional bootstrap intervals from retained records, then exports empirical plots as PNG. It needs no LaTeX installation. `--quick` skips the two expensive temporal-bootstrap calculations. The full reanalysis retains 5,000 draws.

`contract` checks 540 deterministic horizon/stride/tail/rate/cap combinations against an independent scalar and normal-equation oracle, including shared calls, target maturity and unchanged caches on audited reuse.

`run` executes actual model calls with frozen choices. Supported stages are `transfer`, `controls`, `chronos`, `dlinear`, `fairness`, `timing`, `serving` and `openloop`. The first three and `serving` accept `--cell DATASET HORIZON SEED`. Without a cell, a stage runs its complete declared grid. Timing values from a new host or session are new measurements and must not replace the reported measurements. The timing stages run serially. They do not establish energy use or performance on other hardware.

## Result-to-source map

Reanalysis outputs are under `OUTPUT/records/`. File names below refer to that directory. The same measured inputs are supplied under `results/`.

| Main evidence | Inputs | Rebuilt output / calculation |
|---|---|---|
| Historical cell results, 27.3% paid / 35.2% zero-audit saving, 1/8 eligibility-qualified paid successes | `historical_reuse_bounded_eval`, frozen selections and matched controls | `historical_reuse_bounded_stats/{cells,paired,summary,quality_intervals,timing_ranges}.csv` |
| Dominant-cell contribution, omitted-cell sensitivity and paired cost intervals | Historical round CSVs and primary paired statistics | `study/historical/{robustness,cost_uncertainty}.csv`, `summary.json` |
| Historical decision example and query/eligibility plots | `study/diagnostics/finite_example.*`, query counts, frozen block coverage | `study/figures/rewrite-{qualitative,mechanisms}.png` |
| Fresh full-segment quality, cost and uncertainty | `study/transfer` | `study/statistics/transfer_{cells,intervals,absolute,timing}.csv` |
| Paid/frozen/innovation controls, age-aware intervals, Chronos quality | `study/{new_controls,chronos,development,static_correction}` | `study/statistics/*_{cases,absolute,paid_contrasts}.csv` |
| Matched 128-origin cost/quality and comparator correction | `study/{new_timing,static_correction}` | `study/statistics/{matching-window-summary,matching-window-cases,correction-timing-paired,correction-quality-cases}.csv` |
| Aligned 128-origin cells, current vector checks and joint K=1024 success rules | `study/{new_timing,static_correction,serving,serving_quality}` | `study/statistics/linked/{aligned-128-cells,vector-checks,serving-linked-cells}.csv` |
| Vectorization crossover, memory and component costs | `study/serving` | `study/statistics/{serving_summary,serving_pooled_ticks,break-even}.csv`, `study/figures/revision-vectorization.png` |
| Matching serving-window quality, finite learning histories and early/late costs | `study/serving_quality`, `study/serving-maturity.csv`, raw serving ticks | `study/statistics/serving-quality-*.csv`, `serving-early-late.csv` |
| Open-loop response percentiles, deadline attainment and paired run-level uncertainty | `study/openloop`, batch 16 / timeout 1 ms, all six loads | `study/statistics/{openloop_pooled,openloop_capacity,paired-run-latency}.csv`, `study/figures/revision-openloop.png` |
| DLinear horizon/stride and equal-candidate-count sensitivities | `study/{dlinear_reference,fairness}` | `study/statistics/{dlinear_reference_cells,fairness_cells}.csv` |
| Offline fitting/setup accounting | `study/setup.csv` and selected configuration records | Recorded setup measurements, separate from online timing |

For historical learner/interval diagnostics and independent decision-cause counts, run `src/study_replay_diagnostics.py` and `src/study_replay_mechanism.py` with `P02_REVISION_RESULTS` pointing to a writable copy of `results/study`. These reconstruct the omitted forecast arrays through actual model calls.

To recompute the deterministic serving-window quality or terminal learner counters, use `src/study_replay_quality.py` or `src/study_replay_maturity.py` with `P02_REVISION_RESULTS` pointing to a writable copy of `results/study`. Remove that copy's `serving_quality` CSVs first to force quality reexecution, since completed cases are otherwise preserved. These replays do not add timing evidence. Scientific audit events mean paid reference calls used by the algorithm. Their decisions and counts are required experimental data.

## Package scope

Historical modules and directories use the prefix `historical_`. Later experiments use `study_`. These are packaging renames of the original scientific producers. The forecasting, learning and statistical formulas are preserved. Paths, the integrity check, result destinations and plot rendering are adapted for standalone execution. Build-machine paths are removed from environment metadata. Numerical inputs, measured values and versions are preserved. Recorded metadata can contain original source names and digests. `checksums.json` identifies the distributed files and is not a claim that repackaged sources retain their original execution hashes.

The package retains per-origin quality statistics and all reported primary timing rounds. Redundant horizon-wide historical prediction/interval arrays are omitted, while the plotted example keeps its full vectors. The runtime can regenerate predictions. The open-loop records contain the configuration used in the main article, including every tested load and method for that configuration. Unreported grids, superseded studies and editorial files are excluded.

Model checkpoints and data are bundled for offline execution. Training-series normalization, original choices, marked infeasible fallbacks and the post-hoc static-comparator correction are preserved. Original software is MIT licensed. The versioned GitHub release provides the complete artifact; no archival DOI has been issued. See `THIRD_PARTY.md` for upstream sources.

Plots use the Times family. The paper figures use the same Times font stack as the article. Standalone PNG regeneration selects Times New Roman or Times when installed, with a serif fallback on other systems.

Scientific timestamp proofs are in `protocols/study/timestamp-provenance.json` with their RFC3161 responses and public certificate chain. They bind original experiment-document digests, not the later portable metadata. The manifest gives an OpenSSL verification command. Captured command logs are excluded.
