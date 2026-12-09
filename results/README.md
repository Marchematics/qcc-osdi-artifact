# Measurements

`measurements.json` contains the complete primary quality grids and online aggregate comparisons. Each continuation is a separate execution. `serial_*.json` preserves the complementary fixed-width cohorts and their stored paired intervals. QA inputs are capped at 32K on 3B and 16K on 7B; the serial 7B cohort uses 4K. All use official task output limits, natural EOS, and no input padding.

Compare the stored means with:

```bash
python analysis/frontier.py results/measurements.json
```

The command finds the minimum measured cache meeting 99% of Full's equally weighted task mean and the joint quality–memory–execution-time frontier of the recorded per-question means. It compares stored aggregate points without loading a model, fitting a curve, or computing new intervals.

`ranking_studies.json` preserves the complementary ranking controls. `aligned_1b` contains the eight-token, 512-slot, four-verification candidate comparison (`replay_kl_k4_vs_residual_skip0_k4`). `mixed_3b` contains all five rectangular-batch traces, aggregate costs and the paired `replay_sel_1536_vs_residual_sel_1536_score` interval. `selector_1b` is the separate random/attention/residual selector comparison. These are distinct from the primary grids.
