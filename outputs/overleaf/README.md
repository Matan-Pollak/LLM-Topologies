# Overleaf package

Every simulated figure and table of the paper, computed from the transport matrices by `run_all.py`. Fat-tree: per 512-GPU partition (called a block in the code), 8 rails of 64 GPUs and 1 spine; one super-spine.

## How to use

1. Copy `figures/`, `Plots/`, `png/` and `tables/` into the Overleaf project root. Every `.tex` reads its data from `Plots/<name>.csv`.
2. Preamble (once):
```latex
\usepackage{pgfplots}
\pgfplotsset{compat=1.18}
\usepgfplotslibrary{fillbetween}
\definecolor{mplblue}{HTML}{1F77B4}\definecolor{mplorange}{HTML}{FF7F0E}\definecolor{mplgreen}{HTML}{2CA02C}
\definecolor{mplred}{HTML}{D62728}\definecolor{mplpurple}{HTML}{9467BD}
```
3. Figures: `\input{figures/<name>.tex}` inside your own `figure` environment (each file is a bare `tikzpicture`). Heatmaps are PNG only: `\includegraphics[width=...]{png/<name>.png}`. Tables: `\input{tables/<name>.tex}` inside a `table` environment.
4. `data/` holds the numbers behind PNG-only figures and the numbers quoted in the text; it is not needed by LaTeX.

## Figure map

| Paper | Content | File |
|---|---|---|
| Table 1 | link counts and configurations | `tables/table1.tex` |
| Table 1 | values | `data/table1.csv` |
| Fig. 4 | hop-distance heatmap, 128 GPUs (fat_tree) | `png/fig04_fat_tree_heatmap.png` |
| Fig. 4 | heatmap values (fat_tree) | `data/fig04_fat_tree_heatmap.csv` |
| Fig. 4 | hop-distance heatmap, 128 GPUs (dragonflyplus) | `png/fig04_dragonflyplus_heatmap.png` |
| Fig. 4 | heatmap values (dragonflyplus) | `data/fig04_dragonflyplus_heatmap.csv` |
| Fig. 4 | hop-distance heatmap, 128 GPUs (hyperx) | `png/fig04_hyperx_heatmap.png` |
| Fig. 4 | heatmap values (hyperx) | `data/fig04_hyperx_heatmap.csv` |
| Fig. 5 | hop-count distribution, 128 GPUs | `figures/fig05_hop_distribution.tex` |
| Fig. 7 | effective hop counts, 1024 GPUs | `figures/fig07_hops.tex` |
| Fig. 7 | same, share by bytes | `data/fig07_hops_by_bytes.csv` |
| Fig. 8 | edge-load CDF, network links + one link per HBI, mean of the 55 per-workload CDFs, P95-P100 inset | `figures/fig08hbi_one_link_per_hbi.tex` |
| Fig. 9 | per-pair delay percentiles (seconds) | `figures/fig09_delay_percentiles.tex` |
| Fig. 8 | numbers quoted in the text | `data/fig08hbi_numbers.csv` |
| Fig. 9 | numbers quoted in the text | `data/fig09_numbers.csv` |
| Fig. 11 | worst-case hop increase, Fat-tree, 128 GPUs, strict no relay (black: disconnected) | `png/fig11_fat_tree_strict_delta.png` |
| Fig. 11 | matrix | `data/fig11_fat_tree_strict_delta.csv` |
| Fig. 12(a) | worst-case hop increase, Fat-tree, total PXN (any GPU may relay) | `png/fig12_fat_tree_total_pxn.png` |
| Fig. 12(a) | matrix | `data/fig12_fat_tree_total_pxn.csv` |
| Fig. 12(b) | worst-case hop increase, dragonfly_plus, noit | `png/fig12_dragonfly_plus_noit.png` |
| Fig. 12(b) | matrix, dragonfly_plus, noit | `data/fig12_dragonfly_plus_noit.csv` |
| Fig. 12(c) | worst-case hop increase, hyperx, noit | `png/fig12_hyperx_noit.png` |
| Fig. 12(c) | matrix, hyperx, noit | `data/fig12_hyperx_noit.csv` |
| Fig. 13(a) | avg change in hops, 128 GPUs, Fat-tree total PXN, Dragonfly+ / HyperX noit | `figures/fig13a_paper.tex` |
| Fig. 13(a) | incl. the 0 bar | `data/fig13a_paper_with_zero.csv` |
| Fig. 13(b) | avg change in hops, 1024 GPUs, Fat-tree total PXN, Dragonfly+ / HyperX noit | `figures/fig13b_paper.tex` |
| Fig. 13(b) | incl. the 0 bar | `data/fig13b_paper_with_zero.csv` |
| Table 2 | traffic share of worst-case hop increase, Fat-tree total PXN, Dragonfly+ / HyperX noit | `tables/table2_paper.tex` |
| Table 2 | values | `data/table2_paper.csv` |
| Section 6 | numbers quoted in the text, and the checks of s05d | `data/sec6_paper_numbers.csv` |
| Section 6, other relay rules | as Fig. 11: worst-case hop count (not its increase), Fat-tree, strict no relay | `png/fig11_fat_tree_maxfail_norelay.png` |
| Section 6, other relay rules | matrix | `data/fig11_fat_tree_maxfail_norelay.csv` |
| Section 6, other relay rules | as Fig. 12: worst-case hop increase, fat_tree, no GPU relay (noit) | `png/fig12_fat_tree_noit.png` |
| Section 6, other relay rules | matrix, fat_tree, no GPU relay (noit) | `data/fig12_fat_tree_noit.csv` |
| Section 6, other relay rules | as Fig. 13(a): avg change in hops, 128 GPUs, no GPU relay (noit) | `figures/fig13a_noit.tex` |
| Section 6, other relay rules | incl. the 0 bar | `data/fig13a_noit_with_zero.csv` |
| Section 6, other relay rules | as Fig. 13(b): avg change in hops, 1024 GPUs, no GPU relay (noit) | `figures/fig13b_noit.tex` |
| Section 6, other relay rules | incl. the 0 bar | `data/fig13b_noit_with_zero.csv` |
| Section 6, other relay rules | as Table 2: traffic share of worst-case hop increase, no GPU relay (noit) | `tables/table2_noit.tex` |
| Section 6, other relay rules | values, no GPU relay (noit) | `data/table2_noit.csv` |
| Section 6, other relay rules | as Fig. 12: worst-case hop increase, fat_tree, PXN + noit fallback | `png/fig12_fat_tree_pxn_noit.png` |
| Section 6, other relay rules | matrix, fat_tree, PXN + noit fallback | `data/fig12_fat_tree_pxn_noit.csv` |
| Section 6, other relay rules | as Fig. 12: worst-case hop increase, dragonfly_plus, PXN + noit fallback | `png/fig12_dragonfly_plus_pxn_noit.png` |
| Section 6, other relay rules | matrix, dragonfly_plus, PXN + noit fallback | `data/fig12_dragonfly_plus_pxn_noit.csv` |
| Section 6, other relay rules | as Fig. 12: worst-case hop increase, hyperx, PXN + noit fallback | `png/fig12_hyperx_pxn_noit.png` |
| Section 6, other relay rules | matrix, hyperx, PXN + noit fallback | `data/fig12_hyperx_pxn_noit.csv` |
| Section 6, other relay rules | as Fig. 13(a): avg change in hops, 128 GPUs, PXN + noit fallback | `figures/fig13a_pxn_noit.tex` |
| Section 6, other relay rules | incl. the 0 bar | `data/fig13a_pxn_noit_with_zero.csv` |
| Section 6, other relay rules | as Fig. 13(b): avg change in hops, 1024 GPUs, PXN + noit fallback | `figures/fig13b_pxn_noit.tex` |
| Section 6, other relay rules | incl. the 0 bar | `data/fig13b_pxn_noit_with_zero.csv` |
| Section 6, other relay rules | as Table 2: traffic share of worst-case hop increase, PXN + noit fallback | `tables/table2_pxn_noit.tex` |
| Section 6, other relay rules | values, PXN + noit fallback | `data/table2_pxn_noit.csv` |
| Section 6, other relay rules | as Fig. 12: worst-case hop increase, fat_tree, PXN, sender side | `png/fig12_fat_tree_pxn.png` |
| Section 6, other relay rules | matrix, fat_tree, PXN, sender side | `data/fig12_fat_tree_pxn.csv` |
| Section 6, other relay rules | as Fig. 12: worst-case hop increase, dragonfly_plus, PXN, sender side | `png/fig12_dragonfly_plus_pxn.png` |
| Section 6, other relay rules | matrix, dragonfly_plus, PXN, sender side | `data/fig12_dragonfly_plus_pxn.csv` |
| Section 6, other relay rules | as Fig. 12: worst-case hop increase, hyperx, PXN, sender side | `png/fig12_hyperx_pxn.png` |
| Section 6, other relay rules | matrix, hyperx, PXN, sender side | `data/fig12_hyperx_pxn.csv` |
| Section 6, other relay rules | as Fig. 13(a): avg change in hops, 128 GPUs, PXN, sender side | `figures/fig13a_pxn.tex` |
| Section 6, other relay rules | incl. the 0 bar | `data/fig13a_pxn_with_zero.csv` |
| Section 6, other relay rules | as Fig. 13(b): avg change in hops, 1024 GPUs, PXN, sender side | `figures/fig13b_pxn.tex` |
| Section 6, other relay rules | incl. the 0 bar | `data/fig13b_pxn_with_zero.csv` |
| Section 6, other relay rules | as Table 2: traffic share of worst-case hop increase, PXN, sender side | `tables/table2_pxn.tex` |
| Section 6, other relay rules | values, PXN, sender side | `data/table2_pxn.csv` |
| Section 6, other relay rules | numbers per relay rule | `data/sec6_numbers.csv` |
| Fig. 14 | Appendix A, Fat-tree, single job, per-pair delay percentiles | `figures/Fat_Tree_single_delay.tex` |
| Fig. 15 | Appendix A, Fat-tree, single job, edge-load CDF | `figures/Fat_Tree_single_cdf.tex` |
| Fig. 16 | Appendix A, Dragonfly+, single job, per-pair delay percentiles | `figures/Dragonflyplus_single_delay.tex` |
| Fig. 17 | Appendix A, Dragonfly+, single job, edge-load CDF | `figures/Dragonflyplus_single_cdf.tex` |
| Fig. 18 | Appendix A, HyperX, single job, per-pair delay percentiles | `figures/HyperX_single_delay.tex` |
| Fig. 19 | Appendix A, HyperX, single job, edge-load CDF | `figures/HyperX_single_cdf.tex` |
| Fig. 20 | Appendix A, Fat-tree, concurrent job, per-pair delay percentiles | `figures/Fat_Tree_concurrent_delay.tex` |
| Fig. 21 | Appendix A, Fat-tree, concurrent job, edge-load CDF | `figures/Fat_Tree_concurrent_cdf.tex` |
| Fig. 22 | Appendix A, Dragonfly+, concurrent job, per-pair delay percentiles | `figures/Dragonflyplus_concurrent_delay.tex` |
| Fig. 23 | Appendix A, Dragonfly+, concurrent job, edge-load CDF | `figures/Dragonflyplus_concurrent_cdf.tex` |
| Fig. 24 | Appendix A, HyperX, concurrent job, per-pair delay percentiles | `figures/HyperX_concurrent_delay.tex` |
| Fig. 25 | Appendix A, HyperX, concurrent job, edge-load CDF | `figures/HyperX_concurrent_cdf.tex` |
| Fig. 26 | Appendix A, P99 delay bars, single job | `figures/tail_latency_bars_single.tex` |
| Fig. 27 | Appendix A, P99 delay bars, concurrent job | `figures/tail_latency_bars_concurrent.tex` |
| Figs. 14-27 | the table every Appendix A figure is drawn from | `data/seed_averaged_full.csv` |
| Fig. 28 | Appendix B, network cost vs n, ports as used (band: transceiver/port price ratio) | `figures/fig_cost_vs_n.tex` |
| Fig. 29 | Appendix B, network cost, ports as used vs rounded to a standard radix | `figures/fig_cost_port_charging.tex` |
| Fig. 30 | Appendix B, static network power vs n | `figures/fig_static_power_vs_n.tex` |
| Fig. 31 | Appendix B, traffic energy per workload | `figures/fig_traffic_energy.tex` |
| Fig. 32 | Appendix B, mean static + traffic energy | `figures/fig_energy_static_vs_traffic.tex` |
| Fig. 33 | Appendix B, mean static + traffic energy by TP size | `figures/fig_energy_static_vs_traffic_by_tp.tex` |
| Fig. 34 | Appendix B, mean static + traffic energy, two energy-per-bit values | `figures/fig_energy_per_bit_cases.tex` |
| Fig. 35 | Appendix B, per-workload static vs traffic energy | `figures/fig_energy_scatter.tex` |
| Table 3 | Appendix B, network cost per n (USD) | `tables/table_cost_rows.tex` |
| Table 4 | Appendix B, static network power per n (kW) | `tables/table_static_power_rows.tex` |
| Table 5 | Appendix B, mean energy per workload at 1024 GPUs | `tables/table_energy_summary.tex` |
| Table 5 | energy summary | `data/energy_summary_by_topology.csv` |

Rows marked *Section 6, other relay rules* are supplementary: the Section 6 analysis under each single relay rule. Every `figures/*.tex` has a PNG twin with the same stem in `png/`, and its CSVs in `Plots/`.

## Section 6: relay rules

The paper uses **total PXN for the Fat-tree** and **noit for Dragonfly+ and HyperX** (Figs. 12(a)–(c), 13, Table 2); Fig. 11 uses strict no-relay.

- **total PXN** (the Fat-tree rule): any GPU may relay, as often as needed; every pair takes its shortest path in the full graph. For Dragonfly+ and HyperX it gives the same worst case as noit (checked by s05d).
- **noit** (the Dragonfly+ and HyperX rule): no GPU may relay traffic, except that a GPU whose own rail/ToR link failed is reached through its HBI peers, in both directions.
- **pxn_noit** (supplementary): noit plus sender-side PXN — any path may start with one HBI hop to a peer of the sender.
- **pxn** (supplementary): pure sender-side PXN — strict no-relay plus that one sender-side HBI hop; a GPU whose own uplink failed can send but cannot be reached from outside its HBI (counted as unreachable).
- **strict** (Fig. 11): no GPU relays at all.

The same rule is applied with and without the failure, so every change is measured against the rule's own baseline. One failed HBI link fails the whole 8-GPU mesh (the Section 6 code's shared-fate rule). In Fig. 13, y is the percentage of ordered GPU pairs and pairs disconnected by the failure have their own `unreach.` bar.

## Numbers quoted in the text

Source files are in `data/` (or `../work/`).

| Where | Value | Source |
|---|---|---|
| §4.1 Fat-tree formula | per 512-GPU partition: k=8 rails, s=1 spine, u=1 super-spine → links = n + 9p | `tables/table1.tex` |
| Table 1, Fat-tree row | 73 / 137 / 265 / 521 / 1042 / 2084 / 4168; p = 512-GPU partitions, r = HBIs per partition | `tables/table1.tex` |
| §5.1 Fat-tree size at 1024 GPUs | 19 switches (16 rails, 2 spines, 1 super-spine), 1042 links | `data/table1.csv` |
| Fig. 5 / §3.2 Fat-tree | 5.51 / 11.81 / 82.68 % of pairs i ≠ j at 1 / 2 / 4 hops | `Plots/fig05_hop_distribution.csv` |
| §5.2 (Fig. 7) Fat-tree | 53.9 % at 2, 2.4 % at 4, 16.9 % at 6 hops | `Plots/fig07_hops.csv` |
| §5.2 (Fig. 7) Dragonfly+ / HyperX | DF+ 58.4 % at 5, 14.7 % at 4; HyperX 73.2 % at 3 | `Plots/fig07_hops.csv` |
| §5.5(i) Fat-tree path length | up to 6 hops | `Plots/fig07_hops.csv` |
| §5.4 P97 delays | HyperX 32.126 s, Dragonfly+ 42.124 s (31 % higher), Fat-tree 79.715 s (148 % higher) | `data/fig09_numbers.csv` |
| §5.3 (Fig. 8) Fat-tree tail | P95 1.38e+12 / 4.34e+11 / 3.28e+11 (3.18x, 4.21x); P99 8.6e+12 / 4.4e+12 / 2.38e+12 (1.96x, 3.61x); max 2.88958e+14 / 3.16039e+13 / 3.16039e+13 B; Fat-tree strictly heaviest at P0.05-P99.90; P100.00-P100.00 | `data/fig08hbi_numbers.csv` |
| §5.3 (Fig. 8) HyperX vs Dragonfly+ | largest gap +6.67 pp at 3.22e+09 B; within 1 pp for every load above 1.38e+12 B (HyperX CDF 97.5%) | `data/fig08hbi_numbers.csv` |
| §5.5 (Fig. 8) share of percentiles | HyperX higher / Dragonfly+ higher / equal: 13.5 / 37.5 / 49.0 % (48.0 % both idle) | `data/fig08hbi_numbers.csv` |
| §6.4 ranges (Fat-tree total PXN, Dragonfly+ / HyperX noit) | 98.77–99.95 % no change; 0–1.16 % +1 (non-zero entries: 0.0546–1.16 %); Fat-tree −1: 0–0 %; Fat-tree +2: 0.0105–0.154 %; Fat-tree +3: 0.000585–0.036 %; unreachable up to 0.0856 % | `data/fig13a_paper_with_zero.csv, data/fig13b_paper_with_zero.csv` |
| §6.4 ranges (noit, supplementary) | 97.65–99.95 % no change; 0–1.16 % +1 (non-zero entries: 0.0546–1.16 %); Fat-tree −1: 0.0737–1.08 %; Fat-tree +2: 0–0 %; Fat-tree +3: 0.0111–0.19 %; unreachable up to 1.08 % | `data/fig13a_noit_with_zero.csv, data/fig13b_noit_with_zero.csv` |
| §6.4 ranges (pxn_noit, supplementary) | 98.73–99.95 % no change; 0.0546–1.16 % +1 (non-zero entries: 0.0546–1.16 %); Fat-tree −1: 0–0 %; Fat-tree +2: 0.00526–0.0772 %; Fat-tree +3: 0.00585–0.113 %; unreachable up to 0.128 % | `data/fig13a_pxn_noit_with_zero.csv, data/fig13b_pxn_noit_with_zero.csv` |
| §6.4 ranges (pxn, supplementary) | 98.19–99.95 % no change; 0.0274–1.08 % +1 (non-zero entries: 0.0274–1.08 %); Fat-tree −1: 0–0 %; Fat-tree +2: 0–0 %; Fat-tree +3: 0.00585–0.113 %; unreachable up to 0.618 % | `data/fig13a_pxn_with_zero.csv, data/fig13b_pxn_with_zero.csv` |
| Table 2, Fat-tree column (total PXN) | (0, 0.301, 0.698); (0, 0.3, 0.699); (0, 0.449, 0.55); (0, 0.488, 0.511) | `tables/table2_paper.tex` |
| A.1 Fat-tree at 1024 GPUs | 2 partitions of 512 GPUs; the same instance as Section 5 | `data/table1.csv` |

## Appendix B: cost, static power, energy

| Topology | static power (kW) | completion time (s) | static energy (MJ) | traffic energy (MJ) | total (MJ) |
|---|---|---|---|---|---|
| Fat-tree | 37.8 | 79.7 | 3.02 | 0.29 | 3.30 |
| Dragonfly+ | 171.6 | 42.1 | 7.23 | 0.30 | 7.53 |
| HyperX | 125.7 | 32.1 | 3.50 | 0.22 | 3.72 |

Means over the 55 workloads at 1024 GPUs. Cost and static power vs n: `tables/table_cost_rows.tex`, `tables/table_static_power_rows.tex`. The energy-per-bit value 1.35e-10 J/bit is derived from the port/transceiver wattages (topologies_for_llm/power_cost_energy/params.json). The completion time is the largest per-pair delay of the power/cost/energy ECMP router, averaged over the equal-cost paths; Fig. 9 takes one shortest path per pair (same capacity rule).

## Compile check

34/34 figure files compile with pdflatex (pdfTeX 3.141592653-2.6-1.40.25 (TeX Live 2023/Debian)) inside a standalone wrapper with the preamble above.

