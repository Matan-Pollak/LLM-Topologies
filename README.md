# LLM-Topologies: every simulated result of the paper

This repository holds the code, the input matrices and the outputs behind every simulated figure and table of the
paper: Table 1, Figs. 4, 5, 7, 8, 9, Section 6 (Figs. 11–13, Table 2), Appendix A (Figs. 14–27) and Appendix B
(Figs. 28–35, Tables 3–5). It also holds Section 6 under each single relay rule as supplementary material (marked
*Section 6, other relay rules* in `outputs/overleaf/MANIFEST.csv`). Figs. 1–3, 6 and 10 are a SimAI example matrix
and drawings, not simulated here. The repository runs on its own: `python -B run_all.py` rebuilds everything under
`outputs/` from the inputs in this folder.

## Fat-tree

Per 512-GPU partition (called a block in the code; one partition when n ≤ 512): 8 rails, where rail j connects GPU j
of each of the partition's HBIs (64 GPUs per rail at full size), and one spine linked once to each of the 8 rails. One
super-spine is linked to every partition's spine. With p = ⌈n/512⌉ partitions there are 9p + 1 switches and n + 9p
network links (HBIs not counted). At 1024 GPUs: 2 partitions, 16 rails, 2 spines and 1 super-spine, so 19 switches
and 1,042 links. With a single partition (n ≤ 512) the super-spine connects to one spine only; it is never on a
shortest path and is counted in Table 1 and in Appendix B's cost and power.

Between two GPUs when no GPU relays traffic (Sections 3–5 and Appendix A): same HBI, 1 hop; same partition and same
GPU index, 2 hops (via the rail); same partition and different index, 4 hops (via the partition's spine); different
partitions, 6 hops (via the super-spine). Section 6 also uses relay rules (see "Section 6"). The three code bases
build the same graph at every size (`outputs/work/instance_check.csv`).

## Running

```bash
python -B run_all.py
```

```bash
python -B run_all.py --audit
```

```bash
python -B run_all.py --from <step>
```

```bash
python -B run_all.py --skip-compile
```

The first command runs everything (default `--procs 10`); `--audit` also proves that no file outside this repo is
read; `--from` resumes at a step (names are printed as it runs); `--skip-compile` leaves out the pdflatex check
(step s10). Requirements: Python 3.11 with the packages in `requirements.txt`; step s10 also needs pdflatex with
pgfplots (TeX Live or MiKTeX). The PNGs assume matplotlib's default settings (no custom `matplotlibrc`, no
`MATPLOTLIBRC`). Every step writes a log to `outputs/work/logs/`.

## Layout

```
run_all.py                     runs every step in order
pipeline/
  paperlib/                    paths.py (layout, import wiring), instances.py (the Fat-tree in all code bases), pgf.py
  steps/                       s00 … s10, one script per figure group (table below)
  audit/sitecustomize.py       the file-access audit used by run_all.py --audit
outputs/
  overleaf/                    copy into Overleaf: figures/ (TikZ), Plots/ (their CSVs), png/, tables/, data/,
                               MANIFEST.csv (paper figure/table -> files), README.md (how to paste, the numbers
                               quoted in the text)
  work/                        every intermediate result, the checks, logs
  cache/                       Section 6 and Appendix A aggregates
tools/compare_trees.py         compares two output trees (bytes, CSV values, PNG pixels, NPZ arrays)
simai/final_output/            input transport matrices (from SimAI; see "Inputs")
topologies_for_llm/            model code: graph_overloading/ (builders, ECMP routing, delay model, placement study),
                               power_cost_energy/ (cost, static power, energy), Topologies Runtime.py, stored outputs
abstract_topology_analysis/    Section 6 model code and its four 128-GPU transport matrices
numerical_outputs/             Fig. 8 CDF helpers, Appendix A TikZ exporter, workload list, reference results
```

The pipeline imports the model code and never writes into it; every output goes under `outputs/`.

## Steps

| Step | Paper | What it computes |
|---|---|---|
| `s00_instance_check.py` | – | the three code bases build the same Fat-tree, n = 64 … 4096 |
| `s01_table1.py` | Table 1 | link counts and configurations, n = 64 … 4096 |
| `s02_fig04_05.py` | Figs. 4, 5 | hop-distance heatmaps and hop-count distribution, 128 GPUs |
| `s03_fig07.py` | Fig. 7 | effective hop counts of communicating pairs, 1024 GPUs, 55 workloads |
| `s04a_fig08_09_run.py` | Figs. 8, 9 | ECMP link loads and per-pair delays for the 55 workloads (all three topologies) |
| `s04b_fig09_render.py` | Fig. 9 | delay percentiles (seconds) |
| `s04c_check_reference.py` | – | the per-workload results equal the stored reference results |
| `s04d_fig08_one_link_hbi.py` | Fig. 8 | edge-load CDF, network links plus one link per HBI, with a P95–P100 inset |
| `s05a_sec6_compute.py` | Section 6 | every single-link failure, relay rules noit, pxn_noit, pxn and strict, 128 and 1024 GPUs |
| `s05b_sec6_check_pxn.py` | – | the two sender-side PXN rules against a brute-force path search |
| `s05c_sec6_render.py` | Figs. 12(b)–(c), supplementary | heatmaps, bar charts, Table 2 rows per single relay rule |
| `s05d_sec6_total_pxn.py` | Figs. 11, 12(a), 13, Table 2 | Section 6: Fat-tree under total PXN, Dragonfly+ / HyperX under noit; Fig. 11 strict |
| `s06a_appendix_compute.py` | Appendix A | placement study rows (seed-averaged) |
| `s06b_appendix_render.py` | Figs. 14–27 | the twelve seed-averaged line plots and the two P99 bar charts |
| `s07_power_cost_energy.py` | Figs. 28–35, Tables 3–5 | network cost, static power, traffic energy |
| `s08_package.py` | – | assembles `outputs/overleaf/` |
| `s10_compile_check.py` | – | every figure `.tex` compiles |
| `s09_overleaf_readme.py` | – | `outputs/overleaf/README.md` |

`run_all.py` runs 26 steps: s05a and s06a once per topology (and size), s07 twice (run, plot).

## Fig. 8

Per workload and topology, the population is every directed network link (GPU–switch and switch–switch) with its
ECMP load, plus 128 HBI links, one per 8-GPU HBI, each carrying all bytes exchanged inside that HBI (the sum of its
56 directed mesh links). Each workload's population is sorted, and the curve is the mean over the 55 workloads of the
per-workload CDF, evaluated at every distinct load. Routing never uses a GPU as transit, so an HBI link carries the
same load in all three topologies. This definition keeps Fig. 8 comparable when GPU relaying (PXN) is switched on.

Fig. 9 keeps the routing graph's HBI model (each HBI a 28-link mesh): its percentiles are over communicating GPU
pairs, not links, and each pair's delay is taken along one shortest path. Delays are in seconds.

## Section 6

The paper uses **total PXN for the Fat-tree** (any GPU may relay, as often as needed: every pair takes its shortest
path in the full graph) and **noit for Dragonfly+ and HyperX** (no GPU relays, except that a GPU whose own uplink
failed is reached through its HBI peers); for Dragonfly+ and HyperX the two rules give the same worst case. Fig. 11
is the worst-case increase under strict no-relay. `s05d` writes these files (`fig11_fat_tree_strict_delta`,
`fig12_fat_tree_total_pxn`, `fig13{a,b}_paper`, `table2_paper`, `sec6_paper_numbers.csv`); Figs. 12(b)–(c) are
`s05c`'s noit panels. The same rule is applied with and without the failure, and one failed HBI link fails the whole
8-GPU mesh (the Section 6 code's shared-fate rule). The single-rule results (noit for the Fat-tree, pxn_noit, pxn)
are supplementary. Strict no-relay and sender-side PXN give the Fat-tree the same worst-case matrix (+3 inside an
HBI, every other pair disconnectable), so the Fig. 11 image equals the Fat-tree pxn heatmap. Table 2 cells are
truncated to three decimals, not rounded.

## Inputs

- `simai/final_output/matrices/`: the 55 transport matrices at 1024 GPUs (`numerical_outputs/common/workloads.txt`),
  plus the 128- and 512-GPU jobs of the Appendix A placement study.
- `simai/final_output/only_{tp,dp,pp}/`: the same 55 matrices split by parallelism phase (power/energy step).
- `abstract_topology_analysis/transportation_matrices/`: the four 128-GPU matrices of Table 2.
- `topologies_for_llm/power_cost_energy/params.json`: unit prices, wattages and the Fat-tree configuration.

The transport matrices were generated with SimAI; this repo starts from them. Reference results used only by the
built-in checks: the stored outputs of `Topologies Runtime.py` for Figs. 4–5 (`topologies_for_llm/outputs/standard/heatmaps/`),
the per-workload Figs. 8–9 results (`numerical_outputs/common/per_workload_*`) and the seed-averaged placement-study
table (`topologies_for_llm/graph_overloading/edge_load_comparisons/placement_study/seed_averaged/seed_averaged_full.csv`).

## Checks

The shipped `outputs/` come from one run of `python -B run_all.py --audit` started with no `outputs/` folder
(Python 3.11.18 on Linux with the package versions in `requirements.txt`, `--procs 4` on 4 cores, 52 minutes;
TeX Live 2023 with pgfplots 1.18 for s10). Checks built into the pipeline (a failed check stops the run):

- s00: the three code bases build the same Fat-tree at n = 64 … 4096 (`outputs/work/instance_check.csv`).
- s02: the Fat-tree hop-distance heatmap equals the analytic latency code and its stored output; the Dragonfly+ and
  HyperX heatmaps equal their stored outputs.
- s04c: the 110 per-workload files of Figs. 8–9 (delay summaries and edge-load CDFs) are identical to the stored
  reference results.
- s04d: every population is sorted; the HBI-link loads are identical in the three topologies; the inset and the
  legend do not cover any curve.
- s05b: in a brute-force path search, the two sender-side PXN rules give the engine's matrices for every sampled
  failure unit.
- s05d: its unit list and counting reproduce s05a's Fat-tree noit histogram exactly; its total-PXN worst case equals
  an independent networkx implementation; total PXN gives Dragonfly+ and HyperX the same worst case as noit.
- s06b: the Appendix A rows recomputed by s06a equal the stored seed-averaged table.
- s10: every figure file compiles with pdflatex.
- Audit (`--audit`): no file outside this repo was opened except the Python installation and site-packages, the
  temporary folder (the run's own scratch folder, the matplotlib cache and temporary files the steps create), system
  fonts, the system time-zone data and the null device (`outputs/work/audit_opened_outside_repo.txt`).
