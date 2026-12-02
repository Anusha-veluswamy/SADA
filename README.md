# SADA: Laplacian and Structural-Residual Change Detection for Network Intrusion Detection

Code and results for the paper *"Time-Evolving Graph Laplacian and Structural-Residual Change Detection for Network Intrusion Detection with Node-Level Localization and LLM-Assisted Reporting"* (N. E. Martiny and A. S. Veluswamy, Susquehanna University), revised submission to *Computers & Electrical Engineering* (manuscript COMPELECENG-D-26-06273).

SADA models network traffic as a sequence of 60-second weighted communication graphs. It raises alerts through two unsupervised channels, then localizes, ranks and reports each alert:

1. **Spectral channel.** CUSUM and Page-Hinkley detectors monitor the Laplacian change norm ‖L_t − L_base‖_F and the zero-eigenvalue multiplicity m₀.
2. **Structural channel.** Hosts are scored by rare and excess edges relative to an attack-free calibration model.
3. **Localization and ranking.** The responsible hosts are found from residual edges, falling back to Fiedler + Louvain, and ranked by k-core, betweenness and PageRank.
4. **Reporting.** Optional LLM incident reports are produced and checked automatically against the computed findings.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Tested with Python 3.13, NumPy 2.5, SciPy 1.18, scikit-learn 1.9, NetworkX 3.7 and pandas 3.0.

## Reproducing the paper

Every table and figure in the paper is produced by these commands:

| Paper | Command | Output |
|---|---|---|
| Simulation runs (20 seeds) | `python experiments/collect.py --seeds 1-20 --out results/runs` | `results/runs/` |
| Tables III, IV, VI, VII, VIII; sensitivity sweep; leave-one-attack-out | `python experiments/analyze.py --runs results/runs --out results/tables` | `results/tables/` |
| Table V (isolated attacks) | `python experiments/extras.py isolated` | `results/extras/` |
| Table X (traffic drift) | `python experiments/extras.py drift` | `results/extras/` |
| Table XI (scalability) | `python experiments/extras.py scale` | `results/extras/` |
| Table IX, Fig. 5 (UNSW-NB15) | `python experiments/unsw_nb15.py --csv UNSW-NB15_1.csv --out results/unsw` | `results/unsw/` |
| Figs. 1, 4, 5 | `python experiments/figures.py` | `results/figures/` |
| Section X-J (report quality) | `python experiments/llm_eval.py --seed 1337 [--llm]` | `results/llm/` |

The 20 simulation runs take about 1.5 minutes on a two-core machine. Runs 1–10 are used for training and threshold selection, and runs 11–20 are held out for testing.

**UNSW-NB15** is not redistributed here. Download `UNSW-NB15_1.csv` from the [UNSW Canberra dataset page](https://research.unsw.edu.au/projects/unsw-nb15-dataset) and cite the dataset as its authors require.

**LLM reports** need a Gemini API key (`GEMINI_API_KEY`) and the `--llm` flag. Without them, `llm_eval.py` evaluates only the template baseline.

## Running the pipeline once

```bash
python main.py
```

This simulates the 200-device, 500-window network with the default seed (1337), runs detection, localization and ranking, and writes per-window outputs to `output/`.

## Repository layout

- `spectral_ids/`: the pipeline.
  - `simulation.py`: network and attack simulation.
  - `analysis.py`: Laplacian features.
  - `detectors.py`: CUSUM and Page-Hinkley, with the incident latch and action gate.
  - `localization.py`: structural channel, residual-edge and Fiedler–Louvain localization.
  - `ranking.py`: k-core, betweenness, PageRank and consensus ranking.
  - `report.py`: LLM report layer.
- `experiments/`: scripts that produce every result in the paper.
- `results/`: the regenerated results reported in the paper, including per-window features, detector outputs, tables and figures.
- `tests/`: unit tests (`python -m unittest discover`).
- `run_rforest.py`, `run_detectors.py`: standalone demonstrations of the supervised comparison and the detectors on a single run.

## License and citation

Please cite the paper if you use this code. Citation details will be added on publication.
