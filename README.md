<p align="center">
  <img src="docs/media/banner.jpg" alt="Satellite views of buildings destroyed by wildfire" width="70%">
</p>

<p align="center">
  <a href="#"><img alt="Python" src="https://img.shields.io/badge/python-3.10+-yellow"></a>
  <a href="#"><img alt="PyTorch" src="https://img.shields.io/badge/pytorch-EE4C2C?logo=pytorch&logoColor=white"></a>
  <a href="#"><img alt="NumPy" src="https://img.shields.io/badge/numpy-013243?logo=numpy&logoColor=white"></a>
  <a href="#"><img alt="pandas" src="https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white"></a>
  <a href="#"><img alt="scikit-learn" src="https://img.shields.io/badge/scikit--learn-F7931E?logo=scikit-learn&logoColor=white"></a>
  <a href="#"><img alt="Jupyter" src="https://img.shields.io/badge/jupyter-F37626?logo=jupyter&logoColor=white"></a>
</p>

<p align="center">
  <img src="docs/media/calpoly.png" alt="Cal Poly" height="48">
  &nbsp;&nbsp;&nbsp;
  <img src="docs/media/aftermath.png" alt="Aftermath Research" height="48">
</p>

# Which DamageMap Answers Need a Human?

DamageMap labels buildings as damaged or undamaged after a wildfire. On a new fire with no labels, which of its answers should a person check first? A course project for CSC-5887 (Advanced Deep Learning) at Cal Poly.

DamageMap itself is an existing Aftermath Research model. This repository is the experiments built around it.

## The path

Each step came out of the one before it.

| | Question | What came of it | Code (`scripts/`) |
|---|---|---|---|
| 1 | How often is the model wrong, and does it know? | Many mistakes are made with high confidence | `01`&ndash;`03` |
| 2 | Do unusual-looking inputs give the mistakes away? | No. Autoencoders never beat confidence | `04`&ndash;`06`, `38` |
| 3 | How is the answer affected by a flip/rotation? | Disagreement finds more mistakes than confidence | `07`&ndash;`10` |
| 4 | What other second opinions work? | On the California fires, adapting without labels or training a second network does better still | `11`&ndash;`17` |
| 5 | Can context and other evidence help? | Neighbors, other photos and LiDAR each add something | `18`&ndash;`36` |
| 6 | Where does adaptation break? | The order images arrive in can cost accuracy | `40`, `41` |
| 7 | Was the training just too short? | For pretraining, yes: it mattered after all | `43`, `44` |
| 8 | Is it judging the house or particularly its surroundings? | Mostly the house | `42`, `46`&ndash;`49` |

`37` and `39` are checks on the reported numbers.

**Where to start:** [the notebook](notebooks/01_where_does_damagemap_go_wrong.ipynb) walks through the first steps with figures. The [proposal](docs/proposal/proposal.pdf) shows the plan before the results.

The results come mainly from two California fires in the same event, so they are not yet evidence about new fires.

## Layout

```
src/        shared library
scripts/    experiments, numbered in the order they were written
notebooks/  where DamageMap goes wrong
docs/       proposal
tests/      checks for the metrics and the Apple GPU
```

## Setup

```bash
pip install -e ".[experiments]"
pytest
```

Imagery, labels and model weights are not included, so the experiments do not run from a fresh clone. The code expects the DamageMap data folder at `~/WUI/damage-map-v2`, which is where I had been working on this project this entire time.

<sub>Imagery shown in the banner and notebook: Maxar Open Data (CC BY-NC 4.0).</sub>
