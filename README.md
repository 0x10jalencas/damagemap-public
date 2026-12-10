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

DamageMap labels buildings as damaged or undamaged after a wildfire. This project ranks those predictions by how likely they are to be wrong, so a person knows which ones to check first. Built for CSC-5887 (Advanced Deep Learning) at Cal Poly.

```mermaid
graph LR
  A[Building image] --> B[DamageMap<br/>ResNet-18] --> C[Failure score] --> D[Human review]
```

## Layout

```
src/        shared library
scripts/    experiments, numbered in order
notebooks/  where DamageMap goes wrong
docs/       background and proposal
tests/      unit tests
```

## Setup

```bash
pip install -e .
```

Data and model weights are not included. Each script's header says how to run it.

<sub>Banner imagery: Maxar Open Data (CC BY-NC 4.0).</sub>
