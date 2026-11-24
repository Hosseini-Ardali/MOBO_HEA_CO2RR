# MOBO_HEA_CO2RR

Multi-objective Bayesian optimization framework for high-entropy alloy (HEA) catalyst discovery in CO₂ electroreduction using Monte Carlo / Molecular Dynamics (MC/MD) simulations and graph neural network (GNN) adsorption-energy prediction.

---

# Overview

This repository provides a computational workflow integrating:

- MC/MD structural optimization of HEA catalyst surfaces
- Adsorption-site generation for reaction intermediates
- Graph-based adsorption-energy prediction using a pretrained GNN model
- Multi-objective Bayesian optimization (MOBO) for catalyst discovery

The workflow is designed for screening HEA catalysts for the CO₂-to-CO electrochemical reduction reaction (CO₂RR).

---

# Workflow

The implemented workflow consists of:

1. Generate alloy surface structures using MC/MD simulations
2. Relax atomic configurations using molecular statics and molecular dynamics
3. Generate adsorption configurations for COOH, CO, and H intermediates
4. Convert adsorption structures into graph representations
5. Predict adsorption energies using a pretrained GNN model
6. Evaluate catalytic descriptors and objective functions
7. Perform multi-objective Bayesian optimization to identify promising catalyst compositions

---

# Main Components

## MC/MD Surface Optimization

The MC_MD.py module performs Monte Carlo atom swaps combined with molecular statics and molecular dynamics relaxation using LAMMPS and EAM alloy potentials.

---

## Adsorption-Energy Prediction

The adsorption-energy prediction workflow combines:

- adsorption structure generation (Adsorption.py)
- graph representation construction (Graph_representation.py)
- pretrained graph neural network inference

The pretrained GNN model is provided in:

models/GNN_Model.pth 

---

## Multi-Objective Bayesian Optimization

Two MOBO workflows are provided.

### 1. Activity / Selectivity / CO Poisoning Resistance

run/run_mobo.py 

Objectives:
- COOH activity descriptor
- CO poisoning resistance
- HER selectivity

---

### 2. Constrained MOBO Including Alloy Price

run/run_mobo_price.py 

Objectives:
- catalytic activity
- CO poisoning resistance
- alloy price

Constraint:
- HER selectivity

---

# Runtime Working Directories

The workdirs/ folder stores temporary MC/MD-generated structures during optimization runs.

Example folders:

workdirs/MOBO_HEA_jobs/ workdirs/MOBO_HEA_price_jobs/ 

These folders are generated automatically during simulations and should contain the embedded atom method (EAM) potential file located in:

potentials/CuAgAuNiPdPtAlPbFeMoTaWMgCoTiZr_Zhou04.eam.alloy

---

# Installation

Install dependencies using:

pip install -r requirements.txt 

## Additional Requirements

- PyTorch Geometric installation may depend on the installed PyTorch and CUDA versions.
- LAMMPS must be installed separately and accessible from the command line.

---

# Example Usage

Run standard MOBO optimization:

python run/run_mobo.py 

Run constrained MOBO including price optimization:

python run/run_mobo_price.py 

---

# Notes

The graph representation methodology is based on our graph-based adsorption learning framework currently under review:

Hosseini-Ardali, S.M., Ragab, A., Ali, M., Yacout, S. Accelerating Catalyst Discovery with Graph-Based Learning: A Graph Representation for Adsorption Energy Prediction. Artificial Intelligence Chemistry (under review), 2026. 


---
