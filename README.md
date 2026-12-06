# Quantum Epistasis Model (QEM)

This repository accompanies the manuscript:

**Quantum Epistasis Model: Learning Higher-Order Protein Fitness Dependencies from Pairwise Quantum Interactions**

## Overview

The Quantum Epistasis Model (QEM) is a supervised variational quantum framework for protein fitness landscape prediction. The model combines parameterized epistatic phase interactions with continuous-time quantum-walk evolution on the genotype hypercube.

## Dataset

The numerical experiments employ the mTagBFP2–mKate2 fluorescent-protein landscape reported by Poelwijk et al. (2019), comprising 8,192 genotypes across 13 binary mutation positions.

## Installation

Install the required Python dependencies:

```bash
pip install -r requirements.txt
```

## Numerical experiments

The repository provides implementations for:

- QEM circuit construction and supervised training.
- Progressive layerwise and direct optimization.
- Fitness prediction under limited training-data availability.
- Classical Walsh OLS and LASSO regression, and a Non-Linear model MoCHI.
- Walsh spectral analysis and higher-order truncation.
- Phase-interaction-order ablation.

## Reproducibility

The principal experimental configuration uses pairwise phase interactions (R = 2) and a maximum circuit depth of 15. The training, validation, and test partitions contain 5,734, 1,636, and 822 genotypes, respectively.

## Reference

Poelwijk, F. J., Socolich, M., and Ranganathan, R. Learning the pattern of epistasis linking genotype and phenotype in a protein. Nature Communications 10, 4213 (2019).

https://doi.org/10.1038/s41467-019-12130-8
