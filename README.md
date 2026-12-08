# Generalizable Goodness-of-Fit Tests for Multivariate and Manifold-Valued Data

This repository contains the code and data required to reproduce the results in the manuscript.

## 1. Data Description
*   `data/processed_spd_matrices.mat`: This file contains the processed Symmetric Positive-Definite (SPD) matrices for the 8 ligand groups (AMP, ATP, FAD, FMN, HLC, HEM, NAD, PO4) analyzed in Section 5. 
*   `data/simulation_settings.mat`: Contains the specific covariance matrices and parameters used for generating the simulated data in Section 4.
*   *(Note: The original raw protein binding site files can be downloaded from the publicly available Extended Kahraman dataset as described in the manuscript.)*

## 2. Code Implementation
*   `src/KNNTEST.m`: Implementation of the asymptotic KNN goodness-of-fit test.
*   `src/KNNTEST_BOOT6.m`: Implementation of the parametric bootstrap calibrated KNN test.
*   `src/etest_new.m`: Implementation of the energy goodness-of-fit test.
*   `src/KNN_STAT.m`: Helper function to compute the KNN statistic.

## 3. Reproducibility and Random Seeds
*   **Important Note on Seeds**: The simulation scripts generate the results reported in the manuscript using Monte Carlo methods (1,000 replications). While the exact decimal values may fluctuate slightly on different runs due to the absence of fixed random seeds, the empirical Type I error rates and power curves will remain statistically equivalent. To exactly replicate the tables, please run the scripts multiple times or add `rng(2026)` at the beginning of the main loops.

## 4. Environment and Dependencies

The code has been tested and validated using the following environment:

*   **MATLAB Version:** R2023b (or higher)
*   **Operating System:** Windows 11 (64-bit)
*   **Hardware:** 8-core AMD Ryzen 7 9800X3D CPU, 32 GB RAM

### Required Toolboxes:
To run the scripts successfully, the following MATLAB toolboxes are required:
1.  **Statistics and Machine Learning Toolbox:** Required for essential functions such as `mvnrnd`, `pdist`, `squareform`, and `norminv`.
2.  **Parallel Computing Toolbox (Recommended):** The simulation scripts utilize `parfor` to accelerate Monte Carlo replications. Without this toolbox, the code will still run, but execution time will be significantly longer.

### Custom Functions Included in this Repo:
*   `cov1para.m`: Implementation of the Ledoit-Wolf shrinkage covariance estimator. This function computes a well-conditioned covariance matrix by shrinking the sample covariance towards a scaled identity matrix. It is particularly useful for stabilizing parameter estimation in high-dimensional or small-sample settings.
*   `vecd2.m` / `vecd3.m`: Helper functions to vectorize \(2 \times 2\) and \(3 \times 3\) symmetric matrices into Euclidean vectors (of dimensions 3 and 6, respectively). The off-diagonal elements are weighted by \(\sqrt{2}\) to preserve the Frobenius norm between the matrix space and the vector space.
*   `powerspheremle.m`: Maximum likelihood estimation for the power spherical distribution. It uses a fixed-point iteration for the location parameter \(\mu\) and a Newton-Raphson procedure for the concentration parameter \(\kappa\). (Requires the `psi` function from the Statistics Toolbox).
