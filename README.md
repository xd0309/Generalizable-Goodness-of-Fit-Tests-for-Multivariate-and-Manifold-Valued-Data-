# Generalizable Goodness-of-Fit Tests for Multivariate and Manifold-Valued Data

This repository contains the complete code and data required to reproduce all results, tables, and figures in the manuscript.

## 1. Repository Structure and Code Mapping

To facilitate reproducibility, the scripts are organized into folders corresponding to the specific Figures and Tables in the manuscript. All custom helper functions and implementations of the statistical tests are centralized in the `Functions` folder.

*   **`Functions/`**: Contains all core implementations and custom functions.
    *   `KNNTEST.m`: Implementation of the asymptotic KNN goodness-of-fit test.
    *   `KNNTEST_BOOT6.m`: Implementation of the parametric bootstrap calibrated KNN test.
    *   `KNN_STAT.m`: Helper function to compute the KNN statistic.
    *   `etest_new.m`: Implementation of the energy goodness-of-fit test.
    *   `cov1para.m`: Ledoit-Wolf shrinkage covariance estimator.
    *   `vecd2.m` / `vecd3.m`: Vectorize \(2 \times 2\) and \(3 \times 3\) symmetric matrices into Euclidean vectors (weighting off-diagonals by \(\sqrt{2}\) to preserve the Frobenius norm).
    *   `powerspheremle.m`: MLE for the power spherical distribution.
*   **`Appendix/`**: Scripts used to generate the extended simulation results and proofs found in the S1 Appendix.
*   **`Figure1_Table4&5/`**: Scripts to reproduce the simulation results in Figure 1 and Tables 4 & 5.
*   **`Figure2/`**: Scripts to reproduce Figure 2.
*   **`Figure3/`**: Scripts to reproduce Figure 3.
*   **`Figure4/`**: Scripts to reproduce Figure 4.
*   **`Figure5/`**: Scripts to reproduce Figure 5.
*   **`Figure6/`**: Scripts to reproduce Figure 6.
*   **`Figure7/`**: Scripts to reproduce Figure 7.
*   **`Figure8/`**: Scripts to reproduce Figure 8.
*   **`Figure9/`**: Scripts to reproduce Figure 9.
*   **`Figure10/`**: Scripts to reproduce Figure 10.
*   **`Figure11&12_Table8&9/`**: Scripts to reproduce Figures 11, 12, and Tables 8 & 9.
*   **`Table2&3/`**: Scripts to reproduce Tables 2 & 3.

*(Note: The original raw protein binding site files can be downloaded from the publicly available Extended Kahraman dataset. The processed datasets required to run these scripts are detailed below.)*

## 2. Data Description
*   `data/processed_spd_matrices.mat`: Contains the processed SPD matrices for the 8 ligand groups analyzed in Section 5.
*   `data/simulation_settings.mat`: Contains the specific covariance matrices and parameters used for generating the simulated data in Section 4.

## 3. Reproducibility and Random Seeds
*   **Important Note on Seeds**: The simulation scripts generate the results reported in the manuscript using Monte Carlo methods (1,000 replications). While the exact decimal values may fluctuate slightly on different runs due to the absence of fixed random seeds, the empirical Type I error rates and power curves will remain statistically equivalent. To exactly replicate the tables, please run the scripts multiple times or add `rng(2026)` at the beginning of the main loops.

## 4. Environment and Dependencies
The code has been tested and validated using the following environment:
*   **MATLAB Version:** R2023b (or higher)
*   **Operating System:** Windows 11 (64-bit)
*   **Hardware:** 8-core AMD Ryzen 7 9800X3D CPU, 32 GB RAM

### Required Toolboxes:
1.  **Statistics and Machine Learning Toolbox:** Required for essential functions such as `mvnrnd`, `pdist`, `squareform`, `norminv`, and `psi`.
2.  **Parallel Computing Toolbox (Recommended):** The simulation scripts utilize `parfor` to accelerate Monte Carlo replications. Without this toolbox, the code will still run, but execution time will be significantly longer.
