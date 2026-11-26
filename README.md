# Assignment 04: Distributed Matrix Multiplication with Dask

**Author:** Hugo Barreto Suárez  
**Course:** Big Data (3º Grado en Ciencia e Ingeniería de Datos - ULPGC)  
**Academic Year:** 2026–2027  
**Report:** [Assignment04_BarretoSuarez_Report.pdf](./Assignment04_BarretoSuarez_Report.pdf)

This repository contains the source code, benchmark scripts, raw measurements, generated figures, and final research report for **Assignment 4**, which investigates how a distributed block-matrix multiplication implementation scales across worker processes ($w$) in terms of computation, setup, data distribution, result collection, memory footprint, and strong scaling efficiency, alongside a cross-paradigm comparison against sequential Python and shared-memory OpenMP C implementations.

## 1. Repository Structure

    .
    ├── src/
    │   ├── baseline_matmul.py                # Reused validated sequential Python baseline (Assignment 1)
    │   ├── parallel_matmul_a3.c              # Reused validated OpenMP C implementation (Assignment 3)
    │   └── distributed_matmul_a4.py          # Distributed 2D block-matrix multiplication using Dask
    ├── notebooks/
    │   └── experiments_and_analysis.ipynb    # Automated build, validation, benchmarks & plotting
    ├── data/
    │   ├── raw_cross_paradigm.csv            # Raw measurements comparing Sequential, Parallel, and Distributed
    │   ├── raw_distributed_scaling.csv       # Raw phase timings and worker memory for Dask strong scaling
    │   ├── summary_cross_paradigm.csv        # Aggregated medians and IQRs for cross-paradigm comparison
    │   ├── summary_distributed_scaling.csv   # Aggregated strong scaling metrics S(w), E(w), and memory
    │   └── execution_limits.csv              # Execution status per configuration
    ├── figures/
    │   ├── distributed_runtime_vs_workers.png # Compute+collection time vs. worker processes
    │   ├── strong_scaling_speedup.png        # Strong scaling speedup S(w) vs. worker count
    │   ├── worker_memory_vs_workers.png      # Per-worker and aggregate Peak Working Set memory (MiB)
    │   └── cross_paradigm_comparison.png     # Log-scale comparison across Sequential, Parallel, and Distributed
    ├── Assignment04_BarretoSuarez_Report.pdf # Final research report (PDF)
    ├── requirements.txt                      # Python package dependencies
    └── README.md                             # Project documentation and instructions

## 2. Environment and Hardware Configuration

* **Deployment Topology:** Single-Machine Local Multi-Process Cluster (1 Physical Machine, independent OS worker processes communicating over local TCP loopback `127.0.0.1`, authorized by the course instructor)
* **OS:** Windows 11 (64-bit)
* **CPU:** Intel Core Ultra 7 155H (16 physical cores / 22 logical processors)
* **RAM:** 15.37 GB
* **Python & Distributed Framework:** CPython 3.14.6, Dask & Dask.Distributed, NumPy, Pandas, Matplotlib, psutil
* **C Compiler & Flags:** MinGW-W64 GCC 16.2.0 (`-O2 -fopenmp -lpsapi`)
* **Thread Control:** Each Dask worker runs strictly 1 process and 1 thread (`processes=True, threads_per_worker=1`), with internal BLAS threads pinned to 1 (`OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OMP_NUM_THREADS=1`).

### Install Python Dependencies

    pip install -r requirements.txt

## 3. Matrix Partitioning, Placement, and Result Collection

All implementations evaluate identical IEEE 754 `float64` $n \times n$ matrices $A$ (`seed = 12345`) and $B$ (`seed = 12346`) generated via the shared 64-bit Linear Congruential Generator (LCG):

$$
\text{state} = (\text{state} \times 6364136223846793005 + 1442695040888963407) \pmod{2^{64}}
$$

In `src/distributed_matmul_a4.py`:
1. **Partitioning:** Matrices $A$ and $B$ are partitioned into a $4 \times 4$ 2D grid of square tiles ($16$ blocks per matrix), yielding $4^3 = 64$ block multiplications in the Directed Acyclic Graph (DAG).
2. **Placement & Execution:** Input tiles are scattered to worker processes via `client.scatter`. The Dask scheduler assigns block products and partial tree reductions across $w$ isolated OS worker processes.
3. **Collection:** Calling `.compute()` triggers asynchronous block computation, inter-worker shuffle over local loopback sockets, and result gathering back to the driver process.

## 4. Build and Run Instructions

### A. Compile Reused OpenMP C Baseline

    gcc -O2 -fopenmp src/parallel_matmul_a3.c -o src/parallel_matmul_a3.exe -lpsapi

### B. Run Distributed Dask Benchmarks Manually

Syntax:

    python src/distributed_matmul_a4.py <mode> <n> <workers> <grid_dim> <warmup_runs> <measured_reps> <seed>

Example for $n = 2000$, $w = 4$ worker processes, $4 \times 4$ block grid, $1$ warm-up, $5$ repetitions:

    python src/distributed_matmul_a4.py benchmark 2000 4 4 1 5 12345

## 5. Reproducing the Full Study and Plots

Open and execute all cells in `notebooks/experiments_and_analysis.ipynb`:

    jupyter notebook notebooks/experiments_and_analysis.ipynb