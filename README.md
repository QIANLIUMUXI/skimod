# Supercomputer Modeling — Variant 2

## Project Overview

This project solves the Dirichlet problem for the Poisson equation using the fictitious domain method and the preconditioned conjugate gradient (PCG) method.

The implementations were tested on IBM Polus.

## Problem Statement

Solve

\[
-\Delta u = 1
\]

in the triangular domain with vertices

- A(0, 0)
- B(1, 0)
- C(-1, 1)

The boundary condition is

\[
u(x,y)=\sin(x+y).
\]

## Implementations

- Sequential C
- OpenMP
- MPI
- MPI+OpenMP
- MPI+CUDA

## Project Structure

```text
skimod/
├── corrected_series/
│   ├── aligned_seq.c
│   ├── aligned_omp.c
│   ├── aligned_mpi.c
│   ├── aligned_mpi_omp.c
│   ├── aligned_solver.c
│   ├── aligned_mpi_cuda.cu
│   ├── physical_check.h
│   ├── Makefile.gcc
│   ├── Makefile.cuda
│   └── *.lsf
├── previous_stages/
```

## Build on Polus

```bash
cd corrected_series
source /polusfs/setenv/setup.SMPI

make -f Makefile.gcc
make -f Makefile.cuda
```

The CUDA build uses CUDA 10.2, Spectrum MPI and GCC as the host compiler.

## Run with LSF

```bash
bsub < corrected_final.lsf
bjobs
```

For the CPU and CUDA validation:

```bash
bsub < run_check.lsf
```

## Numerical Validation

The final implementation checks both the relative preconditioned residual and the residual inside the physical domain.

For the 800 × 800 grid, all five implementations completed 1454 iterations and produced closely matching solution checksums.

## Performance Results

| Implementation | Configuration | Solve time (s) |
|---|---|---:|
| Sequential | 1 | 26.661489 |
| OpenMP | 20 threads | 1.882180 |
| MPI | 20 processes | 1.275469 |
| MPI+OpenMP | 20 × 8 | 1.757687 |
| MPI+CUDA | 1 GPU | 0.724925 |

CPU measurements were performed on polus-c3. CUDA was measured separately on polus-c4.

The CPU node had 20 physical cores with SMT4. The 20 × 8 hybrid configuration oversubscribed the available hardware threads.

## CUDA Implementation

GPU kernels perform matrix-vector multiplication, vector updates and diagonal preconditioning.

GPU reductions use global memory without CUDA shared memory, cuBLAS or cuSPARSE.

## Notes

Earlier implementations and measurements are retained for historical comparison. The corrected series includes an additional stopping criterion for the physical-domain residual.

The report and LSF logs are included in the coursework submission.
