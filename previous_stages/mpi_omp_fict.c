#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <omp.h>
#include <mpi.h>

#define EPS_ITER 1e-6
#define MAX_ITER 100000

/* Вариант 2: треугольник A(0,0) B(1,0) C(-1,1) */
static int in_triangle(double x, double y)
{
    if(y >= 0.0 && y <= (-x + 1.0) && y <= (2.0*x + 2.0))
        return 1;
    return 0;
}

/* v0(x,y) = sin(x+y) */
static double v0(double x, double y)
{
    return sin(x + y);
}

int main(int argc, char** argv)
{
    int rank, size, provided;

    /* Уровень потоковой поддержки: MPI_THREAD_FUNNELED */
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if(rank == 0 && provided < MPI_THREAD_FUNNELED){
        printf("WARNING: MPI не поддерживает MPI_THREAD_FUNNELED!\n");
    }

    if(argc != 3){
        if(rank == 0) printf("Usage: ./mpi_omp_fict M N\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    int M = atoi(argv[1]);
    int N = atoi(argv[2]);

    /* ===== Двумерное разбиение px * py = size ===== */
    int px = 1, py = size;
    double best_err = 1e12;
    for(int i = 1; i <= size; i++){
        if(size % i != 0) continue;
        int j = size / i;
        double rx = (double)M / i;
        double ry = (double)N / j;
        double rat = rx / ry;
        if(rat >= 0.5 && rat <= 2.0){
            if(fabs(rat - 1.0) < best_err){
                best_err = fabs(rat - 1.0);
                px = i;
                py = j;
            }
        }
    }
    int ix = rank % px;
    int iy = rank / px;

    /* Разбиение по X */
    int remx = M % px;
    int local_M = M / px + (ix < remx ? 1 : 0);
    int start_i = ix * (M / px) + (ix < remx ? ix : remx);

    /* Разбиение по Y */
    int remy = N % py;
    int local_N = N / py + (iy < remy ? 1 : 0);
    int start_j = iy * (N / py) + (iy < remy ? iy : remy);

    /* Соседи для halo‑обмена */
    int left  = (ix > 0)      ? (iy*px + ix - 1) : MPI_PROC_NULL;
    int right = (ix < px - 1) ? (iy*px + ix + 1) : MPI_PROC_NULL;
    int down  = (iy > 0)      ? ((iy-1)*px + ix) : MPI_PROC_NULL;
    int up    = (iy < py - 1) ? ((iy+1)*px + ix) : MPI_PROC_NULL;

    /* Глобальный прямоугольник */
    const double XMIN = -1.0, XMAX = 1.0;
    const double YMIN =  0.0, YMAX = 1.0;
    double h1 = (XMAX - XMIN) / M;
    double h2 = (YMAX - YMIN) / N;
    double hmax = (h1 > h2) ? h1 : h2;
    double eps = hmax * hmax;
    double Q_fict = 1.0 / (eps * eps);

    /* Локальные массивы с halo ( +2 по каждой оси ) */
    int lm = local_M + 2;
    int ln = local_N + 2;
    double *w  = (double*)calloc((size_t)lm*ln, sizeof(double));
    double *r  = (double*)calloc((size_t)lm*ln, sizeof(double));
    double *z  = (double*)calloc((size_t)lm*ln, sizeof(double));
    double *p  = (double*)calloc((size_t)lm*ln, sizeof(double));
    double *Ap = (double*)calloc((size_t)lm*ln, sizeof(double));
    double *D  = (double*)calloc((size_t)lm*ln, sizeof(double));

    /* Инициализация диагонали предобуславливателя и правой части */
    #pragma omp parallel for collapse(2)
    for(int jj = 1; jj <= local_N; jj++){
        for(int ii = 1; ii <= local_M; ii++){
            int gj = start_j + jj;
            int gi = start_i + ii;
            double y = YMIN + (gj + 0.5)*h2;
            double x = XMIN + (gi + 0.5)*h1;
            int inside = in_triangle(x, y);
            double Qij = inside ? 0.0 : Q_fict;
            double fij = inside ? 1.0 : 0.0;

            D[jj*lm + ii] = (2.0/(h1*h1)) + (2.0/(h2*h2)) + Qij;
            r[jj*lm + ii] = fij + Qij * v0(x, y);
        }
    }

    double t0 = MPI_Wtime();
    int iter;
    double dot_zr, dot_zr_old, dot_Ap_p, loc_zr, loc_Ap_p;

    /* z = D^{-1} r */
    #pragma omp parallel for collapse(2)
    for(int jj = 1; jj <= local_N; jj++)
        for(int ii = 1; ii <= local_M; ii++)
            z[jj*lm + ii] = r[jj*lm + ii] / D[jj*lm + ii];

    loc_zr = 0.0;
    #pragma omp parallel for collapse(2) reduction(+:loc_zr)
    for(int jj = 1; jj <= local_N; jj++)
        for(int ii = 1; ii <= local_M; ii++)
            loc_zr += z[jj*lm + ii] * r[jj*lm + ii];
    loc_zr *= h1*h2;
    MPI_Allreduce(&loc_zr, &dot_zr, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

    #pragma omp parallel for collapse(2)
    for(int jj = 1; jj <= local_N; jj++)
        for(int ii = 1; ii <= local_M; ii++)
            p[jj*lm + ii] = z[jj*lm + ii];

    for(iter = 0; iter < MAX_ITER; iter++)
    {
        MPI_Status stat;
        /* Обмен halo по Y (строки) */
        if(down != MPI_PROC_NULL){
            MPI_Sendrecv(&p[1*lm + 1], local_M, MPI_DOUBLE, down, 20,
                         &p[(local_N+1)*lm + 1], local_M, MPI_DOUBLE, down, 21,
                         MPI_COMM_WORLD, &stat);
        }
        if(up != MPI_PROC_NULL){
            MPI_Sendrecv(&p[local_N*lm + 1], local_M, MPI_DOUBLE, up, 21,
                         &p[0*lm + 1], local_M, MPI_DOUBLE, up, 20,
                         MPI_COMM_WORLD, &stat);
        }

        /* Обмен halo по X (столбцы) */
        if(left != MPI_PROC_NULL){
            for(int jj = 1; jj <= local_N; jj++){
                MPI_Sendrecv(&p[jj*lm + 1], 1, MPI_DOUBLE, left, 30 + jj,
                             &p[jj*lm + local_M + 1], 1, MPI_DOUBLE, left, 40 + jj,
                             MPI_COMM_WORLD, &stat);
            }
        }
        if(right != MPI_PROC_NULL){
            for(int jj = 1; jj <= local_N; jj++){
                MPI_Sendrecv(&p[jj*lm + local_M], 1, MPI_DOUBLE, right, 40 + jj,
                             &p[jj*lm + 0], 1, MPI_DOUBLE, right, 30 + jj,
                             MPI_COMM_WORLD, &stat);
            }
        }

        /* Вычисление Ap = A*p */
        loc_Ap_p = 0.0;
        #pragma omp parallel for collapse(2) reduction(+:loc_Ap_p)
        for(int jj = 1; jj <= local_N; jj++){
            for(int ii = 1; ii <= local_M; ii++){
                int gj = start_j + jj;
                int gi = start_i + ii;
                double y = YMIN + (gj + 0.5)*h2;
                double x = XMIN + (gi + 0.5)*h1;
                int inside = in_triangle(x, y);
                double Qij = inside ? 0.0 : Q_fict;

                double d2x = (p[jj*lm + ii + 1] - 2.0*p[jj*lm + ii] + p[jj*lm + ii - 1])/(h1*h1);
                double d2y = (p[(jj+1)*lm + ii] - 2.0*p[jj*lm + ii] + p[(jj-1)*lm + ii])/(h2*h2);

                Ap[jj*lm + ii] = -(d2x + d2y) + Qij * p[jj*lm + ii];
                loc_Ap_p += Ap[jj*lm + ii] * p[jj*lm + ii];
            }
        }
        loc_Ap_p *= h1*h2;
        MPI_Allreduce(&loc_Ap_p, &dot_Ap_p, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

        double alpha = dot_zr / dot_Ap_p;

        #pragma omp parallel for collapse(2)
        for(int jj = 1; jj <= local_N; jj++){
            for(int ii = 1; ii <= local_M; ii++){
                w[jj*lm + ii]  += alpha * p[jj*lm + ii];
                r[jj*lm + ii]  -= alpha * Ap[jj*lm + ii];
            }
        }

        #pragma omp parallel for collapse(2)
        for(int jj = 1; jj <= local_N; jj++)
            for(int ii = 1; ii <= local_M; ii++)
                z[jj*lm + ii] = r[jj*lm + ii] / D[jj*lm + ii];

        dot_zr_old = dot_zr;
        loc_zr = 0.0;
        #pragma omp parallel for collapse(2) reduction(+:loc_zr)
        for(int jj = 1; jj <= local_N; jj++)
            for(int ii = 1; ii <= local_M; ii++)
                loc_zr += z[jj*lm + ii] * r[jj*lm + ii];
        loc_zr *= h1*h2;
        MPI_Allreduce(&loc_zr, &dot_zr, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

        if(fabs(dot_zr) < EPS_ITER*EPS_ITER) break;

        double beta = dot_zr / dot_zr_old;
        #pragma omp parallel for collapse(2)
        for(int jj = 1; jj <= local_N; jj++)
            for(int ii = 1; ii <= local_M; ii++)
                p[jj*lm + ii] = z[jj*lm + ii] + beta * p[jj*lm + ii];
    }
    double t1 = MPI_Wtime();

    if(rank == 0){
        printf("==== Hybrid MPI+OpenMP Fictitious domain Variant2 ====\n");
        printf("Grid M=%d N=%d  px=%d py=%d  MPI procs=%d  OMP threads per proc=%d\n",
               M, N, px, py, size, omp_get_max_threads());
        printf("Iterations: %d\n", iter);
        printf("Wall time(s): %.6f\n", t1 - t0);
    }

    free(w); free(r); free(z); free(p); free(Ap); free(D);
    MPI_Finalize();
    return 0;
}
