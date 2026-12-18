#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <omp.h>

int inside_domain(double x, double y) {
    const double eps = 1e-12;
    if (y >= -eps && (x + y) <= 1.0 + eps && (y - x) <= 1.0 + eps) {
        return 1;
    }
    return 0;
}

void matvec(int M, int N, double h1, double h2, double **Q, double **w, double **Aw) {
    int i, j;
    #pragma omp parallel for private(i,j) collapse(2)
    for(i = 1; i <= M-1; i++) {
        for(j = 1; j <= N-1; j++) {
            double w_xx = (w[i+1][j] - 2.0*w[i][j] + w[i-1][j])/(h1*h1);
            double w_yy = (w[i][j+1] - 2.0*w[i][j] + w[i][j-1])/(h2*h2);
            Aw[i][j] = -w_xx - w_yy + Q[i][j]*w[i][j];
        }
    }
}

double dot_product(int M, int N, double h1, double h2, double **u, double **v) {
    double sum = 0.0;
    int i, j;
    #pragma omp parallel for private(i,j) collapse(2) reduction(+:sum)
    for(i = 1; i <= M-1; i++) {
        for(j = 1; j <= N-1; j++) {
            sum += h1*h2*u[i][j]*v[i][j];
        }
    }
    return sum;
}

int main(int argc, char *argv[])
{
    int M = 80, N = 80;
    if(argc >=3) {
        M = atoi(argv[1]);
        N = atoi(argv[2]);
    }
    const double A1 = -1.0, B1 = 1.0;
    const double A2 =  0.0, B2 = 1.0;
    const double h1 = (B1 - A1)/M;
    const double h2 = (B2 - A2)/N;
    const double h = fmax(h1, h2);
    const double epsilon = h*h;
    const double inv_eps2 = 1.0/(epsilon*epsilon);

    const double delta = 1e-6;
    const int max_iter = (M-1)*(N-1);

    double **w,**r,**z,**p,**Ap,**Q,**F,**v0,**B_arr;
    int i,j;

    w     = (double**)malloc((M+1)*sizeof(double*));
    r     = (double**)malloc((M+1)*sizeof(double*));
    z     = (double**)malloc((M+1)*sizeof(double*));
    p     = (double**)malloc((M+1)*sizeof(double*));
    Ap    = (double**)malloc((M+1)*sizeof(double*));
    Q     = (double**)malloc((M+1)*sizeof(double*));
    F     = (double**)malloc((M+1)*sizeof(double*));
    v0    = (double**)malloc((M+1)*sizeof(double*));
    B_arr = (double**)malloc((M+1)*sizeof(double*));

    for(i=0;i<=M;i++){
        w[i]     = (double*)calloc(N+1, sizeof(double));
        r[i]     = (double*)calloc(N+1, sizeof(double));
        z[i]     = (double*)calloc(N+1, sizeof(double));
        p[i]     = (double*)calloc(N+1, sizeof(double));
        Ap[i]    = (double*)calloc(N+1, sizeof(double));
        Q[i]     = (double*)calloc(N+1, sizeof(double));
        F[i]     = (double*)calloc(N+1, sizeof(double));
        v0[i]    = (double*)calloc(N+1, sizeof(double));
        B_arr[i] = (double*)calloc(N+1, sizeof(double));
    }

    #pragma omp parallel for private(i,j) collapse(2)
    for(i=0;i<=M;i++){
        for(j=0;j<=N;j++){
            double x = A1 + i*h1;
            double y = A2 + j*h2;
            v0[i][j] = sin(x + y);
            if(i>=1 && i<=M-1 && j>=1 && j<=N-1){
                if(inside_domain(x,y)){
                    Q[i][j] = 0.0;
                    F[i][j] = 1.0;
                }else{
                    Q[i][j] = inv_eps2;
                    F[i][j] = 0.0;
                }
                B_arr[i][j] = F[i][j] + Q[i][j]*v0[i][j];
            }
        }
    }

    #pragma omp parallel for private(i)
    for(i=0;i<=M;i++){
        w[i][0] = v0[i][0];
        w[i][N] = v0[i][N];
    }
    #pragma omp parallel for private(j)
    for(j=0;j<=N;j++){
        w[0][j] = v0[0][j];
        w[M][j] = v0[M][j];
    }

    matvec(M,N,h1,h2,Q,w,Ap);
    #pragma omp parallel for private(i,j) collapse(2)
    for(i=1;i<=M-1;i++){
        for(j=1;j<=N-1;j++){
            r[i][j] = B_arr[i][j] - Ap[i][j];
        }
    }

    #pragma omp parallel for private(i,j) collapse(2)
    for(i=1;i<=M-1;i++){
        for(j=1;j<=N-1;j++){
            double D_ij = 2.0/(h1*h1) + 2.0/(h2*h2) + Q[i][j];
            z[i][j] = r[i][j]/D_ij;
        }
    }

    #pragma omp parallel for private(i,j) collapse(2)
    for(i=1;i<=M-1;i++){
        for(j=1;j<=N-1;j++){
            p[i][j] = z[i][j];
        }
    }

    double zr_old = dot_product(M,N,h1,h2,z,r);
    int iter = 0;
    double error = 1.0;
    double start_time = omp_get_wtime();

    while(error > delta && iter < max_iter)
    {
        matvec(M,N,h1,h2,Q,p,Ap);
        double App = dot_product(M,N,h1,h2,Ap,p);
        double alpha = zr_old / App;

        #pragma omp parallel for private(i,j) collapse(2)
        for(i=1;i<=M-1;i++){
            for(j=1;j<=N-1;j++){
                w[i][j] += alpha * p[i][j];
            }
        }
        #pragma omp parallel for private(i,j) collapse(2)
        for(i=1;i<=M-1;i++){
            for(j=1;j<=N-1;j++){
                r[i][j] -= alpha * Ap[i][j];
            }
        }
        #pragma omp parallel for private(i,j) collapse(2)
        for(i=1;i<=M-1;i++){
            for(j=1;j<=N-1;j++){
                double D_ij = 2.0/(h1*h1)+2.0/(h2*h2)+Q[i][j];
                z[i][j] = r[i][j]/D_ij;
            }
        }

        double zr_new = dot_product(M,N,h1,h2,z,r);
        double beta = zr_new / zr_old;

        #pragma omp parallel for private(i,j) collapse(2)
        for(i=1;i<=M-1;i++){
            for(j=1;j<=N-1;j++){
                p[i][j] = z[i][j] + beta * p[i][j];
            }
        }

        double norm_p = sqrt(dot_product(M,N,h1,h2,p,p));
        error = fabs(alpha)*norm_p;
        zr_old = zr_new;
        iter++;
    }

    double end_time = omp_get_wtime();
    int num_threads = 1;
    #pragma omp parallel
    {
        #pragma omp master
        num_threads = omp_get_num_threads();
    }

    printf("=====================================\n");
    printf("Сетка: M = %d, N = %d\n", M, N);
    printf("Число потоков OpenMP: %d\n", num_threads);
    printf("Число итераций: %d\n", iter);
    printf("Время решения: %.6f сек\n", end_time - start_time);
    printf("Ошибка остановки: %.3e\n", error);
    printf("=====================================\n");

    for(i=0;i<=M;i++){
        free(w[i]);free(r[i]);free(z[i]);free(p[i]);
        free(Ap[i]);free(Q[i]);free(F[i]);free(v0[i]);free(B_arr[i]);
    }
    free(w);free(r);free(z);free(p);
    free(Ap);free(Q);free(F);free(v0);free(B_arr);
    return 0;
}
