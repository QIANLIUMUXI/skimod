#define _POSIX_C_SOURCE 199309L
/* Unified serial/OpenMP/MPI/MPI+OpenMP reference for variant 2.
 * Compile the wrapper files with the appropriate MPI/OpenMP flags.
 */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <time.h>
#include "physical_check.h"
#ifdef ENABLE_MPI
#include <mpi.h>
#endif
#ifdef ENABLE_OMP
#include <omp.h>
#endif

#define TOL 1.0e-6
#define PHYS_TOL 1.0e-5
#define MAX_ITER 2000

static double walltime(void) {
#ifdef ENABLE_MPI
    return MPI_Wtime();
#elif defined(ENABLE_OMP)
    return omp_get_wtime();
#else
    struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t);
    return (double)t.tv_sec+1.0e-9*(double)t.tv_nsec;
#endif
}
static int inside(double x,double y) {
    const double e=1e-13;
    /* A(0,0), B(1,0), C(-1,1): y>=0, x+y>=0, x+2y<=1. */
    return y>=-e && x+y>=-e && x+2.0*y<=1.0+e;
}
static double boundary(double x,double y) { return sin(x+y); }

int main(int argc,char **argv) {
    struct timespec process_start, cleanup_start, cleanup_end, process_end;
    clock_gettime(CLOCK_MONOTONIC,&process_start);
    int rank=0,size=1,provided=0;
#ifdef ENABLE_MPI
    MPI_Init_thread(&argc,&argv,MPI_THREAD_FUNNELED,&provided);
    MPI_Comm_rank(MPI_COMM_WORLD,&rank); MPI_Comm_size(MPI_COMM_WORLD,&size);
#endif
    if(argc!=3) {
        if(rank==0) fprintf(stderr,"Usage: %s M N\n",argv[0]);
#ifdef ENABLE_MPI
        MPI_Abort(MPI_COMM_WORLD,1);
#else
        return 1;
#endif
    }
    int M=atoi(argv[1]),N=atoi(argv[2]);
    if(M<2||N<2) {
        if(rank==0) fprintf(stderr,"M and N must be >= 2\n");
#ifdef ENABLE_MPI
        MPI_Abort(MPI_COMM_WORLD,1);
#else
        return 1;
#endif
    }
    int gx=M-1,gy=N-1,px=1,py=size;
#ifdef ENABLE_MPI
    double best=1e100;
    for(int a=1;a<=size;a++) if(size%a==0) {
        int b=size/a; double ratio=((double)gx/a)/((double)gy/b);
        if(ratio>=0.5&&ratio<=2.0&&fabs(ratio-1.0)<best) {best=fabs(ratio-1.0);px=a;py=b;}
    }
#endif
    int cx=rank%px,cy=rank/px;
    int rx=gx%px,ry=gy%py;
    int nx=gx/px+(cx<rx),ny=gy/py+(cy<ry);
    int sx=cx*(gx/px)+(cx<rx?cx:rx),sy=cy*(gy/py)+(cy<ry?cy:ry);
    int left=-1,right=-1,down=-1,up=-1;
#ifdef ENABLE_MPI
    left=right=down=up=MPI_PROC_NULL;
    left=cx?rank-1:MPI_PROC_NULL; right=cx<px-1?rank+1:MPI_PROC_NULL;
    down=cy?rank-px:MPI_PROC_NULL; up=cy<py-1?rank+px:MPI_PROC_NULL;
#endif
    const double h1=2.0/M,h2=1.0/N,area=h1*h2,hmax=fmax(h1,h2);
    const double qf=1.0/pow(hmax,4.0);
    double init0=walltime();
    int lm=nx+2,ln=ny+2;
    size_t count=(size_t)lm*(size_t)ln;
    double *u=(double*)calloc(count,sizeof(double)),*r=(double*)calloc(count,sizeof(double));
    double *z=(double*)calloc(count,sizeof(double)),*p=(double*)calloc(count,sizeof(double));
    double *Ap=(double*)calloc(count,sizeof(double)),*D=(double*)calloc(count,sizeof(double));
    double *Q=(double*)calloc(count,sizeof(double)),*B=(double*)calloc(count,sizeof(double));
    if(!u||!r||!z||!p||!Ap||!D||!Q||!B) {
        fprintf(stderr,"rank %d: allocation failed\n",rank);
#ifdef ENABLE_MPI
        MPI_Abort(MPI_COMM_WORLD,2);
#else
        return 2;
#endif
    }
#ifdef ENABLE_OMP
#pragma omp parallel for collapse(2)
#endif
    for(int j=1;j<=ny;j++) for(int i=1;i<=nx;i++) {
        int gi=sx+i,gj=sy+j,k=j*lm+i;
        double x=-1.0+gi*h1,y=gj*h2;
        int in=inside(x,y); double q=in?0.0:qf;
        double b=(in?1.0:0.0)+q*boundary(x,y);
        /* Move known rectangular-boundary values to the RHS. */
        if(gi==1)   b+=boundary(-1.0,y)/(h1*h1);
        if(gi==M-1) b+=boundary( 1.0,y)/(h1*h1);
        if(gj==1)   b+=boundary(x,0.0)/(h2*h2);
        if(gj==N-1) b+=boundary(x,1.0)/(h2*h2);
        Q[k]=q; D[k]=2.0/(h1*h1)+2.0/(h2*h2)+q; B[k]=b; r[k]=b;
    }
    double init_time=walltime()-init0;
    double local_zr=0.0,local_b2=0.0;
#ifdef ENABLE_OMP
#pragma omp parallel for collapse(2) reduction(+:local_zr,local_b2)
#endif
    for(int j=1;j<=ny;j++) for(int i=1;i<=nx;i++) {
        int k=j*lm+i; z[k]=r[k]/D[k];p[k]=z[k];
        local_zr+=z[k]*r[k]*area; local_b2+=B[k]*B[k]*area;
    }
    double local[2]={local_zr,local_b2},global[2]={local_zr,local_b2};
#ifdef ENABLE_MPI
    MPI_Allreduce(local,global,2,MPI_DOUBLE,MPI_SUM,MPI_COMM_WORLD);
#endif
    double rho=global[0],bnorm=sqrt(global[1]),relres=1.0,comm_time=0.0,reduce_time=0.0,physical_rms=1e100;
    double matvec_s=0, update_s=0, direction_s=0;
    int iter=0; double solve0=walltime();
    for(iter=0;iter<MAX_ITER;iter++) {
#ifdef ENABLE_MPI
        double ct=walltime(); MPI_Status st;
        if(down!=MPI_PROC_NULL) MPI_Sendrecv(p+lm+1,nx,MPI_DOUBLE,down,10,p+1,nx,MPI_DOUBLE,down,11,MPI_COMM_WORLD,&st);
        if(up!=MPI_PROC_NULL) MPI_Sendrecv(p+ny*lm+1,nx,MPI_DOUBLE,up,11,p+(ny+1)*lm+1,nx,MPI_DOUBLE,up,10,MPI_COMM_WORLD,&st);
        double *send=(double*)malloc((size_t)ny*sizeof(double)),*recv=(double*)malloc((size_t)ny*sizeof(double));
        if(left!=MPI_PROC_NULL) {for(int j=1;j<=ny;j++)send[j-1]=p[j*lm+1];MPI_Sendrecv(send,ny,MPI_DOUBLE,left,20,recv,ny,MPI_DOUBLE,left,21,MPI_COMM_WORLD,&st);for(int j=1;j<=ny;j++)p[j*lm]=recv[j-1];}
        if(right!=MPI_PROC_NULL) {for(int j=1;j<=ny;j++)send[j-1]=p[j*lm+nx];MPI_Sendrecv(send,ny,MPI_DOUBLE,right,21,recv,ny,MPI_DOUBLE,right,20,MPI_COMM_WORLD,&st);for(int j=1;j<=ny;j++)p[j*lm+nx+1]=recv[j-1];}
        free(send);free(recv);comm_time+=walltime()-ct;
#endif
        double phase0=walltime();
        double dot0=0.0;
#ifdef ENABLE_OMP
#pragma omp parallel for collapse(2) reduction(+:dot0)
#endif
        for(int j=1;j<=ny;j++) for(int i=1;i<=nx;i++) {
            int k=j*lm+i;
            double d2x=(p[k+1]-2.0*p[k]+p[k-1])/(h1*h1);
            double d2y=(p[k+lm]-2.0*p[k]+p[k-lm])/(h2*h2);
            Ap[k]=-(d2x+d2y)+Q[k]*p[k]; dot0+=Ap[k]*p[k]*area;
        }
        matvec_s+=walltime()-phase0;
        double dotp=dot0,rt=walltime();
#ifdef ENABLE_MPI
        MPI_Allreduce(&dot0,&dotp,1,MPI_DOUBLE,MPI_SUM,MPI_COMM_WORLD);
#endif
        reduce_time+=walltime()-rt;
        if(!isfinite(dotp) || dotp<=0 || !isfinite(rho) || rho<=0) {
            if(rank==0) fprintf(stderr,"PCG breakdown before convergence\n");
            break;
        }
        double alpha=rho/dotp;
        phase0=walltime();
#ifdef ENABLE_OMP
#pragma omp parallel for collapse(2)
#endif
        for(int j=1;j<=ny;j++) for(int i=1;i<=nx;i++) {int k=j*lm+i;u[k]+=alpha*p[k];r[k]-=alpha*Ap[k];z[k]=r[k]/D[k];}
        double dot1=0.0, physical2=0.0;
#ifdef ENABLE_OMP
#pragma omp parallel for collapse(2) reduction(+:dot1,physical2)
#endif
        for(int j=1;j<=ny;j++) for(int i=1;i<=nx;i++) {int k=j*lm+i;dot1+=z[k]*r[k]*area;
            if(inside(-1.0+(sx+i)*h1,(sy+j)*h2)) physical2+=r[k]*r[k]*area;
        }
        update_s+=walltime()-phase0;
        double rhonew=dot1,rt2=walltime();
#ifdef ENABLE_MPI
        MPI_Allreduce(&dot1,&rhonew,1,MPI_DOUBLE,MPI_SUM,MPI_COMM_WORLD);
#endif
        reduce_time+=walltime()-rt2;
        double physical_global=physical2;
#ifdef ENABLE_MPI
        double pt=walltime();
        MPI_Allreduce(&physical2,&physical_global,1,MPI_DOUBLE,MPI_SUM,MPI_COMM_WORLD);
        reduce_time+=walltime()-pt;
#endif
        physical_rms=sqrt(fmax(physical_global,0.0)/0.5);
        relres=sqrt(fmax(rhonew,0.0)/fmax(global[0],1e-300));
        if(relres<TOL && physical_rms<PHYS_TOL) {iter++;rho=rhonew;break;}
        double beta=rhonew/rho;rho=rhonew;
        phase0=walltime();
#ifdef ENABLE_OMP
#pragma omp parallel for collapse(2)
#endif
        for(int j=1;j<=ny;j++) for(int i=1;i<=nx;i++) {int k=j*lm+i;p[k]=z[k]+beta*p[k];}
        direction_s+=walltime()-phase0;
    }
    double solve_time=walltime()-solve0;
#ifndef ENABLE_MPI
    check_physical(u,M,N,lm,h1,h2);
#endif
    double checksum_u=0.0,checksum_u2=0.0;
#ifdef ENABLE_OMP
#pragma omp parallel for collapse(2) reduction(+:checksum_u,checksum_u2)
#endif
    for(int j=1;j<=ny;j++) for(int i=1;i<=nx;i++) {int k=j*lm+i;checksum_u+=u[k]*area;checksum_u2+=u[k]*u[k]*area;}
#ifdef ENABLE_MPI
    double chk[2]={checksum_u,checksum_u2},chkall[2];MPI_Allreduce(chk,chkall,2,MPI_DOUBLE,MPI_SUM,MPI_COMM_WORLD);checksum_u=chkall[0];checksum_u2=chkall[1];
    double times[3]={init_time,solve_time,comm_time+reduce_time},tmax[3];MPI_Reduce(times,tmax,3,MPI_DOUBLE,MPI_MAX,0,MPI_COMM_WORLD);
#endif
    if(rank==0) {
        printf("Aligned fictitious-domain PCG, variant 2\nGrid: M=%d N=%d; ranks=%d; decomposition=%dx%d\n",M,N,size,px,py);
#ifdef ENABLE_OMP
        printf("OpenMP threads/rank: %d\n",omp_get_max_threads());
#endif
        printf("Iterations: %d\nRelative preconditioned residual: %.12e\nSolution checksum: %.15e %.15e\n",iter,relres,checksum_u,checksum_u2);
#ifdef ENABLE_MPI
        printf("Initialization max-rank time: %.6f s\nSolve max-rank time: %.6f s\nCommunication+reductions max-rank time: %.6f s\n",tmax[0],tmax[1],tmax[2]);
#else
        printf("Initialization time: %.6f s\nSolve time: %.6f s\n",init_time,solve_time);
#endif
    }
    if(rank==0) printf("Recursive physical residual RMS: %.12e; converged: %s\n",physical_rms,(relres<TOL && physical_rms<PHYS_TOL)?"yes":"NO");
    if(rank==0) printf("Rank 0 loop phases: matvec+local dot %.6f s; update+local dot %.6f s; direction %.6f s\n",matvec_s,update_s,direction_s);
    clock_gettime(CLOCK_MONOTONIC,&cleanup_start);
    free(u);free(r);free(z);free(p);free(Ap);free(D);free(Q);free(B);
    clock_gettime(CLOCK_MONOTONIC,&cleanup_end);
#ifdef ENABLE_MPI
    MPI_Finalize();
#endif
    clock_gettime(CLOCK_MONOTONIC,&process_end);
    if(rank==0) {
        double cleanup=(cleanup_end.tv_sec-cleanup_start.tv_sec)+1e-9*(cleanup_end.tv_nsec-cleanup_start.tv_nsec);
        double total=(process_end.tv_sec-process_start.tv_sec)+1e-9*(process_end.tv_nsec-process_start.tv_nsec);
        printf("Rank 0 cleanup: %.6f s\nRank 0 process elapsed including MPI finalize: %.6f s\n",cleanup,total);
    }
    return 0;
}
