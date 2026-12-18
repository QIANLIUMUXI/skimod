#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <chrono>
#include "physical_check.h"
#include <mpi.h>
#include <cuda_runtime.h>

#define TOL 1.0e-6
#define PHYS_TOL 1.0e-5
#define MAX_ITER 2000
#define CK(x) do { cudaError_t e=(x); if(e!=cudaSuccess){fprintf(stderr,"CUDA error %s:%d: %s\n",__FILE__,__LINE__,cudaGetErrorString(e));MPI_Abort(MPI_COMM_WORLD,2);} } while(0)

__device__ __forceinline__ int inside_d(double x,double y) {
    const double e=1e-13;
    return y>=-e && x+y>=-e && x+2.0*y<=1.0+e;
}
__device__ __forceinline__ double g_d(double x,double y){return sin(x+y);}

__global__ void init_k(int nx,int ny,int lm,int sx,int sy,int M,int N,double h1,double h2,double qf,double*r,double*D,double*Q,double*B) {
    int id=blockIdx.x*blockDim.x+threadIdx.x,count=nx*ny;if(id>=count)return;
    int i=id%nx+1,j=id/nx+1,gi=sx+i,gj=sy+j,k=j*lm+i;
    double x=-1.0+gi*h1,y=gj*h2;int in=inside_d(x,y);double q=in?0.0:qf;
    double b=(in?1.0:0.0)+q*g_d(x,y);
    if(gi==1)b+=g_d(-1.0,y)/(h1*h1);if(gi==M-1)b+=g_d(1.0,y)/(h1*h1);
    if(gj==1)b+=g_d(x,0.0)/(h2*h2);if(gj==N-1)b+=g_d(x,1.0)/(h2*h2);
    Q[k]=q;D[k]=2.0/(h1*h1)+2.0/(h2*h2)+q;B[k]=b;r[k]=b;
}
__global__ void precond_k(int nx,int ny,int lm,const double*r,const double*D,double*z,double*p,double*terms) {
    int id=blockIdx.x*blockDim.x+threadIdx.x,count=nx*ny;if(id>=count)return;
    int k=(id/nx+1)*lm+(id%nx+1);z[k]=r[k]/D[k];p[k]=z[k];terms[id]=z[k]*r[k];
}
__global__ void matvec_k(int nx,int ny,int lm,double h1,double h2,const double*p,const double*Q,double*Ap,double*terms) {
    int id=blockIdx.x*blockDim.x+threadIdx.x,count=nx*ny;if(id>=count)return;
    int k=(id/nx+1)*lm+(id%nx+1);
    double d2x=(p[k+1]-2.0*p[k]+p[k-1])/(h1*h1),d2y=(p[k+lm]-2.0*p[k]+p[k-lm])/(h2*h2);
    Ap[k]=-(d2x+d2y)+Q[k]*p[k];terms[id]=Ap[k]*p[k];
}
__global__ void update_k(int nx,int ny,int lm,double alpha,const double*p,const double*Ap,double*u,double*r) {
    int id=blockIdx.x*blockDim.x+threadIdx.x,count=nx*ny;if(id>=count)return;
    int k=(id/nx+1)*lm+(id%nx+1);u[k]+=alpha*p[k];r[k]-=alpha*Ap[k];
}
__global__ void z_k(int nx,int ny,int lm,const double*r,const double*D,double*z,double*terms) {
    int id=blockIdx.x*blockDim.x+threadIdx.x,count=nx*ny;if(id>=count)return;
    int k=(id/nx+1)*lm+(id%nx+1);z[k]=r[k]/D[k];terms[id]=z[k]*r[k];
}
__global__ void direction_k(int nx,int ny,int lm,double beta,const double*z,double*p) {
    int id=blockIdx.x*blockDim.x+threadIdx.x,count=nx*ny;if(id>=count)return;
    int k=(id/nx+1)*lm+(id%nx+1);p[k]=z[k]+beta*p[k];
}
__global__ void physical_terms_k(int nx,int ny,int lm,int sx,int sy,double h1,double h2,const double*r,double*terms) {
    int id=blockIdx.x*blockDim.x+threadIdx.x,n=nx*ny;if(id>=n)return;
    int i=id%nx+1,j=id/nx+1,k=j*lm+i;
    double x=-1.0+(sx+i)*h1,y=(sy+j)*h2;
    terms[id]=inside_d(x,y)?r[k]*r[k]:0.0;
}
/* Hierarchical reduction: each thread sums one contiguous chunk; no shared memory. */
__global__ void reduce_k(const double*in,double*out,int count,int chunk) {
    int id=blockIdx.x*blockDim.x+threadIdx.x,nchunks=(count+chunk-1)/chunk;if(id>=nchunks)return;
    int begin=id*chunk,end=begin+chunk;if(end>count)end=count;double s=0.0;
    for(int k=begin;k<end;k++)s+=in[k];out[id]=s;
}
__global__ void checksum_k(int nx,int ny,int lm,const double*u,double*terms,int which) {
    int id=blockIdx.x*blockDim.x+threadIdx.x,count=nx*ny;if(id>=count)return;
    int k=(id/nx+1)*lm+(id%nx+1);terms[id]=which?u[k]*u[k]:u[k];
}
static double host_sum(const double*a,int n){double s=0.0;for(int i=0;i<n;i++)s+=a[i];return s;}
static void exchange(double*p,int nx,int ny,int lm,int left,int right,int down,int up,double&seconds) {
    MPI_Status st;double t=MPI_Wtime();
    if(down!=MPI_PROC_NULL)MPI_Sendrecv(p+lm+1,nx,MPI_DOUBLE,down,10,p+1,nx,MPI_DOUBLE,down,11,MPI_COMM_WORLD,&st);
    if(up!=MPI_PROC_NULL)MPI_Sendrecv(p+ny*lm+1,nx,MPI_DOUBLE,up,11,p+(ny+1)*lm+1,nx,MPI_DOUBLE,up,10,MPI_COMM_WORLD,&st);
    double*send=(double*)malloc((size_t)ny*sizeof(double));double*recv=(double*)malloc((size_t)ny*sizeof(double));
    if(left!=MPI_PROC_NULL){for(int j=1;j<=ny;j++)send[j-1]=p[j*lm+1];MPI_Sendrecv(send,ny,MPI_DOUBLE,left,20,recv,ny,MPI_DOUBLE,left,21,MPI_COMM_WORLD,&st);for(int j=1;j<=ny;j++)p[j*lm]=recv[j-1];}
    if(right!=MPI_PROC_NULL){for(int j=1;j<=ny;j++)send[j-1]=p[j*lm+nx];MPI_Sendrecv(send,ny,MPI_DOUBLE,right,21,recv,ny,MPI_DOUBLE,right,20,MPI_COMM_WORLD,&st);for(int j=1;j<=ny;j++)p[j*lm+nx+1]=recv[j-1];}
    free(send);free(recv);seconds+=MPI_Wtime()-t;
}
static void launch_reduce(int n,int blocks,double*dterms,double*dpart,double*hpart,double area,double&kernel_s,double&copy_s,double&sum) {
    const int chunk=256;int np=(n+chunk-1)/chunk,rb=(np+127)/128;
    cudaEvent_t a,b;CK(cudaEventCreate(&a));CK(cudaEventCreate(&b));CK(cudaEventRecord(a));
    reduce_k<<<rb,128>>>(dterms,dpart,n,chunk);CK(cudaGetLastError());CK(cudaEventRecord(b));CK(cudaEventSynchronize(b));float ms;CK(cudaEventElapsedTime(&ms,a,b));kernel_s+=ms/1000.0;
    double c=MPI_Wtime();CK(cudaMemcpy(hpart,dpart,(size_t)np*sizeof(double),cudaMemcpyDeviceToHost));copy_s+=MPI_Wtime()-c;sum=host_sum(hpart,np)*area;
    cudaEventDestroy(a);cudaEventDestroy(b);(void)blocks;
}
int main(int argc,char**argv) {
    auto process_start=std::chrono::steady_clock::now();
    int provided,rank,size;MPI_Init_thread(&argc,&argv,MPI_THREAD_FUNNELED,&provided);MPI_Comm_rank(MPI_COMM_WORLD,&rank);MPI_Comm_size(MPI_COMM_WORLD,&size);
    if(argc!=3){if(!rank)fprintf(stderr,"Usage: %s M N\n",argv[0]);MPI_Abort(MPI_COMM_WORLD,1);}
    int M=atoi(argv[1]),N=atoi(argv[2]),devs=0;CK(cudaGetDeviceCount(&devs));if(devs<1){if(!rank)fprintf(stderr,"No visible GPU\n");MPI_Abort(MPI_COMM_WORLD,3);}CK(cudaSetDevice(rank%devs));
    int gx=M-1,gy=N-1,px=1,py=size;double best=1e100;
    for(int a=1;a<=size;a++)if(size%a==0){int b=size/a;double q=((double)gx/a)/((double)gy/b);if(q>=.5&&q<=2.0&&fabs(q-1)<best){best=fabs(q-1);px=a;py=b;}}
    int cx=rank%px,cy=rank/px,rx=gx%px,ry=gy%py;
    int nx=gx/px+(cx<rx),ny=gy/py+(cy<ry),sx=cx*(gx/px)+(cx<rx?cx:rx),sy=cy*(gy/py)+(cy<ry?cy:ry);
    int left=cx?rank-1:MPI_PROC_NULL,right=cx<px-1?rank+1:MPI_PROC_NULL,down=cy?rank-px:MPI_PROC_NULL,up=cy<py-1?rank+px:MPI_PROC_NULL;
    int lm=nx+2,ln=ny+2,total=lm*ln,n=nx*ny,blocks=(n+255)/256,chunk=256,np=(n+chunk-1)/chunk;
    size_t bytes=(size_t)total*sizeof(double);double h1=2.0/M,h2=1.0/N,area=h1*h2,hmax=fmax(h1,h2),qf=1.0/pow(hmax,4.0);
    double total_init0=MPI_Wtime();
    double *dR,*dZ,*dP,*dAp,*dD,*dQ,*dB,*dU,*dTerms,*dPart;
    CK(cudaMalloc(&dR,bytes));CK(cudaMalloc(&dZ,bytes));CK(cudaMalloc(&dP,bytes));CK(cudaMalloc(&dAp,bytes));CK(cudaMalloc(&dD,bytes));CK(cudaMalloc(&dQ,bytes));CK(cudaMalloc(&dB,bytes));CK(cudaMalloc(&dU,bytes));
    CK(cudaMalloc(&dTerms,(size_t)n*sizeof(double)));CK(cudaMalloc(&dPart,(size_t)np*sizeof(double)));
    double *hp=(double*)calloc((size_t)total,sizeof(double)),*hpart=(double*)malloc((size_t)np*sizeof(double));
    double kernel_s=0,copy_s=0,h2d_s=0,halo_s=0,collective_s=0,init_s=0,solve_s=0,init_wall=0;
    cudaEvent_t ev0,ev1;CK(cudaEventCreate(&ev0));CK(cudaEventCreate(&ev1));
    CK(cudaEventRecord(ev0));CK(cudaMemset(dP,0,bytes));CK(cudaMemset(dU,0,bytes));
    init_k<<<blocks,256>>>(nx,ny,lm,sx,sy,M,N,h1,h2,qf,dR,dD,dQ,dB);CK(cudaGetLastError());
    precond_k<<<blocks,256>>>(nx,ny,lm,dR,dD,dZ,dP,dTerms);CK(cudaGetLastError());CK(cudaEventRecord(ev1));CK(cudaEventSynchronize(ev1));float ms;CK(cudaEventElapsedTime(&ms,ev0,ev1));init_s=ms/1000.0;
    double rho_local=0;launch_reduce(n,blocks,dTerms,dPart,hpart,area,kernel_s,copy_s,rho_local);double rho,rho0=rho_local,rt=MPI_Wtime();MPI_Allreduce(&rho_local,&rho,1,MPI_DOUBLE,MPI_SUM,MPI_COMM_WORLD);collective_s+=MPI_Wtime()-rt;rho0=rho;
    int has_neighbors=(left!=MPI_PROC_NULL||right!=MPI_PROC_NULL||down!=MPI_PROC_NULL||up!=MPI_PROC_NULL);
    if(has_neighbors){double c=MPI_Wtime();CK(cudaMemcpy(hp,dP,bytes,cudaMemcpyDeviceToHost));copy_s+=MPI_Wtime()-c;}
    init_wall=MPI_Wtime()-total_init0;
    double matvec_s=0,update_s=0,direction_s=0;
    double physical_rms=1e100;
    int iter=0;double relres=1.0,solve0=MPI_Wtime();
    for(iter=0;iter<MAX_ITER;iter++){
        if(has_neighbors){double c=MPI_Wtime();CK(cudaMemcpy(hp,dP,bytes,cudaMemcpyDeviceToHost));copy_s+=MPI_Wtime()-c;exchange(hp,nx,ny,lm,left,right,down,up,halo_s);c=MPI_Wtime();CK(cudaMemcpy(dP,hp,bytes,cudaMemcpyHostToDevice));h2d_s+=MPI_Wtime()-c;}
        CK(cudaEventRecord(ev0));matvec_k<<<blocks,256>>>(nx,ny,lm,h1,h2,dP,dQ,dAp,dTerms);CK(cudaGetLastError());CK(cudaEventRecord(ev1));CK(cudaEventSynchronize(ev1));CK(cudaEventElapsedTime(&ms,ev0,ev1));kernel_s+=ms/1000.0;matvec_s+=ms/1000.0;
        double app_local=0;launch_reduce(n,blocks,dTerms,dPart,hpart,area,kernel_s,copy_s,app_local);double app,rt2=MPI_Wtime();MPI_Allreduce(&app_local,&app,1,MPI_DOUBLE,MPI_SUM,MPI_COMM_WORLD);collective_s+=MPI_Wtime()-rt2;
        if(!std::isfinite(app) || app<=0 || !std::isfinite(rho) || rho<=0) {
            if(!rank) fprintf(stderr,"PCG breakdown before convergence\n");
            break;
        }
        double alpha=rho/app;
        CK(cudaEventRecord(ev0));update_k<<<blocks,256>>>(nx,ny,lm,alpha,dP,dAp,dU,dR);z_k<<<blocks,256>>>(nx,ny,lm,dR,dD,dZ,dTerms);CK(cudaGetLastError());CK(cudaEventRecord(ev1));CK(cudaEventSynchronize(ev1));CK(cudaEventElapsedTime(&ms,ev0,ev1));kernel_s+=ms/1000.0;update_s+=ms/1000.0;
        double next_local=0;launch_reduce(n,blocks,dTerms,dPart,hpart,area,kernel_s,copy_s,next_local);double next,rt3=MPI_Wtime();MPI_Allreduce(&next_local,&next,1,MPI_DOUBLE,MPI_SUM,MPI_COMM_WORLD);collective_s+=MPI_Wtime()-rt3;
        relres=sqrt(fmax(next,0.0)/fmax(rho0,1e-300));
        /* Check the physical region separately from the penalized norm. */
        CK(cudaEventRecord(ev0));
        physical_terms_k<<<blocks,256>>>(nx,ny,lm,sx,sy,h1,h2,dR,dTerms);
        CK(cudaGetLastError());CK(cudaEventRecord(ev1));CK(cudaEventSynchronize(ev1));
        CK(cudaEventElapsedTime(&ms,ev0,ev1));kernel_s+=ms/1000.0;
        double phys_local=0,phys_global=0;
        launch_reduce(n,blocks,dTerms,dPart,hpart,area,kernel_s,copy_s,phys_local);
        double pt=MPI_Wtime();
        MPI_Allreduce(&phys_local,&phys_global,1,MPI_DOUBLE,MPI_SUM,MPI_COMM_WORLD);
        collective_s+=MPI_Wtime()-pt;
        physical_rms=sqrt(fmax(phys_global,0.0)/0.5);
        if(relres<TOL && physical_rms<PHYS_TOL){iter++;rho=next;break;}
        double beta=next/rho;rho=next;
        CK(cudaEventRecord(ev0));direction_k<<<blocks,256>>>(nx,ny,lm,beta,dZ,dP);CK(cudaGetLastError());CK(cudaEventRecord(ev1));CK(cudaEventSynchronize(ev1));CK(cudaEventElapsedTime(&ms,ev0,ev1));kernel_s+=ms/1000.0;direction_s+=ms/1000.0;
    }
    solve_s=MPI_Wtime()-solve0;
    /* checksum reductions use the same no-shared-memory path */
    double sums[2]={0,0};for(int which=0;which<2;which++){checksum_k<<<blocks,256>>>(nx,ny,lm,dU,dTerms,which);CK(cudaGetLastError());double loc=0;launch_reduce(n,blocks,dTerms,dPart,hpart,area,kernel_s,copy_s,loc);double c=MPI_Wtime();MPI_Allreduce(&loc,&sums[which],1,MPI_DOUBLE,MPI_SUM,MPI_COMM_WORLD);collective_s+=MPI_Wtime()-c;}
    double elapsed=MPI_Wtime()-total_init0,maxelapsed;MPI_Reduce(&elapsed,&maxelapsed,1,MPI_DOUBLE,MPI_MAX,0,MPI_COMM_WORLD);
    double times[7]={init_wall,solve_s,init_s,kernel_s,copy_s,halo_s,h2d_s},tm[7];MPI_Reduce(times,tm,7,MPI_DOUBLE,MPI_MAX,0,MPI_COMM_WORLD);double tc=collective_s,tcmax;MPI_Reduce(&tc,&tcmax,1,MPI_DOUBLE,MPI_MAX,0,MPI_COMM_WORLD);
    if(!rank)printf("Aligned MPI+CUDA fictitious-domain PCG, variant 2\nGrid: M=%d N=%d; ranks=%d; GPUs/rank visible=%d; decomposition=%dx%d\nIterations: %d\nRelative preconditioned residual: %.12e\nSolution checksum: %.15e %.15e\nWall time max-rank: %.6f s\nInitialization max-rank: %.6f s\nSolver loop max-rank: %.6f s\nGPU initialization kernels: %.6f s\nGPU kernels: %.6f s\nGPU-to-host copies: %.6f s\nHost-to-GPU copies: %.6f s\nMPI halo: %.6f s\nMPI collectives: %.6f s\n",M,N,size,devs,px,py,iter,relres,sums[0],sums[1],maxelapsed,tm[0],tm[1],tm[2],tm[3],tm[4],tm[6],tm[5],tcmax);
    if(!rank) printf("Recursive physical residual RMS: %.12e; converged: %s\n",physical_rms,(relres<TOL && physical_rms<PHYS_TOL)?"yes":"NO");
    if(!rank) printf("Rank 0 GPU phases: matvec %.6f s; update+precondition %.6f s; direction %.6f s\n",matvec_s,update_s,direction_s);
    if(size==1) {
        CK(cudaMemcpy(hp,dU,bytes,cudaMemcpyDeviceToHost));
        check_physical(hp,M,N,lm,h1,h2);
    }
    auto cleanup_start=std::chrono::steady_clock::now();
    free(hp);free(hpart);cudaFree(dR);cudaFree(dZ);cudaFree(dP);cudaFree(dAp);cudaFree(dD);cudaFree(dQ);cudaFree(dB);cudaFree(dU);cudaFree(dTerms);cudaFree(dPart);cudaEventDestroy(ev0);cudaEventDestroy(ev1);MPI_Finalize();
    auto end=std::chrono::steady_clock::now();
    if(!rank) printf("Rank 0 cleanup including MPI finalize: %.6f s\nRank 0 process elapsed including MPI finalize: %.6f s\n",std::chrono::duration<double>(end-cleanup_start).count(),std::chrono::duration<double>(end-process_start).count());
    return 0;
}
