#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>
#include <mpi.h>

#define EPS_ITER 1.0e-6
#define MAX_ITER 100000
#define CK(call) do { cudaError_t e=(call); if(e!=cudaSuccess){fprintf(stderr,"CUDA %s:%d: %s\n",__FILE__,__LINE__,cudaGetErrorString(e)); MPI_Abort(MPI_COMM_WORLD,2);} } while(0)

__device__ __forceinline__ int inside_tri(double x,double y) {
    return y>=0.0 && y<=-x+1.0 && y<=2.0*x+2.0;
}

__global__ void init_kernel(int m,int n,int lm,int si,int sj,double h1,double h2,double qf,double *r,double *D) {
    int id=blockIdx.x*blockDim.x+threadIdx.x, count=m*n;
    if(id>=count)return;
    int ii=id%m+1, jj=id/m+1, gi=si+ii, gj=sj+jj;
    double x=-1.0+(gi+0.5)*h1, y=(gj+0.5)*h2;
    double q=inside_tri(x,y)?0.0:qf;
    int k=jj*lm+ii;
    D[k]=2.0/(h1*h1)+2.0/(h2*h2)+q;
    r[k]=(inside_tri(x,y)?1.0:0.0)+q*sin(x+y);
}

__global__ void precond_kernel(int m,int n,int lm,const double*r,const double*D,double*z,double*p,double*terms) {
    int id=blockIdx.x*blockDim.x+threadIdx.x, count=m*n;
    if(id>=count)return;
    int k=(id/m+1)*lm+(id%m+1);
    z[k]=r[k]/D[k];
    p[k]=z[k];
    terms[id]=z[k]*r[k];
}

__global__ void matvec_kernel(int m,int n,int lm,int si,int sj,double h1,double h2,double qf,const double*p,double*Ap,double*terms) {
    int id=blockIdx.x*blockDim.x+threadIdx.x, count=m*n;
    if(id>=count)return;
    int ii=id%m+1,jj=id/m+1,k=jj*lm+ii,gi=si+ii,gj=sj+jj;
    double x=-1.0+(gi+0.5)*h1,y=(gj+0.5)*h2;
    double q=inside_tri(x,y)?0.0:qf;
    double d2x=(p[k+1]-2*p[k]+p[k-1])/(h1*h1);
    double d2y=(p[k+lm]-2*p[k]+p[k-lm])/(h2*h2);
    Ap[k]=-(d2x+d2y)+q*p[k];
    terms[id]=Ap[k]*p[k];
}

__global__ void update_kernel(int m,int n,int lm,double alpha,const double*p,const double*Ap,double*w,double*r) {
    int id=blockIdx.x*blockDim.x+threadIdx.x,count=m*n;
    if(id>=count)return;
    int k=(id/m+1)*lm+(id%m+1);
    w[k]+=alpha*p[k];
    r[k]-=alpha*Ap[k];
}

__global__ void z_kernel(int m,int n,int lm,const double*r,const double*D,double*z,double*terms) {
    int id=blockIdx.x*blockDim.x+threadIdx.x,count=m*n;
    if(id>=count)return;
    int k=(id/m+1)*lm+(id%m+1);
    z[k]=r[k]/D[k];
    terms[id]=z[k]*r[k];
}

__global__ void direction_kernel(int m,int n,int lm,double beta,const double*z,double*p) {
    int id=blockIdx.x*blockDim.x+threadIdx.x,count=m*n;
    if(id>=count)return;
    int k=(id/m+1)*lm+(id%m+1);
    p[k]=z[k]+beta*p[k];
}

static double sum_terms(const std::vector<double>&v) {
    double s=0;
    for(double x:v)s+=x;
    return s;
}

static void exchange(double *p,int m,int n,int lm,int left,int right,int down,int up,MPI_Comm comm,double &sec) {
    MPI_Status st;
    double t=MPI_Wtime();

    if(down!=MPI_PROC_NULL)
        MPI_Sendrecv(p+lm+1,m,MPI_DOUBLE,down,10,
                     p+(n+1)*lm+1,m,MPI_DOUBLE,down,11,comm,&st);
    if(up!=MPI_PROC_NULL)
        MPI_Sendrecv(p+n*lm+1,m,MPI_DOUBLE,up,11,
                     p+1,m,MPI_DOUBLE,up,10,comm,&st);

    std::vector<double> send(n),recv(n);
    if(left!=MPI_PROC_NULL) {
        for(int j=1;j<=n;j++)send[j-1]=p[j*lm+1];
        MPI_Sendrecv(send.data(),n,MPI_DOUBLE,left,20,
                     recv.data(),n,MPI_DOUBLE,left,21,comm,&st);
        for(int j=1;j<=n;j++)p[j*lm]=recv[j-1];
    }
    if(right!=MPI_PROC_NULL) {
        for(int j=1;j<=n;j++)send[j-1]=p[j*lm+m];
        MPI_Sendrecv(send.data(),n,MPI_DOUBLE,right,21,
                     recv.data(),n,MPI_DOUBLE,right,20,comm,&st);
        for(int j=1;j<=n;j++)p[j*lm+m+1]=recv[j-1];
    }

    sec+=MPI_Wtime()-t;
}

int main(int argc,char**argv) {
    int provided;
    MPI_Init_thread(&argc,&argv,MPI_THREAD_FUNNELED,&provided);

    int rank,size;
    MPI_Comm_rank(MPI_COMM_WORLD,&rank);
    MPI_Comm_size(MPI_COMM_WORLD,&size);

    if(argc!=3) {
        if(!rank)fprintf(stderr,"Usage: %s M N\n",argv[0]);
        MPI_Abort(MPI_COMM_WORLD,1);
    }

    int M=atoi(argv[1]),N=atoi(argv[2]);
    if(M<2||N<2)MPI_Abort(MPI_COMM_WORLD,1);

    int devcount=0;
    CK(cudaGetDeviceCount(&devcount));
    if(!devcount) {
        if(!rank)fprintf(stderr,"No CUDA device visible\n");
        MPI_Abort(MPI_COMM_WORLD,3);
    }
    CK(cudaSetDevice(rank%devcount));

    int px=1,py=size;
    double best=1e100;
    for(int i=1;i<=size;i++) {
        if(size%i!=0)continue;
        int j=size/i;
        double rat=((double)M/i)/((double)N/j);
        if(rat>=0.5&&rat<=2.0&&fabs(rat-1)<best) {
            best=fabs(rat-1);
            px=i;
            py=j;
        }
    }

    int ix=rank%px,iy=rank/px;
    int rx=M%px,ry=N%py;
    int m=M/px+(ix<rx),n=N/py+(iy<ry);
    int si=ix*(M/px)+(ix<rx?ix:rx);
    int sj=iy*(N/py)+(iy<ry?iy:ry);

    int left=ix?rank-1:MPI_PROC_NULL;
    int right=ix<px-1?rank+1:MPI_PROC_NULL;
    int down=iy?rank-px:MPI_PROC_NULL;
    int up=iy<py-1?rank+px:MPI_PROC_NULL;

    double h1=2.0/M,h2=1.0/N;
    double hmax=fmax(h1,h2),qf=1.0/pow(hmax*hmax,2),area=h1*h2;

    int lm=m+2,ln=n+2,total=lm*ln,count=m*n;
    size_t bytes=(size_t)total*sizeof(double);

    std::vector<double> hp(total,0),hr(total,0),hw(total,0),hz(total,0),hD(total,0),hAp(total,0),terms(count);

    double *dp,*dr,*dw,*dz,*dD,*dAp,*dt;
    CK(cudaMalloc(&dp,bytes));
    CK(cudaMalloc(&dr,bytes));
    CK(cudaMalloc(&dw,bytes));
    CK(cudaMalloc(&dz,bytes));
    CK(cudaMalloc(&dD,bytes));
    CK(cudaMalloc(&dAp,bytes));
    CK(cudaMalloc(&dt,(size_t)count*sizeof(double)));

    int blocks=(count+255)/256;
    double kernel_time=0,copy_time=0,comm_time=0,gpu_init_time=0;

    cudaEvent_t ev0,ev1;
    CK(cudaEventCreate(&ev0));
    CK(cudaEventCreate(&ev1));

    CK(cudaEventRecord(ev0));
    init_kernel<<<blocks,256>>>(m,n,lm,si,sj,h1,h2,qf,dr,dD);
    CK(cudaGetLastError());
    CK(cudaEventRecord(ev1));
    CK(cudaEventSynchronize(ev1));
    float ms;
    CK(cudaEventElapsedTime(&ms,ev0,ev1));
    gpu_init_time=ms/1000.0;

    CK(cudaMemcpy(dw,hw.data(),bytes,cudaMemcpyHostToDevice));

    CK(cudaEventRecord(ev0));
    precond_kernel<<<blocks,256>>>(m,n,lm,dr,dD,dz,dp,dt);
    CK(cudaGetLastError());
    CK(cudaEventRecord(ev1));
    CK(cudaEventSynchronize(ev1));
    CK(cudaEventElapsedTime(&ms,ev0,ev1));
    kernel_time+=ms/1000.0;

    CK(cudaMemcpy(terms.data(),dt,(size_t)count*sizeof(double),cudaMemcpyDeviceToHost));
    double dot_zr=sum_terms(terms)*area,dot_zr_global;
    MPI_Allreduce(&dot_zr,&dot_zr_global,1,MPI_DOUBLE,MPI_SUM,MPI_COMM_WORLD);
    dot_zr=dot_zr_global;

    CK(cudaMemcpy(hp.data(),dp,bytes,cudaMemcpyDeviceToHost));

    int iter=0;
    double t0=MPI_Wtime();

    for(iter=0;iter<MAX_ITER;iter++) {
        exchange(hp.data(),m,n,lm,left,right,down,up,MPI_COMM_WORLD,comm_time);

        double ct=MPI_Wtime();
        CK(cudaMemcpy(dp,hp.data(),bytes,cudaMemcpyHostToDevice));
        copy_time+=MPI_Wtime()-ct;

        CK(cudaEventRecord(ev0));
        matvec_kernel<<<blocks,256>>>(m,n,lm,si,sj,h1,h2,qf,dp,dAp,dt);
        CK(cudaGetLastError());
        CK(cudaEventRecord(ev1));
        CK(cudaEventSynchronize(ev1));
        CK(cudaEventElapsedTime(&ms,ev0,ev1));
        kernel_time+=ms/1000.0;

        ct=MPI_Wtime();
        CK(cudaMemcpy(terms.data(),dt,(size_t)count*sizeof(double),cudaMemcpyDeviceToHost));
        copy_time+=MPI_Wtime()-ct;

        double local=sum_terms(terms)*area,dot_app;
        MPI_Allreduce(&local,&dot_app,1,MPI_DOUBLE,MPI_SUM,MPI_COMM_WORLD);
        double alpha=dot_zr/dot_app;

        CK(cudaEventRecord(ev0));
        update_kernel<<<blocks,256>>>(m,n,lm,alpha,dp,dAp,dw,dr);
        z_kernel<<<blocks,256>>>(m,n,lm,dr,dD,dz,dt);
        CK(cudaGetLastError());
        CK(cudaEventRecord(ev1));
        CK(cudaEventSynchronize(ev1));
        CK(cudaEventElapsedTime(&ms,ev0,ev1));
        kernel_time+=ms/1000.0;

        ct=MPI_Wtime();
        CK(cudaMemcpy(terms.data(),dt,(size_t)count*sizeof(double),cudaMemcpyDeviceToHost));
        copy_time+=MPI_Wtime()-ct;

        double old=dot_zr;
        local=sum_terms(terms)*area;
        MPI_Allreduce(&local,&dot_zr,1,MPI_DOUBLE,MPI_SUM,MPI_COMM_WORLD);
        if(fabs(dot_zr)<EPS_ITER*EPS_ITER)break;

        double beta=dot_zr/old;

        CK(cudaEventRecord(ev0));
        direction_kernel<<<blocks,256>>>(m,n,lm,beta,dz,dp);
        CK(cudaGetLastError());
        CK(cudaEventRecord(ev1));
        CK(cudaEventSynchronize(ev1));
        CK(cudaEventElapsedTime(&ms,ev0,ev1));
        kernel_time+=ms/1000.0;

        ct=MPI_Wtime();
        CK(cudaMemcpy(hp.data(),dp,bytes,cudaMemcpyDeviceToHost));
        copy_time+=MPI_Wtime()-ct;
    }

    double elapsed=MPI_Wtime()-t0,maxelapsed;
    MPI_Reduce(&elapsed,&maxelapsed,1,MPI_DOUBLE,MPI_MAX,0,MPI_COMM_WORLD);

    double times[3]={kernel_time,copy_time,comm_time},maxima[3];
    MPI_Reduce(times,maxima,3,MPI_DOUBLE,MPI_MAX,0,MPI_COMM_WORLD);

    if(!rank) {
        printf("MPI+CUDA fictitious domain variant 2\n");
        printf("Grid M=%d N=%d; MPI=%d; visible GPU/rank=%d; decomposition=%dx%d\n",M,N,size,devcount,px,py);
        printf("Iterations: %d\n",iter);
        printf("Wall time (max rank): %.6f s\n",maxelapsed);
        printf("GPU kernels (sum): %.6f s\n",maxima[0]);
        printf("GPU-host copies: %.6f s\n",maxima[1]);
        printf("MPI halo exchange: %.6f s\n",maxima[2]);
        printf("GPU initialization: %.6f s\n",gpu_init_time);
    }

    cudaFree(dp);cudaFree(dr);cudaFree(dw);cudaFree(dz);
    cudaFree(dD);cudaFree(dAp);cudaFree(dt);
    cudaEventDestroy(ev0);cudaEventDestroy(ev1);
    MPI_Finalize();
    return 0;
}
