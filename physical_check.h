/* Host-side diagnostic for the single-rank solution. */
#ifndef PHYSICAL_CHECK_H
#define PHYSICAL_CHECK_H
#include <math.h>
#include <stdio.h>
static void check_physical(const double *u,int M,int N,int lm,double h1,double h2) {
    double r2=0.0,b2=0.0,rinf=0.0,area=h1*h2;
    for(int j=1;j<N;j++) for(int i=1;i<M;i++) {
        double x=-1.0+i*h1,y=j*h2;
        if(!(y>=-1e-13 && x+y>=-1e-13 && x+2*y<=1+1e-13)) continue;
        int k=j*lm+i; double b=1.0;
        if(i==1)b+=sin(-1.0+y)/(h1*h1);
        if(i==M-1)b+=sin(1.0+y)/(h1*h1);
        if(j==1)b+=sin(x)/(h2*h2);
        if(j==N-1)b+=sin(x+1.0)/(h2*h2);
        double au=-(u[k+1]-2*u[k]+u[k-1])/(h1*h1)
                  -(u[k+lm]-2*u[k]+u[k-lm])/(h2*h2);
        double e=b-au; r2+=e*e*area; b2+=b*b*area; rinf=fmax(rinf,fabs(e));
    }
    printf("Validation physical interior: relative L2 residual %.12e; max abs residual %.12e\n",
           sqrt(r2/fmax(b2,1e-300)),rinf);
}
#endif

