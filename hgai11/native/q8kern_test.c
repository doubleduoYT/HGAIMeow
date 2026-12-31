/* Correctness test of q8kern.c for cross builds (aarch64 / armv7 under qemu): cc -O3 q8kern_test.c q8kern.c -lm */
#include <stdio.h>
#include <stdint.h>
#include <math.h>
#include <stdlib.h>
void q8_matmul(const int8_t*,const float*,const float*,float*,int,int,int);
void q8_matmul_rows4(const int8_t*,const float*,const float*,float*,int,int,int,float*);
void q8_rows(const int8_t*,const float*,const int64_t*,float*,int,int);
int mt_init(int);
void q8_matmul_rows4_mt(const int8_t*,const float*,const float*,float*,int,int,int);
static double check(const int8_t*W,const float*s,const float*x,const float*y,int T,int O,int I){double md=0;
for(int t=0;t<T;t++)for(int o=0;o<O;o++){double r=0;for(int i=0;i<I;i++)r+=(double)W[o*I+i]*x[t*I+i];r*=s[o];double d=fabs(r-y[t*O+o])/(fabs(r)+1);if(d>md)md=d;}return md;}
int main(){int O=37,I=389,T=3,T2=21;int8_t*W=malloc(O*I);float s[37],x[21*389],y[21*37],buf[4*389];
srand(1);for(int i=0;i<O*I;i++)W[i]=(int8_t)(rand()%255-127);for(int o=0;o<O;o++)s[o]=(rand()%100)/1000.f+.001f;for(int i=0;i<T2*I;i++)x[i]=(rand()%2001-1000)/500.f;
q8_matmul(W,s,x,y,T,O,I);double md=check(W,s,x,y,T,O,I);
q8_matmul_rows4(W,s,x,y,T2,O,I,buf);double m4=check(W,s,x,y,T2,O,I);  /* O=37: rows4 blocks + remainder rows */
int64_t ids[2]={5,36};float out[2*389];q8_rows(W,s,ids,out,2,I);double mr=0;for(int t=0;t<2;t++)for(int i=0;i<I;i++){double d=fabs(out[t*I+i]-s[ids[t]]*W[ids[t]*I+i]);if(d>mr)mr=d;}
/* prefill on 3 threads: O=130 (several 4-row blocks per thread and remainder rows), T2 odd (2-token tail) */
int O3=130;int8_t*W3=malloc(O3*I);float s3[130],*y3=malloc(sizeof(float)*T2*O3);for(int i=0;i<O3*I;i++)W3[i]=(int8_t)(rand()%255-127);
for(int o=0;o<O3;o++)s3[o]=(rand()%100)/1000.f+.001f;mt_init(3);q8_matmul_rows4_mt(W3,s3,x,y3,T2,O3,I);double mm=check(W3,s3,x,y3,T2,O3,I);
int ok=md<1e-4&&m4<1e-4&&mr<1e-6&&mm<1e-4;
printf("max rel err %g rows4 err %g rows err %g rows4 3-thread err %g %s\n",md,m4,mr,mm,ok?"OK":"FAIL");return !ok;}
