// Shared double precision model, compiled as C++17, CUDA C++ or OpenCL C 1.2.
// MODE: 0 Euler, 1 Milstein, 2 exact. Index refers to a path or independent pair.
#if defined(HW4_CL)
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
typedef uint u32;
typedef ulong u64;
#define FUNC static inline
#elif defined(HW4_CUDA)
typedef unsigned int u32;
typedef unsigned long long u64;
#define FUNC static __device__ __forceinline__
#else
#include <cmath>
#include <cstdint>
typedef std::uint32_t u32;
typedef std::uint64_t u64;
#define FUNC static inline
using std::sqrt; using std::log; using std::cos; using std::sin; using std::pow;
#endif
typedef struct {u32 a,b,c,d;} Words;
typedef struct {double p,m;} Pair;
typedef struct {double a,b,c,d;} Normals;

// Philox4x32-10 counter indexed by path ID and group of four increments.
FUNC Words rnd4(u32 path, u32 group, u32 key) {
    u32 a=path,b=group,c=0,d=0,k2=0;
    for(int j=0;j<10;++j) {
        u64 l=(u64)a*0xd2511f53u, r=(u64)c*0xcd9e8d57u;
        a=(u32)(r>>32)^key^b; c=(u32)(l>>32)^k2^d;
        b=(u32)r; d=(u32)l;
        key+=0x9e3779b9u; k2+=0xbb67ae85u;
    }
    Words out={a,b,c,d}; return out;
}
FUNC Normals normal4(u32 id,u32 group,u32 seed) {
    Words u=rnd4(id,group,seed);
    const double v=1.0/4294967296.0, tau=6.283185307179586476925;
    double r1=sqrt(-2.0*log((u.a+0.5)*v)), t1=tau*(u.b+0.5)*v;
    double r2=sqrt(-2.0*log((u.c+0.5)*v)), t2=tau*(u.d+0.5)*v;
    Normals z={r1*cos(t1),r1*sin(t1),r2*cos(t2),r2*sin(t2)};
    return z;
}
FUNC double update(double s,double z,int method) {
    if(s<=0.0) return 0.0;
    double f=pow(s,0.8);
    double next=s+0.00012*s+0.012649110640673518*f*z;
    // 0.5*a*sigma^2*dt*S^(2a-1) = 0.000064 * f^2 / s.
    if(method==1) next+=0.000064*(f*f/s)*(z*z-1.0);
    return next>0.0 ? next : 0.0;
}
FUNC Pair advance(Pair p,double z,int method,int anti) {
    p.p=update(p.p,z,method);
    if(anti) p.m=update(p.m,-z,method);
    return p;
}
FUNC double inverse_cev(double q) {
    // q is terminal squared-Bessel state divided by the time change.
    double y=q/3967.1916251064795;
    return 103.04545339535169*y*y*sqrt(y);
}
FUNC Pair path_pair(u32 id,u32 seed,int method,int anti) {
    Pair p={100.0,100.0};
    if(method==2) {
        // Chi-square(5) mixing variable. The surviving state has conditional
        // noncentral chi-square(2) law with noncentrality x - chi-square(5).
        Normals a=normal4(id,0,seed), b=normal4(id,1,seed);
        double h=3967.1916251064795-(a.a*a.a+a.b*a.b+a.c*a.c+a.d*a.d+b.a*b.a);
        if(h<=0.0) {p.p=0.0; p.m=0.0; return p;}
        double w=sqrt(h), v=b.c*b.c;
        p.p=inverse_cev((w+b.b)*(w+b.b)+v);
        if(anti) p.m=inverse_cev((w-b.b)*(w-b.b)+v);
        return p;
    }
    for(int step=0;step<250;step+=4) {
        Normals z=normal4(id,(u32)(step/4),seed);
        p=advance(p,z.a,method,anti);
        p=advance(p,z.b,method,anti);
        if(step+2<250) {
            p=advance(p,z.c,method,anti);
            p=advance(p,z.d,method,anti);
        }
    }
    return p;
}
#if defined(HW4_CL) || defined(HW4_CUDA)
#if defined(HW4_CL)
__kernel void simulate(__global double* out,u32 offset,u32 seed,int method,int anti,u32 count) {
    u32 i=(u32)get_global_id(0);
#else
extern "C" __global__ void simulate(double* out,u32 offset,u32 seed,int method,int anti,u32 count) {
    u32 i=blockIdx.x*blockDim.x+threadIdx.x;
#endif
    if(i>=count) return;
    Pair p=path_pair(offset+i,seed,method,anti);
    if(anti) {out[2*i]=p.p; out[2*i+1]=p.m;}
    else out[i]=p.p;
}
#endif
#undef FUNC

