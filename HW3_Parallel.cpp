// HW3 Monte Carlo, C++17: CPU, NVIDIA OpenCL GPU, or both sharing the paths.
// g++ -O3 -march=native -std=c++17 -pthread HW3_Parallel.cpp -o mc10.exe
// Examples: mc10.exe | mc10.exe --threads 1 | mc10.exe --gpu | mc10.exe --hybrid
// Add --quick for 60,000 paths. No workbook, OpenCL SDK or CUDA toolkit needed.
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <exception>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <dlfcn.h>
#endif

using Clock = std::chrono::steady_clock;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using std::cos;
using std::sin;
using std::exp;
using std::sqrt;
using std::log;
using std::string;
using std::vector;
using std::runtime_error;

constexpr double spot=50, rate=0.04, sigma=0.20, years=1;
constexpr int steps=250;
constexpr double dt=years/steps, drift=(rate-sigma*sigma/2)*dt;
const double scale=sigma*sqrt(dt), discount=exp(-rate*years);
constexpr u32 seed=2026;
constexpr int blockSize=1000;
constexpr int gpuBlocks=64;
constexpr std::array<double,2> strikes{50,51};
constexpr std::array<int,4> checkpoints{20000,40000,60000,10000000};

// Counter-based Philox4x32-10 (Salmon et al., SC11). The two counter indices
// are path and group of four shocks. Work scheduling never changes the stream.
// Test vector: https://github.com/DEShawResearch/random123/blob/main/tests/kat_vectors

typedef struct { u32 a,b,c,d; } Words;

static inline Words random4(u32 path, u32 group, u32 key) {
    u32 a=path, b=group, c=0, d=0, second=0;
    for (int round=0; round<10; ++round) {
        u64 left=(u64)a*0xd2511f53u, right=(u64)c*0xcd9e8d57u;
        a=(u32)(right>>32) ^ key ^ b;
        c=(u32)(left>>32) ^ second ^ d;
        b=(u32)right;
        d=(u32)left;
        key+=0x9e3779b9u;
        second+=0xbb67ae85u;
    }
    Words w={a,b,c,d};
    return w;
}

// Two independent standard normals from Box-Muller. Use open-interval uniforms.
static inline double advance2(double s, u32 a, u32 b, double muStep, double volStep) {
    double u=((double)a+0.5)/4294967296.0;
    double v=((double)b+0.5)/4294967296.0;
    double radius=sqrt(-2.0*log(u)), angle=6.2831853071795864769*v;
    s*=exp(muStep+volStep*(radius*cos(angle)));
    s*=exp(muStep+volStep*(radius*sin(angle)));
    return s;
}

static inline double simulatePath(u32 id, u32 key, double start, double muStep,
                                  double volStep, int nSteps) {
    double s=start;
    for (int j=0; j<nSteps; j+=4) {
        Words z=random4(id,(u32)(j/4),key);
        s=advance2(s,z.a,z.b,muStep,volStep);
        if (j+2<nSteps) s=advance2(s,z.c,z.d,muStep,volStep);
    }
    return s;
}

static_assert(steps%2==0, "Box-Muller supplies pairs");
double stock(u32 id) { return simulatePath(id,seed,spot,drift,scale,steps); }
double call(double k) {
    const auto cdf=[](double d) { return 0.5*std::erfc(-d/sqrt(2.0)); };
    double d1=(log(spot/k)+(rate+sigma*sigma/2)*years)/(sigma*sqrt(years));
    return spot*cdf(d1)-k*discount*cdf(d1-sigma*sqrt(years));
}

struct Stats {
    double sum[2]{}, sq[2]{};
    void add(double s) {
        for (int k=0;k<2;++k) {
            double p=discount*std::max(0.0,s-strikes[k]);
            sum[k]+=p; sq[k]+=p*p;
        }
    }
    void merge(const Stats& x) {
        for (int k=0;k<2;++k) { sum[k]+=x.sum[k]; sq[k]+=x.sq[k]; }
    }
};

void tests() {
    auto check=[](bool ok){ if(!ok) throw runtime_error("Numerical self-test failed."); };
    Words w=random4(0,0,0);
    check(w.a==0x6627e8d5u && w.b==0xe169c58du && w.c==0xbc57ac4cu && w.d==0x9b00dbd8u);
    check(std::abs(simulatePath(17,seed,spot,drift,0,steps)-50*exp(0.02))<1e-10);
    check(std::abs(call(50)-4.962526858637219)<1e-10);
    check(std::abs(call(51)-4.462856677501851)<1e-10);
    Stats s; s.add(49); s.add(55);
    check(std::abs(s.sum[0]-5*discount)<1e-11 && std::abs(s.sum[1]-4*discount)<1e-11);
}


// The GPU uses the same formulas in OpenCL C. Keep these two implementations
// in sync. The device checks below also cover a nonzero path offset.
const char* source=R"CL(
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
typedef unsigned int u32;
typedef unsigned long u64;
typedef struct { u32 a,b,c,d; } Words;

static inline Words random4(u32 path, u32 group, u32 key) {
    u32 a=path, b=group, c=0, d=0, second=0;
    for (int round=0; round<10; ++round) {
        u64 left=(u64)a*0xd2511f53u, right=(u64)c*0xcd9e8d57u;
        a=(u32)(right>>32) ^ key ^ b;
        c=(u32)(left>>32) ^ second ^ d;
        b=(u32)right;
        d=(u32)left;
        key+=0x9e3779b9u;
        second+=0xbb67ae85u;
    }
    Words w={a,b,c,d};
    return w;
}

// Two independent standard normals from Box-Muller. Use open-interval uniforms.
static inline double advance2(double s, u32 a, u32 b, double muStep, double volStep) {
    double u=((double)a+0.5)/4294967296.0;
    double v=((double)b+0.5)/4294967296.0;
    double radius=sqrt(-2.0*log(u)), angle=6.2831853071795864769*v;
    s*=exp(muStep+volStep*(radius*cos(angle)));
    s*=exp(muStep+volStep*(radius*sin(angle)));
    return s;
}

static inline double simulatePath(u32 id, u32 key, double start, double muStep,
                                  double volStep, int nSteps) {
    double s=start;
    for (int j=0; j<nSteps; j+=4) {
        Words z=random4(id,(u32)(j/4),key);
        s=advance2(s,z.a,z.b,muStep,volStep);
        if (j+2<nSteps) s=advance2(s,z.c,z.d,muStep,volStep);
    }
    return s;
}

__kernel void simulate(__global double* result, u32 offset, u32 key,
                       double start, double drift, double scale, int steps) {
    u32 i=(u32)get_global_id(0);
    result[i]=simulatePath(offset+i,key,start,drift,scale,steps);
}
)CL";

// Load OpenCL 1.2 entry points at runtime. CPU mode never loads a GPU driver.
// All calls use the 64-bit Windows or Linux ABI.
struct GPU {
    using obj=void*;
    using I=std::int32_t;
    using U=std::uint32_t;
    using Z=std::size_t;
    using Flags=std::uint64_t;
    using Prop=std::intptr_t;
    using Notify=void(*)(const char*,const void*,Z,void*);
    using Done=void(*)(obj,void*);
#ifdef _WIN32
    HMODULE dll=nullptr;
#else
    void* dll=nullptr;
#endif
    obj dev=nullptr, ctx=nullptr, queue=nullptr, program=nullptr, kernel=nullptr, buffer=nullptr;
    I (*clGetPlatformIDs)(U,obj*,U*)=nullptr;
    I (*clGetDeviceIDs)(obj,Flags,U,obj*,U*)=nullptr;
    I (*clGetDeviceInfo)(obj,U,Z,void*,Z*)=nullptr;
    obj (*clCreateContext)(const Prop*,U,const obj*,Notify,void*,I*)=nullptr;
    obj (*clCreateCommandQueue)(obj,obj,Flags,I*)=nullptr;
    obj (*clCreateProgramWithSource)(obj,U,const char**,const Z*,I*)=nullptr;
    I (*clBuildProgram)(obj,U,const obj*,const char*,Done,void*)=nullptr;
    I (*clGetProgramBuildInfo)(obj,obj,U,Z,void*,Z*)=nullptr;
    obj (*clCreateKernel)(obj,const char*,I*)=nullptr;
    obj (*clCreateBuffer)(obj,Flags,Z,void*,I*)=nullptr;
    I (*clSetKernelArg)(obj,U,Z,const void*)=nullptr;
    I (*clEnqueueNDRangeKernel)(obj,obj,U,const Z*,const Z*,const Z*,U,const obj*,obj*)=nullptr;
    I (*clEnqueueReadBuffer)(obj,obj,U,Z,Z,void*,U,const obj*,obj*)=nullptr;
    I (*clReleaseMemObject)(obj)=nullptr;
    I (*clReleaseKernel)(obj)=nullptr;
    I (*clReleaseProgram)(obj)=nullptr;
    I (*clReleaseCommandQueue)(obj)=nullptr;
    I (*clReleaseContext)(obj)=nullptr;

    ~GPU(){
        if(buffer) clReleaseMemObject(buffer);
        if(kernel) clReleaseKernel(kernel);
        if(program) clReleaseProgram(program);
        if(queue) clReleaseCommandQueue(queue);
        if(ctx) clReleaseContext(ctx);
#ifdef _WIN32
        if(dll) FreeLibrary(dll);
#else
        if(dll) dlclose(dll);
#endif
    }
    template<class T> void load(T& f,const char* name){
#ifdef _WIN32
        f=reinterpret_cast<T>(GetProcAddress(dll,name));
#else
        f=reinterpret_cast<T>(dlsym(dll,name));
#endif
        if(!f) throw runtime_error(string("Missing OpenCL function: ")+name);
    }
    static void check(I code,const char* action) {
        if(code!=0) throw runtime_error(string(action)+" (OpenCL "+std::to_string(code)+").");
    }
    string info(obj d,U attr) {
        Z len=0;
        check(clGetDeviceInfo(d,attr,0,nullptr,&len),"Device query");
        vector<char> v(len+1);
        check(clGetDeviceInfo(d,attr,len,v.data(),nullptr),"Device info");
        return v.data();
    }
    template<class T> void arg(U i,const T& val) {
        check(clSetKernelArg(kernel,i,sizeof(T),&val),"Kernel argument");
    }
    void init(){
        if(sizeof(void*)!=8) throw runtime_error("Use a 64-bit compiler for GPU mode.");
#ifdef _WIN32
        // Resolve the driver loader from System32 only, never the Downloads folder.
        dll=LoadLibraryExW(L"OpenCL.dll",nullptr,0x00000800);
#else
        dll=dlopen("libOpenCL.so.1",RTLD_NOW | RTLD_LOCAL);
#endif
        if(!dll) throw runtime_error("OpenCL loader missing. Check the NVIDIA driver or use --cpu.");
#define LOAD(symbol) load(symbol,#symbol)
        LOAD(clGetPlatformIDs); LOAD(clGetDeviceIDs); LOAD(clGetDeviceInfo);
        LOAD(clCreateContext); LOAD(clCreateCommandQueue); LOAD(clCreateProgramWithSource);
        LOAD(clBuildProgram); LOAD(clGetProgramBuildInfo); LOAD(clCreateKernel);
        LOAD(clCreateBuffer); LOAD(clSetKernelArg); LOAD(clEnqueueNDRangeKernel);
        LOAD(clEnqueueReadBuffer); LOAD(clReleaseMemObject); LOAD(clReleaseKernel);
        LOAD(clReleaseProgram); LOAD(clReleaseCommandQueue); LOAD(clReleaseContext);
#undef LOAD
        U count=0;
        if(clGetPlatformIDs(0,nullptr,&count)!=0 || count==0)
            throw runtime_error("No OpenCL platform. Check NVIDIA drivers or run --cpu.");
        vector<obj> platforms(count);
        check(clGetPlatformIDs(count,platforms.data(),nullptr),"Enumerating platforms");
        constexpr Flags gpuType=4; // CL_DEVICE_TYPE_GPU
        for(obj platform:platforms) {
            U nd=0;
            if(clGetDeviceIDs(platform,gpuType,0,nullptr,&nd)!=0 || !nd) continue;
            vector<obj> devices(nd);
            check(clGetDeviceIDs(platform,gpuType,nd,devices.data(),nullptr),"Enumerating GPUs");
            for(obj d:devices) {
                if(info(d,0x102C).find("NVIDIA")!=string::npos &&
                   info(d,0x1030).find("cl_khr_fp64")!=string::npos) {
                    dev=d; break;
                }
            }
            if(dev) break;
        }
        if(!dev) throw runtime_error("No double-precision NVIDIA OpenCL GPU. Check driver or use --cpu.");
        std::cerr<<"GPU: "<<info(dev,0x102B)<<" | building OpenCL kernel...\n";
        I rc=0;
        ctx=clCreateContext(nullptr,1,&dev,nullptr,nullptr,&rc); check(rc,"Create context");
        queue=clCreateCommandQueue(ctx,dev,0,&rc); check(rc,"Create queue");
        program=clCreateProgramWithSource(ctx,1,&source,nullptr,&rc); check(rc,"Create program");
        rc=clBuildProgram(program,1,&dev,"-cl-std=CL1.2",nullptr,nullptr);
        if(rc!=0) {
            Z n=0;
            clGetProgramBuildInfo(program,dev,0x1183,0,nullptr,&n);
            vector<char> out(n+1);
            clGetProgramBuildInfo(program,dev,0x1183,n,out.data(),nullptr);
            throw runtime_error(string("GPU compiler: ")+out.data());
        }
        kernel=clCreateKernel(program,"simulate",&rc); check(rc,"Create kernel");
        buffer=clCreateBuffer(ctx,2,gpuBlocks*blockSize*sizeof(double),nullptr,&rc);
        check(rc,"Allocate GPU buffer");
        arg(0,buffer); arg(2,seed); arg(3,spot); arg(4,drift); arg(5,scale); arg(6,steps);
        vector<double> sample(256);
        for(U offset:{0u,9999744u}) {
            run(offset,sample.size(),sample.data());
            for(U j=0;j<sample.size();++j)
                if(!(std::abs(sample[j]-stock(offset+j))<1e-7))
                    throw runtime_error("GPU path verification failed. Use --cpu.");
        }
        std::cerr<<"512 CPU/GPU terminal values matched within tolerance.\n";
    }
    void run(U offset,Z n,double* result) {
        arg(1,offset);
        check(clEnqueueNDRangeKernel(queue,kernel,1,nullptr,&n,nullptr,0,nullptr,nullptr),"GPU simulation");
        check(clEnqueueReadBuffer(queue,buffer,1,0,n*sizeof(double),result,0,nullptr,nullptr),"GPU read");
    }
};


int main(int argc,char** argv) try {
    int workers=10;
    bool quick=false;
    string mode="cpu";
    for(int i=1;i<argc;++i) {
        string opt=argv[i];
        if(opt=="--gpu") mode="gpu";
        else if(opt=="--cpu") mode="cpu";
        else if(opt=="--hybrid") mode="hybrid";
        else if(opt=="--quick") quick=true;
        else if(opt=="--threads" && i+1<argc) workers=std::stoi(argv[++i]);
        else if(opt=="--help") {
            std::cout<<"mc10 [--cpu | --gpu | --hybrid] [--threads 1..256] [--quick]\n";
            return 0;
        } else throw runtime_error("Unknown or incomplete option: "+opt);
    }
    if(workers<1 || workers>256) throw runtime_error("Choose 1 to 256 CPU threads.");
    if(mode=="gpu") workers=0;
    const int total=quick?60000:10000000;
    const int nblocks=total/blockSize;
    tests();
    std::cerr<<"Tests passed. Mode="<<mode<<", CPU workers="<<workers
             <<", paths="<<total<<", steps="<<steps<<", seed="<<seed<<" (Philox)\n";
    const auto setup=Clock::now();
    std::unique_ptr<GPU> gpu;
    if(mode!="cpu") { gpu=std::make_unique<GPU>(); gpu->init(); }
    vector<Stats> blocks(nblocks);
    std::atomic<int> next{0}, finished{0};
    std::atomic<bool> stop{false};
    int onGPU=0;
    std::exception_ptr gpuError;
    auto cpuWork=[&] {
        while(!stop.load()) {
            int b=next.fetch_add(1);
            if(b>=nblocks) break;
            Stats x;
            for(int i=0;i<blockSize;++i) x.add(stock(b*blockSize+i));
            blocks[b]=x;
            finished.fetch_add(1);
        }
    };
    auto gpuWork=[&] {
        try {
            vector<double> terminals(gpuBlocks*blockSize);
            // Start with a small batch so hybrid mode shares even a short run.
            int batch=8;
            while(!stop.load()) {
                int first=next.fetch_add(batch);
                if(first>=nblocks) break;
                int size=std::min(batch,nblocks-first);
                gpu->run(first*blockSize,size*blockSize,terminals.data());
                for(int j=0;j<size;++j) {
                    Stats x;
                    for(int i=0;i<blockSize;++i) {
                        double s=terminals[j*blockSize+i];
                        if(!std::isfinite(s) || s<=0) throw runtime_error("Invalid GPU result.");
                        x.add(s);
                    }
                    blocks[first+j]=x;
                }
                onGPU+=size*blockSize;
                finished.fetch_add(size);
                batch=gpuBlocks;
            }
        } catch(...) { gpuError=std::current_exception(); stop.store(true); }
    };

    vector<std::thread> pool;
    const auto begin=Clock::now();
    const auto elapsed=[&] { return std::chrono::duration<double>(Clock::now()-begin).count(); };
    pool.reserve(workers+1);
    try {
        if(gpu) pool.emplace_back(gpuWork);
        for(int j=0;j<workers;++j) pool.emplace_back(cpuWork);
    } catch(...) {
        stop.store(true);
        for(auto& t:pool) t.join();
        throw;
    }
    double last=-1;
    while(!stop.load() && finished.load()<nblocks) {
        int done=finished.load();
        double t=elapsed();
        if(t-last>=1.0) {
            std::cerr<<"\r"<<std::fixed<<std::setprecision(1)
                     <<100.0*done/nblocks<<"% | "<<done*blockSize<<" / "<<total
                     <<" | "<<t<<" s elapsed";
            if(done) std::cerr<<" | about "<<t*(nblocks-done)/done<<" s left";
            std::cerr<<"          "<<std::flush;
            last=t;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    for(auto& t:pool) t.join();
    if(gpuError) std::rethrow_exception(gpuError);
    if(finished.load()!=nblocks) throw runtime_error("Incomplete simulation.");
    // Fixed block order keeps floating-point reductions independent of scheduling.
    Stats combined;
    vector<Stats> results;
    for(int j=0;j<nblocks;++j) {
        combined.merge(blocks[j]);
        if((j+1)*blockSize==checkpoints[results.size()]) results.push_back(combined);
    }
    double seconds=elapsed();
    std::cerr<<"\r100% | "<<total<<" paths complete.                                     \n";
    std::cout<<"paths,strike,estimate,std_error,black_scholes,mc_minus_bs\n"
             <<std::fixed<<std::setprecision(10);
    for(size_t j=0;j<results.size();++j) {
        int n=checkpoints[j];
        const Stats& x=results[j];
        for(int k=0;k<2;++k) {
            double m=x.sum[k]/n;
            double se=sqrt((x.sq[k]-m*x.sum[k])/(n-1)/n);
            double bs=call(strikes[k]);
            std::cout<<n<<","<<int(strikes[k])<<","<<m<<","<<se<<","<<bs<<","<<m-bs<<"\n";
        }
    }
    std::cout<<"cpu_paths="<<total-onGPU<<"\ngpu_paths="<<onGPU
             <<"\nsetup_seconds="<<std::chrono::duration<double>(begin-setup).count()
             <<"\nwall_seconds="<<seconds<<"\n";
    return 0;
} catch(const std::exception& e) {
    std::cerr<<"\nError: "<<e.what()<<"\n";
    return 1;
}
