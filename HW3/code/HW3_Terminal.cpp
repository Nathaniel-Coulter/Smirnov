// HW3 Monte Carlo, C++17: CPU, NVIDIA OpenCL GPU, or both sharing the paths.
// g++ -O3 -march=native -std=c++17 -pthread HW3_Terminal.cpp -o terminal.exe
// Examples: terminal.exe | terminal.exe --threads 1 | terminal.exe --gpu | terminal.exe --hybrid
// Add --quick for 60,000 paths. No workbook, OpenCL SDK or CUDA toolkit needed.
#include <filesystem>
#include <fstream>
#include <sstream>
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
#ifndef NOMINMAX
#define NOMINMAX
#endif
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
int steps=1;
double drift;
double scale;
const double discount=exp(-rate*years);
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

// Direct GBM law. Each Box-Muller pair now supplies two separate paths.
static inline void terminalPair(double* dst,u32 a,u32 b,double start,double muT,double sigT) {
    double radius=sqrt(-2.0*log(((double)a+0.5)/4294967296.0));
    double angle=6.2831853071795864769*((double)b+0.5)/4294967296.0;
    dst[0]=start*exp(muT+sigT*(radius*cos(angle)));
    dst[1]=start*exp(muT+sigT*(radius*sin(angle)));
}
static inline void terminal4(double* dst,u32 first,u32 key,double start,double muT,double sigT) {
    Words z=random4(first/4,0,key);
    terminalPair(dst,z.a,z.b,start,muT,sigT);
    terminalPair(dst+2,z.c,z.d,start,muT,sigT);
}


double stock(u32 id) { if(steps==250) return simulatePath(id,seed,spot,drift,scale,steps);
    double v[4]; terminal4(v,id-id%4,seed,spot,drift,scale); return v[id%4]; }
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
    check(std::abs(simulatePath(17,seed,spot,0.02/250,0,250)-50*exp(0.02))<1e-10);
    double v[4]; terminal4(v,0,seed,spot,0.02,0);
    for(double x:v) check(std::abs(x-50*exp(0.02))<1e-10);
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

// Direct GBM law. Each Box-Muller pair now supplies two separate paths.
static inline void terminalPair(double* dst,u32 a,u32 b,double start,double muT,double sigT) {
    double radius=sqrt(-2.0*log(((double)a+0.5)/4294967296.0));
    double angle=6.2831853071795864769*((double)b+0.5)/4294967296.0;
    dst[0]=start*exp(muT+sigT*(radius*cos(angle)));
    dst[1]=start*exp(muT+sigT*(radius*sin(angle)));
}
static inline void terminal4(double* dst,u32 first,u32 key,double start,double muT,double sigT) {
    Words z=random4(first/4,0,key);
    terminalPair(dst,z.a,z.b,start,muT,sigT);
    terminalPair(dst+2,z.c,z.d,start,muT,sigT);
}

__kernel void simulate(__global double* result, u32 offset, u32 key,
                       double start, double drift, double scale, int steps) {
    u32 i=(u32)get_global_id(0);
    if(steps==1) {
        double v[4]; terminal4(v,offset+4*i,key,start,drift,scale);
        for(int j=0;j<4;++j) result[4*i+j]=v[j];
    } else result[i]=simulatePath(offset+i,key,start,drift,scale,steps);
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
    string name;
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
        name=info(dev,0x102B);
        std::cerr<<"GPU: "<<name<<" | building OpenCL kernel...\n";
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
        if(n%4 || offset%4) throw runtime_error("Unaligned GPU batch.");
        Z tasks=steps==1 ? n/4 : n;
        arg(1,offset);
        check(clEnqueueNDRangeKernel(queue,kernel,1,nullptr,&tasks,nullptr,0,nullptr,nullptr),"GPU simulation");
        check(clEnqueueReadBuffer(queue,buffer,1,0,n*sizeof(double),result,0,nullptr,nullptr),"GPU read");
    }
};

struct Trial { vector<Stats> values; int onGPU; double seconds; };
Trial simulate(int workers,int total,GPU* gpu) {
    const int nblocks=total/blockSize;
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
            if(steps==1) {
                for(int i=0;i<blockSize;i+=4) {
                    double v[4];
                    terminal4(v,b*blockSize+i,seed,spot,drift,scale);
                    for(double y:v) x.add(y);
                }
            } else for(int i=0;i<blockSize;++i) x.add(stock(b*blockSize+i));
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
    return {results,onGPU,elapsed()};
}

int main(int argc,char** argv) try {
    namespace fs=std::filesystem;
    int workers=10,repeat=3,total=10000000;
    string mode="cpu";
    fs::path out=fs::absolute(argv[0]).parent_path().parent_path()/"outputs";
    for(int i=1;i<argc;++i) {
        string opt=argv[i];
        if(opt=="--gpu") mode="gpu";
        else if(opt=="--cpu") mode="cpu";
        else if(opt=="--hybrid") mode="hybrid";
        else if(opt=="--quick") total=60000;
        else if(opt=="--threads" && i+1<argc) workers=std::stoi(argv[++i]);
        else if(opt=="--steps" && i+1<argc) steps=std::stoi(argv[++i]);
        else if(opt=="--repeat" && i+1<argc) repeat=std::stoi(argv[++i]);
        else if(opt=="--out" && i+1<argc) out=argv[++i];
        else if(opt=="--help") {
            std::cout<<"terminal [--cpu | --gpu | --hybrid] [--threads 10] [--repeat 3]"
                     <<" [--steps 1|250] [--out DIRECTORY] [--quick]\n";
            return 0;
        } else throw runtime_error("Unknown or incomplete option: "+opt);
    }
    if(workers<1 || workers>256 || repeat<1 || repeat>100 || (steps!=1 && steps!=250))
        throw runtime_error("Choose 1..256 threads, 1..100 repeats and either 1 or 250 steps.");
    if(mode=="gpu") workers=0;
    drift=(rate-sigma*sigma/2)*years/steps;
    scale=sigma*sqrt(years/steps);
    fs::create_directories(out);
    std::cout<<"C++ "<<steps<<" step(s), "<<mode<<", "<<workers<<" CPU workers, "
             <<total<<" paths, Philox seed "<<seed<<"\n"<<std::flush;
    auto start=Clock::now();
    tests();
    std::unique_ptr<GPU> gpu;
    if(mode!="cpu") { gpu=std::make_unique<GPU>(); gpu->init(); }
    simulate(workers,60000,gpu.get());
    double setup=std::chrono::duration<double>(Clock::now()-start).count();
    auto stamp=std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    string tag="cpp_"+std::to_string(steps)+"_"+mode+"_"+std::to_string(workers)
        +"_"+std::to_string(stamp);
    const string common="session,run,language,steps,mode,threads,total_paths,seed,";
    std::ostringstream timing,prices;
    timing<<std::setprecision(16)<<common
          <<"rng,cpu_paths,gpu_paths,setup_seconds,wall_seconds,paths_per_second,version,numpy,cupy,gpu_name\n";
    prices<<std::setprecision(16)<<common<<"paths,strike,estimate,std_error,black_scholes,mc_minus_bs,ci_low,ci_high\n";
    vector<double> times;
    for(int r=1;r<=repeat;++r) {
        std::cout<<"Starting timed run "<<r<<"/"<<repeat<<"\n"<<std::flush;
        Trial tr=simulate(workers,total,gpu.get());
        times.push_back(tr.seconds);
        std::ostringstream row;
        row<<tag<<","<<r<<",cpp,"<<steps<<","<<mode<<","<<workers<<","<<total<<","<<seed<<",";
        timing<<row.str()<<"Philox,"<<total-tr.onGPU<<","<<tr.onGPU<<","<<setup<<","
              <<tr.seconds<<","<<total/tr.seconds<<",\"GCC "<<__VERSION__<<"\",,,\""
              <<(gpu?gpu->name:"")<<"\"\n";
        std::cout<<std::fixed<<std::setprecision(6)<<tr.seconds<<" s | "
                 <<std::setprecision(0)<<total/tr.seconds<<" paths/s | CPU "<<total-tr.onGPU
                 <<" GPU "<<tr.onGPU<<"\n";
        for(size_t j=0;j<tr.values.size();++j) {
            int n=checkpoints[j]; const Stats& x=tr.values[j];
            for(int k=0;k<2;++k) {
                double m=x.sum[k]/n;
                double se=sqrt((x.sq[k]-m*x.sum[k])/(n-1)/n);
                if(!(std::isfinite(m) && std::isfinite(se) && m>0 && se>0))
                    throw runtime_error("Invalid simulation estimate.");
                double bs=call(strikes[k]);
                prices<<row.str()<<n<<","<<int(strikes[k])<<","<<m<<","<<se<<","<<bs
                      <<","<<m-bs<<","<<m-1.96*se<<","<<m+1.96*se<<"\n";
                if(r==1 || n==total) std::cout<<"  "<<n<<" K="<<int(strikes[k])<<std::setprecision(9)
                    <<" price="<<m<<" SE="<<se<<" BS="<<bs<<"\n";
            }
        }
    }
    auto save=[&](const string& suffix,const string& data){
        auto path=out/(tag+suffix+".csv");
        if(fs::exists(path)) throw runtime_error("Output name already exists.");
        std::ofstream f(path);
        f<<data; f.close();
        if(!f) throw runtime_error("Cannot write "+path.string());
        std::cout<<path<<"\n";
    };
    save("_timing",timing.str());
    save("_prices",prices.str());
    std::sort(times.begin(),times.end());
    std::cout<<"Median "<<(times[(repeat-1)/2]+times[repeat/2])/2
             <<" s | setup and warm-up "<<setup<<" s\n";
    return 0;
} catch(const std::exception& e) {
    std::cerr<<"Error: "<<e.what()<<"\n";
    return 1;
}
