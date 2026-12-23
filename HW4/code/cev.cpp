// HW4 Q1(c). Run via Run_HW4.cmd from PowerShell.
// Standalone example from src: .\cev.exe serial 1 1000000 3 2026 0
#ifdef _WIN32
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <dlfcn.h>
#endif
#include "cev_core.h"
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <vector>
using std::string; using std::vector; using std::runtime_error;
using Clock=std::chrono::steady_clock;
static const char* source=nullptr;
static constexpr u32 chunk=65536;
static double seconds(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now()-start).count();
}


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
        if(!dll) throw runtime_error("OpenCL loader missing. Check the NVIDIA driver or use CPU mode.");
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
            throw runtime_error("No OpenCL platform. Check NVIDIA drivers or run CPU mode.");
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
        if(!dev) throw runtime_error("No double-precision NVIDIA OpenCL GPU. Check driver or use CPU mode.");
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
        buffer=clCreateBuffer(ctx,2,2*chunk*sizeof(double),nullptr,&rc);
        check(rc,"Allocate GPU buffer"); arg(0,buffer);
    }
    void run(u32 first,u32 n,double* dst,u32 seed,int method,int anti) {
        arg(2,seed); arg(3,method); arg(4,anti);
        for(u32 k=0;k<n;k+=chunk) {
            u32 count=std::min(n-k,chunk);
            Z grid=count;
            arg(1,first+k); arg(5,count);
            check(clEnqueueNDRangeKernel(queue,kernel,1,nullptr,&grid,nullptr,0,nullptr,nullptr),"OpenCL kernel");
            check(clEnqueueReadBuffer(queue,buffer,1,0,count*(anti+1)*sizeof(double),
                  dst+(anti+1)*k,0,nullptr,nullptr),"OpenCL read");
        }
    }
};

static void cpu_batch(double* dst,u32 start,u32 end,u32 seed,int method,int anti) {
    for(u32 i=start;i<end;i++) {
        Pair p=path_pair(i,seed,method,anti);
        dst[(1+anti)*i]=p.p;
        if(anti) dst[2*i+1]=p.m;
    }
}
struct Stats {
    double sx=0,sy=0,sxx=0,syy=0,sxy=0;
    u32 zeros=0;
};
// Average pair members BEFORE forming second moments.
static Stats trial(u32 n,int method,int anti,u32 seed,int workers,GPU* gpu,vector<double>& s) {
    u32 m=n/(1+anti), cpu=gpu ? (workers ? m/10 : 0u) : m;
    if(workers==1 && !gpu) cpu_batch(s.data(),0,m,seed,method,anti);
    else {
        vector<std::thread> pool;
        try {
            for(int j=0;j<workers;++j)
                pool.emplace_back(cpu_batch,s.data(),u32(uint64_t(cpu)*j/workers),
                     u32(uint64_t(cpu)*(j+1)/workers),seed,method,anti);
            if(gpu) gpu->run(cpu,m-cpu,s.data()+cpu*(1+anti),seed,method,anti);
        } catch(...) {
            for(auto& t:pool) t.join();
            throw;
        }
        for(auto& t:pool) t.join();
    }
    Stats a;
    const double disc=std::exp(-.03);
    for(u32 i=0;i<n;i+=1+anti) {
        double x=0,y=0;
        for(int j=0;j<=anti;++j) {
            double v=s[i+j];
            if(!std::isfinite(v)||v<0) throw runtime_error("Invalid terminal price");
            x+=v; y+=std::max(0.0,v-100.0); a.zeros+=(v==0);
        }
        x=x*disc/(1+anti)-100.0; y=y*disc/(1+anti);
        a.sx+=x; a.sy+=y; a.sxx+=x*x; a.syy+=y*y; a.sxy+=x*y;
    }
    return a;
}
int main(int argc,char** argv) try {
    if(argc!=7) throw runtime_error("usage: cev MODE WORKERS PATHS REPS SEED FIXED");
    string mode=argv[1];
    int workers=std::stoi(argv[2]),reps=std::stoi(argv[4]),fixed=std::stoi(argv[6]);
    u32 n=std::stoul(argv[3]), base=std::stoul(argv[5]);
    std::cout<<std::setprecision(17);
    if(mode=="probe") {
        for(int method=0;method<3;++method)
            for(u32 i=0;i<128;i++) {
                Pair v=path_pair(i,base,method,1);
                std::cout<<v.p<<","<<v.m<<"\n";
            }
        return 0;
    }
    if(mode!="serial" && mode!="cpu" && mode!="gpu" && mode!="hybrid") throw runtime_error("Unknown mode");
    if(n<20||n%20||n>100000000||workers<0||workers>256||reps<1 ||
        (mode=="gpu")!=(workers==0) || (mode=="serial" && workers!=1)) throw runtime_error("Invalid arguments");
    auto init_start=Clock::now();
    GPU gpu; GPU* device=nullptr;
    string code;
    if(mode=="gpu"||mode=="hybrid") {
        std::ifstream f("cev_core.h"); if(!f) throw runtime_error("Run from src with cev_core.h");
        std::ostringstream b; b<<f.rdbuf(); code="#define HW4_CL 1\n"+b.str();
        source=code.c_str(); gpu.init(); device=&gpu;
        vector<double> s(256);
        for(int method=0;method<3;++method) {
            gpu.run(0,128,s.data(),base,method,1);
            for(u32 i=0;i<128;++i) {
                Pair v=path_pair(i,base,method,1);
                if(!(std::abs(v.p-s[2*i])<1e-7 && std::abs(v.m-s[2*i+1])<1e-7))
                    throw runtime_error("OpenCL and CPU path check failed");
            }
        }
    }
    vector<double> terminal(n);
    double setup=seconds(init_start);
    for(int method=0;method<3;++method) for(int anti=0;anti<=1;++anti) {
        auto pre=Clock::now();
        trial(std::min(n,20000u),method,anti,42,workers,device,terminal);
        double warm=seconds(pre);
        for(int j=0;j<reps;++j) {
            u32 seed=base+(fixed?0:j);
            auto t=Clock::now();
            Stats a=trial(n,method,anti,seed,workers,device,terminal);
            double wall=seconds(t);
            double price=a.sy/(n/(1+anti));
            std::cerr<<"C++ "<<mode<<" "<<(method==0?"Euler":method==1?"Milstein":"exact")
                     <<" "<<(anti?"paired":"plain")<<" run "<<j+1<<" C="<<price<<"  "<<wall<<" s\n";
            std::cout<<method<<','<<anti<<','<<j+1<<','<<seed<<','<<wall<<','<<setup<<','<<warm<<','
                     <<a.sx<<','<<a.sy<<','<<a.sxx<<','<<a.syy<<','<<a.sxy<<','<<a.zeros<<std::endl;
        }
    }
    return 0;
} catch(const std::exception& e) {std::cerr<<e.what()<<"\n";return 1;}

