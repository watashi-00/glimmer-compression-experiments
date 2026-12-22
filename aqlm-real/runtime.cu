// AQLM 2x8 decode runtime for Muse Glimmer 1.5 30B (text tower).
// LUT matvec: per matrix, precompute T[g][m][c] = dot(cb[m][c], x_scaled[g*8..g*8+7])
// then y[r] = scale[r] * sum_g T[g][0][code0] + T[g][1][code1].
// x_scaled = x / sqrt(h) folds diagonal-Hessian weighting into the input.
// Split: first n_cpu layers on CPU (OpenMP), rest + lm_head on GPU. One transfer/token.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>
#include <algorithm>
#include <omp.h>
#include <immintrin.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

static std::string DIR;
static void die(const char* m){fprintf(stderr,"ERR %s\n",m);exit(1);}
#define CK(x) do{auto e=(x); if(e!=cudaSuccess){fprintf(stderr,"CUDA %s %s\n",#x,cudaGetErrorString(e));exit(1);}}while(0)

static std::vector<uint8_t> readfile(const std::string& p){
    FILE* f=fopen(p.c_str(),"rb"); if(!f) die(p.c_str());
    fseek(f,0,SEEK_END); long n=ftell(f); fseek(f,0,SEEK_SET);
    std::vector<uint8_t> b(n); if(fread(b.data(),1,n,f)!=(size_t)n) die("read");
    fclose(f); return b;
}
static float f16tof(uint16_t h){ return __half2float(*( __half*)&h); }

struct Linear{
    int out=0,in=0,groups=0; bool gpu=false;
    uint8_t* codes=nullptr;          // host or device
    float cb[2][256][8];
    float cbT[2][8][256];
    float* scale=nullptr;            // host or device
    float* hinv=nullptr;             // 1/sqrt(h), host or device
    float* lut=nullptr;              // groups*2*256
    float* dcb=nullptr;              // device codebooks
};
static Linear load_linear(const std::string& prefix,int out_full,int in,bool gpu,int row0=0,int row1=-1){
    if(row1<0) row1=out_full;
    int out=row1-row0;
    Linear L; L.out=out; L.in=in; L.groups=in/8; L.gpu=gpu;
    auto codes=readfile(DIR+"/"+prefix+"_codes.u8");
    auto cb=readfile(DIR+"/"+prefix+"_cb.f16");
    auto sc=readfile(DIR+"/"+prefix+"_scale.f16");
    auto h=readfile(DIR+"/"+prefix+"_h.f32");
    if((int)codes.size()!=out_full*L.groups*2) die(("codes size "+prefix).c_str());
    uint16_t* cbh=(uint16_t*)cb.data();
    for(int m=0;m<2;m++)for(int c=0;c<256;c++)for(int j=0;j<8;j++){
        L.cb[m][c][j]=f16tof(cbh[(m*256+c)*8+j]);
        L.cbT[m][j][c]=L.cb[m][c][j];
    }
    std::vector<float> scale(out),hinv(in);
    uint16_t* sch=(uint16_t*)sc.data();
    for(int i=0;i<out;i++) scale[i]=f16tof(sch[row0+i]);
    float* hf=(float*)h.data();
    for(int i=0;i<in;i++) hinv[i]=1.0f/sqrtf(hf[i]);
    if(gpu){
        std::vector<uint8_t> tc((size_t)out*L.groups*2);
        for(int r=0;r<out;r++)for(int g=0;g<L.groups;g++)for(int m=0;m<2;m++)
            tc[((size_t)g*out+r)*2+m]=codes[((size_t)(row0+r)*L.groups+g)*2+m];
        CK(cudaMalloc(&L.codes,tc.size())); CK(cudaMemcpy(L.codes,tc.data(),tc.size(),cudaMemcpyHostToDevice));
        CK(cudaMalloc(&L.scale,out*4)); CK(cudaMemcpy(L.scale,scale.data(),out*4,cudaMemcpyHostToDevice));
        CK(cudaMalloc(&L.hinv,in*4)); CK(cudaMemcpy(L.hinv,hinv.data(),in*4,cudaMemcpyHostToDevice));
        CK(cudaMalloc(&L.dcb,sizeof(L.cb))); CK(cudaMemcpy(L.dcb,L.cbT,sizeof(L.cbT),cudaMemcpyHostToDevice));
        static float* shared_lut=nullptr;
        if(!shared_lut) CK(cudaMalloc(&shared_lut,(size_t)2496*512*4));
        L.lut=shared_lut;
    }else{
        L.codes=(uint8_t*)malloc((size_t)out*L.groups*2);
        memcpy(L.codes,codes.data()+(size_t)row0*L.groups*2,(size_t)out*L.groups*2);
        L.scale=(float*)malloc(out*4); memcpy(L.scale,scale.data(),out*4);
        L.hinv=(float*)malloc(in*4); memcpy(L.hinv,hinv.data(),in*4);
        static float* shared_lut_cpu=nullptr;
        if(!shared_lut_cpu) shared_lut_cpu=(float*)malloc((size_t)2496*512*4);
        L.lut=shared_lut_cpu;
    }
    return L;
}
// CPU matvec
static void matvec_cpu(const Linear& L,const float* x,float* y){
    int G=L.groups;
    for(int r=0;r<L.out;r++) y[r]=0;
    const int CH=256;
    #pragma omp parallel
    {
        for(int g0=0;g0<G;g0+=CH){
            int g1=std::min(G,g0+CH);
            #pragma omp for schedule(static)
            for(int g=g0;g<g1;g++){
                float xs[8]; for(int j=0;j<8;j++) xs[j]=x[g*8+j]*L.hinv[g*8+j];
                for(int m=0;m<2;m++){
                    float* T=L.lut+((size_t)(g-g0)*2+m)*256;
                    for(int c=0;c<256;c+=8){
                        __m256 acc=_mm256_setzero_ps();
                        for(int j=0;j<8;j++)
                            acc=_mm256_fmadd_ps(_mm256_loadu_ps(&L.cbT[m][j][c]),
                                                _mm256_set1_ps(xs[j]),acc);
                        _mm256_storeu_ps(&T[c],acc);
                    }
                }
            }
            #pragma omp for schedule(static)
            for(int r=0;r<L.out;r++){
                const uint8_t* codes=L.codes+(size_t)r*G*2+g0*2;
                float s0=0,s1=0,s2=0,s3=0;
                int g=g0;
                for(;g+3<g1;g+=4){
                    const float* T=L.lut+(size_t)(g-g0)*512;
                    s0+=T[codes[(g-g0)*2]]+T[256+codes[(g-g0)*2+1]];
                    s1+=T[512+codes[(g-g0+1)*2]]+T[768+codes[(g-g0+1)*2+1]];
                    s2+=T[1024+codes[(g-g0+2)*2]]+T[1280+codes[(g-g0+2)*2+1]];
                    s3+=T[1536+codes[(g-g0+3)*2]]+T[1792+codes[(g-g0+3)*2+1]];
                }
                for(;g<g1;g++){
                    const float* T=L.lut+(size_t)(g-g0)*512;
                    s0+=T[codes[(g-g0)*2]]+T[256+codes[(g-g0)*2+1]];
                }
                y[r]+=(s0+s1)+(s2+s3);
            }
        }
        #pragma omp for schedule(static)
        for(int r=0;r<L.out;r++) y[r]*=L.scale[r];
    }
}
// GPU kernels
// LUT build: block per (g,m), thread per code c; cbT[m][j][c] coalesced
__global__ void lut_kernel(const float* __restrict__ cbT,const float* __restrict__ x,
                           const float* __restrict__ hinv,float* __restrict__ lut,int G){
    int gm=blockIdx.x; int g=gm/2, m=gm%2, c=threadIdx.x;
    float xs[8];
    #pragma unroll
    for(int j=0;j<8;j++) xs[j]=x[g*8+j]*hinv[g*8+j];
    float s=0;
    #pragma unroll
    for(int j=0;j<8;j++) s+=cbT[(m*8+j)*256+c]*xs[j];
    lut[gm*256+c]=s;
}
// matvec: block = 256 rows, LUT chunk of 16 groups in shared, codes transposed [g][out][2]
__global__ void matvec_kernel(const uint8_t* __restrict__ codes,const float* __restrict__ lut,
                              const float* __restrict__ scale,float* __restrict__ y,int out,int G){
    __shared__ float sl[8*512];
    int r=blockIdx.x*256+threadIdx.x;
    float acc=0;
    for(int g0=0;g0<G;g0+=8){
        int gn=min(8,G-g0);
        for(int i=threadIdx.x;i<gn*512;i+=256) sl[i]=lut[(size_t)g0*512+i];
        __syncthreads();
        if(r<out){
            for(int g=0;g<gn;g++){
                const uint8_t* cd=codes+((size_t)(g0+g)*out+r)*2;
                const float* T=sl+g*512;
                acc+=T[cd[0]]+T[256+cd[1]];
            }
        }
        __syncthreads();
    }
    if(r<out) y[r]=acc*scale[r];
}
static void matvec_gpu(const Linear& L,const float* x,float* y){
    lut_kernel<<<L.groups*2,256>>>(L.dcb,x,L.hinv,L.lut,L.groups);
    matvec_kernel<<<(L.out+255)/256,256>>>(L.codes,L.lut,L.scale,y,L.out,L.groups);
}
__global__ void rmsnorm_kernel(const float* x,const float* w,float* y,int n,float eps){
    __shared__ float sh[256];
    float s=0; for(int i=threadIdx.x;i<n;i+=blockDim.x) s+=x[i]*x[i];
    sh[threadIdx.x]=s; __syncthreads();
    for(int k=128;k>0;k>>=1){ if(threadIdx.x<k) sh[threadIdx.x]+=sh[threadIdx.x+k]; __syncthreads(); }
    float inv=rsqrtf(sh[0]/n+eps);
    for(int i=threadIdx.x;i<n;i+=blockDim.x) y[i]=x[i]*inv*(w?w[i]:1.0f);
}
__global__ void add_kernel(const float* a,const float* b,float* y,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n) y[i]=a[i]+b[i];
}
__global__ void swiglu_kernel(const float* gate,const float* up,float* y,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n){float g=gate[i]; y[i]=(g/(1.0f+expf(-g)))*up[i];}
}
__global__ void sigmoid_mul_kernel(float* att,const float* gate,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n) att[i]*=1.0f/(1.0f+expf(-gate[i]));
}
// qk norm + rope (rotate_half) in-place for Q [32,128], K [2,128]
__global__ void qk_kernel(float* Q,float* K,int pos,int rope){
    __shared__ float sh[128];
    int head=blockIdx.x; // 0..31 for Q, use separate launch for K via offset trick below
    float* v=Q+head*128;
    float s=0; for(int i=threadIdx.x;i<128;i+=blockDim.x) s+=v[i]*v[i];
    sh[threadIdx.x]=s; __syncthreads();
    for(int k=64;k>0;k>>=1){ if(threadIdx.x<k) sh[threadIdx.x]+=sh[threadIdx.x+k]; __syncthreads(); }
    float inv=rsqrtf(sh[0]/128+1e-5f)*3.87f;
    __shared__ float buf[128];
    for(int i=threadIdx.x;i<128;i+=blockDim.x) buf[i]=v[i]*inv;
    __syncthreads();
    if(rope){
        for(int i=threadIdx.x;i<64;i+=blockDim.x){
            float freq=powf(500000.0f,-(2.0f*i)/128.0f);
            float ang=pos*freq, c=cosf(ang), sn=sinf(ang);
            float a=buf[i], b=buf[i+64];
            v[i]=a*c-b*sn; v[i+64]=b*c+a*sn;
        }
    }else{
        for(int i=threadIdx.x;i<128;i+=blockDim.x) v[i]=buf[i];
    }
}
__global__ void k_kernel(float* K,int pos,int rope){
    __shared__ float sh[128]; __shared__ float buf[128];
    float* v=K+blockIdx.x*128;
    float s=0; for(int i=threadIdx.x;i<128;i+=blockDim.x) s+=v[i]*v[i];
    sh[threadIdx.x]=s; __syncthreads();
    for(int k=64;k>0;k>>=1){ if(threadIdx.x<k) sh[threadIdx.x]+=sh[threadIdx.x+k]; __syncthreads(); }
    float inv=rsqrtf(sh[0]/128+1e-5f);
    for(int i=threadIdx.x;i<128;i+=blockDim.x) buf[i]=v[i]*inv;
    __syncthreads();
    if(rope){
        for(int i=threadIdx.x;i<64;i+=blockDim.x){
            float freq=powf(500000.0f,-(2.0f*i)/128.0f);
            float ang=pos*freq, c=cosf(ang), sn=sinf(ang);
            float a=buf[i], b=buf[i+64];
            v[i]=a*c-b*sn; v[i+64]=b*c+a*sn;
        }
    }else for(int i=threadIdx.x;i<128;i+=blockDim.x) v[i]=buf[i];
}
// attention decode: Q[32,128], Kcache/Vcache fp16 [2,ctx,128], out[4096]
__global__ void attn_kernel(const float* Q,const __half* Kc,const __half* Vc,float* out,
                            int ctx,int t0,int t1){ // attend positions [t0,t1]
    int head=blockIdx.x; int kv=head/16;
    const float* q=Q+head*128;
    __shared__ float scores[4096];
    int T=t1-t0+1;
    for(int t=threadIdx.x;t<T;t+=blockDim.x){
        const __half* k=Kc+((size_t)kv*ctx+(t0+t))*128;
        float s=0; for(int j=0;j<128;j++) s+=q[j]*__half2float(k[j]);
        scores[t]=s*0.08838834764831845f; // 1/sqrt(128)
    }
    __syncthreads();
    __shared__ float mx,den;
    if(threadIdx.x==0){
        float m=-1e30f; for(int t=0;t<T;t++) m=fmaxf(m,scores[t]);
        float d=0; for(int t=0;t<T;t++){scores[t]=expf(scores[t]-m); d+=scores[t];}
        mx=m; den=d;
    }
    __syncthreads();
    for(int j=threadIdx.x;j<128;j+=blockDim.x){
        float s=0;
        for(int t=0;t<T;t++){
            const __half* v=Vc+((size_t)kv*ctx+(t0+t))*128;
            s+=scores[t]*__half2float(v[j]);
        }
        out[head*128+j]=s/den;
    }
}
__global__ void store_kv_kernel(const float* K,const float* V,__half* Kc,__half* Vc,int ctx,int pos){
    int i=blockIdx.x*blockDim.x+threadIdx.x; // kv*128+j
    if(i>=256) return;
    int kv=i/128,j=i%128;
    Kc[((size_t)kv*ctx+pos)*128+j]=__float2half(K[i]);
    Vc[((size_t)kv*ctx+pos)*128+j]=__float2half(V[i]);
}

struct Layer{
    Linear q,k,v,attngate,o,gate,up,down,gate_c,up_c,down_c,q_c,attngate_c,o_c;
    float *n1,*n2,*n3,*n4; // norms host or device
    __half *Kc=nullptr,*Vc=nullptr;      // gpu kv
    std::vector<float> Kc_cpu,Vc_cpu;    // cpu kv [2,ctx,128]
};
static const int H=6656, FF=19968, VOCAB=202048, NL=52;
static int CTX=2048, NCPU=10;
static double SPLIT=0; static int CHUNK512=0; static int FF_CPU=0, H_CPU=0, Q_CPU=0;

static float* load_norm(const std::string& p,bool gpu){
    auto b=readfile(p); float* f=(float*)b.data();
    if(gpu){ float* d; CK(cudaMalloc(&d,H*4)); CK(cudaMemcpy(d,f,H*4,cudaMemcpyHostToDevice)); return d; }
    float* m=(float*)malloc(H*4); memcpy(m,f,H*4); return m;
}
static void rmsnorm_cpu(const float* x,const float* w,float* y,int n,float eps){
    double s=0; for(int i=0;i<n;i++) s+=(double)x[i]*x[i];
    float inv=1.0f/sqrtf((float)(s/n)+eps);
    for(int i=0;i<n;i++) y[i]=x[i]*inv*(w?w[i]:1.0f);
}

int main(int argc,char** argv){
    DIR=argv[1];
    std::string mode=argv[2];
    std::vector<int> ids;
    int gen_n=0;
    for(int i=3;i<argc;i++){
        std::string a=argv[i];
        if(a=="--cpu-layers") NCPU=atoi(argv[++i]);
        else if(a=="--ctx") CTX=atoi(argv[++i]);
        else if(a=="--gen") gen_n=atoi(argv[++i]);
        else if(a=="--split") SPLIT=atof(argv[++i]);
        else if(a=="--chunk512") CHUNK512=1;
        else if(a=="--ids"){ FILE* f=fopen(argv[++i],"r"); int v; while(fscanf(f,"%d",&v)==1) ids.push_back(v); fclose(f); }
    }
    double t_load0=omp_get_wtime();
    // embed int8
    auto embed=readfile(DIR+"/embed.bin");
    auto emb_sc=readfile(DIR+"/embed_scale.f32");
    float* emb_scale=(float*)emb_sc.data();
    std::vector<Layer> layers(NL);
    if(SPLIT>0){ NCPU=0; FF_CPU=(int)(FF*SPLIT/8)*8; H_CPU=(int)(H*SPLIT/8)*8; Q_CPU=(int)(4096*SPLIT/128)*128;
        fprintf(stderr,"split FF_CPU=%d H_CPU=%d\n",FF_CPU,H_CPU); }
    for(int il=0;il<NL;il++){
        bool gpu=SPLIT>0?true:il>=NCPU;
        char p[16]; snprintf(p,16,"l%02d_",il);
        std::string pre=p;
        Layer& L=layers[il];
        if(SPLIT>0){
            L.q=load_linear(pre+"q",4096,H,true,Q_CPU,4096);
            L.q_c=load_linear(pre+"q",4096,H,false,0,Q_CPU);
            L.k=load_linear(pre+"k",256,H,true);
            L.v=load_linear(pre+"v",256,H,true);
            L.attngate=load_linear(pre+"attngate",4096,H,true,Q_CPU,4096);
            L.attngate_c=load_linear(pre+"attngate",4096,H,false,0,Q_CPU);
            L.o=load_linear(pre+"o",H,4096,true,H_CPU,H);
            L.o_c=load_linear(pre+"o",H,4096,false,0,H_CPU);
        }else{
            L.q=load_linear(pre+"q",4096,H,gpu);
            L.k=load_linear(pre+"k",256,H,gpu);
            L.v=load_linear(pre+"v",256,H,gpu);
            L.attngate=load_linear(pre+"attngate",4096,H,gpu);
            L.o=load_linear(pre+"o",H,4096,gpu);
        }
        if(SPLIT>0){
            L.gate=load_linear(pre+"gate",FF,H,true,FF_CPU,FF);
            L.up=load_linear(pre+"up",FF,H,true,FF_CPU,FF);
            L.down=load_linear(pre+"down",H,FF,true,H_CPU,H);
            L.gate_c=load_linear(pre+"gate",FF,H,false,0,FF_CPU);
            L.up_c=load_linear(pre+"up",FF,H,false,0,FF_CPU);
            L.down_c=load_linear(pre+"down",H,FF,false,0,H_CPU);
        }else{
            L.gate=load_linear(pre+"gate",FF,H,gpu);
            L.up=load_linear(pre+"up",FF,H,gpu);
            L.down=load_linear(pre+"down",H,FF,gpu);
        }
        L.n1=load_norm(DIR+"/"+pre+"input_layernorm.f32",gpu);
        L.n2=load_norm(DIR+"/"+pre+"post_attention_layernorm.f32",gpu);
        L.n3=load_norm(DIR+"/"+pre+"pre_feedforward_layernorm.f32",gpu);
        L.n4=load_norm(DIR+"/"+pre+"post_feedforward_layernorm.f32",gpu);
        if(gpu){
            size_t kv=(size_t)2*CTX*128*sizeof(__half);
            CK(cudaMalloc(&L.Kc,kv)); CK(cudaMalloc(&L.Vc,kv));
        }else{
            L.Kc_cpu.assign((size_t)2*CTX*128,0); L.Vc_cpu.assign((size_t)2*CTX*128,0);
        }
    }
    Linear lm=load_linear("lm_head",VOCAB,H,true);
    float* final_norm=load_norm(DIR+"/final_norm.f32",true);
    size_t freeb,totalb; cudaMemGetInfo(&freeb,&totalb);
    fprintf(stderr,"loaded in %.1fs cpu_layers=%d ctx=%d vram_used=%.2fGB\n",
            omp_get_wtime()-t_load0,NCPU,CTX,(totalb-freeb)/1e9);
    // buffers
    std::vector<float> h(H),inp(H),xn(H),q(4096),k(256),v(256),gate(4096),att(4096),cur(H),ffn_inp(H),g1(FF),u1(FF),sw(FF);
    float *dh,*dinp,*dxn,*dq,*dk,*dv,*dgate,*datt,*dcur,*dffn,*dg1,*du1,*dsw,*dlogits;
    auto alloc=[&](float** p,int n){CK(cudaMalloc(p,(size_t)n*4));};
    alloc(&dh,H);alloc(&dinp,H);alloc(&dxn,H);alloc(&dq,4096);alloc(&dk,256);alloc(&dv,256);
    alloc(&dgate,4096);alloc(&datt,4096);alloc(&dcur,H);alloc(&dffn,H);alloc(&dg1,FF);alloc(&du1,FF);alloc(&dsw,FF);
    alloc(&dlogits,VOCAB);
    std::vector<float> logits(VOCAB);

    double prof_cpu=0,prof_gpu=0; int prof_n=0;
    auto forward=[&](int token,int pos)->const std::vector<float>&{
        double _t0=omp_get_wtime();
        const int8_t* erow=(const int8_t*)embed.data()+(size_t)token*H;
        float es=emb_scale[token];
        for(int i=0;i<H;i++) h[i]=erow[i]*es;
        rmsnorm_cpu(h.data(),nullptr,h.data(),H,1e-5f);
        for(int il=0;il<NCPU;il++){
            Layer& L=layers[il]; inp=h;
            rmsnorm_cpu(h.data(),L.n1,xn.data(),H,1e-5f);
            matvec_cpu(L.q,xn.data(),q.data());
            matvec_cpu(L.k,xn.data(),k.data());
            matvec_cpu(L.v,xn.data(),v.data());
            matvec_cpu(L.attngate,xn.data(),gate.data());
            bool swa=(il%4!=3);
            // qk norm + rope
            for(int head=0;head<32;head++){
                float* qh=&q[head*128]; double s=0; for(int j=0;j<128;j++)s+=(double)qh[j]*qh[j];
                float inv=3.87f/sqrtf((float)(s/128)+1e-5f);
                float buf[128]; for(int j=0;j<128;j++)buf[j]=qh[j]*inv;
                if(swa) for(int j=0;j<64;j++){
                    float ang=pos*powf(500000.0f,-(2.0f*j)/128.0f),c=cosf(ang),sn=sinf(ang);
                    qh[j]=buf[j]*c-buf[j+64]*sn; qh[j+64]=buf[j+64]*c+buf[j]*sn;
                } else memcpy(qh,buf,512);
            }
            for(int head=0;head<2;head++){
                float* kh=&k[head*128]; double s=0; for(int j=0;j<128;j++)s+=(double)kh[j]*kh[j];
                float inv=1.0f/sqrtf((float)(s/128)+1e-5f);
                float buf[128]; for(int j=0;j<128;j++)buf[j]=kh[j]*inv;
                if(swa) for(int j=0;j<64;j++){
                    float ang=pos*powf(500000.0f,-(2.0f*j)/128.0f),c=cosf(ang),sn=sinf(ang);
                    kh[j]=buf[j]*c-buf[j+64]*sn; kh[j+64]=buf[j+64]*c+buf[j]*sn;
                } else memcpy(kh,buf,512);
            }
            for(int kv=0;kv<2;kv++)for(int j=0;j<128;j++){
                L.Kc_cpu[((size_t)kv*CTX+pos)*128+j]=k[kv*128+j];
                L.Vc_cpu[((size_t)kv*CTX+pos)*128+j]=v[kv*128+j];
            }
            int t0=swa?std::max(0,pos-2047):0;
            #pragma omp parallel for schedule(static)
            for(int head=0;head<32;head++){
                int kv=head/16; float* qh=&q[head*128];
                int T=pos-t0+1; std::vector<float> sc(T);
                float mx=-1e30f;
                for(int t=0;t<T;t++){
                    const float* kk=&L.Kc_cpu[((size_t)kv*CTX+t0+t)*128];
                    float s=0; for(int j=0;j<128;j++)s+=qh[j]*kk[j];
                    sc[t]=s*0.08838834764831845f; mx=std::max(mx,sc[t]);
                }
                float den=0; for(int t=0;t<T;t++){sc[t]=expf(sc[t]-mx);den+=sc[t];}
                float* o=&att[head*128]; for(int j=0;j<128;j++)o[j]=0;
                for(int t=0;t<T;t++){
                    const float* vv=&L.Vc_cpu[((size_t)kv*CTX+t0+t)*128];
                    float w=sc[t]/den; for(int j=0;j<128;j++)o[j]+=w*vv[j];
                }
            }
            for(int i=0;i<4096;i++) att[i]*=1.0f/(1.0f+expf(-gate[i]));
            matvec_cpu(L.o,att.data(),cur.data());
            rmsnorm_cpu(cur.data(),L.n2,cur.data(),H,1e-8f);
            for(int i=0;i<H;i++) ffn_inp[i]=cur[i]+inp[i];
            rmsnorm_cpu(ffn_inp.data(),L.n3,xn.data(),H,1e-5f);
            matvec_cpu(L.gate,xn.data(),g1.data());
            matvec_cpu(L.up,xn.data(),u1.data());
            for(int i=0;i<FF;i++){float g=g1[i]; sw[i]=(g/(1.0f+expf(-g)))*u1[i];}
            matvec_cpu(L.down,sw.data(),cur.data());
            rmsnorm_cpu(cur.data(),L.n4,cur.data(),H,1e-8f);
            for(int i=0;i<H;i++) h[i]=cur[i]+ffn_inp[i];
        }
        prof_cpu+=omp_get_wtime()-_t0; double _t1=omp_get_wtime();
        CK(cudaMemcpy(dh,h.data(),H*4,cudaMemcpyHostToDevice));
        for(int il=NCPU;il<NL;il++){
            Layer& L=layers[il];
            CK(cudaMemcpy(dinp,dh,H*4,cudaMemcpyDeviceToDevice));
            rmsnorm_kernel<<<1,256>>>(dh,L.n1,dxn,H,1e-5f);
            if(SPLIT>0){
                CK(cudaMemcpy(xn.data(),dxn,H*4,cudaMemcpyDeviceToHost));
                matvec_gpu(L.q,dxn,dq+Q_CPU); matvec_gpu(L.k,dxn,dk); matvec_gpu(L.v,dxn,dv);
                matvec_gpu(L.attngate,dxn,dgate+Q_CPU);
                matvec_cpu(L.q_c,xn.data(),q.data());
                matvec_cpu(L.attngate_c,xn.data(),gate.data());
                CK(cudaMemcpy(dq,q.data(),Q_CPU*4,cudaMemcpyHostToDevice));
                CK(cudaMemcpy(dgate,gate.data(),Q_CPU*4,cudaMemcpyHostToDevice));
            }else{
                matvec_gpu(L.q,dxn,dq); matvec_gpu(L.k,dxn,dk); matvec_gpu(L.v,dxn,dv);
                matvec_gpu(L.attngate,dxn,dgate);
            }
            bool swa=(il%4!=3);
            qk_kernel<<<32,128>>>(dq,nullptr,pos,swa?1:0);
            k_kernel<<<2,128>>>(dk,pos,swa?1:0);
            store_kv_kernel<<<1,256>>>(dk,dv,L.Kc,L.Vc,CTX,pos);
            int t0=swa?std::max(0,pos-2047):0;
            attn_kernel<<<32,256>>>(dq,L.Kc,L.Vc,datt,CTX,t0,pos);
            sigmoid_mul_kernel<<<(4096+255)/256,256>>>(datt,dgate,4096);
            if(SPLIT>0){
                CK(cudaMemcpy(att.data(),datt,4096*4,cudaMemcpyDeviceToHost));
                matvec_gpu(L.o,datt,dcur+H_CPU);
                matvec_cpu(L.o_c,att.data(),cur.data());
                CK(cudaMemcpy(dcur,cur.data(),H_CPU*4,cudaMemcpyHostToDevice));
            }else matvec_gpu(L.o,datt,dcur);
            rmsnorm_kernel<<<1,256>>>(dcur,L.n2,dcur,H,1e-8f);
            add_kernel<<<(H+255)/256,256>>>(dcur,dinp,dffn,H);
            rmsnorm_kernel<<<1,256>>>(dffn,L.n3,dxn,H,1e-5f);
            if(SPLIT>0){
                CK(cudaMemcpy(xn.data(),dxn,H*4,cudaMemcpyDeviceToHost));
                matvec_gpu(L.gate,dxn,dg1); matvec_gpu(L.up,dxn,du1);
                swiglu_kernel<<<(FF-FF_CPU+255)/256,256>>>(dg1,du1,dsw+FF_CPU,FF-FF_CPU);
                matvec_cpu(L.gate_c,xn.data(),g1.data());
                matvec_cpu(L.up_c,xn.data(),u1.data());
                for(int i=0;i<FF_CPU;i++){float g=g1[i]; sw[i]=(g/(1.0f+expf(-g)))*u1[i];}
                CK(cudaMemcpy(dsw,sw.data(),FF_CPU*4,cudaMemcpyHostToDevice));
                CK(cudaMemcpy(sw.data()+FF_CPU,dsw+FF_CPU,(FF-FF_CPU)*4,cudaMemcpyDeviceToHost));
                matvec_gpu(L.down,dsw,dcur+H_CPU);
                matvec_cpu(L.down_c,sw.data(),cur.data());
                CK(cudaMemcpy(dcur,cur.data(),H_CPU*4,cudaMemcpyHostToDevice));
            }else{
                matvec_gpu(L.gate,dxn,dg1); matvec_gpu(L.up,dxn,du1);
                swiglu_kernel<<<(FF+255)/256,256>>>(dg1,du1,dsw,FF);
                matvec_gpu(L.down,dsw,dcur);
            }
            rmsnorm_kernel<<<1,256>>>(dcur,L.n4,dcur,H,1e-8f);
            add_kernel<<<(H+255)/256,256>>>(dcur,dffn,dh,H);
        }
        rmsnorm_kernel<<<1,256>>>(dh,final_norm,dxn,H,1e-5f);
        matvec_gpu(lm,dxn,dlogits);
        CK(cudaMemcpy(logits.data(),dlogits,VOCAB*4,cudaMemcpyDeviceToHost));
        for(int i=0;i<VOCAB;i++){
            float x=logits[i]*0.19611613513818404f;
            logits[i]=20.0f*tanhf(x/20.0f);
        }
        prof_gpu+=omp_get_wtime()-_t1; prof_n++;
        if(getenv("PROFILE")&&prof_n%10==0) fprintf(stderr,"prof n=%d cpu=%.1fms gpu=%.1fms\n",prof_n,prof_cpu/prof_n*1000,prof_gpu/prof_n*1000);
        return logits;
    };

    if(mode=="ppl"){
        double nll=0; int cnt=0; double t0=omp_get_wtime();
        std::vector<int> argmaxes;
        for(size_t pos=0;pos+1<ids.size();pos++){
            if(CHUNK512 && pos%512==511) continue;
            const auto& lg=forward(ids[pos],CHUNK512?(int)(pos%512):(int)pos);
            int target=ids[pos+1];
            float mx=*std::max_element(lg.begin(),lg.end());
            argmaxes.push_back((int)(std::max_element(lg.begin(),lg.end())-lg.begin()));
            double sum=0; for(float x:lg) sum+=exp((double)x-mx);
            nll+=-(lg[target]-mx-log(sum)); cnt++;
            if(pos%200==0) fprintf(stderr,"pos %zu ppl %.3f %.1f tok/s\n",pos,exp(nll/cnt),(pos+1)/(omp_get_wtime()-t0));
        }
        double dt=omp_get_wtime()-t0;
        printf("PPL %.4f n=%d time=%.1fs tok_s=%.2f\n",exp(nll/cnt),cnt,dt,cnt/dt);
        printf("ARGMAX"); for(int a:argmaxes) printf(" %d",a); printf("\n");
    }else if(mode=="gen"){
        double t0=omp_get_wtime(); int pos=0; const std::vector<float>* lg=nullptr;
        for(int id:ids){ lg=&forward(id,pos++); }
        double t_prefill=omp_get_wtime()-t0;
        std::vector<int> out;
        double tg0=omp_get_wtime();
        for(int i=0;i<gen_n;i++){
            int nxt=(int)(std::max_element(lg->begin(),lg->end())-lg->begin());
            out.push_back(nxt);
            if(nxt==200001) break;
            lg=&forward(nxt,pos++);
        }
        double tg=omp_get_wtime()-tg0;
        printf("PREFILL tokens=%zu time=%.2fs tok_s=%.2f\n",ids.size(),t_prefill,ids.size()/t_prefill);
        printf("DECODE tokens=%zu time=%.2fs tok_s=%.2f\n",out.size(),tg,out.size()/std::max(tg,1e-9));
        printf("OUT"); for(int a:out) printf(" %d",a); printf("\n");
    }
    return 0;
}
