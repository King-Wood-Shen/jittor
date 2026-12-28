#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <vector>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#define OK(call) do{int e=(call); if(e) throw e;}while(0)
using T=__nv_bfloat16;
template<class R>
void mm(cublasHandle_t h,int batch,int m,int n,int k,T *a,T *b,R *c,bool ta=false,bool tb=false){
    float alpha=1,beta=0;
    OK(cublasGemmStridedBatchedEx(h,tb?CUBLAS_OP_T:CUBLAS_OP_N,ta?CUBLAS_OP_T:CUBLAS_OP_N,
        n,m,k,&alpha,b,CUDA_R_16BF,tb?k:n,n*k,a,CUDA_R_16BF,ta?m:k,m*k,
        &beta,c,sizeof(R)==4?CUDA_R_32F:CUDA_R_16BF,n,m*n,batch,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
}
__device__ float reduce(float x,bool maximum) {
    for(int i=16;i;i>>=1){
        float y=__shfl_xor_sync(0xffffffff,x,i);
        x=maximum?fmaxf(x,y):x+y;
    }
    return x;
}
__device__ unsigned packed_pair(T a,T b) {
    return unsigned(__bfloat16_as_ushort(a))|(unsigned(__bfloat16_as_ushort(b))<<16);
}
__global__ void tile_forward(const float *scores,const unsigned char *mask,
                             const T *v,T *y,float *lse,int m,int n) {
    int row=blockIdx.x,lane=threadIdx.x,sub=lane%4,col=lane/4;
    float top=-INFINITY,denom=0,acc[8][4]={};
    for(int start=0;start<n;start+=64) {
        float xs[16],peak=top;
        for(int j=0;j<16;j++){
            int k=start+sub*2+(j/2)*8+j%2;
            xs[j]=(k<n&&mask[row*n+k])?__fmul_rn(scores[row*n+k],0.125f*1.4426950408889634f):-INFINITY;
            peak=fmaxf(peak,xs[j]);
        }
        peak=reduce(peak,true);
        if(peak==-INFINITY)continue;
        float alpha=exp2f(top-peak);
        top=peak;
        T p[16];
        denom=__fmul_rn(denom,alpha);
        for(int half=0;half<2;half++){
            float local=0;
            for(int j=8*half;j<8*(half+1);j++){
                float z=exp2f(xs[j]-top);
                local+=z;
                p[j]=T(z);
            }
            local+=__shfl_xor_sync(0xffffffff,local,1);
            local+=__shfl_xor_sync(0xffffffff,local,2);
            denom+=local;
        }
        if(!y)continue;
        for(int c=0;c<8;c++){
            float *a=acc[c];
            for(int j=0;j<4;j++)a[j]=__fmul_rn(a[j],alpha);
            for(int t=0;t<4;t++){
                unsigned pa=packed_pair(p[t*4],p[t*4+1]),pb=packed_pair(p[t*4+2],p[t*4+3]);
                T vals[4];
                for(int j=0;j<4;j++){
                    int k=start+t*16+2*sub+8*(j/2)+j%2;
                    vals[j]=k<n?v[((row/m)*n+k)*64+c*8+col]:T(0.f);
                }
                unsigned va=packed_pair(vals[0],vals[1]),vb=packed_pair(vals[2],vals[3]);
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%4,%5,%5}, {%6,%7}, {%0,%1,%2,%3};"
                  : "+f"(a[0]),"+f"(a[1]),"+f"(a[2]),"+f"(a[3]) : "r"(pa),"r"(pb),"r"(va),"r"(vb));
            }
        }
    }
    if(!lane)lse[row]=denom==0?0.f:__fdiv_rn(top,1.4426950408889634f)+logf(denom);
    if(!y)return;
    if(col==0)for(int c=0;c<8;c++)for(int j=0;j<2;j++)
        y[row*64+c*8+2*sub+j]=T(denom==0?0.f:acc[c][j]*(1.f/denom));
}

__global__ void row_lse(const float* scores,const unsigned char* mask,float* out,T* p,float* inv,int n,float scale){
    const int row=blockIdx.x, lane=threadIdx.x;
    constexpr float log2e=1.4426950408889634f;
    float tmp[8];
    float peak=-INFINITY;
    for(int i=0;i<8;i++){
        int col=32*(lane/4)+2*(lane%4)+8*(i/2)+i%2;
        tmp[i]=(col<n&&mask[row*n+col])?__fmul_rn(scores[row*n+col],scale*log2e):-INFINITY;
        peak=fmaxf(peak,tmp[i]);
    }
    peak=reduce(peak,true);
    if(peak==-INFINITY)peak=0;
    float sum=0;
    for(int i=0;i<8;i++){
        int col=32*(lane/4)+2*(lane%4)+8*(i/2)+i%2;
        float val=exp2f(tmp[i]-peak);
        if(col<n)p[row*n+col]=T(val);
        sum+=val;
    }
    for(int i=1;i<32;i*=2)sum+=__shfl_xor_sync(0xffffffff,sum,i);
    if(!lane){
        if(sum==0)sum=1;
        out[row]=__fdiv_rn(peak,log2e)+logf(sum);
        inv[row]=1.f/sum;
    }
}
// For dQ the two operands share a reduction axis. Traverse key tiles
// from the last to the first, preserving lane order and zero padding.
template<bool reverse_tiles>
__device__ int source_index(int col,int padded){
    return reverse_tiles ? padded-64-(col/64)*64+col%64 : col;
}
template<bool reverse_tiles>
__global__ void pad_rows(const T* src,T* dst,int n,int padded){
    int row=blockIdx.x;
    for(int col=threadIdx.x; col<padded; col+=blockDim.x){
        const int j=source_index<reverse_tiles>(col,padded);
        dst[row*padded+col]=j<n?src[row*n+j]:T(0.f);
    }
}
__global__ void pad_queries(const T* src,T* dst,int m,int padded,int n){
    int row=blockIdx.x;
    int b=row/padded, j=row%padded;
    for(int col=threadIdx.x;col<n;col+=blockDim.x)
        dst[row*n+col]=j<m?src[(b*m+j)*n+col]:T(0.f);
}
template<bool reverse_tiles>
__global__ void pad_keys(const T* src,T* dst,int n,int padded){
    int row=blockIdx.x, col=threadIdx.x;
    int b=row/padded, j=source_index<reverse_tiles>(row%padded,padded);
    dst[row*64+col]=j<n?src[(b*n+j)*64+col]:T(0.f);
}
__global__ void normalize(const float *acc,const float *inverse,T* output,int width){
    int row=blockIdx.x;
    for(int col=threadIdx.x;col<width;col+=32){
        int i=row*width+col;
        output[i]=T(acc[i]*inverse[row]);
    }
}
__global__ void backward(const float* scores,const unsigned char *mask,const float *dp,const T* dy,const T* y,
                        const float *lse,T* p,T* ds,int width,int n,float scale){
    int row=blockIdx.x;
    float dot=0;
    constexpr int lanes=2;
    constexpr int vector=8;
    int lane=threadIdx.x;
    if(lane<lanes){
        for(int start=lane*vector;start<width;start+=vector*lanes){
            for(int t=0;t<vector;++t){
                int i=row*width+start+t;
                dot+=float(dy[i])*float(y[i]);
            }
        }
    }
    for(int t=1;t<lanes;t*=2)dot+=__shfl_xor_sync(0xffffffff,dot,t);
    dot=__shfl_sync(0xffffffff,dot,0);

    for(int j=threadIdx.x;j<n;j+=32){
        int i=row*n+j;
        float d=scores[i]*scale-lse[row];
        float prob=mask[i]?expf(d):0;
        p[i]=T(prob);
        ds[i]=T(float(p[i])*(dp[i]-dot)*scale);
    }
}
// All allocations belong to the calling graph and are contiguous.
extern "C" int run_attention(int batch,int m,int n,int w,T *q,T *k,T *v,
    unsigned char *mask,T *y,T *dy,T *dq,T *dk,T *dv,float *scores,float *inv,
    float *lse,float *workspace,T *p,T *ds,T *a,T *b){
    if(batch<1||batch>128||m<1||m>256||n<1||n>256||w!=64)return -1;
    if(!q||!k||!v||!mask||!y||!scores||!inv||!lse||!workspace||!p)return -2;
    if(!a||!b||(dy&&(!dq||!dk||!dv||!ds)))return -3;
    cublasHandle_t h=nullptr;
    try{
        int count=0;OK(cudaGetDeviceCount(&count));if(count!=1)return -4;
        for(void* ptr:{(void*)q,(void*)k,(void*)v,(void*)mask,(void*)y}){
            cudaPointerAttributes attrs;
            OK(cudaPointerGetAttributes(&attrs,ptr));
            if(attrs.type!=cudaMemoryTypeDevice||attrs.device!=0)return -5;
        }
        OK(cublasCreate(&h));
        int rows=batch*m;
        float scale=1.f/sqrtf(float(w));
        mm(h,batch,m,n,w,q,k,scores,false,true);
        if(n>64){
            tile_forward<<<rows,32>>>(scores,mask,v,dy?nullptr:y,lse,m,n);
            OK(cudaGetLastError());
            if(!dy){OK(cudaDeviceSynchronize());return int(cublasDestroy(h));}
        }
        else row_lse<<<rows,32>>>(scores,mask,lse,p,inv,n,scale);
        OK(cudaGetLastError());
        if(!dy){
            int padded=(n+63)/64*64;
            pad_rows<false><<<rows,64>>>(p,a,n,padded);
            pad_keys<false><<<batch*padded,64>>>(v,b,n,padded);
            mm(h,batch,m,w,padded,a,b,workspace);
            normalize<<<rows,32>>>(workspace,inv,y,w);
        }else{
            mm(h,batch,m,n,w,dy,v,workspace,false,true);
            backward<<<rows,32>>>(scores,mask,workspace,dy,y,lse,p,ds,w,n,scale);
            int padded=(n+63)/64*64;
            pad_rows<true><<<rows,64>>>(ds,a,n,padded);
            pad_keys<true><<<batch*padded,64>>>(k,b,n,padded);
            mm(h,batch,m,w,padded,a,b,dq);
            int mp=(m+63)/64*64;
            pad_queries<<<batch*mp,64>>>(ds,a,m,mp,n);
            pad_keys<false><<<batch*mp,64>>>(q,b,m,mp);
            mm(h,batch,n,w,mp,a,b,dk,true);
            pad_queries<<<batch*mp,64>>>(p,a,m,mp,n);
            pad_keys<false><<<batch*mp,64>>>(dy,b,m,mp);
            mm(h,batch,n,w,mp,a,b,dv,true);
        }
        OK(cudaGetLastError());
        OK(cudaDeviceSynchronize());
        return int(cublasDestroy(h));
    }catch(int status){
        if(h)cublasDestroy(h);
        return status;
    }
}
