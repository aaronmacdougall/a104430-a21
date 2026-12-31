// OEIS A104430: number of ways to split {1..4n} into n arithmetic progressions of 4 terms.
//
// Stage 1 (CPU): breadth-first search, merging identical leftover sets up to mirror image.
// Stage 2 (GPU): depth-first search from each merged set. Always branch on the smallest or the
//   largest leftover number, whichever has fewer possible progressions. The leftover set is kept
//   in three layouts (by position, by position mod 2, by position mod 3), so all possible
//   differences for one number come from ANDing three 32-bit windows.
// Many GPU lanes run at once, fetch jobs from a shared counter, and pause/resume between kernel
// launches. When the queue runs dry, unfinished lanes are split into smaller jobs.
// Finished batches are appended to a file, so an interrupted run picks up where it stopped.
//
// GPU build:  nvcc -O3 -o apgpu apgpu.cu
// CPU test:   g++ -O3 -x c++ -DCPUTEST -o apcpu apgpu.cu
// Run:        ./apgpu n stage1_target device n_devices prefix
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <vector>
#include <algorithm>
#include <chrono>
#include <string>
typedef uint64_t u64; typedef uint32_t u32; typedef unsigned __int128 u128;
#ifdef CPUTEST
#define HD static inline
#else
#include <cuda_runtime.h>
#define HD static __host__ __device__ __forceinline__
#define CK(x) do{ cudaError_t e_=(x); if(e_!=cudaSuccess){ fprintf(stderr,"CUDA error %s at line %d\n",cudaGetErrorString(e_),__LINE__); exit(3);} }while(0)
#endif
#define MAXN 24
struct Job { u64 U0,mult; u32 U1,batch; };
struct Lane { u64 U0,E,O,cnt,mult; u32 U1,T0,T1,T2; u32 batch; int sp; u32 opt[MAXN],meta[MAXN]; };  // sp<0: idle

HD u32 brev32(u32 x){
#ifdef __CUDA_ARCH__
  return __brev(x);
#else
  x=((x>>1)&0x55555555u)|((x&0x55555555u)<<1); x=((x>>2)&0x33333333u)|((x&0x33333333u)<<2);
  x=((x>>4)&0x0F0F0F0Fu)|((x&0x0F0F0F0Fu)<<4); return __builtin_bswap32(x);
#endif
}
HD int popc32(u32 x){
#ifdef __CUDA_ARCH__
  return __popc(x);
#else
  return __builtin_popcount(x);
#endif
}
HD int ctz32(u32 x){
#ifdef __CUDA_ARCH__
  return __ffs(x)-1;
#else
  return __builtin_ctz(x);
#endif
}
HD int lowest(u64 a,u32 b){
#ifdef __CUDA_ARCH__
  return a? __ffsll(a)-1 : 63+__ffs(b);
#else
  return a? __builtin_ctzll(a) : 64+__builtin_ctz(b);
#endif
}
HD int highest(u64 a,u32 b){
#ifdef __CUDA_ARCH__
  return b? 95-__clz(b) : 63-__clzll(a);
#else
  return b? 95-__builtin_clz(b) : 63-__builtin_clzll(a);
#endif
}
HD int div3(int a){ return (a*171)>>9; }
HD u32 winU(u64 a,u32 b,int s){ return s<64 ? (u32)((a>>s)|(((u64)b<<1)<<(63-s))) : (b>>(s-64)); }
HD u32 up64(u64 a,int s){ return (u32)(a>>s); }
HD u32 dn64(u64 a,int s){ return brev32(s>=31 ? (u32)(a>>(s-31)) : ((u32)a<<(31-s))); }
HD u32 dnU(u64 a,u32 b,int s){ return brev32(s>=31 ? winU(a,b,s-31) : ((u32)a<<(31-s))); }
// options: bit d set if x, x+d, x+2d, x+3d (or x, x-d, x-2d, x-3d) are all still present
HD u32 optUp(u64 U0,u32 U1,u64 E,u64 O,u32 T0,u32 T1,u32 T2,int x){ int q=div3(x), r=x-3*q; u32 t = r==0?T0:(r==1?T1:T2); u64 c=(x&1)?O:E; return winU(U0,U1,x) & up64(c,x>>1) & (t>>q) & ~1u; }
HD u32 optDn(u64 U0,u32 U1,u64 E,u64 O,u32 T0,u32 T1,u32 T2,int x){ int q=div3(x), r=x-3*q; u32 t = r==0?T0:(r==1?T1:T2); u64 c=(x&1)?O:E; return dnU(U0,U1,x) & dn64(c,x>>1) & brev32(t<<(31-q)) & ~1u; }
// remove (or put back: it is an XOR) the progression a, a+d, a+2d, a+3d
HD void flip(u64&U0,u32&U1,u64&E,u64&O,u32&T0,u32&T1,u32&T2,int a,int d){
  u32 p=1u|(1u<<d); int a2=a+2*d;
  if(a<64){ U0^=(u64)p<<a; U1^=(u32)(((u64)p>>1)>>(63-a)); } else U1^=p<<(a-64);
  if(a2<64){ U0^=(u64)p<<a2; U1^=(u32)(((u64)p>>1)>>(63-a2)); } else U1^=p<<(a2-64);
  u64 m1=(u64)p<<(a>>1), m2=(u64)p<<((a+d)>>1);
  if(a&1) O^=m1; else E^=m1; if((a+d)&1) O^=m2; else E^=m2;
  int q=div3(a), r=a-3*q; u32 b0=p<<q; T0^= r==0?b0:0; T1^= r==1?b0:0; T2^= r==2?b0:0;
  int b=a+d; q=div3(b); r=b-3*q; b0=1u<<q; T0^= r==0?b0:0; T1^= r==1?b0:0; T2^= r==2?b0:0;
  b=a2; q=div3(b); r=b-3*q; b0=1u<<q; T0^= r==0?b0:0; T1^= r==1?b0:0; T2^= r==2?b0:0; }
HD void load(Lane&L,const Job&j){ L.U0=j.U0; L.U1=j.U1; L.mult=j.mult; L.batch=j.batch; L.cnt=0; L.E=L.O=0; L.T0=L.T1=L.T2=0;
  for(int x=0;x<96;x++){ u32 bit = x<64 ? (u32)((j.U0>>x)&1) : ((j.U1>>(x-64))&1); if(!bit) continue; if(x&1) L.O|=(u64)1<<(x>>1); else L.E|=(u64)1<<(x>>1); int q=x/3,r=x%3; if(r==0)L.T0|=1u<<q; else if(r==1)L.T1|=1u<<q; else L.T2|=1u<<q; }
  int lo=lowest(L.U0,L.U1), hi=highest(L.U0,L.U1); u32 A=optUp(L.U0,L.U1,L.E,L.O,L.T0,L.T1,L.T2,lo), B=optDn(L.U0,L.U1,L.E,L.O,L.T0,L.T1,L.T2,hi);
  L.sp=0; if(!A||!B){ L.opt[0]=0; L.meta[0]=0; } else if(popc32(A)<=popc32(B)){ L.opt[0]=A; L.meta[0]=lo; } else { L.opt[0]=B; L.meta[0]=hi|128; } }
// meta: bits 0-6 the number branched on, bit 7 set if it is the largest, bits 8-12 the difference in use

struct Shared { u32 next,njobs,idle; };
#ifdef CPUTEST
static u32 fetchadd(u32*p,u32 v){ u32 o=*p; *p+=v; return o; }
static void add64(u64*p,u64 v){ *p+=v; }
#define KFN static void
#else
__device__ __forceinline__ u32 fetchadd(u32*p,u32 v){ return atomicAdd(p,v); }
__device__ __forceinline__ void add64(u64*p,u64 v){ atomicAdd((unsigned long long*)p,(unsigned long long)v); }
#define KFN __global__ void
#endif
KFN work(
#ifdef CPUTEST
  int me,
#endif
  Lane*lanes,int nl,const Job*jobs,Shared*sh,u64*bcnt,u32*bdone,u64*nodes,int iters){
#ifndef CPUTEST
  int me=blockIdx.x*blockDim.x+threadIdx.x; if(me>=nl) return;
#endif
  Lane L=lanes[me]; u32 my=0;
  u64 U0=L.U0,E=L.E,O=L.O,cnt=L.cnt; u32 U1=L.U1,T0=L.T0,T1=L.T1,T2=L.T2; int sp=L.sp;
  for(int it=0;it<iters;it++){
    if(sp<0){ if(sh->next>=sh->njobs) break; u32 j=fetchadd(&sh->next,1); if(j>=sh->njobs) break; load(L,jobs[j]); U0=L.U0;U1=L.U1;E=L.E;O=L.O;T0=L.T0;T1=L.T1;T2=L.T2;cnt=0;sp=0; }
    u32 op=L.opt[sp];
    if(op){ my++; int d=ctz32(op); L.opt[sp]=op&(op-1); u32 m=L.meta[sp]&255u; int x=m&127; int a=(m&128)? x-3*d : x; L.meta[sp]=m|((u32)d<<8);
      u64 u0=U0,e=E,o=O; u32 u1=U1,t0=T0,t1=T1,t2=T2; flip(u0,u1,e,o,t0,t1,t2,a,d);
      if(!(u0|u1)) cnt++;
      else { int lo=lowest(u0,u1), hi=highest(u0,u1); u32 A=optUp(u0,u1,e,o,t0,t1,t2,lo), B=optDn(u0,u1,e,o,t0,t1,t2,hi);
        if(A&&B){ bool l=popc32(A)<=popc32(B); sp++; L.opt[sp]= l?A:B; L.meta[sp]= l?(u32)lo:(u32)(hi|128); U0=u0;U1=u1;E=e;O=o;T0=t0;T1=t1;T2=t2; } } }
    while(sp>=0 && !L.opt[sp]){ sp--; if(sp>=0){ u32 m=L.meta[sp]; int x=m&127,d=(m>>8)&31; int a=(m&128)? x-3*d : x; flip(U0,U1,E,O,T0,T1,T2,a,d); } }
    if(sp<0){ add64(&bcnt[L.batch],cnt*L.mult); fetchadd(&bdone[L.batch],1); }
  }
  L.U0=U0;L.E=E;L.O=O;L.cnt=cnt;L.U1=U1;L.T0=T0;L.T1=T1;L.T2=T2;L.sp=sp; lanes[me]=L; add64(nodes,my); if(sp<0) fetchadd(&sh->idle,1);
}

// ---------------------------------------------------------------- host side
static u64 rb64(u64 x){ return ((u64)brev32((u32)x)<<32)|brev32((u32)(x>>32)); }
static u128 canon(u128 U){ int lo=lowest((u64)U,(u32)(U>>64)); U>>=lo; int w=highest((u64)U,(u32)(U>>64))+1; u128 r=(((u128)rb64((u64)U)<<64)|rb64((u64)(U>>64)))>>(128-w); return r<U?r:U; }
struct Ent{ u128 U; u64 v; };
static void setU(Lane&L,u128 U){ Job j; j.U0=(u64)U; j.U1=(u32)(U>>64); j.mult=1; j.batch=0; load(L,j); }
int main(int c,char**a){
  if(c<6){ fprintf(stderr,"usage: %s n stage1_target device n_devices prefix\n",a[0]); return 1; }
  int N=atoi(a[1]); size_t target=atoll(a[2]); int dev=atoi(a[3]), nd=atoi(a[4]); std::string pre=a[5]; if(N<3||N>MAXN){ fprintf(stderr,"n must be 3..%d\n",MAXN); return 1; }
  auto t0=std::chrono::steady_clock::now(); auto el=[&]{ return std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count(); };
  std::vector<Ent> cur(1), nx; cur[0].U=(((u128)1)<<(4*N))-1; cur[0].v=1; u64 base=0;
  while(!cur.empty()&&cur.size()<target){ nx.clear(); for(auto&e:cur){ Lane L; setU(L,e.U); u32 op=L.opt[0]; int x=L.meta[0]&127; bool h=L.meta[0]&128; while(op){ int d=ctz32(op); op&=op-1; int s=h?x-3*d:x; u128 ap=((u128)1<<s)|((u128)1<<(s+d))|((u128)1<<(s+2*d))|((u128)1<<(s+3*d)); u128 V=e.U&~ap; if(!V) base+=e.v; else { Ent q; q.U=canon(V); q.v=e.v; nx.push_back(q); } } }
    std::sort(nx.begin(),nx.end(),[](const Ent&p,const Ent&q){return p.U<q.U;}); size_t w=0; for(size_t i=0;i<nx.size();i++){ if(w&&nx[w-1].U==nx[i].U) nx[w-1].v+=nx[i].v; else nx[w++]=nx[i]; } nx.resize(w); cur.swap(nx); }
  std::vector<Ent>().swap(nx);
  // shuffle deterministically so every batch and device gets a similar mix of easy and hard jobs
  { u64 s=88172645463325252ULL; for(size_t i=cur.size();i>1;i--){ s^=s<<13; s^=s>>7; s^=s<<17; std::swap(cur[i-1],cur[s%i]); } }
  size_t BS=std::max<size_t>(1,cur.size()/3000+1), nb=cur.empty()?0:(cur.size()+BS-1)/BS;
  std::string rf=pre+".dev"+a[3]+"of"+a[4]+".txt"; std::vector<char> have(nb,0); std::vector<u64> val(nb,0);
  char head[128]; snprintf(head,sizeof head,"# n=%d jobs=%zu batches=%zu base=%llu",N,cur.size(),nb,(unsigned long long)base);
  FILE*f=fopen(rf.c_str(),"r"); if(f){ char line[256]; bool ok=false; while(fgets(line,sizeof line,f)){ if(line[0]=='#'){ line[strcspn(line,"\n")]=0; if(strcmp(line,head)){ fprintf(stderr,"%s belongs to a different run\n",rf.c_str()); return 2; } ok=true; continue; } unsigned long long b,v; char e; if(ok&&sscanf(line,"b %llu %llu %c",&b,&v,&e)==3&&e=='.'&&b<nb){ have[b]=1; val[b]=v; } } fclose(f); }
  FILE*out=fopen(rf.c_str(),"a"); if(ftell(out)==0) fprintf(out,"%s\n",head); else fprintf(out,"\n"); fflush(out);
  std::vector<Job> jobs; std::vector<u32> expect(nb,0); size_t todo=0;
  for(size_t b=0;b<nb;b++) if((int)(b%nd)==dev&&!have[b]){ todo++; for(size_t i=b*BS;i<std::min(cur.size(),(b+1)*BS);i++){ Job j; j.U0=(u64)cur[i].U; j.U1=(u32)(cur[i].U>>64); j.mult=cur[i].v; j.batch=(u32)b; jobs.push_back(j); expect[b]++; } }
  size_t mine=0; for(size_t b=0;b<nb;b++) if((int)(b%nd)==dev) mine++;
  fprintf(stderr,"%s | device %d: %zu of %zu batches left, stage 1 took %.1fs\n",head,dev,todo,mine,el()); std::vector<Ent>().swap(cur);
  std::vector<u64> hostadd(nb,0), bc(nb,0); std::vector<u32> bd(nb,0); u64 nodes=0; Shared S; S.next=0; S.idle=0; S.njobs=(u32)jobs.size();
#ifdef CPUTEST
  int nl=64, iters=3000; std::vector<Lane> lanes(nl); for(auto&L:lanes) L.sp=-1;
#else
  CK(cudaSetDevice(dev)); cudaDeviceProp pr; CK(cudaGetDeviceProperties(&pr,dev)); int nl=pr.multiProcessorCount*1024, iters=2000; fprintf(stderr,"GPU %d: %s, %d lanes\n",dev,pr.name,nl);
  std::vector<Lane> lanes(nl); for(auto&L:lanes) L.sp=-1; Lane*dl; Job*dj; Shared*ds; u64*dc; u32*dd; u64*dn; size_t cap=std::max(jobs.size(),(size_t)nl*MAXN*4);
  CK(cudaMalloc(&dl,nl*sizeof(Lane))); CK(cudaMalloc(&dj,cap*sizeof(Job))); CK(cudaMalloc(&ds,sizeof(Shared))); CK(cudaMalloc(&dc,std::max<size_t>(1,nb)*8)); CK(cudaMalloc(&dd,std::max<size_t>(1,nb)*4)); CK(cudaMalloc(&dn,8));
  CK(cudaMemcpy(dl,lanes.data(),nl*sizeof(Lane),cudaMemcpyHostToDevice)); if(!jobs.empty()) CK(cudaMemcpy(dj,jobs.data(),jobs.size()*sizeof(Job),cudaMemcpyHostToDevice)); CK(cudaMemset(dc,0,nb*8)); CK(cudaMemset(dd,0,nb*4)); CK(cudaMemset(dn,0,8));
#endif
  double last=el(), start=last; size_t fin=0; std::vector<char> rec(have);
  while(fin<todo){ double k0=el(); S.idle=0;
#ifdef CPUTEST
    for(int i=0;i<nl;i++) work(i,lanes.data(),nl,jobs.data(),&S,bc.data(),bd.data(),&nodes,iters);
#else
    CK(cudaMemcpy(ds,&S,sizeof S,cudaMemcpyHostToDevice)); work<<<nl/256,256>>>(dl,nl,dj,ds,dc,dd,dn,iters); CK(cudaDeviceSynchronize()); CK(cudaMemcpy(&S,ds,sizeof S,cudaMemcpyDeviceToHost));
    double k=el()-k0; if(k<0.15&&iters<4000000) iters*=2; else if(k>0.6) iters=iters/2+1;
#endif
    if(S.next>S.njobs) S.next=S.njobs; bool dry=S.next>=S.njobs && S.idle*4>=(u32)nl; 
    if(!dry && el()-last<15) continue; last=el();
#ifndef CPUTEST
    CK(cudaMemcpy(bc.data(),dc,nb*8,cudaMemcpyDeviceToHost)); CK(cudaMemcpy(bd.data(),dd,nb*4,cudaMemcpyDeviceToHost)); CK(cudaMemcpy(&nodes,dn,8,cudaMemcpyDeviceToHost));
#endif
    for(size_t b=0;b<nb;b++) if((int)(b%nd)==dev&&!rec[b]&&expect[b]&&bd[b]==expect[b]){ rec[b]=1; fin++; val[b]=bc[b]+hostadd[b]; fprintf(out,"b %zu %llu .\n",b,(unsigned long long)val[b]); } fflush(out);
    double t=el()-start; double q=jobs.empty()?1:(double)S.next/S.njobs; fprintf(stderr,"[%.0fs] batches %zu/%zu, queue %.1f%%, %.3g steps/s, idle lanes %u/%d\n",t,fin,todo,100*q,nodes/std::max(t,1e-9),S.idle,nl);
    if(dry && fin<todo){ // split the unfinished lanes into smaller jobs
#ifndef CPUTEST
      CK(cudaMemcpy(lanes.data(),dl,nl*sizeof(Lane),cudaMemcpyDeviceToHost));
#endif
      jobs.clear(); for(auto&L:lanes){ if(L.sp<0) continue; u128 U=((u128)L.U1<<64)|L.U0; hostadd[L.batch]+=L.cnt*L.mult; u32 made=0;
        for(int s=L.sp;s>=0;s--){ int x=L.meta[s]&127; bool h=L.meta[s]&128; if(s<L.sp){ int d=(L.meta[s]>>8)&31; int st=h?x-3*d:x; U|=((u128)1<<st)|((u128)1<<(st+d))|((u128)1<<(st+2*d))|((u128)1<<(st+3*d)); }
          u32 op=L.opt[s]; while(op){ int d=ctz32(op); op&=op-1; int st=h?x-3*d:x; u128 V=U&~(((u128)1<<st)|((u128)1<<(st+d))|((u128)1<<(st+2*d))|((u128)1<<(st+3*d))); if(!V){ hostadd[L.batch]+=L.mult; continue; } Job j; j.U0=(u64)V; j.U1=(u32)(V>>64); j.mult=L.mult; j.batch=L.batch; jobs.push_back(j); made++; } }
        expect[L.batch]+=made; expect[L.batch]--; L.sp=-1; }
      S.next=0; S.njobs=(u32)jobs.size();
#ifndef CPUTEST
      if(jobs.size()>cap){ cap=jobs.size(); CK(cudaFree(dj)); CK(cudaMalloc(&dj,cap*sizeof(Job))); }
      CK(cudaMemcpy(dl,lanes.data(),nl*sizeof(Lane),cudaMemcpyHostToDevice)); if(!jobs.empty()) CK(cudaMemcpy(dj,jobs.data(),jobs.size()*sizeof(Job),cudaMemcpyHostToDevice));
#endif
      if(jobs.empty()){ for(size_t b=0;b<nb;b++) if((int)(b%nd)==dev&&!rec[b]&&bd[b]==expect[b]){ rec[b]=1; fin++; val[b]=bc[b]+hostadd[b]; fprintf(out,"b %zu %llu .\n",b,(unsigned long long)val[b]); } fflush(out); }
    } }
  u64 sum=0; for(size_t b=0;b<nb;b++) if((int)(b%nd)==dev) sum+=val[b]; fprintf(out,"# device %d done, sum %llu\n",dev,(unsigned long long)sum); fclose(out);
  printf("n=%d device %d of %d: sum=%llu base=%llu steps=%llu time=%.1fs\n",N,dev,nd,(unsigned long long)sum,(unsigned long long)base,(unsigned long long)nodes,el()); return 0; }
