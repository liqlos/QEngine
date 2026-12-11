#include <bits/stdc++.h>
#include "../../src/lk_budget.h"
using namespace std;
typedef uint32_t u32; typedef uint64_t u64;
struct Chain {
    vector<u32> head, prev; u32 mask;
    Chain(int bits): head(1u<<bits, 0xffffffffu), mask((1u<<bits)-1) {}
    static inline u32 hs(const int* p){ u64 h=(u64)(u32)p[0]*0x9E3779B97F4A7C15ull; h^=(u64)(u32)p[1]*0xC2B2AE3D27D4EB4Full; h^=(u64)(u32)p[2]*0x165667B19E3779F9ull; h^=(u64)(u32)p[3]*0x27D4EB2F165667C5ull; return (u32)(h>>32); }
    void add(const vector<int>& a, size_t endpos){
        if (prev.size()<a.size()) prev.resize(a.size()+ (1<<20), 0xffffffffu);
        for (size_t i=3;i<endpos;i++){ if(a[i]<0||a[i-1]<0||a[i-2]<0||a[i-3]<0){ prev[i]=0xffffffffu; continue;} u32 h=hs(&a[i-3])&mask; prev[i]=head[h]; head[h]=i; }
    }
    void addOne(const vector<int>& a, size_t i){
        if (prev.size()<=i) prev.resize(max(prev.size()*2, i+1024), 0xffffffffu);
        if (i<3||a[i]<0||a[i-1]<0||a[i-2]<0||a[i-3]<0){ prev[i]=0xffffffffu; return; }
        u32 h=hs(&a[i-3])&mask; prev[i]=head[h]; head[h]=i;
    }
};
struct Match{int len=0; long j=-1;};
static inline Match find(const vector<int>& a, const Chain& ch, const int* q, long n, long lo, long hiEx, int cap, int maxlen){
    Match m; if(n<4) return m;
    u32 h=Chain::hs(q+n-4)&ch.mask; u32 j=ch.head[h]; int vis=0;
    while(j!=0xffffffffu && vis<cap){
        if((long)j<lo) break;
        if((long)j<hiEx){
            vis++;
            int s=0; while(s<maxlen && (long)j-s>=0 && n-1-s>=0 && a[j-s]==q[n-1-s]) s++;
            if(s>m.len){m.len=s;m.j=j; if(s>=maxlen) break;}
        }
        j=ch.prev[j];
    }
    return m;
}
static Match findOracle(const vector<int>& a, const Chain& ch, const int* q, long n, long lo, long hiEx, int cap, int minlen, const int* fut, long futn){
    Match m; if(n<4) return m; int besta=-1;
    u32 h=Chain::hs(q+n-4)&ch.mask; u32 j=ch.head[h]; int vis=0;
    while(j!=0xffffffffu && vis<cap){
        if((long)j<lo) break;
        if((long)j<hiEx){
            vis++;
            int s=0; while(s<32 && (long)j-s>=0 && n-1-s>=0 && a[j-s]==q[n-1-s]) s++;
            if(s>=minlen){ int ag=0; while(ag<32 && ag<futn && j+1+ag<(long)a.size() && a[j+1+ag]>=0 && a[j+1+ag]==fut[ag]) ag++; if(ag>besta||(ag==besta&&s>m.len)){besta=ag;m.len=s;m.j=j;} }
        }
        j=ch.prev[j];
    }
    return m;
}

struct Cand{ long j; int len; bool corp; };
static void collect(const vector<int>& a, const Chain& ch, const int* q, long n, long lo, long hiEx, int cap, int minlen, bool corp, vector<Cand>& out){
    if(n<4) return; u32 h=Chain::hs(q+n-4)&ch.mask; u32 j=ch.head[h]; int vis=0;
    while(j!=0xffffffffu && vis<cap){ if((long)j<lo) break; if((long)j<hiEx){ vis++; int s=0; while(s<32 && (long)j-s>=0 && n-1-s>=0 && a[j-s]==q[n-1-s]) s++; if(s>=minlen) out.push_back({(long)j,s,corp}); } j=ch.prev[j]; }
}
int main(int argc,char**argv){
    map<string,double> P={{"mmin",8},{"cmin",8},{"k",2},{"hi",12},{"lmax",8},{"corpus",1},{"hist",1},{"scan",8388608},{"cost",0.016},{"p1",0.25},{"p2",0.55},{"test",6000},{"step",2},{"cap",20000},{"maxlen",32},{"ctxcap",120000},{"grow",1},{"hmin_hi",0},{"dump",0},{"oracle",0},{"ctxfeed",0},{"cons",0},{"thr",0.5},{"gate",1.0},{"dmax",16},{"wpow",1},{"ncand",3000},{"nrun",1},{"q",1},{"adapt",0},{"chain",0},{"dir",0},{"p3",0.5},{"gmode",0},{"alpha",0.5},{"gmin",0},{"eta",0.5},{"tau",0.9},{"delta",0},{"a0",1.0},{"lag",0},{"mask",0},{"ahead",0},{"firstonly",0},{"notink",0},{"thinkid",248069},{"dedupe",0},{"dthr",0.7},{"dlen",12},{"dstep",8}};
    for(int i=1;i<argc;i++){ string s=argv[i]; auto e=s.find('='); P[s.substr(0,e)]=atof(s.substr(e+1).c_str()); }
    string D=getenv("LK_DIR")?getenv("LK_DIR"):"."; ifstream f(D+"/recs.tsv"); int ns; f>>ns; vector<long> soff(ns); for(auto&x:soff) f>>x;
    struct R{long tm; int s; long cl; long rl; long ro;}; vector<R> rs; { long tm,cl,rl,ro; int s; while(f>>tm>>s>>cl>>rl>>ro) rs.push_back({tm,s,cl,rl,ro}); }
    auto rd=[&](const char*fn){ ifstream g(fn,ios::binary|ios::ate); size_t sz=g.tellg(); g.seekg(0); vector<int> v(sz/4); g.read((char*)v.data(),sz); return v; };
    vector<int> ctx=rd((D+"/ctx.bin").c_str()), rep=rd((D+"/rep.bin").c_str());
    vector<unsigned char> mk; if(P["mask"]){ ifstream g(D+"/mask.bin",ios::binary|ios::ate); size_t sz=g.tellg(); g.seekg(0); mk.resize(sz); g.read((char*)mk.data(),sz); } double skTot=0,skLook=0,skSteps=0,skAll=0;
    int nr=rs.size(); int ntest=(int)P["test"]; int first=nr-ntest;
    vector<int> corp; corp.reserve(rep.size()+rs.size()+10); Chain cch(24);
    corp.push_back(-1); cch.addOne(corp,0);
    vector<long> fed(ns,0); int cf=(int)P["ctxfeed"];
    auto feed=[&](int r){ if(cf){ const R& q=rs[r]; long base=soff[q.s]; for(long i=fed[q.s];i<q.cl;i++){ corp.push_back(ctx[base+i]); cch.addOne(corp,corp.size()-1);} if(q.cl>fed[q.s]) fed[q.s]=q.cl; corp.push_back(-1); cch.addOne(corp,corp.size()-1);} };
    long nskip=0,nadd=0;
    auto addrep=[&](int r){
        long a0=0; if(P["notink"]){ for(long i=0;i<rs[r].rl;i++) if(rep[rs[r].ro+i]==(int)P["thinkid"]){ a0=i+1; break; } }
        if(P["dedupe"]){
            long clen2=corp.size(); long lo2=max(0L,clen2-(long)P["scan"]); int dl=(int)P["dlen"]; long hit=0,tot=0; vector<int> q(rep.begin()+rs[r].ro+a0, rep.begin()+rs[r].ro+rs[r].rl);
            for(long i=dl;i<(long)q.size();i+=(long)P["dstep"]){ tot++; Match m=find(corp,cch,q.data(),i+1,lo2,clen2,200,dl); if(m.len>=dl) hit++; }
            if(tot>0 && (double)hit/tot>=P["dthr"]){ nskip++; return; }
        }
        nadd++; for(long i=a0;i<rs[r].rl;i++){ corp.push_back(rep[rs[r].ro+i]); cch.addOne(corp,corp.size()-1);} corp.push_back(-1); cch.addOne(corp,corp.size()-1);
    };
    for(int r=0;r<first;r++){ feed(r); addrep(r); }
    int mmin=P["mmin"],cmin=P["cmin"],K=P["k"],HI=P["hi"],LMAX=P["lmax"],maxlen=P["maxlen"];
    double ttok=0,ttime=0,tsteps=0,ltok=0,lsteps=0,loff=0,lacc=0,btime=0,btok=0,bsteps=0; double csteps=0,hsteps=0,cacc=0,hacc=0,coff=0,hoff=0;
    long hist_off[40]={0},hist_acc[40]={0},hist_n[40]={0}; long corp_off[40]={0},corp_acc[40]={0},corp_n[40]={0};
    int cnt=0;
    for(int r=first;r<nr;r++){
        bool sample=((r-first)%(int)P["step"])==0;
        if(sample){
            const R& q=rs[r]; long base=soff[q.s]; long cl=q.cl; long st=max(0L,cl-(long)P["ctxcap"]);
            vector<int> H(ctx.begin()+base+st, ctx.begin()+base+cl); size_t pl=H.size(); H.reserve(pl+q.rl+8);
            Chain hch(22); hch.add(H,H.size());
            long clen=corp.size(); long lo=max(0L,clen-(long)P["scan"]);
            const int* y=&rep[q.ro];
            long t=1; H.push_back(y[0]); hch.addOne(H,H.size()-1);
            vector<char> lf; int lagN=(int)P["lag"]; int Leff=lkb::draft_rows(LMAX,K,lkb::cap(32,(int)P["nrun"],K),INT_MAX,0,(int)P["q"]); double alpha=P["a0"]; int prevL=0; bool prevFull=false; double rtime=0,rtok=0; int skipLong=0;
            while(t<q.rl){
                long n=H.size();
                Match mh,mc; if(P["hist"]) mh= P["oracle"]? findOracle(H,hch,H.data(),n,0,n-1,(int)P["cap"],mmin,y+t,q.rl-t) : find(H,hch,H.data(),n,0,n-1,(int)P["cap"],maxlen);
                if(P["corpus"]) mc= P["oracle"]? findOracle(corp,cch,H.data(),n,lo,clen,(int)P["cap"],cmin,y+t,q.rl-t) : find(corp,cch,H.data(),n,lo,clen,(int)P["cap"],maxlen);
                bool usedLong=false; int len=mh.len; const vector<int>* src=&H; long j=mh.j; bool fromc=false;
                vector<int> cdraft; bool usecons=P["cons"]!=0;
                if(usecons){
                    vector<Cand> cs; if(P["hist"]) collect(H,hch,H.data(),n,0,n-1,(int)P["ncand"],mmin,false,cs); if(P["corpus"]) collect(corp,cch,H.data(),n,lo,clen,(int)P["ncand"],cmin,true,cs);
                    vector<int> act; vector<double> w; for(size_t i=0;i<cs.size();i++){ act.push_back(i); w.push_back(pow((double)cs[i].len,P["wpow"])); }
                    double conf=1.0, E=0, cum=1.0; int maxd=(int)P["dmax"];
                    while(!act.empty() && (int)cdraft.size()<maxd){
                        int dep=cdraft.size(); unordered_map<int,double> tl; double tot=0;
                        for(size_t ai=0;ai<act.size();ai++){ const Cand&c=cs[act[ai]]; int tk; if(c.corp){ if(c.j+1+dep>=clen) continue; tk=corp[c.j+1+dep]; if(tk<0) continue;} else { if(c.j+1+dep>=n-1+0) { if(c.j+1+dep>=n) continue; } tk=H[c.j+1+dep]; } tl[tk]+=w[ai]; tot+=w[ai]; }
                        if(tot<=0) break; int bt=-1; double bw=0; for(auto&kv:tl) if(kv.second>bw||(kv.second==bw&&kv.first<bt)){bw=kv.second;bt=kv.first;}
                        double share=bw/tot; conf*=share; if(conf<P["thr"]&&dep>0) break; if(conf<P["thr"]*0.5) break;
                        cdraft.push_back(bt); cum*=share; E+=cum;
                        vector<int> na; vector<double> nw; for(size_t ai=0;ai<act.size();ai++){ const Cand&c=cs[act[ai]]; int tk; if(c.corp){ if(c.j+1+dep>=clen) continue; tk=corp[c.j+1+dep]; if(tk<0) continue;} else { if(c.j+1+dep>=n) continue; tk=H[c.j+1+dep]; } if(tk==bt){na.push_back(act[ai]);nw.push_back(w[ai]);} }
                        act.swap(na); w.swap(nw);
                    }
                    if(!cdraft.empty()&&E>=P["gate"]){ len=99; }
                    else cdraft.clear();
                }
                if(!usecons&&P["corpus"]&&mc.len>len+(int)P["delta"]&&mc.len>=cmin){ len=mc.len;j=mc.j;src=&corp;fromc=true; }
                if(usecons&&cdraft.empty()) len=0;
                int d=0;
                if(usecons? !cdraft.empty() : (len>=mmin&&len>=4&&j>=0)){
                    int avail=0; if(fromc){ while(avail<32&&j+1+avail<clen&&corp[j+1+avail]>=0) avail++; } else avail=(int)(n-1-j);
                    bool lng=HI>0&&len>=HI&&LMAX>K; if(lng&&skipLong>0){ lng=false; skipLong--; } if((lagN>0||P["ahead"]>0)&&lng){ long ix=P["ahead"]>0? (P["firstonly"]? (((long)lf.size()%(long)P["ahead"])==0?(long)lf.size()-1:-1) : ((long)lf.size()/(long)P["ahead"])*(long)P["ahead"]-1) : (long)lf.size()-lagN; bool cf=ix>=0&&lf[ix]; if(!cf) lng=false; }
                    int want=K;
                    if(lng){ want=prevFull&&prevL>0?min(LMAX,max(K,2*prevL)):K; }
                    d=min(want,avail);
                    if(usecons) d=cdraft.size();
                    if(P["grow"]==0&&P["gmode"]>0&&len>=(int)P["gmin"]&&len>=mmin){ double al=P["gmode"]>=2?alpha:P["alpha"]; int want2=(int)floor(al*len+0.5); want2=min(LMAX,max(K,want2)); int av2=min(want2,avail); int blk=av2>K?av2:0; d= blk>K ? lkb::draft_rows(blk,K,lkb::cap(32,(int)P["nrun"],K),INT_MAX,0,(int)P["q"]) : min(K,avail); }
                else if(P["grow"]==0&&lng){ int blk=lkb::long_pick(len,avail,HI,LMAX,K); d= blk>K ? lkb::draft_rows(blk,K,lkb::cap(32,(int)P["nrun"],K),INT_MAX,0,(int)P["q"]) : min(K,avail); }
                }
                if(d>0){
                    int a=0; if(usecons){ while(a<d && t+a<q.rl && cdraft[a]==y[t+a]) a++; } else { while(a<d && t+a<q.rl && (*src)[j+1+a]==y[t+a]) a++; }
                    int rows=1+d; double c=1+P["cost"]*(rows-3); if(rows<3)c=1;
                    rtime+=c; long adv=1+a; if(t+adv>q.rl) adv=q.rl-t; rtok+=adv;
                    lsteps++; loff+=d; lacc+=a; ltok+=a; if(P["mask"]) for(int i=0;i<a;i++) skLook+=mk[q.ro+t+i];
                    if(fromc){csteps++;coff+=d;cacc+=a; corp_off[min(len,39)]+=d;corp_acc[min(len,39)]+=a;corp_n[min(len,39)]++;} else {hsteps++;hoff+=d;hacc+=a;hist_off[min(len,39)]+=d;hist_acc[min(len,39)]+=a;hist_n[min(len,39)]++;}
                    prevFull=(a==d); prevL=d; if(P["gmode"]>=2){ bool miss=a<d; if(!(a==d&&d>=LMAX)) alpha=min(12.0,max(0.05,alpha+P["eta"]*(P["tau"]-(miss?1.0:0.0)))); } if(P["adapt"]>0&&d>K&&a*2<d) skipLong=(int)P["adapt"];
                    for(long i=0;i<adv;i++){ H.push_back(y[t+i]); hch.addOne(H,H.size()-1);} t+=adv;
                } else {
                    u64 z=(u64)r*0x9E3779B97F4A7C15ull+t*0xBF58476D1CE4E5B9ull; z^=z>>31; z*=0x94D049BB133111EBull; z^=z>>29; double u=(z>>11)*(1.0/9007199254740992.0);
                    int x=0; if(u<P["p1"]){ x=1; double u2=fmod(u*977.0,1.0)*P["p1"]; (void)u2; z=z*0xD6E8FEB86659FD93ull; z^=z>>32; double v=(z>>11)*(1.0/9007199254740992.0); if(v<P["p2"]){ x=2; if(K>=3){ z=z*0xD6E8FEB86659FD93ull; z^=z>>32; double w3=(z>>11)*(1.0/9007199254740992.0); if(w3<P["p3"]) x=3; } } }
                    rtime+=1+(K>2?P["cost"]*(K-2):0); long adv=1+x; if(t+adv>q.rl) adv=q.rl-t; rtok+=adv; prevFull=false;prevL=0;
                    for(long i=0;i<adv;i++){ H.push_back(y[t+i]); hch.addOne(H,H.size()-1);} t+=adv;
                    if(P["chain"]&&x==2&&t<q.rl){
                        long n2=H.size(); Match m2h=find(H,hch,H.data(),n2,0,n2-1,(int)P["cap"],maxlen); Match m2c; if(P["corpus"]) m2c=find(corp,cch,H.data(),n2,lo,clen,(int)P["cap"],maxlen);
                        int l2=m2h.len; bool fc=false; long j2=m2h.j; if(m2c.len>l2&&m2c.len>=cmin){ l2=m2c.len;j2=m2c.j;fc=true; }
                        if(l2>=mmin&&l2>=4&&j2>=0){
                            int av=0; if(fc){ while(av<32&&j2+1+av<clen&&corp[j2+1+av]>=0) av++; } else av=(int)(n2-1-j2);
                            int blk=lkb::long_pick(l2,av,HI,LMAX,K); int d2= blk>K ? lkb::draft_rows(blk,K,lkb::cap(32,(int)P["nrun"],K),INT_MAX,0,(int)P["q"]) : min(K,av);
                            const vector<int>& sr= fc?corp:H; int a2=0; while(a2<d2&&t+a2<q.rl&&sr[j2+1+a2]==y[t+a2]) a2++;
                            int rows2=1+2+d2; rtime+=P["cost"]*max(0,rows2-3); long adv2=a2; if(t+adv2>q.rl) adv2=q.rl-t; rtok+=adv2;
                            for(long i=0;i<adv2;i++){ H.push_back(y[t+i]); hch.addOne(H,H.size()-1);} t+=adv2;
                        }
                    }
                }
                { bool curLong=HI>0&&len>=HI&&LMAX>K&&len>=mmin; long ix2=P["ahead"]>0? (P["firstonly"]? (((long)lf.size()%(long)P["ahead"])==0?(long)lf.size()-1:-1) : ((long)lf.size()/(long)P["ahead"])*(long)P["ahead"]-1) : (long)lf.size()-lagN; bool cf=(lagN>0||P["ahead"]>0)&&ix2>=0&&lf[ix2]; if((lagN>0||P["ahead"]>0)&&cf&&!(d>K)) rtime+=P["cost"]*max(0,Leff-K); lf.push_back(curLong); }
                tsteps++;
            }
            if(P["mask"]) for(long i=0;i<q.rl;i++) skTot+=mk[q.ro+i];
            rtok+=1; rtime+=1; ttok+=rtok; ttime+=rtime; cnt++;
        }
        feed(r); addrep(r);
    }
    if(P["dedupe"]||P["notink"]) printf("corpus: added %ld replies, skipped %ld, corpus tokens %zu\n",nadd,nskip,corp.size());
    double basetp=1+P["p1"]+P["p1"]*P["p2"];
    printf("replies=%d tokens=%.0f steps=%.0f tok/step=%.4f cost-adj throughput=%.4f vs base %.4f (%+.2f%%)\n",cnt,ttok,tsteps,ttok/tsteps,ttok/ttime,basetp,100*(ttok/ttime/basetp-1));
    printf("lookup steps/100=%.2f accepted-share=%.2f%% offered/step=%.2f accept=%.1f%%  | hist steps %.0f acc %.1f%% | corpus steps %.0f acc %.1f%%\n",100*lsteps/tsteps,100*ltok/ttok,loff/max(1.0,lsteps),100*lacc/max(1.0,loff),hsteps,100*hacc/max(1.0,hoff),csteps,100*cacc/max(1.0,coff));
    if(P["mask"]) printf("skeleton tokens %.0f of %.0f (%.2f%%); taken from lookup drafts %.0f (%.1f%% of skeleton)\n",skTot,ttok,100*skTot/ttok,skLook,100*skLook/max(1.0,skTot));
    if(P["dump"]){ printf("len: hist(n,acc%%,offs) corpus(n,acc%%,offs)\n"); for(int l=4;l<40;l++) printf("%2d: %7ld %5.1f%% %7ld | %7ld %5.1f%% %7ld\n",l,hist_n[l],100.0*hist_acc[l]/max(1L,hist_off[l]),hist_off[l],corp_n[l],100.0*corp_acc[l]/max(1L,corp_off[l]),corp_off[l]); }
}
