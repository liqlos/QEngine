#!/bin/bash
# bench/w64/topo.sh - measure the real interconnect of this node and record it.
#
# Stand: 2x RTX 3090 (SM86). GPU0 sits behind the chipset (PCIe 3.0 x4), GPU1 in a
# CPU root port (PCIe 4.0 x16). NVLink: none. 48 GiB of VRAM, not one pool.
#
# WHAT IT WRITES (everything under /tmp/topo/<stamp>/, nothing else is touched):
#   run.log            every step, with the reason for every skip
#   meta.txt           host, kernel, driver, GPU list, the script hash
#   smi-q.txt          nvidia-smi -q: clocks, power, PCIe gen/width, memory
#   smi-topo.txt       nvidia-smi topo -m: the P2P matrix and the PHB/NODE/SYS class
#   smi-csv.txt        the query fields the tables are built from
#   lspci-*.txt        lspci -vv of each GPU (best effort: LnkSta needs root)
#   links-idle.txt     /sys link state at idle - WARNING: ASPM parks the link at Gen1
#   links-loaded.txt   the same under a pinned-copy load: THIS is the trained gen/width
#   build/topo.cu      the probe source, build/topo_cuda the binary and the build log
#   cuda.txt           the probe output, ending with the GPU | dir | GB/s | lat_us table
#   nccl-*.txt         all_reduce_perf, only when nccl-tests is present
#   summary.txt        the compact facts and the numbers the plan derives from them
#
# HOW IT BUILDS: a plain nvcc build on the host, no container. That is the primary
# path: the node has /usr/local/cuda-13.3 and the probe needs nothing but the toolkit.
# The repo docker convention (bench/w64/ab.py: docker run --gpus "device=0,1" --ipc
# host --ulimit memlock=-1 --security-opt label=disable) is kept as an explicit
# fallback for a node without a toolkit: TOPO_IN_DOCKER=1, or no nvcc on the host.
# It never pulls an image unless TOPO_PULL=1.
#
# WHAT IT NEVER DOES: no sudo; no writes outside /tmp/topo; no clock, power or
# persistence-mode changes; no ACS or IOMMU changes; no driver or module changes; no
# GPU work beyond its own copies. It is safe to repeat: every run gets a fresh
# directory and the probe releases the peer access it enables.
#
# usage: bench/w64/topo.sh [--check] [--quiet]
#   --check   verify the prerequisites and print what would run, then exit
#   env: TOPO_ROOT (default /tmp/topo)  TOPO_MB (MiB per transfer, default 128)
#        TOPO_HOLD (seconds of link load, default 5)  TOPO_NVCC  TOPO_GPUS (0,1)
#        TOPO_IN_DOCKER=1  TOPO_IMG  TOPO_PULL=1  TOPO_NCCL=0
#        TOPO_NCCL_TESTS=/path/to/all_reduce_perf  TOPO_PP_ROW (bytes, 32768)
#        TOPO_STEP_MS (decode step the plan compares against, 9)
#
set -u
umask 022
export LC_ALL=C

VERSION=topo-v1
ROOT=${TOPO_ROOT:-/tmp/topo}
MB=${TOPO_MB:-128}
HOLD=${TOPO_HOLD:-5}
GPUS=${TOPO_GPUS:-0,1}
PPROW=${TOPO_PP_ROW:-32768}
STEPMS=${TOPO_STEP_MS:-9}
CHECK=0
QUIET=${TOPO_QUIET:-0}
for a in "$@"; do
  case "$a" in
    --check) CHECK=1 ;;
    --quiet) QUIET=1 ;;
    -h|--help) sed -n "2,45p" "$0"; exit 0 ;;
    *) printf "topo: unknown argument %s (try --help)\n" "$a" >&2; exit 2 ;;
  esac
done

need() { command -v "$1" >/dev/null 2>&1; }
die()  { printf "topo: %s\n" "$*" >&2; exit 1; }
say()  { [ "$QUIET" = 1 ] || printf "%s\n" "$*"; }

find_nvcc() {
  if [ -n "${TOPO_NVCC:-}" ] && [ -x "${TOPO_NVCC}" ]; then printf "%s\n" "$TOPO_NVCC"; return 0; fi
  if need nvcc; then command -v nvcc; return 0; fi
  local c last=""
  for c in $(ls -d /usr/local/cuda*/bin/nvcc 2>/dev/null | sort -V); do last=$c; done
  [ -n "$last" ] && { printf "%s\n" "$last"; return 0; }
  return 1
}

need nvidia-smi || die "nvidia-smi not found: this script measures a GPU node"
NGPU=$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | wc -l)
[ "${NGPU:-0}" -ge 1 ] || die "nvidia-smi sees no GPU"
NVCC=$(find_nvcc || true)
NCCLT=${TOPO_NCCL_TESTS:-}
[ -z "$NCCLT" ] && need all_reduce_perf && NCCLT=$(command -v all_reduce_perf)

if [ "$CHECK" = 1 ]; then
  printf "%-22s %s\n" "gpus" "$NGPU"
  printf "%-22s %s\n" "pci bus ids" "$(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader | tr "\n" " ")"
  printf "%-22s %s\n" "nvidia-smi" "$(nvidia-smi --version 2>/dev/null | head -1)"
  printf "%-22s %s\n" "nvcc" "${NVCC:-MISSING - the docker fallback would be used}"
  printf "%-22s %s\n" "sysfs links" "$( [ -r /sys/bus/pci/devices ] && echo readable || echo BLOCKED )"
  printf "%-22s %s\n" "lspci" "$(need lspci && echo present || echo missing)"
  printf "%-22s %s\n" "docker" "$(need docker && echo present || echo missing)"
  printf "%-22s %s\n" "nccl-tests" "${NCCLT:-missing - the NCCL section will be skipped}"
  printf "%-22s %s\n" "output root" "$ROOT"
  printf "%-22s %s\n" "pp row bytes" "$PPROW"
  exit 0
fi

mkdir -p "$ROOT" || die "cannot create $ROOT"
STAMP=$(date +%Y%m%dT%H%M%S)
OUT=$(mktemp -d "$ROOT/$STAMP.XXXXXX" 2>/dev/null) || die "mktemp failed under $ROOT"
LOGFILE=$OUT/run.log
BIN=""
CONTAINER=""
HOLDPID=""

log()  { printf "[topo %s] %s\n" "$(date +%H:%M:%S)" "$*" | tee -a "$LOGFILE"; }
skip() { printf "SKIP  %-22s %s\n" "$1" "$2" | tee -a "$LOGFILE" "$OUT/skips.txt"; }

cleanup() {
  [ -n "${HOLDPID:-}" ] && kill "$HOLDPID" 2>/dev/null
  if [ -n "${CONTAINER:-}" ] && need docker; then docker rm -f "$CONTAINER" >/dev/null 2>&1; fi
  return 0
}
trap cleanup EXIT INT TERM

GPU_BUSES=$(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader 2>/dev/null | tr "A-Z" "a-z" | while read -r b; do printf "%s\n" "$b" | rev | cut -c1-12 | rev; done)

# --------------------------------------------------------------------------- inventory
sec_inventory() {
  {
    echo "script: $VERSION  hash: $(sha256sum "$0" 2>/dev/null | cut -d" " -f1)"
    echo "stamp: $STAMP  host: $(hostname)  user: $(id -un)"
    uname -a
    [ -r /proc/driver/nvidia/version ] && grep -v "^$" /proc/driver/nvidia/version
    echo "cpus: $(nproc)  $(grep -m1 "model name" /proc/cpuinfo 2>/dev/null | cut -d: -f2- | sed "s/^ *//")"
  } > "$OUT/meta.txt" 2>&1
  log "inventory -> meta.txt"

  nvidia-smi -L > "$OUT/smi-L.txt" 2>&1 || skip "nvidia-smi -L" "failed"
  nvidia-smi -q > "$OUT/smi-q.txt" 2>&1 || skip "nvidia-smi -q" "failed"
  nvidia-smi -q -d CLOCK,POWER > "$OUT/smi-q-clock-power.txt" 2>&1 \
    || skip "nvidia-smi -q -d" "this driver rejects the -d set; smi-q.txt has all of it"
  # (-d PCI is rejected by driver 615.71.09: the PCIe block comes from smi-q.txt and the csv below)
  nvidia-smi topo -m > "$OUT/smi-topo.txt" 2>&1 || skip "nvidia-smi topo" "failed"
  nvidia-smi --query-gpu=index,name,uuid,pci.bus_id,memory.total,memory.used,memory.reserved,temperature.gpu \
    --format=csv > "$OUT/smi-csv.txt" 2>&1 || skip "nvidia-smi query core" "failed"
  nvidia-smi --query-gpu=index,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max,clocks.current.sm,clocks.max.sm,clocks.current.memory,power.draw,power.limit \
    --format=csv > "$OUT/smi-csv-pcie-clocks.txt" 2>&1 \
    || skip "nvidia-smi query pcie/clocks" "field set not supported by this driver"
  log "nvidia-smi -q / topo -m / csv -> smi-*.txt"

  if need lspci; then
    lspci -nn > "$OUT/lspci-list.txt" 2>&1 || true
    for b in $GPU_BUSES; do
      bus=${b#????:}
      safe=$(printf "%s" "$bus" | tr ":" "_")
      lspci -vv -s "$bus" > "$OUT/lspci-gpu-$safe.txt" 2>&1 || true
      if ! grep -q "LnkSta:" "$OUT/lspci-gpu-$safe.txt" 2>/dev/null; then
        printf "%s\n" "# LnkSta/LnkCap are missing: unprivileged lspci cannot read that part of config space." >> "$OUT/lspci-gpu-$safe.txt"
        printf "%s\n" "# sysfs (links-*.txt) is the authority here; root would add lspci." >> "$OUT/lspci-gpu-$safe.txt"
      fi
    done
    log "lspci -vv per GPU -> lspci-gpu-*.txt (LnkSta needs root; sysfs is the fallback)"
  else
    skip "lspci" "lspci not installed; sysfs links are still recorded"
  fi
}

# --------------------------------------------------------------------------- /sys link truth
# One line per level: gpu level pci cur_gt cur_w max_gt max_w class numa theo_gbs
snapshot_links() {  # $1 = file, $2 = state label
  {
    printf "# %s state, %s\n" "$2" "$(date -Is)"
    printf "# gpu level pci cur_gt cur_w max_gt max_w class numa theo_gbs(level0, 128/130)\n"
    local gi=0 cur lvl d gt w mgt mw cls nu th
    for b in $GPU_BUSES; do
      cur=$b; lvl=0
      while [ "$lvl" -lt 8 ]; do
        d=/sys/bus/pci/devices/$cur
        [ -d "$d" ] || break
        gt=$(cat "$d/current_link_speed" 2>/dev/null); gt=${gt%% *}; gt=${gt:-?}
        w=$(cat "$d/current_link_width" 2>/dev/null); w=${w:-?}
        mgt=$(cat "$d/max_link_speed" 2>/dev/null); mgt=${mgt%% *}; mgt=${mgt:-?}
        mw=$(cat "$d/max_link_width" 2>/dev/null); mw=${mw:-?}
        cls=$(cat "$d/class" 2>/dev/null); cls=${cls:-?}
        nu=$(cat "$d/numa_node" 2>/dev/null); nu=${nu:-?}
        th=-
        if [ "$lvl" = 0 ]; then
          th=$(awk -v a="$gt" -v b="$w" 'BEGIN{ if (a+0>0 && b+0>0) printf "%.2f", a*b*128/130/8; else printf "-" }')
        fi
        printf "%s %s %s %s %s %s %s %s %s %s\n" "$gi" "$lvl" "$cur" "$gt" "$w" "$mgt" "$mw" "$cls" "$nu" "$th"
        cur=$(basename "$(dirname "$(readlink -f "$d")")")
        [ "$cur" = devices ] && break
        lvl=$((lvl + 1))
      done
      gi=$((gi + 1))
    done
  } > "$1" 2>/dev/null
}

links_table() {  # $1 = links file -> aligned table on stdout
  awk 'NR>2 && NF>=10 { role=($2==0)?"card":(($2==1)?"port1":"port" $2);
        printf "  GPU%-2s %-6s %-14s cur %-5s x%-2s  max %-5s x%-2s  %s%s\n",
               $1, role, $3, $4, $5, $6, $7,
               ($9=="-1" ? "numa? " : "numa" $9 " "),
               ($10=="-" ? "" : $10 " GB/s theoretical") }' "$1"
}

# --------------------------------------------------------------------------- trained link under load
sec_links() {
  snapshot_links "$OUT/links-idle.txt" "idle"
  log "links at idle -> links-idle.txt (ASPM parks an idle link at 2.5 GT/s: not the trained speed)"
  if [ -z "$BIN" ]; then
    skip "links under load" "no probe binary, see the build section"
    return 0
  fi
  "$BIN" --hold "$HOLD" >/dev/null 2>&1 &
  HOLDPID=$!
  sleep 1
  snapshot_links "$OUT/links-loaded.txt" "under $HOLD s of pinned copies"
  nvidia-smi --query-gpu=index,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max,clocks.current.sm,power.draw --format=csv > "$OUT/smi-pcie-loaded.txt" 2>&1 || true
  wait "$HOLDPID" 2>/dev/null
  HOLDPID=""
  log "links under load -> links-loaded.txt (the trained gen/width)"
}

# --------------------------------------------------------------------------- build
build_probe() {
  mkdir -p "$OUT/build" || { skip "build" "cannot create $OUT/build"; return 0; }
  cp "$OUT/src/topo.cu" "$OUT/build/topo.cu" 2>/dev/null || true
  if [ ! -s "$OUT/build/topo.cu" ]; then skip "build" "the probe source was not written"; return 0; fi

  if [ -n "$NVCC" ]; then
    {
      echo "# $($NVCC --version 2>&1 | tail -2 | tr "\n" " ")"
      echo "# $NVCC -O2 -std=c++14 -arch=sm_86 -o topo_cuda topo.cu -lpthread"
    } > "$OUT/build/build.log"
    if ( cd "$OUT/build" && "$NVCC" -O2 -std=c++14 -arch=sm_86 -o topo_cuda topo.cu -lpthread >> build.log 2>&1 ); then
      BIN=$OUT/build/topo_cuda
      log "built with $NVCC -> $BIN"
      return 0
    fi
    skip "nvcc build" "see build/build.log; trying the docker fallback"
  else
    skip "host nvcc" "no nvcc on PATH or under /usr/local/cuda*"
  fi

  if [ "${TOPO_IN_DOCKER:-0}" != 1 ] && [ -n "$NVCC" ]; then return 0; fi
  need docker || { skip "docker fallback" "docker not installed"; return 0; }
  local img=${TOPO_IMG:-nvidia/cuda:13.3.0-devel-ubuntu24.04}
  if [ "${TOPO_PULL:-0}" != 1 ] && ! docker image inspect "$img" >/dev/null 2>&1; then
    skip "docker fallback" "image $img is not local (TOPO_PULL=1 pulls it) and there is no host nvcc"
    return 0
  fi
  [ "${TOPO_PULL:-0}" = 1 ] && docker pull "$img" >> "$OUT/build/build.log" 2>&1
  CONTAINER=topo-build-$$
  if docker run --rm --name "$CONTAINER" --gpus "device=$GPUS" --ipc host --ulimit memlock=-1 \
       --security-opt label=disable -v "$OUT/build:/build" "$img" \
       bash -lc "nvcc -O2 -std=c++14 -arch=sm_86 -o /build/topo_cuda /build/topo.cu -lpthread" >> "$OUT/build/build.log" 2>&1; then
    BIN=$OUT/build/topo_cuda
    log "built in $img -> $BIN (repo docker convention, see bench/w64/ab.py)"
  else
    skip "docker build" "see build/build.log"
  fi
  CONTAINER=""
}

write_src() {
  mkdir -p "$OUT/src" || return 1
  cat > "$OUT/src/topo.cu" <<'TOPO_CU_EOF'
// topo.cu - read-only interconnect probe for the 2x RTX 3090 (SM86) node.
//
// It allocates, copies, times and prints. The only device state it changes is peer
// access, enabled and released inside this process (cudaDeviceEnablePeerAccess /
// cudaDeviceDisablePeerAccess). It does not touch clocks, power limits, persistence
// mode, ACS, IOMMU, the driver or any file outside its own output directory.
//
// Output protocol (parsed by bench/w64/topo.sh):
//   DEV    <i> <name> ...            one line per visible device
//   PEER   canAccessPeer ...         the raw P2P capability, before enabling
//   ERR    <what> <err>              a subtest failed; the rest continues
//   SKIP   <what> <why>              a subtest cannot run on this machine
//   TAX    <kind> <ratio> <detail>   kernel slowdown while a copy runs next to it
//   --- TABLE --- / --- END ---      GPU | dir | GB/s | lat_us
//
// Build: nvcc -O2 -std=c++14 -arch=sm_86 -o topo_cuda topo.cu -lpthread
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdarg>
#include <cmath>
#include <algorithm>
#include <chrono>
#include <string>
#include <vector>
#include <thread>
#include <atomic>
#include <cuda_runtime.h>

static double now_s() {
  using C = std::chrono::steady_clock;
  static const C::time_point t0 = C::now();
  return std::chrono::duration<double>(C::now() - t0).count();
}

struct Row { std::string gpu, dir; double gbps, lat_us; };
static std::vector<Row> g_rows;

static void out(const char* fmt, ...) {
  va_list ap; va_start(ap, fmt); vprintf(fmt, ap); va_end(ap); printf("\n"); fflush(stdout);
}
static void R(const char* gpu, const char* dir, double gbps, double lat_us) {
  Row r; r.gpu = gpu; r.dir = dir; r.gbps = gbps; r.lat_us = lat_us; g_rows.push_back(r);
}
static bool ck(const char* what, cudaError_t e) {
  if (e == cudaSuccess) return true;
  out("ERR\t%s\t%s: %s", what, cudaGetErrorName(e), cudaGetErrorString(e));
  return false;
}

// ---------------------------------------------------------------- kernels
__global__ void k_copy4(const float4* __restrict__ s, float4* __restrict__ d, size_t n4) {
  const size_t st = (size_t)blockDim.x * gridDim.x;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += st) d[i] = s[i];
}
__global__ void k_read4(const float4* __restrict__ s, size_t n4, float* __restrict__ sink) {
  const size_t st = (size_t)blockDim.x * gridDim.x;
  float a = 0.f;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += st) {
    const float4 v = s[i]; a += v.x + v.y + v.z + v.w;
  }
  if (a == 1.2345678e+30f) *sink = a;   // never true: keeps the loads, adds no store traffic
}
__global__ void k_write4(float4* __restrict__ d, size_t n4, float v) {
  const float4 q = make_float4(v, v, v, v);
  const size_t st = (size_t)blockDim.x * gridDim.x;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += st) d[i] = q;
}
__global__ void k_fma(float* __restrict__ p, int iters) {
  float a = p[threadIdx.x & 31] * 1.0000001f;
  const float b = 1.000001f, c = 0.0000001f;
  for (int i = 0; i < iters; i++) a = fmaf(a, b, c);   // serial chain: not optimisable
  if (a == 1234.5678f) p[0] = a;
}

static int grid_for(size_t n4) {
  long long g = (long long)((n4 + 255) / 256);
  if (g < 1) g = 1;
  if (g > 2048) g = 2048;
  return (int)g;
}

// ---------------------------------------------------------------- timing helpers
template <class F> static double gbps_of(size_t bytes, int reps, F f) {
  f();                                        // warm up: allocations, first touch, link training
  double best = 1e30;
  for (int i = 0; i < reps; i++) {
    const double t0 = now_s(); f(); const double dt = now_s() - t0;
    if (dt > 0 && dt < best) best = dt;
  }
  if (best > 1e29) return -1.0;
  return (double)bytes / best / 1e9;
}
template <class F> static double lat_us_of(int reps, F f) {
  std::vector<double> v; v.reserve((size_t)reps);
  for (int i = 0; i < reps; i++) { const double t0 = now_s(); f(); v.push_back((now_s() - t0) * 1e6); }
  if (v.empty()) return -1.0;
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

// ---------------------------------------------------------------- the uplink of one card
static void pcie_tests(int dev, size_t big) {
  char g[16]; snprintf(g, sizeof g, "%d", dev);
  if (!ck("setDevice", cudaSetDevice(dev))) return;

  void* hp = nullptr;                    // pinned host
  void* hpg = nullptr;                   // pageable host
  void* dp = nullptr;
  void* dp2 = nullptr;
  if (!ck("cudaHostAlloc", cudaHostAlloc(&hp, big, cudaHostAllocPortable))) return;
  if (!ck("cudaMalloc dp", cudaMalloc(&dp, big))) return;
  if (!ck("cudaMalloc dp2", cudaMalloc(&dp2, big))) return;
  hpg = malloc(big);
  memset(hp, 1, big);
  if (hpg) memset(hpg, 1, big);
  cudaMemset(dp, 0, big);

  cudaStream_t st = nullptr, st2 = nullptr;
  if (!ck("stream", cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking))) return;
  if (!ck("stream", cudaStreamCreateWithFlags(&st2, cudaStreamNonBlocking))) return;

  void* sp = nullptr; void* sd = nullptr;
  cudaHostAlloc(&sp, 4096, cudaHostAllocPortable);
  cudaMalloc(&sd, 4096);

  auto h2d = [&](void* d, const void* h, size_t n) {
    cudaMemcpyAsync(d, h, n, cudaMemcpyHostToDevice, st); cudaStreamSynchronize(st);
  };
  auto d2h = [&](void* h, const void* d, size_t n) {
    cudaMemcpyAsync(h, d, n, cudaMemcpyDeviceToHost, st); cudaStreamSynchronize(st);
  };

  R(g, "H2D pinned", gbps_of(big, 5, [&] { h2d(dp, hp, big); }), lat_us_of(30, [&] { h2d(sd, sp, 4096); }));
  R(g, "D2H pinned", gbps_of(big, 5, [&] { d2h(hp, dp, big); }), lat_us_of(30, [&] { d2h(sp, sd, 4096); }));
  if (hpg) {
    R(g, "H2D pageable", gbps_of(big, 5, [&] { h2d(dp, hpg, big); }), -1.0);
    R(g, "D2H pageable", gbps_of(big, 5, [&] { d2h(hpg, dp, big); }), -1.0);
  }

  // both directions at once: PCIe is full duplex, and a pipeline stage both sends its
  // rows and receives the next ones in the same step, so the sum is the useful number.
  {
    const size_t half = (big / 2) & ~((size_t)4095);
    char* hpp = (char*)hp;
    char* dpp = (char*)dp;
    double best = 1e30;
    for (int i = 0; i < 4; i++) {
      const double t0 = now_s();
      cudaMemcpyAsync(dp, hp, half, cudaMemcpyHostToDevice, st);
      cudaMemcpyAsync(hpp + half, dpp + half, half, cudaMemcpyDeviceToHost, st2);
      cudaStreamSynchronize(st); cudaStreamSynchronize(st2);
      const double dt = now_s() - t0; if (dt > 0 && dt < best) best = dt;
    }
    R(g, "H2D+D2H duplex (sum)", best < 1e29 ? (double)(2 * half) / best / 1e9 : -1.0, -1.0);
  }

  // VRAM to VRAM, kernel side: this is HBM, not PCIe. A healthy card shows ~800 GB/s.
  {
    const int grd = grid_for(big / 16);
    double best = 1e30;
    for (int i = 0; i < 4; i++) {
      const double t0 = now_s();
      k_copy4<<<grd, 256, 0, st>>>((const float4*)dp, (float4*)dp2, big / 16);
      cudaStreamSynchronize(st);
      const double dt = now_s() - t0; if (dt > 0 && dt < best) best = dt;
    }
    R(g, "VRAM copy (kernel)", best < 1e29 ? (double)(2 * big) / best / 1e9 : -1.0, -1.0);
  }

  cudaFree(sd); cudaFreeHost(sp);
  cudaStreamDestroy(st); cudaStreamDestroy(st2);
  cudaFree(dp); cudaFree(dp2); cudaFreeHost(hp); free(hpg);
}

// ---------------------------------------------------------------- peer copies
// Measured BEFORE peer access is enabled: this is the path the driver stages through
// host memory, the one a board without working P2P is left with.
static void peer_copy(int s, int d, size_t bytes, const char* label) {
  char tag[24]; snprintf(tag, sizeof tag, "%d>%d", s, d);
  void* ps = nullptr; void* pd = nullptr;
  if (!ck("setDevice", cudaSetDevice(s))) return;
  if (!ck("cudaMalloc src", cudaMalloc(&ps, bytes))) return;
  if (!ck("setDevice", cudaSetDevice(d))) { cudaFree(ps); return; }
  if (!ck("cudaMalloc dst", cudaMalloc(&pd, bytes))) { cudaFree(ps); return; }
  cudaSetDevice(s);
  cudaMemsetAsync(ps, 3, bytes, 0);
  cudaDeviceSynchronize();
  cudaStream_t st = nullptr;
  if (!ck("stream", cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking))) { cudaFree(ps); cudaFree(pd); return; }
  bool ok = true;
  auto cp = [&]() {
    const cudaError_t e = cudaMemcpyPeerAsync(pd, d, ps, s, bytes, st);
    if (e != cudaSuccess) { ck("cudaMemcpyPeerAsync", e); ok = false; return; }
    const cudaError_t e2 = cudaStreamSynchronize(st);
    if (e2 != cudaSuccess) { ck("peer sync", e2); ok = false; }
  };
  const double gb = gbps_of(bytes, 3, cp);
  if (ok && gb > 0) {
    void* h8 = nullptr;
    cudaHostAlloc(&h8, 8, cudaHostAllocPortable);
    const double lat = lat_us_of(50, [&] {
      cudaMemcpyPeerAsync(pd, d, ps, s, 8, st); cudaStreamSynchronize(st);
    });
    R(tag, label, gb, lat);
    cudaFreeHost(h8);
  } else if (ok) {
    R(tag, label, -1.0, -1.0);
  }
  cudaStreamDestroy(st); cudaFree(ps); cudaFree(pd);
}

// SM-side peer access: a kernel on acc writing into, then reading from, memory of other.
// This is the transport the engine actually uses when P2P is on (not the copy engine).
static void sm_peer(int acc, int other, size_t big) {
  void* p_other = nullptr; void* p_acc = nullptr; void* sink = nullptr;
  if (!ck("setDevice", cudaSetDevice(other))) return;
  if (!ck("cudaMalloc other", cudaMalloc(&p_other, big))) return;
  if (!ck("setDevice", cudaSetDevice(acc))) { cudaFree(p_other); return; }
  if (!ck("cudaMalloc acc", cudaMalloc(&p_acc, big))) { cudaFree(p_other); return; }
  if (!ck("cudaMalloc sink", cudaMalloc(&sink, 4))) { cudaFree(p_other); cudaFree(p_acc); return; }
  cudaMemset(p_acc, 6, big);
  cudaDeviceSynchronize();
  cudaStream_t st = nullptr;
  if (!ck("stream", cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking))) { cudaFree(p_other); cudaFree(p_acc); cudaFree(sink); return; }
  const int grd = grid_for(big / 16);
  const size_t n4 = big / 16;

  {  // push: store into the other card
    double best = 1e30;
    for (int i = 0; i < 4; i++) {
      const double t0 = now_s();
      k_write4<<<grd, 256, 0, st>>>((float4*)p_other, n4, 1.f);
      cudaStreamSynchronize(st);
      const double dt = now_s() - t0; if (dt > 0 && dt < best) best = dt;
    }
    char tag[24]; snprintf(tag, sizeof tag, "%d>%d", acc, other);
    R(tag, "SM store into peer (push)", best < 1e29 ? (double)big / best / 1e9 : -1.0, -1.0);
  }
  {  // pull: read the other card memory from here
    double best = 1e30;
    for (int i = 0; i < 4; i++) {
      const double t0 = now_s();
      k_read4<<<grd, 256, 0, st>>>((const float4*)p_other, n4, (float*)sink);
      cudaStreamSynchronize(st);
      const double dt = now_s() - t0; if (dt > 0 && dt < best) best = dt;
    }
    char tag[24]; snprintf(tag, sizeof tag, "%d<%d", acc, other);
    R(tag, "SM load from peer (pull)", best < 1e29 ? (double)big / best / 1e9 : -1.0, -1.0);
  }

  cudaStreamDestroy(st); cudaFree(p_other); cudaFree(p_acc); cudaFree(sink);
}

// ---------------------------------------------------------------- co-run tax
static double fma_ms(int dev, int iters) {
  if (cudaSetDevice(dev) != cudaSuccess) return -1.0;
  float* p = nullptr;
  if (cudaMalloc(&p, 4096) != cudaSuccess) return -1.0;
  cudaEvent_t e0 = nullptr, e1 = nullptr;
  cudaEventCreate(&e0); cudaEventCreate(&e1);
  double best = 1e30;
  for (int r = 0; r < 3; r++) {
    cudaEventRecord(e0);
    for (int k = 0; k < 5; k++) k_fma<<<1024, 256>>>(p, iters);
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float ms = 0.f;
    cudaEventElapsedTime(&ms, e0, e1);
    if (ms > 0 && (double)ms < best) best = (double)ms;
  }
  cudaFree(p); cudaEventDestroy(e0); cudaEventDestroy(e1);
  return best > 1e29 ? -1.0 : best;
}

// The tax is exactly what FLASH_COMM=auto compares against QE_COMM_TAX (docs/advanced.md):
// how much a kernel on the receiving card slows down while the transfer runs next to it.
static void co_run_tax(int kdev, int srcdev, int dstdev, size_t bytes, int iters, int peer) {
  const double alone = fma_ms(kdev, iters);
  if (alone <= 0) { out("SKIP\tco-run tax\tfma kernel failed on device %d", kdev); return; }
  std::atomic<int> stop(0);
  std::atomic<int> ready(0);
  std::thread t([&]() {
    if (cudaSetDevice(srcdev) != cudaSuccess) { ready.store(1); stop.store(1); return; }
    void* h = nullptr; void* sbuf = nullptr; void* dbuf = nullptr;
    cudaHostAlloc(&h, bytes, cudaHostAllocPortable);
    memset(h, 5, bytes);
    cudaMalloc(&sbuf, bytes);
    if (peer) {
      cudaSetDevice(dstdev);
      cudaMalloc(&dbuf, bytes);
      cudaSetDevice(srcdev);
    }
    cudaStream_t st = nullptr;
    cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking);
    ready.store(1);
    while (!stop.load()) {
      if (peer) cudaMemcpyPeerAsync(dbuf, dstdev, sbuf, srcdev, bytes, st);
      else cudaMemcpyAsync(sbuf, h, bytes, cudaMemcpyHostToDevice, st);
      cudaStreamSynchronize(st);
    }
    cudaStreamDestroy(st);
    cudaFreeHost(h); cudaFree(sbuf);
    if (dbuf) cudaFree(dbuf);
  });
  while (ready.load() == 0) std::this_thread::yield();
  const double loaded = fma_ms(kdev, iters);
  stop.store(1);
  t.join();
  if (loaded <= 0) { out("SKIP\tco-run tax\tsecond measurement failed"); return; }
  out("TAX\t%s\t%.2f\t%.3f ms alone, %.3f ms loaded, kernel on GPU%d, %zu MiB",
      peer ? "peer-write" : "H2D", loaded / alone, alone, loaded, kdev, bytes >> 20);
}

// ---------------------------------------------------------------- both cards at once
struct SimArg { int dev; size_t bytes; int d2h; std::atomic<int>* go; std::atomic<int>* done; double gbps; };

static void sim_worker(SimArg* a) {
  a->gbps = -1.0;
  if (cudaSetDevice(a->dev) != cudaSuccess) { a->done->fetch_add(1); return; }
  void* h = nullptr; void* d = nullptr;
  cudaHostAlloc(&h, a->bytes, cudaHostAllocPortable);
  cudaMalloc(&d, a->bytes);
  memset(h, 7, a->bytes);
  cudaMemset(d, 0, a->bytes);
  cudaStream_t st = nullptr;
  cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking);
  const cudaMemcpyKind k = a->d2h ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice;
  for (int i = 0; i < 2; i++) {                                  // warm up, then a barrier
    cudaMemcpyAsync(a->d2h ? h : d, a->d2h ? d : h, a->bytes, k, st);
    cudaStreamSynchronize(st);
  }
  while (a->go->load() == 0) std::this_thread::yield();
  const double t0 = now_s();
  for (int i = 0; i < 6; i++) {
    cudaMemcpyAsync(a->d2h ? h : d, a->d2h ? d : h, a->bytes, k, st);
    cudaStreamSynchronize(st);
  }
  const double dt = now_s() - t0;
  if (dt > 0) a->gbps = (double)(6 * a->bytes) / dt / 1e9;
  cudaStreamDestroy(st); cudaFreeHost(h); cudaFree(d);
  a->done->fetch_add(1);
}

static void simult(int n, size_t bytes, int mixed) {
  if (n < 2) { out("SKIP\tsimultaneous both cards\tfewer than 2 devices"); return; }
  std::atomic<int> go(0), done(0);
  SimArg a; a.dev = 0; a.bytes = bytes; a.d2h = 0; a.go = &go; a.done = &done; a.gbps = -1;
  SimArg b; b.dev = 1; b.bytes = bytes; b.d2h = mixed ? 1 : 0; b.go = &go; b.done = &done; b.gbps = -1;
  std::thread t1(sim_worker, &a), t2(sim_worker, &b);
  go.store(1);
  t1.join(); t2.join();
  if (mixed) {
    R("0", "both cards at once (H2D)", a.gbps, -1.0);
    R("1", "both cards at once (D2H)", b.gbps, -1.0);
  } else {
    R("0", "both cards at once (H2D)", a.gbps, -1.0);
    R("1", "both cards at once (H2D)", b.gbps, -1.0);
  }
  if (a.gbps > 0 && b.gbps > 0) R("both", "sum of the two legs", a.gbps + b.gbps, -1.0);
}

// ---------------------------------------------------------------- --hold: keep the links trained
// sysfs and NVML report Gen1 at idle (ASPM); the trained speed only shows under load.
static void hold_run(int n, int secs) {
  const double end = now_s() + secs;
  std::vector<std::thread> th;
  for (int d = 0; d < n; d++) {
    th.emplace_back([d, end]() {
      if (cudaSetDevice(d) != cudaSuccess) return;
      const size_t bytes = 32ull << 20;
      void* h = nullptr; void* v = nullptr;
      cudaHostAlloc(&h, bytes, cudaHostAllocPortable);
      cudaMalloc(&v, bytes);
      memset(h, 9, bytes);
      while (now_s() < end) {
        cudaMemcpyAsync(v, h, bytes, cudaMemcpyHostToDevice, 0);
        cudaMemcpyAsync(h, v, bytes, cudaMemcpyDeviceToHost, 0);
        cudaDeviceSynchronize();
      }
      cudaFree(v); cudaFreeHost(h);
    });
  }
  for (size_t i = 0; i < th.size(); i++) th[i].join();
}

static void print_table() {
  out("--- TABLE ---");
  out("%-6s %-34s %8s %9s", "GPU", "dir", "GB/s", "lat_us");
  for (size_t i = 0; i < g_rows.size(); i++) {
    const Row& r = g_rows[i];
    if (r.gbps < 0) out("%-6s %-34s %8s %9.1f", r.gpu.c_str(), r.dir.c_str(), "-", r.lat_us);
    else out("%-6s %-34s %8.2f %9.1f", r.gpu.c_str(), r.dir.c_str(), r.gbps, r.lat_us);
  }
  out("--- END ---");
}

int main(int argc, char** argv) {
  int hold = 0;
  size_t mb = 128;
  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "--hold") && i + 1 < argc) hold = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--mb") && i + 1 < argc) mb = (size_t)atoi(argv[++i]);
    else if (!strcmp(argv[i], "--help")) { printf("usage: topo_cuda [--hold SECONDS] [--mb MiB]\n"); return 0; }
  }
  int n = 0;
  const cudaError_t e = cudaGetDeviceCount(&n);
  if (e != cudaSuccess || n < 1) { out("ERR\tno CUDA devices\t%s", cudaGetErrorString(e)); return 2; }
  if (hold > 0) { hold_run(n, hold); return 0; }

  out("# topo_cuda: %d device(s), %zu MiB per transfer", n, mb);
  for (int d = 0; d < n; d++) {
    cudaDeviceProp p;
    if (cudaGetDeviceProperties(&p, d) != cudaSuccess) continue;
    out("DEV\t%d\t%s\tcc %d.%d\t%dx SM\t%.1f GiB\tpci %04x:%02x:%02x.0\tUVA %d",
        d, p.name, p.major, p.minor, p.multiProcessorCount, p.totalGlobalMem / 1073741824.0,
        p.pciDomainID, p.pciBusID, p.pciDeviceID, (int)p.unifiedAddressing);
  }

  const size_t big = mb << 20;
  for (int d = 0; d < n; d++) pcie_tests(d, big);

  if (n >= 2) {
    int a = 0, b = 0;
    cudaDeviceCanAccessPeer(&a, 0, 1);
    cudaDeviceCanAccessPeer(&b, 1, 0);
    out("PEER\tcanAccessPeer 0->1=%d 1->0=%d", a, b);
    if (a || b) {
      peer_copy(0, 1, big, "P2P copy, host-staged");
      peer_copy(1, 0, big, "P2P copy, host-staged");
      cudaError_t e01 = cudaSuccess, e10 = cudaSuccess;
      if (a) { cudaSetDevice(0); e01 = cudaDeviceEnablePeerAccess(1, 0); }
      if (b) { cudaSetDevice(1); e10 = cudaDeviceEnablePeerAccess(0, 0); }
      out("PEER\tenablePeerAccess 0->1=%s 1->0=%s",
          e01 == cudaSuccess ? "ok" : cudaGetErrorName(e01),
          e10 == cudaSuccess ? "ok" : cudaGetErrorName(e10));
      if (e01 == cudaSuccess) {
        peer_copy(0, 1, big, "P2P copy, CE");
        sm_peer(0, 1, big);
        co_run_tax(1, 0, 1, 8ull << 20, 300000, 1);
      } else {
        out("SKIP\tP2P enabled copy\tcudaDeviceEnablePeerAccess 0->1 failed");
      }
      if (e10 == cudaSuccess) {
        peer_copy(1, 0, big, "P2P copy, CE");
        sm_peer(1, 0, big);
        co_run_tax(0, 1, 0, 8ull << 20, 300000, 1);
      } else {
        out("SKIP\tP2P enabled copy\tcudaDeviceEnablePeerAccess 1->0 failed");
      }
    } else {
      out("SKIP\tpeer\tcanAccessPeer=0 in both directions: no P2P, host staging only");
    }
  }

  simult(n, 64ull << 20, 0);
  if (n >= 2) {
    cudaSetDevice(1); out("PEER\tpeer access left enabled for GPU0<->GPU1; released at exit");
    co_run_tax(1, 1, 1, 64ull << 20, 300000, 0);
    cudaDeviceSynchronize();
  }
  print_table();
  return 0;
}
TOPO_CU_EOF
  [ -s "$OUT/src/topo.cu" ]
}

# --------------------------------------------------------------------------- run the probe
sec_cuda() {
  if [ -z "$BIN" ]; then skip "cuda probe" "no binary: the bandwidth table is missing"; return 0; fi
  "$BIN" --mb "$MB" > "$OUT/cuda.txt" 2>&1
  local rc=$?
  [ "$rc" = 0 ] || skip "cuda probe" "exit $rc, see cuda.txt"
  log "probe -> cuda.txt (the GPU | dir | GB/s | lat_us table is at the end of it)"
}

table_col() {  # $1 = gpu, $2 = dir prefix, $3 = col: "gbps" or "lat"
  awk -v g="$1" -v d="$2" -v col="$3" '
    /^--- TABLE ---$/ { intab=1; next }
    /^--- END ---$/   { intab=0 }
    intab && NF >= 3 {
      dir = substr($0, 8, 34); sub(/ +$/, "", dir);
      if ($1 == g && index(dir, d) == 1) {
        printf "%s", (col == "lat" ? $NF : $(NF-1));
        exit
      }
    }' "$OUT/cuda.txt" 2>/dev/null
}

# --------------------------------------------------------------------------- derive the numbers
derive_line() {  # $1 = label, $2 = one-way GB/s
  awk -v lab="$1" -v r="$2" -v mb="$PPROW" -v step="$STEPMS" '
    BEGIN {
      if (r + 0 <= 0) { printf "  %-9s %12s %10s %12s %14s %14s %14s\n", lab, "-", "-", "-", "-", "-", "-"; exit }
      printf "  %-9s %12.2f %10.3f %12.1f %14.3f %14.1f %14.3f\n",
             lab, r, 1.0 / r, (mb / 1e6) * 1000.0 / r, (100000.0 * mb / 1e9) / r, step * r, 2.0 / r
    }'
}

sec_derived() {
  local r0 r1
  r0=$(table_col 0 "H2D pinned" gbps); r1=$(table_col 1 "H2D pinned" gbps)
  {
    echo "# one-way H2D pinned rate -> what a leg costs per byte; PP row = $PPROW B, step = $STEPMS ms"
    printf "  %-9s %12s %10s %12s %14s %14s %14s\n" "leg" "GB/s" "ms/MB" "PP row us" "100K prompt s" "step MB" "host-staged"
    derive_line "GPU0" "$r0"
    derive_line "GPU1" "$r1"
    printf "  # one-way ratio GPU1/GPU0: %s\n" "$(awk -v a="$r0" -v b="$r1" 'BEGIN{ if (a+0>0 && b+0>0) printf "%.2fx", b/a; else printf "-" }')"
  } | tee "$OUT/derived.txt"
}

# --------------------------------------------------------------------------- NCCL (optional)
sec_nccl() {
  if [ "${TOPO_NCCL:-1}" = 0 ]; then skip "nccl" "TOPO_NCCL=0"; return 0; fi
  if [ -z "$NCCLT" ]; then
    local c
    for c in /opt/nccl-tests/build/all_reduce_perf "$HOME/nccl-tests/build/all_reduce_perf"; do
      [ -x "$c" ] && NCCLT=$c && break
    done
  fi
  if [ -z "$NCCLT" ]; then
    skip "nccl" "all_reduce_perf not found (set TOPO_NCCL_TESTS=/path/to/all_reduce_perf); the probe covers P2P bandwidth and latency already"
    return 0
  fi
  [ "$NGPU" -ge 2 ] || { skip "nccl" "needs 2 GPUs"; return 0; }
  log "nccl-tests: $NCCLT (-b 8 -e 256M -f 2 -g 2, P2P allowed and NCCL_P2P_DISABLE=1)"
  if "$NCCLT" -b 8 -e 256M -f 2 -g 2 > "$OUT/nccl-p2p.txt" 2>&1; then
    log "all-reduce with P2P allowed -> nccl-p2p.txt"
  else
    skip "nccl p2p" "all_reduce_perf failed, see nccl-p2p.txt"
  fi
  if NCCL_P2P_DISABLE=1 "$NCCLT" -b 8 -e 256M -f 2 -g 2 > "$OUT/nccl-nop2p.txt" 2>&1; then
    log "all-reduce with NCCL_P2P_DISABLE=1 -> nccl-nop2p.txt"
  else
    skip "nccl no-p2p" "all_reduce_perf with NCCL_P2P_DISABLE=1 failed, see nccl-nop2p.txt"
  fi
  {
    echo "# all_reduce_perf -b 8 -e 256M -f 2 -g 2 (2 ranks, one GPU each). Raw logs: nccl-p2p.txt, nccl-nop2p.txt"
    echo "# size(B)  busbw(p2p)  busbw(no p2p)   GB/s, the busbw column nccl-tests prints"
    for f in nccl-p2p nccl-nop2p; do
      [ -s "$OUT/$f.txt" ] && awk 'NF >= 8 && $1 ~ /^[0-9]+$/ { print $1, $8 }' "$OUT/$f.txt" > "$OUT/$f.bw"
    done
    if [ -s "$OUT/nccl-p2p.bw" ] && [ -s "$OUT/nccl-nop2p.bw" ]; then
      paste "$OUT/nccl-p2p.bw" "$OUT/nccl-nop2p.bw" | awk '{ printf "%-12s %-12s %-12s\n", $1, $2, $4 }'
    else
      echo "# one of the two runs is missing; see the raw logs"
    fi
  } > "$OUT/nccl-summary.txt" 2>&1
}

# --------------------------------------------------------------------------- summary and report
sec_summary() {
  {
    echo "# $VERSION  $STAMP  $(hostname)"
    echo
    echo "== trained links (from /sys under load; idle shows Gen1 because of ASPM) =="
    links_table "$OUT/links-loaded.txt" 2>/dev/null || echo "  (links-loaded.txt missing)"
    echo
    echo "== nvidia-smi topo -m =="
    sed -e "s/\x1B\[[0-9;]*m//g" "$OUT/smi-topo.txt" 2>/dev/null | sed -n "1,6p"
    echo
    echo "== measured =="
    awk '/^--- TABLE ---$/ { f=1; next } /^--- END ---$/ { f=0 } f' "$OUT/cuda.txt" 2>/dev/null || echo "  (no cuda.txt)"
    echo
    echo "== peer / tax / failures =="
    grep -a -E "^(PEER|TAX|ERR|SKIP)" "$OUT/cuda.txt" 2>/dev/null || echo "  (none)"
    echo
    echo "== derived (see docs/TOPOLOGY-PLAN.md for what each column decides) =="
    cat "$OUT/derived.txt" 2>/dev/null
    echo
    echo "== nccl =="
    cat "$OUT/nccl-summary.txt" 2>/dev/null || echo "  (skipped)"
    echo
    echo "== skipped =="
    grep -v "^$" "$OUT/skips.txt" 2>/dev/null || echo "  nothing was skipped"
  } > "$OUT/summary.txt" 2>&1
  log "summary -> summary.txt"
}

print_report() {
  say ""
  say "== trained links (under load; at idle the link parks at Gen1) =="
  links_table "$OUT/links-loaded.txt" 2>/dev/null || say "  (links-loaded.txt missing)"
  say ""
  say "== measured: GPU | dir | GB/s | latency =="
  awk '/^--- TABLE ---$/ { f=1; next } /^--- END ---$/ { f=0 } f' "$OUT/cuda.txt" 2>/dev/null || say "  (no cuda.txt)"
  say ""
  grep -a -E "^(PEER|TAX)" "$OUT/cuda.txt" 2>/dev/null | sed "s/^/  /" || true
  say ""
  say "== derived =="
  cat "$OUT/derived.txt" 2>/dev/null || true
  say ""
  if [ -s "$OUT/skips.txt" ]; then
    say "== skipped =="
    sed "s/^/  /" "$OUT/skips.txt"
  fi
  say ""
  say "wrote $OUT/  (summary.txt, cuda.txt, links-*.txt, smi-*.txt, lspci-*.txt, build/, nccl-*.txt)"
}

main() {
  log "$VERSION on $(hostname): $NGPU GPU(s), nvcc=${NVCC:-none}, out=$OUT"
  sec_inventory
  if write_src; then
    build_probe
  else
    skip "source" "could not write build/topo.cu"
  fi
  sec_links
  sec_cuda
  sec_nccl
  sec_derived > /dev/null
  sec_summary
  print_report
}

main "$@"
