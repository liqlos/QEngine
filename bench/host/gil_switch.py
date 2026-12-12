import ctypes, sys, threading, time, json
libc = ctypes.CDLL(None)
def hog(stop, busy_s, idle_s):
    data = json.dumps([{"k": "v" * 20, "n": list(range(30))} for _ in range(300)])
    while not stop.is_set():
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < busy_s:
            json.loads(data)
        time.sleep(idle_s)
def sched(dur, calls_per_iter):
    n = 0; lat = []
    t_end = time.perf_counter() + dur
    while time.perf_counter() < t_end:
        t0 = time.perf_counter()
        libc.usleep(8000)
        for _ in range(calls_per_iter):
            libc.getpid()
            x = sum(range(200))
        n += 1
        lat.append(time.perf_counter() - t0)
    lat.sort()
    return n / dur, lat[len(lat)//2]*1000, lat[int(len(lat)*0.99)]*1000, lat[-1]*1000
for hogging in (False, True):
    for si in (0.005, 0.001, 0.0005):
        sys.setswitchinterval(si)
        stop = threading.Event()
        th = None
        if hogging:
            th = threading.Thread(target=hog, args=(stop, 0.1, 0.1), daemon=True); th.start()
        it, p50, p99, mx = sched(4.0, 8)
        stop.set()
        if th: th.join()
        print(f"hog={hogging!s:5} switch={si*1000:.1f} ms: {it:6.1f} iter/s  p50 {p50:6.2f} ms  p99 {p99:6.2f} ms  max {mx:6.2f} ms")
