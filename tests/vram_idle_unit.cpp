#include "flash/vram_idle.h"
#include <cstdio>
#include <cstdlib>

#define EXPECT(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); exit(1); } } while (0)

int main() {
    using qe_vidle::Rule;
    using qe_vidle::regrow_cap;
    using qe_vidle::wanted;
    const size_t MB = (size_t)1 << 20;
    Rule r;
    r.hold_s = 2.0;
    r.step = 128 * MB;

    EXPECT(regrow_cap(r, 100.0, 0.0, 0.0, 512 * MB) == 0);
    EXPECT(regrow_cap(r, 100.0, 0.0, 99.0, 512 * MB) == 0);
    EXPECT(regrow_cap(r, 100.0, 0.0, 98.0, 512 * MB) == 128 * MB);
    EXPECT(regrow_cap(r, 100.0, 0.0, 90.0, 64 * MB) == 64 * MB);
    EXPECT(regrow_cap(r, 100.0, 99.5, 90.0, 512 * MB) == 0);
    EXPECT(regrow_cap(r, 101.6, 99.5, 90.0, 512 * MB) == 128 * MB);
    EXPECT(regrow_cap(r, 100.0, 0.0, 90.0, 0) == 0);
    EXPECT(regrow_cap(r, 100.0, 0.0, 90.0, -5) == 0);

    Rule z;
    z.hold_s = 0;
    z.step = 256 * MB;
    EXPECT(regrow_cap(z, 10.0, 10.0, 10.0, 300 * MB) == 256 * MB);

    double t = 0, last_reclaim = 0, above = 0;
    size_t host = 1024 * MB, moved_total = 0;
    int ticks = 0;
    for (; host > 0 && ticks < 1000; ticks++) {
        t += 0.25;
        if (above <= 0) above = t;
        const size_t m = regrow_cap(r, t, last_reclaim, above, (long long)host);
        host -= m;
        moved_total += m;
        EXPECT(m <= r.step);
    }
    EXPECT(host == 0);
    EXPECT(moved_total == 1024 * MB);
    EXPECT(ticks >= 8 + 8);

    EXPECT(wanted(100 * MB, 128 * MB, 0));
    EXPECT(!wanted(4000 * MB, 128 * MB, 0));
    EXPECT(wanted(4000 * MB, 128 * MB, 32 * MB));
    printf("vram_idle_unit: ok\n");
    return 0;
}
