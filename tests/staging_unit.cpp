#include "../src/staging.h"
#include <cstdio>
#include <cstdlib>
#include <vector>

static int fails = 0;
#define EXPECT(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)

struct FakeApi {
    using Event = int;
    struct Copy { int* dst; std::vector<int> data; };
    std::vector<Copy> pending;
    int recorded = 0, synced = 0, created = 0, allocs = 0, frees = 0;
    bool unsafe_rewrite = false;
    Event make_event() { created++; return 1; }
    void run_pending() { for (auto& c : pending) std::copy(c.data.begin(), c.data.end(), c.dst); pending.clear(); }
    void event_sync(Event) { synced++; run_pending(); }
    void event_record(Event) { recorded++; }
    void* alloc_host(size_t bytes) { allocs++; return std::malloc(bytes); }
    void free_host(void* p) { frees++; std::free(p); }
    void copy_async(int* dst, const int* src, size_t n) { pending.push_back({dst, std::vector<int>(src, src + n)}); }
};

int main() {
    FakeApi api;
    lkb::Staging<FakeApi> st;
    std::vector<int> dev(16, 0);
    std::vector<int> a = {1, 2, 3, 4, 5, 6}, b = {7, 8, 9, 10, 11, 12};
    int* h = st.stage(api, a.data(), a.size(), 32);
    EXPECT(h != nullptr && api.created == 1 && api.synced == 0 && api.allocs == 1);
    EXPECT(h[0] == 1 && h[5] == 6);
    api.copy_async(dev.data(), h, 6);
    st.done(api);
    EXPECT(api.recorded == 1 && st.live);
    EXPECT(dev[0] == 0);
    int* h2 = st.stage(api, b.data(), b.size(), 32);
    EXPECT(h2 == h);
    EXPECT(api.synced == 1);
    EXPECT(dev[0] == 1 && dev[5] == 6);
    EXPECT(h2[0] == 7);
    api.copy_async(dev.data() + 6, h2, 6);
    st.done(api);
    api.run_pending();
    EXPECT(dev[6] == 7 && dev[11] == 12);
    std::vector<int> big(100, 3);
    int* h3 = st.stage(api, big.data(), big.size(), 32);
    EXPECT(api.synced == 2);
    EXPECT(api.frees == 1 && api.allocs == 2);
    EXPECT(st.cap == 100 && h3[99] == 3);
    st.done(api);
    api.run_pending();
    lkb::Staging<FakeApi> s2;
    FakeApi a2;
    s2.stage(a2, a.data(), 3, 8);
    EXPECT(s2.cap == 8);
    s2.stage(a2, a.data(), 3, 8);
    EXPECT(a2.synced == 0 && a2.allocs == 1);
    if (fails) return 1;
    printf("staging_unit: ok\n");
    return 0;
}
