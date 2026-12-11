#pragma once
#include <algorithm>
#include <cstddef>
#include <cstring>

namespace lkb {

template <class Api>
struct Staging {
    int* h = nullptr;
    size_t cap = 0;
    typename Api::Event ev{};
    bool have_ev = false;
    bool live = false;

    int* stage(Api& a, const int* src, size_t n, size_t min_cap) {
        if (!have_ev) {
            ev = a.make_event();
            have_ev = true;
        }
        if (live) a.event_sync(ev);
        if (n > cap) {
            if (h) a.free_host(h);
            cap = std::max(n, min_cap);
            h = (int*)a.alloc_host(cap * sizeof(int));
        }
        std::memcpy(h, src, n * sizeof(int));
        return h;
    }

    void done(Api& a) {
        a.event_record(ev);
        live = true;
    }
};

}
