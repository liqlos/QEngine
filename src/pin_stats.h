#pragma once

namespace pinstat {

struct Counters {
    unsigned long long starts = 0, pin_full = 0, conv_full = 0, partial = 0, miss = 0, saved = 0, missed = 0;
};

inline void record(Counters& c, int hint, int reused, bool from_pin) {
    if (hint <= 0) return;
    c.starts++;
    const int L = reused < 0 ? 0 : reused;
    if (L >= hint) {
        (from_pin ? c.pin_full : c.conv_full)++;
        c.saved += (unsigned long long)hint;
    } else if (L > 0) {
        c.partial++;
        c.saved += (unsigned long long)L;
        c.missed += (unsigned long long)(hint - L);
    } else {
        c.miss++;
        c.missed += (unsigned long long)hint;
    }
}

}  // namespace pinstat
