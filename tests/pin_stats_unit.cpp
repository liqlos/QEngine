#include <cstdio>
#include <cstdlib>
#include "pin_stats.h"

#define EXPECT(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); exit(1); } } while (0)

int main() {
    pinstat::Counters c;
    pinstat::record(c, 0, 500, false);
    EXPECT(c.starts == 0);
    pinstat::record(c, 9500, 9500, true);
    pinstat::record(c, 9500, 12000, false);
    pinstat::record(c, 9500, 3000, false);
    pinstat::record(c, 9500, 0, false);
    pinstat::record(c, 9500, -1, true);
    EXPECT(c.starts == 5 && c.pin_full == 1 && c.conv_full == 1 && c.partial == 1 && c.miss == 2);
    EXPECT(c.saved == 9500 + 9500 + 3000);
    EXPECT(c.missed == 6500 + 9500 + 9500);
    printf("pin_stats_unit: ok\n");
    return 0;
}
