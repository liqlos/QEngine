import collections
import re
import sys

SLOW = re.compile(r"slow start: slot (\d+), (\d+) tokens, (\d+) reused \(([^)]*)\): (\d+) ms = disk check \+ drain (\d+), lookup (\d+), "
                  r"slot \+ copy (\d+) \(pool (\d+), restore (\d+), live-end save (\d+)\), setup (\d+)")
PIN = re.compile(r"pinned system prefix (\d+) tokens")
DROP = re.compile(r"pinned prefix (\d+) tokens dropped \(([^;)]*)")
REL = re.compile(r"slot \d+ released: conversation \d+, (\d+) tokens, idle [^ ]+ (?:s )?-> (\w+)")


def main(path):
    slow, pins, drops, rel, chat = [], [], [], [], 0
    for ln in open(path, errors="replace"):
        m = SLOW.search(ln)
        if m:
            slow.append(tuple(m.groups()))
        m = PIN.search(ln)
        if m:
            pins.append(int(m.group(1)))
        m = DROP.search(ln)
        if m:
            drops.append(m.group(2))
        m = REL.search(ln)
        if m:
            rel.append((int(m.group(1)), m.group(2)))
        chat += "[chat]" in ln
    print("requests (chat lines):", chat)
    print("slow starts (>= 500 ms):", len(slow), "total ms:", sum(int(r[4]) for r in slow))
    by = collections.defaultdict(lambda: [0, 0, 0, 0, 0])
    for r in slow:
        a = by[r[3]]
        a[0] += 1
        a[1] += int(r[4])
        a[2] += int(r[8])
        a[3] += int(r[9])
        a[4] += int(r[7])
    print("%-12s %5s %9s %9s %9s %9s" % ("source", "n", "total_ms", "pool_ms", "restore", "slot+copy"))
    for k, v in sorted(by.items(), key=lambda x: -x[1][1]):
        print("%-12s %5d %9d %9d %9d %9d" % (k, v[0], v[1], v[2], v[3], v[4]))
    print("system prefixes pinned:", len(pins), "distinct lengths:", len(set(pins)), "dropped:", len(drops), collections.Counter(drops).most_common(3))
    print("slot releases:", len(rel), "tokens archived:", sum(t for t, _ in rel))


main(sys.argv[1])
