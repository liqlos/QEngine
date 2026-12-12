import os
import sys
import tempfile
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "server"))
import corpus_store  # noqa: E402

fails = 0


def check(c, what):
    global fails
    if not c:
        fails += 1
        print("FAIL", what)


d = tempfile.mkdtemp()
cp = os.path.join(d, "c.txt")
with open(cp + ".cur", "w") as f:
    f.write("1,2,3\n4,5,12")
corpus_store.append_cur(cp, [[7, 8, 9]])
good, dropped = corpus_store.read_good(cp + ".cur")
check(good == ["1,2,3\n", "7,8,9\n"] and dropped == 0, "torn tail does not merge with the next record: %r %d" % (good, dropped))

cp2 = os.path.join(d, "r.txt")
N, T = 300, 6
stop = threading.Event()


def writer(k):
    for i in range(N):
        corpus_store.append_cur(cp2, [[k, i, k * 1000 + i]])


def rotator():
    while not stop.is_set():
        corpus_store.rotate(cp2, 10**9)


th = [threading.Thread(target=writer, args=(k,)) for k in range(T)]
r = threading.Thread(target=rotator)
r.start()
for t in th:
    t.start()
for t in th:
    t.join()
stop.set()
r.join()
corpus_store.rotate(cp2, 10**9)
seen = set()
for ln in open(cp2):
    ids = ln.strip().split(",")
    check(len(ids) == 3, "whole lines only: %r" % ln)
    seen.add(tuple(ids))
check(len(seen) == N * T, "no record lost under concurrent append and rotate: %d of %d" % (len(seen), N * T))
if fails:
    sys.exit(1)
print("test_corpus_race: ok")
