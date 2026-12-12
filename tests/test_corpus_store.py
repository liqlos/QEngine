import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "server"))
import corpus_store as cs  # noqa: E402

fails = 0


def check(c, what):
    global fails
    if not c:
        fails += 1
        print("FAIL", what)


d = tempfile.mkdtemp(prefix="qe_corpus_")
cp = os.path.join(d, "replies.txt")
old = [[i, i + 1, i + 2] for i in range(0, 300, 3)]
with open(cp, "w") as fh:
    fh.write("".join(",".join(map(str, x)) + "\n" for x in old))
check(len(cs.load_newest(cp, 1 << 40)) == len(old), "load reads the old file when no .cur exists")
check(cs.append_cur(cp, [[900, 901], [902]]), "append")
got = cs.load_newest(cp, 1 << 40)
check(got[-1] == [902] and got[0] == old[0] and len(got) == len(old) + 2, "load reads file then .cur, newest last")
r = cs.rotate(cp, 1 << 40)
check(r is not None and r[0] == len(old) + 2, "rotate keeps old answers plus new ones")
check(not os.path.exists(cp + ".cur"), "cur removed")
lines, bad = cs.read_good(cp)
check(len(lines) == len(old) + 2 and bad == 0, "file holds the merge")
check(os.path.exists(cp + ".bak"), "previous run kept as .bak")
cs.append_cur(cp, [[1, 2, 3]])
with open(cp + ".cur", "a") as fh:
    fh.write("7,8,9")
r = cs.rotate(cp, 30)
lines, bad = cs.read_good(cp)
check(r is not None and r[1] == 1, "torn tail dropped")
check(sum(ln.count(",") + 2 for ln in lines) <= 30 and lines[-1].strip() == "1,2,3", "trim keeps the newest within the token cap")
check(cs.rotate(os.path.join(d, "none.txt"), 100) is None, "no .cur: nothing to rotate")
d3 = tempfile.mkdtemp(prefix="qe_corpus_")
cp3 = os.path.join(d3, "replies.txt")
with open(cp3 + ".bak", "w") as fh:
    fh.write("1,2\n3,4\n")
cs.append_cur(cp3, [[5, 6]])
check(cs.load_newest(cp3, 1 << 40) == [[1, 2], [3, 4], [5, 6]], "file missing after a kill between the two renames: .bak serves")
r = cs.rotate(cp3, 1 << 40)
check(r is not None and r[0] == 3 and len(cs.read_good(cp3)[0]) == 3, "rotate keeps the .bak generation too")
d4 = tempfile.mkdtemp(prefix="qe_corpus_")
cp4 = os.path.join(d4, "replies.txt")
cs.append_cur(cp4, [[1, 2, 3]])
with open(cp4 + ".cur", "a") as fh:
    fh.write("4,5")
cs.append_cur(cp4, [[6, 7]])
check(cs.load_newest(cp4, 1 << 40) == [[1, 2, 3], [6, 7]], "a torn tail is cut before the next append")
with open(cp4 + ".cur", "w") as fh:
    fh.write("8,9")
cs.append_cur(cp4, [[10]])
check(cs.load_newest(cp4, 1 << 40) == [[10]], "a .cur with only a torn line is emptied")
if fails:
    sys.exit(1)
print("test_corpus_store: ok")
