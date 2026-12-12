import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "server"))
import corpus_store as cs

a = ["1,2\n", "3,4\n"]
b = ["5,6\n", "7,8\n"]
assert cs._join(a, b) == a + b
assert cs._join(a + b, b) == a + b
assert cs._join(b, a + b) == a + b
assert cs._join(a, []) == a
d = tempfile.mkdtemp()
cp = os.path.join(d, "c.txt")
cs.append_cur(cp, [[1, 2], [3, 4]])
cs.rotate(cp, 1000)
cs.append_cur(cp, [[5, 6]])
cs.rotate(cp, 1000)
with open(cp + ".cur", "w") as fh:
    fh.write("5,6\n")
assert cs.load_newest(cp, 1000) == [[1, 2], [3, 4], [5, 6]]
print("ok")
