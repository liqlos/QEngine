"""Check executable code and constants of embedded sm_86 ELF files in two builds."""
import argparse
import collections
from pathlib import Path
import re
import subprocess
import tempfile


def sections(library):
    found = {}
    with tempfile.TemporaryDirectory() as work:
        subprocess.run(["cuobjdump", "-xelf", "all", library.resolve()], cwd=work,
                       check=True, stdout=subprocess.DEVNULL)
        for path in sorted(Path(work).glob("*.sm_86.cubin")):
            headers = subprocess.run(["readelf", "-SW", path], stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, check=True, text=True).stdout
            with path.open("rb") as binary:
                for name, offset, size in re.findall(
                        r"\]\s+(\.(?:text\.\S+|nv\.constant\S*))\s+PROGBITS\s+\w+\s+(\w+)\s+(\w+)", headers):
                    key = path.name, name
                    if key in found:
                        raise ValueError(f"duplicate {key}")
                    binary.seek(int(offset, 16))
                    value = binary.read(int(size, 16))
                    if len(value) != int(size, 16):
                        raise ValueError(f"truncated {key}")
                    found[key] = value
    if not any(name.startswith(".text.") for _, name in found):
        raise ValueError("no sm_86 text")
    return found


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline", type=Path)
    p.add_argument("test", type=Path)
    args = p.parse_args()
    a, b = sections(args.baseline), sections(args.test)
    diff = sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))
    for label, name in (("text", ".text."), ("constant", ".nv.constant")):
        keys = [k for k in a if k[1].startswith(name)]
        print(label, len(set(k[0] for k in keys)), "files", len(keys), "sections",
              sum(len(a[k]) for k in keys), "bytes", sum(k[1].startswith(name) for k in diff), "changed")
    if diff:
        print(collections.Counter(k[0] for k in diff))
        for file, name in diff[:10]:
            print(file, name)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
