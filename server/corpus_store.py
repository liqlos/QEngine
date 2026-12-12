import os
import threading

LOCK = threading.RLock()


def _parse(ln):
    if not ln.endswith("\n"):
        return None
    try:
        return [int(x) for x in ln.strip().split(",") if x]
    except Exception:
        return None


def read_good(path):
    good, dropped = [], 0
    try:
        with open(path, "r") as fh:
            for ln in fh:
                if _parse(ln) is None:
                    dropped += 1
                else:
                    good.append(ln)
    except FileNotFoundError:
        pass
    return good, dropped


def _ntok(ln):
    return ln.count(",") + 1


def prev_generation(cp):
    if not os.path.exists(cp) and os.path.exists(cp + ".bak"):
        return read_good(cp + ".bak")
    return read_good(cp)


def _join(prev, cur):
    if cur and len(prev) >= len(cur) and prev[-len(cur):] == cur:
        return list(prev)
    if prev and len(cur) > len(prev) and cur[-len(prev):] == prev:
        return list(cur)
    return prev + cur


def load_newest(cp, budget):
    lines = _join(prev_generation(cp)[0], read_good(cp + ".cur")[0])
    out, used = [], 0
    for ln in reversed(lines):
        ids = _parse(ln)
        if not ids:
            continue
        if used + len(ids) + 1 > budget:
            break
        used += len(ids) + 1
        out.append(ids)
    out.reverse()
    return out


def append_cur(cp, buf):
    if not buf:
        return True
    lines = "".join(",".join(str(t) for t in ids) + "\n" for ids in buf)
    try:
        with LOCK, open(cp + ".cur", "a+") as fh:
            fh.seek(0)
            data = fh.read()
            if data and not data.endswith("\n"):
                fh.truncate(data.rfind("\n") + 1)
            fh.seek(0, os.SEEK_END)
            fh.write(lines)
            fh.flush()
            os.fsync(fh.fileno())
    except Exception as e:
        print("[corpus-file] flush failed: %r" % (e,), flush=True)
        return False
    return True


def rotate(cp, keep_tokens):
    with LOCK:
        return _rotate(cp, keep_tokens)


def _rotate(cp, keep_tokens):
    if not os.path.exists(cp + ".cur"):
        return None
    prev, d0 = prev_generation(cp)
    cur, d1 = read_good(cp + ".cur")
    merged = _join(prev, cur)
    out, used = [], 0
    for ln in reversed(merged):
        n = _ntok(ln) + 1
        if used + n > keep_tokens:
            break
        used += n
        out.append(ln)
    out.reverse()
    tmp = cp + ".new"
    try:
        with open(tmp, "w") as fh:
            fh.writelines(out)
            fh.flush()
            os.fsync(fh.fileno())
        if os.path.exists(cp):
            try:
                os.replace(cp, cp + ".bak")
            except Exception:
                pass
        os.replace(tmp, cp)
        try:
            os.remove(cp + ".cur")
        except FileNotFoundError:
            pass
    except Exception as e:
        print("[corpus-file] rotate failed: %r" % (e,), flush=True)
        return None
    return len(out), d0 + d1
