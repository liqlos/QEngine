import os
import threading
import weakref


ENABLED = os.environ.get("QE_OUTBOX_BATCH", "1") != "0"
STATS = {"items": 0, "wakeups": 0, "batches": 0}


class Outbox:
    def __init__(self, loop):
        self._loop = weakref.ref(loop)
        self.lock = threading.Lock()
        self.items = []
        self.scheduled = False
        self.wakeups = 0

    @property
    def loop(self):
        return self._loop()

    def put(self, q, item):
        local = _tl
        STATS["items"] += 1
        if getattr(local, "batching", False):
            with self.lock:
                self.items.append((q, item))
            local.touched.add(self)
            return
        with self.lock:
            self.items.append((q, item))
            if self.scheduled:
                return
            self.scheduled = True
            self.wakeups += 1
            STATS["wakeups"] += 1
        self.loop.call_soon_threadsafe(self._drain)

    def kick(self):
        with self.lock:
            if self.scheduled or not self.items:
                return
            self.scheduled = True
            self.wakeups += 1
            STATS["wakeups"] += 1
        try:
            self.loop.call_soon_threadsafe(self._drain)
        except RuntimeError:
            with self.lock:
                self.items.clear()
                self.scheduled = False

    def _drain(self):
        with self.lock:
            batch, self.items = self.items, []
            self.scheduled = False
        for q, item in batch:
            q.put_nowait(item)


_tl = threading.local()
_boxes = weakref.WeakKeyDictionary()
_boxes_lock = threading.Lock()


def outbox_for(loop):
    with _boxes_lock:
        ob = _boxes.get(loop)
        if ob is None:
            ob = _boxes[loop] = Outbox(loop)
        return ob


def batch_begin():
    if not ENABLED:
        return
    STATS["batches"] += 1
    _tl.batching = True
    _tl.touched = set()


def batch_end():
    if not ENABLED:
        return
    _tl.batching = False
    touched, _tl.touched = getattr(_tl, "touched", set()), set()
    for ob in touched:
        ob.kick()
