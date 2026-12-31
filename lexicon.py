"""Dictionary membership without loading 3.5 million strings into memory.

The broad dictionary is a sorted, newline-separated UTF-8 file. It is mapped,
not read: a binary search costs about 24 short reads per lookup, and the
process stays small enough for a 1 GB machine. Loading the same list into a
Python set took ~700 MB at peak and the kernel killed the run.
"""
import bisect, mmap, os


class Lexicon:
    def __init__(self, path):
        self.path = path
        self._f = open(path, 'rb')
        self._m = mmap.mmap(self._f.fileno(), 0, access=mmap.ACCESS_READ)
        self.n = len(self._m)

    def __contains__(self, w):
        if not w:
            return False
        b = w.encode('utf-8')
        lo, hi = 0, self.n
        while lo < hi:
            mid = (lo + hi) // 2
            start = self._m.rfind(b'\n', 0, mid) + 1
            end = self._m.find(b'\n', mid)
            if end < 0:
                end = self.n
            line = self._m[start:end]
            if line == b:
                return True
            if line < b:
                lo = end + 1
            else:
                hi = start
        return False


_cache = {}


def get(path):
    lex = _cache.get(path)
    if lex is None:
        if path.endswith('.bin') and os.path.exists(path):
            lex = Lexicon(path)
        else:
            import json
            lex = set(json.load(open(path)))
        _cache[path] = lex
    return lex
