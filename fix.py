"""Stage 4: glossary + fuzzy correction.

A word that is not in the dictionary is offered the closest dictionary word at
edit distance 1, then 2. The correction is only made when exactly one
candidate sits at the smallest distance; two candidates mean the reading is
ambiguous, and the word is flagged instead of guessed. Every change is
recorded (raw, fixed, distance) so nothing is silent.
"""
import json, re

AR = re.compile(r'[\u0621-\u064A]')
DIAC = re.compile(r'[\u064B-\u065F\u0670\u0640]')
ALPHA = 'ابتثجحخدذرزسشصضطظعغفقكلمنهويءآأإئؤةى'
_DICT = None
_FIX = None


def load():
    """the broad set: is this a word at all"""
    global _DICT
    if _DICT is None:
        _DICT = set(json.load(open(os.environ.get('OCR_DICT', '/workspace/pipe/dict.json'))))
    return _DICT


def load_fix():
    """the frequent set: which word is it probably meant to be"""
    global _FIX
    if _FIX is None:
        _FIX = set(json.load(open(os.environ.get('OCR_FIXDICT', '/workspace/pipe/fixdict.json'))))
    return _FIX


def norm(w):
    # only diacritics are dropped: folding hamza or ta-marbuta here would hide
    # exactly the single-letter reading errors this stage exists to catch
    return DIAC.sub('', w)


def edits1(w):
    out = set()
    for i in range(len(w) + 1):
        for c in ALPHA:
            out.add(w[:i] + c + w[i:])
    for i in range(len(w)):
        out.add(w[:i] + w[i + 1:])
        for c in ALPHA:
            out.add(w[:i] + c + w[i + 1:])
    return out


def candidates(w, depth=2):
    D = load_fix()
    if w in D:
        return {w}
    c1 = edits1(w) & D
    if c1:
        return c1
    if depth >= 2:
        c2 = set()
        for v in edits1(w):
            if abs(len(v) - len(w)) <= 1:
                c2 |= (edits1(v) & D)
                if len(c2) > 8:
                    break
        return c2
    return set()


def correct_word(w):
    """returns (fixed, distance, status). status: kept | fixed | ambiguous"""
    if not w or not AR.search(w):
        return w, 0, 'kept'
    if any(ch.isdigit() for ch in w):
        return w, 0, 'kept'
    core = re.sub(r'^[^\u0621-\u064A]+|[^\u0621-\u064A]+$', '', w)
    if len(core) < 2:
        return w, 0, 'kept'
    if core in load() or norm(core) in load():
        return w, 0, 'kept'
    if len(core) < 3:
        # a two-letter word has several neighbours one edit away; there is no
        # single right answer, so it is flagged instead of guessed
        return w, 0, 'ambiguous'
    # distance 1 only, and only among the frequent words. Distance 2 turned
    # joined words ("الشاعركما") into unrelated words ("الشاورما"): that is a
    # silent change of correct text, so it is not allowed.
    cand = candidates(core, 1)
    if not cand:
        return w, 0, 'kept'
    best = min(len(norm(core)) and _dist(norm(core), c) for c in cand) if False else None
    scored = sorted(((_dist(norm(core), c), c) for c in cand))
    mind = scored[0][0]
    top = [c for s, c in scored if s == mind]
    if len(top) > 1:
        return w, mind, 'ambiguous'
    fixed = top[0]
    if fixed == core:
        return w, 0, 'kept'
    out = w.replace(core, fixed)
    return out, mind, 'fixed'


def _dist(a, b):
    if a == b:
        return 0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def correct_text(t):
    fixes, flags = [], []
    words = t.split()
    out = []
    for w in words:
        f, d, st = correct_word(w)
        if st == 'fixed':
            fixes.append({'raw': w, 'fixed': f, 'distance': d})
        elif st == 'ambiguous':
            flags.append(w)
        out.append(f)
    return ' '.join(out), fixes, flags
