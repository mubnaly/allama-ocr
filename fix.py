"""Stage 4: glossary + fuzzy correction.

A word that is not in the dictionary is offered the closest dictionary word at
edit distance 1, then 2. The correction is only made when exactly one
candidate sits at the smallest distance; two candidates mean the reading is
ambiguous, and the word is flagged instead of guessed. Every change is
recorded (raw, fixed, distance) so nothing is silent.
"""
import json, os, re

AR = re.compile(r'[\u0621-\u064A]')
DIAC = re.compile(r'[\u064B-\u065F\u0670\u0640]')
ALPHA = 'ابتثجحخدذرزسشصضطظعغفقكلمنهويءآأإئؤةى'
_DICT = None
_FIX = None


def load():
    """the broad set: is this a word at all (mmapped, not loaded)"""
    global _DICT
    if _DICT is None:
        import lexicon
        _DICT = lexicon.get(os.environ.get('OCR_DICT', '/workspace/pipe/dict.bin'))
    return _DICT


def load_fix():
    """the frequent set: which word is it probably meant to be"""
    global _FIX
    if _FIX is None:
        _FIX = set(json.load(open('/workspace/pipe/fixdict.json')))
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


FOLD = str.maketrans({'أ': 'ا', 'إ': 'ا', 'آ': 'ا', 'ٱ': 'ا', 'ى': 'ي',
                      'ة': 'ه', 'ؤ': 'و', 'ئ': 'ي', 'ء': ''})


def fold(w):
    return DIAC.sub('', w).translate(FOLD)


def same_letter_class(a, b):
    """A correction is allowed only when the difference is a hamza, a
    diacritic, or alef/ya/ta-marbuta. A different letter is a different word:
    وحدوتة -> وحدوية changed the meaning, and that is not a correction."""
    fa, fb = fold(a), fold(b)
    if fa == fb:
        return True
    if abs(len(fa) - len(fb)) == 1:
        longer, shorter = (fa, fb) if len(fa) > len(fb) else (fb, fa)
        for i in range(len(longer)):
            if longer[:i] + longer[i + 1:] == shorter and longer[i] in 'اويهء':
                return True
    return False


def correct_word(w):
    """returns (fixed, distance, status). status: kept | fixed | ambiguous"""
    if not w or not AR.search(w):
        return w, 0, 'kept'
    if any(ch.isdigit() for ch in w):
        return w, 0, 'kept'
    core = re.sub(r'^[^\u0621-\u064A]+|[^\u0621-\u064A]+$', '', w)
    if len(core) < 2:
        return w, 0, 'kept'
    # fold() before the plain forms: the gate already folds when it decided this
    # word is a word, so a word that only matches folded (ta-marbuta, hamza,
    # alef-maqsura) must not fall through to correction and get rewritten into a
    # neighbour. Measured on 74 pages: 208 of 234 changes rewrote a word that was
    # already correct.
    if fold(core) in load() or core in load() or norm(core) in load():
        return w, 0, 'kept'
    if len(core) < 3:
        # a two-letter word has several neighbours one edit away, so it is never
        # guessed; it is not flagged either - "أو", "أن", "إن" are ordinary words
        # and flagging them made the human-review count meaningless
        return w, 0, 'kept'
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
    # a correct word that starts with a preposition or conjunction is often not
    # in the dictionary, and the nearest entry is the word without it. Dropping
    # ب/و/ل/ك/ف changes the meaning, so that is not a correction.
    if core[0] in 'وبلكف' and fixed == core[1:]:
        return w, 0, 'kept'
    # dropping a final ى/ي turns the word into another word (الأفقي -> الأفق).
    # The right reading swaps the letter, it does not delete it.
    if len(core) > 3 and core[-1] in 'ىي' and fixed == core[:-1]:
        alt = core[:-1] + ('ي' if core[-1] == 'ى' else 'ى')
        if alt in load():
            return w.replace(core, alt), 1, 'fixed'
        return w, 0, 'kept'
    if abs(len(fixed) - len(core)) > 2:
        return w, 0, 'kept'
    if not same_letter_class(core, fixed):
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
