#!/usr/bin/env python3
"""Build the two dictionaries the pipeline needs.

  dict.json     every written form we consider a word: the public Arabic list
                plus the words of our own printed books. Used for one question
                only: "is this a word at all?"
  fixdict.json  the 60,000 most frequent words, in order. Used for the fuzzy
                stage: "which word is this probably meant to be?"

The big list is NOT usable for the fuzzy decision: any short Arabic junk has an
entry in it, so a misread word looks like a valid one.

  python3 mkdict.py --out /opt/ocr-app --corpus /var/lib/ocr/corpus

Needs network for the two lists. If the server has no network, copy the two
files from the build machine instead.
"""
import argparse, json, os, re, sys, urllib.request

BROAD = 'https://raw.githubusercontent.com/MustafaLinux/arabic-words-list/main/arabic-words.txt'
FREQ = 'https://raw.githubusercontent.com/loayamin/arabic-words/master/word-list.txt'
AR = re.compile(r'[\u0621-\u064A]')
DIAC = re.compile(r'[\u064B-\u065F\u0670\u0640]')
FREQ_N = 60000


def clean(w):
    return DIAC.sub('', w).strip()


def ok(w):
    return len(w) >= 2 and len(AR.findall(w)) / len(w) >= 0.9


def lines(url, path):
    if not os.path.exists(path):
        print('downloading', url, flush=True)
        urllib.request.urlretrieve(url, path)
    with open(path, encoding='utf-8', errors='ignore') as f:
        for line in f:
            yield line.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='.')
    ap.add_argument('--cache', default='/tmp')
    ap.add_argument('--corpus', default='', help='folder of .txt files from our own books')
    a = ap.parse_args()

    broad = set()
    for w in lines(BROAD, os.path.join(a.cache, 'ar_words.txt')):
        w = clean(w)
        if ok(w):
            broad.add(w)
    print('broad from the public list:', len(broad), flush=True)

    if a.corpus and os.path.isdir(a.corpus):
        n = 0
        for name in os.listdir(a.corpus):
            if not name.endswith('.txt'):
                continue
            for line in open(os.path.join(a.corpus, name), encoding='utf-8', errors='ignore'):
                for w in line.split():
                    w = clean(w)
                    if ok(w) and w not in broad:
                        broad.add(w); n += 1
        print('words added from the corpus:', n, flush=True)

    # the pipeline reads the sorted .bin: 3.5 million strings in a Python set
    # cost ~700 MB at peak and the kernel kills the run on a small machine
    words = sorted(broad)
    with open(os.path.join(a.out, 'dict.bin'), 'wb') as f:
        f.write(('\n'.join(words) + '\n').encode('utf-8'))
    print('dict.bin:', len(words), flush=True)

    fx, seen = [], set()
    for w in lines(FREQ, os.path.join(a.cache, 'ar_freq.txt')):
        w = clean(w)
        if not ok(w) or w in seen:
            continue
        seen.add(w); fx.append(w)
        if len(fx) >= FREQ_N:
            break
    json.dump(fx, open(os.path.join(a.out, 'fixdict.json'), 'w'), ensure_ascii=False)
    print('fixdict.json:', len(fx), flush=True)


if __name__ == '__main__':
    main()
