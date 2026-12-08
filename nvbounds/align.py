"""Normalization, tokenization and anchored minimum-edit alignment."""
import difflib
import json
import os
import re
import unicodedata

import numpy as np

KANJI_DIGIT = {"〇": "0", "零": "0", "一": "1", "二": "2", "三": "3", "四": "4", "五": "5", "六": "6", "七": "7", "八": "8", "九": "9"}
UNIT_RE = re.compile(r"[A-Za-zÀ-ɏḀ-ỿ][A-Za-zÀ-ɏḀ-ỿ̀-ͯ]*(?:'[A-Za-zÀ-ɏḀ-ỿ][A-Za-zÀ-ɏḀ-ỿ̀-ͯ]*)?|[0-9]|[^\W_]", re.U)
BRACKETS = re.compile(r"\[[^\]]*\]|\([^)]*\)|【[^】]*】|<[^>]*>")
KO_FILL = re.compile(r"(^|[\s,.?!])(?:음+|어+|아+|저기|그+)(?=[\s,.?!]|$)")
VAR = str.maketrans({"臺": "台", "週": "周"})


def units(text, base="zh", variant=False):
    s = unicodedata.normalize("NFKC", str(text or "")).lower()
    s = BRACKETS.sub(" ", s).replace(">>", " ")
    if base == "ko":
        s = KO_FILL.sub(r"\1 ", s)
    if base in ("zh", "ja"):
        s = "".join(KANJI_DIGIT.get(c, c) for c in s)
    if variant:
        s = s.translate(VAR)
    return UNIT_RE.findall(s)


def words(text):
    """Space-delimited languages: a Latin-script word with its diacritics is one token."""
    return units(text, base="xx")


def ts(s):
    s = s.strip().replace(",", ".")
    p = s.split(":")
    try:
        if len(p) == 3:
            return int(p[0]) * 3600 + int(p[1]) * 60 + float(p[2])
        if len(p) == 2:
            return int(p[0]) * 60 + float(p[1])
    except ValueError:
        return None
    return None


def read_cues(path):
    cues = []
    if not path or not os.path.exists(path):
        return cues
    L = open(path, encoding="utf-8-sig", errors="replace").read().splitlines()
    i = 0
    while i < len(L):
        if "-->" in L[i]:
            a, b = L[i].split("-->", 1)
            a, b = ts(a), ts(b.split()[0] if b.split() else b)
            i += 1
            buf = []
            while i < len(L) and L[i].strip() and "-->" not in L[i]:
                buf.append(L[i].strip())
                i += 1
            if a is not None and b is not None and buf:
                cues.append((a, max(b, a), " ".join(buf)))
            continue
        i += 1
    return cues


FILLERS_EN = {"um", "umm", "uh", "uhm", "er", "erm", "ah", "eh", "hmm", "hm", "mm", "mhm"}
ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen",
        "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
ORD = {"one": "first", "two": "second", "three": "third", "five": "fifth", "eight": "eighth", "nine": "ninth", "twelve": "twelfth"}
SCALES = [(10 ** 12, "trillion"), (10 ** 9, "billion"), (10 ** 6, "million"), (10 ** 3, "thousand")]


def _int_words(n):
    if n < 20:
        return ONES[n]
    if n < 100:
        return TENS[n // 10] + (f" {ONES[n % 10]}" if n % 10 else "")
    if n < 1000:
        return f"{ONES[n // 100]} hundred" + (f" {_int_words(n % 100)}" if n % 100 else "")
    for v, name in SCALES:
        if n >= v:
            lo = n % v
            return f"{_int_words(n // v)} {name}" + (f" {_int_words(lo)}" if lo else "")
    return str(n)


def _num_words(m):
    i, dec, ordn, pct = m.group(1), m.group(2), m.group(3), m.group(4)
    d = i.replace(",", "")
    w = " ".join(ONES[int(c)] for c in d) if (len(d) > 1 and d[0] == "0") or len(d) > 15 else _int_words(int(d))
    if ordn and not dec:
        p_ = w.split(" ")
        last = p_.pop()
        p_.append(ORD.get(last, last[:-1] + "ieth" if last.endswith("y") else last + "th"))
        w = " ".join(p_)
    if dec:
        w += " point " + " ".join(ONES[int(c)] for c in dec[1:])
    if pct:
        w += " percent"
    return f" {w} "


NUM_RE = re.compile(r"(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?(st|nd|rd|th)?(%)?")


def norm_words(text, is_ref=False):
    """English: lower-case, verbalize numerals, drop hesitation tokens and bracketed tags."""
    s = unicodedata.normalize("NFKC", str(text or ""))
    s = re.sub(r"[‘’ʼ`´]", "'", s)
    s = re.sub(r"[“”\"]", " ", s)
    s = re.sub(r"\[[^\]]*\]", " ", s)
    s = re.sub(r"\((?:[A-Z][A-Z' -]*)\)", " ", s)
    if is_ref:
        s = re.sub(r"(^|[\s>])[A-Z][A-Z.'-]+(?:\s+[A-Z][A-Z.'-]*){0,3}:(?=\s|$)", r"\1 ", s)
    s = re.sub(r">>+", " ", s).lower().replace("&", " and ")
    s = NUM_RE.sub(_num_words, s)
    s = re.sub(r"[-‐-―/_]", " ", s)
    s = re.sub(r"[^\w'\s]", " ", s)
    out = []
    for w in s.split():
        w = w.strip("'")
        if not w or w in FILLERS_EN:
            continue
        out.append("okay" if w == "ok" else w)
    return out


def lev_block(a, b):
    """Exact Levenshtein alignment with back-trace; returns [(op, i, j)], op in M, S, D, I."""
    n, m = len(a), len(b)
    if n == 0:
        return [("I", None, j) for j in range(m)]
    if m == 0:
        return [("D", i, None) for i in range(n)]
    ar = np.arange(m + 1, dtype=np.int32)
    D = np.empty((n + 1, m + 1), dtype=np.int32)
    D[0] = ar
    bb = np.array([hash(x) for x in b], dtype=np.int64)
    for i in range(1, n + 1):
        cost = (bb != hash(a[i - 1])).astype(np.int32)
        u = np.empty(m + 1, dtype=np.int32)
        u[0] = i
        u[1:] = np.minimum(D[i - 1, 1:] + 1, D[i - 1, :-1] + cost)
        D[i] = np.minimum.accumulate(u - ar) + ar
    out = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and D[i, j] == D[i - 1, j - 1] + (0 if a[i - 1] == b[j - 1] else 1):
            out.append(("M" if a[i - 1] == b[j - 1] else "S", i - 1, j - 1))
            i, j = i - 1, j - 1
        elif i > 0 and D[i, j] == D[i - 1, j] + 1:
            out.append(("D", i - 1, None))
            i -= 1
        else:
            out.append(("I", None, j - 1))
            j -= 1
    out.reverse()
    return out


def align(ref, hyp, anchor=6, maxcells=40_000_000):
    """Anchor on long exact matches, align exactly between anchors; returns the list of ops."""
    sm = difflib.SequenceMatcher(None, ref, hyp, autojunk=False)
    blocks = [b for b in sm.get_matching_blocks() if b.size >= anchor]
    ops = []
    pi = pj = 0
    for bl in blocks + [difflib.Match(len(ref), len(hyp), 0)]:
        ra, hb = ref[pi:bl.a], hyp[pj:bl.b]
        if len(ra) * len(hb) <= maxcells:
            for op, i, j in lev_block(ra, hb):
                ops.append((op, None if i is None else pi + i, None if j is None else pj + j))
        else:                                                    # too large: split again with shorter anchors
            for op, i, j in align(ra, hb, anchor=3, maxcells=10 ** 12) if anchor > 3 else lev_block(ra, hb):
                ops.append((op, None if i is None else pi + i, None if j is None else pj + j))
        for k in range(bl.size):
            ops.append(("M", bl.a + k, bl.b + k))
        pi, pj = bl.a + bl.size, bl.b + bl.size
    return ops


def counts(ops):
    c = {"M": 0, "S": 0, "D": 0, "I": 0}
    for op, _, _ in ops:
        c[op] += 1
    return c
