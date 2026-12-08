"""Per-recording scoring against a caption track: counts, time blocks and insertion runs.

The output of score() is the input of analysis/analyze.py, which applies the insertion
taxonomy, computes the bounds L, C, U and runs the identification tests.
"""
import argparse
import html
import json
import math

from .align import align, norm_words, read_cues, units

# orthographic variant pairs in Traditional Chinese that are counted separately ("var")
VARPAIRS = {frozenset(p) for p in ("臺台", "週周", "裡裏", "著着", "線綫", "為爲", "峰峯", "群羣", "汙污", "祕秘", "歎嘆", "麪麵", "牀床", "纔才",
                                   "鈎鉤", "衆眾", "眞真", "內内", "敎教", "溫温", "淸清", "說説", "顏顔", "鷄雞", "銹鏽")}


def tokenizer(base, is_ref=False):
    if base == "en":
        return lambda t: norm_words(t, is_ref)
    b = "zh" if base == "zh" else ("ko" if base == "ko" else "xx")
    return lambda t: units(t, b)


def score(base, ref_cues, T, rows_txt, block_sec=300.0):
    """Count N/S/D/I for one recording, per time block, and list every insertion run.

    base: language code (zh, en, ko, th, ...); ref_cues: [(start, end, text)] caption cues;
    T: evaluated duration in seconds; rows_txt: [(start, end, text)] hypothesis segments.
    """
    U, UH = tokenizer(base, True), tokenizer(base, False)
    BLK = block_sec
    ref, rt = [], []
    for a, b, t in ref_cues:
        us = U(t)
        for q, u in enumerate(us):
            ref.append(u)
            rt.append(a + (b - a) * (q + .5) / max(1, len(us)))
    hyp, hrow, rows = [], [], []
    for a, b, t in rows_txt:
        rows.append((a, b))
        for u in UH(t):
            hyp.append(u)
            hrow.append(len(rows) - 1)
    ops = align(ref, hyp)
    nb = max(1, int(math.ceil(T / BLK)))
    blk = [[0, 0, 0] for _ in range(nb)]
    for tt in rt:
        blk[min(nb - 1, int(tt // BLK))][0] += 1
    for op, i, j in ops:
        if op in ("S", "D"):
            blk[min(nb - 1, int(rt[i] // BLK))][1 if op == "S" else 2] += 1
    c = {"M": 0, "S": 0, "D": 0, "I": 0}
    var = 0
    for op, i, j in ops:
        c[op] += 1
        if op == "S" and frozenset((ref[i], hyp[j])) in VARPAIRS:
            var += 1
    merged = []
    for a, b in sorted((a, b) for a, b, _ in ref_cues):
        if merged and a <= merged[-1][1] + 0.5:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    runs, cur = [], []
    for op, i, j in ops + [("M", None, None)]:
        if op == "I":
            cur.append(j)
        elif cur:
            runs.append(cur)
            cur = []
    detail = []
    sep = "" if base in ("zh", "th") else " "
    for rj in runs:
        s = sep.join(hyp[j] for j in rj)
        n = len(rj)
        a, b = rows[hrow[rj[0]]][0], rows[hrow[rj[-1]]][1]
        rep = (hyp[rj[-1] + 1: rj[-1] + 1 + n] == [hyp[j] for j in rj]) or \
            (rj[0] - n >= 0 and hyp[rj[0] - n: rj[0]] == [hyp[j] for j in rj])
        detail.append([s, n, round(a, 2), round(b, 2), bool(rep)])
    return {"N": len(ref), "H": len(hyp), **c, "var": var, "runs": detail,
            "merged": [[round(a, 2), round(b, 2)] for a, b in merged], "blk": blk, "nblk": nb,
            "cov_sec": sum(b - a for a, b in merged)}


def main():
    ap = argparse.ArgumentParser(description="Score one recording against its caption track.")
    ap.add_argument("--lang", required=True, help="zh, en, ko, th, vi, id, ms, es, de, fr")
    ap.add_argument("--captions", required=True, help="caption file (.vtt or .srt)")
    ap.add_argument("--hyp", required=True, help='JSON list of hypothesis segments: [[start, end, "text"], ...]')
    ap.add_argument("--max-sec", type=float, default=1800.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = [(float(x[0]), float(x[1]), x[2]) for x in json.load(open(a.hyp, encoding="utf-8"))]
    T = min(a.max_sec, max(r[1] for r in rows))
    cues = [(s, e, html.unescape(t).replace("\xa0", " ")) for s, e, t in read_cues(a.captions) if s < T]
    r = score(a.lang, cues, T, [x for x in rows if x[0] < T])
    json.dump(r, open(a.out, "w", encoding="utf-8"), ensure_ascii=False)
    print({k: r[k] for k in ("N", "S", "D", "I")}, "L=%.4f U=%.4f" % (1 - (r["S"] + r["D"] + r["I"]) / r["N"], 1 - (r["S"] + r["D"]) / r["N"]))


if __name__ == "__main__":
    main()
