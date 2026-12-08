"""Key-content weighting (paper Section III-G, Proposition 5).

Key terms of a recording are the token types that occur at least TF_MIN times in its caption track and in at
most a fraction DF_MAX of the recordings of the same language. They are derived from the captions alone, before
any system is scored. score_weighted() returns the same structure as score.score(), with every count replaced by
a weighted sum: key tokens weigh r, all other tokens 1. Substitutions and deletions carry the weight of the
reference token, insertions the weight of the inserted token. With r = 1 the output equals score.score().
"""
import collections
import math

from .align import align
from .score import tokenizer

TF_MIN, DF_MAX = 2, 0.2


def key_terms(caption_tokens, langs, tf_min=TF_MIN, df_max=DF_MAX):
    """caption_tokens: {rec_id: [tokens]}; langs: {rec_id: language code}. Returns {rec_id: set of key types}."""
    tf = {i: collections.Counter(t) for i, t in caption_tokens.items()}
    df, n = collections.defaultdict(collections.Counter), collections.Counter()
    for i, lg in langs.items():
        n[lg] += 1
        df[lg].update(set(tf[i]))
    return {i: {t for t, c in tf[i].items() if c >= tf_min and df[lg][t] <= max(1, math.floor(df_max * n[lg]))}
            for i, lg in langs.items()}


def score_weighted(base, ref_cues, T, rows_txt, key, r, block_sec=300.0):
    w = (lambda u: r if u in key else 1.0)
    U, UH = tokenizer(base, True), tokenizer(base, False)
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
    nb = max(1, int(math.ceil(T / block_sec)))
    blk = [[0.0, 0.0, 0.0] for _ in range(nb)]
    for q, tt in enumerate(rt):
        blk[min(nb - 1, int(tt // block_sec))][0] += w(ref[q])
    c = {"M": 0.0, "S": 0.0, "D": 0.0, "I": 0.0}
    for op, i, j in ops:
        if op in ("S", "D"):
            blk[min(nb - 1, int(rt[i] // block_sec))][1 if op == "S" else 2] += w(ref[i])
            c[op] += w(ref[i])
        elif op == "I":
            c["I"] += w(hyp[j])
        else:
            c["M"] += w(ref[i])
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
        n = len(rj)
        a, b = rows[hrow[rj[0]]][0], rows[hrow[rj[-1]]][1]
        rep = (hyp[rj[-1] + 1: rj[-1] + 1 + n] == [hyp[j] for j in rj]) or \
            (rj[0] - n >= 0 and hyp[rj[0] - n: rj[0]] == [hyp[j] for j in rj])
        detail.append([sep.join(hyp[j] for j in rj), sum(w(hyp[j]) for j in rj), round(a, 2), round(b, 2), bool(rep)])
    return {"N": sum(w(u) for u in ref), "H": len(hyp), **c, "var": 0, "runs": detail,
            "merged": [[round(a, 2), round(b, 2)] for a, b in merged], "blk": blk, "nblk": nb,
            "cov_sec": sum(b - a for a, b in merged)}


def key_only(rec_r1, rec_r2):
    """Key-term-only record from the r = 1 and r = 2 records of the same recording and system."""
    r = dict(rec_r2)
    for k in ("N", "S", "D", "I", "M"):
        r[k] = rec_r2[k] - rec_r1[k]
    r["blk"] = [[x2 - x1 for x1, x2 in zip(b1, b2)] for b1, b2 in zip(rec_r1["blk"], rec_r2["blk"])]
    runs = [[q2[0], q2[1] - q1[1], q2[2], q2[3], q2[4]] for q1, q2 in zip(rec_r1["runs"], rec_r2["runs"])]
    r["runs"] = [q for q in runs if q[1] > 0]
    return r
