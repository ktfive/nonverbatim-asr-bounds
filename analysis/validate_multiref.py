"""Validation on corpora with verbatim (V) and non-verbatim (NV) transcripts of the same audio.

Scores each recognizer against NV (L, C, U), derives the oracle theta from V, and checks the
assumptions and the ranking decisions.

Usage: python analysis/validate_multiref.py HYP_DIR ENGINES OUT.json TOKENS.json
  HYP_DIR/hyp/<engine>.jsonl holds the recognizer output, TOKENS.json the V and NV token lists
  built from https://github.com/revdotcom/speech-datasets (multireferences).
"""
import collections
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nvbounds.align import align, norm_words  # noqa: E402
from nvbounds.breakdown import breakdown, sign_at  # noqa: E402

D = sys.argv[1]                                   # directory with hyp/<engine>.jsonl
ENGS = sys.argv[2].split(",")
OUTP = sys.argv[3]
MR = json.load(open(sys.argv[4]))
STRICT = set("oh ah yeah yes okay right so well now alright hmm".split())
BLK = 400                                          # block = 400 NV tokens
NB = 20000
rng = np.random.default_rng(20261208)


def norm(tokens):
    return norm_words(" ".join(t for t in tokens if not re.match(r"^<.*>$", t)))


def hyp_of(e, tag, fid):
    p = os.path.join(D, "hyp", e + ".jsonl")
    H = {}
    for line in open(p, encoding="utf-8"):
        r = json.loads(line)
        if r.get("key", "").startswith(f"{tag}|{fid}|") and "text" in r:
            H[int(r["key"].split("|")[2])] = r["text"]
    prep = json.load(open(os.path.join(D, "prep", f"{tag}_{fid}.json")))
    c = prep["cuts"]
    need = [i for i in range(len(c) - 1) if c[i + 1] - c[i] > 0.3]
    if not need or any(i not in H for i in need):
        return None
    return norm(" ".join(H[i] for i in need).split())


def analyse(v, r, h):
    """v: verbatim, r: non-verbatim (reference), h: hypothesis; returns counts per NV block."""
    N = len(r)
    nb = max(1, (N + BLK - 1) // BLK)
    blk = np.zeros((nb, 7))                        # N, S+D, I, I_content, I_g, I_g_content, I_o_in_omission_classes
    for i in range(N):
        blk[i // BLK, 0] += 1
    pi = align(r, h)                               # observed alignment pi
    phi = align(v, r)                              # NV to V (phi)
    psi = align(v, h)                              # hypothesis to V (psi)
    cov = set()
    exact = set()                                   # NV positions identical to V (not rewrites)
    a1 = collections.Counter()
    for op, i, j in phi:
        if op in ("M", "S"):
            cov.add(i)
        if op == "M":
            exact.add(j)
        a1[op] += 1
    hv = {}
    for op, i, j in psi:
        if op in ("M", "S"):
            hv[j] = i
    # insertion runs of pi -> classes (no time stamps, so no gap class)
    par_err = [0]
    last_i = -1
    runs, cur = [], []
    for op, i, j in pi + [("M", None, None)]:
        if op == "I":
            cur.append((j, last_i))
            continue
        if cur:
            runs.append(cur)
            cur = []
        if op in ("S", "D"):
            blk[min(nb - 1, i // BLK), 1] += 1
            if i in exact:
                par_err[0] += 1
        if i is not None:
            last_i = i
    stats = collections.Counter()
    for run in runs:
        js = [j for j, _ in run]
        k = min(nb - 1, max(0, run[0][1]) // BLK)
        n = len(js)
        toks = [h[j] for j in js]
        rep = h[js[-1] + 1: js[-1] + 1 + n] == toks or (js[0] - n >= 0 and h[js[0] - n: js[0]] == toks)
        cls = "filler" if all(t in STRICT for t in toks) else ("repeat" if rep else "content")
        for j in js:
            sup = j in hv and hv[j] not in cov
            blk[k, 2] += 1
            if cls == "content":
                blk[k, 3] += 1
            if not sup:
                blk[k, 4] += 1
                if cls == "content":
                    blk[k, 5] += 1
            elif cls != "content":
                blk[k, 6] += 1
            stats[(cls, "sup" if sup else "fab")] += 1
    # accuracy against the verbatim transcript
    cv = collections.Counter(op for op, _, _ in psi)
    av = 1 - (cv["S"] + cv["D"] + cv["I"]) / len(v)
    Ig = int(blk[:, 4].sum())
    theta_par = 1 - (par_err[0] + Ig) / max(1, len(exact))
    return blk, {"A_V": av, "K": len(v), "phi": dict(a1), "cls": {f"{a}_{b}": c for (a, b), c in stats.items()},
                 "theta_par": theta_par, "N_exact": len(exact), "SD_exact": par_err[0]}


def summ(b):
    N, SD, I, IC, Ig, IgC = b[0], b[1], b[2], b[3], b[4], b[5]
    return {"L": 1 - (SD + I) / N, "C": 1 - (SD + IC) / N, "U": 1 - SD / N, "theta": 1 - (SD + Ig) / N,
            "I_rate": I / N, "lam": (IgC / IC) if IC else None, "Ig_share": Ig / I if I else None,
            "C_le_theta": bool(IC >= Ig)}


out = {"files": {}, "sets": {}}
for ds, tag in (("e22", "e"), ("rev16", "r")):
    per = {}
    for fid, vv in MR[ds].items():
        if not os.path.exists(os.path.join(D, "prep", f"{tag}_{fid}.json")):
            continue
        v, r = norm(vv["V"]), norm(vv["NV"])
        for e in ENGS:
            h = hyp_of(e, tag, fid)
            if h is None:
                continue
            blk, info = analyse(v, r, h)
            per[(fid, e)] = (blk, info)
            out["files"][f"{ds}|{fid}|{e}"] = {**summ(blk.sum(axis=0)), **info, "N": int(blk[:, 0].sum())}
            print(ds, fid, e, {k: round(x, 4) if isinstance(x, float) else x for k, x in out["files"][f"{ds}|{fid}|{e}"].items() if k in ("L", "C", "theta", "U", "A_V")}, flush=True)
    fids = sorted({f for f, _ in per})
    engs = [e for e in ENGS if all((f, e) in per for f in fids)]
    if not fids or not engs:
        continue
    res = {"files": len(fids), "engines": engs, "tot": {}, "pairs": []}
    mats = {e: np.concatenate([per[(f, e)][0] for f in fids]) for e in engs}
    # same blocks for all engines (blocks of NV tokens); stratified: resample within file
    sizes = [per[(f, engs[0])][0].shape[0] for f in fids]
    offs = np.cumsum([0] + sizes[:-1])
    idx = np.concatenate([o + rng.integers(0, m, size=(NB, m)) for o, m in zip(offs, sizes)], axis=1)
    boot = {}
    for e in engs:
        tot = mats[e].sum(axis=0)
        av_num = sum(per[(f, e)][1]["A_V"] * per[(f, e)][1]["K"] for f in fids)
        res["tot"][e] = {**summ(tot), "A_V": av_num / sum(per[(f, e)][1]["K"] for f in fids)}
        a = mats[e][idx].sum(axis=1)
        N, SD, I, IC, Ig = a[:, 0], a[:, 1], a[:, 2], a[:, 3], a[:, 4]
        boot[e] = {"L": 1 - (SD + I) / N, "C": 1 - (SD + IC) / N, "U": 1 - SD / N, "T": 1 - (SD + Ig) / N}

    def q(x):
        return [float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975))]

    def sg(ci):
        return 1 if ci[0] > 0 else (-1 if ci[1] < 0 else 0)
    for i, a in enumerate(engs):
        for b in engs[i + 1:]:
            A, B = boot[a], boot[b]
            ci = {"LL": q(A["L"] - B["L"]), "UU": q(A["U"] - B["U"]), "CC": q(A["C"] - B["C"]), "TT": q(A["T"] - B["T"]),
                  "LaUb": q(A["L"] - B["U"]), "UaLb": q(A["U"] - B["L"]), "CaUb": q(A["C"] - B["U"]), "UaCb": q(A["U"] - B["C"])}
            conv = sg(ci["LL"])
            p1 = 1 if ci["LaUb"][0] > 0 else (-1 if ci["UaLb"][1] < 0 else 0)
            p2 = 1 if ci["CaUb"][0] > 0 else (-1 if ci["UaCb"][1] < 0 else 0)
            sc, su = sg(ci["CC"]), sg(ci["UU"])
            p3 = sc if (sc != 0 and sc == su) else 0
            d_av = res["tot"][a]["A_V"] - res["tot"][b]["A_V"]
            dlam = abs(res["tot"][a]["lam"] - res["tot"][b]["lam"])
            star, _ = breakdown(A["C"], A["U"], B["C"], B["U"])
            s_obs = sign_at(A["C"], A["U"], B["C"], B["U"], dlam)
            res["pairs"].append({"a": a, "b": b, "ci": ci, "conv": conv, "p1": p1, "p2": p2, "p3": p3, "oracle_theta": sg(ci["TT"]),
                                 "dTheta": res["tot"][a]["theta"] - res["tot"][b]["theta"], "dA_V": d_av,
                                 "dlam": dlam, "dstar": star, "sign_at_dlam": s_obs})
    out["sets"][ds] = res
    print(ds, json.dumps(res["tot"], indent=0), flush=True)
    for p in res["pairs"]:
        print(ds, p["a"], p["b"], "conv", p["conv"], "p1", p["p1"], "p2", p["p2"], "p3", p["p3"], "oracle", p["oracle_theta"],
              "dTheta %.4f dA_V %.4f" % (p["dTheta"], p["dA_V"]), "dlam %.3f dstar %s sign@dlam %d" % (p["dlam"], p["dstar"], p["sign_at_dlam"]))
json.dump(out, open(OUTP, "w"), indent=1)
