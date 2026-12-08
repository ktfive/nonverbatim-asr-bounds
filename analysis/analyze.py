"""Paper 1: final statistics, identification analysis, sensitivity, figures -> final.json + figs/*.pdf"""
import bisect
import collections
import json
import os
import random
import re
import unicodedata

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys
import glob  # noqa: E402
import gzip  # noqa: E402
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "results")   # optional output folder
os.makedirs(OUT + "/figs", exist_ok=True)
CNT = sys.argv[1].split(",") if len(sys.argv) > 1 and sys.argv[1] else sorted(glob.glob(os.path.join(ROOT, "data", "counts", "*.json")))
SCREEN = json.load(open(os.path.join(ROOT, "data", "recordings.json")))
DROP_ENG = {"omni1b", "omni1b_s1"}                      # excluded: degenerate output
ZH_ONLY = {"dolphin_s", "dolphin_b"}                     # used for Chinese only
B = []
seen = set()
for p in CNT:
    for r in json.load(gzip.open(p, "rt", encoding="utf-8") if p.endswith(".gz") else open(p, encoding="utf-8")):
        if not SCREEN.get(r["id"], {}).get("keep"):
            continue
        if r["engine"] in DROP_ENG or (r["engine"] in ZH_ONLY and r["run"] != "zh"):
            continue
        k = (r["id"], r["engine"])
        if k in seen:
            continue
        seen.add(k)
        r["base"] = r["run"]
        r["engine"] = {"meralion_s1": "meralion"}.get(r["engine"], r["engine"])
        B.append(r)
A = []
FL = json.load(open(os.path.join(ROOT, "data", "fleurs_control.json")))


def strip_marks(s):
    return "".join(c for c in s if not unicodedata.category(c).startswith("M"))


# ---- filler lexicons: strict = hesitations, back-channels, discourse markers; extended adds frequent function words
LEX = {
    "zh": ("嗯 呃 啊 喔 哦 欸 誒 唉 哎 齁 呀 啦 吧 呢 耶 嘛 喲 阿",
           "那 就 是 就是 然後 對 這個 那個 所以 好 的 了 也 我們 你 我 他 它 在 有 一個 一 1"),
    "en": ("oh ah yeah yes okay right so well now alright hmm", "and the a i you know mean like just kind of sort actually basically that is it to we"),
    "ko": ("음 어 아 그 저 이제 좀 뭐 네 예 자 막", "그래서 그러니까 이렇게 그런 이런 거 것 요 이 가 은 는 을 를"),
    "vi": ("à ừ ờ ạ ơ ừm á ấy nhé nha vâng dạ thì là mà", "cái này đó và rồi như vậy thế các bạn mình em anh chị ok okay"),
    "id": ("eh ee em nah ya kan sih oke ok gitu deh lah tuh nih", "yang itu ini jadi dan kita kalian apa nya pun"),
    "ms": ("eh em ah ya kan lah ok okay tu ni", "yang itu ini jadi dan kita apa nya"),
    "es": ("eh em este pues bueno o sea vale ok okay ah mm", "y que entonces no sí si la el de en lo a"),
    "de": ("äh ähm ehm also ja halt eben mal nun okay ok ne", "und so oder dann das die der ich wir"),
    "fr": ("euh heu ben bah bon alors donc voilà enfin quoi hein ok okay ah", "et oui là le la les de que on je c est"),
    "th": ("ครับ ค่ะ คะ นะ เอ่อ อ่า อะ เนี่ย น่ะ จ้ะ", "ก็ แล้ว ที่ ว่า คือ"),
}


def make_matcher(base, level):
    strict, ext = LEX[base]
    words = strict.split() + (ext.split() if level == "ext" else [])
    if base in ("zh", "th"):
        alts = sorted({strip_marks(w) if base == "th" else w for w in words}, key=len, reverse=True)
        rx = re.compile("^(?:" + "|".join(map(re.escape, alts)) + ")+$")
        return lambda s: bool(rx.match(s))
    ws = set(words)
    return lambda s: all(w in ws for w in s.split())


def covered_fn(merged, before, after):
    starts = [m[0] for m in merged]

    def cov(a, b):
        k = bisect.bisect_right(starts, b + after) - 1
        while k >= 0 and merged[k][1] >= a - before:
            if merged[k][0] <= b + after:
                return True
            k -= 1
        return False
    return cov


def classify(r, level="strict", slack=(2.0, 1.0)):
    base = r["base"]
    m = make_matcher(base, level)
    cov = covered_fn(r["merged"], *slack) if r["merged"] else (lambda a, b: True)
    c = {"gap": 0, "filler": 0, "repeat": 0, "content": 0}
    for s, n, a, b, rep in r["runs"]:
        if not cov(a, b):
            c["gap"] += n
        elif m(s):
            c["filler"] += n
        elif rep:
            c["repeat"] += n
        else:
            c["content"] += n
    return c


def bounds(rs, level="strict", slack=(2.0, 1.0)):
    N = sum(r["N"] for r in rs)
    S = sum(r["S"] for r in rs)
    D = sum(r["D"] for r in rs)
    I = sum(r["I"] for r in rs)
    K = collections.Counter()
    for r in rs:
        K.update(r["_cls"][(level, slack)] if "_cls" in r and (level, slack) in r["_cls"] else classify(r, level, slack))
    return {"N": N, "S": S, "D": D, "I": I, "L": 1 - (S + D + I) / N, "C": 1 - (S + D + K["content"]) / N,
            "U": 1 - (S + D) / N, "tax": dict(K)}


def precompute(rs, settings):
    for r in rs:
        r["_cls"] = {st: classify(r, *st) for st in settings}


SETTINGS = [("strict", (2.0, 1.0)), ("ext", (2.0, 1.0)), ("strict", (0.0, 0.0)), ("strict", (5.0, 5.0))]
precompute(B, SETTINGS)
DEF = ("strict", (2.0, 1.0))

# ---------------------------------------------------------------- production corpora
prod = collections.OrderedDict()
for lg in ("zh", "en", "ko", "vi", "th", "id", "ms", "es", "de", "fr"):
    prod[lg] = [r for r in B if r["run"] == lg and r["engine"] == "turbo"]
P = {}
for k, rs in prod.items():
    b = bounds(rs, *DEF)
    b.update(lectures=len(rs), hours=sum(r["playSec"] for r in rs) / 3600, var=sum(r.get("var", 0) for r in rs),
             ext=bounds(rs, "ext", (2.0, 1.0))["C"], slack0=bounds(rs, "strict", (0.0, 0.0))["C"],
             slack5=bounds(rs, "strict", (5.0, 5.0))["C"])
    lv = [r["I"] / r["N"] for r in rs if r["N"]]
    lv.sort()
    b["lessonI_median"] = lv[len(lv) // 2]
    b["lessonI_q1"], b["lessonI_q3"] = lv[len(lv) // 4], lv[(3 * len(lv)) // 4]
    P[k] = b
# ---------------------------------------------------------------- engines
random.seed(20261207)
eng = collections.OrderedDict()
E = {}
for lg in ("zh", "en", "ko", "vi", "th", "id", "ms", "de", "es", "fr"):
    rs = [r for r in B if r["run"] == lg]
    names = sorted({r["engine"] for r in rs})
    if len(names) < 2:
        continue
    les = collections.defaultdict(dict)
    for r in rs:
        les[r["id"]][r["engine"]] = r
    common = sorted(l for l, d in les.items() if len(d) == len(names))
    eng[lg] = (names, common, les)
    E[lg] = {"blocks": sum(les[l][names[0]]["nblk"] for l in common), "lectures": len(common), "hours": sum(les[l][names[0]]["playSec"] for l in common) / 3600,
             "N": sum(les[l][names[0]]["N"] for l in common),
             "engines": {e: bounds([les[l][e] for l in common], *DEF) for e in names}}
NB = 20000
import numpy as np  # noqa: E402
VARS = [("default", ("strict", (2.0, 1.0)), ("gap", "filler", "repeat")),
        ("ext_lex", ("ext", (2.0, 1.0)), ("gap", "filler", "repeat")),
        ("slack0", ("strict", (0.0, 0.0)), ("gap", "filler", "repeat")),
        ("slack5", ("strict", (5.0, 5.0)), ("gap", "filler", "repeat")),
        ("no_gap", ("strict", (2.0, 1.0)), ("filler", "repeat")),
        ("filler_only", ("strict", (2.0, 1.0)), ("filler",))]
rng = np.random.default_rng(20261207)
BLK = 300.0
MIN_LECT_CLUSTER = 8


def run_labels(r, level, slack):
    base = r["base"]
    m = make_matcher(base, level)
    cov = covered_fn(r["merged"], *slack) if r["merged"] else (lambda a, b: True)
    out = []
    for s_, n, a, b, rep in r["runs"]:
        lab = "gap" if not cov(a, b) else ("filler" if m(s_) else ("repeat" if rep else "content"))
        out.append((min(r["nblk"] - 1, int(a // BLK)) if a >= 0 else 0, n, lab))
    return out


for r in B:
    r["_lab"] = {st: run_labels(r, *st) for st in SETTINGS}
# unit structure per language: list of (lecture, block) units, grouped by lecture
UNITS = {}
for lg, (names, common, les) in eng.items():
    units = [(l, k) for l in common for k in range(les[l][names[0]]["nblk"])]
    groups = []
    pos = 0
    for l in common:
        m = les[l][names[0]]["nblk"]
        groups.append((pos, m))
        pos += m
    UNITS[lg] = (units, groups)
IDX_BLOCK = {}
IDX_LECT = {}
for lg, (names, common, les) in eng.items():
    units, groups = UNITS[lg]
    cols = [g0 + rng.integers(0, m, size=(NB, m)) for g0, m in groups]   # stratified: resample blocks within lecture
    IDX_BLOCK[lg] = np.concatenate(cols, axis=1)
    # lecture-cluster bootstrap: draw lectures, take all their blocks
    lidx = rng.integers(0, len(common), size=(NB, len(common)))
    IDX_LECT[lg] = lidx


def q(x):
    return (float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975)))


def sgn(ci):
    return 1 if ci[0] > 0 else (-1 if ci[1] < 0 else 0)


def unit_matrix(lg, e, st, keep):
    names, common, les = eng[lg]
    rows = []
    for l in common:
        r = les[l][e]
        nb = r["nblk"]
        om = [0] * nb
        ii = [0] * nb
        for k, n, lab in r["_lab"][st]:
            ii[k] += n
            if lab in keep:
                om[k] += n
        for k in range(nb):
            N_, S_, D_ = r["blk"][k]
            rows.append([N_, S_ + D_, ii[k], ii[k] - om[k]])
    return np.array(rows, float)


def lecture_matrix(lg, e, st, keep):
    names, common, les = eng[lg]
    M = unit_matrix(lg, e, st, keep)
    units, groups = UNITS[lg]
    return np.array([M[g0:g0 + m].sum(axis=0) for g0, m in groups])


BREAKDOWN = False
DELTA_REF = (0.164,)   # largest |lambda_A - lambda_B| observed on the validation corpora (Section V)
KAPPA_REF = 0.004      # largest pooled rewrite differential |e_A - e_B|/N observed on the validation corpora (0.37 points)
EPS_REF = 0.41         # largest pooled fabricated share of omission-class insertions observed on the validation corpora


def pairs_for(st, keep, scheme="block", langs=None):
    res = []
    for lg, (names, common, les) in eng.items():
        if langs is not None and lg not in langs:
            continue
        stt = {}
        for e in names:
            if scheme == "block":
                a = unit_matrix(lg, e, st, keep)[IDX_BLOCK[lg]].sum(axis=1)
            else:
                a = lecture_matrix(lg, e, st, keep)[IDX_LECT[lg]].sum(axis=1)
            stt[e] = (1 - (a[:, 1] + a[:, 2]) / a[:, 0], 1 - (a[:, 1] + a[:, 3]) / a[:, 0], 1 - a[:, 1] / a[:, 0])
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                La, Ca, Ua = stt[a]
                Lb, Cb, Ub = stt[b]
                ci = {"LL": q(La - Lb), "UU": q(Ua - Ub), "CC": q(Ca - Cb), "LaUb": q(La - Ub), "UaLb": q(Ua - Lb),
                      "CaUb": q(Ca - Ub), "UaCb": q(Ua - Cb)}
                def p2s(x):
                    return float(min(1.0, 2 * min((x <= 0).mean(), (x >= 0).mean())))
                pv = {"conv": p2s(La - Lb),
                      "p1": float(min(1.0, 2 * min((La - Ub <= 0).mean(), (Ua - Lb >= 0).mean()))),
                      "p2": float(min(1.0, 2 * min((Ca - Ub <= 0).mean(), (Ua - Cb >= 0).mean()))),
                      "p3": float(min(1.0, 2 * min(max((Ca - Cb <= 0).mean(), (Ua - Ub <= 0).mean()),
                                                   max((Ca - Cb >= 0).mean(), (Ua - Ub >= 0).mean()))))}
                conv = sgn(ci["LL"])
                p1 = 1 if ci["LaUb"][0] > 0 else (-1 if ci["UaLb"][1] < 0 else 0)
                p2 = 1 if ci["CaUb"][0] > 0 else (-1 if ci["UaCb"][1] < 0 else 0)
                sc, su = sgn(ci["CC"]), sgn(ci["UU"])
                p3 = sc if (sc != 0 and sc == su) else 0
                rec = {"lang": lg, "a": a, "b": b, "ci": ci, "conv": conv, "p1": p1, "p2": p2, "p3": p3, "pv": pv,
                       "sigU": su, "sigC": sc}
                if BREAKDOWN:
                    star, signs = breakdown(Ca, Ua, Cb, Ub, extra=DELTA_REF)
                    rec["dstar"] = star
                    rec["sign_ref"] = {str(d): signs[d] for d in DELTA_REF}
                    reg = {"p1": (ci["LaUb"][0], ci["UaLb"][1]), "p2": (ci["CaUb"][0], ci["UaCb"][1]),
                           "p3": region_at(Ca, Ua, Cb, Ub, 0.0), "p3d": region_at(Ca, Ua, Cb, Ub, DELTA_REF[0])}
                    rec["kstar"] = {k: kappa_star(*v) for k, v in reg.items()}
                    Cea, Ceb = (1 - EPS_REF) * Ca + EPS_REF * La, (1 - EPS_REF) * Cb + EPS_REF * Lb
                    lo, hi = q(Cea - Ub)[0], q(Ua - Ceb)[1]
                    rec["p2eps"] = 1 if lo > 0 else (-1 if hi < 0 else 0)
                res.append(rec)
    return res


def count(pr):
    return {"pairs": len(pr), "conv": sum(p["conv"] != 0 for p in pr), "p1": sum(p["p1"] != 0 for p in pr),
            "p2": sum(p["p2"] != 0 for p in pr), "p3": sum(p["p3"] != 0 for p in pr),
            "conv_not_p3": sum(p["conv"] != 0 and p["p3"] != p["conv"] for p in pr),
            "p3_contra_conv": sum(p["p3"] != 0 and p["p3"] == -p["conv"] for p in pr),
            "conv_reversed_U": sum(p["conv"] != 0 and p["sigU"] == -p["conv"] for p in pr)}


def holm(pr, key, alpha=0.05):
    ps = sorted((p["pv"][key], i) for i, p in enumerate(pr))
    m = len(ps)
    ok = 0
    for k, (pval, i) in enumerate(ps):
        if pval <= alpha / (m - k):
            ok += 1
        else:
            break
    return ok


sys.path.insert(0, ROOT)
from nvbounds.breakdown import breakdown, kappa_star, region_at  # noqa: E402
SENS = {}
SENS_PAIRS = {}
for vname, st, keep in VARS:
    BREAKDOWN = vname == "default"
    pr = pairs_for(st, keep, "block")
    BREAKDOWN = False
    SENS[vname] = count(pr)
    SENS_PAIRS[vname] = [{k: q[k] for k in ("lang", "a", "b", "conv", "p1", "p2", "p3", "sigU", "sigC")} for q in pr]
    if vname == "default":
        PAIRS = pr
BIG = [lg for lg, (names, common, les) in eng.items() if len(common) >= MIN_LECT_CLUSTER]
ROB = {"langs": BIG, "block": count(pairs_for(*VARS[0][1:], "block", BIG)),
       "lecture": count(pairs_for(*VARS[0][1:], "lecture", BIG))}
print("ROBUSTNESS", json.dumps(ROB))
json.dump({"sens_pairs": SENS_PAIRS,
           "lecture_pairs": [{k: q[k] for k in ("lang", "a", "b", "conv", "p1", "p2", "p3", "sigU", "sigC")} for q in pairs_for(*VARS[0][1:], "lecture", BIG)]},
          open(OUT + "/sens_pairs.json", "w"), indent=1)
for p in PAIRS:
    x, y = E[p["lang"]]["engines"][p["a"]], E[p["lang"]]["engines"][p["b"]]
    p.update(dL=x["L"] - y["L"], dC=x["C"] - y["C"], dU=x["U"] - y["U"])
summ = {"pairs": len(PAIRS), "conv": sum(p["conv"] != 0 for p in PAIRS), "p3": sum(p["p3"] != 0 for p in PAIRS),
        "p2": sum(p["p2"] != 0 for p in PAIRS), "p1": sum(p["p1"] != 0 for p in PAIRS),
        "conv_not_p3": sum(p["conv"] != 0 and p["p3"] != p["conv"] for p in PAIRS),
        "conv_reversed_U": sum(p["conv"] != 0 and p["sigU"] == -p["conv"] for p in PAIRS),
        "conv_contradict_p3": sum(p["conv"] != 0 and p["p3"] == -p["conv"] for p in PAIRS),
        "holm": {k: holm(PAIRS, k) for k in ("conv", "p1", "p2", "p3")},
        "breakdown": {"delta_ref": DELTA_REF[0],
                      "id_at_ref": sum(p["sign_ref"][str(DELTA_REF[0])] != 0 for p in PAIRS),
                      "contra_conv_at_ref": sum(p["sign_ref"][str(DELTA_REF[0])] == -p["conv"] != 0 for p in PAIRS),
                      "dstar": sorted([p["dstar"] for p in PAIRS if p["dstar"] is not None])},
        "rewrite": {"kappa_ref": KAPPA_REF,
                    "id": {k: sum(p["kstar"][k] is not None for p in PAIRS) for k in ("p1", "p2", "p3", "p3d")},
                    "id_at_ref": {k: sum((p["kstar"][k] or 0) > KAPPA_REF for p in PAIRS) for k in ("p1", "p2", "p3", "p3d")},
                    "kstar_p3": sorted(round(p["kstar"]["p3"], 5) for p in PAIRS if p["kstar"]["p3"] is not None)},
        "eps": {"eps_ref": EPS_REF, "p2eps": sum(p["p2eps"] != 0 for p in PAIRS),
                "p2eps_contra_p2": sum(p["p2eps"] != 0 and p["p2eps"] != p["p2"] for p in PAIRS)}}
# ---------------------------------------------------------------- FLEURS control (production model)
ctrl = {}
for lg in ("en", "ko", "vi", "th", "id", "ms", "es", "de", "fr"):
    if lg in FL:
        lec = P[lg]
        ctrl[lg] = {"fleurs_I": FL[lg]["I"], "fleurs_S": FL[lg]["S"], "fleurs_D": FL[lg]["D"], "fleurs_utt": FL[lg]["utt"],
                    "fleurs_N": FL[lg]["N"], "lect_I": lec["I"] / lec["N"], "ratio": (lec["I"] / lec["N"]) / FL[lg]["I"]}
final = {"prod": P, "engines": E, "pairs": PAIRS, "summary": summ, "control": ctrl, "sens": SENS, "robust": ROB,
         "totals": {"lectures": len({r["id"] for r in B}), "hours": None}}
L = {}
for r in B:
    L.setdefault(r["id"], (r["playSec"], r["N"]))
final["totals"]["hours"] = sum(v[0] for v in L.values()) / 3600
final["totals"]["tokens"] = sum(v[1] for v in L.values())
final["totals"]["fleurs_utt"] = sum(FL[k]["utt"] for k in FL)
json.dump(final, open(OUT + "/final.json", "w"), indent=1, ensure_ascii=False, default=str)

# ---------------------------------------------------------------- figures
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
C1, C2, C3, C4 = "#257de0", "#f47230", "#00b894", "#f2a600"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "font.size": 8,
                     "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.linewidth": 0.6, "pdf.fonttype": 42})
LBL = {"zh": "zh", "en": "en", "ko": "ko", "vi": "vi", "th": "th", "id": "id",
       "ms": "ms", "es": "es", "de": "de", "fr": "fr"}
keys = list(P.keys())
# Fig 1: error decomposition
fig, ax = plt.subplots(figsize=(3.45, 2.3))
x = range(len(keys))
s = [P[k]["S"] / P[k]["N"] * 100 for k in keys]
d = [P[k]["D"] / P[k]["N"] * 100 for k in keys]
ins = [P[k]["I"] / P[k]["N"] * 100 for k in keys]
w = 0.68
ax.bar(x, s, w, color=C1, edgecolor="white", linewidth=0.8, label="Substitution")
ax.bar(x, d, w, bottom=s, color=C2, edgecolor="white", linewidth=0.8, label="Deletion")
ax.bar(x, ins, w, bottom=[a + b for a, b in zip(s, d)], color=C3, edgecolor="white", linewidth=0.8, label="Insertion", hatch="////")
for i, k in enumerate(keys):
    tot = s[i] + d[i] + ins[i]
    ax.text(i, tot + 0.4, f"{ins[i] / tot * 100:.0f}%", ha="center", va="bottom", fontsize=6.5, color=INK)
ax.set_xticks(list(x))
ax.set_xticklabels([LBL[k] for k in keys], rotation=45, ha="right")
ax.set_ylabel("Errors per 100 ref. tokens")
ax.yaxis.grid(True, color=GRID, linewidth=0.5)
ax.set_axisbelow(True)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
ax.legend(frameon=False, fontsize=6.5, loc="upper left", ncol=1)
ax.set_ylim(0, max(a + b + c for a, b, c in zip(s, d, ins)) * 1.15)
fig.tight_layout(pad=0.3)
fig.savefig(OUT + "/figs/fig_decomp.pdf")
plt.close(fig)
# Fig 2: taxonomy shares
fig, ax = plt.subplots(figsize=(3.45, 2.2))
cats = [("gap", "Uncaptioned span", C1, ""), ("filler", "Filler / marker", C2, ""), ("repeat", "Repetition", C4, ""),
        ("content", "Content", C3, "////")]
bottom = [0] * len(keys)
for cat, lab, col, h in cats:
    vals = [P[k]["tax"].get(cat, 0) / max(1, P[k]["I"]) * 100 for k in keys]
    ax.bar(range(len(keys)), vals, w, bottom=bottom, color=col, edgecolor="white", linewidth=0.8, label=lab, hatch=h)
    bottom = [a + b for a, b in zip(bottom, vals)]
ax.set_xticks(range(len(keys)))
ax.set_xticklabels([LBL[k] for k in keys], rotation=45, ha="right")
ax.set_ylabel("Share of insertions (%)")
ax.set_ylim(0, 100)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
ax.legend(frameon=False, fontsize=6.3, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, handlelength=1.2, columnspacing=0.8)
fig.tight_layout(pad=0.3, rect=(0, 0, 1, 0.93))
fig.savefig(OUT + "/figs/fig_taxonomy.pdf")
plt.close(fig)
# Fig 3: bound intervals per engine (languages with >=3 engines)
langs3 = [lg for lg in E if len(E[lg]["engines"]) >= 3]
fig, axes = plt.subplots(1, len(langs3), figsize=(7.1, 2.2), sharey=False, squeeze=False)
axes = axes[0]
for ax, lg in zip(axes, langs3):
    items = sorted(E[lg]["engines"].items(), key=lambda kv: kv[1]["U"])
    for j, (e, b) in enumerate(items):
        ax.plot([b["L"] * 100, b["U"] * 100], [j, j], color=C1, linewidth=2, solid_capstyle="round")
        ax.plot([b["L"] * 100], [j], marker="|", color=INK, markersize=7)
        ax.plot([b["C"] * 100], [j], marker="o", color=C2, markersize=4, markeredgecolor="white", markeredgewidth=0.6)
        ax.plot([b["U"] * 100], [j], marker="|", color=INK, markersize=7)
    ax.set_yticks(range(len(items)))
    SHORT = {"breeze": "Breeze-ASR-25", "turbo": "Whisper-turbo", "funasr": "Fun-ASR", "meralion": "MERaLiON", "omni1b": "omniASR-1B",
             "dolphin_b": "Dolphin-base", "dolphin_s": "Dolphin-small", "phowhisper": "PhoWhisper", "typhoon": "Typhoon"}
    ax.set_yticklabels([SHORT[e] for e, _ in items], fontsize=6.3)
    ax.set_title(lg, fontsize=8, color=INK)
    ax.xaxis.grid(True, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="x", labelsize=6.5)
axes[0].set_xlabel("Accuracy (%)")
fig.tight_layout(pad=0.3, w_pad=0.6)
fig.savefig(OUT + "/figs/fig_bounds.pdf")
plt.close(fig)
# Fig 4: identification summary
fig, ax = plt.subplots(figsize=(3.45, 1.95))
lev = [("Conventional (point)", summ["conv"]), ("P3: taxonomy + common fraction", summ["p3"]),
       ("P3 relaxed: fractions differ \u2264 %.2f" % summ["breakdown"]["delta_ref"], summ["breakdown"]["id_at_ref"]),
       ("P2: taxonomy only", summ["p2"]), ("P1: no assumption", summ["p1"])]
ax.barh(range(len(lev)), [v for _, v in lev], 0.6, color=C1)
for i, (_, v) in enumerate(lev):
    ax.text(v + 0.6, i, f"{v}/{summ['pairs']}", va="center", fontsize=7, color=INK)
ax.set_yticks(range(len(lev)))
ax.set_yticklabels([n for n, _ in lev], fontsize=7)
ax.invert_yaxis()
ax.set_xlim(0, summ["pairs"] * 1.15)
ax.set_xlabel("Pairs with a winner")
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
fig.tight_layout(pad=0.3)
fig.savefig(OUT + "/figs/fig_ident.pdf")
plt.close(fig)
print(json.dumps(summ))
for k, b in P.items():
    print(f"{k:6s} n={b['lectures']:3d} h={b['hours']:.1f} N={b['N']} S={b['S']/b['N']*100:.1f} D={b['D']/b['N']*100:.1f} "
          f"I={b['I']/b['N']*100:.1f} L={b['L']*100:.1f} C={b['C']*100:.1f} Cext={b['ext']*100:.1f} C0={b['slack0']*100:.1f} "
          f"C5={b['slack5']*100:.1f} U={b['U']*100:.1f} tax={b['tax']} var={b['var']}")
