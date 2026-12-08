"""Validation quantities for Section III-G: rewrite differentials eta and the fabricated share of omission-class insertions.

Reads results/validation_multiref.json (output of validate_multiref.py) and prints, per corpus and model pair,
the pooled rewrite differential eta = (e_A - e_B) / N, where e_s counts the substitutions and deletions of model s
on reference positions that do not render a spoken token, and, per corpus and model, the fabricated share of
omission-class insertions (the tolerance epsilon of Corollary 2).
"""
import collections
import itertools
import json
import os
import statistics

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
d = json.load(open(os.path.join(ROOT, "results", "validation_multiref.json")))
pool = collections.defaultdict(collections.Counter)
per_file = []
by_file = collections.defaultdict(dict)
for k, v in d["files"].items():
    corpus, f, m = k.split("|")
    by_file[(corpus, f)][m] = v
    e = (1 - v["U"]) * v["N"] - v["SD_exact"]
    p = pool[(corpus, m)]
    p["N"] += v["N"]
    p["e"] += e
    p["R"] += v["N"] - v["N_exact"]
    for c, n in v["cls"].items():
        p[c] += n
for (corpus, f), ms in by_file.items():
    for a, b in itertools.combinations(sorted(ms), 2):
        ea = (1 - ms[a]["U"]) * ms[a]["N"] - ms[a]["SD_exact"]
        eb = (1 - ms[b]["U"]) * ms[b]["N"] - ms[b]["SD_exact"]
        per_file.append(abs(ea - eb) / ms[a]["N"])
print("per-file |eta| (points): median %.2f, max %.2f" % (100 * statistics.median(per_file), 100 * max(per_file)))
for corpus in sorted({c for c, _ in pool}):
    ms = sorted(m for c, m in pool if c == corpus)
    for m in ms:
        p = pool[(corpus, m)]
        fab_o = p["filler_fab"] + p["repeat_fab"]
        o = fab_o + p["filler_sup"] + p["repeat_sup"]
        print("%s %-12s rewrite share %.3f, rewritten positions charged %.3f, epsilon %.3f, supported content / fabricated omission-class %.1f"
              % (corpus, m, p["R"] / p["N"], p["e"] / p["R"], fab_o / o, p["content_sup"] / fab_o))
    for a, b in itertools.combinations(ms, 2):
        print("%s %s vs %s: eta = %.2f points" % (corpus, a, b, 100 * (pool[(corpus, a)]["e"] - pool[(corpus, b)]["e"]) / pool[(corpus, a)]["N"]))
