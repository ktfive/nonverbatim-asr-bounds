# nonverbatim-asr-bounds

Scoring code and data for the paper

> C.-H. Chen, "Evaluating Lecture Captioning Technology for Learners: Accuracy Bounds,
> Key-Term Fidelity, and Robust Rankings From Edited Captions."

When the reference is an edited caption rather than a verbatim transcript, word error rate
charges a recognizer for transcribing speech that the caption omits. This repository computes
the sharp bounds on captioned-content accuracy

    L = 1 - (S + D + I) / N   <=   C = 1 - (S + D + I_C) / N   <=   theta   <=   U = 1 - (S + D) / N

and tests which pairwise system rankings are identified under three nested assumption sets
(P1, P2, P3) with a stratified block bootstrap. Breakdown points measure how far the strongest
assumption (equal fabricated fractions, P3) can be relaxed, to |lambda_A - lambda_B| <= delta,
before a ranking is lost. Key-content weights (for example, higher weights for lecture-specific
terms), a tolerated taxonomy error and a rewrite margin extend the same tests.

## Contents

| Path | What it is |
|---|---|
| `nvbounds/align.py` | normalization, tokenization, anchored minimum-edit alignment |
| `nvbounds/breakdown.py` | identification regions and tests under a bounded difference in fabricated fractions; breakdown points |
| `nvbounds/score.py` | scores one recording against its caption track: counts per 5-minute block and every insertion run |
| `nvbounds/weights.py` | key terms of a recording (from its captions only) and weighted scoring; with weight 1 it equals `score.py` |
| `analysis/analyze.py` | insertion taxonomy (with filler lexicons for ten languages), bounds, identification tests, breakdown points, Holm adjustment, sensitivity variants, figures |
| `analysis/validate_multiref.py` | validation on corpora with verbatim and non-verbatim transcripts, including breakdown points and observed differences in fabricated fractions |
| `data/recordings.json` | the 280 candidate recordings with language, screening decision and reason (170 kept) |
| `data/screening_check.json` | criterion (iv) re-applied with Whisper-v3-turbo and with Omnilingual-ASR outputs (length ratio, token difference) |
| `analysis/rewrite_taxonomy_check.py` | rewrite differentials and tolerated taxonomy error on the validation corpora |
| `data/counts/*.json` | per-recording, per-model counts and insertion runs for the kept recordings |
| `data/fleurs_control.json` | error rates of the reference recognizer on FLEURS |
| `data/weighted/` | weighted counts with key-term weight 2 and 5, key-term-only counts, the key terms of every recording, and key-term shares |
| `results/` | output of the analysis as reported in the paper |

Recording identifiers are public video identifiers or open-courseware lecture names. Audio and
caption text are not redistributed.

## Reproduce the tables and figures

    pip install -r requirements.txt
    python analysis/analyze.py

This reads `data/` and writes `results/final.json`, `results/sens_pairs.json` and
`results/figs/*.pdf`. The bootstrap uses a fixed seed, so the output is identical to the files
in `results/`. The key-content results (weight 2, weight 5, key terms only) are reproduced with

    python analysis/analyze.py data/weighted/r2.json.gz results/r2
    python analysis/analyze.py data/weighted/r5.json.gz results/r5
    python analysis/analyze.py data/weighted/key_only.json.gz results/key_only

and summarized in `results/weighted_summary.json`.

## Score your own system

    python -m nvbounds.score --lang en --captions talk.vtt --hyp talk_hyp.json --out talk_counts.json

`talk_hyp.json` is a list of hypothesis segments `[[start_sec, end_sec, "text"], ...]`.
The command prints N, S, D, I and the bounds L and U; the output file has the layout of the
entries in `data/counts/` (add `id`, `engine`, `run`, `lang` and `playSec` to analyze it with
`analysis/analyze.py`).

## Validation corpora

`analysis/validate_multiref.py` expects the verbatim and non-verbatim token lists of the
Earnings-22 subset and Rev16 released at https://github.com/revdotcom/speech-datasets
(multireferences). They are not redistributed here; `results/validation_multiref.json`
contains the output reported in the paper.

## License

MIT
