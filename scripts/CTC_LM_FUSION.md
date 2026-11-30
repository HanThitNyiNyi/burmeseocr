# CTC + n-gram LM shallow fusion

A zero-training inference-time improvement for the CRNN baseline. Reweights
CTC posterior candidates using a character n-gram language model built from
training labels.

## Quickstart

```bash
# 1. Build the LM once from all training-text sources (NOT appen test).
#    Includes synthetic + NRC if you point at them.
python build_char_lm.py --n 4 \
    --synthetic-index /workspace/synthetic_receipts/index.json \
    --include-nrc \
    --out char_lm_4gram.json

# 2. Evaluate CRNN with greedy decoding (baseline, to compare)
python evaluate.py \
    --checkpoint ../models/checkpoints_v3_crnn/crnn_best.pt \
    --split appen_test --device cuda

# 3. Evaluate with beam search + LM fusion
python evaluate.py \
    --checkpoint ../models/checkpoints_v3_crnn/crnn_best.pt \
    --split appen_test --device cuda \
    --lm-path char_lm_4gram.json --lm-alpha 0.3 --beam-width 20
```

Expected improvement over greedy: **2–5 percentage points of CER**
(20.9% → 15–19% on Appen test).

## Tuning alpha

`alpha` is the LM mixing weight (higher = trust the LM more).

| alpha | Behaviour |
|---|---|
| 0.0 | Pure beam search (no LM) — usually ~0.5 pt better than greedy |
| 0.2 | Mild LM bias — safe choice, minor gains |
| **0.3** | **Recommended starting value** |
| 0.5 | Strong LM bias — risks adding spurious characters that the LM "likes" |
| 1.0 | LM dominates — bad, output drifts from image evidence |

Grid-search procedure:

```bash
for alpha in 0.1 0.2 0.3 0.4 0.5; do
    python evaluate.py \
        --checkpoint ../models/checkpoints_v3_crnn/crnn_best.pt \
        --split appen_train \
        --lm-path char_lm_4gram.json --lm-alpha $alpha --beam-width 20 \
        2>&1 | tee alpha_$alpha.log
done
grep "^CER" alpha_*.log
```

Pick the alpha with lowest CER on **appen_train** (NOT appen_test — that's
your held-out evaluation set). Then run that alpha once on appen_test for
the real number.

## Beam width

More beams = more candidates considered, usually better but slower.

| beam_width | Speed (113 samples) | Typical gain vs greedy |
|---|---|---|
| 5  | ~15 sec  | small |
| 10 | ~30 sec  | moderate |
| **20** | **~1 min** | **full** |
| 50 | ~3 min   | marginal |
| 100 | ~8 min  | no measurable |

Beam 20 is the sweet spot for 180-char Burmese vocab.

## What the LM can and can't fix

**Can fix**:
- Visually ambiguous character substitutions in words the LM has seen
  (`မှန်လုံ` → `မုန်လုံ` corrected because `မှန်လုံ` appears in training)
- Minor insertions/deletions in label-value patterns (`ဖုန်း : ...`)
- Burmese-digit sequences the LM has pattern-learned (`၁၉၉၅`)

**Can't fix**:
- Wholly-novel words not in any training label
- Phone number digit errors (the LM has no useful char-order prior for
  random digit sequences)
- Characters the CRNN confidently got wrong (LM only reshuffles the
  CTC candidate distribution — doesn't invent new ones)

## Why no training needed

The LM is a lookup table of `P(next_char | last-3-chars)` built from
~10K-50K training label lines. No gradient descent, no checkpoints, no
hyperparameter selection beyond `alpha`. Build time: ~30 sec.

Contrast with what we tried in v3 VG-LC:
- VG-LC: 32M params, 10 hr training, 59% CER (hallucinated)
- LM fusion: ~1 MB table, 30 sec "training", expected 15-18% CER

## Mechanism (two-liner)

```
For each candidate sequence at each timestep t:
    combined_score(seq) = log P_CTC(seq | image)[t] + alpha * log P_LM(next_char | last_n-1_chars_of_seq)
```

That's it. No hallucination because we only reweight candidates the CRNN
already proposed — we can never generate characters not in the CTC
distribution at that timestep.

## What to send after evaluation

```
1. char_lm_4gram.json              (so result is reproducible)
2. CER for greedy decode           (baseline, same checkpoint)
3. CER for CTC+LM decode           (with alpha tuned on appen_train)
4. The (alpha, beam) you used
5. First 10 predictions showing where LM helped vs hurt
```
