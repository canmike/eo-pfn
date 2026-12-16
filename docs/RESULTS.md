# Results: frozen TerraMind + PFN on the S2 land-cover data

Runs of 2026-12-08 (experiments 1–4), 2026-12-09 (experiments 5–8), 2026-12-09 to 11 (experiment 9a), 2026-12-11
(experiment 10) and 2026-12-15 to 16 (9a ablations, experiment 11) on terrabyte (1 × A100 80 GB per job).
Written by a Claude agent (Claude Code). Design and protocols: [EXPERIMENTS.md](EXPERIMENTS.md).

All numbers are pixel mIoU over the 9 Dynamic World classes at the native 128 × 128, with "cloud / no data" pixels
ignored. Unless stated otherwise they are on the **val** split (45 scenes, 7,759 patches, never used for training).
The **test** split (CalVal, 8 scenes; land cover very different from train) is reported once, at the end.

## Summary

| Question | Answer |
|---|---|
| **Exp 1** – how good is TerraMind-base + a decoder? | Frozen encoder + UNet: **0.760** val, 0.596 test. Fine-tuned: **0.776** val, 0.600 test. A linear probe on the frozen tokens reaches 0.662 val. |
| **Exp 3** – does the PFN on frozen TerraMind features learn, and does it use its context? | **Yes, clearly.** With 4 labelled patches of the target's scene it reaches 0.699 (16 patches: 0.721), against 0.56 (k = 4) and 0.62–0.63 (k = 16) for kNN and logistic regression on the same support. With a global support of 16 train patches it reaches 0.713 (kNN 0.350), above a linear probe trained on all 66k train patches (0.662) and 0.05 below exp 1a. Swapping the support labels collapses it (0.726 → 0.131), and it improves with more support. |
| **Exp 4** – does it still work when the feature dims are shuffled per episode (proxy for an unseen encoder)? | **Not well.** The same architecture trained with shuffled features reaches only 0.447 (k = 4) / 0.461 (k = 16), and 0.144 with a global support. That is above the majority class in-scene, but **below kNN and logistic regression on the same features**, which need no training. It did become invariant to permutations (0.451–0.462), but not to rotations (0.34–0.36). |
| **Exp 5** – does a random rotation per episode, instead of a permutation, help? | **No.** 0.417 (k = 4) / 0.441 (k = 16) / 0.100 global, slightly below exp 4. It is still not basis-free: it scores *higher* on rotated features (0.48–0.49) than on TerraMind's own basis (0.44). |
| **Exp 6** – a pixel PFN that sees only cosine similarities and labels (encoder-agnostic by construction)? | **Exactly invariant, but only a small gain.** Identity, permutations and rotations give the same mIoU to 3 decimals. It beats the matched cosine kNN by +0.01 in P1 (k = 4: 0.570 vs 0.562; k = 16: 0.631 vs 0.620) and +0.014 in P2, and ties logistic regression at k = 16. Trained with TerraMind-base **held out** (on tiny/small/large), it scores the same on base (0.572). It is still 0.13 below the encoder-specific PFNs. |
| **Exp 7** – anchor PFN: an axial transformer over pixels × 32 support anchors, also similarity-only? | **No better than exp 6.** Exactly invariant, and it reads its labels (label shuffle: 0.610 → 0.294). Best at k = 1 (0.401 val), level at k = 4 (0.568), behind at k = 16 (0.610 vs 0.620 centred kNN and 0.631 exp 6) and in P2 (0.373 vs 0.387 and 0.401). It does not gain from more support pixels. Trained with base held out (7b), it is 0.003–0.036 lower. |
| **Exp 8** – the frozen, pretrained TabPFN-3.5 (Prior Labs) as an in-context classifier on TerraMind pixels? | **The best encoder-agnostic model once the support has ≥ 4 patches, without any training on our data.** Val (every method at query stride 4): 0.591 (k = 4), 0.664 (k = 16), 0.408 (P2), against 0.568 / 0.627 / 0.399 for the best trained encoder-agnostic model (exp 6). Behind at k = 1 (0.378 vs 0.399). Almost invariant to permutations and rotations (0.653–0.656 vs 0.654), and it reads its labels (label shuffle: 0.312). Still 0.10 (k = 4), 0.05 (k = 16) and 0.28 (P2) below our TerraMind-trained tabular PFN, and 50–300× slower than our PFNs. |
| **Exp 9a** – our own TabPFN-style column-set PFN on PCA-canonicalised tokens, trained on TerraMind tiny/small/large: does it beat the frozen TabPFN-3.5 on the held-out base? | **No; it does not transfer to the held-out encoder.** It is exactly invariant and reads its labels. On its training encoders it beats the centred kNN and exp 6b at k ≤ 4 (tiny/small/large k = 4: 0.571–0.583, against 0.554–0.564 for the centred kNN), but not at k = 16 or in P2. On base it reaches only 0.535 (k = 4), 0.530 (k = 16) and 0.314 (P2): below the centred kNN (0.562 / 0.620 / 0.387) and 0.05–0.13 below TabPFN-3.5. Even on its training encoders it gains little beyond 8 support patches, the most it saw in training (a cap of 1,536 tokens). Undoing the train/eval differences in support size and PCA fit does not help on base. |
| **Exp 10** – do the encoder-agnostic models hold on a really different encoder (AlphaEarth: 64-d, annual, multi-sensor), zero-shot? | **Only the frozen TabPFN-3.5 keeps its lead.** On the 17 val scenes with AlphaEarth, with identical tasks for both encoders, it is the best encoder-agnostic model on AlphaEarth at every k (0.343 / 0.532 / 0.604 at k = 1 / 4 / 16), 0.02–0.04 above the centred kNN. But logistic regression comes within 0.02 of it, and is best with a global support (0.334 vs 0.317). Our trained encoder-agnostic PFNs (exps 6, 7, 9a) fall to the level of kNN or below, and below logistic regression everywhere. In-scene, AlphaEarth scores higher than TerraMind-base for nearly every method (most at k ≤ 4); with a global support most score lower. The TerraMind-specific PFNs stay far ahead (0.660 at k = 16, 0.659 global, on the same tasks). |
| **9a ablations** – why does 9a not transfer to the held-out base? | **Mostly the eigenvalue spectrum in its column descriptors.** Without it, 9a gains +0.03 / +0.06 / +0.07 on base (k = 4 / 16 / P2) and is level with the centred kNN at k ≤ 4, but still 0.03 behind at k = 16 and below 6b and TabPFN-3.5. Training with all of k = 16's support does not help. Trained on base itself, the column-set PFN beats the centred kNN in every val column (P2: 0.433). |
| **Exp 11** – can the frozen TabPFN-3.5 be made cheap? | **Yes, and it gets slightly better.** It classifies the 14 × 14 token grid on a 64-dim PCA of the support, and the probabilities are upsampled: 2 s per P1 task instead of 32 s, 4.4 min per P2 seed instead of 3.3 h. Val 0.384 / 0.604 / 0.666 / 0.427 (k = 1 / 4 / 16 / P2), +0.002 to +0.019 over exp 8; on test level with it or above. It is now invariant to permutations and rotations up to rounding (± 0.0003). |

**Conclusion for the proxy:**
- **The PFN approach works with a fixed encoder.** Exp 3 and the tabular PFN learn, use their context, and beat every
  same-support baseline: 0.70 vs 0.56 at k = 4, and 0.70–0.71 vs 0.35–0.39 with a global support.
- **That lead is knowledge of TerraMind's feature space.** Under a feature permutation, exp 3 falls from 0.73 to about
  0.30. Training with permuted (exp 4) or rotated (exp 5) features does not recover it: both end below kNN.
- **Basis-free by construction works, but adds little.** The similarity-only PFNs (exps 6 and 7) are exactly
  invariant and work unchanged on held-out encoder sizes, but they gain at most about 0.01 over a centred kNN. The
  larger anchor PFN (exp 7) is no better than the 3.5k-parameter similarity PFN (exp 6).
- **A generic tabular foundation model does better.** The frozen TabPFN-3.5 (exp 8), never trained on EO data, beats
  every encoder-agnostic model we trained once the support has 4 or more patches: +0.02 to +0.04 on val P1 and +0.04
  on test at k = 16. It ties exp 6 with a global support and is behind at k = 1.
- **And it is now cheap (exp 11).** Classifying the 14 × 14 token grid on a 64-dim PCA of the support makes it 16 ×
  (P1) to 45 × (P2) faster, about 2 s per task, invariant up to rounding, and slightly better than exp 8: on val +0.034 to
  +0.046 over exp 6 and the centred kNN at k ≥ 4, and +0.026 / +0.040 over them in P2.
- **Our own model of that family does not transfer yet.** The column-set PFN (exp 9a) sees the canonicalised feature
  values, not just similarities.
  - On the TerraMind sizes it was trained on, it beats the centred kNN and exp 6 at k ≤ 4, but not with more
    support.
  - On the held-out size (base) it falls 0.04–0.07 and ends below the centred kNN.
  - It gains little beyond 8 support patches, the most it saw in training.
  - Ablations: most of the drop on base comes from the eigenvalue spectrum in its column descriptors. Without it,
    it is level with the centred kNN at k ≤ 4 on base, but still 0.03 behind at k = 16. Trained on base itself, it
    beats the centred kNN in every column, so the architecture works in-distribution but transfers worse than
    exp 6.
- **Outside the TerraMind family (AlphaEarth, exp 10), only TabPFN-3.5 keeps its lead.** It stays the best
  encoder-agnostic model in-scene, 0.02–0.04 above the centred kNN. But logistic regression comes within 0.02 of it
  and is best with a global support. Our trained models (exps 6, 7, 9a) fall to the level of kNN or below.
- **The gap remains.** The best encoder-agnostic model is still 0.05–0.13 below the encoder-specific PFNs in P1
  (largest at k = 1) and about 0.3 below in P2.
- **So:** with a frozen TabPFN, an encoder-agnostic in-context segmenter works today at about kNN + 0.04–0.05 (k ≥ 4)
  on TerraMind, at about 2 s per task (exp 11), and kNN + 0.02–0.04 on AlphaEarth. On AlphaEarth, though, a
  logistic regression on the same support is almost as good. Closing the remaining gap without retraining per
  encoder is the open problem; see [Next steps](#next-steps).

![PFN validation during training](figures/pfn_training.png)

*In-training validation: P1 with k = 4, seed 0, 4 targets per val scene. The dashed lines are the baselines on
exactly these tasks.*

## All experiments in one table

Rows are grouped by what each model needs. In each column, **bold** marks the best in-context model, and † marks
the best model that can be used on an unseen encoder without retraining (the last two groups). Val P1 uses 225 tasks
per k (5 seeds) and val P2 3 seeds over all 7,759 val patches. Test is CalVal, 8 scenes.

The *tabular PFN* (exp 2) is **not** the pretrained, frozen TabPFN of Prior Labs. It is our own PFN in the TabPFN-v1
style (one transformer over pixel rows, 38.5 M parameters), trained from scratch for 50k steps on in-context episodes
of TerraMind-base features from the train split. That training is why it is so strong, and also why it is
TerraMind-specific: a feature permutation drops it from 0.719 to about 0.40 (second table). The pretrained TabPFN
of Prior Labs is exp 8.

| model | exp | val P1 k=1 | val P1 k=4 | val P1 k=16 | val P2 | test P1 k=1 | test P1 k=4 | test P1 k=16 | test P2 |
|---|---|---|---|---|---|---|---|---|---|
| ***Supervised, all train labels*** | | | | | | | | | |
| TerraMind-base fine-tuned + UNet | 1b | – | – | – | 0.776 \* | – | – | – | 0.600 \* |
| frozen TerraMind-base + UNet | 1a | – | – | – | 0.760 \* | – | – | – | 0.596 \* |
| linear probe on frozen tokens | – | 0.654 | 0.660 | 0.662 | 0.662 | 0.525 | 0.523 | 0.508 | 0.520 |
| ***In-context, trained on TerraMind-base features (breaks on another encoder)*** | | | | | | | | | |
| decoder PFN | 3 | **0.528** | 0.699 | **0.721** | **0.713** | **0.399** | 0.570 | 0.570 | **0.566** |
| tabular PFN (our own, trained from scratch; see above) | 2 | 0.524 | **0.702** | 0.719 | 0.697 | 0.394 | **0.573** | **0.583** | 0.555 |
| decoder PFN, permuted features | 4 | 0.335 | 0.447 | 0.461 | 0.144 | 0.192 | 0.312 | 0.312 | 0.079 |
| decoder PFN, rotated features | 5 | 0.305 | 0.417 | 0.441 | 0.100 | 0.193 | 0.278 | 0.309 | 0.079 |
| ***In-context, encoder-agnostic, trained*** | | | | | | | | | |
| similarity PFN, trained on base | 6a | 0.394 | 0.570 | 0.631 | 0.401 | 0.241 | 0.417 | 0.502 | 0.354 † |
| similarity PFN, base held out | 6b | 0.395 | 0.572 | 0.632 | 0.404 | 0.240 | 0.415 | 0.502 | 0.353 |
| anchor PFN, trained on base | 7a | 0.401 | 0.568 | 0.610 | 0.373 | 0.242 | 0.415 | 0.465 | 0.306 |
| anchor PFN, base held out | 7b | 0.390 | 0.565 | 0.605 | 0.337 | 0.231 | 0.396 | 0.462 | 0.283 |
| column-set PFN, base held out | 9a | 0.396 | 0.535 | 0.530 | 0.314 | 0.238 | 0.369 | 0.354 | 0.253 |
| column-set PFN without the eigenvalue spectrum, base held out | 9a *rank* | 0.403 | 0.566 | 0.590 | 0.381 | 0.241 | 0.413 | 0.447 | 0.331 |
| column-set PFN, trained on base | 9a *base* | 0.413 † | 0.590 | 0.624 | 0.433 † | 0.257 † | 0.466 † | 0.494 | 0.349 |
| frozen TabPFN-3.5 (pretrained on synthetic tables only) ‡ | 8 | 0.378 | 0.591 | 0.664 | 0.408 | 0.222 | 0.422 | 0.543 † | 0.345 |
| same, token-grid queries on a 64-dim support PCA | 11 | 0.384 | 0.604 † | 0.666 † | 0.427 | 0.232 | 0.449 | 0.542 | 0.352 |
| ***In-context, no training*** | | | | | | | | | |
| centred kNN (support mean removed) | 6 | 0.396 | 0.562 | 0.620 | 0.387 | 0.240 | 0.412 | 0.494 | 0.346 |
| kNN (k = 10, cosine) | – | 0.374 | 0.556 | 0.620 | 0.350 | 0.224 | 0.391 | 0.489 | 0.339 |
| logistic regression on the support | – | 0.370 | 0.558 | 0.631 | 0.345 | 0.216 | 0.385 | 0.506 | 0.296 |
| majority class of the support | – | 0.307 | 0.337 | 0.342 | 0.010 | 0.170 | 0.184 | 0.206 | 0.011 |

\* Whole split, comparable with the P2 column (whose targets are also the whole split), not with P1.
‡ Query stride 4: one prediction per 4 × 4 pixel block (see [Experiment 8](#experiment-8-frozen-pretrained-tabpfn-35)).
On the same tasks, this stride lowers the other methods by 0.000–0.004 (the tabular PFN by up to 0.008), so the
TabPFN-3.5 row is slightly pessimistic against the full-resolution rows. Exp 11 predicts at full resolution (from
the token grid) and needs no such note.
The rows trained on base (6a, 7a, 9a *base*) are evaluated on the encoder they were trained on, so their † marks
overstate what they would do on an unseen encoder; among the rows that have not seen base, the best are exp 11 (val
k = 4, 16, P2; test k = 4), exp 8 (test k = 16), 9a *rank* (val and test k = 1) and 6b (test P2).

Robustness, size and training data (val, P1 k = 16, 3 seeds, 8 targets per scene):

| model | exp | parameters | trained on | identity | permutations (5) | rotations (2) | label shuffle |
|---|---|---|---|---|---|---|---|
| decoder PFN | 3 | 15.7 M | base | 0.726 | 0.290 – 0.332 | 0.261 – 0.287 | 0.131 |
| tabular PFN | 2 | 38.5 M | base | 0.719 | 0.393 – 0.407 | 0.396 – 0.406 | 0.321 |
| decoder PFN, permuted features | 4 | 15.7 M | base, permuted | 0.458 | 0.451 – 0.462 | 0.343 – 0.362 | 0.328 |
| decoder PFN, rotated features | 5 | 15.7 M | base, rotated | 0.440 | 0.422 – 0.437 | 0.478 – 0.493 | 0.319 |
| similarity PFN | 6a | 3,457 | base | 0.629 | 0.629 (exact) | 0.629 (exact) | 0.294 |
| similarity PFN | 6b | 3,457 | tiny, small, large | 0.629 | 0.629 (exact) | 0.629 (exact) | 0.298 |
| anchor PFN | 7a | 13.6 M | base | 0.610 | 0.610 (exact) | 0.610 (exact) | 0.294 |
| anchor PFN | 7b | 13.6 M | tiny, small, large | 0.602 | 0.602 (exact) | 0.602 (exact) | 0.297 |
| column-set PFN | 9a | 3.69 M | tiny, small, large | 0.534 | 0.534 (exact) | 0.534 (exact) | 0.295 |
| column-set PFN, no eigenvalue spectrum | 9a *rank* | 3.69 M | tiny, small, large | 0.586 | 0.586 (exact) | 0.586 (exact) | 0.295 |
| column-set PFN | 9a *base* | 3.69 M | base | 0.619 | 0.619 (exact) | 0.619 (exact) | 0.318 |
| frozen TabPFN-3.5 | 8 | 219 M | synthetic tables | 0.654 | 0.653 – 0.656 | 0.655 – 0.656 | 0.312 |
| frozen TabPFN-3.5, g14_pca64 | 11 | 219 M | synthetic tables | 0.655 | 0.655 (± 0.0001) | 0.655 (± 0.0001) | 0.312 |
| frozen TabPFN-3.5 ‡ | 8 | 219 M | synthetic tables | 0.654 | 0.653 – 0.656 | 0.655 – 0.656 | 0.312 |
| centred kNN | 6 | 0 | – | 0.619 | invariant | invariant | 0.290 |
| kNN | – | 0 | – | 0.618 | invariant | invariant | 0.294 |
| logistic regression | – | 0 | – | 0.626 | invariant | not invariant | 0.278 |
| majority class | – | 0 | – | 0.340 | – | – | – |

**What the two tables show:**
- **Best overall:** the TerraMind-specific in-context PFNs (exps 2 and 3).
  - With 4 support patches they reach 0.70 on val.
  - With a 16-patch global support they reach 0.70–0.71, which is 0.05 below the supervised frozen UNet and above
    the all-labels linear probe.
  - Any change of basis cuts them to 0.26–0.41.
- **Augmentation is not enough:** training those architectures on permuted or rotated features (exps 4 and 5) costs
  0.19–0.61, and they still lose to plain kNN in every column.
- **Trained encoder-agnostic models:**
  - The basis-free models (exps 6 and 7) are exactly invariant.
  - On a held-out encoder, exp 6 keeps its score and exp 7 loses 0.003–0.036.
  - But on val P1 they are at most 0.012 above the centred kNN, and only 0.001 above logistic regression at k = 16.
  - On test at k = 16, logistic regression beats both.
  - The column-set PFN (exp 9a) is exactly invariant too, but on held-out base it is below the centred kNN at every
    k ≥ 4 and in P2. It ties the centred kNN only at k = 1.
- **Frozen TabPFN-3.5 (exp 8):**
  - It is the best encoder-agnostic model with 4 or 16 support patches, on val and test, even at query stride 4.
  - It is the only one clearly above logistic regression at k = 16 (val 0.664 vs 0.631, test 0.543 vs 0.506).
  - It ties exp 6 in P2 and is 0.01–0.02 behind exps 6 and 7 at k = 1.
  - Permutations and rotations change it by at most 0.002 on val.
- **The gap:** the best encoder-agnostic model is about 0.11 below the encoder-specific PFNs at k = 4 (0.591 vs
  0.702), 0.06 at k = 16, and 0.30 in P2.

## Status of the runs

Every job finished without errors, except three of 2026-12-11 (15970787–89). Those failed at CUDA initialisation
on one node (hpdar04c06s05) and were run again on other nodes.

| Job | Run | Time | Notes |
|---|---|---|---|
| pack | `packed/` | 4 min | 66,234 / 7,759 / 1,459 patches (patches without any valid label dropped) |
| exp 1a | `runs/seg_frozen` | 1.3 h | 30 epochs, best epoch by val mIoU |
| exp 1b | `runs/seg_finetune` | 2.0 h | 30 epochs |
| feature cache | `features/terramind_v1_base` | 5.5 min | last layer, 14 × 14 × 768 per patch, fp16, 23 GB |
| linear probe | `runs/linear_probe` | 1.5 min | 5 epochs |
| exp 3 | `runs/pfn_decoder` | 1.7 h | 40k steps; best checkpoint at step 24k |
| exp 4 | `runs/pfn_decoder_shuffle` | 2.0 h | 40k steps; best at step 22k |
| tabular PFN | `runs/pfn_tabular` | 4.0 h | 50k steps; best at step 32.5k |
| evaluation | `runs/report/results_{val,test}.{md,json}` | 48 + 10 min | 5 seeds (P2: 3) |
| exp 5 | `runs/pfn_decoder_rotate` | 2.2 h | 40k steps; best at step 22k |
| exp 5 evaluation | `runs/report_exp5/` | 49 + 11 min | decoder PFNs of exps 3–5 |
| feature caches | `features/terramind_v1_{tiny,small,large}` | 4–6 min each | 192-, 384- and 1024-d, same patches and grid |
| exp 6a | `runs/pfn_similarity` | 50 min | trained on base; 20k steps, best at step 3k |
| exp 6b | `runs/pfn_similarity_multi` | 54 min | trained on tiny/small/large (base held out); best at step 8k |
| exp 6 evaluation | `runs/report_exp6/`, `runs/report_exp6_{tiny,small,large}/` | 2.0 h + 23 min; 1.4–1.9 h | val and test on base; val on each other encoder |
| exp 7a / 7b | `runs/pfn_anchor`, `runs/pfn_anchor_multi` | 4.0 h / 5.2 h | 40k steps; best at step 40k / 34k |
| exp 7 evaluation | `runs/report_exp7a/`, `runs/report_exp7b/` | 7.0 h + 1.3 h each | val and test on base |
| exp 8 evaluation | `runs/report_exp8_*` → `runs/report_exp8/` | 1.7–4.6 h per job, 30 GPU-h in total | frozen TabPFN-3.5; 9 val jobs (merged) + 1 test job, query stride 4 |
| exp 9a | `runs/pfn_colset_multi` | 15.0 h | trained on tiny/small/large (base held out); 40k steps, best at step 20k |
| exp 9a evaluation | `runs/report_exp9a/`, `runs/report_exp9a_test/` | 1.5 h + 18 min | val and test on base, full resolution |
| exp 9a on its training encoders | `runs/report_exp9a_{tiny,small,large}/` (P1 and `_p2` jobs, merged) | 15–20 + 12–19 min | val, P1 k = 1/4/8/16 and P2 |
| exp 9a diagnostic | `runs/report_exp9a_diag/` (script, JSON, log) | 32 min | val on base: PCA on groups of 4 targets, support cap 1,536 |
| exp 10 subset | `packed_aef/`, `features_aef/{alphaearth,terramind_v1_base}/` | 18 min (CPU) | patches of the scenes with AEF: train 27,149 (154 scenes), val 3,106 (17), test 378 (2); a check job on one test scene first (AEF vectors of unit length, labels and TerraMind rows equal to the originals) |
| exp 10 evaluation | `runs/report_aef_ae_*` → `runs/report_aef_ae/`, `runs/report_aef_tm_*` → `runs/report_aef_tm/` | 29–45 min per AEF job, 40 min–1.4 h per TerraMind job; 9.2 GPU-h in total | val subset, query stride 4; 3 + 7 jobs (merged) |
| 9a ablations | `runs/pfn_colset_multi_rank`, `runs/pfn_colset_multi_cap`, `runs/pfn_colset` | 15.0 h / 21.0 h / 15.0 h | 40k steps; best at step 20k / 20k / 34k; *cap* first ran out of memory with 8 episodes at once (15970832) and was rerun with 2 × 4 |
| 9a ablations evaluation | `runs/report_exp9a_abl/` | 1.0 h + 12 min | val and test on base, with 9a itself |
| exp 11 evaluation | `runs/report_exp11_{s4_pca64,g14,g14_pca32,g14_pca64,g14_pca128}/` | 2.2 / 4.5 / 0.75 / 1.5 / 1.2 h | val P1 + P2, one job per variant, baselines included |
| exp 11 controls and test | `runs/report_exp11_g14_pca64_{ctrl,test}/` | 1.1 h + 30 min | g14_pca64: val sweep and controls; test, all sections |

Paths are relative to `<data_root>` = `/dss/dsstbyfs02/pn49cu/pn49cu-dss-0008/di24jef/eo-pfn-data`.

**Checks:**
- The input normalisation (raw DN with the +1000 offset, TerraMind's S2L2A statistics) is the right convention. Our
  band means are 1.02–1.43 × TerraMind's; with the offset removed they would be 0.5–0.75 ×. The excess in the visible
  and SWIR bands matches our land cover (25 % built, 12 % bare, 3 % snow).
- The final val evaluation reproduces an earlier independent evaluation of the decoder PFNs exactly.
- The linear probe's P2 score equals its own whole-split evaluation (0.662 val, 0.520 test).

## Experiment 1: TerraMind-base + UNet decoder (supervised)

| Model | val mIoU | val acc | test mIoU | test acc |
|---|---|---|---|---|
| 1a frozen TerraMind-base + UNet | 0.760 | 0.911 | 0.596 | 0.858 |
| 1b fine-tuned TerraMind-base + UNet | **0.776** | 0.916 | **0.600** | 0.861 |
| linear probe on the frozen last-layer tokens | 0.662 | 0.864 | 0.520 | 0.795 |

Per-class IoU on val:

| class | 1a frozen | 1b fine-tuned | linear probe |
|---|---|---|---|
| water | 0.962 | 0.964 | 0.928 |
| trees | 0.818 | 0.826 | 0.708 |
| grass | 0.555 | 0.564 | 0.365 |
| flooded_vegetation | 0.469 | 0.526 | 0.261 |
| crops | 0.754 | 0.766 | 0.658 |
| shrub_and_scrub | 0.685 | 0.697 | 0.580 |
| built | 0.917 | 0.923 | 0.875 |
| bare | 0.845 | 0.847 | 0.763 |
| snow_and_ice | 0.839 | 0.870 | 0.823 |

**Findings:**
- Fine-tuning the encoder adds little: +0.016 val, +0.004 test. The frozen features are nearly sufficient.
- The learned decoder adds +0.10 over a linear head on the same last-layer tokens. Part of that comes from
  multi-layer features and learned upsampling.
- The rare classes (grass, flooded vegetation) are the weakest everywhere.

## Experiments 3 and 4: in-context evaluation

Every method gets the same support patches:
- **P1** few-shot in-scene: k support patches of a val scene; targets are up to 16 other patches of that scene.
  225 tasks per k (45 scenes × 5 seeds).
- **P2** global: 16 train patches that together contain every class (one set per seed); targets are all val patches.

The pixel methods (tabular PFN, kNN, logistic regression, majority) use 4,096 pixels sampled from the support. The
linear probe ignores the support.

![P1 mIoU against the number of support patches](figures/p1_vs_k.png)

### Val

| method | P1 k=1 | P1 k=4 | P1 k=16 | P2 global |
|---|---|---|---|---|
| **decoder PFN (exp 3)** | **0.528 ± 0.018** | 0.699 ± 0.019 | **0.721 ± 0.008** | **0.713 ± 0.002** |
| decoder PFN, shuffled features (exp 4) | 0.335 ± 0.029 | 0.447 ± 0.009 | 0.461 ± 0.011 | 0.144 ± 0.026 |
| tabular PFN (reference, no shuffle) | 0.524 ± 0.023 | **0.702 ± 0.009** | 0.719 ± 0.005 | 0.697 ± 0.003 |
| kNN (k = 10, cosine) | 0.374 ± 0.022 | 0.556 ± 0.012 | 0.620 ± 0.009 | 0.350 ± 0.003 |
| logistic regression | 0.370 ± 0.019 | 0.558 ± 0.010 | 0.631 ± 0.005 | 0.345 ± 0.021 |
| majority class of the support | 0.307 ± 0.026 | 0.337 ± 0.020 | 0.342 ± 0.009 | 0.010 ± 0.005 |
| *linear probe, all train labels* | *0.654* | *0.660* | *0.662* | *0.662* |
| *exp 1a frozen + UNet, all train labels (whole split)* | | | | *0.760* |

Mean ± std over seeds. P2 targets are the whole val split, so the P2 column is directly comparable with exp 1. In P2
the majority baseline is meaningless (≈ 0), because the support is chosen to cover all classes.

### Test (CalVal, 8 scenes; P1: 40 tasks per k)

| method | P1 k=1 | P1 k=4 | P1 k=16 | P2 global |
|---|---|---|---|---|
| decoder PFN (exp 3) | 0.399 ± 0.068 | 0.570 ± 0.010 | 0.570 ± 0.021 | **0.566 ± 0.003** |
| decoder PFN, shuffled features (exp 4) | 0.192 ± 0.059 | 0.312 ± 0.021 | 0.312 ± 0.019 | 0.079 ± 0.013 |
| tabular PFN (reference) | 0.394 ± 0.072 | **0.573 ± 0.011** | **0.583 ± 0.021** | 0.555 ± 0.003 |
| kNN | 0.224 ± 0.046 | 0.391 ± 0.030 | 0.489 ± 0.020 | 0.339 ± 0.028 |
| logistic regression | 0.216 ± 0.044 | 0.385 ± 0.037 | 0.506 ± 0.019 | 0.296 ± 0.033 |
| majority class | 0.170 ± 0.048 | 0.184 ± 0.042 | 0.206 ± 0.024 | 0.011 ± 0.008 |
| *linear probe, all train labels* | *0.525* | *0.523* | *0.508* | *0.520* |
| *exp 1a / 1b, all train labels (whole split)* | | | | *0.596 / 0.600* |

The ordering is the same as on val. On this out-of-distribution split the in-context PFNs come within 0.03 of the
supervised UNet decoders. The k = 1 standard deviations are large because there are only 8 scenes.

### Controls (val, P1 k = 16, 3 seeds, 8 targets per scene)

| method | identity | label shuffle | permutation (5 draws) | rotation (2 draws) |
|---|---|---|---|---|
| decoder PFN (exp 3) | 0.726 | **0.131** | **0.290 – 0.332** | 0.261 – 0.287 |
| decoder PFN, shuffled (exp 4) | 0.458 | 0.328 | **0.451 – 0.462** | 0.343 – 0.362 |
| tabular PFN | 0.719 | 0.321 | 0.393 – 0.407 | 0.396 – 0.406 |
| kNN | 0.618 * | 0.294 | (invariant by design) | (invariant by design) |
| logistic regression | 0.626 * | 0.278 | (invariant by design) | – |
| majority class | 0.340 * | – | – | – |

\* Same tasks, from the context-size sweep (N_c = 4,096).

**Label shuffle** permutes the label maps among the task's own support patches. That keeps the scene's class
statistics and breaks the image–label correspondence.
- *Exp 3* falls far below the majority level (0.726 → 0.131). It depends entirely on correct support labels, so its
  context is not ignored. It falls below the majority level because misaligned labels give it confidently wrong
  prototypes.
- *Exp 4* falls to about the majority level (0.458 → 0.328). It uses its context, but extracts little from it.

**Feature permutation and rotation** are applied to support and targets alike at evaluation time.
- *Exp 3* collapses (0.73 → 0.26–0.33). It uses TerraMind's fixed feature meaning, which is what exp 4 removes, so
  exp 4 is a meaningful test.
- *Exp 4* is invariant to permutations, which is what it was trained for. It is not invariant to rotations, so it
  has learned per-dimension statistics rather than a basis-free comparison.
- *The tabular PFN* also collapses under a permutation, but keeps more (0.40, above the 0.34 majority level), like a
  partial kNN.

**Context size:** the decoder PFN goes from 0.528 (k = 1) to 0.699 (k = 4) to 0.721 (k = 16). For the pixel methods,
going from 256 to 4,096 support pixels at k = 16 gives tabular PFN 0.703 → 0.719, kNN 0.585 → 0.618, logistic
regression 0.611 → 0.626. The baselines are not limited by the number of sampled pixels.

### Per-class IoU, P2 global (val)

| class | decoder PFN | decoder PFN shuffled | tabular PFN | kNN | logreg | linear probe |
|---|---|---|---|---|---|---|
| water | 0.952 | 0.492 | 0.943 | 0.832 | 0.713 | 0.928 |
| trees | 0.783 | 0.164 | 0.749 | 0.382 | 0.378 | 0.708 |
| grass | 0.475 | 0.024 | 0.455 | 0.093 | 0.105 | 0.365 |
| flooded_vegetation | 0.391 | 0.000 | 0.368 | 0.079 | 0.084 | 0.261 |
| crops | 0.708 | 0.075 | 0.695 | 0.236 | 0.345 | 0.658 |
| shrub_and_scrub | 0.637 | 0.018 | 0.615 | 0.276 | 0.225 | 0.580 |
| built | 0.900 | 0.436 | 0.888 | 0.619 | 0.692 | 0.875 |
| bare | 0.813 | 0.171 | 0.810 | 0.428 | 0.357 | 0.763 |
| snow_and_ice | 0.762 | 0.007 | 0.747 | 0.240 | 0.220 | 0.823 |

With a 16-patch global support the decoder PFN beats the all-labels linear probe on 8 of 9 classes. The
shuffled-feature PFN only finds water and built-up areas.

## Reading the results

1. **The decoder PFN learns from its context (exp 3).** The class slots are re-randomised every episode, so it cannot
   memorise classes. It still beats parameter-free in-context baselines on the same support by 0.09–0.36 mIoU,
   collapses when the support labels are scrambled, and improves with more support.
2. **A large part of that gain comes from TerraMind-specific knowledge in the weights.** Meta-training on the train
   split teaches the network what TerraMind features of water, crops and so on look like; the context then only has
   to name the slots. This is why it beats an all-labels linear probe with 16 patches. It is also why a feature
   permutation destroys it.
3. **Under the encoder-agnostic proxy (exp 4), this architecture fails.**
   - In P1 it lands between the majority class and kNN; in P2 it is worse than kNN by 0.21.
   - kNN and logistic regression on standardised features are permutation-invariant by construction and need no
     training, so they are the bar an encoder-agnostic PFN must clear. Exp 4 does not clear it.
   - Its validation curve rose from 0.35 to 0.44 over 40k steps and was flat over the last 20k. Longer training is
     unlikely to close a 0.15–0.25 gap; this was not tested.
4. **The tabular PFN matches the decoder PFN** in P1 (within 0.01) and is slightly lower in P2 (0.697 vs 0.713). For
   these features, a learned spatial decoder adds little over independent pixel rows of bilinearly upsampled
   embeddings, once both are trained in context.

## Experiment 5: decoder PFN trained with random rotations

This is exp 4 with one change: each episode applies a random orthogonal (Haar) rotation to the support and target
features, instead of a permutation of the dimensions. Everything else is the same, including 40k steps.

| method | P1 k=1 | P1 k=4 | P1 k=16 | P2 global | test P1 k=16 | test P2 |
|---|---|---|---|---|---|---|
| decoder PFN (exp 3) | 0.528 | 0.699 | 0.721 | 0.713 | 0.570 | 0.566 |
| decoder PFN, permuted features (exp 4) | 0.335 | 0.447 | 0.461 | 0.144 | 0.312 | 0.079 |
| **decoder PFN, rotated features (exp 5)** | 0.305 | 0.417 | 0.441 | 0.100 | 0.309 | 0.079 |
| kNN | 0.374 | 0.556 | 0.620 | 0.350 | 0.489 | 0.339 |
| logistic regression | 0.370 | 0.558 | 0.631 | 0.345 | 0.506 | 0.296 |

The rows are val unless marked test. The same evaluation re-run on exps 3 and 4 reproduces their earlier numbers
exactly.

Controls, val P1 k = 16, 3 seeds, 8 targets per scene:

| method | identity | label shuffle | permutation (5 draws) | rotation (2 draws) |
|---|---|---|---|---|
| exp 4 (trained with permutations) | 0.458 | 0.328 | 0.451 – 0.462 | 0.343 – 0.362 |
| exp 5 (trained with rotations) | 0.440 | 0.319 | 0.422 – 0.437 | **0.478 – 0.493** |

**Findings:**
- Rotations are a harder augmentation than permutations, and the model learns less from them. Its in-training
  validation peaked at 0.390, against 0.438 for exp 4.
- It is not rotation-invariant either. It does best on *rotated* features, worse on TerraMind's own basis, and worst
  on permuted features.
  - A random rotation mixes all 768 dimensions. The model has learned the statistics of such mixed features, and
    those differ from the statistics of the native basis.
  - The training rotations are never close to the identity, so the native basis lies outside the training
    distribution.
- So augmentation does not make the decoder PFN basis-free. It stays below kNN and logistic regression in every
  column.

## Experiment 6: similarity PFN

Experiment 6 is a pixel-level PFN that receives only cosine similarities and support labels, never the embedding
itself. It has 3,457 parameters; the design is in [EXPERIMENTS.md](EXPERIMENTS.md).
- **Preprocessing:** subtract the support mean from support and queries, then L2-normalise.
- **Support reliability:** for each support pixel, its similarity to same-class and to other-class support pixels
  outside its own patch (max and mean of the top 8).
- **Query–class matching:** the 16 strongest matches of each query pixel to each class, encoded by a small MLP, plus
  the strongest similarity to a competing class.
- **Output:** a correction to the smoothed 10-NN vote. The correction's last layer starts at zero, so the untrained
  model *is* the matched kNN, listed below as **centred kNN**.

Its two variants share the architecture:
- **6a** is trained on TerraMind-base.
- **6b** is trained on TerraMind tiny, small and large, with one encoder drawn per step, so **base is held out**.

### Val (TerraMind-base features)

| method | P1 k=1 | P1 k=4 | P1 k=16 | P2 global |
|---|---|---|---|---|
| similarity PFN 6a (trained on base) | 0.394 ± 0.019 | 0.570 ± 0.013 | 0.631 ± 0.007 | 0.401 ± 0.004 |
| **similarity PFN 6b (base held out)** | 0.395 ± 0.018 | **0.572 ± 0.013** | **0.632 ± 0.007** | **0.404 ± 0.008** |
| centred kNN (= untrained similarity PFN) | **0.396 ± 0.018** | 0.562 ± 0.013 | 0.620 ± 0.008 | 0.387 ± 0.004 |
| kNN (k = 10, cosine on the raw features) | 0.374 ± 0.022 | 0.556 ± 0.012 | 0.620 ± 0.009 | 0.350 ± 0.003 |
| logistic regression | 0.370 ± 0.019 | 0.558 ± 0.010 | 0.631 ± 0.005 | 0.345 ± 0.021 |
| majority class | 0.307 ± 0.026 | 0.337 ± 0.020 | 0.342 ± 0.009 | 0.010 ± 0.005 |
| *tabular PFN (encoder-specific, exp 2)* | *0.524* | *0.702* | *0.719* | *0.697* |
| *decoder PFN (encoder-specific, exp 3)* | *0.528* | *0.699* | *0.721* | *0.713* |

### Test (CalVal, TerraMind-base features)

| method | P1 k=1 | P1 k=4 | P1 k=16 | P2 global |
|---|---|---|---|---|
| similarity PFN 6a | 0.241 ± 0.043 | 0.417 ± 0.030 | 0.502 ± 0.019 | 0.354 ± 0.035 |
| similarity PFN 6b (base held out) | 0.240 ± 0.043 | 0.415 ± 0.028 | 0.502 ± 0.020 | 0.353 ± 0.036 |
| centred kNN | 0.240 ± 0.043 | 0.412 ± 0.028 | 0.494 ± 0.019 | 0.346 ± 0.037 |
| kNN | 0.224 ± 0.046 | 0.391 ± 0.030 | 0.489 ± 0.020 | 0.339 ± 0.028 |
| logistic regression | 0.216 ± 0.044 | 0.385 ± 0.037 | 0.506 ± 0.019 | 0.296 ± 0.033 |

### Every encoder (val)

The same evaluation on each TerraMind size: 6a has seen only base, and 6b has not seen base.

| encoder (dim) | method | P1 k=4 | P1 k=16 | P2 global |
|---|---|---|---|---|
| tiny (192) | 6a / 6b | 0.564 / 0.567 | 0.626 / 0.628 | 0.389 / 0.397 |
| | centred kNN / kNN / logreg | 0.555 / 0.560 / 0.559 | 0.615 / 0.622 / 0.639 | 0.374 / 0.353 / 0.404 |
| small (384) | 6a / 6b | 0.574 / 0.575 | 0.634 / 0.635 | 0.416 / 0.419 |
| | centred kNN / kNN / logreg | 0.564 / 0.559 / 0.562 | 0.623 / 0.623 / 0.638 | 0.404 / 0.351 / 0.348 |
| base (768) | 6a / 6b | 0.570 / 0.572 | 0.631 / 0.632 | 0.401 / 0.404 |
| | centred kNN / kNN / logreg | 0.562 / 0.556 / 0.558 | 0.620 / 0.620 / 0.631 | 0.387 / 0.350 / 0.345 |
| large (1024) | 6a / 6b | 0.564 / 0.565 | 0.625 / 0.625 | 0.376 / 0.379 |
| | centred kNN / kNN / logreg | 0.554 / 0.552 / 0.549 | 0.612 / 0.616 / 0.630 | 0.362 / 0.322 / 0.320 |

### Controls and context size (val, base, P1 k = 16, 3 seeds, 8 targets per scene)

| method | identity | label shuffle | permutation (5 draws) | rotation (2 draws) | N_c=256 | N_c=1024 | N_c=4096 |
|---|---|---|---|---|---|---|---|
| similarity PFN 6a | 0.629 | 0.294 | 0.629 (all five) | 0.629 (both) | 0.601 | 0.622 | 0.629 |
| similarity PFN 6b | 0.629 | 0.298 | 0.629 (all five) | 0.629 (both) | 0.601 | 0.621 | 0.629 |
| centred kNN | 0.619 * | 0.290 | – | – | 0.593 | 0.615 | 0.619 |
| kNN | 0.618 * | 0.294 | – | – | 0.585 | 0.608 | 0.618 |
| logistic regression | 0.626 * | 0.278 | – | – | 0.611 | 0.623 | 0.626 |

\* From the context-size sweep (N_c = 4,096), same tasks. The majority class reaches 0.340 on these tasks.

Per-class IoU in P2 (val, base):

| class | 6a | centred kNN | kNN | logreg | tabular PFN |
|---|---|---|---|---|---|
| water | 0.797 | 0.776 | 0.832 | 0.713 | 0.943 |
| trees | 0.468 | 0.459 | 0.382 | 0.378 | 0.749 |
| grass | 0.119 | 0.118 | 0.093 | 0.105 | 0.455 |
| flooded_vegetation | 0.085 | 0.081 | 0.079 | 0.084 | 0.368 |
| crops | 0.336 | 0.315 | 0.236 | 0.345 | 0.695 |
| shrub_and_scrub | 0.300 | 0.290 | 0.276 | 0.225 | 0.615 |
| built | 0.689 | 0.663 | 0.619 | 0.692 | 0.888 |
| bare | 0.464 | 0.445 | 0.428 | 0.357 | 0.810 |
| snow_and_ice | 0.356 | 0.344 | 0.240 | 0.220 | 0.747 |

**Findings:**
- **The model is encoder-agnostic, as designed.**
  - Permutations and rotations leave every prediction unchanged; the mIoU agrees to 3 decimals.
  - It runs on 192- to 1024-d features without any change.
  - 6b, which never saw base during training, matches 6a on base (0.572 vs 0.570 at k = 4). 6a, trained only on
    base, keeps the same gain on tiny, small and large.
- **It reads its context.** Scrambling the support labels drops it from 0.629 to 0.294, below the majority class.
  It also improves with more support pixels.
- **The learned part adds little.**
  - Over its own starting point, the centred kNN, it gains +0.008 (k = 4), +0.011 (k = 16) and +0.014 (P2), and
    nothing at k = 1. The gain is spread evenly over the classes.
  - Over plain kNN on the raw features the gain is larger in P2 (+0.05), but most of that comes from the centring
    alone: plain kNN 0.350, centred kNN 0.387.
  - It beats logistic regression at k ≤ 4 on every encoder, and in P2 on every encoder except tiny. At k = 16,
    logistic regression is level on base and 0.004–0.013 ahead on the other three.
  - Training saturates fast: the best checkpoint comes at step 3k (6a) and 8k (6b) of 20k.
- **The gap to the encoder-specific PFNs stays large:** 0.57 against 0.70 at k = 4, and 0.40 against 0.70–0.71 in
  P2. Cosine similarities of TerraMind features do not carry the class information that a model trained on the
  features themselves extracts. That holds at least through 16 matches per class and a 3.5k-parameter head.
- **Encoder size barely matters for in-context methods.**
  - In P1, tiny, small, base and large are within 0.01 of each other for every similarity-based method.
  - In P2 the spread is 0.04, and it does not follow encoder size: small is the best encoder and large the worst.

## Experiment 7: anchor PFN

Experiment 7 is a 13.6M-parameter axial transformer; the design is in
[EXPERIMENTS.md](EXPERIMENTS.md).
- **Rows** are pixels and **columns** are 32 support anchors, spread over the classes.
- **Input:** each cell is the cosine similarity between the pixel and the anchor, after the same centring and
  normalisation as in exp 6.
- **Blocks:** 12, each with attention across anchors within a row, attention across support pixels within a column,
  an FFN, and a class-token update.
- **Output:** query–class dot products with the class tokens.

7a is trained on base; 7b is trained on tiny/small/large with base held out. Both are similarity-only, like exp 6.

**In-training validation** (P1 k = 4, seed 0, 4 targets per scene):
- 7a: 0.565 on base.
- 7b: 0.566 averaged over tiny/small/large.
- For comparison, exp 6a reached 0.554 and the centred kNN 0.542 on the same tasks.
- Unlike exp 6, both runs kept improving for most of the 40k steps: 7a was best at the last step, 7b at step 34k.

**Final evaluation:**

| method | val P1 k=1 | val P1 k=4 | val P1 k=16 | val P2 | test P1 k=1 | test P1 k=4 | test P1 k=16 | test P2 |
|---|---|---|---|---|---|---|---|---|
| anchor PFN 7a (trained on base) | **0.401** | 0.568 | 0.610 | 0.373 ± 0.034 | **0.242** | 0.415 | 0.465 | 0.306 |
| anchor PFN 7b (base held out) | 0.390 | 0.565 | 0.605 | 0.337 ± 0.021 | 0.231 | 0.396 | 0.462 | 0.283 |
| similarity PFN 6a | 0.394 | **0.570** | **0.631** | **0.401 ± 0.004** | 0.241 | **0.417** | **0.502** | **0.354** |
| centred kNN | 0.396 | 0.562 | 0.620 | 0.387 ± 0.004 | 0.240 | 0.412 | 0.494 | 0.346 |

Controls and context-size sweep (P1, k = 16, 3 seeds, 8 targets per scene):

| split | model | identity | permutations | rotations | label shuffle | N_c = 256 | N_c = 1,024 | N_c = 4,096 |
|---|---|---|---|---|---|---|---|---|
| val | 7a | 0.610 | 0.610 (all five) | 0.610 (both) | 0.294 | 0.600 | 0.614 | 0.610 |
| val | 7b | 0.602 | 0.602 (all five) | 0.602 (both) | 0.297 | 0.592 | 0.603 | 0.602 |
| val | centred kNN | 0.619 | – | – | 0.290 | 0.593 | 0.615 | 0.619 |
| test | 7a | 0.442 | 0.442 (all five) | 0.442 (both) | 0.224 | 0.447 | 0.449 | 0.442 |
| test | 7b | 0.439 | 0.439 (all five) | 0.439 (both) | 0.203 | 0.438 | 0.440 | 0.439 |
| test | centred kNN | 0.478 | – | – | 0.195 | 0.422 | 0.454 | 0.478 |

- **Invariance:** both models are exactly invariant to permutations and rotations, and both read their labels.
- **Little benefit from more support:**
  - Neither model gains from more support pixels beyond 1,024: on val 7a goes 0.600 → 0.614 → 0.610, while the
    centred kNN goes 0.593 → 0.615 → 0.619. On test the anchor PFNs are flat (0.447 → 0.442) and the centred kNN
    gains 0.056.
  - On val, 7a is the best method at k = 1. It is level at k = 4 and falls behind at k = 16: 0.610, against 0.620
    for the centred kNN and 0.631 for exp 6.
- **Global support (P2) is its weak point.**
  - 7a reaches 0.373 ± 0.034, below the centred kNN (0.387 ± 0.004) and exp 6 (0.401), and it varies a lot with
    the support draw: 0.326 / 0.406 / 0.387 over the three seeds, against 0.382–0.392 for the centred kNN.
  - Per class, it is ahead of the centred kNN on water (+0.03), trees (+0.04) and flooded vegetation (+0.04), and
    behind on snow and ice (−0.11), built (−0.06), crops and grass (−0.03 each).
- **Held-out base:** 7b is 0.003–0.02 below 7a in P1 and 0.036 below in P2 (0.337), mostly on water (0.68 vs
  0.81) and bare (0.38 vs 0.45). Exp 6b, by contrast, matched 6a.
- **Verdict:** with attention over pixels and anchors and about 4,000× the parameters, the anchor PFN does not beat
  the 3.5k-parameter similarity head of exp 6. Its only win over exp 6 is k = 1, by 0.007.

## Experiment 8: frozen, pretrained TabPFN-3.5

TabPFN-3.5 (Prior Labs, the default checkpoint of `tabpfn` 10.3.0, 219 M parameters) is used off the shelf, as an
in-context classifier on the same 4,096 support pixels as the other pixel methods. It has never been trained on
TerraMind features, on EO data or on our labels. Design, cost and the query stride: [EXPERIMENTS.md](EXPERIMENTS.md).

**Query stride 4 for every method.** Predicting every pixel would take about 20 GPU-days. So each method predicts the
centre pixel of every 4 × 4 block of each target, the block takes that class, and the score is computed on all
pixels as usual. Every method in this section ran at the same stride on the same tasks.
- Against their own full-resolution runs, the stride lowers kNN, centred kNN, logistic regression and the similarity
  and anchor PFNs by 0.001–0.004. It lowers the tabular PFN by up to 0.008 and leaves the majority class unchanged.
- TabPFN-3.5 at full resolution would therefore be a few thousandths higher. No ranking below depends on it.

**Results** (bold: best model that needs no training on TerraMind, i.e. everything except the tabular PFN):

| method | val k=1 | val k=4 | val k=16 | val P2 | test k=1 | test k=4 | test k=16 | test P2 |
|---|---|---|---|---|---|---|---|---|
| tabular PFN (exp 2, trained on TerraMind) | 0.520 | 0.695 | 0.712 | 0.689 ± 0.003 | 0.391 | 0.568 | 0.576 | 0.550 ± 0.003 |
| **TabPFN-3.5, frozen** | 0.378 | **0.591** | **0.664** | **0.408 ± 0.018** | 0.222 | **0.422** | **0.543** | 0.345 ± 0.040 |
| similarity PFN 6a | 0.392 | 0.568 | 0.627 | 0.399 ± 0.004 | 0.240 | 0.415 | 0.499 | **0.352 ± 0.035** |
| anchor PFN 7a | **0.399** | 0.566 | 0.606 | 0.371 ± 0.034 | **0.242** | 0.414 | 0.462 | 0.305 ± 0.007 |
| centred kNN | 0.394 | 0.560 | 0.616 | 0.385 ± 0.004 | 0.240 | 0.410 | 0.490 | 0.344 ± 0.037 |
| logistic regression | 0.369 | 0.555 | 0.627 | 0.343 ± 0.021 | 0.216 | 0.383 | 0.503 | 0.295 ± 0.033 |
| kNN | 0.373 | 0.553 | 0.617 | 0.349 ± 0.003 | 0.223 | 0.389 | 0.485 | 0.338 ± 0.028 |
| majority class | 0.307 | 0.337 | 0.342 | 0.010 | 0.170 | 0.184 | 0.206 | 0.011 |

P1 standard deviations over the 5 seeds are 0.005–0.03 on val and 0.01–0.07 on test (the JSON files have them all).

Controls and context-size sweep (P1, k = 16, 3 seeds, 8 targets per scene):

| split | method | identity | permutations (5) | rotations (2) | label shuffle | N_c = 256 | N_c = 1,024 | N_c = 4,096 |
|---|---|---|---|---|---|---|---|---|
| val | TabPFN-3.5 | 0.654 | 0.653 – 0.656 | 0.655 – 0.656 | 0.312 | 0.622 | 0.645 | 0.654 |
| val | similarity PFN 6a | 0.625 | 0.625 (exact) | 0.625 (exact) | 0.294 | 0.598 | 0.619 | 0.625 |
| val | tabular PFN | 0.711 | 0.392 – 0.407 | 0.395 – 0.405 | 0.321 | 0.696 | 0.708 | 0.711 |
| val | centred kNN | 0.615 | invariant | invariant | 0.290 | 0.591 | 0.612 | 0.615 |
| test | TabPFN-3.5 | 0.519 | 0.516 – 0.519 | 0.514 (both) | 0.198 | 0.467 | 0.501 | 0.519 |
| test | similarity PFN 6a | 0.485 | 0.485 (exact) | 0.485 (exact) | 0.196 | 0.436 | 0.462 | 0.485 |
| test | tabular PFN | 0.551 | 0.234 – 0.280 | 0.259 – 0.291 | 0.212 | 0.541 | 0.548 | 0.551 |
| test | centred kNN | 0.476 | invariant | invariant | 0.195 | 0.420 | 0.452 | 0.476 |

**What it shows:**
- **Best encoder-agnostic model with 4 or more support patches.**
  - On val it leads the best trained encoder-agnostic model (exp 6) by +0.023 at k = 4 and +0.037 at k = 16.
  - On test it leads by +0.007 at k = 4, and by +0.040 over logistic regression at k = 16.
  - Pixel accuracy agrees: 0.860 against 0.837 for exp 6 at k = 16 on val.
- **Weak with a single support patch.** At k = 1 it is 0.01–0.02 behind exp 6, exp 7 and the centred kNN, on val and
  test, and level with plain kNN.
- **Global support (P2): level with exp 6.**
  - Val: 0.408 ± 0.018 against 0.399 ± 0.004, with seeds 0.433 / 0.397 / 0.395. Test: 0.345 against 0.352.
    Both differences are within the seed spread.
  - Per class on val, it is better on trees (+0.08), crops (+0.06) and flooded vegetation (+0.05), and worse on snow
    and ice (−0.06), built (−0.05) and water (−0.03).
- **It uses more support well.** From 256 to 4,096 support pixels it gains 0.032 on val, more than any other method
  (exp 6 +0.027, centred kNN +0.024, exp 7 +0.011). On test it gains 0.052, a little less than kNN (0.061).
- **Almost invariant, and it reads its labels.**
  - Permutations and rotations change it by at most 0.002 on val and 0.005 on test. It is not exactly invariant, but
    as a model for arbitrary tables it does not tie any meaning to a feature's index.
  - Label shuffle drops it to 0.312, below the majority class (0.340).
- **Still well behind the TerraMind-specific PFN.** At the same stride, our tabular PFN is 0.10 higher at k = 4, 0.05
  at k = 16 and 0.28 in P2. A model trained on one encoder's features still beats a far larger generic in-context
  learner by a wide margin, mostly with a global support.
- **Cost.**
  - About 32 s per val P1 task (4,096 × 768 support, up to 16 targets of 1,024 predicted pixels) and 3.3 h per P2
    seed (one fit, 7.9 M predicted pixels).
  - Our PFNs need 0.1–0.7 s per P1 task at the same stride, so TabPFN-3.5 is 50–300× slower.
  - The whole exp-8 evaluation took 30 GPU-hours, nearly all of it TabPFN-3.5.
  - A single estimator instead of the package's default ensemble is about 4× faster, but was about 0.01 lower on
    the benchmark tasks, so it was not used.

## Experiment 9a: column-set PFN

Experiment 9a is our own encoder-agnostic PFN in TabPFN's style, on the 14 × 14 token grid instead of pixels. The
design, and what changed while implementing it, are in [EXPERIMENTS.md](EXPERIMENTS.md#9a-as-implemented).
- **Canonicalisation:** a PCA of the task's support and target tokens to 64 whitened components, each with its sign
  fixed by its skewness. This makes the input invariant to any orthogonal change of basis, and any feature
  dimension works.
- **Model** (3.69 M parameters):
  - Each token is a row of 64 value cells and one label cell. The label cell holds the support token's class
    fractions, or "unknown" for a target.
  - Each of the 8 layers attends across the cells of a row and, within each column, from every row to the support
    rows.
- **Output:** an MLP on each target token's label cell gives one logit per class slot on the 14 × 14 grid. The
  logits are upsampled bilinearly to 128 × 128. There is no spatial stage yet; that is 9b.
- **Training:**
  - TerraMind tiny, small and large, one encoder per step, with **base held out**, as in 6b and 7b.
  - 40k steps (15 h). The checkpoint (step 20k) was selected on tiny, small and large only.

**In-training validation** (P1 k = 4, seed 0, 4 targets per scene, averaged over tiny, small and large):
- 0.564 at step 20k; flat at 0.55–0.56 over the last 20k steps.
- Exp 7b reached 0.566 and exp 6b 0.557 on the same tasks and encoders.

### On the held-out encoder (TerraMind-base)

| method | val k=1 | val k=4 | val k=16 | val P2 | test k=1 | test k=4 | test k=16 | test P2 |
|---|---|---|---|---|---|---|---|---|
| column-set PFN 9a (base held out) | 0.396 | 0.535 | 0.530 | 0.314 ± 0.026 | 0.238 | 0.369 | 0.354 | 0.253 ± 0.026 |
| similarity PFN 6b (base held out) | 0.395 | 0.572 | 0.632 | 0.404 ± 0.008 | 0.240 | 0.415 | 0.502 | 0.353 ± 0.036 |
| anchor PFN 7b (base held out) | 0.390 | 0.565 | 0.605 | 0.337 ± 0.021 | 0.231 | 0.396 | 0.462 | 0.283 |
| centred kNN | 0.396 | 0.562 | 0.620 | 0.387 ± 0.004 | 0.240 | 0.412 | 0.494 | 0.346 ± 0.037 |
| *frozen TabPFN-3.5 (query stride 4) ‡* | *0.378* | *0.591* | *0.664* | *0.408 ± 0.018* | *0.222* | *0.422* | *0.543* | *0.345 ± 0.040* |

P1 standard deviations of 9a over the 5 seeds: 0.015–0.021 on val, 0.015–0.025 on test.

**Controls** (P1 k = 16, 3 seeds, 8 targets per scene):
- Val 0.534, test 0.357. All five permutations and both rotations give the same score to 4 decimals.
- Label shuffle drops it to 0.295 on val (majority class 0.340, centred kNN 0.290) and to 0.226 on test.

**Per class** (val P2):
- It is below the centred kNN on every class except water (0.787 vs 0.776) and snow and ice (0.345 vs 0.344).
- It nearly loses grass (0.021 vs 0.118) and flooded vegetation (0.008 vs 0.081).
- On test at k = 16 it nearly loses crops (0.051 vs 0.348) and snow and ice (0.002 vs 0.153).

### On its training encoders (val)

Run on 2026-12-11 to separate the architecture from the transfer to base. These encoders were seen in training,
the val patches were not, as for 6a and 7a on base. The 6b numbers come from the exp 6 evaluations. The centred kNN
was run again with 9a, and reproduces them.

| encoder | method | k=1 | k=4 | k=8 | k=16 | P2 |
|---|---|---|---|---|---|---|
| tiny | 9a | **0.400** | **0.571** | **0.594** | 0.600 | 0.375 |
| | 6b / centred kNN | 0.394 / 0.393 | 0.567 / 0.555 | – / **0.594** | **0.628** / 0.615 | **0.397** / 0.374 |
| small | 9a | **0.415** | **0.583** | 0.596 | 0.602 | 0.417 |
| | 6b / centred kNN | 0.397 / 0.397 | 0.575 / 0.564 | – / **0.601** | **0.635** / 0.623 | **0.419** / 0.404 |
| large | 9a | **0.408** | **0.572** | **0.593** | 0.601 | 0.358 |
| | 6b / centred kNN | 0.391 / 0.391 | 0.565 / 0.554 | – / 0.591 | **0.625** / 0.612 | **0.379** / 0.362 |
| base (held out) | 9a | **0.396** | 0.535 | 0.535 | 0.530 | 0.314 |
| | 6b / centred kNN | 0.395 / **0.396** | **0.572** / 0.562 | – / – | **0.632** / 0.620 | **0.404** / 0.387 |

### Is it the evaluation setup? (val, base)

Two things differ between training and the evaluation above:
- **Support size:** in training at most 1,536 support tokens (about 8 patches) enter the transformer. In the
  evaluation, k = 16 and P2 pass all 3,136.
- **PCA:** in training it is fitted on the support and 4 target patches. In the evaluation it is fitted on the
  support and all targets of the call: up to 16 in P1, 64 in P2.

Undoing either changes little (job 15970779, `runs/report_exp9a_diag/`; 5 seeds, P2 3 seeds):

| evaluation of 9a | k=1 | k=4 | k=8 | k=16 | P2 |
|---|---|---|---|---|---|
| as in the tables above | 0.396 | 0.535 | 0.535 | 0.530 | 0.314 |
| targets in groups of 4 (PCA as in training) | 0.392 | 0.542 | 0.542 | 0.531 | 0.319 |
| at most 1,536 support tokens | – | – | 0.535 | 0.527 | – |
| both | – | – | 0.541 | 0.528 | 0.314 |

On the in-training tasks on base (k = 4, seed 0, 4 targets per scene), 9a reaches 0.521. Its own training
encoders reach 0.564 on the same tasks. Base is not harder for the other models: 6a and 7a reach 0.554 and 0.565 on
base, and 6b and 7b reach 0.557 and 0.566 on tiny, small and large.

**Findings:**
- **It is invariant, and it reads its labels.**
- **On its training encoders it works at k ≤ 4, and only there.**
  - It beats the centred kNN by 0.007–0.018 at k = 1 and 0.016–0.019 at k = 4, and 6b by 0.004–0.008 at k = 4.
    TabPFN-3.5 was not run on these encoders.
  - It is level with the centred kNN at k = 8, and 0.011–0.021 behind at k = 16.
  - With a global support (P2) it only matches the centred kNN (−0.004 to +0.013) and is 0.002–0.022 behind 6b.
- **It gains little from more than about 8 support patches,** even on its training encoders.
  - On tiny it goes 0.571 → 0.594 → 0.600 for k = 4, 8 and 16, while the centred kNN goes 0.555 → 0.594 → 0.615.
  - Eight patches is where the training cap starts (1,536 tokens = 7.8 patches), so it never saw more support in
    training. Restoring the cap in evaluation keeps it at about the k = 8 level (base, k = 16: 0.528).
  - On base it does not even gain from k = 4 to 8 (0.535 both).
- **It does not transfer to the held-out base.**
  - Against its training encoders it loses 0.04–0.05 at k = 4 and 0.07 at k = 16. The centred kNN and 6b score
    about the same on base as on the other encoders.
  - On base it is therefore below the centred kNN at every k ≥ 4 and in P2: −0.03 at k = 4, −0.09 at k = 16 and
    −0.07 in P2 on val, and −0.04 to −0.14 on test.
  - Why is open. A likely reason, untested: unlike exps 6 and 7, it sees the values along each principal direction
    and the encoder's eigenvalue spectrum (in the column descriptors). So it can fit the statistics of its three
    training encoders, and three sizes of one encoder family may be too few to make that encoder-agnostic.
- **It is fast:** 0.1–0.2 s per val P1 task at full resolution, and about 1 min per P2 seed for all 7,759 val
  patches. For comparison, 6b needs about 7 min per P2 seed and TabPFN-3.5 3.3 h at query stride 4.
- **Verdict:** on the held-out encoder 9a misses the success criterion of EXPERIMENTS.md (at least +0.03 over
  TabPFN-3.5) by far: it is 0.05–0.19 *below* it at k ≥ 4, on val and test. The matched stride-4 comparison with
  exp 8 was not run, because the gap is far larger than the stride's effect (≤ 0.008).

### 9a ablations (run 2026-12-11 to 12, evaluated 2026-12-15)

Three runs, each with one change from 9a ([EXPERIMENTS.md](EXPERIMENTS.md#9a-ablations-2026-12-11)), evaluated
on base together with 9a itself (`runs/report_exp9a_abl/`, full resolution; 9a reproduces its numbers above
exactly). All four are exactly invariant to the 5 permutations and 2 rotations (same score to 3–4 decimals) and
read their labels (label shuffle: 0.295–0.318 on val, 0.214–0.236 on test).

| run | change from 9a | in-training val (tiny / small / large, k = 4) | val k=1 | val k=4 | val k=16 | val P2 | test k=1 | test k=4 | test k=16 | test P2 |
|---|---|---|---|---|---|---|---|---|---|---|
| 9a `pfn_colset_multi` | – | 0.571 / 0.566 / 0.554 | 0.396 | 0.535 | 0.530 | 0.314 | 0.238 | 0.369 | 0.354 | 0.253 |
| *rank* `pfn_colset_multi_rank` | no eigenvalue spectrum in the column descriptors | 0.565 / 0.572 / 0.565 | **0.403** | 0.566 | 0.590 | 0.381 | **0.241** | 0.413 | 0.447 | 0.331 |
| *cap* `pfn_colset_multi_cap` | all 3,136 support tokens in training | 0.562 / 0.565 / 0.561 | 0.387 | 0.537 | 0.544 | 0.317 | 0.231 | 0.360 | 0.380 | 0.247 |
| *base* `pfn_colset` (not held out) | trained on base alone | – (base: 0.578) | *0.413* | *0.590* | *0.624* | *0.433* | *0.257* | *0.466* | *0.494* | *0.349* |
| centred kNN | – | – | 0.396 | 0.562 | 0.620 | 0.387 | 0.240 | 0.412 | 0.494 | 0.346 |
| similarity PFN 6b (base held out) | – | – | 0.395 | **0.572** | **0.632** | **0.404** | 0.240 | **0.415** | **0.502** | **0.353** |

Bold: best per column among the models that have not seen base and the centred kNN; the *base* row (in italics) has seen base in training. P1 standard
deviations over the 5 seeds: 0.008–0.021 on val, 0.012–0.056 on test; P2 over 3 seeds: 0.015–0.026 on val.

**What it shows:**
- **The eigenvalue spectrum was the main reason 9a did not transfer.** Without it (*rank*), the model scores the
  same on its training encoders (0.568 against 0.564 in training), but on the held-out base it gains +0.031 at
  k = 4, +0.060 at k = 16 and +0.067 in P2 (test: +0.044, +0.093, +0.078). This confirms the hypothesis in the
  findings above.
- **It is still not good enough.** *rank* is level with the centred kNN at k ≤ 4 (val +0.004 to +0.007, test +0.001), but
  0.030 behind at k = 16 and 0.006 behind in P2 (test: 0.047 and 0.015). It is below 6b everywhere except at k = 1.
  Against TabPFN-3.5 it is ahead at k = 1 (0.403 vs 0.378–0.384) and 0.03–0.08 behind at k ≥ 4 and in P2 (exp 8
  and exp 11).
- **More support in training (*cap*) does not help.** k = 16 gains only 0.014 on val (test 0.026), the other columns
  are level or lower, and it took 21 h instead of 15 h. The plateau beyond 8 patches is not just the training cap.
- **The architecture is good in-distribution.** Trained on base itself, the column-set PFN beats the centred kNN in
  every val column (+0.017 / +0.028 / +0.005 / +0.046), and exp 6a (0.394 / 0.570 / 0.631 / 0.401) everywhere but
  k = 16. Its val P2 of 0.433 is above TabPFN-3.5 at stride 4 (0.408) and level with exp 11 (0.427–0.432). On test it
  leads the centred kNN by 0.054 at k = 4 and is level with it at k = 16 and in P2.
- **Holding base out costs 9a 0.02–0.12, and *rank* 0.01–0.05** (val, k = 1 to P2). For exps 6 and 7 the same cost
  is 0.00–0.04. So the column-set PFN learns more from the encoder it is trained on than exps 6 and 7 do, and that
  is also what it loses on a new encoder.

## Experiment 10: a different encoder (AlphaEarth)

So far "unseen encoder" meant another TerraMind size. AlphaEarth Foundations (AEF, Google) differs in architecture,
inputs (several sensors over a whole year) and objective. Every model that needs no training on the encoder was
applied to it unchanged. Design: [EXPERIMENTS.md](EXPERIMENTS.md#experiment-10-a-different-encoder-alphaearth).

**Setup:**
- AEF exists for the 2024–2025 scenes only. So this experiment runs on a **subset of val: 17 of the 45 scenes,
  3,106 patches**. The P2 support comes from the 154 train scenes with AEF.
- Both encoders get **identical tasks** (support draws, targets, P2 support): AEF and TerraMind-base were cached for
  the same patches.
- AEF is 64-d with unit-length vectors, averaged over 2 × 2 pixels to a 64 × 64 grid (20 m). TerraMind-base is 768-d
  on its 14 × 14 grid. The pixel methods upsample either one bilinearly to 128 × 128; 9a area-pools AEF to 14 × 14.
- AEF summarises the calendar year of the scene. TerraMind and the labels come from one S2 date.
- Every method runs at query stride 4, as in exp 8. P1: 85 tasks per k (17 scenes × 5 seeds, up to 16 targets
  each). P2: 3 seeds over all 3,106 patches.
- **Not comparable with the full-val tables:** this subset is harder. On it, TerraMind-base gives 0.563 for 6b and
  0.594 for TabPFN-3.5 at k = 16, against 0.632 and 0.664 on all of val.

**Results** (val subset, `runs/report_aef_ae/`, `runs/report_aef_tm/`; bold: best encoder-agnostic model per
column):

| model | exp | AEF k=1 | AEF k=4 | AEF k=16 | AEF P2 | TM-base k=1 | TM-base k=4 | TM-base k=16 | TM-base P2 |
|---|---|---|---|---|---|---|---|---|---|
| ***Trained on TerraMind-base features*** | | | | | | | | | |
| decoder PFN | 3 | – | – | – | – | 0.456 | 0.623 | 0.660 | 0.659 |
| tabular PFN | 2 | – | – | – | – | 0.436 | 0.601 | 0.633 | 0.636 |
| ***Encoder-agnostic, trained (never on AEF)*** | | | | | | | | | |
| similarity PFN, trained on base | 6a | 0.322 | 0.489 | 0.569 | 0.290 | 0.299 | 0.486 | 0.563 | 0.339 |
| similarity PFN, base held out | 6b | 0.325 | 0.491 | 0.578 | 0.301 | 0.300 | 0.487 | 0.563 | 0.339 |
| anchor PFN, trained on base | 7a | 0.327 | 0.491 | 0.555 | 0.257 | 0.306 | 0.481 | 0.533 | 0.308 |
| anchor PFN, base held out | 7b | 0.325 | 0.498 | 0.562 | 0.248 | 0.301 | 0.476 | 0.524 | 0.281 |
| column-set PFN, base held out | 9a | 0.291 | 0.479 | 0.545 | 0.286 | **0.317** | 0.451 | 0.449 | 0.277 |
| frozen TabPFN-3.5 | 8 | **0.343** | **0.532** | **0.604** | 0.317 | 0.294 | **0.489** | **0.594** | **0.377** |
| ***No training*** | | | | | | | | | |
| centred kNN | 6 | 0.322 | 0.495 | 0.571 | 0.299 | 0.300 | 0.482 | 0.557 | 0.330 |
| kNN (k = 10, cosine) | – | 0.325 | 0.501 | 0.574 | 0.299 | 0.290 | 0.466 | 0.555 | 0.306 |
| logistic regression | – | 0.337 | 0.513 | 0.590 | **0.334** | 0.290 | 0.470 | 0.569 | 0.326 |
| majority class | – | 0.236 | 0.284 | 0.277 | 0.020 | 0.236 | 0.284 | 0.277 | 0.020 |

Standard deviations: 0.005–0.035 over the 5 P1 seeds, and up to 0.043 over the 3 P2 seeds. In P2 on AEF:
TabPFN-3.5 0.317 ± 0.016, logistic regression 0.334 ± 0.026.

**Controls on AEF** (P1 k = 16, 3 seeds, 8 targets per scene):
- 6a, 6b, 7a, 7b and 9a give the same score to 3 decimals under the identity, all five permutations and both
  rotations (0.563–0.584). TabPFN-3.5 gives 0.615–0.617 (identity 0.616).
- Label shuffle drops every method to 0.19–0.26; the majority class reaches 0.277 at k = 16.
- On TerraMind-base only the identity and the label shuffle were run. They agree with exps 6–9a.

**What it shows:**
- **TabPFN-3.5 stays the best encoder-agnostic model in-scene, on AEF even at k = 1.**
  - On AEF it leads the centred kNN by 0.021 / 0.037 / 0.033 at k = 1 / 4 / 16. On TerraMind-base, same tasks:
    −0.006 / +0.007 / +0.037.
  - **But on AEF logistic regression comes close:** 0.006–0.019 behind it in P1, and 0.017 ahead in P2 (within the
    seed spread). On TerraMind-base logistic regression is 0.025 behind it at k = 16 and 0.051 in P2.
- **Our trained encoder-agnostic PFNs lose their small lead.**
  - On TerraMind-base (this subset), exp 6 is 0.000–0.009 above the centred kNN in every column.
  - On AEF, 6b is −0.004 to +0.007 from the centred kNN, below plain kNN at k = 4 (0.491 vs 0.501), and below
    logistic regression in every column (by 0.012–0.033).
  - The anchor PFNs lose most in P2 on AEF: 0.248–0.257, against 0.299 for the centred kNN.
  - 6b, trained on three TerraMind sizes, is 0.002–0.011 above 6a on AEF. For 7b against 7a it is mixed.
- **Relative to the baselines, 9a does better on AEF than on the held-out TerraMind-base.**
  - At k = 16 it is 0.026 below the centred kNN on AEF, but 0.108 below on TerraMind-base with the same tasks. In P2
    the gaps are 0.013 and 0.053.
  - It is still the weakest trained model on AEF, and at k = 1 the weakest of all except the majority class.
  - So what hurts it on base is not simply "an unseen encoder". AEF has exactly 64 dims, the size of 9a's PCA, so
    the PCA drops nothing; whether that matters is untested.
- **AEF against TerraMind-base:**
  - In-scene, every encoder-agnostic method scores higher on AEF, except 9a at k = 1. The difference is largest for
    TabPFN-3.5, logistic regression and kNN at k ≤ 4 (+0.035 to +0.049), and 0.01–0.02 for most methods at k = 16.
  - With a global support from other scenes (P2), most methods score lower on AEF: TabPFN-3.5 −0.060, exp 6 −0.04 to
    −0.05, the centred kNN −0.031. Only logistic regression and 9a are level (+0.008 and +0.009).
  - Per class in P2, TabPFN-3.5 on AEF loses on flooded vegetation (0.021 vs 0.121), shrub and scrub (0.204 vs
    0.308), built (0.733 vs 0.826), trees (0.530 vs 0.601) and crops (0.310 vs 0.370).
  - A possible reason, untested: AEF summarises the whole year while each label map shows one date, so the same
    annual embedding can carry different labels in scenes from different seasons. In-scene, the date is the same
    for support and target.
- **The encoder-specific PFNs stay far ahead.** On TerraMind-base the decoder PFN reaches 0.660 at k = 16 and 0.659
  in P2: 0.056 and 0.325 above the best encoder-agnostic result on either encoder.
- **Cost:** TabPFN-3.5 needs about 4 s per P1 task on 64-d AEF, against 33 s on 768-d TerraMind-base for the same
  tasks (P2: 9 against 77 min per seed). Its cost follows the number of features, which supports reducing them
  with a PCA first (next step 1).

## Experiment 11: a cheaper frozen TabPFN-3.5

Two changes to how the frozen TabPFN-3.5 of exp 8 is applied, neither of which trains anything
([EXPERIMENTS.md](EXPERIMENTS.md#experiment-11-a-cheaper-frozen-tabpfn-35)):
- **Token-grid queries (g14):** TabPFN classifies the 196 tokens of each target's 14 × 14 grid, and the class
  probabilities are upsampled bilinearly to 128 × 128. Stride 4 classifies 1,024 pixels per target.
- **Support PCA (pcaN):** support and targets are projected onto the first N principal directions of the task's
  4,096 support pixels, each sign fixed by skewness, before TabPFN. This makes it invariant to any orthogonal map of
  the features.

The support is the same 4,096 pixels as in exp 8, and so are the tasks (val, TerraMind-base, P1 225 tasks per k, P2
3 seeds). The baselines ran in the same jobs at full resolution (in the s4 job at stride 4); they reproduce the
earlier numbers.

**Val results** (`runs/report_exp11_*/`; times per P1 task at k = 4 and 16, and per P2 seed, on one A100):

| variant | queries | features | val k=1 | val k=4 | val k=16 | val P2 | s per P1 task | min per P2 seed |
|---|---|---|---|---|---|---|---|---|
| exp 8 (reference) | pixels, stride 4 | 768 | 0.378 | 0.591 | 0.664 | 0.408 ± 0.018 | 32 | 198 |
| s4_pca64 | pixels, stride 4 | PCA 64 | 0.383 | 0.603 | 0.667 | 0.418 ± 0.006 | 4.2 | 23 |
| g14 | 14 × 14 tokens | 768 | 0.375 | 0.587 | 0.661 | 0.412 ± 0.017 | 13.4 | 37 |
| g14_pca32 | 14 × 14 tokens | PCA 32 | **0.385** | 0.594 | 0.657 | 0.402 ± 0.010 | 1.4 | 3.2 |
| **g14_pca64** (chosen) | 14 × 14 tokens | PCA 64 | 0.384 | 0.604 | 0.666 | 0.427 ± 0.003 | 2.0 | 4.4 |
| g14_pca128 | 14 × 14 tokens | PCA 128 | 0.382 | **0.605** | **0.668** | **0.432 ± 0.008** | 2.9 | 7.1 |
| *centred kNN (full resolution)* | | | *0.396* | *0.562* | *0.620* | *0.387* | | |
| *similarity PFN 6a (full resolution)* | | | *0.394* | *0.570* | *0.631* | *0.401* | | |
| *logistic regression (full resolution)* | | | *0.370* | *0.558* | *0.631* | *0.345* | | |

P1 standard deviations over the 5 seeds: 0.005–0.030 for every variant.

**What it shows:**
- **The target is met: g14_pca64 is 16 × faster per P1 task and 45 × faster per P2 seed, and not worse.** It is 0.002
  to 0.019 *above* exp 8 in every column (k = 1 / 4 / 16 / P2: +0.006 / +0.013 / +0.002 / +0.019), at 2 s per P1
  task and 4.4 min per P2 seed, against 32 s and 3.3 h.
- **Token-grid queries cost nothing.** With all 768 features, g14 is within 0.004 of exp 8 in every column with 5 ×
  fewer queries. TerraMind's pixel embeddings are bilinear upsamplings of the token grid, so classifying the tokens and
  upsampling the probabilities loses almost nothing.
- **The PCA makes TabPFN faster and slightly better.** At the same queries, PCA 64 is 0.003–0.017 above 768
  features (g14 or stride 4), most at k = 4 and in P2. A likely reason, untested: TabPFN's own preprocessing subsamples the
  features for each estimator of its ensemble when there are many, and the PCA puts the information into a few
  columns first.
- **32 dims are too few with a global support, 128 add little.** g14_pca32 is the fastest (1.4 s, 3.2 min) and best at
  k = 1, but 0.025 behind g14_pca64 in P2. g14_pca128 is −0.002 to +0.005 from g14_pca64, within the seed spread, at 1.5 ×
  its cost. g14_pca64 was chosen for the controls and the test split.
- **The lead over the baselines grows.** g14_pca64 leads the centred kNN by +0.042 at k = 4, +0.046 at k = 16 and
  +0.040 in P2 (exp 8: +0.029, +0.044, +0.021), and the similarity PFN 6a by +0.034 / +0.035 / +0.026. It is still
  0.012 behind the centred kNN at k = 1.

**g14_pca64: test, controls and context size** (`runs/report_exp11_g14_pca64_ctrl/`, `runs/report_exp11_g14_pca64_test/`):

| split | method | k=1 | k=4 | k=16 | P2 |
|---|---|---|---|---|---|
| test | **TabPFN-3.5 g14_pca64** | 0.232 | **0.449** | 0.542 | 0.352 ± 0.027 |
| test | TabPFN-3.5, exp 8 (stride 4) | 0.222 | 0.422 | **0.543** | 0.345 ± 0.040 |
| test | similarity PFN 6a | **0.241** | 0.417 | 0.502 | **0.354 ± 0.035** |
| test | centred kNN | 0.240 | 0.412 | 0.494 | 0.346 ± 0.037 |

| split | method | identity | permutations (5) | rotations (2) | label shuffle | N_c = 256 | N_c = 1,024 | N_c = 4,096 |
|---|---|---|---|---|---|---|---|---|
| val | TabPFN-3.5 g14_pca64 | 0.655 | 0.655 (± 0.0001) | 0.655 (± 0.0001) | 0.312 | 0.629 | 0.647 | 0.655 |
| val | TabPFN-3.5, exp 8 | 0.654 | 0.653 – 0.656 | 0.655 – 0.656 | 0.312 | 0.622 | 0.645 | 0.654 |
| test | TabPFN-3.5 g14_pca64 | 0.518 | 0.517 (± 0.0001) | 0.517 | 0.193 | 0.467 | 0.499 | 0.518 |
| test | TabPFN-3.5, exp 8 | 0.519 | 0.516 – 0.519 | 0.514 (both) | 0.198 | 0.467 | 0.501 | 0.519 |

(P1 k = 16, 3 seeds, 8 targets per scene. Majority class: 0.340 on val, 0.215 on test.)

- **Test agrees with val.** g14_pca64 is level with exp 8 or above it in every test column: +0.010 / +0.027 / −0.001 /
  +0.007. It leads the centred kNN by +0.037 at k = 4 and +0.048 at k = 16. With a global support it is level with
  6a and the centred kNN (all within ± 0.008, seed spread ± 0.03), and at k = 1 it is 0.008 behind.
- **Now invariant up to rounding.** Permutations and rotations change it by at most 0.0003 (exp 8: up to 0.005 on
  test), as the support PCA is meant to make it. It still reads its labels: label shuffle drops it below the
  majority class.
- **More support helps it as before:** +0.026 from 256 to 4,096 support pixels on val (exp 8 +0.032, centred kNN
  +0.025), +0.051 on test.
- **Verdict:** g14_pca64 replaces exp 8 as the frozen TabPFN-3.5 configuration: same or better accuracy, exactly
  invariant, 16 × (P1) to 45 × (P2) cheaper. Its whole val and test evaluation, controls included, took 3 GPU-hours,
  against 30 for exp 8.

## Next steps

The earlier options have been tested:
- similarity inputs: exps 6 and 7;
- training on several encoders: 6b and 7b;
- a feature-axis-equivariant model: exp 8, used off the shelf, and made cheap in exp 11;
- our own small model of that kind, trained on EO episodes: exp 9a and its ablations;
- an encoder outside the TerraMind family: AlphaEarth, exp 10.

What is left, roughly in order of effort:
1. **Use exp 11 as the TabPFN-3.5 configuration from now on** (no training).
   - Rerun the AlphaEarth comparison (exp 10) with the support PCA. AEF has 64 dims and a 64 × 64 grid, so only the
     PCA part applies, or a 64 × 64 query grid.
   - At 2 s per task, larger supports than 4,096 pixels are affordable; exp 8 and 11 still gain from 1,024 to 4,096.
2. **A second encoder outside the TerraMind family** (no training).
   - On AlphaEarth (exp 10), TabPFN-3.5 kept its lead over kNN, but logistic regression came within 0.02 of it.
   - A GFM with another pretraining that, unlike AlphaEarth, sees the same single S2 date as the labels would show
     which of the two holds, and whether the weak P2 on AlphaEarth comes from its annual summary.
3. **Continue the column-set PFN from *rank*, before adding the spatial stage (9b).**
   - Dropping the eigenvalue spectrum closed more than half of the gap to the in-distribution model (9a *base*) on base, and
     made it level with the centred kNN at k ≤ 4. It is still 0.03 behind at k = 16 and 0.04–0.08 behind exp 11 at
     k ≥ 4.
   - Train on more feature spaces, as planned for exp 9 but left out of 9a: intermediate layers of the TerraMind
     sizes, and random orthogonal maps and small random MLPs of the features. 9a *base* shows what it could reach
     (val P2 0.433, above exp 11).
   - More support in training (*cap*) did not fix the plateau beyond 8 patches, so look at the architecture there
     (the attention from target to support rows).
   - Fine-tuning TabPFN-3.5 itself on our episodes remains the other route. Its licence is non-commercial and
     restricts using its outputs to train other models; check whether it permits fine-tuning for this use.
4. **Add spatial context without reading the features.**
   - Every encoder-agnostic model classifies each pixel or token on its own.
   - The decoder PFN, which sees whole patches, beats the pixel-wise tabular PFN in P2 (0.713 vs 0.697) and at k = 1.
   - A small refinement network on the class-probability maps (optionally with the S2 image), trained across
     encoders, would add spatial context and stay encoder-agnostic. Exp 11's probability maps are a cheap input.

The check for any new model stays the same: identity, permutations and rotations must give the same score, and the
label shuffle must drop it to about the majority level.

## Caveats

- **Model selection on val:**
  - Checkpoints were selected on val (P1, k = 4, seed 0, 4 targets per scene: a subset of the reported val tasks),
    so val numbers of the PFNs are slightly optimistic.
  - Exp 1 was also selected on val.
  - Test was used once.
- **One training seed per model.** The ± values are over evaluation seeds (different support draws), not training
  runs.
- **Different target sets:** the P1 targets are up to 16 patches per scene, while exp 1 and the linear probe
  "whole split" numbers use every patch. P2 uses every patch, so P2 is the column to compare with exp 1.
- **The label-shuffle control was redesigned once before the final evaluation.** Its first version borrowed label
  maps from other scenes, which tests class mismatch rather than image–label correspondence. The version reported
  here permutes the label maps within the support.
- **Exp 10 uses a subset of val** (the 17 scenes with AlphaEarth) at query stride 4. Its numbers compare the two
  encoders on identical tasks, not with the full-val tables.
- **Exp 8 ran at query stride 4.** Within exp 8 every method used the same stride and tasks. In the combined
  table, the TabPFN-3.5 row (stride 4) sits among full-resolution rows; the stride costs other methods 0.000–0.008.
- **Exp 11's variant was chosen on val** (g14_pca64 among five). Test was run for that variant only, once, and agrees
  with val.
- **TabPFN-3.5 was not tuned:** package defaults (its own preprocessing and estimator ensemble) with
  `fit_mode="fit_with_cache"`. Its weights are under the TabPFN-3.5 Non-Commercial License; exp 8 is a research
  evaluation, and the weights are not in this repository.
- **mIoU definition:** mIoU averages the classes that occur in the target or the prediction, from a confusion
  matrix pooled over all tasks of a seed. Target pixels whose class is absent from the support count as errors for
  every method.

## Reproducing

```bash
sbatch jobs/pack.sbatch; sbatch jobs/seg_frozen.sbatch; sbatch jobs/seg_finetune.sbatch; sbatch jobs/extract.sbatch
sbatch jobs/linear_probe.sbatch
sbatch jobs/pfn.sbatch --model decoder --name pfn_decoder
sbatch jobs/pfn.sbatch --model decoder --name pfn_decoder_shuffle --shuffle-features
sbatch jobs/pfn.sbatch --model tabular --name pfn_tabular
sbatch jobs/eval_pfn.sbatch --split val; sbatch jobs/eval_pfn.sbatch --split test
python scripts/07_collect_results.py      # tables of experiments 1–4
python scripts/08_plot_results.py         # figures in docs/figures/
```

Experiments 5–10: see the commands at the end of [EXPERIMENTS.md](EXPERIMENTS.md#running). Their tables were written
from the `results_*.json` files of their report folders.

SLURM job IDs (hpda2, 2026-12-08):

| Job | ID |
|---|---|
| pack | 15955056 |
| exp 1a / 1b | 15956379 / 15956380 |
| feature cache | 15956381 |
| linear probe | 15956382 |
| exp 3 / exp 4 / tabular PFN | 15956462 / 15956463 / 15956466 |
| evaluation val / test | 15956558 / 15956559 |
| exp 5 / its evaluation val, test (2026-12-09) | 15957006 / 15957007, 15957008 |
| feature caches tiny / small / large | 15957012 / 15957013 / 15957014 |
| exp 6a / 6b | 15957016 / 15957017 |
| exp 6 evaluation val, test / tiny, small, large | 15957018, 15957019 / 15957020, 15957021, 15957022 |
| exp 7a / 7b (restarted after the NaN fix) | 15960909 / 15960910 |
| exp 7 evaluation 7a val, test / 7b val, test | 15960911, 15960912 / 15960913, 15960914 |
| exp 8 evaluation val (P1 k=1/4/16, P2 s0/1/2, sweep, controls A/B) / test | 15964556–15964564 / 15964565 |
| exp 9a smoke run / training / evaluation val, test (2026-12-09 to 10) | 15965165 / 15965173 / 15965227, 15965228 |
| exp 9a diagnostic of the train/eval mismatch (2026-12-11) | 15970779 |
| exp 9a on tiny / small / large, P1 / P2 (2026-12-11) | 15970790 / 15970791 / 15970792, 15970805 / 15970806 / 15970807 |
| exp 10 subset: check / extraction (2026-12-11) | 15970836 / 15970843 |
| exp 10 evaluation AEF P1, P2, controls / TerraMind-base P1 k=1, 4, 16, P2 s0, s1, s2, controls | 15970844–15970846 / 15970847–15970853 |
| 9a ablations *rank* / *cap* / *base* (2026-12-11) | 15970831 / 15970854 / 15970833 |
| 9a ablations evaluation val / test (2026-12-15) | 15999253 / 15999254 |
| exp 11 smoke tests (s4, g14, s4_pca64, g14_pca64; 2026-12-11) | 15971983, 15971980, 15971982, 15971981 |
| exp 11 evaluation s4_pca64 / g14 / g14_pca32 / g14_pca64 / g14_pca128 (2026-12-15) | 15999248 / 15999249 / 15999250 / 15999251 / 15999252 |
| exp 11 g14_pca64 controls / test (2026-12-16) | 16001695 / 16001696 |
