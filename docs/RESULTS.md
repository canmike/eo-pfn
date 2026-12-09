# Results: frozen TerraMind + PFN on the S2 land-cover data

Runs of 2026-12-08 (experiments 1–4) and 2026-12-09 (experiments 5–8) on terrabyte (1 × A100 80 GB per job).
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
  on test at k = 16. It is almost invariant to permutations and rotations. It ties exp 6 with a global support and
  is behind at k = 1.
- **The gap remains.** The best encoder-agnostic model is still 0.05–0.13 below the encoder-specific PFNs in P1
  (largest at k = 1) and about 0.3 below in P2.
- **So:** with a frozen TabPFN, an encoder-agnostic in-context segmenter works today at about kNN + 0.03–0.05 (k ≥ 4).
  Whether that holds on encoders outside the TerraMind family is untested. Closing the remaining gap without
  retraining per encoder is the open problem; see [Next steps](#next-steps).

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
| anchor PFN, trained on base | 7a | 0.401 † | 0.568 | 0.610 | 0.373 | 0.242 † | 0.415 | 0.465 | 0.306 |
| anchor PFN, base held out | 7b | 0.390 | 0.565 | 0.605 | 0.337 | 0.231 | 0.396 | 0.462 | 0.283 |
| frozen TabPFN-3.5 (pretrained on synthetic tables only) ‡ | 8 | 0.378 | 0.591 † | 0.664 † | 0.408 † | 0.222 | 0.422 † | 0.543 † | 0.345 |
| ***In-context, no training*** | | | | | | | | | |
| centred kNN (support mean removed) | 6 | 0.396 | 0.562 | 0.620 | 0.387 | 0.240 | 0.412 | 0.494 | 0.346 |
| kNN (k = 10, cosine) | – | 0.374 | 0.556 | 0.620 | 0.350 | 0.224 | 0.391 | 0.489 | 0.339 |
| logistic regression on the support | – | 0.370 | 0.558 | 0.631 | 0.345 | 0.216 | 0.385 | 0.506 | 0.296 |
| majority class of the support | – | 0.307 | 0.337 | 0.342 | 0.010 | 0.170 | 0.184 | 0.206 | 0.011 |

\* Whole split, comparable with the P2 column (whose targets are also the whole split), not with P1.
‡ Query stride 4: one prediction per 4 × 4 pixel block (see [Experiment 8](#experiment-8-frozen-pretrained-tabpfn-35)).
On the same tasks, this stride lowers the other methods by 0.000–0.004 (the tabular PFN by up to 0.008), so the
TabPFN-3.5 row is slightly pessimistic against the full-resolution rows. Its † marks hold either way. In val P2 its
lead (0.004) is within the seed spread (± 0.018).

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
- **Frozen TabPFN-3.5 (exp 8):**
  - It is the best encoder-agnostic model with 4 or 16 support patches, on val and test, even at query stride 4.
  - It is the only one clearly above logistic regression at k = 16 (val 0.664 vs 0.631, test 0.543 vs 0.506).
  - It ties exp 6 in P2 and is 0.01–0.02 behind exps 6 and 7 at k = 1.
  - Permutations and rotations change it by at most 0.002 on val.
- **The gap:** the best encoder-agnostic model is about 0.11 below the encoder-specific PFNs at k = 4 (0.591 vs
  0.702), 0.06 at k = 16, and 0.30 in P2.

## Status of the runs

Every job finished without errors.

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

## Next steps

The earlier options have been tested:
- similarity inputs: exps 6 and 7;
- training on several encoders: 6b and 7b;
- a feature-axis-equivariant model: exp 8, used off the shelf.

What is left, roughly in order of effort:
1. **Make the frozen TabPFN cheap** (no training; about a day).
   - The embeddings are bilinear upsamplings of a 14 × 14 token grid. So predict class probabilities on a coarse
     grid (14 × 14 or 28 × 28) and upsample the probabilities, instead of copying one class per 4 × 4 block.
   - Reduce the 768 dims per episode before TabPFN, e.g. PCA on the support to 64–128 dims.
   - Compare with the stride-4 numbers here. The goal is seconds per task at full resolution.
2. **Test on a really different encoder** (no training).
   - So far "unseen encoder" has meant another TerraMind size, with the same data and pretraining objective.
   - Evaluate the frozen TabPFN, exp 6 and the kNN baselines zero-shot on AlphaEarth (64-d, already downloaded for
     the 2024–2025 scenes), and on a GFM with a different pretraining.
   - This decides whether the encoder-agnostic results here hold beyond the TerraMind family.
3. **Adapt a feature-axis-equivariant PFN to EO episodes.**
   - Exp 8 shows that this model family is almost invariant and the strongest encoder-agnostic model off the shelf.
   - Fine-tune it on our pixel episodes from several encoders, with one encoder held out, as in 6b and 7b. This is
     the most direct attempt at the remaining 0.05–0.28 gap without training per encoder.
   - The TabPFN-3.5 licence is non-commercial and restricts using its outputs to train other models; check whether
     it permits fine-tuning for this use. The alternative is to train our own small equivariant PFN (feature cells,
     attention over features and over rows).
4. **Add spatial context without reading the features.**
   - Every encoder-agnostic model classifies each pixel on its own.
   - The decoder PFN, which sees whole patches, beats the pixel-wise tabular PFN in P2 (0.713 vs 0.697) and at k = 1.
   - A small refinement network on the class-probability maps (optionally with the S2 image), trained across
     encoders, would add spatial context and stay encoder-agnostic.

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
- **Exp 8 ran at query stride 4.** Within exp 8 every method used the same stride and tasks. In the combined
  table, the TabPFN-3.5 row (stride 4) sits among full-resolution rows; the stride costs other methods 0.000–0.008.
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
python scripts/07_collect_results.py      # all tables
python scripts/08_plot_results.py         # figures in docs/figures/
```

Experiments 5–8: see the commands at the end of [EXPERIMENTS.md](EXPERIMENTS.md#running).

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
