# Results: frozen TerraMind + PFN on the S2 land-cover data

Runs of 2026-12-08 on terrabyte (1 × A100 80 GB per job). Written by a Claude agent (Claude Code). Design and
protocols: [EXPERIMENTS.md](EXPERIMENTS.md).

All numbers are pixel mIoU over the 9 Dynamic World classes at the native 128 × 128, with "cloud / no data" pixels
ignored. Unless stated otherwise they are on the **val** split (45 scenes, 7,759 patches, never used for training).
The **test** split (CalVal, 8 scenes; land cover very different from train) is reported once, at the end.

## Summary

| Question | Answer |
|---|---|
| **Exp 1** – how good is TerraMind-base + a decoder? | Frozen encoder + UNet: **0.760** val, 0.596 test. Fine-tuned: **0.776** val, 0.600 test. A linear probe on the frozen tokens reaches 0.662 val. |
| **Exp 3** – does the PFN on frozen TerraMind features learn, and does it use its context? | **Yes, clearly.** With 4 labelled patches of the target's scene it reaches 0.699 (16 patches: 0.721), against 0.56 (k = 4) and 0.62–0.63 (k = 16) for kNN and logistic regression on the same support. With a global support of 16 train patches it reaches 0.713 (kNN 0.350), above a linear probe trained on all 66k train patches (0.662) and 0.05 below exp 1a. Swapping the support labels collapses it (0.726 → 0.131), and it improves with more support. |
| **Exp 4** – does it still work when the feature dims are shuffled per episode (proxy for an unseen encoder)? | **Not well.** The same architecture trained with shuffled features reaches only 0.447 (k = 4) / 0.461 (k = 16), and 0.144 with a global support. That is above the majority class in-scene, but **below kNN and logistic regression on the same features**, which need no training. It did become invariant to permutations (0.451–0.462), but not to rotations (0.34–0.36). |

**Conclusion for the proxy:**
- The PFN approach works with a fixed encoder: exp 3 learns, uses its context, and beats every same-support baseline.
- The current decoder-PFN architecture relies on what TerraMind's feature dimensions mean. Exp 3 under a feature
  permutation falls from 0.73 to about 0.30, and exp 4 cannot recover this through training.
- So, as built, it would not transfer zero-shot to a different GFM. Making it basis-free is the next step (see
  [Next steps](#next-steps)).

![PFN validation during training](figures/pfn_training.png)

*In-training validation: P1 with k = 4, seed 0, 4 targets per val scene. The dashed lines are the baselines on
exactly these tasks.*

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

## Next steps

To make the PFN work for other GFMs, the part of the network that reads the features has to be basis-free. Options,
roughly in order of effort:
1. **Feed similarities instead of features.** Replace the input projection with support–target cosine-similarity
   (correlation) maps, as in correlation-based few-shot segmentation. These are invariant to permutations and
   rotations of the feature basis, and to its dimension. kNN shows such inputs carry the signal (0.62 at k = 16).
2. **Canonicalise each episode:** whiten and PCA-rotate the features with the support's statistics before the
   projection. This makes the input rotation-invariant up to sign and ordering conventions.
3. **Use feature-axis-equivariant attention** (TabPFN-v2 style): feature groups as tokens, attention over features
   and over rows, no fixed feature positions.
4. **Train on real encoder diversity:** TerraMind tiny/small/large, and AlphaEarth (64-d, already downloaded for
   2024–2025 scenes), instead of synthetic permutations only. Then test zero-shot on a held-out encoder.

Exp 4's rotation result is a cheap first check for any of these: a basis-free model should score the same under
the identity, a permutation and a rotation.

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

SLURM job IDs (hpda2, 2026-12-08):

| Job | ID |
|---|---|
| pack | 15955056 |
| exp 1a / 1b | 15956379 / 15956380 |
| feature cache | 15956381 |
| linear probe | 15956382 |
| exp 3 / exp 4 / tabular PFN | 15956462 / 15956463 / 15956466 |
| evaluation val / test | 15956558 / 15956559 |
