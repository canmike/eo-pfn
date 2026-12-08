# Experiments: frozen TerraMind + PFN on the S2 land-cover data

Written by a Claude agent (Claude Code), 2026-12-08.

## Question

Can a Prior-Fitted Network (PFN) on a **frozen** geospatial foundation model segment land cover *in context*? In
context means from a few labelled patches given at inference time, with no gradient steps. And does it still work
when it cannot rely on what the encoder's feature dimensions mean? We use the feature dimensions shuffled randomly per
task as a cheap proxy for meeting an unseen encoder.

| # | Experiment | Model | Script |
|---|---|---|---|
| 1a | Supervised reference, same features as the PFNs | TerraMind-base (frozen) + UNet decoder | `03_train_segmentation.py --freeze-encoder` |
| 1b | Supervised upper bound | TerraMind-base (fine-tuned) + UNet decoder | `03_train_segmentation.py` |
| – | Supervised reference on the cached tokens | linear probe | `04b_linear_probe.py` |
| 2 | Architecture | decoder PFN (below) | `src/eo_pfn/models/pfn_decoder.py` |
| 3 | PFN on frozen TerraMind features | decoder PFN | `05_train_pfn.py --model decoder` |
| 4 | Same, feature dims shuffled per episode | decoder PFN | `05_train_pfn.py --model decoder --shuffle-features` |
| – | Pixel-level in-context reference | tabular PFN | `05_train_pfn.py --model tabular` |

## Data

- **Dataset:** the S2 land-cover part of the PhiSat-2 / S2 dataset (our copy: `DataConfig.s2_lc_root`), Terraverse
  split.
- **Filtering:** patches without any valid Dynamic World pixel and scene `000004269` (no labels) are dropped. That
  leaves train 66,234 patches (398 scenes), val 7,759 (45), test 1,459 (8; CalVal, land cover unlike train).
- **Packing:** `02_pack_s2lc.py` packs the GeoTIFFs into memmaps in `<data_root>/packed/`, sorted by scene.
- **Encoder input:**
  - raw L2A DN *with* the +1000 offset, standardised with TerraMind's own S2L2A statistics. TerraMindViT does not
    normalise its input itself. Its means match our raw-DN medians, so no offset is subtracted;
    `04_extract_features.py` prints the check.
  - bilinearly resized 128 → 224, which gives 14 × 14 tokens on TerraMind's pretraining grid.
- **Metrics:** always pixel mIoU at the native 128 × 128 (9 classes, 255 ignored).
- **Feature cache:** `04_extract_features.py` stores the last-layer tokens of every patch:
  `<data_root>/features/terramind_v1_base/feats_<split>.npy`, float16 (N, 14, 14, 768), ~23 GB.

## The two PFNs

Both are trained on *episodes* from the train split and never see a fixed class meaning:
- the classes of each episode are mapped to random label slots;
- a random subset of classes is used in 30 % of episodes;
- episodes are 70 % scene-local (support and targets from one scene) and 30 % global (support from other scenes).

Each episode's features are z-scored with the support's statistics. `--shuffle-features` applies one random
permutation of the 768 dims per episode to support and targets alike.

**Decoder PFN** (main model, `models/pfn_decoder.py`, ~17 M parameters): an in-context Mask2Former-style decoder.
- **Pixel decoder:** shared by support and target patches. 2 transformer layers on the 14 × 14 tokens, then learned
  2× upsampling twice, giving features at 14, 28 and 56; mask features at 56 × 56.
- **Class queries:** one per class slot of the episode, initialised from a prototype (masked average pooling of the
  support's mask features under that class) plus a slot embedding.
- **9 decoder layers**, round-robin over the three scales. Each layer has:
  - masked cross-attention to the target (Mask2Former);
  - cross-attention to all labelled support tokens at 28 × 28;
  - self-attention among the episode's queries;
  - an FFN.
- **Masks:** query · target mask features, bilinearly upsampled to 128 × 128.
- **Loss:** 5·BCE + 5·dice + 2·pixel CE on every layer's prediction.
- **Training:** 8 episodes × 4 targets per step, 1–16 support patches.

**Tabular PFN** (reference, `models/pfn.py`, ~38 M parameters):
- A PFN in the TabPFN-v1 sense: one transformer over rows.
- A row is a pixel: its embedding is bilinearly upsampled from the token grid to 128 × 128 (`data/features.py`;
  only sampled pixels are computed).
- Context rows carry their label; query rows attend to context rows only.
- 256–4,096 context pixels and 2,048 query pixels per episode.

## Evaluation (`06_eval_pfn.py`)

Every method gets the same task:

| Protocol | Support | Targets | Seeds |
|---|---|---|---|
| **P1** few-shot in-scene | k ∈ {1, 4, 16} patches of a val scene | up to 16 other patches of that scene | 5 |
| **P2** global context | 16 train patches covering every class | all val patches | 3 |

- The decoder PFN uses the whole support patches.
- The pixel methods (tabular PFN, kNN with k = 10 and cosine, logistic regression, majority class) use 4,096 support
  pixels: uniform in P1, class-balanced in P2.
- The linear probe and exp 1 ignore the support. P2's targets are the whole val split, so they are directly
  comparable to exp 1.

**Controls** (P1, k = 16):

| Control | What it does | Expected |
|---|---|---|
| Label shuffle | the support's label maps are permuted among its own patches: same scene and class statistics, image–label correspondence broken | mIoU falls to about the class-prior (majority) level; otherwise the model ignores the correspondence |
| Context-size sweep | pixel methods with 256 / 1,024 / 4,096 pixels; k = 1 → 16 for all | mIoU rises with context |
| Feature permutation | evaluation with 5 random permutations | exp-3 model collapses; exp-4 model unaffected |
| Random rotation | evaluation with 2 random orthogonal rotations | stronger proxy for a different encoder |

The feature-permutation control is what makes exp 4 meaningful: if the exp-3 model collapses under it, the shuffle
really removes information that model was using.

**Success:**
- *Exp 3:* clearly above the majority level, at least on par with kNN and logistic regression on the same support,
  and the controls behave as expected.
- *Exp 4:* close to exp 3, still above kNN and logistic regression, and invariant to the permutation.

## Running

All jobs are submitted from the repo root. Logs go to `logs/`; outputs go to `<data_root>/runs/<name>/`.

```bash
sbatch jobs/pack.sbatch                       # done 2026-12-08: <data_root>/packed/
sbatch jobs/seg_frozen.sbatch                 # exp 1a (~2-4 h)
sbatch jobs/seg_finetune.sbatch               # exp 1b
sbatch jobs/extract.sbatch                    # feature cache (~30 min)
# after extract:
sbatch jobs/linear_probe.sbatch
sbatch jobs/pfn.sbatch --model decoder --name smoke_gpu_decoder --steps 200 --eval-every 100   # throughput/memory
sbatch jobs/pfn.sbatch --model decoder --name pfn_decoder                                       # exp 3
sbatch jobs/pfn.sbatch --model decoder --name pfn_decoder_shuffle --shuffle-features            # exp 4
sbatch jobs/pfn.sbatch --model tabular --name pfn_tabular                                       # reference
# after all of them:
sbatch jobs/eval_pfn.sbatch                   # val: <data_root>/runs/report/results_val.{md,json}
sbatch jobs/eval_pfn.sbatch --split test      # once, at the very end
```

**Smoke tests:**
- `<data_root>/packed_test/` holds 300 patches per split.
- `--packed-dir <data_root>/packed_test` runs any script on it.
- Unit tests: `python -m pytest`.
