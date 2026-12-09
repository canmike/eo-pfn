# Experiments: frozen TerraMind + PFN on the S2 land-cover data

Written by a Claude agent (Claude Code), 2026-12-08; experiments 5–8 added 2026-12-09.
Results: [RESULTS.md](RESULTS.md).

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
| 5 | Same, embedding vectors rotated per episode (instead of shuffled) | decoder PFN | `05_train_pfn.py --model decoder --feature-transform rotation` |
| 6a | Pixel-level PFN that sees only cosine similarities, TerraMind-base | similarity PFN (below) | `09_train_pfn_similarity.py` |
| 6b | Same, trained on TerraMind tiny/small/large, evaluated on held-out base | similarity PFN | `09_train_pfn_similarity.py --encoders ...` |
| 7a | Axial transformer over pixels × support anchors with class tokens, TerraMind-base | anchor PFN (below) | `09_train_pfn_similarity.py --model anchor` |
| 7b | Same, trained on TerraMind tiny/small/large, evaluated on held-out base | anchor PFN | `09_train_pfn_similarity.py --model anchor --encoders ...` |
| 2 (ref.) | Pixel-level in-context reference, our own TabPFN-v1-style model trained on TerraMind-base | tabular PFN | `05_train_pfn.py --model tabular` |
| 8 | Off-the-shelf, frozen TabPFN-3.5 (Prior Labs), never trained on our data | TabPFN-3.5 (below) | `06_eval_pfn.py --tabpfn` |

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

Each episode's features are z-scored with the support's statistics. Before that, an optional random transform per
episode is applied to support and targets alike (`--feature-transform`):
- `permutation` (exp 4, alias `--shuffle-features`): one random permutation of the 768 dims;
- `rotation` (exp 5): one Haar-random orthogonal 768 × 768 rotation of every embedding vector (QR of a Gaussian
  matrix with the sign fix), computed in float32. A permutation is a special case of a rotation, so exp 5 asks the
  model to work in any orthonormal basis, not only in a reordered TerraMind basis. Distances and inner products
  between embeddings are unchanged; the per-dim z-score that follows does not commute with the rotation.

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

## Experiment 6: similarity PFN (`models/pfn_similarity.py`, 3,457 parameters)

A pixel-level head for embeddings of different encoders. Within an episode, support and query pixels come from one
frozen encoder checkpoint; the head receives only cosine similarities and support labels, so its parameters are
shared across checkpoints (of any embedding width) and classes.
1. **Pixel embeddings:** bilinearly upsampled token grid at the sampled pixels, minus the support mean, L2-normalised.
   No per-channel z-scoring, which would break rotation invariance.
2. **Support reliability** from K_SS: for each support pixel, the max and mean top-8 similarity to same-class and to
   other-class pixels. The pixel's own patch is excluded when the support has other patches; in one-patch episodes
   only the pixel itself. Statistics without candidates are masked (value 0, availability flag 0).
3. **Query-class matching** from K_qS: per class, the 16 most similar support pixels of that class (or all, if
   fewer). Each match (cosine, 4 statistics, 2 flags) → shared MLP 7 → 32 → 32; mean and max over matches → 64-d.
4. **Prediction:** the 64-d descriptor plus the strongest similarity to a competing class → shared MLP 65 → 32 → 1,
   added to the log of the Laplace-smoothed (α = 1) cosine-kNN vote over 10 neighbours. The last layer starts at
   zero, so the untrained head *is* the matched kNN. Softmax over the episode's classes, pixel cross-entropy.

**Invariance:** a rotation or permutation applied to support and queries alike leaves every cosine unchanged, so the
predictions are invariant up to float precision and neighbour ties (tested in `tests/test_pfn_similarity.py`;
similarities are computed in float32 without TF32 or autocast).

**Training:** the tabular PFN's episodes (256–4,096 support pixels, 2,048 query pixels, 70 % scene-local),
16 episodes per step, 20k steps, AdamW lr 1e-3. Each step draws one checkpoint for all of its episodes.
- **6a:** TerraMind-base only. Directly comparable with exps 3–5 and the tabular PFN.
- **6b:** TerraMind v1 tiny (192-d), small (384-d) and large (1024-d); **base (768-d) is held out**, so the
  standard evaluation on base features is the held-out-checkpoint test, and all existing base numbers stay
  comparable. Model selection uses val tasks of the training checkpoints only.

**Evaluation:** `06_eval_pfn.py --similarity-runs ...` adds the similarity PFNs and the matched baseline
`knn_centered`: cosine kNN with identical preprocessing and identical support pixels. The permutation and
rotation controls should leave the similarity PFNs unchanged.

## Experiment 7: anchor PFN (`models/pfn_anchor.py`, 13.6 M parameters)

One transformer pass per episode: one row per pixel, one column per support anchor, and one temporary token per
class observed in the support. The anchors remove the dependence on encoder channels; the class tokens give a
variable number of outputs and learn what each class means from its labelled examples.
1. **Input:** pixel embeddings as in experiment 6 (upsampled, minus the support mean, L2-normalised). A = 32 anchors
   come from the labelled support, spread over the observed classes: round-robin over classes, random within a
   class. Pixel i is represented by T_ia = z_i · z_a. A shared MLP 1 → 256 → 256 maps each scalar to a token, and a
   learned [PIXEL] token is appended, giving 33 tokens per row.
2. **12 blocks** (width 256, 8 heads, pre-LayerNorm, residuals), each with four operations:
   - *attention across anchors:* within a row;
   - *attention across pixels:* within a column; support rows attend to support rows, query rows to support rows;
   - *FFN* 256 → 1024 → 256 (GELU) on every token;
   - *class-token update:* per observed class, the mean LN([PIXEL]) of its support members, projected
     (256 → 256), is added to each member's [PIXEL] state. This is the only way labels enter.
3. **Variable-way output:** logit(q, c) = (W_q h_q) · (W_c u_c) / √256, with the final query [PIXEL] state and the
   last block's class tokens; softmax over the support's classes, pixel cross-entropy.

Support states never depend on queries, so evaluation caches each block's column keys/values and processes the
16,384 pixels of a target patch in chunks of 2,048.

**Invariance:** for a fixed anchor selection, every input is unchanged by a channel permutation or rotation applied
to support and queries alike (tested; similarities in float32). At evaluation, anchors come from a seeded generator,
so the controls use the same anchors.

**Training:** the tabular PFN's episodes with 256 query pixels and a support of 256–4,096 pixels (log-uniform per
step, so it covers the 4,096 support pixels of the evaluation). Episodes per step: min(8, 4,096 // (support +
query)), at least 1. AdamW lr 1e-4, warmup 2k, cosine, bf16.
- **7a:** TerraMind-base only.
- **7b:** TerraMind v1 tiny, small and large, with base held out, as in 6b.

## Experiment 8: frozen, pretrained TabPFN-3.5 (`eval/incontext.py: TabPFNMethod`)

TabPFN-3.5 is Prior Labs' tabular foundation model, the default checkpoint of the `tabpfn` package (10.3.0):
`tabpfn-v3.5-20260909.safetensors`, kept in `<data_root>/models/tabpfn/`.
- **Pretraining:** synthetic tabular tasks only. It has never seen TerraMind features or our labels.
- **Use here:** it is used frozen, as a pure in-context learner. There is no fine-tuning and no meta-training on our
  episodes.
- **Why it matters:** this is the "frozen TabPFN on TerraMind features" baseline. It is encoder-agnostic in the sense
  that nothing in it is trained on a particular encoder, but it is not exactly invariant to rotations, because it
  processes features column by column.

**How it is used:** the same as every other pixel method.
- Per task, `TabPFNClassifier` is fitted on the same 4,096 support pixels (raw upsampled embeddings, class ids), then
  predicts every pixel of every target patch.
- Preprocessing and ensembling are TabPFN's own; package defaults apply unless the run says otherwise.
- The task seed is its `random_state`. A support with a single class predicts that class.

**Cost and the query stride:**
- TabPFN-3.5 is slow at this scale. Each task costs about 7 s to fit on the 4,096 × 768 support, then predicts about
  500–650 pixels/s on an A100. Package defaults with `fit_mode="fit_with_cache"` give the same predictions faster.
- At full resolution, the protocol's ~770 M target pixels would take about 20 GPU-days. At stride 4 the whole
  evaluation (val and test) took 30 GPU-hours.
- So experiment 8 predicts the centre pixel of every 4 × 4 block of each target (`--query-stride 4`, 1,024 predictions
  per patch). Each block takes that pixel's class, and the score is computed on all pixels as usual.
- The embeddings are bilinear upsamplings of a 14 × 14 grid (one token per ~9 pixels), so this mostly costs accuracy
  at class boundaries.
- For a matched comparison, every pixel method in the exp-8 report uses the same stride on the same tasks: tabular PFN,
  similarity PFN 6a, anchor PFN 7a, kNN, centred kNN, logistic regression and majority class.
- The evaluation is split into parallel jobs (P1 per k, P2 per seed, sweep, two control groups, test), merged with
  `scripts/11_merge_results.py`.

**Licence:** the TabPFN-3.5 weights are under the TabPFN-3.5 Non-Commercial License (Prior Labs GmbH). They may be
used for research and internal evaluation only; the licence also restricts using the outputs to train or distill
other models. The weights are not part of this repository.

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
sbatch jobs/pfn.sbatch --model decoder --name pfn_decoder_rotate --feature-transform rotation   # exp 5
sbatch jobs/pfn.sbatch --model tabular --name pfn_tabular                                       # reference
# after all of them:
sbatch jobs/eval_pfn.sbatch                   # val: <data_root>/runs/report/results_val.{md,json}
sbatch jobs/eval_pfn.sbatch --split test      # once, at the very end
# exp 5 (2026-12-09): the same evaluation with all three decoder PFNs, written to runs/report_exp5/
sbatch jobs/eval_pfn.sbatch --split val --out report_exp5
sbatch jobs/eval_pfn.sbatch --split test --out report_exp5
# exp 6 (2026-12-09): feature caches of the other TerraMind sizes, then the similarity PFNs
sbatch jobs/extract.sbatch --encoder terramind_v1_tiny      # also _small, _large
sbatch jobs/pfn_similarity.sbatch --name pfn_similarity                                         # 6a
sbatch jobs/pfn_similarity.sbatch --name pfn_similarity_multi \
    --encoders terramind_v1_tiny terramind_v1_small terramind_v1_large                          # 6b
sbatch jobs/eval_pfn.sbatch --split val --out report_exp6 --decoder-runs \
    --similarity-runs pfn_similarity pfn_similarity_multi                                       # also --split test
sbatch jobs/eval_pfn.sbatch --split val --out report_exp6_tiny \
    --features-dir <data_root>/features/terramind_v1_tiny --decoder-runs --tabular-run= --linear-probe= --seg-runs \
    --similarity-runs pfn_similarity pfn_similarity_multi                                       # also _small, _large
# exp 7 (2026-12-09)
sbatch jobs/pfn_similarity.sbatch --model anchor --name pfn_anchor                             # 7a
sbatch jobs/pfn_similarity.sbatch --model anchor --name pfn_anchor_multi \
    --encoders terramind_v1_tiny terramind_v1_small terramind_v1_large                          # 7b
# one job per model: P2 runs the 13.6M-parameter model over every val patch (~6-7 h per model)
sbatch --time=16:00:00 jobs/eval_pfn.sbatch --split val --out report_exp7a --decoder-runs --tabular-run= \
    --anchor-runs pfn_anchor                                                                    # also --split test
sbatch --time=16:00:00 jobs/eval_pfn.sbatch --split val --out report_exp7b --decoder-runs --tabular-run= \
    --anchor-runs pfn_anchor_multi                                                              # also --split test
```

```bash
# exp 8 (2026-12-09): frozen TabPFN-3.5. Weights once, on a login node (no login needed; non-commercial licence):
#   <data_root>/models/tabpfn/tabpfn-v3.5-20260909.safetensors from huggingface.co/Prior-Labs/tabpfn_3_5
sbatch jobs/bench_tabpfn.sbatch --tasks 3 --targets 2 --query-stride 4     # throughput of TabPFN configurations
C='--decoder-runs --tabular-run pfn_tabular --linear-probe= --seg-runs --similarity-runs pfn_similarity
   --anchor-runs pfn_anchor --tabpfn --tabpfn-kw {"fit_mode":"fit_with_cache"} --query-stride 4'
sbatch --time=16:00:00 jobs/eval_pfn.sbatch --split val --out report_exp8_val_p1k1 --sections P1 --ks 1 $C  # k=4, 16
sbatch --time=16:00:00 jobs/eval_pfn.sbatch --split val --out report_exp8_val_p2s0 --sections P2 --p2-seeds 0 $C  # 1, 2
sbatch --time=16:00:00 jobs/eval_pfn.sbatch --split val --out report_exp8_val_sweep --sections sweep $C
sbatch --time=16:00:00 jobs/eval_pfn.sbatch --split val --out report_exp8_val_ctrlA --sections controls \
    --control-kinds identity label_shuffle rotation $C                     # ctrlB: --control-kinds permutation
sbatch --time=16:00:00 jobs/eval_pfn.sbatch --split test --out report_exp8_test $C
python scripts/11_merge_results.py --out report_exp8 --split val report_exp8_val_{p1k1,p1k4,p1k16,p2s0,p2s1,p2s2,sweep,ctrlA,ctrlB}
cp <data_root>/runs/report_exp8_test/results_test.* <data_root>/runs/report_exp8/       # test ran as one job
```

**Smoke tests:**
- `<data_root>/packed_test/` holds 300 patches per split.
- `--packed-dir <data_root>/packed_test` runs any script on it.
- Unit tests: `python -m pytest`.
