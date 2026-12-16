# Experiments: frozen TerraMind + PFN on the S2 land-cover data

Written by a Claude agent (Claude Code), 2026-12-08; experiments 5–8 added 2026-12-09, 9a 2026-12-09, 10 and 11
2026-12-11.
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
| 9a | Encoder-agnostic PFN with the feature columns as a set, on the token grid; trained on TerraMind tiny/small/large, base held out | column-set PFN (below) | `12_train_pfn_colset.py` |
| 9a ablations | 9a without the eigenvalue spectrum in the column descriptors (*rank*); with all 3,136 support tokens of k = 16 (*cap*); trained on TerraMind-base alone (*base*) | column-set PFN | `12_train_pfn_colset.py --config configs/pfn_colset_{rank,cap}.yaml` |
| 9b, 9c | *Planned:* 9a + spatial context; + other encoder families | spatial column-set PFN (below) | not implemented yet |
| 10 | A different encoder: AlphaEarth (64-d, 10 m) against TerraMind-base on the same patches, for every encoder-agnostic model, zero-shot | – (below) | `13_extract_aef.py`, `06_eval_pfn.py --packed-dir packed_aef` |
| 11 | A cheaper frozen TabPFN-3.5: classify the token grid and upsample the probabilities; project onto a PCA of the support first | TabPFN-3.5 | `06_eval_pfn.py --tabpfn --tabpfn-grid 14 --tabpfn-pca N` |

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

## Experiment 9: spatial column-set PFN

*Status (2026-12-11): 9a trained and evaluated; results in
[RESULTS.md](RESULTS.md#experiment-9a-column-set-pfn). It works on its training encoders but does not transfer to the
held-out base, so it misses the success criterion below. 9b and 9c are planned. What 9a actually does is under
[9a as implemented](#9a-as-implemented).*

**Why.** Experiments 4–8 show what an encoder-agnostic PFN is missing:
- **A fixed metric caps it at kNN.** Exps 6 and 7 see only cosine similarities (exp 7: similarities to 32 support
  anchors) and end within about 0.01 of the centred kNN. Cosine over all channels weighs every feature direction the
  same, in every task.
- **TabPFN-3.5 learns a metric per task.**
  - It processes each feature column on its own and attends across features and across rows within a feature. So it
    can tell from the support which directions separate the classes of this task.
  - Its columns have no fixed meaning, which is also why it is almost invariant.
  - It leads every trained encoder-agnostic model by 0.02–0.04 at k ≥ 4.
- **A fixed input projection cannot be made basis-free by augmentation** (exps 4 and 5).
- **Spatial context matters, and no encoder-agnostic model has it.**
  - The decoder PFN, which sees whole patches, is the best model at k = 1 and in P2.
  - TabPFN treats pixels as independent rows. That likely explains its weakness at k = 1, where all support pixels
    come from one spatially correlated patch.
- **P2 is partly a domain shift.** Removing the support mean alone raised kNN from 0.350 to 0.387 in P2, and no model
  uses the target scene's own unlabelled statistics.
- **Pixel rows are wasteful.**
  - The pixel embeddings are bilinear upsamplings of a 14 × 14 token grid, so the 16,384 predictions per patch carry
    the information of 196 tokens.
  - This is what makes TabPFN cost 30 GPU-hours at 1/16 of the pixels.

**Idea:** combine TabPFN's per-column core with the decoder PFN's spatial reasoning.
- It works on the token grid, after an exact canonicalisation of the feature basis.
- It is meta-trained on EO episodes from several encoders.
- Unlike exp 7, whose columns were similarities to support anchors, its columns are the canonicalised feature values
  themselves, so information per feature survives.

**Architecture** (`models/pfn_colset.py`, about 15 M parameters):
0. **Canonicalisation** (no parameters):
   - Scale all features by the episode's total variance. A per-channel z-score is not rotation-equivariant.
   - PCA on the support and target tokens gives F' = 64 components. Each component's sign is fixed so that its
     skewness is positive.
   - Each column gets a descriptor: its normalised eigenvalue and rank. Encoders with D < F' get masked padding
     columns.
   - The PCA is fitted on the support plus the target patches of one scene. So a patch's prediction never depends on
     unrelated patches in the same batch; in P2, targets are grouped by scene.
   - Encoders with another token grid are resampled to 14 × 14.
   - **Result:** the input is invariant to any orthogonal change of basis (permutations included), up to PCA's sign
     and degenerate-eigenvalue conventions, and it works for any D.
1. **Column-set stage** (6 layers, width 128). Each token is a row of F' value cells plus one label cell.
   - **Value cell:** an MLP of the value, plus a descriptor embedding, plus a random column ID.
     - The value is normalised with the support's statistics of that column.
     - The column ID is drawn per episode. It lets attention tell columns apart without giving them a fixed meaning.
   - **Label cell:**
     - Support tokens get an embedding of their class fractions over the episode's slots. A token covers about
       9 × 9 pixels, so labels are soft.
     - Target tokens get a learned "unknown" embedding.
   - **Each layer:**
     - attention across the cells of a row (feature interaction and selection);
     - attention across rows within each column (support rows attend to support rows, target rows to support rows
       only);
     - an FFN.
   - **Output per token:** the final label-cell state. It depends on the task, not on the encoder's basis.
2. **Spatial stage** (4 layers, width 256) on the token states:
   - self-attention within each target patch, with 2-D rotary position embeddings (spatial context);
   - attention across the target patches of one scene (transductive: the target scene's unlabelled structure);
   - cross-attention to the support tokens (states and labels);
   - an FFN.
3. **Head:**
   - Class-slot prototypes: the mean support state per slot, refined by one attention layer.
   - Logits: each prototype · each target token state, at 14 × 14.
   - Upsampling: learned 2× steps to 56 × 56, then bilinear to 128 × 128.
   - Optional (ablation): a small conv refiner on the logits and the 12 S2 bands.
4. **Loss:**
   - Pixel cross-entropy + dice over the episode's slots.
   - Deep supervision on the spatial stage.
   - Random slot relabelling and class subsets, as in the decoder PFN.

**Invariance:**
- After step 0, the model never sees the original basis, and no later step indexes a column by position.
- The sign and degeneracy conventions of the PCA are trained over with random sign flips.
- Differences between encoders beyond a rotation (nonlinear maps, different information) are left to training on
  several encoders.

**Cost** (estimates, to be measured in the smoke run):
- A training episode, with up to 1,024 sampled support tokens and 4 target patches, has about 118k cells. TabPFN-3.5
  fits on about 3.1 M cells per task (4,096 × 768).
- At inference a patch is 196 token predictions instead of 16,384 pixels, so full resolution should cost seconds per
  task.

**Training data.** Whole-patch episodes come from the decoder PFN's sampler (`data/episodes.py`):
- scene-local and global episodes, k ∈ [1, 16], 4 target patches, random class subsets and slots;
- each step draws one feature space for all of its episodes.

The feature spaces:
- the cached TerraMind tiny, small, base and large;
- intermediate layers of these (e.g. 4 and 8; to extract) as further feature spaces;
- random orthogonal maps and small random MLPs applied to the features;
- later (9c): 3–5 other encoder families, extracted on the same patches.
  - Candidates in the terratorch registry, to check: Prithvi-EO-2.0, DOFA, SSL4EO models and a DINO-type RGB model.
  - Also AlphaEarth (64-d), where its years overlap.

**Runs:**
- **9a, column-set stage only** (stages 0 and 1 and the head, no spatial stage).
  - Trained on TerraMind tiny, small and large, with base held out, as in 6b and 7b.
  - Answers whether a column-set model meta-trained on EO tasks beats the generic TabPFN-3.5.
- **9b, full model** (with spatial and transductive attention), same data. Ablation: without the attention across
  target patches.
- **9c, more encoder families,** with one whole family held out. The TerraMind sizes share data and objective, so this
  is the real unseen-encoder test.
- **Ablations on the 9b setup:**
  - F' ∈ {32, 64, 128};
  - without the random column IDs;
  - with the S2-band refiner.

The cheap checks without training (TabPFN on PCA token features; separate alignment of support and target) are
skipped. 9a's comparison with TabPFN-3.5 and the F' ablation answer the same questions.

### 9a as implemented

Code: `models/pfn_colset.py`, `scripts/12_train_pfn_colset.py`, `configs/pfn_colset.yaml`, evaluation
`eval/incontext.py: ColSetPFNMethod` (`06_eval_pfn.py --colset-runs`), tests `tests/test_pfn_colset.py`.

- **Model:** stages 0 and 1 and a head, 3.69 M parameters: F' = 64 components, width 192, 8 layers, 6 heads,
  FFN 384, column IDs of 16 Gaussian numbers.
- **Deviations from the design above** (decided while implementing):
  - Values are whitened over support and targets together, not standardised with the support's statistics alone.
    With one support patch, support-only statistics would blow up components that come mostly from the targets.
  - The head is an MLP from the target's final label-cell state to one logit per slot (as in the tabular PFN), not
    class prototypes. It is not slot-equivariant by construction; the random slot relabelling teaches that.
  - No learned upsampling: the 14 × 14 logits are upsampled bilinearly. Learned upsampling with convolutions would
    add spatial context, which belongs to 9b.
  - The PCA sees the targets passed in one call: in P1 one scene's targets, in P2 a chunk of 64 consecutive
    patches (one or two scenes).
  - Training data: the cached last layers of TerraMind tiny, small and large only; intermediate layers and random
    feature maps are left for later.
- **Training:** each step draws one encoder; 8 whole-patch episodes from the decoder PFN's sampler, K ∈ [1, 16]
  support patches and 4 target patches. At most 1,536 support tokens (labelled first) enter the transformer; the PCA
  uses all of them. Each PCA column's sign is flipped with probability 0.1. Loss: pixel cross-entropy + softmax dice
  on the upsampled logits. AdamW lr 1e-4, 2k warmup, cosine, bf16, activation checkpointing, 40k steps. Model
  selection: val P1 k = 4 on tiny, small and large (never base).
- **Cost** (A100, smoke run): PCA 9–80 ms per batch of 8 (D = 192–1,024, float64); 0.74 steps/s, 61 GB peak with
  the three encoders' train features on the GPU (42 GB); one validation round takes 6 s.

**Evaluation:**
- The standard `06_eval_pfn.py` protocols on base val and test.
- Full resolution, and also query stride 4 for the matched comparison with exp 8.
- The usual controls: permutations, rotations, label shuffle, context size.

**Success** on the held-out encoder (base in 9a and 9b, the held-out family in 9c):
- at least +0.03 over the frozen TabPFN-3.5 at every k and in P2;
- permutations and rotations within 0.005 of the identity;
- label shuffle down to about the majority level.

Reference window at k = 4: 0.591 (TabPFN-3.5) to 0.70 (TerraMind-specific PFNs).

**Risks:**
- Part of the P2 gap (0.41 vs 0.70) is prior knowledge of one encoder's feature space, which no encoder-agnostic model
  can have. Only part of it can close.
- PCA on a single support patch is noisy. Fitting it on the support and the targets helps.
- Extracting other encoder families is the main engineering cost of 9c.
- TabPFN-3.5's licence restricts training on its outputs. So it is only a comparison here, never a teacher or an
  initialisation.

### 9a ablations (2026-12-11)

9a works on its training encoders but loses 0.04–0.07 on the held-out base, and gains little beyond 8 support
patches ([RESULTS.md](RESULTS.md#experiment-9a-column-set-pfn)). Three runs, each with one change from 9a and
otherwise the same data, steps and selection:

| run | change | question |
|---|---|---|
| `pfn_colset_multi_rank` | column descriptors without the log variance share (`col_desc: rank`) | Does the eigenvalue spectrum tie it to its training encoders? |
| `pfn_colset_multi_cap` | at most 3,136 support tokens instead of 1,536, i.e. all of k = 16; 2 micro-batches of 4 episodes per step (8 at once runs out of memory) | Does it gain from k = 16 once it has seen that much support? |
| `pfn_colset` | trained and selected on TerraMind-base alone | How much does holding base out cost (in-distribution reference, as 6a and 7a)? |

They are evaluated like 9a: base val and test, and the in-training tasks on every encoder. Results (2026-12-15):
[RESULTS.md](RESULTS.md#9a-ablations-run-2026-12-11-to-12-evaluated-2026-12-15).

## Experiment 10: a different encoder (AlphaEarth)

*Status (2026-12-11): done; results in [RESULTS.md](RESULTS.md#experiment-10-a-different-encoder-alphaearth). The
frozen TabPFN-3.5 stays the best encoder-agnostic model in-scene, but logistic regression comes within 0.02 of it and
is best with a global support. The trained encoder-agnostic PFNs (6, 7, 9a) fall to the level of kNN or below.*

So far "unseen encoder" has meant another TerraMind size: same data, same pretraining. AlphaEarth Foundations (AEF;
64-d annual embeddings at 10 m, from Google) differs in architecture, inputs (many sensors, a whole year) and
objective. Every encoder-agnostic model is applied to it unchanged, without training on it.

**Data** (`13_extract_aef.py`):
- AEF exists for the 2024–2025 scenes only: 154 of 395 train scenes (27,149 patches), 17 of 45 val scenes (3,106) and
  2 of 8 test scenes (378). The study uses val; test is too small.
- `packed_aef/` is the packed subset of these patches with its own row numbers. `features_aef/` holds, for the same
  rows, AEF and a copy of the TerraMind-base cache. So both encoders get **identical tasks** (P1 support draws, P2
  support, targets).
- AEF is dequantised and averaged over 2 × 2 pixels to a 64 × 64 grid per patch (20 m). The pixel methods upsample it
  bilinearly to 128 × 128, as they do TerraMind's 14 × 14 grid. The native 128 × 128 grid would need 57 GB of train
  features on the GPU during evaluation. The column-set PFN area-pools it further to its 14 × 14 grid.
- Pixels where AEF has no data would be set to "ignore" in the labels; there are none in these scenes.

**Methods:** everything that needs no training on the encoder:
- the similarity PFNs 6a and 6b, the anchor PFNs 7a and 7b, the column-set PFN 9a;
- the frozen TabPFN-3.5;
- centred kNN, kNN, logistic regression, majority class.

On TerraMind-base the encoder-specific tabular and decoder PFNs are added as references. Every method runs at query
stride 4 (as in exp 8), so that TabPFN-3.5 fits in the budget.

**Question:** does the ranking of the encoder-agnostic models, and their lead over the centred kNN, hold on AEF?

## Experiment 11: a cheaper frozen TabPFN-3.5

The frozen TabPFN-3.5 (exp 8) is the best encoder-agnostic model with 4 or more support patches, but it is slow:
about 32 s per val P1 task at query stride 4, 30 GPU-hours for the exp-8 evaluation, and about 20 GPU-days at full
resolution. Two changes, neither of which trains anything:
- **Token-grid queries** (`--tabpfn-grid 14`). TerraMind's pixel embeddings are bilinear upsamplings of its 14 × 14
  token grid. So TabPFN classifies the 196 tokens of each target, and the class probabilities are upsampled
  bilinearly to 128 × 128 before the argmax. That is 5 × fewer queries than stride 4 (1,024 per target) and 84 ×
  fewer than full resolution. The support stays the same 4,096 pixels.
- **Support PCA** (`--tabpfn-pca N`). Support and targets are projected onto the first N principal directions of the
  task's 4,096 support pixels, each sign fixed by the skewness of the support, before TabPFN. Its cost grows with the
  number of features (exp 10: 8 × faster on 64-d AlphaEarth than on 768-d TerraMind-base). The projection also makes
  the method invariant to any orthogonal map of the features, up to rounding.

**Variants** (val, TerraMind-base, the tasks of exp 8; P1 k = 1/4/16 with 5 seeds, P2 with 3 seeds):

| name | queries | features |
|---|---|---|
| `tabpfn_3.5` (exp 8, reference) | pixels at stride 4 | 768 |
| `tabpfn_3.5_s4_pca64` | pixels at stride 4 | PCA 64 |
| `tabpfn_3.5_g14` | 14 × 14 tokens | 768 |
| `tabpfn_3.5_g14_pca{32,64,128}` | 14 × 14 tokens | PCA 32 / 64 / 128 |

The other methods run at full resolution in the same jobs. The controls (permutations, rotations, label shuffle) and
the test split are run for the variant chosen on val.

**Question:** how much of exp 8's accuracy is kept at what cost? Target: seconds per P1 task, at most 0.01 below
exp 8.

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
# exp 9a (2026-12-09): column-set PFN, base held out
sbatch jobs/pfn_colset.sbatch --name pfn_colset_multi \
    --encoders terramind_v1_tiny terramind_v1_small terramind_v1_large
sbatch jobs/eval_pfn.sbatch --split val --out report_exp9a --decoder-runs --tabular-run pfn_tabular --linear-probe= \
    --seg-runs --similarity-runs pfn_similarity_multi --colset-runs pfn_colset_multi     # also --split test
# exp 9a on its training encoders (2026-12-11); P1 and P2 as separate jobs, then merged
for e in tiny small large; do
  C="--features-dir <data_root>/features/terramind_v1_$e --decoder-runs --tabular-run= --linear-probe= --seg-runs
     --colset-runs pfn_colset_multi"
  sbatch jobs/eval_pfn.sbatch --split val --out report_exp9a_$e --sections P1 --ks 1 4 8 16 $C
  sbatch jobs/eval_pfn.sbatch --split val --out report_exp9a_${e}_p2 --sections P2 $C
done
python scripts/11_merge_results.py --out report_exp9a_$e --split val report_exp9a_$e report_exp9a_${e}_p2   # per e
# 9a ablations (2026-12-11)
E="--encoders terramind_v1_tiny terramind_v1_small terramind_v1_large"
sbatch jobs/pfn_colset.sbatch --config configs/pfn_colset_rank.yaml --name pfn_colset_multi_rank $E
sbatch --time=72:00:00 jobs/pfn_colset.sbatch --config configs/pfn_colset_cap.yaml --name pfn_colset_multi_cap $E
sbatch jobs/pfn_colset.sbatch --name pfn_colset --encoders terramind_v1_base
# their evaluation on base, with 9a itself as the reference (2026-12-15)
R='--decoder-runs --tabular-run= --linear-probe= --seg-runs
   --colset-runs pfn_colset_multi pfn_colset_multi_rank pfn_colset_multi_cap pfn_colset'
sbatch --time=16:00:00 jobs/eval_pfn.sbatch --split val --out report_exp9a_abl $R      # also --split test
```

```bash
# exp 11 (2026-12-15): cheaper frozen TabPFN-3.5, val P1 + P2, one job per variant
C='--split val --sections P1 P2 --decoder-runs --tabular-run= --linear-probe= --seg-runs --tabpfn
   --tabpfn-kw {"fit_mode":"fit_with_cache"}'
sbatch --time=16:00:00 jobs/eval_pfn.sbatch $C --out report_exp11_s4_pca64 --tabpfn-name tabpfn_3.5_s4_pca64 \
    --tabpfn-pca 64 --query-stride 4 --similarity-runs pfn_similarity
sbatch --time=16:00:00 jobs/eval_pfn.sbatch $C --out report_exp11_g14 --tabpfn-name tabpfn_3.5_g14 --tabpfn-grid 14
sbatch --time=16:00:00 jobs/eval_pfn.sbatch $C --out report_exp11_g14_pca64 --tabpfn-name tabpfn_3.5_g14_pca64 \
    --tabpfn-grid 14 --tabpfn-pca 64 --similarity-runs pfn_similarity                    # also pca32, pca128 (no sim)
# the chosen variant g14_pca64 (2026-12-16): val sweep + controls, and test
G='--decoder-runs --tabular-run= --linear-probe= --seg-runs --similarity-runs pfn_similarity --tabpfn
   --tabpfn-kw {"fit_mode":"fit_with_cache"} --tabpfn-name tabpfn_3.5_g14_pca64 --tabpfn-grid 14 --tabpfn-pca 64'
sbatch --time=04:00:00 jobs/eval_pfn.sbatch --split val --sections sweep controls --out report_exp11_g14_pca64_ctrl $G
sbatch --time=04:00:00 jobs/eval_pfn.sbatch --split test --out report_exp11_g14_pca64_test $G
```

```bash
# exp 10 (2026-12-11): AlphaEarth vs TerraMind-base on the same patches (val, query stride 4)
sbatch jobs/extract_aef.sbatch                       # packed_aef/, features_aef/{alphaearth,terramind_v1_base}/
C='--split val --packed-dir <data_root>/packed_aef --linear-probe= --seg-runs --similarity-runs pfn_similarity
   pfn_similarity_multi --anchor-runs pfn_anchor pfn_anchor_multi --colset-runs pfn_colset_multi --tabpfn
   --tabpfn-kw {"fit_mode":"fit_with_cache"} --query-stride 4'
A="$C --features-dir <data_root>/features_aef/alphaearth --decoder-runs --tabular-run="
T="$C --features-dir <data_root>/features_aef/terramind_v1_base --decoder-runs pfn_decoder --tabular-run pfn_tabular"
sbatch --time=16:00:00 jobs/eval_pfn.sbatch --out report_aef_ae_p1 --sections P1 $A     # p2: --sections P2; ctrl: controls
sbatch --time=16:00:00 jobs/eval_pfn.sbatch --out report_aef_tm_p1k1 --sections P1 --ks 1 $T   # also k=4, 16; P2 per
                                                     # seed (--p2-seeds 0 ...); controls --control-kinds identity label_shuffle
python scripts/11_merge_results.py --out report_aef_ae --split val report_aef_ae_{p1,p2,ctrl}
python scripts/11_merge_results.py --out report_aef_tm --split val report_aef_tm_{p1k1,p1k4,p1k16,p2s0,p2s1,p2s2,ctrl}
```

**Smoke tests:**
- `<data_root>/packed_test/` holds 300 patches per split.
- `--packed-dir <data_root>/packed_test` runs any script on it.
- Unit tests: `python -m pytest`.
