# CipherMamba

**Cross-scan state-space learning for image retrieval from JPEG-style encrypted-image features.**

CipherMamba studies content-based retrieval where the model receives numerical descriptors derived from a keyed, JPEG-style transformed image stream, rather than RGB pixels. The feature-learning workflow combines local coefficient-length tokens with a global Huffman-symbol histogram and evaluates both open-set and closed-set retrieval.

> The project describes its owner-side transform as JPEG-style keyed coefficient/block permutation. It does not establish semantic security or the guarantees of modern authenticated encryption. The retrieval model consumes derived numerical features, not plaintext pixels or the stored bitstream itself.

## Results

The table reports three-seed mean and sample standard deviation under the **EViT released-evaluator mAP@100** convention. This is the metric used for the comparison with the published EViT values. Those references are cited paper results, not paired reruns.

| Protocol | Training | CipherMamba mAP@100 (seed 0 / 1 / 2) | Mean ± SD | EViT reference | Difference |
|---|---|---|---:|---:|---:|
| A (open-set) | MoCo, unsupervised | 0.5572 / 0.5512 / 0.5329 | **0.5471 ± 0.0127** | 0.476 | +0.0711 |
| A (open-set) | ArcFace + SupCon | 0.6254 / 0.6158 / 0.6130 | **0.6180 ± 0.0065** | 0.568 | +0.0500 |
| B (closed-set) | MoCo, unsupervised | 0.3342 / 0.3277 / 0.3238 | **0.3286 ± 0.0052** | 0.323 | +0.0056 |
| B (closed-set) | ArcFace + SupCon | 0.6887 / 0.6777 / 0.6882 | **0.6849 ± 0.0062** | 0.750 | −0.0651 |

CipherMamba's mean is above the cited reference in three of the four settings. In supervised B, the mean is 0.6849 versus 0.750 (91.3% of the reference). These are descriptive three-seed results; they do not establish statistical significance against external paper scores. The 95% intervals in the experimental log are imprecise with three seeds.

The experiment log also reports a separate strict selected-descriptor test mAP@100: 0.2537 (A unsupervised), 0.3153 (A supervised), 0.1811 (B unsupervised), and 0.5897 (B supervised). **Do not mix these values with the EViT released-evaluator values above.** The evaluators use different AP normalization conventions. Top-k-normalized mAP, P@10, and optional αQE are also separate metrics.

## Method

### Encrypted-feature preparation

Images are resized to 128 × 192, converted to YCbCr, divided into 8 × 8 blocks, keyed-permuted per component, DCT transformed, quantized, and JPEG-style entropy coded. The model inputs are derived from the resulting representation:

- **Local:** 384 tokens per image, each with 128 coefficient-magnitude bit-length features, laid out as a 16 × 24 sequence.
- **Global:** a 522-bin histogram of DC/AC Huffman symbol counts.

The local token order has weak spatial-neighbor similarity in the recorded diagnostics. The sequence arrangement is retained as the model input, while scan direction and token-order augmentation are treated as modeling choices rather than evidence of natural image locality.

### Retrieval encoder

The primary model projects local tokens and the global histogram into a shared representation, fuses the branches, and produces a 256-dimensional retrieval embedding. Its four-layer Mamba-style encoder uses state size 16, convolution width 4, expansion 2, and a `cross4` scan: four traversal directions are encoded, mapped back to canonical token order, and averaged. The main configuration uses unshared scan parameters, positional embeddings, late fusion, mean pooling, and a batch-normalized head.

### Training and evaluation

- **Unsupervised:** MoCo with two augmented feature views, a momentum encoder, symmetric InfoNCE, and a 4096-entry negative queue.
- **Supervised:** MoCo initialization followed by ArcFace plus supervised contrastive loss. A fit/validation phase selects the checkpoint, training duration, and descriptor; refitting then uses fit plus validation before one held-out test evaluation.
- **Protocol A:** open-set split with 70 training classes and 30 disjoint unseen test classes; 10 of the training classes support validation.
- **Protocol B:** closed-set split over 100 classes, with 70 training and 30 test images per class; 10 training images per class support validation.
- **Test gallery:** 3,000 images in each protocol; each image queries the other test images with itself excluded.

Transforms and descriptor choices are selected on validation data. Standardization uses training-pool statistics. Unsupervised training steps do not receive labels, and test labels are reserved for final metric calculation.

## Project layout

```text
src/
├── README.md
├── requirements.txt
├── run_project.py
├── prepare_corel10k_evit.py
├── notebook/
│   └── ciphermamba_research.ipynb
├── ciphermamba/                 # extracted notebook code, organized by stage
├── encryption/                  # owner encryption and JPEG helpers
├── feature_extraction/          # local and global encrypted-stream descriptors
└── retrieval_model/              # repository EViT retrieval implementation
```

The research notebook defines its training model inline. `ciphermamba/` contains its extracted source sections, executed in notebook order by `run_project.py` to preserve the notebook's shared state. `retrieval_model/` is the repository's separate EViT-style training implementation.

## Getting started

### Requirements

Use a CUDA-enabled environment for full training. The notebook setup targets PyTorch 2.6.0 with CUDA 12.4, `mamba-ssm` 2.2.4, `causal-conv1d` 1.5.0.post8, and Transformers 4.57.1. It installs/checks these components in the environment setup cells. Install the general Python dependencies with:

```bash
pip install -r requirements.txt
```

### Prepare or attach the feature bundle

The experiments use the **Corel-10K** image collection: 10,000 images across 100 categories. The raw dataset copy in this repository is from [`gabrieldgf4/corel-10k-dataset`](https://github.com/gabrieldgf4/corel-10k-dataset); cite Liu et al. (2011) when using the collection. The prepared encrypted-feature bundle used by the notebooks was distributed separately on [Kaggle](https://www.kaggle.com/datasets/aayushchauhan019/corel-10k-encrypted-features) (the experiment logs identify the `cipher-mamba/corel10k_processed` bundle). The complete processed bundle is not included in `src`. The notebook expects a prepared bundle containing:

```text
features/
├── difffeature_matrix.npy   # N × 384 × 128
├── huffman_feature.npy      # N × 522
├── labels.npy
└── classes.json
```

Use `prepare_corel10k_evit.py` to prepare encrypted features from an image-per-class dataset; run `python prepare_corel10k_evit.py --help` for options. Alternatively, attach the existing feature bundle and set `DATA_DIR` in the notebook configuration cell.

Secret keys generated during preparation are sensitive. Keep them separate from training inputs and do not publish them.

### Run the notebook

Open [`notebook/ciphermamba_research.ipynb`](notebook/ciphermamba_research.ipynb) in Jupyter or Kaggle, select a CUDA GPU, attach the prepared feature bundle, then run cells from top to bottom. Its default configuration runs all four protocol/training conditions over seeds 0, 1, and 2; edit `STRATEGY`, `SEEDS`, and `DATA_DIR` in the configuration cell for a smaller or targeted run. Results and checkpoints are saved under the notebook's configured output directory.

The notebook is a clean template: all cell outputs and execution counts have been cleared. The measured results are summarized above.


## References

1. **Dataset.** G.-H. Liu, Z.-Y. Li, L. Zhang, and Y. Xu, “Image retrieval based on micro-structure descriptor,” *Pattern Recognition*, vol. 44, no. 9, pp. 2123–2133, 2011. [DOI: 10.1016/j.patcog.2011.02.003](https://doi.org/10.1016/j.patcog.2011.02.003). Dataset repository: [gabrieldgf4/corel-10k-dataset](https://github.com/gabrieldgf4/corel-10k-dataset).
2. **EViT method and published reference scores.** Q. Feng, P. Li, Z. Lu, C. Li, Z. Wang, Z. Liu, C. Duan, and F. Huang, “EViT: Privacy-Preserving Image Retrieval via Encrypted Vision Transformer in Cloud Computing,” *IEEE Transactions on Circuits and Systems for Video Technology*, vol. 34, no. 8, pp. 7467–7483, 2024. [DOI: 10.1109/TCSVT.2024.3370668](https://doi.org/10.1109/TCSVT.2024.3370668), [arXiv:2208.14657](https://arxiv.org/abs/2208.14657), [official implementation](https://github.com/onlinehuazai/EViT). The EViT numbers in the results table are cited paper references, not a paired rerun in this project.

The README's dataset download page is a third-party dataset mirror. Review its terms and the dataset provenance before redistribution or commercial use.

## Reproducibility and limitations

The three seeds measure training randomness over the fixed prepared feature bundle; encryption uses fresh randomness during preprocessing. The exact feature bundle is external and should be versioned or checksummed for reproducibility. Protocol A and B represent different generalization settings and should not be treated as equal-difficulty benchmarks. Ablation exports contain no completed ablation rows, and the optional long-sequence scaling section has no consolidated numeric results. Parameter counts and timing fields vary by artifact and should be audited before making efficiency claims.

This README summarizes the project method, research motivation, metrics, results, references, and known limitations for use as a standalone project overview.
