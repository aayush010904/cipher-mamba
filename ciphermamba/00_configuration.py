"""Code extracted verbatim from the final supervised-B seed-1 notebook.

Run through ../run_project.py to preserve notebook shared-state semantics.
"""

# %% Notebook cell 3
STRATEGY = "all"
# Options:
#   "unsupervised_A"  "unsupervised_B"  "supervised_A"  "supervised_B"
#   "all"  -> runs the four strategies (unsupervised ones first so supervised runs reuse their checkpoints)

# SEEDS = [0, 1, 2]
SEEDS = [0, 1, 2]                # Three independent training seeds for aggregate results.
BUDGET = "full"                   # "full" | "fast" (≈40% of the epochs) | "smoke" (synthetic data, CPU-friendly pipeline test)
RUN_TRANSFORMER_BASELINE = True   # EViT-style Transformer with identical data/splits/losses/schedule/seeds
RUN_ABLATIONS = False             # section 15 (single seed, no refit) — several hours on a T4
ABLATION_NAMES = None             # None = all applicable; or e.g. ["scan_row", "no_huffman"]
RUN_SCALING_BENCH = False         # section 16: latency/memory of Mamba vs attention for long token sequences

SUP_INIT_FROM_UNSUP = True        # supervised_X starts from the unsupervised_X checkpoint (trained automatically if missing)
REFIT_ON_TRAIN_POOL = True        # supervised: select epoch on fit/val, then retrain on fit+val for that many epochs
USE_AQE = True                    # also report αQE (alpha query expansion) — separate column, tuned on validation

DATA_DIR = None                   # None = auto-discover under /kaggle/input; or the folder that contains features/
PREVIOUS_OUTPUT_DIR = None        # e.g. "/kaggle/input/<this-notebook-output>/ciphermamba_v2" to reuse earlier sessions' work
MAX_SESSION_HOURS = 11.5          # stop cleanly (checkpoint saved) before Kaggle's 12 h limit
ALLOW_TORCH_MAMBA_FALLBACK = False  # pure-PyTorch Mamba if mamba-ssm cannot be installed (correct but very slow)

SPLIT_SEED = 31415                # protocol-B split identical to the previous notebooks (comparable to the 0.5706 run)
CLASS_SPLIT_SEED = 27182          # protocol-A class split (70 train / 30 test classes, 10 of the 70 used for validation)
CFG_OVERRIDES = {}                # e.g. {"s_lr": 3e-4, "scan": "row_bi"} applied to the main model (and the Transformer baseline)

EVIT_BASELINES = {'unsupervised_A': 0.476, 'unsupervised_B': 0.323, 'supervised_A': 0.568, 'supervised_B': 0.750}
STRATEGIES = ['unsupervised_A', 'unsupervised_B', 'supervised_A', 'supervised_B']
assert STRATEGY in STRATEGIES + ['all'], STRATEGY
assert BUDGET in ('full', 'fast', 'smoke'), BUDGET
RUN_LIST = ['unsupervised_A', 'supervised_A', 'unsupervised_B', 'supervised_B'] if STRATEGY == 'all' else [STRATEGY]
print({'run': RUN_LIST, 'seeds': SEEDS, 'budget': BUDGET, 'transformer_baseline': RUN_TRANSFORMER_BASELINE, 'ablations': RUN_ABLATIONS})
