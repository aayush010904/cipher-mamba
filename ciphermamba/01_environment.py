"""Code extracted verbatim from the final supervised-B seed-1 notebook.

Run through ../run_project.py to preserve notebook shared-state semantics.
"""

# %% Notebook cell 5
import subprocess, sys, shutil, importlib.metadata as md
from pathlib import Path

def _ver(p):
    try: return md.version(p)
    except md.PackageNotFoundError: return None
def _pip(*a): subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', *a])

TORCH_REINSTALLED = False
if BUDGET != 'smoke' and shutil.which('nvidia-smi'):
    if not (_ver('torch') or '').startswith('2.6.0'):
        _pip('torch==2.6.0', 'torchvision==0.21.0', 'torchaudio==2.6.0', '--index-url', 'https://download.pytorch.org/whl/cu124')
        TORCH_REINSTALLED = True
    if _ver('causal-conv1d') != '1.5.0.post8' or _ver('mamba-ssm') != '2.2.4':
        _pip('causal-conv1d==1.5.0.post8', 'mamba-ssm==2.2.4', '--no-build-isolation')
    if _ver('transformers') != '4.57.1':      # mamba-ssm 2.2.4 imports generation utilities removed in newer transformers
        _pip('transformers==4.57.1')
if TORCH_REINSTALLED and 'torch' in sys.modules:
    raise RuntimeError('torch was reinstalled while an older torch is loaded: Run > Restart kernel, then Run All again.')
print({p: _ver(p) for p in ['torch', 'mamba-ssm', 'causal-conv1d', 'transformers']})

# %% Notebook cell 7
import os, json, time, math, random, zipfile, site, ctypes, copy, hashlib, warnings
from collections import defaultdict
from contextlib import nullcontext
from dataclasses import dataclass, asdict, replace, fields
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import torch, torch.nn as nn, torch.nn.functional as F
try:
    from IPython.display import display
except ImportError:
    display = print

for _r in list(site.getsitepackages()) + [site.getusersitepackages()]:   # some images miss libcudart on the default path
    _p = Path(_r) / 'nvidia/cuda_runtime/lib/libcudart.so.12'
    if _p.is_file(): ctypes.CDLL(str(_p), mode=ctypes.RTLD_GLOBAL); break

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
AMP = DEVICE.type == 'cuda'          # fp16 autocast on GPU (T4 has no fast bf16); automatic fp32 fallback on instability
if BUDGET != 'smoke' and DEVICE.type != 'cuda':
    raise RuntimeError('No GPU found: enable a GPU accelerator (T4) in the Kaggle notebook settings.')

MambaCUDA, MAMBA_ERROR = None, None
if DEVICE.type == 'cuda':
    try:
        from mamba_ssm import Mamba as MambaCUDA
        from mamba_ssm.ops.selective_scan_interface import selective_scan_cuda
        assert selective_scan_cuda is not None, 'selective-scan CUDA extension missing'
        _m = MambaCUDA(d_model=32, d_state=16, d_conv=4, expand=2).cuda()
        with torch.no_grad(): assert torch.isfinite(_m(torch.randn(2, 16, 32, device='cuda'))).all()
        del _m; torch.cuda.empty_cache()
    except Exception as e:                                  # noqa: BLE001 - report and decide below
        MambaCUDA, MAMBA_ERROR = None, repr(e)
MAMBA_BACKEND = 'cuda' if MambaCUDA is not None else 'torch'
if MAMBA_BACKEND == 'torch' and BUDGET != 'smoke' and not ALLOW_TORCH_MAMBA_FALLBACK:
    raise RuntimeError(f'mamba-ssm unavailable ({MAMBA_ERROR}). Fix the install (section 2) or set ALLOW_TORCH_MAMBA_FALLBACK=True (very slow).')

def amp_ctx(enabled):
    return torch.autocast(device_type='cuda', dtype=torch.float16) if (enabled and DEVICE.type == 'cuda') else nullcontext()

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

SESSION_START = time.time()
DEADLINE = SESSION_START + MAX_SESSION_HOURS * 3600
class TimeBudgetExceeded(Exception): pass

print(json.dumps({'python': sys.version.split()[0], 'torch': torch.__version__, 'device': str(DEVICE),
                  'gpus': [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
                  'mamba_backend': MAMBA_BACKEND, 'mamba_error': MAMBA_ERROR, 'amp': AMP}, indent=1))
