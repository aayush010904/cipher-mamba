"""Code extracted verbatim from the final supervised-B seed-1 notebook.

Run through ../run_project.py to preserve notebook shared-state semantics.
"""

# %% Notebook cell 9
ON_KAGGLE = Path('/kaggle/input').exists()
INPUT_ROOT = Path('/kaggle/input') if ON_KAGGLE else Path('.')
OUTPUT_DIR = (Path('/kaggle/working') if ON_KAGGLE else Path('.')) / ('ciphermamba_v2' if BUDGET != 'smoke' else 'ciphermamba_v2_smoke')
RUNS = OUTPUT_DIR / 'runs'; CACHE = OUTPUT_DIR / 'cache'
for d in (OUTPUT_DIR, RUNS, CACHE): d.mkdir(parents=True, exist_ok=True)

if PREVIOUS_OUTPUT_DIR:                     # copy earlier sessions' results without overwriting newer local files
    src = Path(PREVIOUS_OUTPUT_DIR); n_copied = 0
    assert src.is_dir(), f'PREVIOUS_OUTPUT_DIR not found: {src}'
    for f in src.rglob('*'):
        if f.is_file():
            t = OUTPUT_DIR / f.relative_to(src)
            if not t.exists(): t.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(f, t); n_copied += 1
    print('restored', n_copied, 'files from', src)

def find_bundle(root):
    hits = []
    for p in Path(root).rglob('difffeature_matrix.npy'):
        f = p.parent
        if f.name == 'features' and all((f / n).is_file() for n in ('huffman_feature.npy', 'labels.npy', 'classes.json')):
            hits.append(f.parent)
    return sorted(set(hits))

if BUDGET == 'smoke':
    # Synthetic stand-in with the same layout (100 classes x 100 images) - ONLY for testing the pipeline end to end.
    GRID_H, GRID_W, _LD, _HD = 4, 6, 16, 32
    _g = np.random.default_rng(0); labels = np.repeat(np.arange(100), 100)
    _cl, _ch = _g.normal(size=(100, _LD)), _g.normal(size=(100, _HD))
    local = np.clip(np.round(2 + 0.8 * _cl[labels][:, None, :] + _g.normal(0, 1.2, (10000, GRID_H * GRID_W, _LD))), 0, 11).astype(np.float32)
    huffman = _g.poisson(np.exp(0.6 * _ch[labels] + _g.normal(0, .5, (10000, _HD)))).astype(np.float32)
    classes = [f'class_{i}' for i in range(100)]; DATA_DIR = 'synthetic'
else:
    GRID_H, GRID_W = 16, 24
    if DATA_DIR is None:
        hits = find_bundle(INPUT_ROOT)
        if not hits:
            zips = [z for z in INPUT_ROOT.rglob('*.zip') if 'cipher' in z.name.lower() or 'corel' in z.name.lower()]
            if not zips: raise FileNotFoundError('Attach the encrypted Corel10K feature dataset (zip or extracted) to this notebook.')
            ext = Path('/tmp/cipher_mamba_data'); ext.mkdir(parents=True, exist_ok=True)
            if not find_bundle(ext):
                with zipfile.ZipFile(zips[0]) as zf:
                    base = ext.resolve()
                    for info in zf.infolist():
                        t = (ext / info.filename).resolve()
                        if t != base and base not in t.parents: raise ValueError(f'Unsafe ZIP path {info.filename}')
                    zf.extractall(ext)
            hits = find_bundle(ext)
        if len(hits) != 1: raise FileNotFoundError(f'Expected one feature bundle, found {hits}; set DATA_DIR.')
        DATA_DIR = hits[0]
    FD = Path(DATA_DIR) / 'features'
    local = np.load(FD / 'difffeature_matrix.npy', mmap_mode='r')          # memory-mapped; streamed to the GPU in chunks
    huffman = np.load(FD / 'huffman_feature.npy').astype(np.float32)
    labels = np.load(FD / 'labels.npy').astype(np.int64)
    classes = json.loads((FD / 'classes.json').read_text())

N_IMAGES, N_TOKENS, LOCAL_DIM = local.shape; HUFF_DIM = huffman.shape[1]
NUM_CLASSES = int(labels.max()) + 1
assert N_TOKENS == GRID_H * GRID_W, (N_TOKENS, GRID_H, GRID_W)
assert len(labels) == N_IMAGES == len(huffman) and NUM_CLASSES == 100 and np.all(np.bincount(labels) == 100), 'expected 100 classes x 100 images'
for s in range(0, N_IMAGES, 1000): assert np.isfinite(local[s:s + 1000]).all(), f'non-finite local features near row {s}'
assert np.isfinite(huffman).all()
print({'data': str(DATA_DIR), 'local': local.shape, 'huffman': huffman.shape, 'grid': (GRID_H, GRID_W), 'classes': NUM_CLASSES})

# ---------------- protocol splits (deterministic, cached) ----------------
def build_splits():
    f = CACHE / f'splits_{SPLIT_SEED}_{CLASS_SPLIT_SEED}.npz'
    if f.exists():
        z = np.load(f); return {k: z[k] for k in z.files}
    S = {}
    # Protocol B: identical procedure and seed to the previous notebooks (70 train / 30 test per class; 10 of the 70 -> validation).
    rng = np.random.default_rng(SPLIT_SEED); fit, val, pool, test = [], [], [], []
    for c in range(NUM_CLASSES):
        ix = rng.permutation(np.flatnonzero(labels == c)); p = ix[:70]; test.extend(ix[70:]); v = rng.permutation(p)[:10]
        val.extend(v); fit.extend(np.setdiff1d(p, v)); pool.extend(p)
    for k, v in {'B_fit': fit, 'B_val': val, 'B_train': pool, 'B_test': test}.items(): S[k] = np.sort(np.asarray(v, dtype=np.int64))
    # Protocol A: 70 training classes / 30 unseen test classes; 10 of the 70 training classes held out for (open-set) validation.
    rng = np.random.default_rng(CLASS_SPLIT_SEED); perm = rng.permutation(NUM_CLASSES)
    tr_c, te_c = np.sort(perm[:70]), np.sort(perm[70:]); va_c = np.sort(rng.permutation(tr_c)[:10]); fi_c = np.setdiff1d(tr_c, va_c)
    for k, cs in {'A_fit': fi_c, 'A_val': va_c, 'A_train': tr_c, 'A_test': te_c}.items():
        S[k] = np.flatnonzero(np.isin(labels, cs)).astype(np.int64); S[k + '_classes'] = cs.astype(np.int64)
    np.savez_compressed(f, **S); return S

SPLITS = build_splits()
PROTOCOLS = {p: {'fit': SPLITS[f'{p}_fit'], 'val': SPLITS[f'{p}_val'], 'train': SPLITS[f'{p}_train'], 'test': SPLITS[f'{p}_test']} for p in 'AB'}
B = PROTOCOLS['B']
for k, n in {'fit': 60, 'val': 10, 'train': 70, 'test': 30}.items(): assert np.all(np.bincount(labels[B[k]], minlength=100) == n)
assert set(B['fit']).isdisjoint(B['val']) and set(B['train']).isdisjoint(B['test'])
A = PROTOCOLS['A']
assert set(labels[A['train']]).isdisjoint(labels[A['test']]), 'protocol A leak: test classes seen in training'
assert set(labels[A['fit']]).isdisjoint(labels[A['val']]) and len(set(labels[A['train']])) == 70 and len(set(labels[A['test']])) == 30
assert len(A['train']) == 7000 and len(A['test']) == 3000
print({p: {k: len(v) for k, v in PROTOCOLS[p].items()} for p in 'AB'})
print('protocol A test classes:', [classes[c] for c in SPLITS['A_test_classes']][:10], '...')

# ---------------- metric ----------------
@torch.no_grad()
def retrieval_map(emb, y, k=100, return_per_query=False):
    """Every item queries all others (self excluded). Cosine similarity.
    mAP@100          : AP@k = sum_{i<=k} P(i) rel(i) / min(R, k), R = #relevant in the gallery (strict, primary).
    mAP@100_topknorm : same sum divided by #relevant retrieved in the top k (the 'CalcTopMap' convention of hashing code).
    """
    z = F.normalize(torch.as_tensor(np.asarray(emb, dtype=np.float32), device=DEVICE), dim=1)
    y = torch.as_tensor(np.asarray(y), device=DEVICE); n = len(z); kk = min(k, n - 1)
    ap_s, ap_t, p10 = [], [], []
    for s in range(0, n, 1024):
        sim = z[s:s + 1024] @ z.T; r = torch.arange(sim.shape[0], device=DEVICE)
        sim[r, r + s] = -float('inf')
        top = sim.topk(kk, dim=1).indices
        rel = (y[top] == y[s:s + 1024, None]).float()
        R = (y[None, :] == y[s:s + 1024, None]).sum(1).float() - 1
        prec = rel.cumsum(1) / torch.arange(1, kk + 1, device=DEVICE)
        num = (prec * rel).sum(1)
        ap_s.append(torch.where(R > 0, num / R.clamp(max=kk).clamp_min(1), torch.zeros_like(R)))
        ap_t.append(num / rel.sum(1).clamp_min(1))
        p10.append(rel[:, :10].mean(1))
    ap = torch.cat(ap_s).cpu().numpy()
    res = {'mAP@100': float(ap.mean()), 'mAP@100_topknorm': float(torch.cat(ap_t).mean()), 'P@10': float(torch.cat(p10).mean()), 'queries': n}
    return (res, ap) if return_per_query else res

_d = retrieval_map(np.array([[1., 0.], [.99, .01], [0., 1.]]), np.array([0, 0, 1]))
assert abs(_d['mAP@100'] - 2 / 3) < 1e-6, _d
_d = retrieval_map(np.array([[1., 0.], [0., 1.], [.9, .1], [.1, .9]]), np.array([0, 1, 0, 0]))   # query0: ranks [2(rel),3(rel),1]
assert abs(_d['mAP@100'] - (1 + 0 + 1 + (1/2 + 2/3) / 2) / 4) < 1e-6, _d   # query1 has no relevant item -> AP 0
print('metric ok')

# %% Notebook cell 11
STD_FLOOR, Z_CLIP = 1e-2, 10.0

def apply_transform(a, kind):
    if kind == 'none': return a
    if kind == 'sqrt': return np.sign(a) * np.sqrt(np.abs(a))
    if kind == 'log1p': return np.log1p(np.maximum(a, 0))
    if kind == 'slog': return np.sign(a) * np.log1p(np.abs(a))
    raise ValueError(kind)

def standardize(train_rows, all_rows):
    m = train_rows.mean(0); s = np.maximum(train_rows.std(0), STD_FLOOR)
    return np.clip((all_rows - m) / s, -Z_CLIP, Z_CLIP)

def local_gap():
    f = CACHE / 'local_gap.npy'
    if f.exists() and BUDGET != 'smoke': return np.load(f)
    g = np.concatenate([np.asarray(local[s:s + 500], dtype=np.float64).mean(1) for s in range(0, N_IMAGES, 500)])
    if BUDGET != 'smoke': np.save(f, g)
    return g
LOCAL_GAP = local_gap()

def choose_transforms(p):
    f = CACHE / f'transforms_{p}.json'
    if f.exists() and BUDGET != 'smoke': return json.loads(f.read_text())
    P = PROTOCOLS[p]; fi, va = P['fit'], P['val']; rows = []
    for kind in (['none', 'sqrt', 'log1p'] if (huffman >= 0).all() else ['none', 'slog']):
        h = apply_transform(huffman.astype(np.float64), kind)
        rows.append({'features': 'huffman', 'transform': kind, 'val_mAP@100': retrieval_map(standardize(h[fi], h)[va], labels[va])['mAP@100']})
    for kind in ['none', 'slog']:
        l = apply_transform(LOCAL_GAP, kind)
        rows.append({'features': 'local GAP', 'transform': kind, 'val_mAP@100': retrieval_map(standardize(l[fi], l)[va], labels[va])['mAP@100']})
    df = pd.DataFrame(rows)
    hk = df[df.features == 'huffman'].sort_values('val_mAP@100').iloc[-1]['transform']
    lg = df[df.features == 'local GAP'].set_index('transform')['val_mAP@100']
    lk = 'slog' if lg['slog'] > lg['none'] + 0.005 else 'none'          # GAP is only a proxy for tokens: require a clear gain
    out = {'huff': str(hk), 'local': str(lk), 'diag': df.to_dict(orient='records')}
    f.write_text(json.dumps(out, indent=1)); return out

TRANSFORMS = {p: choose_transforms(p) for p in 'AB'}
for p in 'AB':
    print(f'protocol {p}: huffman={TRANSFORMS[p]["huff"]}, local={TRANSFORMS[p]["local"]}'); display(pd.DataFrame(TRANSFORMS[p]['diag']))

def nonlearned_floor(p):
    """Test mAP of standardized raw features (no learning) - the honest lower reference for each protocol."""
    P, T = PROTOCOLS[p], TRANSFORMS[p]
    h = apply_transform(huffman.astype(np.float64), T['huff']); h = standardize(h[P['train']], h)
    l = apply_transform(LOCAL_GAP, T['local']); l = standardize(l[P['train']], l)
    hl = np.concatenate([h / np.sqrt(h.shape[1]), l / np.sqrt(l.shape[1])], 1)
    te = P['test']
    return {f'raw_{n}': retrieval_map(v[te], labels[te])['mAP@100'] for n, v in [('huffman', h), ('localGAP', l), ('concat', hl)]}
FLOORS = {p: nonlearned_floor(p) for p in 'AB'}
print('non-learned test floors:', FLOORS)

# Spatial-structure check (500 B-fit images): are neighbouring grid tokens more similar than random token pairs?
_n = min(500, len(B['fit']))
_sub = np.asarray(local[np.sort(B['fit'][:_n])], dtype=np.float32).reshape(_n, GRID_H, GRID_W, LOCAL_DIM)
_sub = (_sub - _sub.reshape(-1, LOCAL_DIM).mean(0)) / (_sub.reshape(-1, LOCAL_DIM).std(0) + 1e-6)
_sub /= np.linalg.norm(_sub, axis=-1, keepdims=True) + 1e-6
_rg = np.random.default_rng(0); _fl = _sub.reshape(_n, -1, LOCAL_DIM)
_a, _b = _rg.integers(0, _fl.shape[1], (2, 20000)); _i = _rg.integers(0, _n, 20000)
SPATIAL = {'horizontal_neighbour_cos': float((_sub[:, :, 1:] * _sub[:, :, :-1]).sum(-1).mean()),
           'vertical_neighbour_cos': float((_sub[:, 1:] * _sub[:, :-1]).sum(-1).mean()),
           'random_pair_cos': float((_fl[_i, _a] * _fl[_i, _b]).sum(-1).mean())}
SPATIAL['spatial_structure'] = max(SPATIAL['horizontal_neighbour_cos'], SPATIAL['vertical_neighbour_cos']) > SPATIAL['random_pair_cos'] + 0.05
print(SPATIAL); del _sub, _fl

class FeatureStore:
    """Standardized features for one protocol, resident on the GPU (local tokens fp16 ≈ 1 GB, Huffman fp32)."""
    def __init__(self, p):
        self.p = p; T = TRANSFORMS[p]; tr = np.sort(PROTOCOLS[p]['train'])
        f = CACHE / f'stats_{p}_{T["huff"]}_{T["local"]}.npz'
        if f.exists() and BUDGET != 'smoke':
            z = np.load(f); hm, hs, lm, ls = z['hm'], z['hs'], z['lm'], z['ls']
        else:
            h = apply_transform(huffman[tr].astype(np.float64), T['huff']); hm, hs = h.mean(0), np.maximum(h.std(0), STD_FLOOR)
            s1 = np.zeros(LOCAL_DIM); s2 = np.zeros(LOCAL_DIM); n = 0
            for s in range(0, len(tr), 500):
                a = apply_transform(np.asarray(local[tr[s:s + 500]], dtype=np.float64), T['local']).reshape(-1, LOCAL_DIM)
                s1 += a.sum(0); s2 += (a * a).sum(0); n += len(a)
            lm = s1 / n; ls = np.maximum(np.sqrt(np.maximum(s2 / n - lm * lm, 0)), STD_FLOOR)
            if BUDGET != 'smoke': np.savez(f, hm=hm, hs=hs, lm=lm, ls=ls)
        h = np.clip((apply_transform(huffman.astype(np.float64), T['huff']) - hm) / hs, -Z_CLIP, Z_CLIP)
        self.H = torch.tensor(h, dtype=torch.float32, device=DEVICE)
        dt = torch.float16 if DEVICE.type == 'cuda' else torch.float32
        self.X = torch.empty((N_IMAGES, N_TOKENS, LOCAL_DIM), dtype=dt, device=DEVICE)
        for s in range(0, N_IMAGES, 500):
            a = apply_transform(np.asarray(local[s:s + 500], dtype=np.float32), T['local'])
            self.X[s:s + 500] = torch.from_numpy(np.clip((a - lm) / ls, -Z_CLIP, Z_CLIP).astype(np.float32)).to(DEVICE, dt)
        assert torch.isfinite(self.H).all() and torch.isfinite(self.X).all()
        self.Y = torch.tensor(labels, device=DEVICE)
    def batch(self, idx):
        idx = torch.as_tensor(np.asarray(idx), device=DEVICE); return self.X[idx].float(), self.H[idx], self.Y[idx]
    def batch_unlabeled(self, idx):           # the only accessor used by unsupervised training
        idx = torch.as_tensor(np.asarray(idx), device=DEVICE); return self.X[idx].float(), self.H[idx]

STORE = None
def get_store(p):
    global STORE
    if STORE is None or STORE.p != p:
        STORE = None
        if torch.cuda.is_available(): torch.cuda.empty_cache()
        t = time.time(); STORE = FeatureStore(p); print(f'feature store for protocol {p} ready ({time.time() - t:.0f}s)')
    return STORE

def pk_batches(indices, P, K, rng):
    """P classes x K images per batch, consecutive K items share a class (needed by same-class splicing)."""
    indices = np.asarray(indices); y = labels[indices]
    by = {c: indices[y == c] for c in np.unique(y)}; cls = np.array(sorted(by))
    for _ in range(len(indices) // (P * K)):
        chosen = rng.choice(cls, P, replace=False)
        yield np.concatenate([rng.choice(by[c], K, replace=len(by[c]) < K) for c in chosen])
