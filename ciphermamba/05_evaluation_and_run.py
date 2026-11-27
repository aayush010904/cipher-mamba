"""Code extracted verbatim from the final supervised-B seed-1 notebook.

Run through ../run_project.py to preserve notebook shared-state semantics.
"""

# %% Notebook cell 26
import inspect, subprocess
from pathlib import Path

_PAPER_ARTIFACT_DIR = OUTPUT_DIR / 'paper_artifacts'
_PAPER_ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
_PAPER_INFERENCE_ROWS = []
_compute_descriptors_reference = compute_descriptors

def compute_descriptors(model, kind, idx, bs=256):
    # Call the reference implementation unchanged. Only the exact held-out test pass is observed.
    test_proto = next((p for p in 'AB' if np.array_equal(np.asarray(idx), PROTOCOLS[p]['test'])), None)
    caller = inspect.currentframe().f_back if test_proto is not None else None
    t0 = time.perf_counter()
    if test_proto is not None and DEVICE.type == 'cuda':
        torch.cuda.synchronize(DEVICE)
        torch.cuda.reset_peak_memory_stats(DEVICE)
    descriptors = _compute_descriptors_reference(model, kind, idx, bs=bs)
    if test_proto is not None:
        if DEVICE.type == 'cuda': torch.cuda.synchronize(DEVICE)
        elapsed = time.perf_counter() - t0
        loc = caller.f_locals if caller is not None else {}
        strategy = loc.get('strategy', f'{kind}_{test_proto}')
        cfg = loc.get('cfg', None); model_name = getattr(cfg, 'name', 'unknown')
        seed = int(loc.get('seed', -1)); refit = bool(loc.get('refit', False)) if strategy.startswith('supervised') else False
        sel = loc.get('sel', {}) or {}; selected = sel.get('descriptor', next(iter(descriptors)))
        stem = f'{strategy}_{model_name}_seed{seed}_' + ('refit' if refit else 'single')
        stem = ''.join(ch if ch.isalnum() or ch in '-_.' else '_' for ch in stem)
        row = {'strategy': strategy, 'protocol': test_proto, 'model': model_name, 'seed': seed,
               'refit': refit, 'descriptor': selected, 'seconds': elapsed,
               'samples': int(len(idx)), 'batch_size': int(bs),
               'milliseconds_per_image': elapsed * 1000 / max(len(idx), 1),
               'images_per_second': len(idx) / max(elapsed, 1e-12),
               'device': str(DEVICE), 'parameters': int(sum(p.numel() for p in model.parameters()))}
        if DEVICE.type == 'cuda':
            free, total = torch.cuda.mem_get_info(DEVICE)
            row.update({'peak_gpu_allocated_MB': torch.cuda.max_memory_allocated(DEVICE) / 2**20,
                        'peak_gpu_reserved_MB': torch.cuda.max_memory_reserved(DEVICE) / 2**20,
                        'gpu_free_MB_after': free / 2**20, 'gpu_total_MB': total / 2**20})
            try:
                q = subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.total',
                                    '--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=5)
                if q.returncode == 0:
                    vals = [float(v.strip()) for v in q.stdout.splitlines()[0].split(',')]
                    row.update({'gpu_utilization_percent_after': vals[0], 'gpu_memory_used_MB_after': vals[1],
                                'gpu_memory_total_MB': vals[2]})
            except Exception: pass
        pack = {'labels': np.asarray(labels[np.asarray(idx)]), 'indices': np.asarray(idx),
                'selected_descriptor': np.asarray(selected)}
        for name, value in descriptors.items(): pack['embedding_' + str(name)] = np.asarray(value, dtype=np.float32)
        np.savez_compressed(_PAPER_ARTIFACT_DIR / f'{stem}.npz', **pack)
        _PAPER_INFERENCE_ROWS.append(row)
        with open(_PAPER_ARTIFACT_DIR / 'inference_profiles.jsonl', 'a') as f:
            f.write(json.dumps(row, default=float) + '\n')
    return descriptors

# %% Notebook cell 27
RESULTS_FILE = OUTPUT_DIR / 'results_runs.jsonl'

def save_row(row):
    with open(RESULTS_FILE, 'a') as f: f.write(json.dumps(row, default=float) + '\n')

def load_rows():
    if not RESULTS_FILE.exists(): return pd.DataFrame()
    df = pd.DataFrame([json.loads(l) for l in RESULTS_FILE.read_text().splitlines() if l.strip()])
    return df.drop_duplicates(subset=['strategy', 'model', 'sig', 'seed', 'refit'], keep='last')

def run_strategy(strategy, cfg, seed, refit=REFIT_ON_TRAIN_POOL):
    paradigm, proto = strategy.split('_'); P = PROTOCOLS[proto]; get_store(proto); t0 = time.time()
    yv, yt = labels[P['val']], labels[P['test']]
    base = {'strategy': strategy, 'model': cfg.name, 'backbone': cfg.backbone, 'scan': cfg.scan if cfg.backbone == 'mamba' else '-', 'seed': seed}
    if paradigm == 'unsupervised':
        model, res, rd = run_unsup(proto, cfg, seed)
        sf = rd / 'selection.json'
        if sf.exists(): sel = json.loads(sf.read_text())
        else: sel = select_on_val(compute_descriptors(model, 'unsup', P['val']), yv); sf.write_text(json.dumps(sel, indent=1))
        row, ap = test_metrics(compute_descriptors(model, 'unsup', P['test']), yt, sel)
        row.update(base); row.update({'sig': sig_of(cfg, 'unsup', proto), 'refit': False, 'best_epoch': res['best_epoch'],
                                      'val_mAP@100': sel['desc_val'][sel['descriptor']], 'selection_seed': seed,
                                      'train_minutes': res['minutes'], 'params': sum(p.numel() for p in model.net.parameters())})
        out_dir = rd
    else:
        init = None
        if cfg.s_init_from_unsup:
            um, _, _ = run_unsup(proto, cfg, seed); init = {k: v.detach().clone() for k, v in um.state_dict().items()}; del um
        bd = RUNS / f'sup_{proto}' / f'{cfg.name}-{sig_of(cfg, "sup", proto)}'; bd.mkdir(parents=True, exist_ok=True)
        sf = bd / 'selection.json'
        if sf.exists(): sel = json.loads(sf.read_text())
        else:
            mA, resA = run_sup_phase(proto, cfg, seed, 'select', bd / f'seed{seed}' / 'select', init)
            sel = select_on_val(compute_descriptors(mA, 'sup', P['val']), yv)
            sel.update(seed=seed, best_epoch=resA['best_epoch'], best_val_embedding=resA['best_score']); sf.write_text(json.dumps(sel, indent=1)); del mA
        if refit:
            model, resM = run_sup_phase(proto, cfg, seed, 'refit', bd / f'seed{seed}' / 'refit', init, stop_epoch=sel['best_epoch'])
        else:
            model, resM = run_sup_phase(proto, cfg, seed, 'select', bd / f'seed{seed}' / 'select', init)
        row, ap = test_metrics(compute_descriptors(model, 'sup', P['test']), yt, sel)
        row.update(base); row.update({'sig': sig_of(cfg, 'sup', proto), 'refit': refit, 'best_epoch': sel['best_epoch'],
                                      'val_mAP@100': sel['desc_val'][sel['descriptor']], 'selection_seed': sel['seed'],
                                      'train_minutes': resM['minutes'], 'params': sum(p.numel() for p in model.net.parameters())})
        out_dir = bd / f'seed{seed}'
    np.save(out_dir / f'test_ap_{"refit" if row["refit"] else "single"}.npy', ap)
    row['wall_minutes'] = round((time.time() - t0) / 60, 1); save_row(row); del model
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    print(f"==> {strategy} | {cfg.name} | seed {seed}: test mAP@100 {row['test_mAP@100']:.4f} ({row['descriptor']})"
          + (f" | αQE {row['test_mAP@100_aQE']:.4f}" if USE_AQE else '') + f" | val {row['val_mAP@100']:.4f}")
    return row

MODELS = [MAIN_CFG] + ([TRANSFORMER_CFG] if RUN_TRANSFORMER_BASELINE else [])
STOPPED_EARLY = None
try:
    for strategy in RUN_LIST:
        for cfg in MODELS:
            for seed in SEEDS:
                run_strategy(strategy, cfg, seed)
except TimeBudgetExceeded as e:
    STOPPED_EARLY = str(e)
    print('\n*** SESSION BUDGET REACHED ***', e,
          '\nEverything finished so far is saved. Save Version, attach the output as input, set PREVIOUS_OUTPUT_DIR and Run All to continue.')

# %% Notebook cell 29
RUNS_DF = load_rows()
SUMMARY = pd.DataFrame(); COMPARISON = pd.DataFrame()
if len(RUNS_DF):
    cur = RUNS_DF[RUNS_DF.model.isin([c.name for c in MODELS]) & RUNS_DF.sig.isin({sig_of(c, 'unsup' if s.startswith('unsup') else 'sup', s[-1]) for c in MODELS for s in RUN_LIST})
                  & RUNS_DF.strategy.isin(RUN_LIST) & (RUNS_DF.refit == RUNS_DF.strategy.str.startswith('supervised').map({True: REFIT_ON_TRAIN_POOL, False: False}))]
    show = ['strategy', 'model', 'seed', 'descriptor', 'val_mAP@100', 'test_mAP@100', 'test_mAP@100_topknorm', 'test_P@10'] + \
           (['test_mAP@100_aQE'] if USE_AQE else []) + ['best_epoch', 'train_minutes']
    display(cur[[c for c in show if c in cur]].sort_values(['strategy', 'model', 'seed']))
    agg = {'test_mAP@100': ['mean', 'std', 'count'], 'val_mAP@100': ['mean'], 'test_mAP@100_topknorm': ['mean']}
    if USE_AQE: agg['test_mAP@100_aQE'] = ['mean', 'std']
    SUMMARY = cur.groupby(['strategy', 'model']).agg(agg); SUMMARY.columns = ['_'.join(c) for c in SUMMARY.columns]; SUMMARY = SUMMARY.reset_index()
    display(SUMMARY)
    comp = []
    for s in RUN_LIST:
        for c in MODELS:
            r = SUMMARY[(SUMMARY.strategy == s) & (SUMMARY.model == c.name)]
            if not len(r): continue
            r = r.iloc[0]; m, sd, n = r['test_mAP@100_mean'], (r['test_mAP@100_std'] if r['test_mAP@100_count'] > 1 else float('nan')), int(r['test_mAP@100_count'])
            comp.append({'strategy': s, 'model': c.name, 'EViT_mAP@100': EVIT_BASELINES[s], 'ours_mean': m, 'ours_std': sd, 'n_seeds': n,
                         'delta': m - EVIT_BASELINES[s], 'beats_EViT': bool(m > EVIT_BASELINES[s]),
                         'beats_EViT_by_1std': bool(n > 1 and m - sd > EVIT_BASELINES[s]),
                         'ours_aQE_mean': r.get('test_mAP@100_aQE_mean', float('nan')), 'non_learned_floor': max(FLOORS[s[-1]].values()),
                         'note': '' if n >= 3 else f'only {n} seed(s) - not a final comparison'})
    COMPARISON = pd.DataFrame(comp); display(COMPARISON)
    cur.to_csv(OUTPUT_DIR / 'results_runs.csv', index=False); SUMMARY.to_csv(OUTPUT_DIR / 'results_summary.csv', index=False)
    COMPARISON.to_csv(OUTPUT_DIR / 'evit_comparison.csv', index=False)
else:
    print('no finished runs yet')
