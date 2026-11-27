"""Code extracted verbatim from the final supervised-B seed-1 notebook.

Run through ../run_project.py to preserve notebook shared-state semantics.
"""

# %% Notebook cell 31
def savefig(name):
    plt.savefig(OUTPUT_DIR / f'{name}.png', dpi=160, bbox_inches='tight'); plt.savefig(OUTPUT_DIR / f'{name}.pdf', bbox_inches='tight')

curves = []
for s in RUN_LIST:
    paradigm, proto = s.split('_')
    for c in MODELS:
        if paradigm == 'unsupervised':
            for seed in SEEDS:
                f = unsup_dir(proto, c, seed) / 'history.json'
                if f.exists(): curves.append((f'{s} | {c.name} | seed {seed}', json.loads(f.read_text())))
        else:
            sf = RUNS / f'sup_{proto}' / f'{c.name}-{sig_of(c, "sup", proto)}' / 'selection.json'
            if sf.exists():
                sd = json.loads(sf.read_text())['seed']
                f = RUNS / f'sup_{proto}' / f'{c.name}-{sig_of(c, "sup", proto)}' / f'seed{sd}' / 'select' / 'history.json'
                if f.exists(): curves.append((f'{s} | {c.name} | select seed {sd}', json.loads(f.read_text())))
if curves:
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.5), layout='constrained')
    for lab, h in curves:
        ax[0].plot([r['epoch'] for r in h], [r['loss'] for r in h], label=lab)
        v = [(r['epoch'], r['val_mAP@100']) for r in h if 'val_mAP@100' in r]
        if v: ax[1].plot(*zip(*v), label=lab)
    for s in RUN_LIST: ax[1].axhline(EVIT_BASELINES[s], ls='--', lw=1, c='gray')
    ax[0].set(title='training loss', xlabel='epoch'); ax[1].set(title='validation mAP@100 (selection metric; dashed = EViT test numbers)', xlabel='epoch')
    for a in ax: a.grid(alpha=.25)
    ax[1].legend(fontsize=7); savefig('training_curves'); plt.show()

# %% Notebook cell 33
ABL_BASE = replace(MAIN_CFG, name='abl_base', s_init_from_unsup=False)
ABLATIONS = {
    'base': ABL_BASE,
    '+unsup_init': replace(ABL_BASE, name='abl_unsup_init', s_init_from_unsup=True),
    'scan_row': replace(ABL_BASE, name='abl_scan_row', scan='row'),
    'scan_row_bi': replace(ABL_BASE, name='abl_scan_row_bi', scan='row_bi'),
    'scan_snake4': replace(ABL_BASE, name='abl_scan_snake4', scan='snake4'),
    'cross4_shared': replace(ABL_BASE, name='abl_cross4_shared', share_scan=True),
    'transformer': replace(ABL_BASE, name='abl_transformer', backbone='transformer'),
    'no_huffman': replace(ABL_BASE, name='abl_no_huffman', use_huffman=False),
    'fusion_early': replace(ABL_BASE, name='abl_fusion_early', fusion='early'),
    'pool_mean_max': replace(ABL_BASE, name='abl_pool_mean_max', pooling='mean_max'),
    'pool_attn': replace(ABL_BASE, name='abl_pool_attn', pooling='attn'),
    'no_pos_embed': replace(ABL_BASE, name='abl_no_pos', pos_embed=False),
    'no_layer_scale': replace(ABL_BASE, name='abl_no_layerscale', layer_scale=0.0),
    'no_swap_splice': replace(ABL_BASE, name='abl_no_swap_splice', s_swap=0.0, s_splice_prob=0.0, u_swap=0.0, u_splice_prob=0.0),
    'arcface_only': replace(ABL_BASE, name='abl_arcface_only', s_supcon_weight=0.0),
    'supcon_only': replace(ABL_BASE, name='abl_supcon_only', s_arc_weight=0.0),
}
SUP_ONLY = {'+unsup_init', 'arcface_only', 'supcon_only'}
ABL_DF = pd.DataFrame()
if RUN_ABLATIONS and STOPPED_EARLY is None:
    rows = []
    try:
        for s in RUN_LIST:
            for n, c in ABLATIONS.items():
                if ABLATION_NAMES is not None and n not in ABLATION_NAMES and n != 'base': continue
                if s.startswith('unsupervised') and n in SUP_ONLY: continue
                r = run_strategy(s, c, SEEDS[0], refit=False); r['ablation'] = n; rows.append(r)
    except TimeBudgetExceeded as e:
        STOPPED_EARLY = str(e); print('*** session budget reached during ablations ***', e)
    if rows:
        ABL_DF = pd.DataFrame(rows)
        ABL_DF['delta_vs_base'] = ABL_DF.apply(lambda r: r['test_mAP@100'] - ABL_DF[(ABL_DF.strategy == r['strategy']) & (ABL_DF.ablation == 'base')]['test_mAP@100'].mean(), axis=1)
        display(ABL_DF[['strategy', 'ablation', 'val_mAP@100', 'test_mAP@100', 'delta_vs_base', 'descriptor', 'train_minutes']])
        ABL_DF.to_csv(OUTPUT_DIR / 'ablations.csv', index=False)

# %% Notebook cell 35
BENCH_DF = None
if RUN_SCALING_BENCH and DEVICE.type == 'cuda' and STOPPED_EARLY is None:
    from torch.nn.attention import sdpa_kernel, SDPBackend
    class SynthEncoder(nn.Module):
        def __init__(self, cfg, h, w): super().__init__(); self.blocks = nn.ModuleList([Block(cfg, 0., (h, w)) for _ in range(cfg.depth)])
        def forward(self, x):
            for b in self.blocks: x = b(x)
            return x
    def bench(cfg, h, w, batch=8, reps=20, math_attn=False):
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); m = x = None
        try:
            m = SynthEncoder(cfg, h, w).to(DEVICE).eval(); x = torch.randn(batch, h * w, cfg.d_model, device=DEVICE)
            ctx = sdpa_kernel(SDPBackend.MATH) if math_attn else nullcontext()
            with torch.no_grad(), amp_ctx(True), ctx:
                for _ in range(3): m(x)
                torch.cuda.synchronize(); ts = []
                for _ in range(reps):
                    t = time.perf_counter(); m(x); torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
            return {'ms': 1000 * float(np.median(ts)), 'peak_MB': torch.cuda.max_memory_allocated() / 2**20}
        except torch.cuda.OutOfMemoryError:
            return {'ms': float('nan'), 'peak_MB': float('nan')}
        finally:
            m = x = None; torch.cuda.empty_cache()
    rows = []
    for gh, gw in [(16, 24), (32, 48), (64, 96), (96, 144), (128, 192)]:
        for lab, c, mth in [('mamba_cross4', replace(MAIN_CFG, backbone='mamba', scan='cross4'), False),
                            ('mamba_row', replace(MAIN_CFG, backbone='mamba', scan='row'), False),
                            ('attention_sdpa', replace(MAIN_CFG, backbone='transformer'), False),
                            ('attention_math', replace(MAIN_CFG, backbone='transformer'), True)]:
            rows.append({'model': lab, 'N': gh * gw, **bench(c, gh, gw, math_attn=mth)})
    BENCH_DF = pd.DataFrame(rows); BENCH_DF.to_csv(OUTPUT_DIR / 'scaling_benchmark.csv', index=False)
    display(BENCH_DF.pivot(index='N', columns='model', values='ms'))
    fig, ax = plt.subplots(1, 2, figsize=(13, 4), layout='constrained')
    for mdl, g in BENCH_DF.groupby('model'): ax[0].plot(g.N, g.ms, 'o-', label=mdl); ax[1].plot(g.N, g.peak_MB, 'o-', label=mdl)
    ax[0].set(xscale='log', yscale='log', xlabel='tokens N', ylabel='median forward ms (batch 8)')
    ax[1].set(xscale='log', yscale='log', xlabel='tokens N', ylabel='peak MB')
    for a in ax: a.grid(alpha=.25, which='both'); a.legend()
    savefig('scaling_benchmark'); plt.show()

# %% Notebook cell 37
report = {
    'generated': time.strftime('%Y-%m-%d %H:%M:%S'), 'budget': BUDGET, 'strategies': RUN_LIST, 'seeds': SEEDS,
    'stopped_early': STOPPED_EARLY, 'mamba_backend': MAMBA_BACKEND, 'device': str(DEVICE),
    'protocols': {'A': 'Corel10K-A open-set: 70 train classes (10 of them = validation), 30 unseen test classes; split seed %d' % CLASS_SPLIT_SEED,
                  'B': 'Corel10K-B closed-set: 70 train (10 = validation) / 30 test images per class; split seed %d' % SPLIT_SEED},
    'metric': 'mAP@100, all test images query all other test images (self excluded), cosine similarity; strict normalisation min(R,100) is primary',
    'evit_targets': EVIT_BASELINES, 'non_learned_floors': FLOORS, 'spatial_check': SPATIAL,
    'preprocessing': {p: {k: TRANSFORMS[p][k] for k in ('huff', 'local')} for p in 'AB'},
    'main_cfg': asdict(MAIN_CFG), 'transformer_cfg': asdict(TRANSFORMER_CFG) if RUN_TRANSFORMER_BASELINE else None,
    'per_seed': RUNS_DF.to_dict(orient='records') if len(RUNS_DF) else [],
    'summary': SUMMARY.to_dict(orient='records') if len(SUMMARY) else [],
    'evit_comparison': COMPARISON.to_dict(orient='records') if len(COMPARISON) else [],
    'ablations': ABL_DF.to_dict(orient='records') if len(ABL_DF) else [],
    'scaling': BENCH_DF.to_dict(orient='records') if BENCH_DF is not None else None,
    'integrity': ['labels never passed to unsupervised training steps (batch_unlabeled)', 'test labels only used by the final metric',
                  'validation used for checkpoint, epoch, descriptor and αQE selection', 'standardisation statistics from training pool only',
                  'protocol A train/test classes disjoint (asserted)', 'raw and αQE results reported separately'],
}
(OUTPUT_DIR / 'report.json').write_text(json.dumps(report, indent=1, default=str))
print('ACHIEVED vs TARGET (mAP@100, raw descriptors, mean ± std over seeds)')
for s in RUN_LIST:
    for c in MODELS:
        r = COMPARISON[(COMPARISON.strategy == s) & (COMPARISON.model == c.name)] if len(COMPARISON) else []
        if len(r):
            r = r.iloc[0]
            print(f"  {s:15s} {c.name:17s} achieved {r.ours_mean:.4f} ± {r.ours_std:.4f} (n={r.n_seeds})  target {r['EViT_mAP@100']:.3f}  "
                  f"-> {'ABOVE' if r.beats_EViT else 'below'} target{'' if r.n_seeds >= 3 else '  [fewer than 3 seeds]'}")
        else:
            print(f'  {s:15s} {c.name:17s} not run / not finished  target {EVIT_BASELINES[s]:.3f}')
if BUDGET == 'smoke': print('\nSMOKE TEST on synthetic data: these numbers are meaningless; they only show the pipeline works.')
print('\nAll artifacts in', OUTPUT_DIR, '- use "Save Version" to persist /kaggle/working.')

# %% Notebook cell 40
# Recalculate exact EViT-code retrieval statistics from captured test embeddings.
from pathlib import Path
from sklearn.decomposition import PCA

@torch.no_grad()
def evit_code_retrieval(embeddings, y, k=100):
    z=F.normalize(torch.as_tensor(np.asarray(embeddings,dtype=np.float32),device=DEVICE),dim=1)
    yy=torch.as_tensor(np.asarray(y),device=DEVICE); n=len(z); kk=min(int(k),n)
    sim=z@z.T; sim.fill_diagonal_(1.0)
    top=sim.topk(kk,dim=1).indices[:,1:]  # match EViT: top-100 including self, then skip first
    rel=(yy[top]==yy[:,None]).float()
    rank=torch.arange(1,rel.shape[1]+1,device=DEVICE,dtype=torch.float32)
    prec=rel.cumsum(1)/rank
    ap=(prec*rel).sum(1)/rel.sum(1).clamp_min(1)
    return float(ap.mean().item()), ap.cpu().numpy(), top.cpu().numpy(), rel.cpu().numpy()

captured=[]
for fp in sorted(_PAPER_ARTIFACT_DIR.glob('*.npz')):
    z=np.load(fp)
    if 'labels' not in z or 'indices' not in z: continue
    # Parse metadata from the paired inference log using the artifact stem.
    meta=next((r for r in _PAPER_INFERENCE_ROWS if fp.stem.startswith(r['strategy']+'_'+r['model']+'_seed'+str(r['seed'])+'_')),None)
    if meta is None:
        logs=_PAPER_ARTIFACT_DIR/'inference_profiles.jsonl'
        if logs.exists():
            for line in logs.read_text().splitlines():
                r=json.loads(line)
                candidate=f"{r['strategy']}_{r['model']}_seed{r['seed']}_"+('refit' if r['refit'] else 'single')
                if fp.stem==candidate: meta=r; break
    if meta is None: continue
    selected=str(z['selected_descriptor'].item()); emb=z['embedding_'+selected]
    score,query_ap,top,rank_rel=evit_code_retrieval(emb,z['labels'])
    item={**meta,'emb':emb,'y':z['labels'],'indices':z['indices'],'ap':query_ap,'top':top,'rank_rel':rank_rel,'evit_mAP@100':score,'artifact':fp}
    captured.append(item)

if captured:
    METRIC_DF=pd.DataFrame([{k:v for k,v in x.items() if k not in ('emb','y','indices','ap','top','rank_rel','artifact')} for x in captured])
    METRIC_DF.to_csv(OUTPUT_DIR/'evit_code_metrics_per_run.csv',index=False)
    # Compare with the published reference values, keeping the original comparison table untouched.
    comparison=[]
    for strategy,g in METRIC_DF.groupby('strategy'):
        baseline=EVIT_BASELINES.get(strategy,np.nan)
        for model,gmodel in g.groupby('model'):
            vals=gmodel['evit_mAP@100'].astype(float)
            comparison.append({'strategy':strategy,'model':model,'metric':'EViT code-style mAP@100',
                               'evit_reference':baseline,'mean':float(vals.mean()),
                               'std':float(vals.std(ddof=1)) if len(vals)>1 else np.nan,'n':int(len(vals)),
                               'difference':float(vals.mean()-baseline) if np.isfinite(baseline) else np.nan})
    EVIT_CODE_COMPARISON=pd.DataFrame(comparison)
    EVIT_CODE_COMPARISON.to_csv(OUTPUT_DIR/'evit_code_comparison.csv',index=False); display(EVIT_CODE_COMPARISON)
    fig,ax=plt.subplots(figsize=(10,5),layout='constrained'); strategies=list(dict.fromkeys(METRIC_DF.strategy.tolist())); xx=np.arange(len(strategies)); models=list(dict.fromkeys(METRIC_DF.model.tolist())); width=.24
    for j,model_name in enumerate(models):
        means=[]; stds=[]
        for st in strategies:
            g=METRIC_DF[(METRIC_DF.strategy==st)&(METRIC_DF.model==model_name)]['evit_mAP@100'].astype(float)
            means.append(float(g.mean()) if len(g) else np.nan); stds.append(float(g.std(ddof=1)) if len(g)>1 else 0.)
        ax.bar(xx+(j-(len(models)-1)/2)*width,means,width,yerr=stds,capsize=3,label=model_name)
    ax.scatter(xx,[EVIT_BASELINES[s] for s in strategies],marker='D',color='black',label='Published EViT reference',zorder=5)
    ax.set(xticks=xx,xticklabels=strategies,ylim=(0,1),ylabel='EViT code-style mAP@100',title='Primary post-training comparison')
    ax.grid(axis='y',alpha=.25); ax.legend(frameon=False); savefig('evit_code_comparison_addon'); plt.show()

    _profile_log=_PAPER_ARTIFACT_DIR/'inference_profiles.jsonl'
    _profile_records=[json.loads(line) for line in _profile_log.read_text().splitlines() if line.strip()] if _profile_log.exists() else list(_PAPER_INFERENCE_ROWS)
    INFERENCE_DF=pd.DataFrame(_profile_records).drop_duplicates(subset=['strategy','model','seed','refit'],keep='last')
    INFERENCE_DF.to_csv(OUTPUT_DIR/'inference_profiles.csv',index=False)
    display(INFERENCE_DF)
    if len(INFERENCE_DF):
        fig,ax=plt.subplots(1,2,figsize=(12,4),layout='constrained')
        tags=INFERENCE_DF.strategy+' / '+INFERENCE_DF.model
        ax[0].bar(tags,INFERENCE_DF.milliseconds_per_image,color='#087e8b'); ax[0].set(ylabel='ms per image',title='Measured test inference latency')
        if 'peak_gpu_allocated_MB' in INFERENCE_DF: ax[1].bar(tags,INFERENCE_DF.peak_gpu_allocated_MB,color='#386cb0')
        ax[1].set(ylabel='Peak allocated GPU MB',title='Measured inference GPU memory')
        for a in ax: a.grid(axis='y',alpha=.25); a.tick_params(axis='x',rotation=40)
        savefig('inference_latency_gpu_memory'); plt.show()

    # Retrieval-quality plots and ranked examples for every captured test run.
    for item in captured:
        stem=f"{item['strategy']}_{item['model']}_seed{item['seed']}".replace('/','_')
        y=np.asarray(item['y']); emb=np.asarray(item['emb']); n=len(y); top=item['top']; rel=item['rank_rel']; ap=item['ap']
        np.savez_compressed(OUTPUT_DIR/f'{stem}_raw_retrieval_predictions.npz', embeddings=emb, labels=y,
                            query_dataset_indices=item['indices'], gallery_dataset_indices=item['indices'],
                            ranked_gallery_rows=top, ranked_gallery_dataset_indices=item['indices'][top],
                            retrieved_relevance=rel, per_query_ap_evit_code=ap)
        ks=np.asarray([k for k in (1,5,10,20,50,100) if k<=rel.shape[1]],dtype=int)
        precision=np.asarray([rel[:,:k].sum(1).mean()/k for k in ks]); recall=np.asarray([rel[:,:k].sum(1).mean()/max(np.mean((y[:,None]==y[None,:]).sum(1)-1),1) for k in ks])
        # Per-query denominator for macro recall at each rank.
        totals=np.maximum((y[:,None]==y[None,:]).sum(1)-1,1)
        recall=np.asarray([(rel[:,:k].sum(1)/totals).mean() for k in ks]); cmc=np.asarray([(rel[:,:k].sum(1)>0).mean() for k in ks])
        pd.DataFrame({'k':ks,'precision':precision,'recall':recall,'CMC':cmc}).to_csv(OUTPUT_DIR/f'{stem}_retrieval_at_k.csv',index=False)
        fig,ax=plt.subplots(1,2,figsize=(11,4),layout='constrained')
        ax[0].plot(recall,precision,'o-'); ax[0].set(xlabel='Recall@k',ylabel='Precision@k',title='Precision–recall operating points'); ax[0].grid(alpha=.25)
        ax[1].plot(ks,cmc,'o-'); ax[1].set(xlabel='Rank k',ylabel='Fraction with a relevant result',ylim=(0,1),title='Cumulative match curve'); ax[1].grid(alpha=.25)
        savefig(f'{stem}_retrieval_curves'); plt.show()
        fig,ax=plt.subplots(figsize=(7,4),layout='constrained'); ax.hist(ap,bins=30,color='#087e8b',alpha=.85)
        ax.set(xlabel='Per-query AP (EViT code convention)',ylabel='Queries',title=f"Query AP: {item['strategy']} / {item['model']}"); ax.grid(axis='y',alpha=.2)
        savefig(f'{stem}_query_ap'); plt.show()
        class_ids=np.unique(y); class_ap=np.asarray([ap[y==c].mean() for c in class_ids]); names=[classes[int(c)] for c in class_ids]
        pd.DataFrame({'class_id':class_ids,'class_name':names,'mAP_evit_code':class_ap}).to_csv(OUTPUT_DIR/f'{stem}_per_class_ap.csv',index=False)
        order_cls=np.argsort(class_ap); fig,ax=plt.subplots(figsize=(12,5),layout='constrained')
        ax.bar(np.arange(len(class_ids)),class_ap[order_cls],color='#386cb0'); ax.set(xticks=np.arange(len(class_ids)),xticklabels=np.asarray(names)[order_cls],ylabel='Per-class mAP',ylim=(0,1),title='Per-class retrieval performance')
        ax.tick_params(axis='x',rotation=90,labelsize=6); ax.grid(axis='y',alpha=.2); savefig(f'{stem}_per_class_ap'); plt.show()
        # Query bootstrap interval; resamples queries and describes this test set only.
        rng=np.random.default_rng(2718); boot=np.asarray([ap[rng.integers(0,n,n)].mean() for _ in range(2000)])
        pd.DataFrame([{'mAP_evit_code':ap.mean(),'query_bootstrap_95ci_low':np.percentile(boot,2.5),'query_bootstrap_95ci_high':np.percentile(boot,97.5),'replicates':len(boot)}]).to_csv(OUTPUT_DIR/f'{stem}_query_bootstrap_ci.csv',index=False)
        # PCA overview and category-coded ranked retrieval examples (source images are not in feature bundle).
        emb2=PCA(n_components=2,random_state=0).fit_transform(emb); fig,ax=plt.subplots(figsize=(7,6),layout='constrained')
        sc=ax.scatter(emb2[:,0],emb2[:,1],c=y,s=8,cmap='turbo',alpha=.75,rasterized=True); fig.colorbar(sc,ax=ax,label='Category ID')
        ax.set(xlabel='PC1',ylabel='PC2',title=f"Embedding PCA: {item['strategy']} / {item['model']}"); savefig(f'{stem}_embedding_pca'); plt.show()
        qids=np.linspace(0,n-1,min(8,n),dtype=int); rankn=min(5,top.shape[1]); rows=[]
        for qi in qids: rows.append([classes[int(y[qi])]]+[f"{classes[int(y[j])]} {'✓' if y[j]==y[qi] else '✗'}" for j in top[qi,:rankn]])
        fig,ax=plt.subplots(figsize=(12,5),layout='constrained'); ax.axis('off')
        tab=ax.table(cellText=rows,colLabels=['Query']+[f'Rank {k}' for k in range(1,rankn+1)],loc='center',cellLoc='center'); tab.auto_set_font_size(False); tab.set_fontsize(7); tab.scale(1,1.6)
        ax.set_title(f"Ranked retrieval (✓ relevant, ✗ irrelevant): {item['strategy']} / {item['model']}"); savefig(f'{stem}_ranked_retrieval'); plt.show()
else:
    print('No captured test embeddings yet. Run the original notebook cells above first.')

# %% Notebook cell 42
import shutil, zipfile
from pathlib import Path

EXPORT_DIR=OUTPUT_DIR/'training_ablation_export'
if EXPORT_DIR.exists(): shutil.rmtree(EXPORT_DIR)
EXPORT_DIR.mkdir(parents=True,exist_ok=True)
# Copy the complete run tree (history, checkpoints, selections, and test artifacts).
if RUNS.exists(): shutil.copytree(RUNS,EXPORT_DIR/'runs',dirs_exist_ok=True)
if _PAPER_ARTIFACT_DIR.exists(): shutil.copytree(_PAPER_ARTIFACT_DIR,EXPORT_DIR/'paper_artifacts',dirs_exist_ok=True)
# Copy relevant output-level records, tables, plots, and per-run artifacts.
include_suffix={'.csv','.json','.jsonl','.npy','.npz','.png','.pdf'}
for f in OUTPUT_DIR.iterdir():
    if f.is_file() and (f.suffix.lower() in include_suffix or f.name.startswith('test_ap_')):
        shutil.copy2(f,EXPORT_DIR/f.name)
# Ensure live dataframes are present even if earlier optional cells skipped writing them.
for name,df in [('results_runs',RUNS_DF),('results_summary',SUMMARY),('evit_comparison',COMPARISON),('ablations',ABL_DF)]:
    if isinstance(df,pd.DataFrame): df.to_csv(EXPORT_DIR/f'{name}.csv',index=False)
if BENCH_DF is not None: BENCH_DF.to_csv(EXPORT_DIR/'scaling_benchmark.csv',index=False)
if _PAPER_INFERENCE_ROWS: pd.DataFrame(_PAPER_INFERENCE_ROWS).to_csv(EXPORT_DIR/'inference_profiles.csv',index=False)
manifest=[]
for f in sorted(EXPORT_DIR.rglob('*')):
    if f.is_file(): manifest.append({'path':str(f.relative_to(EXPORT_DIR)),'bytes':f.stat().st_size})
(EXPORT_DIR/'export_manifest.json').write_text(json.dumps({'files':manifest,'strategies':RUN_LIST,'seeds':SEEDS,
    'ablations_enabled':RUN_ABLATIONS,'ablation_rows':len(ABL_DF) if isinstance(ABL_DF,pd.DataFrame) else 0},indent=2))
ZIP_PATH=OUTPUT_DIR/'ciphermamba_training_ablation_export.zip'
with zipfile.ZipFile(ZIP_PATH,'w',compression=zipfile.ZIP_STORED) as zf:
    for f in sorted(EXPORT_DIR.rglob('*')):
        if f.is_file(): zf.write(f,arcname=str(f.relative_to(EXPORT_DIR)))
print({'export_directory':str(EXPORT_DIR),'archive':str(ZIP_PATH),'files':len(manifest),
       'archive_size_GB':round(ZIP_PATH.stat().st_size/2**30,3),
       'training_rows':len(RUNS_DF) if isinstance(RUNS_DF,pd.DataFrame) else 0,
       'ablation_rows':len(ABL_DF) if isinstance(ABL_DF,pd.DataFrame) else 0})
