"""Code extracted verbatim from the final supervised-B seed-1 notebook.

Run through ../run_project.py to preserve notebook shared-state semantics.
"""

# %% Notebook cell 17
def lr_factor(step, total, warm):
    if step < warm: return (step + 1) / max(warm, 1)
    return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warm) / max(total - warm, 1))))

def nonfinite(m):
    return [n for n, v in m.state_dict().items() if v.dtype.is_floating_point and not torch.isfinite(v).all()]

def bn_buffers(mods):
    return [b for m in mods for mod in m.modules() if isinstance(mod, nn.modules.batchnorm._BatchNorm) and mod.track_running_stats
            for b in (mod.running_mean, mod.running_var)]

def train_loop(*, run_dir, sig, label, modules, train_names, opt, epochs, steps_per_epoch, warmup_epochs, batch_iter, step_fn,
               after_step, export, seed, stop_epoch=None, evaluate=None, eval_every=1, patience=None, grad_clip=5.0,
               max_steps=0, max_retries=4):
    run_dir = Path(run_dir); run_dir.mkdir(parents=True, exist_ok=True)
    done_f, last_f, best_f, final_f = run_dir / 'done.json', run_dir / 'last.pt', run_dir / 'best.pt', run_dir / 'final.pt'
    if done_f.exists() and final_f.exists():
        d = json.loads(done_f.read_text())
        if d.get('sig') == sig: print(f'[{label}] cached ({run_dir})'); return d
        print(f'[{label}] configuration changed -> retraining')
        for f in (done_f, last_f, best_f, final_f): f.unlink(missing_ok=True)
    spe = min(steps_per_epoch, max_steps) if max_steps else steps_per_epoch
    last_epoch = stop_epoch or epochs; total, warm = epochs * spe, warmup_epochs * spe
    params = [p for g in opt.param_groups for p in g['params']]; base_lrs = [g['lr'] for g in opt.param_groups]
    bn_bufs = bn_buffers([modules[n] for n in train_names]); rng = np.random.default_rng(seed)
    st = {'epoch': 0, 'step': 0, 'hist': [], 'best': -1.0, 'best_epoch': 0, 'stale': 0, 'use_amp': AMP, 'lr_scale': 1.0, 'retries': 0, 'minutes': 0.0}
    if last_f.exists():
        ck = torch.load(last_f, map_location=DEVICE, weights_only=False)
        if ck['sig'] == sig:
            for k, m in modules.items(): m.load_state_dict(ck['modules'][k])
            opt.load_state_dict(ck['opt']); st = ck['st']; rng.bit_generator.state = ck['np_rng']
            torch.set_rng_state(ck['torch_rng'].cpu())
            if torch.cuda.is_available() and ck.get('cuda_rng') is not None: torch.cuda.set_rng_state_all([s.cpu() for s in ck['cuda_rng']])
            print(f'[{label}] resumed after epoch {st["epoch"]}')
    scaler = torch.amp.GradScaler('cuda', init_scale=2.**12, enabled=st['use_amp'])
    snap = lambda: {'modules': {k: copy.deepcopy(m.state_dict()) for k, m in modules.items()}, 'opt': copy.deepcopy(opt.state_dict()), 'st': copy.deepcopy(st)}
    good = snap(); t_session = time.time(); min0 = st['minutes']
    while st['epoch'] < last_epoch:
        epoch = st['epoch'] + 1; use_amp = st['use_amp']
        for n in train_names: modules[n].train()
        t = time.time(); tot = 0.; nb = bad = amp_skips = n_steps = 0
        for bidx in batch_iter(rng):
            if n_steps >= spe: break
            n_steps += 1
            f = st['lr_scale'] * lr_factor(st['step'], total, warm)
            for g, b in zip(opt.param_groups, base_lrs): g['lr'] = b * f
            st['step'] += 1; opt.zero_grad(set_to_none=True)
            with torch.no_grad(): saved = [b.clone() for b in bn_bufs]
            loss, commit = step_fn(bidx, epoch, use_amp)
            if not torch.isfinite(loss):
                with torch.no_grad():
                    for b, s in zip(bn_bufs, saved): b.copy_(s)
                bad += 1; continue
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_(params, grad_clip); ok = bool(torch.isfinite(gn))
            if use_amp: scaler.step(opt); scaler.update()          # GradScaler skips the update on inf/nan gradients
            elif ok: opt.step()
            if ok:
                after_step()
                if commit is not None: commit()
                tot += float(loss); nb += 1
            elif use_amp: amp_skips += 1                           # normal loss-scale search, forward was finite
            else: bad += 1
        broken = [f'{k}.{n}' for k, m in modules.items() for n in nonfinite(m)]
        if broken or bad > 0.2 * max(n_steps, 1) or amp_skips > 0.5 * max(n_steps, 1):
            retries = st['retries'] + 1
            if retries > max_retries:
                raise FloatingPointError(f'[{label}] epoch {epoch} unstable after {max_retries} retries: bad={bad}, amp_skips={amp_skips}, {broken[:5]}')
            for k, m in modules.items(): m.load_state_dict(good['modules'][k])
            amp_now, scale_now = st['use_amp'], st['lr_scale']           # escalation persists across repeated rollbacks
            opt.load_state_dict(copy.deepcopy(good['opt'])); st = copy.deepcopy(good['st'])
            st.update(retries=retries, use_amp=amp_now, lr_scale=scale_now)
            if st['use_amp']: st['use_amp'] = False
            else: st['lr_scale'] *= 0.5
            scaler = torch.amp.GradScaler('cuda', init_scale=2.**12, enabled=st['use_amp'])
            print(f'!! [{label}] epoch {epoch}: bad={bad}, amp_skips={amp_skips}, non-finite={broken[:3]} -> rollback, fp32={not st["use_amp"]}, lr x{st["lr_scale"]}')
            continue
        st['epoch'] = epoch
        row = {'epoch': epoch, 'loss': tot / max(nb, 1), 'bad': bad, 'amp_skips': amp_skips, 'lr': opt.param_groups[0]['lr'],
               'fp32': not st['use_amp'], 'sec': round(time.time() - t, 1)}
        if evaluate is not None and (epoch % eval_every == 0 or epoch == last_epoch):
            score, extra = evaluate(epoch); row['val_mAP@100'] = score; row.update(extra)
            if score > st['best']:
                st['best'], st['best_epoch'], st['stale'] = score, epoch, 0; torch.save(export(), best_f)
            else: st['stale'] += 1
        st['hist'].append(row); st['minutes'] = min0 + (time.time() - t_session) / 60
        good = snap()
        torch.save({'sig': sig, 'modules': {k: m.state_dict() for k, m in modules.items()}, 'opt': opt.state_dict(), 'st': st,
                    'np_rng': rng.bit_generator.state, 'torch_rng': torch.get_rng_state(),
                    'cuda_rng': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}, last_f)
        (run_dir / 'history.json').write_text(json.dumps(st['hist'], indent=1))
        if epoch == 1 or epoch % 5 == 0 or epoch == last_epoch or (evaluate is not None and st['stale'] == 0 and 'val_mAP@100' in row):
            print(f'[{label}]', {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})
        if evaluate is not None and patience and st['stale'] >= patience: print(f'[{label}] early stop at epoch {epoch}'); break
        if time.time() > DEADLINE: raise TimeBudgetExceeded(f'[{label}] session budget reached after epoch {epoch}; checkpoint saved in {last_f}')
    if evaluate is not None and best_f.exists(): shutil.copy2(best_f, final_f)
    else: torch.save(export(), final_f)
    d = {'sig': sig, 'best_epoch': st['best_epoch'] if evaluate is not None else st['epoch'],
         'best_score': st['best'] if evaluate is not None else None, 'epochs_run': st['epoch'], 'minutes': round(st['minutes'], 1),
         'fp32_fallback': not st['use_amp'] if AMP else None, 'hist': st['hist']}
    done_f.write_text(json.dumps(d, indent=1)); last_f.unlink(missing_ok=True)
    return d
print('engine ready')

# %% Notebook cell 19
@torch.no_grad()
def compute_descriptors(model, kind, idx, bs=256):
    """All candidate retrieval descriptors for images idx. Labels are not read."""
    model.eval(); outs = defaultdict(list); S = STORE
    for s in range(0, len(idx), bs):
        x, h = S.batch_unlabeled(idx[s:s + bs])
        for amp_on in ([True, False] if AMP else [False]):            # fp16 first, recompute a batch in fp32 if it overflowed
            with amp_ctx(amp_on):
                if kind == 'unsup': z, e, f, p = model(x, h, out='all')
                else: z, e, f = model.net(x, h, out='all')
            d = {'embedding': z.float(), 'pooled': F.normalize(f.float(), dim=-1)}
            if kind == 'unsup': d['projection'] = p.float()
            else:
                cos = F.linear(z.float(), F.normalize(model.arc.W.float(), dim=-1))
                d['proxy_cos'] = F.normalize(cos, dim=-1)                       # similarity profile to the training-class proxies
                d['proxy_softmax'] = torch.softmax(model.arc.s * cos, -1)       # class-posterior descriptor
                d['emb+proxy'] = F.normalize(torch.cat([z.float(), F.normalize(cos, dim=-1)], -1), dim=-1)
            if all(torch.isfinite(v).all() for v in d.values()): break
        for k, v in d.items(): outs[k].append(v.cpu())
    D = {k: torch.cat(v).numpy() for k, v in outs.items()}
    for k, v in D.items():
        if not np.isfinite(v).all(): raise FloatingPointError(f'non-finite {k} descriptors')
    return D

def unsup_dir(proto, cfg, seed): return RUNS / f'unsup_{proto}' / f'{cfg.backbone}-{sig_of(cfg, "unsup", proto)}' / f'seed{seed}'

def run_unsup(proto, cfg, seed):
    ucfg = unsup_model_cfg(cfg); P = PROTOCOLS[proto]; S = get_store(proto); rd = unsup_dir(proto, cfg, seed)
    seed_all(seed)
    model = MoCoNet(ucfg).to(DEVICE); key = EMA(model, cfg.u_m); queue = MoCoQueue(cfg.u_dim, cfg.u_queue).to(DEVICE)
    opt = torch.optim.AdamW(param_groups(model.named_parameters(), cfg.u_lr, cfg.weight_decay), betas=(0.9, 0.999))
    tr = P['train']; bs = cfg.u_batch; spe = len(tr) // bs; A_ = aug_params(cfg, 'u_')
    def batches(rng):
        perm = rng.permutation(tr)
        for s in range(spe): yield perm[s * bs:(s + 1) * bs]
    def step_fn(bidx, epoch, use_amp):
        x, h = S.batch_unlabeled(bidx); n = len(bidx)
        x1, h1 = augment(x, h, A_, torch.randperm(n, device=DEVICE)); x2, h2 = augment(x, h, A_, torch.randperm(n, device=DEVICE))
        xx, hh = torch.cat([x1, x2]), torch.cat([h1, h2])
        with amp_ctx(use_amp):
            q = model(xx, hh)
            with torch.no_grad(): key.model.eval(); k = key.model(xx, hh)
        q1, q2 = q.float().chunk(2); k1, k2 = k.float().chunk(2); neg = queue.q.clone()
        loss = 0.5 * (info_nce(q1, k2, neg, cfg.u_t) + info_nce(q2, k1, neg, cfg.u_t))
        return loss, (lambda: queue.enqueue(k))
    def evaluate(epoch):        # validation labels are used ONLY here, to pick the checkpoint
        r = retrieval_map(compute_descriptors(key.model, 'unsup', P['val'])['embedding'], labels[P['val']])
        return r['mAP@100'], {}
    res = train_loop(run_dir=rd, sig=sig_of(cfg, 'unsup', proto), label=f'unsup_{proto}/{cfg.backbone}/seed{seed}',
                     modules={'model': model, 'key': key.model, 'queue': queue}, train_names=['model'], opt=opt,
                     epochs=cfg.u_epochs, steps_per_epoch=spe, warmup_epochs=cfg.u_warmup, batch_iter=batches, step_fn=step_fn,
                     after_step=lambda: key.update(model), export=lambda: key.model.state_dict(), seed=seed,
                     evaluate=evaluate, eval_every=cfg.u_eval_every, patience=cfg.u_patience, grad_clip=cfg.grad_clip,
                     max_steps=cfg.max_steps_per_epoch)
    out = MoCoNet(ucfg).to(DEVICE); out.load_state_dict(torch.load(rd / 'final.pt', map_location=DEVICE, weights_only=True)); out.eval()
    del model, key, queue, opt
    return out, res, rd

# %% Notebook cell 21
def load_backbone(net, unsup_state):
    own = net.state_dict(); take = {}
    for k, v in unsup_state.items():
        if k.startswith('net.') and not k.startswith('net.head.1.'):        # skip the LayerNorm of the MoCo head (BN here)
            kk = k[4:]
            if kk in own and own[kk].shape == v.shape: take[kk] = v
    net.load_state_dict(take, strict=False)
    return len(take), len(own)

def run_sup_phase(proto, cfg, seed, phase, run_dir, init_state=None, stop_epoch=None):
    P = PROTOCOLS[proto]; S = get_store(proto); tr = P['fit'] if phase == 'select' else P['train']
    cls = np.unique(labels[tr]); lookup = torch.full((NUM_CLASSES,), -1, dtype=torch.long, device=DEVICE)
    lookup[torch.as_tensor(cls, device=DEVICE)] = torch.arange(len(cls), device=DEVICE)
    seed_all(seed); model = SupNet(cfg, len(cls)).to(DEVICE)
    if init_state is not None and not (Path(run_dir) / 'done.json').exists():
        n, tot = load_backbone(model.net, init_state); print(f'  init from MoCo: {n}/{tot} backbone tensors')
    temp = LearnableTemperature(cfg.s_supcon_temp).to(DEVICE)
    groups = param_groups(model.net.named_parameters(), cfg.s_lr * cfg.s_backbone_lr_mult, cfg.weight_decay)
    groups.append({'params': list(model.arc.parameters()) + list(temp.parameters()), 'weight_decay': 0., 'lr': cfg.s_lr * cfg.s_head_lr_mult})
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.999)); ema = EMA(model, cfg.s_ema)
    Pc, K = cfg.s_classes_per_batch, cfg.s_samples_per_class; spe = len(tr) // (Pc * K); A_ = aug_params(cfg, 's_')
    def step_fn(bidx, epoch, use_amp):
        x, h, y = S.batch(bidx); y = lookup[y]
        x, h = augment(x, h, A_, same_class_partner(len(y), K, DEVICE))
        m_now = cfg.s_arc_margin * min(1., epoch / max(cfg.s_margin_warmup, 1))
        with amp_ctx(use_amp): z = model.net(x, h)
        loss = z.new_zeros(())
        if cfg.s_arc_weight > 0: loss = loss + cfg.s_arc_weight * F.cross_entropy(model.arc(z, y, m_now), y, label_smoothing=cfg.s_label_smoothing)
        if cfg.s_supcon_weight > 0: loss = loss + cfg.s_supcon_weight * supcon(z, y, temp())
        return loss, None
    def evaluate(epoch):
        r = retrieval_map(compute_descriptors(ema.model, 'sup', P['val'])['embedding'], labels[P['val']])
        return r['mAP@100'], {'temp': float(temp())}
    res = train_loop(run_dir=run_dir, sig=sig_of(cfg, 'sup', proto) + f'-{phase}-{stop_epoch}', label=f'sup_{proto}/{cfg.name}/{phase}/seed{seed}',
                     modules={'model': model, 'ema': ema.model, 'temp': temp}, train_names=['model', 'temp'], opt=opt,
                     epochs=cfg.s_epochs, stop_epoch=stop_epoch, steps_per_epoch=spe, warmup_epochs=cfg.s_warmup,
                     batch_iter=lambda rng: pk_batches(tr, Pc, K, rng), step_fn=step_fn, after_step=lambda: ema.update(model),
                     export=lambda: ema.model.state_dict(), seed=seed, evaluate=evaluate if phase == 'select' else None,
                     patience=cfg.s_patience if phase == 'select' else None, grad_clip=cfg.grad_clip, max_steps=cfg.max_steps_per_epoch)
    out = SupNet(cfg, len(cls)).to(DEVICE); out.load_state_dict(torch.load(Path(run_dir) / 'final.pt', map_location=DEVICE, weights_only=True)); out.eval()
    del model, ema, opt
    return out, res

# %% Notebook cell 23
def alpha_qe(z, k, alpha):
    if k <= 1: return np.asarray(z)
    z = F.normalize(torch.as_tensor(np.asarray(z), device=DEVICE, dtype=torch.float32), dim=1)
    w, ix = (z @ z.T).topk(k, dim=1)                       # includes the query itself (rank 0)
    w = w.clamp_min(0) ** alpha
    return F.normalize((w.unsqueeze(-1) * z[ix]).sum(1), dim=1).cpu().numpy()

def select_on_val(Dv, yv):
    scores = {k: retrieval_map(v, yv)['mAP@100'] for k, v in Dv.items()}
    best = max(scores, key=scores.get)
    grid = [(k, a, retrieval_map(alpha_qe(Dv[best], k, a), yv)['mAP@100']) for k in (1, 2, 3, 5, 10) for a in (0., 1., 3.)] if USE_AQE else [(1, 0., scores[best])]
    k, a, s = max(grid, key=lambda t: t[2])
    return {'descriptor': best, 'desc_val': scores, 'aqe': {'k': int(k), 'alpha': float(a), 'val_mAP@100': float(s)}}

def test_metrics(Dt, yt, sel):
    row = {f'test[{k}]': retrieval_map(v, yt)['mAP@100'] for k, v in Dt.items()}
    r, ap = retrieval_map(Dt[sel['descriptor']], yt, return_per_query=True)
    row.update({'descriptor': sel['descriptor'], 'test_mAP@100': r['mAP@100'], 'test_mAP@100_topknorm': r['mAP@100_topknorm'], 'test_P@10': r['P@10']})
    if USE_AQE:
        q = retrieval_map(alpha_qe(Dt[sel['descriptor']], sel['aqe']['k'], sel['aqe']['alpha']), yt)
        row.update({'test_mAP@100_aQE': q['mAP@100'], 'aQE': f"k={sel['aqe']['k']},a={sel['aqe']['alpha']}"})
    return row, ap
