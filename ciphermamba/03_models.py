"""Code extracted verbatim from the final supervised-B seed-1 notebook.

Run through ../run_project.py to preserve notebook shared-state semantics.
"""

# %% Notebook cell 13
def scan_orders(mode, h, w):
    g = torch.arange(h * w).reshape(h, w)
    row, col = g.reshape(-1), g.t().reshape(-1)
    snake_r = torch.cat([g[i] if i % 2 == 0 else g[i].flip(0) for i in range(h)])
    snake_c = torch.cat([g[:, j] if j % 2 == 0 else g[:, j].flip(0) for j in range(w)])
    table = {'row': [row], 'col': [col], 'row_bi': [row, row.flip(0)], 'col_bi': [col, col.flip(0)],
             'cross4': [row, row.flip(0), col, col.flip(0)], 'snake4': [snake_r, snake_r.flip(0), snake_c, snake_c.flip(0)]}
    return torch.stack(table[mode])

class TorchMamba(nn.Module):
    """Pure-PyTorch Mamba (same parameterisation as mamba_ssm.Mamba, sequential scan). Fallback / CPU tests only."""
    def __init__(self, d_model, d_state=16, d_conv=4, expand=2):
        super().__init__(); di = expand * d_model; self.dt_rank = math.ceil(d_model / 16); self.ds = d_state
        self.in_proj = nn.Linear(d_model, 2 * di, bias=False)
        self.conv1d = nn.Conv1d(di, di, d_conv, groups=di, padding=d_conv - 1)
        self.x_proj = nn.Linear(di, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, di)
        dt = torch.exp(torch.rand(di) * (math.log(0.1) - math.log(1e-3)) + math.log(1e-3)).clamp(min=1e-4)
        with torch.no_grad(): self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))
        self.A_log = nn.Parameter(torch.log(torch.arange(1, d_state + 1, dtype=torch.float32).repeat(di, 1))); self.A_log._no_weight_decay = True
        self.D = nn.Parameter(torch.ones(di)); self.D._no_weight_decay = True
        self.out_proj = nn.Linear(di, d_model, bias=False)
    def forward(self, x):
        L = x.shape[1]; xz = self.in_proj(x); u, z = xz.chunk(2, -1)
        u = F.silu(self.conv1d(u.transpose(1, 2))[..., :L]).transpose(1, 2)
        dt, Bm, Cm = self.x_proj(u).split([self.dt_rank, self.ds, self.ds], -1)
        dt = F.softplus(self.dt_proj(dt)).float(); A = -torch.exp(self.A_log.float()); uf = u.float()
        h = x.new_zeros((x.shape[0], u.shape[-1], self.ds), dtype=torch.float32); ys = []
        for t in range(L):
            h = torch.exp(dt[:, t, :, None] * A) * h + (dt[:, t, :, None] * Bm[:, t, None, :].float()) * uf[:, t, :, None]
            ys.append((h * Cm[:, t, None, :].float()).sum(-1))
        y = torch.stack(ys, 1) + uf * self.D
        return self.out_proj((y * F.silu(z.float())).to(x.dtype))

def make_mamba(cfg):
    cls = MambaCUDA if MAMBA_BACKEND == 'cuda' else TorchMamba
    return cls(d_model=cfg.d_model, d_state=cfg.d_state, d_conv=cfg.d_conv, expand=cfg.expand)

class ScanMixer(nn.Module):
    def __init__(self, cfg, grid):
        super().__init__(); o = scan_orders(cfg.scan, *grid)
        self.register_buffer('orders', o, persistent=False); self.register_buffer('inverse', torch.argsort(o, dim=1), persistent=False)
        self.mambas = nn.ModuleList([make_mamba(cfg) for _ in range(1 if cfg.share_scan else len(o))])
    def forward(self, x):
        K = self.orders.shape[0]
        if len(self.mambas) == 1 and K > 1:          # shared weights: all scan directions in one batched call
            ys = self.mambas[0](torch.cat([x[:, self.orders[k]] for k in range(K)], 0)).chunk(K, 0)
            return sum(ys[k][:, self.inverse[k]] for k in range(K)) / K
        return sum(m(x[:, self.orders[k]])[:, self.inverse[k]] for k, m in enumerate(self.mambas)) / K

class AttentionMixer(nn.Module):
    def __init__(self, cfg):
        super().__init__(); self.h = cfg.n_heads; self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model); self.proj = nn.Linear(cfg.d_model, cfg.d_model)
    def forward(self, x):
        B_, N, D = x.shape
        q, k, v = self.qkv(x).view(B_, N, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        return self.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B_, N, D))

class DropPath(nn.Module):
    def __init__(self, p=0.): super().__init__(); self.p = p
    def forward(self, x):
        if not self.training or self.p == 0: return x
        keep = 1 - self.p
        return x * x.new_empty((x.shape[0],) + (1,) * (x.ndim - 1)).bernoulli_(keep) / keep

class Block(nn.Module):
    def __init__(self, cfg, dp, grid):
        super().__init__(); d = cfg.d_model; hid = int(d * cfg.mlp_ratio)
        self.n1 = nn.LayerNorm(d); self.mix = ScanMixer(cfg, grid) if cfg.backbone == 'mamba' else AttentionMixer(cfg)
        self.n2 = nn.LayerNorm(d); self.mlp = nn.Sequential(nn.Linear(d, hid), nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(hid, d))
        self.drop = nn.Dropout(cfg.dropout); self.dp = DropPath(dp)
        self.g1 = nn.Parameter(torch.full((d,), cfg.layer_scale)) if cfg.layer_scale > 0 else None
        self.g2 = nn.Parameter(torch.full((d,), cfg.layer_scale)) if cfg.layer_scale > 0 else None
    def forward(self, x):
        y = self.mix(self.n1(x)); y = y * self.g1 if self.g1 is not None else y
        x = x + self.dp(self.drop(y))
        y = self.mlp(self.n2(x)); y = y * self.g2 if self.g2 is not None else y
        return x + self.dp(self.drop(y))

class CipherNet(nn.Module):
    """tokens (B,N,LOCAL_DIM) + huffman (B,HUFF_DIM) -> L2-normalised embedding."""
    def __init__(self, cfg, grid=None):
        super().__init__(); self.cfg = cfg; d = cfg.d_model; grid = grid or (GRID_H, GRID_W)
        self.inp = nn.Sequential(nn.Linear(LOCAL_DIM, d), nn.LayerNorm(d))
        self.pos = nn.Parameter(torch.zeros(1, grid[0] * grid[1], d)) if cfg.pos_embed else None
        if self.pos is not None: nn.init.trunc_normal_(self.pos, std=.02)
        self.blocks = nn.ModuleList([Block(cfg, cfg.drop_path * i / max(cfg.depth - 1, 1), grid) for i in range(cfg.depth)])
        self.norm = nn.LayerNorm(d)
        self.huff = nn.Sequential(nn.Linear(HUFF_DIM, d), nn.GELU(), nn.LayerNorm(d)) if cfg.use_huffman else None
        self.film = nn.Linear(d, d) if (cfg.use_huffman and cfg.fusion == 'early') else None
        if cfg.pooling == 'attn':
            self.pool_q = nn.Parameter(torch.zeros(1, 1, d)); self.pool_attn = nn.MultiheadAttention(d, cfg.n_heads, batch_first=True)
        pooled = d * (2 if cfg.pooling == 'mean_max' else 1)
        self.feat_dim = pooled + (d if cfg.use_huffman else 0)
        norm = {'bn': nn.BatchNorm1d, 'ln': nn.LayerNorm, 'none': nn.Identity}[cfg.head_norm]
        self.head = nn.Sequential(nn.Linear(self.feat_dim, cfg.embedding_dim), norm(cfg.embedding_dim))
    def forward(self, x, h, out='z'):
        hf = None
        if self.huff is not None:
            with torch.autocast(device_type=DEVICE.type, enabled=False): hf = self.huff(h.float())
        x = self.inp(x)
        if self.pos is not None: x = x + self.pos
        if self.film is not None: x = x + self.film(hf)[:, None].to(x.dtype)
        for b in self.blocks: x = b(x)
        x = self.norm(x)
        if self.cfg.pooling == 'mean': f = x.mean(1)
        elif self.cfg.pooling == 'mean_max': f = torch.cat([x.mean(1), x.amax(1)], -1)
        else: f = self.pool_attn(self.pool_q.expand(len(x), -1, -1).to(x.dtype), x, x, need_weights=False)[0][:, 0]
        f = f.float()
        if hf is not None: f = torch.cat([f, hf.float()], -1)
        with torch.autocast(device_type=DEVICE.type, enabled=False):      # fp32 head (BatchNorm stats never see fp16 overflow)
            e = self.head(f); z = F.normalize(e, dim=-1)
        return (z, e, f) if out == 'all' else z

# %% Notebook cell 15
@dataclass
class Cfg:
    name: str = 'ciphermamba'
    # ---- model ----
    backbone: str = 'mamba'          # 'mamba' | 'transformer'
    scan: str = 'cross4'             # 'row' | 'col' | 'row_bi' | 'col_bi' | 'cross4' | 'snake4'
    share_scan: bool = False         # one Mamba shared by all scan directions (faster) vs one per direction
    d_model: int = 128
    depth: int = 4
    d_state: int = 16
    d_conv: int = 4
    expand: int = 2
    n_heads: int = 4
    mlp_ratio: float = 2.0
    embedding_dim: int = 256
    dropout: float = 0.1
    drop_path: float = 0.1
    layer_scale: float = 0.1         # 0 disables LayerScale
    pos_embed: bool = True
    use_huffman: bool = True
    fusion: str = 'late'             # 'late' (concat after pooling) | 'early' (Huffman FiLM-bias on every token + late concat)
    pooling: str = 'mean'            # 'mean' | 'mean_max' | 'attn'
    head_norm: str = 'bn'            # supervised: BNNeck; unsupervised runs always use 'ln' (no batch-statistics shortcut for MoCo)
    weight_decay: float = 0.05
    grad_clip: float = 5.0
    max_steps_per_epoch: int = 0     # 0 = full epochs (only the smoke budget limits this)
    # ---- supervised (s_) ----
    s_epochs: int = 150
    s_patience: int = 30
    s_warmup: int = 5
    s_lr: float = 5e-4
    s_backbone_lr_mult: float = 1.0
    s_head_lr_mult: float = 5.0
    s_classes_per_batch: int = 32
    s_samples_per_class: int = 4
    s_ema: float = 0.998
    s_arc_weight: float = 1.0
    s_arc_scale: float = 30.0
    s_arc_margin: float = 0.3
    s_margin_warmup: int = 10
    s_label_smoothing: float = 0.1
    s_supcon_weight: float = 0.5
    s_supcon_temp: float = 0.1
    s_swap: float = 0.15             # fraction of token positions randomly permuted (EViT random swapping)
    s_splice: float = 0.3            # max area fraction of a grid rectangle spliced from another image of the SAME class
    s_splice_prob: float = 0.5
    s_token_drop: float = 0.1
    s_channel_drop: float = 0.1
    s_noise: float = 0.05
    s_huff_drop: float = 0.1
    s_init_from_unsup: bool = True
    # ---- unsupervised MoCo (u_) ----
    u_epochs: int = 80
    u_warmup: int = 5
    u_lr: float = 5e-4
    u_batch: int = 128
    u_dim: int = 128
    u_queue: int = 4096
    u_m: float = 0.99
    u_t: float = 0.2
    u_eval_every: int = 5
    u_patience: int = 6              # in evaluations (6 x 5 = 30 epochs)
    u_swap: float = 0.3
    u_splice: float = 0.25           # spliced from a RANDOM image (label-free); kept small so the view keeps its identity
    u_splice_prob: float = 0.5
    u_token_drop: float = 0.3
    u_channel_drop: float = 0.2
    u_noise: float = 0.2
    u_huff_drop: float = 0.2

BUDGETS = {
    'full': {},
    'fast': dict(s_epochs=60, s_patience=15, u_epochs=35, u_patience=3),
    'smoke': dict(d_model=16, depth=1, d_state=4, n_heads=2, embedding_dim=16, s_epochs=3, s_patience=2, s_warmup=1, s_margin_warmup=1,
                  u_epochs=2, u_warmup=1, u_eval_every=1, u_patience=2, u_queue=64, u_batch=32, u_dim=16, s_classes_per_batch=8,
                  s_samples_per_class=4, s_ema=0.9, max_steps_per_epoch=3),
}
SIG_VERSION = 'v2.0'
MAIN_CFG = replace(Cfg(), **{**BUDGETS[BUDGET], 's_init_from_unsup': SUP_INIT_FROM_UNSUP, **CFG_OVERRIDES})   # later keys win
TRANSFORMER_CFG = replace(MAIN_CFG, name='evit_transformer', backbone='transformer')

def sig_of(cfg, scope, proto):
    d = asdict(cfg); d.pop('name')
    if scope == 'unsup': d = {k: v for k, v in d.items() if not k.startswith('s_')}; d['head_norm'] = 'ln'
    d.update(_proto=proto, _transforms=[TRANSFORMS[proto]['huff'], TRANSFORMS[proto]['local']], _split=[SPLIT_SEED, CLASS_SPLIT_SEED],
             _data=[N_IMAGES, N_TOKENS, LOCAL_DIM, HUFF_DIM], _v=SIG_VERSION)
    return hashlib.sha1(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()[:10]

# ---------------- augmentations (all on standardized GPU tensors) ----------------
def token_swap(x, frac):
    """EViT random swapping: a random subset (frac) of token positions is permuted among itself, per sample."""
    B_, N, _ = x.shape
    mask = torch.rand(B_, N, device=x.device) < frac
    ar = torch.arange(N, device=x.device).expand(B_, N)
    posA = torch.argsort(torch.where(mask, ar, ar + N), dim=1)                               # masked positions first, ascending
    posB = torch.argsort(torch.where(mask, torch.rand(B_, N, device=x.device), 1.0 + ar.float()), dim=1)  # masked first, shuffled
    src = torch.empty_like(posA).scatter_(1, posA, posB)                                       # identity on unmasked positions
    return torch.gather(x, 1, src[..., None].expand_as(x))

def rect_mask(B_, frac_max, device):
    area = torch.empty(B_, device=device).uniform_(frac_max / 4, frac_max) * GRID_H * GRID_W
    ratio = torch.exp(torch.empty(B_, device=device).uniform_(math.log(.5), math.log(2.)))
    hh = torch.sqrt(area * ratio).round().clamp(1, GRID_H).long(); ww = (area / hh).round().clamp(1, GRID_W).long()
    top = (torch.rand(B_, device=device) * (GRID_H - hh + 1)).long(); left = (torch.rand(B_, device=device) * (GRID_W - ww + 1)).long()
    r = torch.arange(GRID_H, device=device)[None, :, None]; c = torch.arange(GRID_W, device=device)[None, None, :]
    m = (r >= top[:, None, None]) & (r < (top + hh)[:, None, None]) & (c >= left[:, None, None]) & (c < (left + ww)[:, None, None])
    return m.reshape(B_, -1)

def splice(x, h, partner, frac_max, prob):
    """EViT-style splicing: a grid rectangle of tokens is replaced by the same rectangle of a partner image;
    the global Huffman descriptor is mixed in proportion to the spliced area."""
    B_ = x.shape[0]
    m = rect_mask(B_, frac_max, x.device) & (torch.rand(B_, device=x.device) < prob)[:, None]
    x = torch.where(m[..., None], x[partner], x)
    a = m.float().mean(1, keepdim=True)
    return x, (1 - a) * h + a * h[partner]

def augment(x, h, a, partner=None):
    if a['swap'] > 0: x = token_swap(x, a['swap'])
    if partner is not None and a['splice_prob'] > 0 and a['splice'] > 0: x, h = splice(x, h, partner, a['splice'], a['splice_prob'])
    B_, N, D = x.shape
    if a['token_drop'] > 0: x = x * (torch.rand(B_, N, 1, device=x.device) >= a['token_drop'])
    if a['channel_drop'] > 0: x = x * (torch.rand(B_, 1, D, device=x.device) >= a['channel_drop'])
    if a['noise'] > 0: x = x + a['noise'] * torch.randn_like(x); h = h + a['noise'] * torch.randn_like(h)
    if a['huff_drop'] > 0: h = h * (torch.rand_like(h) >= a['huff_drop'])
    return x, h

def aug_params(cfg, prefix):
    return {k: getattr(cfg, prefix + k) for k in ('swap', 'splice', 'splice_prob', 'token_drop', 'channel_drop', 'noise', 'huff_drop')}

def same_class_partner(B_, K, device):
    idx = torch.arange(B_, device=device)
    if K < 2: return idx
    return (idx // K) * K + (idx % K + torch.randint(1, K, (B_,), device=device)) % K

# ---------------- losses / heads ----------------
class ArcFace(nn.Module):
    def __init__(self, dim, n, s, m):
        super().__init__(); self.W = nn.Parameter(torch.empty(n, dim)); nn.init.xavier_normal_(self.W); self.s = s; self.m = m
    def forward(self, z, y, m=None):
        m = self.m if m is None else m
        c = F.linear(F.normalize(z.float(), dim=-1), F.normalize(self.W.float(), dim=-1)).clamp(-1 + 1e-7, 1 - 1e-7)
        phi = torch.cos(torch.acos(c) + m)
        phi = torch.where(c > math.cos(math.pi - m), phi, c - math.sin(math.pi - m) * m)
        return self.s * torch.where(F.one_hot(y, c.shape[1]).bool(), phi, c)

class LearnableTemperature(nn.Module):
    def __init__(self, init): super().__init__(); self.log_t = nn.Parameter(torch.tensor(math.log(init)))
    def forward(self): return self.log_t.exp().clamp(.03, .5)

def supcon(z, y, T):
    z = F.normalize(z.float(), dim=1); logits = z @ z.T / T
    eye = torch.eye(len(z), device=z.device, dtype=torch.bool)
    logits = logits.masked_fill(eye, -1e9); pos = (y[:, None] == y[None, :]) & ~eye
    logp = logits - torch.logsumexp(logits, 1, keepdim=True)
    return -((logp * pos).sum(1) / pos.sum(1).clamp_min(1)).mean()

def info_nce(q, k, negatives, T):
    l_pos = (q * k).sum(1, keepdim=True); l_neg = q @ negatives.T
    logits = torch.cat([l_pos, l_neg], 1) / T
    return F.cross_entropy(logits, torch.zeros(len(q), dtype=torch.long, device=q.device))

class MoCoQueue(nn.Module):
    def __init__(self, dim, size):
        super().__init__()
        self.register_buffer('q', F.normalize(torch.randn(size, dim), dim=1)); self.register_buffer('ptr', torch.zeros((), dtype=torch.long))
    @torch.no_grad()
    def enqueue(self, k):
        n, size = len(k), self.q.shape[0]; p = int(self.ptr)
        self.q[(torch.arange(n, device=k.device) + p) % size] = k.float(); self.ptr.fill_((p + n) % size)

class EMA:
    def __init__(self, model, decay):
        self.decay = decay; self.model = copy.deepcopy(model).eval()
        for p in self.model.parameters(): p.requires_grad_(False)
    @torch.no_grad()
    def update(self, model):
        for e, p in zip(self.model.state_dict().values(), model.state_dict().values()):
            if e.dtype.is_floating_point: e.mul_(self.decay).add_(p.detach(), alpha=1 - self.decay)
            else: e.copy_(p)

class SupNet(nn.Module):
    def __init__(self, cfg, n_classes):
        super().__init__(); self.net = CipherNet(cfg); self.arc = ArcFace(cfg.embedding_dim, n_classes, cfg.s_arc_scale, cfg.s_arc_margin)

class MoCoNet(nn.Module):
    def __init__(self, cfg):
        super().__init__(); self.net = CipherNet(cfg)
        self.proj = nn.Sequential(nn.Linear(cfg.embedding_dim, 512), nn.GELU(), nn.Linear(512, cfg.u_dim))
    def forward(self, x, h, out='p'):
        z, e, f = self.net(x, h, out='all')
        with torch.autocast(device_type=DEVICE.type, enabled=False): p = F.normalize(self.proj(e.float()), dim=-1)
        return (z, e, f, p) if out == 'all' else p

def unsup_model_cfg(cfg): return replace(cfg, head_norm='ln')

def param_groups(named, lr, wd):
    dec, nodec = [], []
    for n, p in named:
        if p.requires_grad: (nodec if p.ndim <= 1 or n.endswith('pos') or getattr(p, '_no_weight_decay', False) else dec).append(p)
    return [{'params': dec, 'weight_decay': wd, 'lr': lr}, {'params': nodec, 'weight_decay': 0., 'lr': lr}]

# quick self-checks of the augmentations
_x = torch.arange(2 * N_TOKENS, dtype=torch.float32, device=DEVICE).view(2, N_TOKENS, 1)
assert torch.equal(token_swap(_x, 0.3).sort(1).values, _x) and torch.equal(token_swap(_x, 0.0), _x)
assert same_class_partner(8, 4, DEVICE).view(2, 4).div(4, rounding_mode='floor').eq(torch.tensor([[0], [1]], device=DEVICE)).all()
print('model + augmentation + loss definitions ready')
