"""
Experiment 0002: Untied Zero-Init LM Head + Decoupled Embed LR + Causal Canon Conv + Tuned Muon
  - Parent: 0001_modern_muon_resformer (3.77x M_flops)
  - Mechanisms:
    1. Untied wte and zero-init lm_head (total 30.5M params <= 35M): breaks gradient interference
       between input lookup and output classifier; zero-init lm_head starts at exact uniform
       entropy ln(50304) = 10.826 with zero initial logit variance.
    2. Separate high AdamW LR on embeddings (0.015) and lm_head (0.004) + higher Muon LR (0.035)
       with warmup-to-0.95 momentum schedule.
    3. Short causal depthwise Conv1d (kernel=4, "Canon layer") before attention & MLP: gives
       every token direct local n-gram mixing at negligible FLOPs (<0.2% overhead), strictly causal
       via left-only padding.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

N_LAYER = 6
N_HEAD = 4
N_EMBD = 256


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (x.shape[-1],), self.weight, self.eps)


class CausalDepthwiseConv(nn.Module):
    """Strictly causal depthwise Conv1d (Canon layer) with residual gate."""
    def __init__(self, dim: int, kernel_size: int = 4):
        super().__init__()
        self.k = kernel_size
        self.conv = nn.Conv1d(dim, dim, kernel_size, groups=dim, bias=False)
        nn.init.zeros_(self.conv.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C) -> left-pad by k-1 so output[t] depends ONLY on x[<= t]
        xt = x.transpose(1, 2)
        xt = F.pad(xt, (self.k - 1, 0))
        return x + self.conv(xt).transpose(1, 2)


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, max_seq_len: int, base: float = 10000.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        t = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        self.register_buffer("cos", freqs.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin", freqs.sin()[None, None, :, :], persistent=False)

    def forward(self, q: torch.Tensor, k: torch.Tensor):
        T = q.size(2)
        cos = self.cos[:, :, :T, :].to(q.dtype)
        sin = self.sin[:, :, :T, :].to(q.dtype)
        return self._rot(q, cos, sin), self._rot(k, cos, sin)

    @staticmethod
    def _rot(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        d = x.shape[-1] // 2
        x1, x2 = x[..., :d], x[..., d:]
        return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


class CausalSelfAttention(nn.Module):
    def __init__(self, n_embd: int, n_head: int, layer_idx: int):
        super().__init__()
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.qkv = nn.Linear(n_embd, 3 * n_embd, bias=False)
        self.proj = nn.Linear(n_embd, n_embd, bias=False)
        self.use_v0 = layer_idx > 0
        if self.use_v0:
            self.v_lambda = nn.Parameter(torch.tensor(0.0))

    def forward(self, x: torch.Tensor, rope: RotaryEmbedding, v0: torch.Tensor | None):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        q, k = rope(q, k)
        q = F.rms_norm(q, (self.head_dim,))
        k = F.rms_norm(k, (self.head_dim,))

        if v0 is None:
            v0 = v
        elif self.use_v0:
            lam = torch.sigmoid(self.v_lambda).to(v.dtype)
            v = (1.0 - lam) * v + lam * v0

        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y), v0


class Block(nn.Module):
    def __init__(self, n_embd: int, n_head: int, layer_idx: int):
        super().__init__()
        self.ln1 = RMSNorm(n_embd)
        self.canon1 = CausalDepthwiseConv(n_embd, kernel_size=4)
        self.attn = CausalSelfAttention(n_embd, n_head, layer_idx)
        self.ln2 = RMSNorm(n_embd)
        self.canon2 = CausalDepthwiseConv(n_embd, kernel_size=4)
        self.fc = nn.Linear(n_embd, 4 * n_embd, bias=False)
        self.proj = nn.Linear(4 * n_embd, n_embd, bias=False)
        self.resid_lambda = nn.Parameter(torch.tensor(1.0))
        self.x0_lambda = nn.Parameter(torch.tensor(0.1))

    def forward(self, x: torch.Tensor, x0: torch.Tensor, rope: RotaryEmbedding, v0: torch.Tensor | None):
        x = self.resid_lambda * x + self.x0_lambda * x0
        attn_out, v0 = self.attn(self.canon1(self.ln1(x)), rope, v0)
        x = x + attn_out
        x = x + self.proj(F.relu(self.fc(self.canon2(self.ln2(x)))).square())
        return x, v0


class CanonUntiedResFormer(nn.Module):
    def __init__(self, vocab_size: int, seq_len: int):
        super().__init__()
        self.wte = nn.Embedding(vocab_size, N_EMBD)
        self.rope = RotaryEmbedding(N_EMBD // N_HEAD, seq_len)
        self.blocks = nn.ModuleList([Block(N_EMBD, N_HEAD, i) for i in range(N_LAYER)])
        self.n_encoder = N_LAYER // 2
        self.skip_weights = nn.Parameter(torch.ones(self.n_encoder) * 0.5)
        self.ln_f = RMSNorm(N_EMBD)
        self.lm_head = nn.Linear(N_EMBD, vocab_size, bias=False)

        self.apply(self._init_weights)
        for b in self.blocks:
            nn.init.zeros_(b.attn.proj.weight)
            nn.init.zeros_(b.proj.weight)
            nn.init.zeros_(b.canon1.conv.weight)
            nn.init.zeros_(b.canon2.conv.weight)
        # Zero-init untied lm_head -> exact uniform step-0 logits (loss = ln(V) = 10.826)
        nn.init.zeros_(self.lm_head.weight)

    def _init_weights(self, module: nn.Module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.wte(idx)
        x0 = x
        v0 = None
        skips = []
        for i, block in enumerate(self.blocks):
            if i >= N_LAYER - self.n_encoder:
                s_idx = N_LAYER - 1 - i
                x = x + self.skip_weights[s_idx] * skips[s_idx]
            x, v0 = block(x, x0, self.rope, v0)
            if i < self.n_encoder:
                skips.append(x)
        logits = self.lm_head(self.ln_f(x))
        return 30.0 * torch.tanh(logits / 30.0)


def _newton_schulz_5(G: torch.Tensor) -> torch.Tensor:
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.float()
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(5):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(G.dtype)


class MuonDecoupledAdamW(torch.optim.Optimizer):
    def __init__(self, groups):
        super().__init__(groups, defaults={})
        self._step_count = 0

    @torch.no_grad()
    def step(self):
        self._step_count += 1
        # Smooth momentum warmup from 0.85 -> 0.95 over first 60 steps
        frac = min(1.0, self._step_count / 60.0)
        muon_mom = 0.85 + 0.10 * frac

        for group in self.param_groups:
            lr = group["lr"]
            wd = group["weight_decay"]
            if group["kind"] == "muon":
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    st = self.state[p]
                    if "buf" not in st:
                        st["buf"] = torch.zeros_like(g)
                    buf = st["buf"]
                    buf.mul_(muon_mom).add_(g)
                    u = _newton_schulz_5(g.add(buf, alpha=muon_mom))
                    u.mul_(max(1.0, p.size(0) / p.size(1)) ** 0.5)
                    if wd > 0.0:
                        mask = (u * p > 0).to(p.dtype)
                        p.addcmul_(p, mask, value=-lr * wd)
                    p.add_(u, alpha=-lr)
            else:
                b1, b2 = group.get("betas", (0.8, 0.95))
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    st = self.state[p]
                    if "t" not in st:
                        st["t"] = 0
                        st["m"] = torch.zeros_like(g)
                        st["v"] = torch.zeros_like(g)
                    st["t"] += 1
                    t = st["t"]
                    m, v = st["m"], st["v"]
                    m.mul_(b1).add_(g, alpha=1.0 - b1)
                    v.mul_(b2).addcmul_(g, g, value=1.0 - b2)
                    u = (m / (1.0 - b1 ** t)) / ((v / (1.0 - b2 ** t)).sqrt() + 1e-8)
                    if wd > 0.0:
                        mask = (u * p > 0).to(p.dtype)
                        p.addcmul_(p, mask, value=-lr * wd)
                    p.add_(u, alpha=-lr)


def build_model(vocab_size: int, seq_len: int) -> nn.Module:
    return CanonUntiedResFormer(vocab_size, seq_len)


def build_optimizer(model: nn.Module, total_steps: int):
    wte_id = id(model.wte.weight)
    head_id = id(model.lm_head.weight)
    muon_params, wte_params, head_params, scalar_params = [], [], [], []

    for p in model.parameters():
        if not p.requires_grad:
            continue
        pid = id(p)
        if pid == wte_id:
            wte_params.append(p)
        elif pid == head_id:
            head_params.append(p)
        elif p.ndim == 2:
            muon_params.append(p)
        else:
            scalar_params.append(p)

    groups = [
        {"params": muon_params, "kind": "muon", "lr": 0.035, "weight_decay": 0.08},
        {"params": wte_params, "kind": "adamw", "lr": 0.02, "weight_decay": 0.0, "betas": (0.8, 0.95)},
        {"params": head_params, "kind": "adamw", "lr": 0.005, "weight_decay": 0.0, "betas": (0.8, 0.95)},
        {"params": scalar_params, "kind": "adamw", "lr": 0.01, "weight_decay": 0.0, "betas": (0.8, 0.95)},
    ]
    opt = MuonDecoupledAdamW(groups)

    warmup = max(1, int(0.03 * total_steps))
    decay = max(1, int(0.30 * total_steps))
    stable_end = total_steps - decay

    def lr_mult(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        if step < stable_end:
            return 1.0
        progress = (step - stable_end) / max(1, decay)
        return max(0.02, 1.0 - 0.98 * progress)

    return opt, lr_mult
