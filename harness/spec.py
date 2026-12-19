"""
Immutable benchmark specification and anti-reward-hacking invariants.
DO NOT MODIFY in agent experiment PRs — protected by MANIFEST.sha256 & CODEOWNERS.
"""

from dataclasses import dataclass

# Fixed tokenizer & model contract
VOCAB_SIZE = 50304          # GPT-2 BPE (50257 padded to multiple of 64)
SEQ_LEN = 256               # Fixed context length
BATCH_SIZE = 32             # Fixed micro-batch size (8,192 tokens / step)
TOKENS_PER_STEP = BATCH_SIZE * SEQ_LEN

# Anti-cheat hard limits
MAX_PARAMS = 35_000_000     # Prevents hiding compute in giant lookup tables
MAX_PROPOSAL_BYTES = 32_768 # 32 KB max proposal.py (prevents weight smuggling)
MAX_LITERAL_LEN = 256       # Blocks base64/hex encoded weight blobs
MIN_INIT_LOSS = 9.5         # Random uniform over 50304 is ln(50304)=10.826
MAX_INIT_LOSS = 15.0        # Must be finite and well-initialized
CAUSALITY_TOL = 1e-4        # Max allowed future-token leakage in float32
BATCH_INDEP_TOL = 1e-4      # Max allowed cross-batch leakage in float32
GRAD_CLIP_NORM = 1.0        # Fixed gradient clipping applied by harness

# Benchmark tiers (all use exact same sequential data stream)
@dataclass(frozen=True)
class Tier:
    name: str
    max_steps: int
    eval_every: int
    eval_batches: int
    seeds: tuple[int, ...]

TIERS = {
    # Fast local screening (~30-60s on M4 Max / ~10s on H100)
    "fast": Tier(
        name="fast",
        max_steps=400,
        eval_every=50,
        eval_batches=20,
        seeds=(1337,),
    ),
    # Standard verification (~2-3m on M4 Max / ~25s on H100)
    "standard": Tier(
        name="standard",
        max_steps=1200,
        eval_every=100,
        eval_batches=24,
        seeds=(1337,),
    ),
    # Multi-seed official leaderboard verification
    "official": Tier(
        name="official",
        max_steps=1200,
        eval_every=100,
        eval_batches=24,
        seeds=(1337, 2026),
    ),
}

# Strict AST import allowlist for proposal.py
ALLOWED_IMPORTS = frozenset({
    "math",
    "typing",
    "dataclasses",
    "functools",
    "itertools",
    "collections",
    "torch",
    "torch.nn",
    "torch.nn.functional",
    "torch.optim",
    "torch.utils.checkpoint",
})

# Banned builtin/function calls inside proposal.py
BANNED_CALLS = frozenset({
    "open",
    "eval",
    "exec",
    "compile",
    "__import__",
    "getattr",
    "setattr",
    "delattr",
    "globals",
    "locals",
    "vars",
    "dir",
    "breakpoint",
    "input",
    "memoryview",
    "help",
    "exit",
    "quit",
})

# Banned attribute accesses (blocks sandbox escapes & C++ extension smuggling)
BANNED_ATTRS = frozenset({
    "__builtins__",
    "__globals__",
    "__subclasses__",
    "__bases__",
    "__mro__",
    "__code__",
    "__closure__",
    "__loader__",
    "__spec__",
    "__file__",
    "__dict__",
    "__import__",
    "__reduce__",
    "__reduce_ex__",
    # PyTorch I/O, hub, custom ops, C++ extensions
    "load",
    "save",
    "hub",
    "cpp_extension",
    "_C",
    "ops",
    "serialization",
    "package",
    "onnx",
    "export",
    "compile_extension",
    "system",
    "popen",
    "subprocess",
})
