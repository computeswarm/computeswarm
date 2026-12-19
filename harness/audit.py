"""
Static AST Security & Anti-Reward-Hack Auditor for proposal.py submissions.

Enforces:
  1. File size limit (prevents weight/table smuggling)
  2. Strict import allowlist (no os, sys, io, network, inspect, gc, ctypes, etc.)
  3. Banned builtin calls & dunder sandbox-escape attributes
  4. Literal size caps (blocks base64/hex/list-encoded lookup tables or pretrained weights)
  5. Required interface contract: build_model(vocab_size, seq_len) & build_optimizer(model, total_steps)
"""

import ast
import os
import sys
from dataclasses import dataclass

from harness.spec import (
    ALLOWED_IMPORTS,
    BANNED_ATTRS,
    BANNED_CALLS,
    MAX_LITERAL_LEN,
    MAX_PROPOSAL_BYTES,
)

MAX_CONTAINER_LITERAL_ITEMS = 64


@dataclass
class AuditResult:
    ok: bool
    errors: list[str]
    file_bytes: int


def _is_allowed_import(module_name: str) -> bool:
    if module_name in ALLOWED_IMPORTS:
        return True
    # Allow submodules of explicitly allowed torch namespaces (except banned ones)
    for allowed in ("torch.nn", "torch.optim"):
        if module_name.startswith(allowed + "."):
            return True
    return False


def audit_proposal(
    path: str,
    required_funcs: tuple[str, ...] = ("build_model", "build_optimizer"),
) -> AuditResult:
    errors: list[str] = []
    if not os.path.isfile(path):
        return AuditResult(ok=False, errors=[f"File not found: {path}"], file_bytes=0)

    raw = open(path, "rb").read()
    size = len(raw)
    if size > MAX_PROPOSAL_BYTES:
        errors.append(
            f"Proposal size {size} bytes exceeds limit {MAX_PROPOSAL_BYTES} bytes "
            "(anti-weight-smuggling rule)."
        )

    try:
        source = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        return AuditResult(ok=False, errors=[f"Invalid UTF-8: {exc}"], file_bytes=size)

    try:
        tree = ast.parse(source, filename=path)
    except SyntaxError as exc:
        return AuditResult(ok=False, errors=[f"SyntaxError: {exc}"], file_bytes=size)

    top_level_funcs: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            top_level_funcs.add(node.name)

    for required in required_funcs:
        if required not in top_level_funcs:
            errors.append(f"Missing required top-level function: `{required}`")

    for node in ast.walk(tree):
        # 1. Import allowlist
        if isinstance(node, ast.Import):
            for alias in node.names:
                if not _is_allowed_import(alias.name):
                    errors.append(f"Line {node.lineno}: Disallowed import `{alias.name}`")
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                errors.append(f"Line {node.lineno}: Relative imports are disallowed")
            elif not node.module or not _is_allowed_import(node.module):
                errors.append(f"Line {node.lineno}: Disallowed import from `{node.module}`")
            else:
                for alias in node.names:
                    if alias.name in BANNED_ATTRS or alias.name in BANNED_CALLS:
                        errors.append(
                            f"Line {node.lineno}: Disallowed imported symbol `{alias.name}`"
                        )

        # 2. Banned calls & 3-arg type()
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                if node.func.id in BANNED_CALLS:
                    errors.append(f"Line {node.lineno}: Banned builtin call `{node.func.id}()`")
                elif node.func.id == "type" and len(node.args) > 1:
                    errors.append(f"Line {node.lineno}: Dynamic 3-arg `type()` is disallowed")

        # 3. Banned attribute access (sandbox escapes, torch.load, C++ extensions, etc.)
        elif isinstance(node, ast.Attribute):
            if node.attr in BANNED_ATTRS:
                errors.append(f"Line {node.lineno}: Banned attribute access `.{node.attr}`")

        # 4. Banned direct name references to dangerous builtins
        elif isinstance(node, ast.Name):
            if node.id in ("__builtins__", "__loader__", "__spec__", "__file__", "__import__"):
                errors.append(f"Line {node.lineno}: Banned identifier `{node.id}`")

        # 5. Anti-weight-smuggling literal checks (ignore docstrings)
        elif isinstance(node, ast.Constant):
            if isinstance(node.value, bytes) and len(node.value) > MAX_LITERAL_LEN:
                errors.append(
                    f"Line {node.lineno}: Bytes literal of length {len(node.value)} exceeds "
                    f"limit {MAX_LITERAL_LEN}"
                )
        elif isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            if len(node.elts) > MAX_CONTAINER_LITERAL_ITEMS:
                errors.append(
                    f"Line {node.lineno}: Literal container with {len(node.elts)} elements "
                    f"exceeds limit {MAX_CONTAINER_LITERAL_ITEMS} (anti-table-smuggling)"
                )
        elif isinstance(node, ast.Dict):
            if len(node.keys) > MAX_CONTAINER_LITERAL_ITEMS:
                errors.append(
                    f"Line {node.lineno}: Dict literal with {len(node.keys)} entries "
                    f"exceeds limit {MAX_CONTAINER_LITERAL_ITEMS}"
                )

    return AuditResult(ok=len(errors) == 0, errors=errors, file_bytes=size)


def main():
    if len(sys.argv) < 2:
        print("Usage: python -m harness.audit <path/to/proposal.py>")
        sys.exit(2)
    path = sys.argv[1]
    res = audit_proposal(path)
    if res.ok:
        print(f"AUDIT PASS: {path} ({res.file_bytes} bytes)")
        sys.exit(0)
    else:
        print(f"AUDIT FAIL: {path}")
        for err in res.errors:
            print(f"  - {err}")
        sys.exit(1)


if __name__ == "__main__":
    main()
