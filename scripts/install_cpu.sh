#!/bin/sh
# Install the verifier's Linux CPU subset in a disposable build directory.
set -eu
case "$(uname -m)" in
  aarch64) hash=674cea895e38e9fe44baeb95554083576266e5a3aaa8edf67d2b1d89439dc03e ;;
  x86_64) hash=3fbb45061f100b1ecc181ae0f4cae84f485569b51b59d069dff1127e2afb199e ;;
  *) exit 1 ;;
esac
constraints=$(mktemp)
trap 'rm -f "$constraints"' EXIT
uv venv --python 3.12
.venv/bin/python -c 'import tomllib; print("\n".join(p["name"]+"=="+p["version"] for p in tomllib.load(open("uv.lock","rb"))["package"]))' > "$constraints"
uv pip install --no-cache --constraint "$constraints" numpy \
  "https://download-r2.pytorch.org/whl/cpu/torch-2.16.0%2Bcpu-cp312-cp312-manylinux_2_28_$(uname -m).whl#sha256=$hash"
