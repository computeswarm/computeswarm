#!/usr/bin/env bash
# Run only from a reviewed checkout. The proposal is the sole untrusted source.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ! ${1:-} =~ ^experiments/([a-zA-Z0-9_-]+)/proposal\.py$ ]]; then
  echo 'Usage: scripts/run_sandboxed.sh experiments/ID/proposal.py [--audit-only | --tier fast --eval-test]' >&2
  exit 2
fi
id=${BASH_REMATCH[1]}
src=$1
shift
[[ -f $src && ! -L $src && ! -L experiments/$id && ! -L experiments ]] || exit 2
[[ $(wc -c < "$src") -le 32768 ]] || exit 2
mounts=()
if [[ ${1:-} != --audit-only ]]; then
  uv run --locked python -B -m scripts.ocm data-check
  mounts+=(-v "$PWD/data:/workspace/data:ro")
fi
image=$(docker build -q -f Dockerfile.sandbox .)
mkdir -p .ocm/sandbox
dir=$(mktemp -d "$PWD/.ocm/sandbox/run.XXXXXXXX")
mkdir "$dir/$id"
cp "$src" "$dir/$id/proposal.py"
# A scratch output directory is the only writable host mount. Never mount a PR tree.
uid=$(id -u)
if [[ $uid == 0 ]]; then uid=10001; chown "$uid" "$dir/$id"; fi
docker run --rm --network=none --read-only --cap-drop=ALL \
  --user "$uid:10001" --security-opt=no-new-privileges --pids-limit=256 \
  --memory=12g --cpus=2 --tmpfs /tmp:size=256m --ulimit fsize=16777216 \
  -v "$dir/$id:/runs/$id:rw" -v "$PWD/$src:/runs/$id/proposal.py:ro" \
  ${mounts[@]+"${mounts[@]}"} \
  --entrypoint /usr/bin/timeout "$image" 7200 /workspace/.venv/bin/python -u -m harness.verify "/runs/$id/proposal.py" "$@"
echo "Sandbox output (untrusted): $dir/$id"
