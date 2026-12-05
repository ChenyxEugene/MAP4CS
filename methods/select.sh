#!/usr/bin/env bash
set -euo pipefail
if [[ $# -eq 0 || $1 == --help || $1 == -h ]]; then
  echo "Usage: bash methods/select.sh METHOD [--paths PATHS] [options]"
  echo "Methods: map4cs, full, random, kcenter, dsir, semdedup_random"
  echo "Pipeline helpers: canonicalize, embed, structure, cluster"
  exit 0
fi
method=$1
shift
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
paths="$root/methods/configs/paths.local.yaml"
if [[ ${1:-} == --paths ]]; then
  paths=${2:?Expected a file after --paths}
  shift 2
fi
case "$method" in
  map4cs) exec python3 "$root/methods/cli.py" --paths "$paths" map4cs-select "$@" ;;
  full|random|kcenter|dsir|semdedup_random)
    exec python3 "$root/methods/cli.py" --paths "$paths" select --method "$method" "$@" ;;
  canonicalize|embed|structure|cluster)
    exec python3 "$root/methods/cli.py" --paths "$paths" "$method" "$@" ;;
  *) echo "Unknown method/command: $method" >&2; exit 2 ;;
esac
