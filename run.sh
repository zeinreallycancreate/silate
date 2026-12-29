#!/bin/sh
set -eu
cd "$(dirname "$0")"
if [ -x .venv/bin/python ] && [ "${1:-}" != "" ]; then
    exec .venv/bin/python -m silate "$@"
fi
if ! command -v uv >/dev/null; then
    echo 'Install uv from https://docs.astral.sh/uv/getting-started/installation/ and run again.' >&2
    exit 1
fi
exec uv run --frozen --inexact --no-dev python -m silate "$@"
