#!/bin/sh
# Start the Latent Map server, then open http://127.0.0.1:8765
set -eu
cd "$(dirname "$0")"
if [ -x .venv/bin/python ]; then
    python=.venv/bin/python
elif [ -x ../spike/.venv/bin/python ]; then
    python=../spike/.venv/bin/python
else
    echo "Latent Map is not set up yet. From the repo root, run ./server/setup.sh." >&2
    exit 1
fi
PYTHONPATH=.:../spike:../basemap:../prototype exec "$python" -m lmserver.app "$@"
