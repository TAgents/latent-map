#!/bin/sh
# Bootstrap the reference inspector without using the research virtualenv.
set -eu
cd "$(dirname "$0")"
if [ "$(uname -s)" != Darwin ] || [ "$(uname -m)" != arm64 ]; then
    echo "Latent Map setup needs an Apple Silicon Mac and a native arm64 shell." >&2
    exit 1
fi
if [ "$(sw_vers -productVersion | cut -d. -f1)" -lt 14 ]; then
    echo "Latent Map setup requires macOS 14 or newer." >&2
    exit 1
fi
if ! command -v python3.12 >/dev/null 2>&1 ||
   ! python3.12 -c 'import platform; assert platform.machine() == "arm64"'; then
    echo "Install an Apple Silicon build of Python 3.12 and put python3.12 on PATH." >&2
    exit 1
fi
python3.12 -m venv .venv
.venv/bin/python -m pip install --disable-pip-version-check -r requirements.lock
.venv/bin/python -m pip check
.venv/bin/python -m lmserver.reference
