#!/usr/bin/env bash
set -euo pipefail
python -m app.offline.build_indexes "$@"
