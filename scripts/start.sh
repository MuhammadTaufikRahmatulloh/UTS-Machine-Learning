#!/bin/sh
set -e

if command -v git >/dev/null 2>&1; then
  git lfs install --local >/dev/null 2>&1 || true
  git lfs pull >/dev/null 2>&1 || true
fi

exec gunicorn app:app --bind 0.0.0.0:${PORT:-8080}

