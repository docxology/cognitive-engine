#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3 scripts/check_versioning.py --root .
python3 scripts/check_manuscript.py --root . --render
python3 scripts/check_manuscript.py --root . --check-render
python scripts/build_api_docs.py --root . --check
# Repository gate: python -m pytest tests/test_symbolic_offline.py tests/test_fallback_gradient.py tests/test_audit_remediation.py -q
