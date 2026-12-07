#!/usr/bin/env python3
"""Build CRVE's S2 context store, PPMI sidecar and lexical profiles in a single corpus pass.

  PYTHONHASHSEED=42 python scripts/fast_build.py --corpus fiqa --out results/runs/fast_build/fiqa
  PYTHONHASHSEED=42 python scripts/fast_build.py --corpus nq --query-anchors --out results/runs/fast_build/nq
"""

from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.chdir(ROOT)

from crve.pipeline.fast_build import main  # noqa: E402

if __name__ == "__main__":
    main()
