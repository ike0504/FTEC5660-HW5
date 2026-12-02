"""Run hw5.py locally with fewer parallel calls.

The starter answers 16 questions at a time (WORKERS = 16). DeepSeek plans are
limited to 10 concurrent requests, so a local run with 16 workers collects
HTTP 429 replies and loses answers. This wrapper lowers the pool for local
runs only; hw5.py itself is unchanged, and the graded run uses its own key.

    python tools/run_local.py --desk public_desk
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import hw5

hw5.WORKERS = 8

if __name__ == "__main__":
    raise SystemExit(hw5.main())
