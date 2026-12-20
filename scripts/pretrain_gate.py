#!/usr/bin/env python
"""Run the pre-training gate by hand (see src/mjlab_microduck/pretrain_gate.py).

    uv run python scripts/pretrain_gate.py                # the no-battery robot
    uv run python scripts/pretrain_gate.py --robot battery
    uv run python scripts/pretrain_gate.py --json

Exit code 0 = clear to train, 1 = blocked.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mjlab_microduck.pretrain_gate import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
