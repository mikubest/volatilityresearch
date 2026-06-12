from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jobs.ingest_market_data import main as ingest_main


def main() -> None:
    ingest_main()


if __name__ == "__main__":
    main()
