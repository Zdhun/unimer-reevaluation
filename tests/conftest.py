"""Les tests marqués `needs_data` lisent MELD (non redistribué) : ils sont sautés sur un simple clone.
Pour les lancer : bash scripts/data/download.sh && python scripts/data/build_processed.py"""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
HAS_MELD = (ROOT / "data/raw/meld/train_sent_emo.csv").exists() and any((ROOT / "data/processed/meld").glob("*.jsonl"))
needs_data = pytest.mark.skipif(not HAS_MELD, reason="données MELD absentes (non redistribuées, voir scripts/data/)")
