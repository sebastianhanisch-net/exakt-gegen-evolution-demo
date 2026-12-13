"""Gemeinsame Fixtures: die Mini-Instanz, an der jede Einheit von Hand geprüft wird (DEMO-PLAYBOOK §1b)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from egv_data import Instance  # noqa: E402
from handdata import HAND_P1, HAND_P2, HAND_W  # noqa: E402


@pytest.fixture
def hand() -> Instance:
    """Acht Sendungen mit Ladevolumen 3 5 4 2 6 4 3 5 (Summe 32, Kapazität 16), Erlös 8 3 6 2 9 4 7 1, Pünktlichkeit 2 8 3 7 1 6 4 9."""
    return Instance(np.array(HAND_W, dtype=np.int64), np.array(HAND_P1, dtype=np.int64), np.array(HAND_P2, dtype=np.int64), 16, "unc", 10, 0)
