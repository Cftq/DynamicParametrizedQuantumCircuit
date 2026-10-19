"""Make the repository's source packages importable in standalone pytest runs."""

from pathlib import Path
import sys


SOURCE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SOURCE_DIR))
