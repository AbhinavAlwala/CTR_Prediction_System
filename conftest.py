"""
conftest.py — Project root sys.path fix.

This ensures all source packages (models, features, evaluation, training,
inference, mlops, data) are importable without requiring an editable install.
pytest picks this file up automatically.
"""
import sys
from pathlib import Path

# Insert project root so all absolute imports resolve correctly
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
