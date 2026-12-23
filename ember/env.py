"""Environment variables: every one of Ember's own starts with EMBER_ (BUILD_LOG Step 112)."""
from __future__ import annotations

import os
import sys

OLD = {"ENGINE_MODEL": "EMBER_MODEL"}       # names from before the package was called ember


def adopt_old_names() -> None:
    """An old name still works, with a warning; the new one wins when both are set."""
    for old, new in OLD.items():
        if old in os.environ and new not in os.environ:
            print(f"warning: {old} is now called {new}; the old name will stop working in a later version", file=sys.stderr)
            os.environ[new] = os.environ[old]
