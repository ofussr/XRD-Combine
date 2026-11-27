"""Powder indexing (no GUI imports)."""

import os

# spglib prints C-level warnings for nearly degenerate trial lattices, which
# the indexing code handles itself; keep them off the console.
os.environ.setdefault("SPGLIB_WARNING", "OFF")
