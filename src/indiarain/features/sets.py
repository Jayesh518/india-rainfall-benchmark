"""Named feature sets (protocol conf/protocol.yaml). ``cols`` is the list of table columns."""

from __future__ import annotations


def _with(cols: list[str], *prefixes: str) -> list[str]:
    return [c for c in cols if c.startswith(prefixes)]


def feature_set(name: str, cols: list[str]) -> list[str]:
    """Columns of set ``name``.

    R            rain history r_, calendar/static c_, regional g_ (indices t_ were dropped after the
                 development study: they did not improve out-of-fold Brier)
    +ERA5, +POWER, +IMDAA add the 21 UTC cut-off windows (e_, p_, i_); the suffix ``_late`` swaps in
    the 02 UTC windows (le_, lp_, li_) for the sensitivity analysis.
    """
    base = _with(cols, "r_", "c_", "g_")
    parts = {
        "R": [],
        "R+ERA5": _with(cols, "e_"),
        "R+POWER": _with(cols, "p_"),
        "R+ERA5+POWER": _with(cols, "e_", "p_"),
        "R+IMDAA": _with(cols, "i_"),
        "R+ALL": _with(cols, "e_", "p_", "i_"),
        "R+ERA5_late": _with(cols, "le_"),
        "R+POWER_late": _with(cols, "lp_"),
        "R+ERA5+POWER_late": _with(cols, "le_", "lp_"),
        "R+IMDAA_late": _with(cols, "li_"),
        "R+ALL_late": _with(cols, "le_", "lp_", "li_"),
        "R+indices": _with(cols, "t_"),
    }
    if name not in parts:
        raise KeyError(name)
    return base + parts[name]


PRIMARY = "R+ERA5+POWER"
#: Sets that need IMDAA are only defined up to 2020.
IMDAA_SETS = {"R+IMDAA", "R+ALL", "R+IMDAA_late", "R+ALL_late"}
