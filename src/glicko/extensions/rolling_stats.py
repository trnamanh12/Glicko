import math
from collections import deque
from dataclasses import dataclass, field

import pandas as pd

from glicko.types import EntityKey


@dataclass
class RollingDominanceTracker:
    """Tracks rolling averages of possession and SOT share."""
    window_size: int = 5
    _possession: dict[EntityKey, deque[float]] = field(default_factory=dict)
    _sot: dict[EntityKey, deque[float]] = field(default_factory=dict)

    def update_from_match(self, home_key: EntityKey, away_key: EntityKey, row: pd.Series) -> None:
        """Update tracker with match stats."""
        # Possession
        if "possession_home" in row and "possession_away" in row:
            ph = row.get("possession_home")
            pa = row.get("possession_away")
            if pd.notna(ph) and pd.notna(pa):
                try:
                    ph_float = float(ph)
                    pa_float = float(pa)
                    if (ph_float + pa_float) > 0:
                        h_share = ph_float / (ph_float + pa_float)
                        self._add(self._possession, home_key, h_share)
                        self._add(self._possession, away_key, 1.0 - h_share)
                except Exception:
                    pass
        elif "possession_home" in row: # if only home is available as a percentage
            ph = row.get("possession_home")
            if pd.notna(ph):
                try:
                    ph_float = float(ph)
                    if 0 <= ph_float <= 100:
                        h_share = ph_float / 100.0
                        self._add(self._possession, home_key, h_share)
                        self._add(self._possession, away_key, 1.0 - h_share)
                except Exception:
                    pass
        
        # Shots on Target
        if "HST" in row and "AST" in row:
            hst = row.get("HST")
            ast = row.get("AST")
            if pd.notna(hst) and pd.notna(ast):
                try:
                    hst_float = float(hst)
                    ast_float = float(ast)
                    if (hst_float + ast_float) > 0:
                        h_share = hst_float / (hst_float + ast_float)
                        self._add(self._sot, home_key, h_share)
                        self._add(self._sot, away_key, 1.0 - h_share)
                except Exception:
                    pass

    def _add(self, d: dict[EntityKey, deque[float]], key: EntityKey, val: float) -> None:
        if key not in d:
            d[key] = deque(maxlen=self.window_size)
        d[key].append(val)

    def get_gaps(self, home_key: EntityKey, away_key: EntityKey) -> tuple[float, float]:
        """Return (possession_gap, sot_gap). Gap = home_mean - away_mean."""
        def mean_or_0(d: dict[EntityKey, deque[float]], key: EntityKey) -> float:
            q = d.get(key)
            if not q:
                return 0.5  # Neutral baseline
            return sum(q) / len(q)

        h_poss = mean_or_0(self._possession, home_key)
        a_poss = mean_or_0(self._possession, away_key)
        
        h_sot = mean_or_0(self._sot, home_key)
        a_sot = mean_or_0(self._sot, away_key)
        
        return float(h_poss - a_poss), float(h_sot - a_sot)

    def snapshot(self) -> "RollingDominanceTracker":
        """Return a deep copy for within-period prediction use."""
        tracker = RollingDominanceTracker(window_size=self.window_size)
        tracker._possession = {k: deque(v, maxlen=self.window_size) for k, v in self._possession.items()}
        tracker._sot = {k: deque(v, maxlen=self.window_size) for k, v in self._sot.items()}
        return tracker
