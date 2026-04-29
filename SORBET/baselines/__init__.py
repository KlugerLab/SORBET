"""Baselines for comparison with SORBET.

The heavyweight baselines have optional dependencies, so keep package imports lazy.
Runner scripts import the specific baseline module they need.
"""

__all__ = ["augur", "citrus", "cytocommunity", "spacegm"]
