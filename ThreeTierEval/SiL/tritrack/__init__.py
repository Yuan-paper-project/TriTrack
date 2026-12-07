"""TriTrack — a Bench2Drive / CARLA-leaderboard style evaluation framework for
driving VLAs on custom (digital-twin) CARLA maps.

The package is deliberately thin: it does not fork Bench2Drive. Instead it
resolves paths (``tritrack.config``), monkey-patches the two places where the
upstream leaderboard hard-codes assumptions about stock CARLA towns
(``tritrack.patches``), and drives the stock evaluator (``tritrack.run_evaluation``).
"""

__version__ = "0.1.0"
