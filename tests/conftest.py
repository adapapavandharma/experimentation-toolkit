"""Shared test configuration.

The modules under ``src/`` import each other by bare name (``import power``),
which is how ``run.py`` loads them too, so ``src/`` has to be on ``sys.path``
before any test module is imported. Doing it here means the test modules can
``import power`` exactly the way the application code does, rather than
inventing a package layout that does not exist in the shipped repository.

Everything in this suite is hermetic: no network, no files read from
``data/``, no generated ``outputs/``. Every fixture is built in code, and every
stochastic check is seeded.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


# --------------------------------------------------------------------------
# Shared numeric constants, written out so the expected values in the tests
# can be recomputed by hand from the docstrings.
# --------------------------------------------------------------------------

# scipy.stats.norm.ppf(0.975) — the two-sided 5% critical value.
Z_ALPHA_TWO_SIDED_05 = 1.959963984540054
# scipy.stats.norm.ppf(0.95) — the one-sided 5% critical value.
Z_ALPHA_ONE_SIDED_05 = 1.6448536269514722
# scipy.stats.norm.ppf(0.80) — the 80% power quantile.
Z_BETA_80 = 0.8416212335729143
# scipy.stats.norm.ppf(0.90) — the 90% power quantile.
Z_BETA_90 = 1.2815515655446004


def conversion_frame(spec) -> pd.DataFrame:
    """Build an exact conversion table with no randomness at all.

    ``spec`` is an iterable of ``(segment, assignment, n, conversions)``. The
    rows are literal 1s and 0s, so every rate in the resulting table is an
    exact rational number and the expected values in the tests can be written
    down rather than measured.
    """
    frames = [
        pd.DataFrame({
            "segment": segment,
            "assignment": assignment,
            "converted": np.array([1] * conversions + [0] * (n - conversions)),
        })
        for segment, assignment, n, conversions in spec
    ]
    return pd.concat(frames, ignore_index=True)


@pytest.fixture
def simpson_reversal() -> pd.DataFrame:
    """An exact Simpson's paradox: treatment wins in both segments, loses overall.

    Segment A   control 300/1000 = 30%   treatment  35/100  = 35%   lift +1/6
    Segment B   control   5/100  =  5%   treatment  60/1000 =  6%   lift +1/5

    Pooled      control 305/1100          treatment 95/1100
                = 27.2727...%             = 8.6363...%
                overall lift = 95/305 - 1 = -42/61 = -0.68852459...

    Treatment is deliberately over-allocated to the low-converting segment,
    which is the whole mechanism.
    """
    return conversion_frame([
        ("A", 0, 1000, 300),
        ("A", 1, 100, 35),
        ("B", 0, 100, 5),
        ("B", 1, 1000, 60),
    ])


@pytest.fixture
def simpson_consistent() -> pd.DataFrame:
    """Same segment rates, balanced allocation: no reversal.

    With 1000 per arm in both segments the mix is identical between arms, so
    the pooled lift agrees with the segments:
        control 350/2000 = 17.5%, treatment 410/2000 = 20.5%, lift +6/35.
    """
    return conversion_frame([
        ("A", 0, 1000, 300),
        ("A", 1, 1000, 350),
        ("B", 0, 1000, 50),
        ("B", 1, 1000, 60),
    ])


@pytest.fixture
def simpson_segments_disagree() -> pd.DataFrame:
    """Segments point in opposite directions, so nothing is unanimous.

    A: 300/1000 -> 350/1000, lift +1/6.  B: 300/1000 -> 240/1000, lift -1/5.
    Pooled: control 600/2000 = 30%, treatment 590/2000 = 29.5%, lift -1/60.
    """
    return conversion_frame([
        ("A", 0, 1000, 300),
        ("A", 1, 1000, 350),
        ("B", 0, 1000, 300),
        ("B", 1, 1000, 240),
    ])
