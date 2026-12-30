"""Links to longer step-by-step guides on each topic.

These point to the "Econometrics, Simply Explained" PDF guides by the same
team. They are optional reading. The package works fully without them, and
``plainmetrics.set_options(show_guide_links=False)`` hides the links.
"""

from __future__ import annotations

from typing import Dict, Optional

_BASE = "https://arhamster74.gumroad.com/l/"

GUIDES: Dict[str, Dict[str, str]] = {
    "normality": {"title": "Guide #6, Normality Tests", "url": _BASE + "pjvxdf"},
    "regression": {"title": "Guide #8, Multiple Linear Regression", "url": _BASE + "fagsuu"},
    "functional_form": {"title": "Guide #16, Ramsey RESET Test", "url": _BASE + "cvjadi"},
    "multicollinearity": {"title": "Guide #17, Multicollinearity (VIF)", "url": _BASE + "xnhrm"},
    "heteroskedasticity": {
        "title": "Guide #18, Heteroskedasticity and Robust Standard Errors",
        "url": _BASE + "ymuxwc",
    },
    "autocorrelation": {
        "title": "Guide #19, Autocorrelation (Durbin-Watson and Breusch-Godfrey)",
        "url": _BASE + "crjmpb",
    },
    "unit_root": {"title": "Guide #28, Stationarity and the ADF Unit Root Test", "url": _BASE + "iegax"},
    "panel": {
        "title": "Guide #29, Panel Data, Fixed vs Random Effects and the Hausman Test",
        "url": _BASE + "ycmqz",
    },
    "cointegration": {"title": "Guide #32, Cointegration and Granger Causality", "url": _BASE + "zebgnf"},
}


def guide_for(topic: str) -> Optional[Dict[str, str]]:
    """Return the guide for a topic, or ``None`` if there is none."""
    g = GUIDES.get(topic)
    return dict(g) if g else None
