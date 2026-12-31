"""Package-wide settings."""

#: Show a link to a longer step-by-step guide under each explanation.
#: Set ``plainmetrics.set_options(show_guide_links=False)`` to hide them.
show_guide_links = True

#: How much each explanation says: "student", "standard" or "researcher".
level = "standard"

LEVELS = ("student", "standard", "researcher")

#: Language the explanations are written in right now: "en" (English) or "id" (Bahasa Indonesia).
language = "en"

#: The language you chose: "en", "id" or "both" (English and Bahasa Indonesia together, added in
#: 0.4.0). In "both" mode ``language`` stays "en" and each printed text is shown in both languages.
mode = "en"

#: The choices for ``set_options(language=...)``.
MODES = ("en", "id", "both")


def check_language(value):
    from ._i18n import LANGUAGES

    if value == "both":
        raise ValueError(
            "language='both' shows English and Bahasa Indonesia together. It works with print(), "
            "explain(), summary(), to_markdown() and write_up(); this part needs 'en' or 'id'."
        )
    if value not in LANGUAGES:
        raise ValueError(f"language must be one of {LANGUAGES}; got {value!r}.")
    return value


def set_language(value: str) -> str:
    """Choose "en", "id" or "both" for everything that is printed."""
    if value not in MODES:
        raise ValueError(f"language must be one of {MODES}; got {value!r}.")
    g = globals()
    g["mode"] = value
    g["language"] = "en" if value == "both" else value
    return value


def check_level(value):
    if value not in LEVELS:
        raise ValueError(f"level must be one of {LEVELS}; got {value!r}.")
    return value


def set_options(*, show_guide_links=None, level=None, language=None):
    """Change package settings.

    Parameters
    ----------
    show_guide_links : bool, optional
        Show or hide the "Longer guide" line in explanations.
    level : {"student", "standard", "researcher"}, optional
        How much each explanation says. "student" adds a line on how the
        verdict follows from the numbers; "researcher" keeps only the
        numbers, verdict and next step.
    language : {"en", "id", "both"}, optional
        Language of the explanations. "id" is Bahasa Indonesia. "both"
        (added in 0.4.0) shows the English text and then the Bahasa
        Indonesia text. Tests without a translation yet are shown in English.
    """
    g = globals()
    if show_guide_links is not None:
        g["show_guide_links"] = bool(show_guide_links)
    if level is not None:
        g["level"] = check_level(level)
    if language is not None:
        set_language(language)
