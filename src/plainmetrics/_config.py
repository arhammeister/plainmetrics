"""Package-wide settings."""

#: Show a link to a longer step-by-step guide under each explanation.
#: Set ``plainmetrics.set_options(show_guide_links=False)`` to hide them.
show_guide_links = True

#: How much each explanation says: "student", "standard" or "researcher".
level = "standard"

LEVELS = ("student", "standard", "researcher")

#: Language of the explanations: "en" (English) or "id" (Bahasa Indonesia).
language = "en"


def check_language(value):
    from ._i18n import LANGUAGES

    if value not in LANGUAGES:
        raise ValueError(f"language must be one of {LANGUAGES}; got {value!r}.")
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
    language : {"en", "id"}, optional
        Language of the explanations. "id" is Bahasa Indonesia. Tests
        without a translation yet are shown in English.
    """
    g = globals()
    if show_guide_links is not None:
        g["show_guide_links"] = bool(show_guide_links)
    if level is not None:
        g["level"] = check_level(level)
    if language is not None:
        g["language"] = check_language(language)
