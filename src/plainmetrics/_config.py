"""Package-wide settings."""

#: Show a link to a longer step-by-step guide under each explanation.
#: Set ``plainmetrics.set_options(show_guide_links=False)`` to hide them.
show_guide_links = True


def set_options(*, show_guide_links=None):
    """Change package settings.

    Parameters
    ----------
    show_guide_links : bool, optional
        Show or hide the "Longer guide" line in explanations.
    """
    g = globals()
    if show_guide_links is not None:
        g["show_guide_links"] = bool(show_guide_links)
