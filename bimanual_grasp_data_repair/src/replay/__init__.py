"""Headless MuJoCo replay and placement checks for repaired recordings."""


class ReferencePublishTimeout(RuntimeError):
    """The replay publisher missed the reference timing contract for this attempt."""

    kind = 'reference_publish_timeout'
