"""Opt in to Jittor tensor support in the external einops dispatcher."""

from einops._backends import AbstractBackend
from jittor.contrib.einops._backends import JittorBackend


class ExternalJittorBackend(JittorBackend, AbstractBackend):
    """Make the bundled backend discoverable by external einops."""
