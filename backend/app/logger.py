"""
Logging setup for DocuMind.

Provides a single `configure_logging` entrypoint (called once at startup)
and a `get_logger` helper used throughout the codebase so every module logs
in a consistent format.
"""

import logging
import sys


_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"


def configure_logging(level: str = "INFO") -> None:
    """Configure root logging handlers. Call once at application startup."""
    logging.basicConfig(
        level=level.upper(),
        format=_LOG_FORMAT,
        handlers=[logging.StreamHandler(sys.stdout)],
        force=True,
    )

    # Quiet down noisy third-party libraries while keeping our own logs verbose.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    """Return a module-level logger."""
    return logging.getLogger(name)
