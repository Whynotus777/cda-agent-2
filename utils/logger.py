"""Logging configuration."""

from __future__ import annotations

import logging
import os
from datetime import datetime
from typing import Any, Dict, Optional

from .paths import ensure_dir, resolve_path


def setup_logging(config: Optional[Dict[str, Any]] = None) -> logging.Logger:
    """
    Set up logging configuration.

    Args:
        config: Configuration dictionary with logging settings

    Returns:
        The configured root logger.
    """
    if config is None:
        config = {
            "level": "INFO",
            "log_dir": "logs/",
            "log_to_file": True,
            "log_to_console": True,
        }

    log_dir = resolve_path(config.get("log_dir", "logs/")) or resolve_path("logs/")
    level_str = str(config.get("level", "INFO")).upper()
    level = getattr(logging, level_str, logging.INFO)

    logger = logging.getLogger()
    logger.setLevel(level)

    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        try:
            handler.close()
        except Exception:
            pass

    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    if config.get("log_to_console", True):
        console_handler = logging.StreamHandler()
        console_handler.setLevel(level)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

    if config.get("log_to_file", True) and log_dir is not None:
        try:
            ensure_dir(log_dir)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            log_file = os.path.join(str(log_dir), f"cda_agent_{timestamp}.log")
            file_handler = logging.FileHandler(log_file)
            file_handler.setLevel(level)
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)
            logger.info("Logging to file: %s", log_file)
        except OSError as exc:
            logger.warning("Could not create log file in %s: %s", log_dir, exc)

    logger.info("Logging initialized at level: %s", level_str)
    return logger
