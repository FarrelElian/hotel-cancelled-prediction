"""Pencatat log: satu file .log per proses, juga tampil di terminal."""
import logging
import sys
from datetime import datetime

from src.config import LOGS_DIR


def get_logger(name: str) -> logging.Logger:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    path = LOGS_DIR / f"{datetime.now():%Y%m%d_%H%M%S}_{name}.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.FileHandler(path, encoding="utf-8"), logging.StreamHandler(sys.stdout)],
        force=True,
    )
    log = logging.getLogger(name)
    log.info("Log file: %s", path)
    return log
