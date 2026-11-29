# traffic_sign_hybrid/utils/logging.py

import logging
import os

def setup_logging(log_file: str = None, level=logging.INFO):
    """
    Configure root logger to output to console and optionally to a file.
    """
    handlers = [logging.StreamHandler()]
    if log_file:
        # Ensure directory exists
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        handlers.append(logging.FileHandler(log_file))

    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=handlers
    )

logger = logging.getLogger(__name__)