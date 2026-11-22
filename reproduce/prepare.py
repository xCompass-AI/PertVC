"""Compatibility entry point for shared cohort preparation."""

from .utils.expression import CONTROL, write_predictions
from .utils.prepare import main

__all__ = ["CONTROL", "main", "write_predictions"]

if __name__ == "__main__":
    main()
