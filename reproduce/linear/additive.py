"""Add the observed single-gene effects for held-out double perturbations."""

from ..utils.benchmark import parser
from ..utils.mean_effects import predict_mean_effects

if __name__ == "__main__":
    predict_mean_effects(parser(__doc__).parse_args(), additive=True)
