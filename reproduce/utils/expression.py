"""Shared control label and H5AD prediction export."""

import anndata as ad
import numpy as np

CONTROL = "non-targeting"


def write_predictions(expression, reference, output):
    """Export on the reference axes and preserve unconstrained decoder estimates."""
    if expression.shape != reference.shape or not np.isfinite(expression).all():
        raise ValueError("Predictions must be finite and match the reference shape")
    pred = ad.AnnData(
        np.maximum(expression, 0), obs=reference.obs.copy(), var=reference.var.copy()
    )
    if np.any(expression < 0):
        pred.layers["raw_prediction"] = expression
    # Prepared cohorts may carry pandas StringDtype axes across environments.
    with ad.settings.override(allow_write_nullable_strings=True):
        pred.write_h5ad(output)
