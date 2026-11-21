"""Run expression metrics at each scheduled validation pass."""

import torch
from lightning.pytorch.callbacks import Callback


class ExpressionEvaluation(Callback):
    def __init__(self, subsets, feature_path, output, mode, threads, seed):
        self.subsets = subsets
        self.features = torch.load(feature_path, map_location="cpu", weights_only=True)
        self.output = output
        self.mode = mode
        self.threads = threads
        self.seed = seed

    def on_validation_epoch_end(self, trainer, pl_module):
        if trainer.sanity_checking:
            return
        from ..metrics.validation import score_cohort

        for index, subset in enumerate(self.subsets):
            cohort = f"cohort-{index}"
            scores = score_cohort(
                pl_module,
                subset,
                self.features,
                self.output / f"step-{trainer.global_step}" / cohort,
                self.output / "reference" / cohort,
                mode=self.mode,
                threads=self.threads,
                seed=self.seed,
            )
            pl_module.log_dict(
                {f"val/{cohort}/{key}": value for key, value in scores.items()}
            )
