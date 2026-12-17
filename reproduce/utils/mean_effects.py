"""Figure 2d PerturbMean and the Figure 2e Linear (additive) baseline."""

import json

import numpy as np

from .benchmark import Benchmark, components, run_directory


def predict_mean_effects(args, *, additive):
    data = Benchmark(args.cohort, args.source)
    effects = {}
    for group, rows in enumerate(data.groups.values()):
        fit = np.intersect1d(rows, data.train)
        ctrl = np.asarray(data.fit.X[data.ctrl_pool[group]].mean(0)).ravel()
        for label in np.unique(data.labels[fit]):
            subset = fit[data.labels[fit] == label]
            delta = np.asarray(data.fit.X[subset].mean(0)).ravel() - ctrl
            effects.setdefault(label, []).append(delta)
    means = {t: np.mean(v, axis=0) for t, v in effects.items()}
    missing = {}

    def predict(context, target, count, control_rows):
        profile = np.asarray(data.ref.X[control_rows].mean(0)).ravel().copy()
        terms = components(target) if additive else [target]
        missing[target] = [g for g in terms if g not in means]
        for term in terms:
            if term in means:
                profile += means[term]
        return np.tile(profile, (count, 1))

    with run_directory(args) as stage:
        data.export(stage, predict)
        (stage / "missing_effects.json").write_text(
            json.dumps(missing, indent=2) + "\n"
        )
