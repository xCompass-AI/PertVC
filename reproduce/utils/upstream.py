"""Load a single module from an explicitly supplied upstream source checkout."""

import importlib.util


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path.resolve(strict=True))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
