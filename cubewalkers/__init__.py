from importlib.metadata import PackageNotFoundError, version

from cubewalkers import clamps as clamps  # noqa: F401
from cubewalkers import conversions as conversions  # noqa: F401
from cubewalkers import initial_conditions as initial_conditions  # noqa: F401
from cubewalkers import parser as parser  # noqa: F401
from cubewalkers import simulation as simulation  # noqa: F401
from cubewalkers import update_schemes as update_schemes  # noqa: F401
from cubewalkers.clamps import (  # noqa: F401
    intervals_from_simple_experiment as intervals_from_simple_experiment,
)
from cubewalkers.clamps import (  # noqa: F401
    parse_simple_experiment_string as parse_simple_experiment_string,
)
from cubewalkers.experiment import Experiment as Experiment  # noqa: F401
from cubewalkers.model import Model as Model  # noqa: F401
from cubewalkers.rng import seed as seed  # noqa: F401

try:
    __version__ = version("cubewalkers")
except PackageNotFoundError:  # pragma: no cover
    __version__ = "0.0.0+unknown"
