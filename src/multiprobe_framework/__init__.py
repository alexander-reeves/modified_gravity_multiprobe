from . import (
    covariance,
    emulator,
    process_data,
    theory_code,
    theory_utils,
    utils,
)

from importlib.metadata import metadata

__version__ = metadata("multiprobe_framework").get("version")
__doc__ = metadata("multiprobe_framework").get("summary")
__author__ = metadata("multiprobe_framework").get("author_email")
__credits__ = "ETH Zurich, Institute for Particle Physics and Astrophysics"

del metadata
