from . import (
    covariance,
    emulator,
    process_data,
    theory_code,
    theory_utils,
    utils,
)

from importlib.metadata import metadata

__version__ = metadata("multiprobe_desi_act_isw").get("version")
__doc__ = metadata("multiprobe_desi_act_isw").get("summary")
__author__ = metadata("multiprobe_desi_act_isw").get("author_email")
__credits__ = "ETH Zurich, Institute for Particle Physics and Astrophysics"

del metadata
