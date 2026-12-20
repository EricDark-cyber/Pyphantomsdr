"""Shim : le vrai decodeur SSTV est radiolab.dsp.sstv -> radiolab.dsp.pictures (source unique).

Plus de copie ici : tout nom public de radiolab.dsp.sstv est reexporte tel quel.
"""
from radiolab.dsp import sstv as _src

globals().update({k: v for k, v in vars(_src).items() if not k.startswith("_")})
__all__ = [k for k in vars(_src) if not k.startswith("_")]
del _src
