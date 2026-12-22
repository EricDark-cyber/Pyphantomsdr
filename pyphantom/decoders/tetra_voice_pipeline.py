"""Shim : le pipeline vocal est implémenté dans radiolab.dsp."""
from radiolab.dsp import tetra_voice_pipeline as _src

globals().update({k: v for k, v in vars(_src).items() if not k.startswith("_")})
__all__ = [k for k in vars(_src) if not k.startswith("_")]
del _src
