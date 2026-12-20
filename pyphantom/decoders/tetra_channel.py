"""Shim : le vrai decodeur est radiolab.dsp.tetra_channel (source unique dans radiolab/dsp).

Plus de copie ici : tout nom public de radiolab.dsp.tetra_channel est reexporte tel quel,
les deux packages partagent exactement les memes objets.
"""
from radiolab.dsp import tetra_channel as _src

globals().update({k: v for k, v in vars(_src).items() if not k.startswith("_")})
__all__ = [k for k in vars(_src) if not k.startswith("_")]
del _src
