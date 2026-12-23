"""sptcompare: is the difference between two groups of particle tracks real? Movies (cells) are counted, not tracks."""

from .core import Comparison, Movie, compare, movies_needed, plan, power, summarize
from .reading import InputError, load_folder, load_manifest, read_tracks

__version__ = "0.1.0"
__all__ = ["Comparison", "InputError", "Movie", "compare", "load_folder", "load_manifest", "movies_needed", "plan", "power", "read_tracks", "summarize"]
