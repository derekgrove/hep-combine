"""hep-combine-ref: pure-Python reference implementation of the hep-combine binned likelihood."""
from .datacard import read, Datacard, DatacardError
from .model import Model
from .fit import fit, find_minima, FitResult

__version__ = "0.2.0"


def load(path, mass="120", log=print):
    """Read a card and build its model, reading the shapes files only if the model needs them (autoMCStats)."""
    card = read(path)
    mc_errors = None
    if card.auto_mc_stats:
        from .shapes import read_cells
        mc_errors = read_cells(card, card.cells, mass=mass, log=log)
    return Model(card, mc_errors=mc_errors)
