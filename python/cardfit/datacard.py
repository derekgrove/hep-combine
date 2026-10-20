"""Read a Combine datacard (text) into plain Python objects.

Follows Combine's own reader (HiggsAnalysis/CombinedLimit python/DatacardParser.py, v10.3.1) for the parts it
supports, and stops with a clear message on anything it does not. Silently ignoring a line would change the model.

Supported:
  imax / jmax / kmax, shapes, bin + observation, bin / process / process / rate,
  lnN (symmetric "1.1" and asymmetric "0.9/1.1"), rateParam (a number, optional [min,max]), param,
  autoMCStats, group.
Not yet: gmN, lnU, shape systematics, extArg, nuisance edit, rateParam formulas, discrete, ...
"""
from dataclasses import dataclass, field
import fnmatch


class DatacardError(Exception):
    pass


@dataclass
class LogNormal:
    """One lnN nuisance: for each (bin, process) it touches, (kappa_down, kappa_up). Symmetric entries store
    (1/kappa, kappa), which is exactly how Combine's interpolation treats them."""
    name: str
    effects: dict = field(default_factory=dict)        # (bin, process) -> (kappa_down, kappa_up)


@dataclass
class RateParam:
    """A free multiplicative factor on every (bin, process) matching its patterns."""
    name: str
    targets: list = field(default_factory=list)         # (bin pattern, process pattern)
    initial: float = 1.0
    bounds: tuple = None


@dataclass
class Param:
    """A Gaussian constraint on a parameter: mean, sigma (or sigma_down, sigma_up)."""
    name: str
    mean: float
    sigma_down: float
    sigma_up: float


@dataclass
class AutoMCStats:
    channel: str            # bin name or pattern
    threshold: float
    include_signal: bool
    hist_mode: int


@dataclass
class Datacard:
    path: str
    bins: list                         # channel names, in the order of the observation line
    observation: dict                  # bin -> observed count
    cells: list                        # (bin, process) in the order of the rate line
    rates: dict                        # (bin, process) -> expected rate
    signals: set                       # process names with process index <= 0
    shapes: list = field(default_factory=list)   # raw shapes lines: (process, channel, file, hist, syst hist)
    lognormals: list = field(default_factory=list)
    rate_params: list = field(default_factory=list)
    params: list = field(default_factory=list)
    auto_mc_stats: list = field(default_factory=list)
    groups: dict = field(default_factory=dict)

    @property
    def processes(self):
        seen = []
        for _, p in self.cells:
            if p not in seen:
                seen.append(p)
        return seen

    def summary(self):
        n_entries = sum(len(l.effects) for l in self.lognormals)
        return (f"{self.path}\n"
                f"  {len(self.bins)} bins, {len(self.processes)} processes ({len(self.signals)} signal), "
                f"{len(self.cells)} (bin, process) cells\n"
                f"  {len(self.lognormals)} lnN nuisances ({n_entries} entries), {len(self.rate_params)} rateParams, "
                f"{len(self.params)} param constraints, autoMCStats: {'yes' if self.auto_mc_stats else 'no'}")


def _number(text, where):
    try:
        return float(text)
    except ValueError:
        raise DatacardError(f"{where}: expected a number, got {text!r}") from None


def _kappa(text, where):
    """lnN entry -> (kappa_down, kappa_up), or None for '-' and for an entry of exactly 1 (no effect)."""
    if text == "-":
        return None
    if "/" in text:
        lo, hi = (_number(t, where) for t in text.split("/"))
        if lo <= 0 or hi <= 0:
            raise DatacardError(f"{where}: lnN kappas must be > 0, got {text}")
        return lo, hi
    k = _number(text, where)
    if k == 0 or k == 1:
        return None                       # Combine skips 0 ("-") and 1 (no effect)
    if k < 0:
        raise DatacardError(f"{where}: lnN kappa must be > 0, got {text}")
    return 1.0 / k, k


def read(path):
    with open(path) as fh:
        lines = fh.read().splitlines()

    bins, observation, shapes = None, None, []
    cell_bins = cell_procs = cell_ids = cell_rates = None
    lognormals, rate_params, params, auto, groups = [], {}, [], [], {}

    for number, raw in enumerate(lines, 1):
        line = raw.split("#", 1)[0].strip()
        if not line or line.startswith("---"):
            continue
        where = f"{path}:{number}"
        words = line.split()
        key = words[0]

        if key in ("imax", "jmax", "kmax"):
            continue
        if key == "shapes":
            if len(words) < 5:
                raise DatacardError(f"{where}: shapes line needs process, channel, file, histogram")
            shapes.append(tuple(words[1:6]) + (None,) * (6 - len(words)))
            continue
        if key == "bin" and cell_bins is None and observation is None and bins is None:
            bins = words[1:]
            continue
        if key == "observation":
            if bins is None:
                raise DatacardError(f"{where}: observation before its bin line")
            if len(words) - 1 != len(bins):
                raise DatacardError(f"{where}: {len(words) - 1} observations for {len(bins)} bins")
            observation = {b: _number(v, where) for b, v in zip(bins, words[1:])}
            continue
        if key == "bin":
            cell_bins = words[1:]
            continue
        if key == "process":
            values = words[1:]
            try:
                ids = [int(v) for v in values]
                cell_ids = ids
            except ValueError:
                cell_procs = values
            continue
        if key == "rate":
            cell_rates = [_number(v, where) for v in words[1:]]
            continue

        # systematics and directives: "<name> <type> ..."
        if len(words) < 2:
            raise DatacardError(f"{where}: cannot read {line!r}")
        name, kind = words[0], words[1]
        if kind == "lnN":
            if cell_rates is None:
                raise DatacardError(f"{where}: lnN before the rate line")
            values = words[2:]
            if len(values) != len(cell_rates):
                raise DatacardError(f"{where}: {name} has {len(values)} entries for {len(cell_rates)} cells")
            ln = LogNormal(name)
            for b, p, v in zip(cell_bins, cell_procs, values):
                k = _kappa(v, f"{where} ({name}, {b}, {p})")
                if k is not None:
                    ln.effects[(b, p)] = k
            lognormals.append(ln)
        elif kind == "rateParam":
            if len(words) < 5:
                raise DatacardError(f"{where}: rateParam needs bin, process and an initial value")
            if any(c in words[4] for c in "@()"):
                raise DatacardError(f"{where}: rateParam formulas are not supported yet")
            rp = rate_params.setdefault(name, RateParam(name, initial=_number(words[4], where)))
            rp.targets.append((words[2], words[3]))
            if len(words) > 5:
                lo, hi = words[5].strip("[]").split(",")
                rp.bounds = (_number(lo, where), _number(hi, where))
        elif kind == "param":
            mean = _number(words[2], where)
            if "/" in words[3]:
                lo, hi = words[3].split("/")
                params.append(Param(name, mean, abs(_number(lo, where)), abs(_number(hi, where))))
            else:
                s = _number(words[3], where)
                params.append(Param(name, mean, s, s))
        elif kind == "autoMCStats":
            auto.append(AutoMCStats(name, _number(words[2], where),
                                    bool(int(words[3])) if len(words) > 3 else False,
                                    int(words[4]) if len(words) > 4 else 1))
        elif kind == "group":
            groups[name] = words[3:] if len(words) > 2 and words[2] == "=" else words[2:]
        else:
            raise DatacardError(f"{where}: '{kind}' ({name}) is not supported yet")

    if bins is None or observation is None:
        raise DatacardError(f"{path}: no bin/observation lines")
    if None in (cell_bins, cell_procs, cell_ids, cell_rates):
        raise DatacardError(f"{path}: incomplete bin/process/process/rate block")
    if not (len(cell_bins) == len(cell_procs) == len(cell_ids) == len(cell_rates)):
        raise DatacardError(f"{path}: bin/process/rate lines have different lengths")

    cells = list(zip(cell_bins, cell_procs))
    if len(set(cells)) != len(cells):
        raise DatacardError(f"{path}: a (bin, process) pair appears twice")
    signals = {p for p, i in zip(cell_procs, cell_ids) if i <= 0}
    for rp in rate_params.values():
        for bpat, ppat in rp.targets:
            if not any(fnmatch.fnmatchcase(b, bpat) and fnmatch.fnmatchcase(p, ppat) for b, p in cells):
                raise DatacardError(f"{path}: rateParam {rp.name} ({bpat}, {ppat}) matches no cell")

    return Datacard(path=path, bins=bins, observation=observation, cells=cells,
                    rates=dict(zip(cells, cell_rates)), signals=signals, shapes=shapes,
                    lognormals=lognormals, rate_params=list(rate_params.values()), params=params,
                    auto_mc_stats=auto, groups=groups)
