"""Read the histograms a datacard's `shapes` lines point to, for one-bin (counting) channels.

Used for what the text card does not carry: the MC statistical error of each (bin, process), which
autoMCStats needs, and rates or observations given as -1 ("take it from the histogram").

Rule matching follows Combine (ShapeTools.py getShape): an exact (process, channel) rule beats
(process, *), which beats (*, channel), which beats (*, *). $PROCESS, $CHANNEL and $MASS are substituted.
Multi-bin histograms are refused for now: the model here is one number per (bin, process).
"""
from pathlib import Path


def _rule(card, process, channel):
    for p, c in ((process, channel), (process, "*"), ("*", channel), ("*", "*")):
        for rule in card.shapes:
            if rule[0] == p and rule[1] == c:
                return rule
    return None


def _name(template, process, channel, mass):
    return template.replace("$PROCESS", process).replace("$CHANNEL", channel).replace("$MASS", mass)


def read_cells(card, cells, mass="120", log=print):
    """{(bin, process): (content, error)} for the given cells, from the shapes files."""
    import uproot                                    # only needed when a card's numbers live in ROOT files

    files, out, missing = {}, {}, []
    for b, p in cells:
        rule = _rule(card, p, b)
        if rule is None:
            raise ValueError(f"no shapes line covers process {p} in bin {b}")
        if rule[2] == "FAKE":
            continue
        path = Path(card.path).parent / rule[2]
        if path not in files:
            log(f"  reading histograms from {path}")
            files[path] = uproot.open(path)
        key = _name(rule[3], p, b, mass)
        try:
            h = files[path][key]
        except KeyError:
            missing.append(key)
            continue
        values, variances = h.values(flow=False), h.variances(flow=False)
        if len(values) != 1:
            raise ValueError(f"{path}:{key} has {len(values)} bins; only one-bin channels are supported yet")
        out[(b, p)] = (float(values[0]), float(variances[0]) ** 0.5)
    if missing:
        raise ValueError(f"{len(missing)} histograms not found, e.g. {missing[:3]}")
    return out
