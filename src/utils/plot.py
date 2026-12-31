"""Plot-config reading, statistics, figures and HTML pages for scripts that plot
curves.

The value conventions and the run matching these rest on (`is_null`,
`value_str`, `null_mask`, `assign_configs`) are in src.utils.matching, which
imports no plotting library.
"""

import colorsys
import fnmatch
import io
import itertools
import json
import os
import re
import shutil
import urllib.error
import urllib.request
import warnings
import zipfile
import ast
from dataclasses import dataclass
from functools import lru_cache
from html import escape
from pathlib import Path
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.colors as mc
from matplotlib import font_manager
from matplotlib import pyplot as plt
from pathvalidate import sanitize_filename
from tqdm import tqdm

from src.utils.id import (
    CONFIG_ID,
    SEED,
    compose_configs,
    composed_config,
    decode_stat,
    load_yaml,
)
from src.utils.matching import (
    assign_configs,
    exempt_key,
    is_null,
    native,
    null_mask,
    split_config_label,
    value_str,
)
from src.utils.misc import warn_once
from src.utils.sweep import config_groups, expand_sweep, format_override, load_sweep


# -----------------------------------------------------------------------------
# ----- Plot config -----------------------------------------------------------
# -----------------------------------------------------------------------------

def apply_filters(
    frame: pd.DataFrame,
    pairs: list[str],
    flag: str,
    keep: bool,
) -> tuple[pd.DataFrame, list[str]]:
    """Keep (or drop) the rows matching `KEY=VALUE` pairs. The same key twice is
    an OR, different keys are an AND. Raises ValueError on a malformed pair or a
    key the frame does not have, for the caller to turn into whatever its command
    line does with a bad argument.

    Returns (frame, [messages]) -- one message per key, saying how many rows it
    took out, which the caller prints if it is being verbose."""

    filters = {}
    for pair in pairs:
        if "=" not in pair:
            raise ValueError(f"{flag} value '{pair}' must be in KEY=VALUE form")
        key, value = pair.split("=", 1)
        filters.setdefault(key, set()).add(value)

    messages = []
    for key, values in filters.items():
        col = ("hyperparameter", key)
        if col not in frame.columns:
            raise ValueError(
                f"{flag} key '{key}' not found among hyperparameter columns"
            )
        # The values are compared as value_str renders them, on both sides: what
        # the data holds as 0.0 is written 0, and `KEY=0.0` should still match it.
        mask = frame[col].map(value_str).isin({value_str(v) for v in values})
        before = len(frame)
        frame = frame[mask] if keep else frame[~mask]
        messages.append(f"{flag} {key}={sorted(values)}: {before} -> {len(frame)} rows")
    return frame, messages


PLOT_CONFIG_DIR = "configs/plots"


def add_config_group_args(parser):
    """Add the `-a/--algorithms` and `-e/--environments` options, the config
    group directories a script matches runs against, to an argparse parser and
    return it."""

    parser.add_argument(
        "-a", "--algorithms",
        default="configs/algorithm",
        help="Directory of algorithm YAMLs.",
    )
    parser.add_argument(
        "-e", "--environments",
        default="configs/environment",
        help="Directory of environment YAMLs.",
    )
    return parser


def is_skipped_config(config_path) -> bool:
    """Whether a plot config is marked to be left undrawn, that is, whether its
    first non-empty line starts with `# skip` or `#skip`."""

    try:
        with open(config_path, "r", encoding="utf-8") as f:
            for line in f:
                stripped = line.strip().lower()
                if not stripped:
                    continue
                return stripped.startswith("# skip") or stripped.startswith("#skip")
    except OSError:
        return False
    return False


def load_plot_configs(name: str):
    """Every plot config `-p name` asks for, as [(name, path, contents)].

    A directory is a set of figures that belong together -- one sweep's, say --
    with a file per set inside it or in any of its subdirectories, and every one
    of them is drawn: `-p example` reads configs/plots/example/**/*.yaml. A file
    whose first non-empty line starts with `# skip` is left out. A single file is
    one such set.

    The name each comes back with is its path under PLOT_CONFIG_DIR without the
    extension, e.g. "example/default" or "example/ablations/eps", which is what
    a caller writing one directory of figures per config should name it by
    -- otherwise every `default.yaml` in the repo writes over the same place."""

    for candidate in (
        name,
        os.path.join(PLOT_CONFIG_DIR, str(name)),
        os.path.join(PLOT_CONFIG_DIR, f"{name}.yaml"),
    ):
        if not candidate:
            continue
        path = Path(candidate)
        if path.is_file():
            files = [path]
            break
        if path.is_dir():
            files = sorted(p for p in path.rglob("*.yaml"))
            if not files:
                raise SystemExit(f"No .yaml in {path}, so there is nothing to plot.")
            files = [p for p in files if not is_skipped_config(p)]
            if not files:
                raise SystemExit(
                    f"Every .yaml in {path} is marked `# skip`, so there is nothing to plot."
                )
            break
    else:
        raise SystemExit(
            f"No plot config '{name}', and none in {PLOT_CONFIG_DIR} by that name."
        )

    out = []
    for path in files:
        try:
            stem = os.path.splitext(os.path.relpath(path, PLOT_CONFIG_DIR))[0]
        except ValueError:  # another drive: no path relative to that one
            stem = path.stem
        if stem.startswith(".."):
            stem = path.stem
        out.append((stem.replace(os.sep, "/"), str(path), read_plot_config(path)))
    return out


def read_plot_config(path, seen=()):
    """One plot config, with whatever it inherits from already under it.

        default: [main]      # or `defaults:`, or a bare name

    names configs in the same directory to start from, later ones winning over
    earlier ones and this file winning over all of them. The merge is at the top
    level only: a block this file declares REPLACES the inherited one rather than
    adding to it, so an ablation that lists its own `configs` draws those and not
    also the ones it inherited -- and it still gets the environments, statistics
    and layout of the config it started from."""

    path = Path(path)
    if str(path) in seen:
        raise SystemExit(f"Plot config {path} inherits from itself.")
    cfg = load_yaml(str(path)) or {}

    # Both spellings are popped before either is read: `or` short-circuits, so
    # popping them inside one expression leaves the second key in `cfg` whenever
    # the first is present, and it merges in as a block of its own.
    declared = cfg.pop("default", None)
    declared_plural = cfg.pop("defaults", None)
    parents = declared or declared_plural or []
    if isinstance(parents, (str, os.PathLike)):
        parents = [parents]

    merged = {}
    for parent in parents:
        for candidate in (
            path.parent / f"{parent}.yaml",
            path.parent / str(parent),
            Path(PLOT_CONFIG_DIR) / f"{parent}.yaml",
        ):
            if candidate.is_file():
                merged.update(read_plot_config(candidate, (*seen, str(path))))
                break
        else:
            raise SystemExit(
                f"{path} inherits from '{parent}', which is not a config in "
                f"{path.parent}."
            )
    merged.update(cfg)
    return merged


# The key an entry names itself with; everything else in it selects runs. Of
# those, `algorithm` and `environment` hold a label assign_configs wrote rather
# than a recorded value, and are matched on their stem.
LABEL_KEY = "plot.label"
COLOR_KEY = "plot.color"
# Keys under this prefix are directives about how to draw an entry, not
# hyperparameters selecting its runs. A run records none of them, so one left in
# a selector would select nothing.
PLOT_PREFIX = "plot."
LABEL_KEYS = ("algorithm", "environment")


def plot_entries(plot_cfg: dict, with_directives: bool = False):
    """The configurations a plot config draws, in the order it writes them, as
    [(group name, label, selector)], or [(group name, label, selector,
    directives)] under `with_directives`.

        configs:
          <group>:
            - <hyperparameter>: <value>     # what selects the runs
              plot.label: "..."             # what to call them
              plot.color: "purple"          # what to draw it in

    A group is a family drawn in one hue (see style_entries). An entry that names
    no hyperparameter would select every run, so it is dropped and reported
    rather than drawn.

    Every key under `plot.` is a directive rather than a hyperparameter, so it is
    taken out of the selector and returned separately, under the name it was
    written with. A run records none of them, and one left in the selector would
    select nothing."""

    entries = []
    for name, group in (plot_cfg.get("configs") or {}).items():
        for i, entry in enumerate(group or []):
            selector = dict(entry)
            directives = {
                key: selector.pop(key)
                for key in list(selector) if key.startswith(PLOT_PREFIX)
            }
            label = directives.get(LABEL_KEY)
            if not selector:
                print(
                    f"WARNING: config '{name}' entry {i + 1} names no "
                    f"hyperparameter, so it selects every run; skipping."
                )
                continue
            found = (
                name,
                label or ", ".join(f"{k}={value_str(v)}" for k, v in selector.items()),
                selector,
            )
            entries.append(found + (directives,) if with_directives else found)
    return entries


# Among the entries of one hue: the first is a darkened palette colour, the last
# lands at MAX_BRIGHTEN, and the ones between are spaced evenly, so two entries
# read as clearly as four.
DARKEN = -0.25
MAX_BRIGHTEN = 0.72
LINESTYLES = ["-", "--", ":", "-."]
# Bars carry the same distinction the linestyles carry in the curves, so a
# printout in grey still tells a group's entries apart.
HATCHES = ["", "///", "...", "xxx", "\\\\"]


def shade(color, amount):
    """Lighten (amount > 0) or darken (amount < 0) a colour and return it, by
    moving its lightness that fraction of the way to white or to black."""

    h, l, s = colorsys.rgb_to_hls(*mc.to_rgb(color))
    l = min(1.0, l + amount * (1.0 - l)) if amount >= 0 else max(0.0, l + amount * l)
    return colorsys.hls_to_rgb(h, l, s)


def style_entries(plot_cfg: dict, blocks=("configs",)):
    """Return the entries of the plot config's `blocks`, block by block in the
    order of `blocks` and within a block in the order the config writes them,
    each with what to draw it in, as a list of dicts with:

        group       the colour group it belongs to, as (block, group name), so
                    groups of the same name in two blocks stay apart
        group_label what to call the group: its value in the plot config's
                    `group_labels`, a mapping of group names to labels, and None
                    when that mapping leaves it out
        selector    what the runs must hold, as {hyperparameter: value}
        label       what to call them
        base_color  the group's palette colour, unshaded
        color       the hue's palette colour, shaded by the entry's position
                    among the entries of that hue
        linestyle   varied the same way, so a printout in grey still reads
        hatch       the same distinction, for bars

    Every block is in the format of `configs`. Which hue a group gets is fixed by
    `color_scheme`, a list in palette order, so a group is the same colour
    whichever figure draws it, and however many others it is drawn beside. An
    item of the list is a group name, an fnmatch pattern over group names such as
    `<prefix>*`, or a list of names and patterns, and a group takes the palette
    index of the first item that matches its name. A group name no item matches
    takes the next free index after the list, in the order the blocks write it,
    and keeps it in every block.

        color_scheme:
          - <group>
          - <prefix>*
          - [<group>, <prefix>*]

    The entries of one palette colour, across groups and blocks, are shaded,
    styled and hatched as one sequence: the first is the darkened palette colour,
    the last is the darkened colour brightened by MAX_BRIGHTEN, and the ones
    between are spaced evenly. Indices past the end of the palette wrap around to
    its start and share the sequence of the colour they wrap to. A palette colour
    with a single entry keeps it undarkened.

    An entry's `plot.color` overrides the shade it would have been given. Anything
    matplotlib reads as a colour does: a name, a hex string, an (r, g, b) triple.
    Its linestyle and hatch are left alone, so it stays distinguishable in grey.

    Every script that puts several configurations on one axis reads its entries
    here, so a configuration is the same colour in all of them."""

    by_group = {}
    for block in blocks:
        for name, label, selector, directives in plot_entries(
            {"configs": plot_cfg.get(block) or {}},
            with_directives=True,
        ):
            by_group.setdefault((block, name), []).append((label, selector, directives))

    group_labels = plot_cfg.get("group_labels") or {}
    scheme = [
        item if isinstance(item, list) else [item]
        for item in plot_cfg.get("color_scheme") or []
    ]
    hue = {}
    free = len(scheme)
    for _block, name in by_group:
        if name in hue:
            continue
        matched = [
            i for i, patterns in enumerate(scheme)
            if any(fnmatch.fnmatchcase(name, str(p)) for p in patterns)
        ]
        if matched:
            hue[name] = matched[0]
        else:
            hue[name] = free
            free += 1

    of_hue = {}
    for (_block, name), group in by_group.items():
        k = hue[name] % len(PALETTE)
        of_hue[k] = of_hue.get(k, 0) + len(group)

    entries = []
    seen = {}
    for (block, name), group in by_group.items():
        k = hue[name] % len(PALETTE)
        base = PALETTE[k]
        n = of_hue[k]
        for label, selector, directives in group:
            i = seen.get(k, 0)
            seen[k] = i + 1
            if n == 1:
                color = base
            elif i == 0:
                color = shade(base, DARKEN)
            else:
                color = shade(shade(base, DARKEN), MAX_BRIGHTEN * i / (n - 1))
            if directives.get(COLOR_KEY) is not None:
                try:
                    color = mc.to_rgb(directives[COLOR_KEY])
                except ValueError:
                    raise SystemExit(
                        f"'{label}' asks for {COLOR_KEY}="
                        f"{directives[COLOR_KEY]!r}, which matplotlib does not "
                        f"read as a colour."
                    )
            entries.append({
                "group": (block, name),
                "group_label": group_labels.get(name),
                "selector": selector,
                "label": label,
                "base_color": base,
                "color": color,
                "linestyle": LINESTYLES[i % len(LINESTYLES)],
                "hatch": HATCHES[i % len(HATCHES)],
            })
    return entries


def hyperparameter_strings(frame, assigned: tuple = ()) -> dict:
    """Return {hyperparameter: its column of `frame` rendered by value_str},
    without the hyperparameters `assigned` names, the form composed_mask and
    composed_sweep_mask compare. Computed once, it serves every comparison on the
    same frame."""

    return {
        c[1]: frame[c].map(value_str)
        for c in frame.columns
        if c[0] == "hyperparameter" and c[1] not in assigned
    }


def composed_mask(
    frame,
    flat,
    assigned: tuple = LABEL_KEYS,
    ignore: frozenset = frozenset(),
    as_str: dict | None = None,
):
    """The rows of `frame` whose whole recorded configuration is `flat`, as a
    boolean mask.

    `flat` is a configuration as {dotted key: value}, composed from what an entry
    or a sweep names (see src.utils.id.composed_config). The comparison runs in
    both directions over the hyperparameter columns: a key `flat` does not hold
    is one the row must not record either, since a configuration is the whole of
    what it sets. `value_str` renders a null the same as an unrecorded key, so
    absent and null compare equal.

    `assigned` names the columns assign_configs wrote. Those are labels rather
    than recorded keys, and a composed configuration holds a config group as its
    contents rather than under the group's own name, so they take no part.

    `ignore` is the same exemption `assign_configs` takes, for keys a launch set
    for every run alike: composing gives them the value the YAMLs declare, which
    is not the value any run holds. A key exempt from one comparison and not the
    other would let a run be an environment and not be any configuration of it.

    `as_str` is hyperparameter_strings(frame). Without it, the columns are
    rendered on every call."""

    if as_str is None:
        as_str = hyperparameter_strings(frame)
    if any(
        k not in as_str and not is_null(v) and not exempt_key(k, ignore)
        for k, v in flat.items()
    ):
        # A key the configuration sets and no run recorded: no row is it.
        return pd.Series(False, index=frame.index)

    mask = pd.Series(True, index=frame.index)
    for key, series in as_str.items():
        if key in assigned or exempt_key(key, ignore):
            continue
        mask &= series == value_str(flat.get(key))
    return mask


def entry_config(env: str, selector: dict, label: str) -> dict | None:
    """The whole configuration an entry composes to in `env`, as
    {dotted key: value}, or None when the entry pins another environment.

    An entry names part of a configuration; the rest comes from the config files
    it selects and from configs/default.yaml under them. The environment is
    composed in from the group being drawn, since one entry stands for one
    configuration per environment of its group."""

    overrides = dict(selector)
    named = overrides.get("environment")
    if named is not None and split_config_label(value_str(named))[0] != env:
        return None
    overrides["environment"] = env

    for key, value in overrides.items():
        if key in config_groups() and split_config_label(value_str(value))[1]:
            raise SystemExit(
                f"Entry '{label}' selects {key}={value_str(value)}, which names "
                f"a config file and the overrides applied on top of it. That is "
                f"a label a figure prints, not something Hydra can compose: name "
                f"the file and the overridden keys separately."
            )

    return composed_config(
        tuple(format_override(k, v) for k, v in sorted(overrides.items()))
    )


def entry_mask(frame, as_str, env, selector, label, ignored, matched):
    """Return the runs of `frame` in one environment that an entry selects, as a
    boolean mask: the ones whose whole recorded configuration is the one the
    entry composes to there, all False when the entry pins another environment.

    The comparison covers every key, the ones the entry leaves out included: a
    run launched with another value for one of those is a different
    configuration, and belongs to whichever entry composes to it. `as_str` is
    hyperparameter_strings(frame). `ignored` and `matched` are the pair
    assign_groups returned for the plot config, and have to be that pair: a mask
    built under one set of exemptions says nothing about a comparison made under
    another."""

    flat = entry_config(env, selector, label)
    if flat is None:
        return pd.Series(False, index=frame.index)
    return composed_mask(frame, flat, ignore=ignored, as_str=as_str) & matched


def entry_rows(frame, as_str, cache, env, index, entry, ignored, matched):
    """Return the rows of `frame` that entry_mask selects for `entry` in `env`.

    The answer is kept in `cache` under (env, index), since the same
    (environment, entry) is asked for repeatedly and each answer costs a
    comparison against every hyperparameter column of the frame. A cache holds
    the answers of one (`ignored`, `matched`) pair."""

    key = (env, index)
    if key not in cache:
        cache[key] = frame[
            entry_mask(
                frame,
                as_str,
                env,
                entry["selector"],
                entry["label"],
                ignored,
                matched,
            )
        ]
    return cache[key]


def sweep_overrides(global_sweep: dict, sweep: list) -> list:
    """Return the overrides of every configuration a sweep declares, one tuple
    per configuration, in the form composed_config takes."""

    return [
        tuple(format_override(k, v) for k, v in hp.items())
        for hp in expand_sweep(global_sweep, sweep)
    ]


def compose_sweeps(sweeps, progress: bool = False):
    """Compose every configuration of every (global_sweep, sweep) pair in
    `sweeps` in one call of compose_configs, which composes a configuration
    declared by several sweeps once. `progress` shows a tqdm bar over the
    configurations composed."""

    compose_configs(
        [
            overrides
            for global_sweep, sweep in sweeps
            for overrides in sweep_overrides(global_sweep, sweep)
        ],
        progress=progress,
    )


def composed_sweep_mask(
    df: pd.DataFrame,
    sweep: list,
    global_sweep: dict,
    assigned: tuple = LABEL_KEYS,
    as_str: dict | None = None,
) -> tuple[pd.Series, str]:
    """The rows whose whole recorded configuration is one a sweep COMPOSES, as
    (mask, message).

    An entry declares part of a configuration; the rest comes from the config
    files it selects and from configs/default.yaml under them, so a run launched
    before any of those changed no longer belongs to the sweep even where every
    key the entry declares still agrees.

    Compared over every key the data records, in both directions: a key the
    composed config does not hold is one the run must not record either, since a
    configuration is the whole of what it sets. `value_str` renders a null the
    same as an unrecorded key, so absent and null compare equal, while a recorded
    value against an absent key does not.

    `assigned` names the columns assign_configs wrote. Those name the group a run
    was launched from, and a composed config holds a group as its contents rather
    than under the group's own name, so comparing them would fail every row. The
    contents are compared, which is what decides the config.

    The configurations not composed yet are composed in worker processes (see
    src.utils.id.compose_configs).

    `as_str` is hyperparameter_strings of `df` and `assigned`, for a caller
    matching the same frame several times; None renders it here.

    The message says how the comparison was split, for a caller being verbose."""

    # value_str once per column, not once per configuration: the comparison below
    # runs for every combination the sweep declares.
    if as_str is None:
        as_str = hyperparameter_strings(df, assigned)
    # A column holding one value throughout cannot tell two runs apart, so it is
    # checked once per configuration as a scalar instead of as a mask over every
    # row. A configuration that disagrees on one of them matches no run, and the
    # check runs before any mask is built.
    constant = {
        key: series.iat[0]
        for key, series in as_str.items() if series.nunique() == 1
    }
    varying = {
        key: series for key, series in as_str.items() if key not in constant
    }

    configs = sweep_overrides(global_sweep, sweep)
    compose_configs(configs)
    composed = pd.Series(False, index=df.index)
    for overrides in configs:
        flat = composed_config(overrides)
        # A key the composed config sets and the data has no column for is a
        # key no run recorded, so no run has this configuration. A null is
        # the exception: an absent column already means null everywhere.
        if any(k not in as_str and not is_null(v) for k, v in flat.items()):
            continue
        if any(value_str(flat.get(k)) != v for k, v in constant.items()):
            continue
        mask = pd.Series(True, index=df.index)
        for key, series in varying.items():
            mask &= series == value_str(flat.get(key))
        composed |= mask

    message = (
        f"Matching on {len(varying)} varying key(s), "
        f"{len(constant)} constant one(s) checked per configuration"
    )
    return composed, message


# The keys of a plot config's `environments` mapping that describe one
# environment. A mapping holding none of them is a group of environments.
ENV_ENTRY_KEYS = frozenset({"label", "ylim", "score_bounds"})


def env_groups(plot_cfg: dict):
    """Read a plot config's `environments` and return {group name: [environment]},
    which is what splits the figures: environments in one group share a figure,
    and each group gets its own.

    A group's environments are written either as a list, or as the mapping that
    also gives each of them a label and its y-axis limits (see plot_labels) --
    what an environment is called and which figure it lands in are the same
    question asked twice, so they are answered in one place."""

    raw = plot_cfg.get("environments") or {}
    if not raw:
        return {}
    groups = {}
    for name, entry in raw.items():
        if isinstance(entry, (list, tuple)):
            groups[name] = list(entry)
        elif isinstance(entry, dict) and not ENV_ENTRY_KEYS & set(entry):
            groups[name] = list(entry)
        else:
            # Not a group at all: one environment, at the top level, so the whole
            # block is a single unnamed group.
            return {"": list(raw)}
    return groups


def plot_labels(plot_cfg: dict):
    """Display labels, y-axis limits and score bounds from a plot config.

        statistics:  {name: label}
        environments: {name: label} or
                      {name: {label:, ylim: {statistic: [lo, hi]},
                              score_bounds: {statistic: [lo, hi]}}},
                      optionally nested one level under a group name

    Returns (statistics, environments, ylims, score_bounds), the first two mapping
    a name to its label and the last two mapping (environment, statistic) to a
    pair of bounds. `score_bounds` are the bounds scores are normalized by, and
    an (environment, statistic) without one takes its `ylim`. A config declaring
    none of them gives four empty dicts: labeling is optional, and a name with
    no entry is shown as it is written in the data.

    A figure is labeled by the config that draws it. The same statistic can be
    "Test Return" in one figure and "return" in another, and a name that has to be
    the same everywhere is the one already in the data -- which is what the
    interactive pages show, having no plot config to read.

    Algorithms are not labeled here. What names a configuration is the plot
    config's `plot.label`, the sweep entry it came from, or the hyperparameters
    that tell it apart from its neighbours -- none of which a name-to-label map
    can reach."""

    cfg = plot_cfg or {}
    environments, ylims, score_bounds = {}, {}, {}

    def add_env(name, entry):
        if isinstance(entry, dict):
            environments[name] = entry.get("label", name)
            for stat, bounds in (entry.get("ylim") or {}).items():
                ylims[(name, stat)] = tuple(bounds)
                score_bounds[(name, stat)] = tuple(bounds)
            for stat, bounds in (entry.get("score_bounds") or {}).items():
                score_bounds[(name, stat)] = tuple(bounds)
        else:
            environments[name] = entry

    for name, entry in (cfg.get("environments") or {}).items():
        # A mapping is a group of environments unless it describes one.
        if isinstance(entry, dict) and not ENV_ENTRY_KEYS & set(entry):
            for env, env_entry in entry.items():
                add_env(env, env_entry)
        else:
            add_env(name, entry)

    return dict(cfg.get("statistics") or {}), environments, ylims, score_bounds


# -----------------------------------------------------------------------------
# ----- Missing runs ----------------------------------------------------------
# -----------------------------------------------------------------------------

def write_missing_runs_script(
    folder: str,
    missing_runs_data: dict,
    submitit_module: str = "submit_jobs_slurm",
    filename: str = "submit_missing_runs.py",
) -> tuple[str, int]:
    """Write a script relaunching every missing run through
    `{submitit_module}.submit_jobs(...)` -- all cluster settings stay in that
    module, picked up on import. Returns (path, n_jobs). With nothing missing the
    script is still written, with an empty `missing_jobs`, so the file always
    reflects the run that produced it rather than a stale earlier one.

    `missing_runs_data` is `{combo_key: (hp_overrides, [seeds])}` and submit_jobs
    takes `(hp_overrides, seeds)` pairs, so the overrides are passed through as
    they are -- `environment` and `algorithm` are ordinary keys among them.

    The command line of the written script is read off submit_jobs' own
    signature: every parameter becomes an option passed straight back, keeping
    its default, or required when it has none. Change that signature and the next
    script picks the change up. Raises if the module or the function is not
    there, rather than write a script that cannot pass on the options."""

    jobs = [
        (
            {k: native(v) for k, v in hp_overrides.items()},
            sorted({native(s) for s in seeds}),
        )
        for hp_overrides, seeds in missing_runs_data.values()
        if seeds
    ]

    source = Path(submitit_module.replace(".", "/") + ".py")
    if not source.exists():
        raise FileNotFoundError(
            f"{source} not found: the script's command line is read off submit_jobs()"
        )
    func = next(
        (
            node
            for node in ast.walk(ast.parse(source.read_text(encoding="utf-8")))
            if isinstance(node, ast.FunctionDef) and node.name == "submit_jobs"
        ),
        None,
    )
    if func is None:
        raise AttributeError(f"no submit_jobs() in {source}")

    options, passed = [], []
    spec = func.args
    # Every parameter but the jobs themselves, paired with its default or None
    # where it has none.
    padding = [None] * (len(spec.args) - len(spec.defaults))
    named = list(zip(spec.args, padding + list(spec.defaults)))[1:]
    named += list(zip(spec.kwonlyargs, spec.kw_defaults))

    for arg, node in named:
        if node is None:
            options.append(f'parser.add_argument("--{arg.arg}", required=True)')
            passed.append(f"{arg.arg}=args.{arg.arg}")
            continue
        try:
            default = ast.literal_eval(node)
        except ValueError:
            continue
        if isinstance(default, bool):
            action = "store_false" if default else "store_true"
            options.append(f'parser.add_argument("--{arg.arg}", action="{action}")')
        elif isinstance(default, (int, float, str)):
            options.append(
                f'parser.add_argument("--{arg.arg}", type={type(default).__name__}, '
                f"default={default!r})"
            )
        elif isinstance(default, (list, tuple)):
            options.append(
                f'parser.add_argument("--{arg.arg}", nargs="*", default={list(default)!r})'
            )
        else:
            options.append(f'parser.add_argument("--{arg.arg}", default={default!r})')
        passed.append(f"{arg.arg}=args.{arg.arg}")

    job_lines = "[]"
    if jobs:
        job_lines = "[\n"
        for hp_overrides, seeds in jobs:
            job_lines += f"    ({hp_overrides!r}, {seeds!r}),\n"
        job_lines += "]"

    call = ", ".join(["missing_jobs"] + passed)
    script = (
        "# Auto-generated -- relaunch missing runs.\n"
        f"# Delegates to {submitit_module}.submit_jobs(...) so all cluster\n"
        "# settings stay in one place.\n"
        "import argparse\n"
        f"from {submitit_module} import submit_jobs\n"
        "\n"
        "# (hp_overrides_dict, [missing_seeds]) -- the shape submit_jobs expects.\n"
        f"missing_jobs = {job_lines}\n"
        "\n"
        "parser = argparse.ArgumentParser()\n"
        + "".join(f"{line}\n" for line in options)
        + "args = parser.parse_args()\n"
        "\n"
        f"submit_jobs({call})\n"
    )
    path = os.path.join(folder, filename)
    with open(path, "w", encoding="utf-8") as f:
        f.write(script)
    return path, len(jobs)


def launch_overrides(groups: dict, hp: dict) -> dict:
    """What to relaunch a configuration with: its hyperparameters plus the config
    groups it came from.

    `groups` maps a Hydra group name to the label assign_configs produced for it,
    e.g. {"environment": "lunar_lander (train_from_pixels=True)"}. A label carries
    the keys that did not match the group's YAML, and submit_jobs wants the group
    name it can pass as `environment=` with those keys as ordinary overrides
    beside it, so the labels are split here. A group whose value is None is left
    out rather than guessed at. `hp` wins over anything a label contributed."""

    overrides = {}
    for group, label in groups.items():
        if label is None:
            continue
        stem, label_overrides = split_config_label(str(label))
        overrides[group] = stem
        overrides.update(label_overrides)
    return {**overrides, **hp}


def record_missing(
    missing_runs: dict,
    overrides: dict,
    found: list[int],
    expected: int,
) -> list[int]:
    """Note the seeds a configuration is short of in `missing_runs`, the dict
    write_missing_runs_script writes out, and return them, empty when none are
    missing.

    `overrides` is every key that identifies the configuration, `environment` and
    `algorithm` among them if they are known -- submit_jobs takes them as ordinary
    overrides, so nothing here treats them apart."""

    missing = [s for s in range(expected) if s not in found]
    if not missing:
        return missing
    overrides = {k: native(v) for k, v in overrides.items()}
    key = tuple(sorted((k, value_str(v)) for k, v in overrides.items()))
    _, seeds = missing_runs.setdefault(key, (overrides, []))
    seeds.extend(s for s in missing if s not in seeds)
    return missing


# -----------------------------------------------------------------------------
# ----- Style -----------------------------------------------------------------
# -----------------------------------------------------------------------------

PALETTE = [
    *[c.upper() for c in sns.color_palette("colorblind").as_hex()],
    "#000000",
]

_FONT_NAME = "Libertinus Serif"
_FONT_URL = "https://github.com/alerque/libertinus/releases/download/v7.051/Libertinus-7.051.zip"


def ensure_font():
    """Download the serif font if not on disk, register its OTFs with matplotlib,
    set rcParams."""

    if os.name == "nt":
        font_dir = Path(os.environ["LOCALAPPDATA"]) / "Microsoft" / "Windows" / "Fonts"
    else:
        font_dir = Path.home() / ".local" / "share" / "fonts"
    font_dir.mkdir(parents=True, exist_ok=True)

    existing = list(font_dir.glob("LibertinusSerif-*.otf"))
    if not existing:
        print(f"Downloading {_FONT_NAME}...")
        try:
            with urllib.request.urlopen(_FONT_URL, timeout=5) as resp:
                data = resp.read()
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            print(f"Skipping {_FONT_NAME} download (no connection): {e}")
            return
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            for name in z.namelist():
                if name.endswith(".otf") and "static/OTF/" in name and "Serif" in name:
                    target = font_dir / Path(name).name
                    target.write_bytes(z.read(name))
                    existing.append(target)
        print(f"Installed to {font_dir}")

    # addfont does not persist across sessions.
    for path in existing:
        font_manager.fontManager.addfont(str(path))

    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = [_FONT_NAME, "DejaVu Serif"]


def detect_precision(values, min_prec=2, max_prec=6, sig_figs=2):
    """Decimal places for a set of numbers: distinct values must format to
    distinct strings, small numbers keep enough significant digits, integers use
    fewer decimals."""

    valid = [float(v) for v in values if v is not None and np.isfinite(v)]
    if not valid:
        return min_prec

    arr = np.array(valid)
    abs_vals = np.abs(arr[arr != 0])

    unique_vals = np.sort(np.unique(arr))
    if len(unique_vals) > 1:
        diffs = np.diff(unique_vals)
        min_diff = np.min(diffs[diffs > 0]) if np.any(diffs > 0) else None
    else:
        min_diff = None

    prec = min_prec

    if min_diff is not None and min_diff > 0 and min_diff < 1.0:
        lz = int(np.floor(-np.log10(min_diff)))
        prec = max(prec, lz + sig_figs)

    if len(abs_vals) > 0:
        min_val = np.min(abs_vals)
        if min_val < 1.0:
            lz = int(np.floor(-np.log10(min_val)))
            prec = max(prec, lz + sig_figs)

    return max(min_prec, min(max_prec, prec))


def set_3_ticks(ax, which="both"):
    """Enforce three ticks on an axis."""

    if which in ("y", "both"):
        ylo, yhi = ax.get_ylim()
        ticks = [ylo, (ylo + yhi) / 2, yhi]
        ax.set_yticks(ticks)
        ax.set_ylim(ylo, yhi)
        prec = detect_precision(ticks, min_prec=2, max_prec=6)
        ax.yaxis.set_major_formatter(plt.FormatStrFormatter(f"%.{prec}f"))
        ax.tick_params(axis="y", pad=0)
        yticks = ax.yaxis.get_major_ticks()
        if len(yticks) >= 1:
            yticks[0].label1.set_verticalalignment("bottom")
        if len(yticks) >= 3:
            yticks[-1].label1.set_verticalalignment("top")
    if which in ("x", "both"):
        xlo, xhi = ax.get_xlim()
        ticks = [xlo, (xlo + xhi) / 2, xhi]
        ax.set_xticks(ticks)
        prec_x = detect_precision(ticks, min_prec=0, max_prec=4)
        if prec_x > 0:
            ax.xaxis.set_major_formatter(plt.FormatStrFormatter(f"%.{prec_x}f"))
        xticks = ax.xaxis.get_major_ticks()
        if len(xticks) >= 1:
            xticks[0].label1.set_horizontalalignment("left")
        if len(xticks) >= 3:
            xticks[-1].label1.set_horizontalalignment("right")


# -----------------------------------------------------------------------------
# ----- Naming ----------------------------------------------------------------
# -----------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _latex_available():
    """Whether a real LaTeX installation is on PATH. Some labels use LaTeX-only
    macros (e.g. `\\displaystyle`) that mathtext cannot parse, so machines without
    LaTeX need them stripped rather than usetex just disabled."""

    return shutil.which("latex") is not None


def tex_kwargs(label):
    """matplotlib kwargs enabling LaTeX only when the label contains `$...$` math
    and LaTeX is installed. Without it, mathtext renders the math instead."""

    return (
        {"usetex": True}
        if isinstance(label, str) and "$" in label and _latex_available()
        else {}
    )


def save_figure(fig, folder, name, dpi=300, pad_inches=0.1, bbox_inches="tight"):
    """Save `fig` as `folder/name.png`, cropped to its content with `pad_inches`
    of margin, or to the Bbox in inches `bbox_inches` when one is given, and
    return the path to it, or None when the file cannot be written.

    The name is sanitized with pathvalidate, which strips the characters a
    filename cannot hold, and the path is normalized so its separators are the
    platform's own. A write that fails with an OSError prints a warning naming
    the path and the error, and the caller goes on to its next figure."""

    name = sanitize_filename(name, platform="auto")
    path = os.path.normpath(os.path.join(folder, name + ".png"))
    try:
        fig.savefig(path, bbox_inches=bbox_inches, pad_inches=pad_inches, dpi=dpi)
    except OSError as e:
        print(f"WARNING: could not write {path}: {e}")
        return None
    return path


def save_and_close(
    fig,
    folder,
    name,
    vprint,
    dpi=300,
    pad_inches=0.1,
    note="",
    bbox_inches="tight",
):
    """Save `fig` as `folder/name.png` with `dpi`, `pad_inches` and
    `bbox_inches` (see save_figure), close it, print the path followed by
    `note` through `vprint` and return 1, or return 0 when the file cannot be
    written."""

    path = save_figure(fig, folder, name, dpi=dpi, pad_inches=pad_inches, bbox_inches=bbox_inches)
    plt.close(fig)
    if path is None:
        return 0
    vprint(f"  Saved: {path}{note}")
    return 1


def write_legend(entries, plot_cfg, output_dir, font_size, rows=()):
    """Write the legend of `entries` on its own, for a figure that has to carry
    one elsewhere, and return the paths written.

    Every shape is written every time, since which one fits depends on the
    document the figure goes into rather than on the data. The horizontal is laid
    out by `legend_rows_cols`; the vertical is always one entry per row. Every
    number of rows in `rows` adds a legend laid out over that many rows (see
    write_legend_handles)."""

    # Thick strokes in the curves' linestyles. Dash lengths scale with the line
    # width, so the handle is long enough to hold a full dash-dot period.
    handles = [
        plt.Line2D(
            [], [],
            color=e["color"],
            linestyle=e["linestyle"],
            linewidth=7.0,
            solid_capstyle="butt",
            label=e["label"],
        )
        for e in entries
    ]
    return write_legend_handles(handles, plot_cfg, output_dir, font_size, rows)


def write_legend_handles(handles, plot_cfg, output_dir, font_size, rows=()):
    """Write a legend of `handles` on its own, as legend_horizontal and
    legend_vertical in `output_dir`, and return the paths written.

    The horizontal is laid out by `legend_rows_cols`; the vertical is always one
    entry per row. For every number of rows n in `rows`, legend_<n>_rows is
    written too, with ceil(len(handles) / n) columns filled column by column."""

    if not handles:
        return []
    n_cols = rows_cols(plot_cfg.get("legend_rows_cols"), len(handles))[1]
    shapes = [("legend_horizontal", n_cols), ("legend_vertical", 1)]
    shapes += [(f"legend_{n}_rows", -(-len(handles) // n)) for n in rows]

    paths = []
    for name, cols in shapes:
        fig_legend = plt.figure()
        ax_legend = fig_legend.add_subplot(111)
        ax_legend.axis("off")
        legend = ax_legend.legend(
            handles,
            [h.get_label() for h in handles],
            fontsize=font_size,
            frameon=True,
            loc="center",
            ncol=cols,
            # In font units. The defaults (2.0 and 0.7) draw a block half the
            # height of the text beside it.
            handlelength=6.0,
            handleheight=1.3,
        )
        for text in legend.get_texts():
            text.set(**tex_kwargs(text.get_text()))
        # The canvas is cut to the legend rather than guessed at. A figure sized
        # by a rule of thumb is a floor the crop cannot go below -- the axes fills
        # it whether the legend does or not -- and one entry per row in a canvas
        # wide enough for four is all margin.
        fig_legend.canvas.draw()
        box = legend.get_window_extent().transformed(
            fig_legend.dpi_scale_trans.inverted())
        fig_legend.set_size_inches(box.width, box.height)
        path = save_figure(fig_legend, output_dir, name)
        plt.close(fig_legend)
        if path is not None:
            paths.append(path)
    return paths


def hyperparameter_to_label(keys) -> dict:
    """Give every hyperparameter the shortest name that still tells it apart, and
    return them as {key: label}.

    A hyperparameter is named by its last dotted segment, and by as many trailing
    segments as it takes when that is not unique -- only the keys that clash grow,
    and they grow until nothing clashes. For example, `a.b.lr` and `a.c.lr` become
    "b.lr" and "c.lr" while a lone `a.b.gamma` stays "gamma". Accepts dotted
    strings or (section, key) column tuples and keys the result on what it was
    given."""

    dotted = {k: (k if isinstance(k, str) else k[1]) for k in keys}
    depth = {k: 1 for k in keys}
    while True:
        labels = {k: ".".join(dotted[k].split(".")[-depth[k]:]) for k in keys}
        taken = list(labels.values())
        grown = False
        for k, label in labels.items():
            if taken.count(label) > 1 and depth[k] < len(dotted[k].split(".")):
                depth[k] += 1
                grown = True
        if not grown:
            return labels


# -----------------------------------------------------------------------------
# ----- Memory ----------------------------------------------------------------
# -----------------------------------------------------------------------------

def memory_fractions(step: float) -> list:
    """The fractions of the replay memory the visits are counted up to, one
    checkpoint per `step` and the whole memory last.

    Plain floats: a checkpoint keys the maps computed for it, prints as itself,
    and reaches a Vega-Lite spec through json.dumps, which has no encoder for the
    numpy scalars np.arange yields.

    Raises ValueError on a step outside (0, 1], for the caller to report against
    the option it read the step from: which flag that is belongs to the script,
    not here."""

    if not 0 < step <= 1:
        raise ValueError(f"must be in (0, 1], got {step}")
    fractions = [
        round(float(f), 10)
        for f in np.arange(step, 1.0 + 1e-9, step)
    ]
    if fractions[-1] < 1.0:
        fractions.append(1.0)
    return fractions


# -----------------------------------------------------------------------------
# ----- Curves ----------------------------------------------------------------
# -----------------------------------------------------------------------------

def smooth(arr, span):
    """Average `arr` over a window of `span` points either side and return it, the
    same length as it came in.

    The ends have no window to average over, so each of the first and last `span`
    points averages what there is -- a shrinking window rather than a padded one,
    which would pull the curve towards zero exactly where it starts and ends. A
    span of 0 leaves the array as it is, and one as wide as the array leaves every
    point at the mean of the whole of it.

    NaNs are left out of each window's mean, and a window holding only NaNs
    gives NaN."""

    arr = np.asarray(arr, dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.array([
            np.nanmean(arr[max(0, i - span):i + span + 1])
            for i in range(len(arr))
        ])


def area_over_span(values, x):
    """Integrate `values` over `x` with the trapezoid rule, divide by the span of
    `x` and return it: the average value over the span. With a single point it
    is that point's value."""

    values = np.asarray(values, dtype=float)
    x = np.asarray(x, dtype=float)
    if len(values) < 2:
        return float(values[0])
    return float(np.sum((values[1:] + values[:-1]) * np.diff(x)) / (2.0 * (x[-1] - x[0])))


def run_scores(decoded, kind, last_k=1):
    """Return one score per seed of a configuration, from its series_of output:
    the mean of the last `last_k` finite points of its curve (`final`), or its
    area over the recorded steps divided by their span (`auc`, see
    area_over_span). A seed with no finite point is left out."""

    series, x = decoded[0], decoded[1]
    scores = []
    for column in series.columns:
        run = series[column].to_numpy(dtype=float)
        kept = np.isfinite(run)
        finite = run[kept]
        if not finite.size:
            continue
        if kind == "auc":
            scores.append(area_over_span(finite, x[kept]))
        else:
            scores.append(float(finite[-last_k:].mean()))
    return scores


def missing_bounds(score_bounds, envs, stat):
    """Return the environments of `envs` with no normalization bounds for `stat`
    in `score_bounds` (see plot_labels), or with an empty one."""

    return [
        env for env in envs
        if (b := score_bounds.get((str(env), stat))) is None or b[1] == b[0]
    ]


def norm_bounds(score_bounds, envs, stat):
    """Return the normalization bounds of each environment of `envs` for `stat`
    in `score_bounds` (see plot_labels), as (low, high) arrays, or None when an
    environment has none or an empty one (see missing_bounds)."""

    if missing_bounds(score_bounds, envs, stat):
        return None
    bounds = [score_bounds[(str(env), stat)] for env in envs]
    return (
        np.array([b[0] for b in bounds], dtype=float),
        np.array([b[1] for b in bounds], dtype=float),
    )


# Sample std (ddof=1), as a confidence interval over a sample of seeds requires.
# A constant because every band in every script goes through ci_bounds, which
# keeps them all at one definition.
CI_DDOF = 1
# The normal quantile, which is the t quantile in the limit. `ci_bounds` takes it
# when a caller passes it as `z`; the default multiplier is the t quantile
# `_t_quantile` returns, which holds at its last tabulated entry.
CI_Z = 1.96

# Two-sided 95% Student-t quantiles by degrees of freedom (seeds - 1). A band
# around a mean of a HANDFUL of seeds is a t interval, not a normal one: the
# standard deviation is estimated from the same few runs as the mean, and the
# normal quantile ignores that. At five seeds the difference is 2.776 against
# 1.96, i.e. a band reported 40% too narrow.
#
# Tabulated rather than computed: the inverse of the t distribution needs an
# incomplete beta, which is more numerics than a plotting module should carry,
# and the table holds each quantile rounded to three decimals. Between the
# sparse entries at the end, and beyond the last of them, see _t_quantile.
_T_95 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
    6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
    11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
    16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
    21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060,
    26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042,
    40: 2.021, 60: 2.000, 80: 1.990, 100: 1.984, 120: 1.980,
}
_T_95_DF = sorted(_T_95)

# The table as np.interp wants it, built once: x ascending in 1/dof, y the
# quantile at each. 1/dof increases as dof decreases, so both are reversed.
# ci_bounds runs once per cell per statistic, and these are constants.
_T_95_X = (1.0 / np.array(_T_95_DF, dtype=float))[::-1]
_T_95_Y = np.array([_T_95[d] for d in _T_95_DF], dtype=float)[::-1]


def _t_quantile(dof):
    """The two-sided 95% Student-t quantile at `dof` degrees of freedom, as an
    array the same shape as `dof`.

    Interpolated in 1/dof between the tabulated entries, which is the variable
    the quantile is nearly linear in. Beyond the last of them it is held at that
    entry rather than dropped to CI_Z: the quantile approaches CI_Z from above,
    so one seed past the table would otherwise narrow the band by a step of a
    hundredth. A dof of 0 (one seed, so no spread to estimate) takes the first
    entry; the half-width there is 0 whatever it is multiplied by, since the
    standard deviation is NaN.

    Both ends clamp, which is what np.interp does with no `left`/`right`: below
    dof=1 the first entry, above the last the last one. `1/max(dof, 1)` already
    caps x at the table's top end, so only the low end is ever extrapolated."""

    return np.interp(
        1.0 / np.maximum(np.asarray(dof, dtype=float), 1.0), _T_95_X, _T_95_Y
    )


def ci_bounds(data, ddof=CI_DDOF, z=None):
    """Reduce seeds to a mean and a confidence band, returning (mean, half-width,
    n_alive) along axis 0 and ignoring NaN.

    `n_alive` is the number of seeds with a value at each x, and it is what the
    half-width divides by. Using the total seed count NARROWS the band exactly
    where the data thins out: a seed that died early leaves NaN in its tail, so
    the tail averages fewer seeds but was reported as if it had them all. Where
    one seed survives the std is undefined and the half-width is 0, so callers
    should show n_alive alongside the band.

    The multiplier is the two-sided 95% t quantile at `n_alive - 1` degrees of
    freedom, taken per x for the same reason the denominator is: the tail of a
    run that lost seeds is an interval over fewer of them. Pass `z` to fix one
    multiplier instead, e.g. CI_Z for the normal interval."""

    data = np.asarray(data, dtype=float)
    alive = np.sum(~np.isnan(data), axis=0)
    multiplier = _t_quantile(alive - 1) if z is None else z
    with warnings.catch_warnings(), np.errstate(invalid="ignore", divide="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = np.nanmean(data, axis=0)
        std = np.nanstd(data, axis=0, ddof=ddof)
        half = multiplier * std / np.sqrt(np.maximum(alive, 1))
    return mean, np.nan_to_num(half, nan=0.0, posinf=0.0), alive


def summarize(values):
    """Reduce the seeds of one configuration to (mean, half-width of its 95%
    interval), or None when no seed produced a number."""

    values = [v for v in values if np.isfinite(v)]
    if not values:
        return None
    mean, half, _ = ci_bounds(np.asarray(values, dtype=float).reshape(-1, 1))
    return float(mean[0]), float(half[0])


# Extra room between two adjacent bars from different colour groups, so a group of
# entries reads as one block, and the gap between two of the same group. The slot
# is widened with the bars so the group gap survives a wider bar.
GROUP_GAP_BAR = 0.18
BASE_BAR_GAP = 0.03


def bar_positions(drawn, bar_width):
    """Return the x of each bar in `drawn`, left to right.

    A wider gap goes wherever two neighbours belong to different colour groups, so
    that a group of entries reads as one block."""

    slot = bar_width + BASE_BAR_GAP
    xs = [0.0]
    for prev, cur in zip(drawn, drawn[1:]):
        gap = slot + (GROUP_GAP_BAR if cur["group"] != prev["group"] else 0.0)
        xs.append(xs[-1] + gap)
    return xs


def draw_bars(
    ax,
    items,
    ylabel,
    bar_width,
    font_size=12,
    invert_y=False,
    annotate=False,
):
    """Draw one bar per (entry, summary) of `items`, in that order.

    A summary of None keeps its slot empty, so the same configuration is in the
    same place in every subplot.

    `invert_y` turns the axis over, and the bars keep their lengths: a bar's
    length is its value when every interval is non-negative, and on an inverted
    axis the shorter bar is still the smaller value."""

    xs = bar_positions([entry for entry, _ in items], bar_width)
    # Bars stand on 0, or below the lowest interval when one reaches below 0,
    # so a negative value stands beside its neighbours.
    lows = [m - e for _, v in items if v is not None for m, e in [v] if np.isfinite(m)]
    floor = min(0.0, min(lows) - 0.1 * abs(min(lows))) if lows else 0.0

    means, tops = [], []
    for x, (entry, value) in zip(xs, items):
        if value is None:
            continue
        mean, err = value
        ax.bar(
            x,
            mean - floor,
            bottom=floor,
            width=bar_width,
            # A zero interval draws no error bar.
            yerr=err if err else None,
            color=entry["color"],
            hatch=entry["hatch"],
            edgecolor="black",
            linewidth=0.6,
            capsize=2,
            error_kw={"linewidth": 0.8, "ecolor": "black"},
        )
        means.append(mean)
        if annotate and np.isfinite(mean):
            tops.append((x, mean + (err if np.isfinite(err) else 0.0), mean))

    if xs:
        slot = bar_width + BASE_BAR_GAP
        ax.set_xlim(xs[0] - slot / 2, xs[-1] + slot / 2)
    ax.set_xticks([])
    ax.tick_params(axis="y", labelsize=font_size - 2, pad=1)
    ax.set_ylabel(ylabel, fontsize=font_size, **tex_kwargs(ylabel))
    if means:
        ax.set_ylim(bottom=floor)
    if annotate and tops:
        # Headroom above the tallest bar, or its label is clipped by the frame.
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + 0.08 * (hi - lo))
        offset = 0.01 * (ax.get_ylim()[1] - ax.get_ylim()[0])
        prec = detect_precision([m for _, _, m in tops], min_prec=2, max_prec=6)
        for x, top, mean in tops:
            ax.text(
                x,
                top + offset,
                f"{mean:.{prec}f}",
                ha="center",
                va="bottom",
                fontsize=font_size - 4,
                clip_on=False,
            )
    if invert_y:
        ax.invert_yaxis()


def error_shade_plot(ax, data, x, smoothing_window=0, **kwargs):
    """Plot the mean across seeds with a shaded 95% confidence interval against
    `x`, the training step of each point. Takes standard pyplot.plot arguments
    (color, linestyle, linewidth, label, ...).

    With `smoothing_window > 0`, the half-width is smoothed like the mean, as a
    display choice; the smoothed band is not the confidence interval of the
    smoothed mean."""

    y, error, _alive = ci_bounds(data)
    x = np.asarray(x, dtype=float)
    if smoothing_window > 0:
        y = smooth(y, smoothing_window)
        error = smooth(error, smoothing_window)

    (line,) = ax.plot(x, y, **kwargs)
    ax.fill_between(
        x,
        y - error,
        y + error,
        alpha=0.2,
        linewidth=0.0,
        color=line.get_color(),
    )
    return (line,)


def draw_curve_subplot(ax, items, smoothing_window, font_size, ylim=None):
    """Draw on `ax` the mean over seeds and the confidence band of every curve
    of `items` with error_shade_plot, smoothed over `smoothing_window`. `items`
    is a list of (entry, curve) pairs, `entry` a plot entry giving the color
    and the linestyle and `curve` the series_of output of the runs it selects.

    The x axis spans the steps the statistic is recorded over, from the first
    recorded point of any curve to the training length, with three ticks and
    tick labels in thousands. The y axis takes `ylim` when it is given, and
    three ticks. Tick labels are drawn at `font_size` - 2."""

    x_lo, x_hi = np.inf, 0.0
    for entry, (series, x, steps, _) in items:
        error_shade_plot(
            ax,
            series.to_numpy().T,
            x=x,
            smoothing_window=smoothing_window,
            color=entry["color"],
            linestyle=entry["linestyle"],
            linewidth=2.0,
        )
        x_lo = min(x_lo, float(x[0]))
        x_hi = max(x_hi, steps)

    ax.tick_params(axis="x", labelsize=font_size - 2, pad=-2)
    ax.tick_params(axis="y", labelsize=font_size - 2, pad=1)
    ax.ticklabel_format(style="sci", axis="x", scilimits=(3, 3))
    ax.xaxis.offsetText.set_visible(False)
    if x_hi > x_lo:
        ax.set_xlim(x_lo, x_hi)
        ax.set_xticks([x_lo, (x_lo + x_hi) / 2, x_hi])
    if ylim:
        ax.set_ylim(*ylim)
    set_3_ticks(ax, which="y")


# -----------------------------------------------------------------------------
# ----- Grid ------------------------------------------------------------------
# -----------------------------------------------------------------------------
#
# A figure is a stack of blocks; a block is a grid of cells; a cell holds the runs
# that share one combination of the hyperparameters its block puts on rows and
# columns. What goes in a cell is the caller's business -- curves in
# interactive_curves.py, one heatmap in interactive_heatmaps.py -- and so is the
# policy that decides which hyperparameters become axes, since a curve can carry
# a hyperparameter that a heatmap cannot. What is here is the vocabulary both
# need: the block, the values an axis takes, the mask that finds a cell's rows,
# and the text that names it.
#
# Values are compared through `value_str` throughout, so 64 and 64.0 are one
# value and a list-valued hyperparameter can be compared at all. `series_of`
# closes the section: it is the step from the rows a cell holds to the curves
# they decode into, which every caller needs before it can draw anything.


@dataclass
class Block:
    """One stack of subplots: one sweep entry's runs.

    `col_params` and `row_params` are the hyperparameter columns the grid is laid
    out by, `col_combos` and `row_combos` the values each takes, in the order they
    are drawn. `index` names the block for a caller that builds one figure per
    environment and lays them over each other afterwards: a sweep entry with no
    runs in one environment leaves no block there, so a block's position in the
    list is not the same thing in two figures and cannot be what they are matched
    by."""

    label: str
    df: pd.DataFrame
    col_params: list
    row_params: list
    col_combos: list
    row_combos: list
    index: int = 0


def make_block(label, frame, cols, rows, index=0):
    """Return the Block with column levels `cols` and row levels `rows`.

    `cols` and `rows` are each [(hyperparameter column, its values)], nested in
    their order, outermost first."""

    return Block(
        label=label,
        df=frame,
        col_params=[c for c, _ in cols],
        row_params=[c for c, _ in rows],
        col_combos=list(itertools.product(*[v for _, v in cols])),
        row_combos=list(itertools.product(*[v for _, v in rows])),
        index=index,
    )


def iter_cells(block):
    """Walk the grid, yielding (row index, row values, column index, column
    values, rows) for every cell -- including the cells no run landed in, which
    are what a declared configuration that never ran looks like.

    One mask per row and one per column, intersected per cell: a column's mask is
    the same under every row, and building it again for each of them would cost a
    pass over the frame -- a whole column scan where the value is null, see
    null_mask -- for a result already in hand. Every row and column parameter is
    rendered by value_str once per block (see value_strs), and each mask compares
    against those strings."""

    strs = value_strs(block.df, [*block.row_params, *block.col_params])
    col_masks = [
        mask_of(block.df, block.col_params, col_vals, strs)
        for col_vals in block.col_combos
    ]
    for r, row_vals in enumerate(block.row_combos):
        row_mask = mask_of(block.df, block.row_params, row_vals, strs)
        for c, col_vals in enumerate(block.col_combos):
            cell = block.df[row_mask & col_masks[c]]
            yield r, row_vals, c, col_vals, cell


def value_strs(frame, params):
    """Return the columns of `frame` named in `params` as value_str renders them,
    as {column: Series}, for mask_of to compare against. A parameter the frame
    has no column for is left out."""

    return {p: frame[p].map(value_str) for p in params if p in frame.columns}


def mask_of(frame, params, values, strs=None):
    """Return the mask of the rows whose `params` hold `values`.

    A column the data never recorded holds null for every row, so it matches a
    declared null and nothing else -- which is what makes a declared value with no
    runs an empty cell instead of a crash. A null goes through `null_mask`, so a
    value and a cell of the grid read a null the same way, subtree and all.

    `strs` holds columns of `frame` already rendered by value_strs; a column it
    does not hold is rendered here, once per call."""

    strs = strs or {}
    mask = pd.Series(True, index=frame.index)
    for p, v in zip(params, values):
        if is_null(v):
            mask &= null_mask(frame, p)
        elif p in frame.columns:
            column = strs[p] if p in strs else frame[p].map(value_str)
            mask &= column == value_str(v)
        else:
            mask &= pd.Series(False, index=frame.index)
    return mask


def values_of(frame, col, declared=None):
    """Return the values an axis takes.

    With a sweep the axis is what the sweep DECLARES, in the order it declares
    them: a declared value no run produced keeps its row or column and draws an
    empty cell. A hole is a result -- it says that configuration has no data, and
    dropping it silently renumbers the grid instead. Values found in the data but
    not declared are appended after. Without a sweep the axis is whatever the data
    holds, sorted. Nulls are config values either way, not missing data."""

    seen = {}
    if col in frame.columns:
        for v in frame[col]:
            seen.setdefault(value_str(v), v)
    values = list(seen.values())
    # Numeric order where every value is a scalar, textual order otherwise. A
    # list-valued hyperparameter must not reach float(): a one-element array
    # converts (deprecated, and it would order lists by their first element),
    # a longer one raises.
    scalar = not any(isinstance(v, (list, tuple, np.ndarray)) for v in values)

    def numeric(v):
        """Sort key placing the nulls after the numbers.

        A null never reaches float(): NaN compares false against every value, so
        a list holding one comes back in no order at all rather than in a wrong
        one, and the string spellings of a null convert or raise by spelling."""

        return (1, 0.0) if is_null(v) else (0, float(v))

    try:
        present = (
            sorted(values, key=numeric) if scalar
            else sorted(values, key=value_str)
        )
    except (TypeError, ValueError):
        present = sorted(values, key=value_str)
    if not declared:
        return present
    rest = {value_str(v): v for v in present}
    for d in declared:
        rest.pop(value_str(d), None)
    return list(declared) + list(rest.values())


def label_of(labels, params, values):
    """Return one point on the grid as text, for example
    `learning_rate=0.001, optimizer=adam`.

    `labels` names the hyperparameters (see plot.hyperparameter_to_label),
    `params` are their columns and `values` the ones a cell or a curve holds for
    them, paired in order. Empty for a block with no axis of that kind, which the
    caller may need to turn into something non-empty."""

    return ", ".join(f"{labels[p[1]]}={value_str(v)}" for p, v in zip(params, values))


def vega_field_name(labels, key):
    """Give a hyperparameter a name a Vega-Lite expression can read it under, and
    return it.

    That is its label with the dots taken out: in a Vega-Lite field string a dot
    is a nested-object accessor, and the same name is interpolated into both
    `datum.<field>` and a `p_<field>` param, where a dot would be a syntax error.
    `labels` is the map hyperparameter_to_label built."""

    return labels[key].replace(".", "_")


# The columns a cell is decoded from: where a run's seed is recorded (SEED, from
# src.utils.id), how many steps it trained for, and the training step each of
# its points was recorded at.
STEPS = ("hyperparameter", "experiment.training_steps")
STEPS_STAT = ("statistic", "steps")

# The columns every script that reads a run needs by name. `environment` and
# `algorithm` hold the label assign_configs wrote rather than anything a run
# recorded; `environment.id` is what a run records when there are no YAMLs to
# match it against. `time` is one number per run rather than a curve, which is
# why a caller reads it off the column instead of going through series_of.
ENV = ("hyperparameter", "environment")
ENV_ID = ("hyperparameter", "environment.id")
ALGO = ("hyperparameter", "algorithm")
TIME = ("statistic", "time")


def assign_groups(
    df,
    env_configs,
    algo_configs,
    ignored,
    env_id_fallback=True,
    algo_optional=True,
    algo_decides_usable=True,
    cache=None,
):
    """Put the environment and algorithm each run was launched from on `df` under
    `ignored`, and return (environment, algorithm, environment stems, usable rows).

    A key a launch set for every run alike says nothing about which configuration
    a run is, and the YAML describes one none of them were run at, so `ignored`
    exempts it. Everything else must match exactly; a run matching no YAML of a
    group is "unknown" there.

    `ignored` decides the whole assignment, so one set of exemptions produces one
    answer and a caller holding several must ask once per set: exempting a key
    changes which YAML a run matches. Pass a dict as `cache` to keep the answers
    by `ignored`, since asking again with the same set compares the frame against
    every YAML a second time to reach the same result.

    Two flags decide what a group with no YAMLs at all means, which is a question
    only the caller can answer -- whether a group it was given nothing for is a
    group it does not care about, or one it cannot proceed without.

    `env_id_fallback` lets the id a run recorded stand in for an environment
    label, since it still tells two environments apart. False labels every run
    "unknown", so none of them is usable.

    `algo_optional` drops the algorithm from the question: the returned algorithm
    is None, `df[ALGO]` is left alone, and the usable rows are decided by the
    environment alone. False labels every run "unknown" there instead, so again
    none is usable.

    The usable rows are the runs placed in a config of every group that had YAMLs,
    as a boolean mask. Returned rather than left on the frame because which rows
    those are depends on `ignored`, so it belongs with the exemptions it came
    from: a mask built under one set says nothing about a comparison made under
    another. A run outside it is not drawn -- its recorded keys would still let an
    entry select it, and it would then be drawn as a configuration it is not.

    `algo_decides_usable` False keeps the algorithm label -- it is still assigned
    and still put on the frame -- but stops it deciding the usable rows, which are
    then the runs placed in an environment alone. For a caller selecting runs by a
    whole composed configuration rather than by a filter over recorded keys: the
    comparison it makes already holds every key an algorithm YAML declares, and
    holds it at the value the configuration composes to. A YAML declaring a
    default a sweep overrode agrees with no run it launched, which makes every one
    of them "unknown" and drawable by nothing -- a configuration cannot be both
    the one an entry composes and no configuration at all."""

    # The flags that decide what goes into the cache are part of its key.
    # `algo_decides_usable` is applied below, to whatever comes back, so it stays
    # out of it.
    key = (ignored, bool(env_id_fallback), bool(algo_optional))
    if cache is None or key not in cache:
        if env_configs:
            env = assign_configs(df, env_configs, ignored)
        elif env_id_fallback and ENV_ID in df.columns:
            env = df[ENV_ID].map(value_str)
        else:
            env = pd.Series("unknown", index=df.index)
        if algo_configs:
            algo = assign_configs(
                df,
                algo_configs,
                ignored,
                overridden_by=(env, env_configs),
            )
        elif algo_optional:
            algo = None
        else:
            algo = pd.Series("unknown", index=df.index)
        if cache is None:
            cache = {}
        cache[key] = (env, algo)

    env, algo = cache[key]
    df[ENV] = env
    matched = env != "unknown"
    if algo is not None:
        df[ALGO] = algo
        if algo_decides_usable:
            matched &= algo != "unknown"
    env_stem = env.map(lambda v: split_config_label(str(v))[0])
    return env, algo, env_stem, matched


def rows_cols(spec, n):
    """Turn a config's `[rows, cols]` into a real arrangement for `n` items, where
    -1 means "as many as it takes". Defaults to one row.

    Resolution only: whether the arrangement has room for the items is the
    caller's question, since only some of them fill cells by index. See
    fitted_rows_cols."""

    rows, cols = (spec or [1, -1])[:2]
    if rows == -1 and cols == -1:
        rows, cols = 1, n
    elif rows == -1:
        rows = -(-n // cols)
    elif cols == -1:
        cols = -(-n // rows)
    return int(rows), int(cols)


def fitted_rows_cols(config_name, key, n, spec):
    """`rows_cols`, refusing an arrangement with fewer cells than items.

    For the grids whose cells are filled by index: the surplus items have nowhere
    to go, and the figure would fail partway through with an index error naming
    neither the config nor the key.

    `config_name` names the config in the message. `key` names the option and
    `spec` is its value, passed separately because a key nested under a block is
    not one a config declares at the top level, so no single lookup would reach
    every one of them.

    A legend takes plain `rows_cols` instead: matplotlib's `ncol` wraps the
    surplus handles into further rows by itself, so there is no cell to overflow
    and an arrangement too small for the entries is not an error."""

    rows, cols = rows_cols(spec, n)
    if rows * cols < n:
        raise SystemExit(
            f"{config_name} asks for {key}: [{rows}, {cols}], which is "
            f"{rows * cols} cell(s) for {n} item(s). Give it enough cells, or "
            f"-1 for a dimension to be filled in."
        )
    return rows, cols


def series_of(frame, stat):
    """Decode the runs of one cell into a curve per seed and return
    (values, x, training steps, seed ids), or None when there is nothing
    plottable.

    `values` is a DataFrame with one column per seed and one row per recorded
    point, `x` the recorded training step of each point (the "steps" statistic
    of the longest run, from the first step any seed recorded the statistic at),
    and `seed ids` names the columns in order. A statistic
    is stored as a JSON array per run, so this is the step between what a cell
    holds and what can be drawn from it: whatever goes in a cell -- a mean and
    its band, one seed's line, an area -- is computed from these columns.

    Returns None rather than raising when the statistic is not a curve at all: a
    device name, a git hash, a job id and a single number are all recorded the
    same way. Seeds are deduplicated first, since a (configuration, seed)
    recorded twice would add a column that is not independent and narrow the
    confidence band for it; a seed whose curve holds no finite value is dropped
    for the same reason it cannot be drawn."""

    stat_col = ("statistic", stat)
    if any(c not in frame.columns for c in (stat_col, STEPS_STAT, STEPS)):
        return None
    # Read before the deduplication below, which reorders the frame: this says
    # what the cell was run at, and taking it from whichever row ends up first
    # afterwards would report another run's training length.
    recorded_steps = frame[STEPS].dropna()
    # The columns read below. The deduplication copies only these.
    used = [stat_col, STEPS_STAT] + ([SEED] if SEED in frame.columns else [])
    if SEED in frame.columns:
        # Only among the rows that record one: duplicated counts two NaNs as the
        # same value, so runs recording no seed would collapse into one -- which
        # is a run dropped from the band rather than a duplicate removed from it.
        # A recorded seed never equals a NaN one, so the rows recording no seed
        # leave the flags of the others unchanged.
        # A cell can hold several configurations that ran the same seeds, so a
        # run is a (config ID, seed) pair.
        run_key = [CONFIG_ID, SEED] if CONFIG_ID in frame.columns else [SEED]
        seeded = frame[SEED].notna().to_numpy()
        duplicate = frame[run_key].duplicated().to_numpy()
        # The first row of each seeded run, then every row recording no seed.
        order = np.concatenate([
            np.flatnonzero(seeded & ~duplicate),
            np.flatnonzero(~seeded),
        ])
        frame = frame[used].iloc[order]
    else:
        frame = frame[used]
    valid = frame[stat_col].notna() & frame[STEPS_STAT].notna()
    raw = frame.loc[valid, stat_col]
    raw_x = frame.loc[valid, STEPS_STAT]
    seeds = (
        frame.loc[valid, SEED].to_list()
        if SEED in frame.columns
        else [None] * len(raw)
    )
    # Not every statistic is a curve: a device name, a git hash, a job id or a
    # single number is recorded the same way and is not plottable.
    try:
        arrays = [np.asarray(decode_stat(a), dtype=float) for a in raw]
        x_arrays = [np.asarray(decode_stat(a), dtype=float) for a in raw_x]
    except (ValueError, TypeError):
        return None
    if any(a.ndim != 1 for a in arrays):
        return None
    keep = [bool(np.any(np.isfinite(a))) for a in arrays]
    arrays = [a for a, k in zip(arrays, keep) if k]
    x_arrays = [a for a, k in zip(x_arrays, keep) if k]
    seeds = [s for s, k in zip(seeds, keep) if k]
    if not arrays:
        return None
    # The x axis is the recorded steps of the longest run; a shorter run is drawn
    # against its prefix, which is where its points belong when it stopped early.
    # A run whose recorded steps are not that prefix is drawn at the wrong x. The
    # message names no cell, so it is said once per process.
    x = x_arrays[int(np.argmax([len(a) for a in arrays]))]
    if any(len(a) > len(x) or not np.array_equal(a, x[:len(a)]) for a in x_arrays):
        warn_once(
            "WARNING: the runs of one cell disagree on the recorded steps of "
            "their points; the steps of the longest run are the ones every seed "
            "of it is drawn against."
        )
    # A training_steps column that is present but null for every row of the
    # cell is a cell whose training length is unknown. Returning None puts it
    # where every other undecodable cell goes, rather than raising out of the
    # middle of a figure.
    if recorded_steps.empty:
        return None
    steps = float(recorded_steps.iloc[0])
    # Runs of one cell that trained for different lengths. The first is taken as
    # the cell's training length, which callers use as the extent of the x axis.
    # Said once per disagreement, not once per cell: series_of runs for every
    # cell and every statistic, and a sweep where this happens at all has it in
    # all of them.
    if recorded_steps.nunique() > 1:
        warn_once(
            f"WARNING: the runs of one cell disagree on {recorded_steps.name[1]} "
            f"({sorted(set(recorded_steps))}); {steps:g} is taken as the cell's "
            f"training length."
        )
    # One step per row of the values: a column recorded shorter than its run's
    # steps leaves the steps past its end without a value.
    values = np.full((max(len(a) for a in arrays), len(arrays)), np.nan)
    for j, a in enumerate(arrays):
        values[:len(a), j] = a
    x = x[:len(values)]
    # A statistic first recorded after the run's first logged step is NaN in
    # every seed before it. Those steps are dropped, so `x` starts at the first
    # step any seed recorded the statistic at.
    first = int(np.argmax(~np.isnan(values).all(axis=1)))
    return pd.DataFrame(values[first:]), x[first:], steps, seeds


# -----------------------------------------------------------------------------
# ----- Sweep layout ----------------------------------------------------------
# -----------------------------------------------------------------------------
#
# What the two interactive pages share: a sweep file decides the grid, and both
# read it the same way. One block per config_sweep entry, subplots inside a block
# for the keys that entry declares, and the keys global_sweep declares spent on
# whatever the page draws several of in one cell -- a curve per combination in
# interactive_curves.py, a dropdown in interactive_heatmaps.py, which draws one
# map per cell and has nothing to overlay.


def swept_keys(global_sweep: dict, sweep: list) -> frozenset:
    """The keys a sweep overrides, as the `ignore` set assign_configs takes.

    A key the sweep overrides carries a stale value in every config YAML, so it
    cannot say which file a run came from. Bare group names are left out: they
    select a file rather than override anything in it, which is what the dot
    tests for."""

    declared = {**global_sweep, **{k: v for entry in sweep for k, v in entry.items()}}
    return frozenset(k for k in declared if "." in k)


class NothingToDraw(Exception):
    """Raised when the runs of a sweep leave nothing to draw. The message says
    why."""


class SweepLayout:
    """The grid one sweep file lays out, over the runs the sweep composes.

    Of the runs in `df`, the layout keeps those whose whole configuration some
    entry of the sweep composes (see composed_sweep_mask), as `self.df`, and it
    prints how many it leaves out, with `verb` saying what is not done with them
    -- "plotted", "drawn". It raises NothingToDraw when it keeps no run.

    An entry declares part of a configuration; the rest comes from the config
    files it selects and from configs/default.yaml under them, so a run launched
    before any of those changed no longer belongs to the sweep even where every
    key the entry declares still agrees.

    `curves` says what a cell holds. With it, the keys `global_sweep` declares
    become the curve axes -- a line per combination, drawn over each other in one
    cell -- and are returned beside the blocks. Without it a cell holds one thing
    and there is nothing to overlay, so they become no axis at all and the caller
    spends them on a dropdown instead.

    `self.labels` names the hyperparameters of the page (see sweep_labels), for
    the titles and for the caller."""

    def __init__(self, df, sweep, global_sweep, curves, verb, vprint=None):
        self.sweep = sweep
        self.global_sweep = global_sweep
        self.labels = sweep_labels(df, global_sweep, sweep)
        self.curves = curves
        self.vprint = vprint or (lambda *a: None)

        # One mask per entry, of the rows whose whole configuration the entry
        # composes (see composed_sweep_mask). The configurations of a sweep are
        # those of its entries, so the sweep composes the rows of the union. A
        # tqdm bar counts the entries. The columns are rendered by value_str once
        # and shared by every entry.
        as_str = hyperparameter_strings(df, LABEL_KEYS)
        masks = []
        composed = pd.Series(False, index=df.index)
        for entry in tqdm(sweep, desc="Matching sweep entries", unit="entry"):
            mask, message = composed_sweep_mask(
                df,
                [entry],
                global_sweep,
                as_str=as_str,
            )
            masks.append(mask)
            composed |= mask
        if masks:
            self.vprint(f"\n{message}")
        outside = int((~composed).sum())
        if outside:
            print(
                f"{outside} run(s) do not match any configuration the sweep composes "
                f"and are not {verb}."
            )
        self.df = df[composed]
        if self.df.empty:
            raise NothingToDraw(
                "No run in the data matches a configuration the sweep composes."
            )
        # The comparison is made row by row, so the mask of an environment's rows
        # is this mask indexed by them.
        self._entry_masks = [mask[composed] for mask in masks]

        # The environment separates figures and the seed is the confidence band,
        # so neither can be a row, a column or a curve within one figure.
        self._hp_cols = [
            c for c in self.df.columns
            if c[0] == "hyperparameter" and c[1] not in (SEED[1], ENV[1])
        ]

        # The curve axes are read from every run, not from one environment's:
        # `values_of` appends values it finds in the data after the declared ones,
        # so an environment that ran an extra value would number its curves
        # differently from its neighbours -- and a curve's index is what its
        # colour, its bar's position and the average-AUC tab all match on across
        # environments.
        self.curve_axes = []
        if curves:
            for key, declared in global_sweep.items():
                col = ("hyperparameter", key)
                if len(declared) > 1 and col in self._hp_cols:
                    self.curve_axes.append((col, values_of(self.df, col, declared)))

        # A key that splits the grid of any entry is a column in every block or a
        # row in every block. The keys alternate between the two in the order the
        # sweep file first declares them, columns first. An entry whose two or
        # more axes all have one role alternates its own axes instead (see the end
        # of the loop in `blocks`).
        keys = []
        for entry in sweep:
            for key, declared in entry.items():
                if (
                    key not in global_sweep
                    and len(declared) > 1
                    and ("hyperparameter", key) in self._hp_cols
                    and key not in keys
                ):
                    keys.append(key)
        self._axis_roles = {
            key: "col" if j % 2 == 0 else "row" for j, key in enumerate(keys)
        }

    def entry_rows(self, i):
        """Return the rows whose whole configuration sweep entry `i` composes
        (see composed_sweep_mask), across every environment, not only the one
        being laid out.

        The values an axis takes are read from here, so the same axis has the
        same rows and columns in every grid. They are read from this entry's rows
        only, though: a value another entry declares belongs to another block,
        and would show up as a row or column that can never be filled."""

        return self.df[self._entry_masks[i]]

    def blocks(self, df_env):
        """Lay one environment's runs out and return (blocks, curve axes).

        A block is a stack of subplots and its axes are what the grid is split
        by; the curve axes are what a subplot draws a line per, and they are the
        same for every block, so a combination keeps its colour throughout the
        figure. They are empty under `curves=False`.

        An axis is what the sweep DECLARES, not what the data happens to hold: a
        declared value with no runs still gets its row, column or curve.

        The keys with more than one value in any entry, outside `global_sweep`,
        are taken in the order the sweep file first declares them and alternate
        between columns and rows, columns first. Each key keeps that role in
        every block, nested in the order its entry declares it. An entry with two
        or more such keys that all have the same role alternates its own keys
        between columns and rows instead, columns first, in the order it
        declares them.

        A block holds the runs whose whole configuration its entry composes (see
        composed_sweep_mask), so a run agreeing with an entry on the keys the
        entry declares, but set apart by a key another entry declares, stays out
        of it. A configuration two entries both compose is in both blocks.

        `df_env` is a slice of the rows of `self.df`, since each block's rows are
        read from its entry's mask (see __init__) by their index."""

        hp_cols = self._hp_cols
        blocks = []
        for i, entry in enumerate(self.sweep):
            sub = df_env[self._entry_masks[i].loc[df_env.index]]
            if sub.empty:
                self.vprint(f"sweep entry {i + 1} matched no rows, skipping.")
                continue

            axes = []
            for key, declared in entry.items():
                col = ("hyperparameter", key)
                # Not a key global_sweep also declares, even where this entry
                # redeclares it: with curves those are drawn over each other in
                # one cell, and without them they have a dropdown of their own --
                # and a key that is both an axis and a dropdown blanks every row
                # of its own axis but the one the dropdown is on.
                if (
                    key not in self.global_sweep
                    and len(declared) > 1
                    and col in hp_cols
                ):
                    axes.append((
                        col,
                        values_of(self.entry_rows(i), col, declared),
                    ))
            # The sweep file decides the layout. A hyperparameter it does not
            # declare never becomes an axis, however much it varies in the rows
            # the entry selects: an entry loose enough to admit runs from other
            # sweeps would otherwise produce a grid of every other key in the
            # parquet file.
            taken = (
                [c for c, _ in axes]
                + [("hyperparameter", k) for k in self.global_sweep]
            )
            # Keys that vary only together with a declared key put one run in
            # each cell, so only variation within one combination of the
            # declared keys is reported. Each column is rendered by value_str
            # once, and its distinct values are counted per combination, so 64
            # and 64.0 count once and list values are hashable.
            by = [sub[c].map(value_str) for c in taken if c in sub.columns]
            rest = [c for c in hp_cols if c not in taken]
            merged = []
            if rest:
                strs = pd.DataFrame(
                    {c: sub[c].map(value_str) for c in rest},
                    index=sub.index,
                )
                counts = (
                    strs.groupby(by).nunique() if by
                    else strs.nunique().to_frame().T
                )
                merged = [c[1] for c in rest if (counts[c] > 1).any()]
            if merged:
                becomes = (
                    "those runs are averaged into one curve" if self.curves
                    else "only one run per cell is drawn"
                )
                print(
                    f"WARNING: sweep entry {i + 1} does not declare {merged}, "
                    f"which vary in the rows it selects: {becomes}. "
                    f"Use --include/--exclude to pick a value."
                )

            # An entry that pins nothing gets no title. Blocks are identified by
            # their index, not by this.
            pinned = ", ".join(
                f"{self.labels[k]}={value_str(v[0])}"
                for k, v in entry.items() if len(v) == 1
            )
            # `i`, not the block's position in the list: an entry that matched no
            # run here leaves no block, and a caller laying the environments over
            # each other matches them by this number. A position would put one
            # entry's cells under another entry's label.
            cols = [a for a in axes if self._axis_roles[a[0][1]] == "col"]
            rows = [a for a in axes if self._axis_roles[a[0][1]] == "row"]
            if len(axes) >= 2 and not (cols and rows):
                cols, rows = axes[0::2], axes[1::2]
            blocks.append(make_block(pinned, sub, cols, rows, index=i))

        return blocks, self.curve_axes


def declared_environments(sweep: list, global_sweep: dict):
    """The environments a sweep declares, as a set of stems, or None when it
    declares none.

    None is "declared nothing", which is not the same as an empty set: an entry
    that names no environment of its own and finds none in `global_sweep`
    constrains none of them, so there is nothing to filter by and the data
    decides. A caller has to be able to tell the two apart."""

    per_entry = [
        entry.get("environment", global_sweep.get("environment")) for entry in sweep
    ]
    if any(values is None for values in per_entry):
        return None
    return {value_str(v) for values in per_entry for v in values}


def keep_declared_environments(df, declared_envs, verb: str):
    """Drop the runs whose environment the sweep does not declare, and return the
    frame. `declared_envs` of None leaves it alone. Raise NothingToDraw when no
    run is left.

    The parquet file holds whatever ran in the folder, and a sweep that names
    two environments is a figure about those two. Matched on the stem, as the
    sweep names an environment by its config file while an overridden run is
    labeled `<stem> (key=value)`.

    `verb` is what the caller does with a run -- "plotted", "drawn" -- for the
    messages."""

    if declared_envs is None or df.empty:
        return df
    stems = df[ENV].map(lambda e: split_config_label(str(e))[0])
    keep_env = stems.isin(declared_envs)
    dropped = sorted({str(e) for e in df.loc[~keep_env, ENV].unique()}, key=str)
    if dropped:
        print(
            f"{len(dropped)} environment(s) in the data are not declared by the "
            f"sweep and are not {verb}: {dropped}"
        )
    df = df[keep_env]
    if df.empty:
        raise NothingToDraw(
            f"No run in the data belongs to an environment the sweep declares: "
            f"{sorted(declared_envs)}."
        )
    return df


def select_runs(
    df,
    global_sweep,
    sweep,
    env_configs,
    algo_configs,
    include,
    exclude,
    verb: str,
    vprint=lambda *a: None,
):
    """Return the runs of `df` that the sweep (`global_sweep`, `sweep`) can lay
    out: those that the KEY=VALUE pairs of `include` and `exclude` keep (see
    apply_filters), in an environment the sweep declares. Raise NothingToDraw
    when no run is left, and ValueError on a malformed pair or a key the frame
    does not have.

    The environment and the algorithm each run was launched from are put on a
    copy of `df` first (see assign_groups), from `env_configs` and
    `algo_configs`, the config groups that --environments and --algorithms
    load. Which YAML a run matches depends on the keys the sweep overrides, and
    the pairs can name either label. `verb` is what the caller does with a run
    -- "plotted", "drawn" -- for the messages."""

    df = df.copy(deep=False)
    assign_groups(df, env_configs, algo_configs, swept_keys(global_sweep, sweep))
    for pairs, flag, keep in (
        (include, "--include", True),
        (exclude, "--exclude", False),
    ):
        df, messages = apply_filters(df, pairs, flag, keep)
        for message in messages:
            vprint(message)
    if df.empty:
        raise NothingToDraw("No run is left after --include and --exclude.")

    declared_envs = declared_environments(sweep, global_sweep)
    if declared_envs is None:
        vprint(
            "\nAt least one sweep entry declares no environment, so every "
            f"environment in the data is {verb}."
        )
    return keep_declared_environments(df, declared_envs, verb)


def sweep_labels(df, global_sweep, sweep) -> dict:
    """Return the labels of the hyperparameters of a page (see
    hyperparameter_to_label), decided over the hyperparameter columns of `df`
    and every key the sweep (`global_sweep`, `sweep`) declares, which need not
    be a column.

    A label is the last dotted segment of its key where that is unique and
    longer where it is not, so every key that is ever labeled is in the set."""

    return hyperparameter_to_label(
        sorted(
            {c[1] for c in df.columns if c[0] == "hyperparameter"}
            | set(global_sweep)
            | {k for entry in sweep for k in entry}
        )
    )


def log_blocks(blocks, vprint):
    """Print through `vprint` the cells, columns and rows of every block of
    `blocks`."""

    for block in blocks:
        vprint(
            f"Block {block.label or block.index + 1}: "
            f"{len(block.row_combos)}x{len(block.col_combos)} cell(s), "
            f"columns {[c[1] for c in block.col_params]}, "
            f"rows {[c[1] for c in block.row_params]}"
        )


def load_sweeps(paths) -> dict:
    """Load every sweep file of `paths` (see load_sweep) and return
    {name: (global_sweep, sweep)}, the name being the file name without its
    extension. Raise ValueError when two paths have the same name, since a page
    is named after its sweep."""

    names = [os.path.splitext(os.path.basename(p))[0] for p in paths]
    repeated = sorted({n for n in names if names.count(n) > 1})
    if repeated:
        raise ValueError(f"more than one sweep file is named {repeated}")
    return {name: load_sweep(path) for name, path in zip(names, paths)}


def page_target(folder, sweep_name: str, kind: str) -> tuple[str, str]:
    """Return (title, path) of the `kind` page of a sweep, creating its
    directory. The title names the data directory `folder`, the sweep and
    `kind`, and the path is <folder>/plots/<sweep_name>_<kind>.html, under the
    root every plotting script writes to."""

    out_dir = os.path.join(folder, "plots")
    os.makedirs(out_dir, exist_ok=True)
    folder_name = os.path.basename(os.path.normpath(folder))
    return (
        f"{folder_name} ({sweep_name}) - {kind}",
        os.path.join(out_dir, f"{sweep_name}_{kind}.html"),
    )


def for_each_sweep(sweeps: dict, step, stage: str) -> tuple[dict, list]:
    """Call `step(name, global_sweep, sweep)` for every sweep of `sweeps`,
    {name: (global_sweep, sweep)}, each under a header naming the sweep and
    `stage`, and return ({name: what `step` returned}, [names skipped]). A sweep
    whose step raises NothingToDraw is skipped with a warning."""

    done, skipped = {}, []
    for name, (global_sweep, sweep) in sweeps.items():
        print(f"\n{'#' * 60}\nSweep: {name} ({stage})\n{'#' * 60}")
        try:
            done[name] = step(name, global_sweep, sweep)
        except NothingToDraw as e:
            print(f"WARNING: {e} No page is written for {name}.")
            skipped.append(name)
    return done, skipped


def report_pages(written, skipped):
    """Exit when `written` holds no page, and otherwise print the sweeps of
    `skipped`, which got no page."""

    if not written:
        raise SystemExit("No sweep produced a page.")
    if skipped:
        print(f"\n{len(written)} page(s) written, none for: {skipped}")


# -----------------------------------------------------------------------------
# ----- Interactive pages -----------------------------------------------------
# -----------------------------------------------------------------------------

# The shell both interactive pages are written into: the vega scripts, the tab
# strip, and the machinery that shows one panel at a time. What differs between
# them is how a panel is drawn, which each passes in as `render`, a function
# `render(i, carry)` the shell calls to fill a panel and re-fill it afterwards.
#
# Substituted rather than formatted: the body is a page of JavaScript, and under
# str.format every brace in it has to be doubled -- so one brace typed singly is
# a KeyError raised a long way from the line that caused it. The placeholders are
# substituted in one pass, so a value holding a placeholder's name is written as
# it is.
_PAGE_TEMPLATE = """<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>__TITLE__</title>
<script src="https://cdn.jsdelivr.net/npm/vega@5"></script>
<script src="https://cdn.jsdelivr.net/npm/vega-lite@5"></script>
<script src="https://cdn.jsdelivr.net/npm/vega-embed@6"></script>
<style>
  body { font-family: sans-serif; margin: 1.5em; }
  #tabs { display: flex; flex-wrap: wrap; gap: 0.4em; margin-bottom: 1.2em; }
  #tabs button { font: inherit; padding: 0.35em 0.9em; cursor: pointer;
                 border: 1px solid #ccc; border-radius: 4px; background: #f6f6f6; }
  #tabs button.active { background: #333; color: #fff; border-color: #333; }
  /* Own block, not vega-embed's container: its stylesheet takes the dropdowns
     out of flow and draws them over the legend on every resize. */
  .controls { display: flex; flex-wrap: wrap; align-items: center;
              gap: 0.4em 1.5em; margin-bottom: 1.2em; }
  .controls .vega-bindings { display: contents; }
  .controls .vega-bind { margin: 0; }
  .controls .toggle { white-space: nowrap; }
  .vis { overflow-x: auto; }
</style>
</head>
<body>
<div id="tabs"></div>
<div id="panels"></div>
__DATA__
<script type="text/javascript">
  const panels = __PANELS_JSON__;
  const tabsEl = document.getElementById('tabs');
  const panelsEl = document.getElementById('panels');
  const views = [];
  // The names of the params bound to an input (a dropdown, a slider, a checkbox)
  // that each panel keeps to itself. Every other input-bound param is shared
  // across panels by name.
  const localParams = new Set(__LOCAL_PARAMS__);
  // The panel on screen, the bound param values of each panel left since it was
  // drawn, the value of each shared param (the one the first panel holding it
  // was shown with, then the one it was changed to in the panel left last that
  // changed it), and the value each shared param of the panel on screen was
  // shown with.
  let current = null;
  const carried = [];
  const shared = {};
  let shown = {};

  // Whether param `p` is shared across panels.
  function isShared(p) {
    return p.bind && p.bind.input && !localParams.has(p.name);
  }

  // Whether input-bound param `p` can take `value`: one of its options for a
  // select or a radio, a number within its bounds for a range, a boolean for a
  // checkbox, anything for another input.
  function accepts(p, value) {
    const b = p.bind;
    if (b.options) { return b.options.some(o => o === value); }
    if (b.input === 'range') {
      return typeof value === 'number'
        && (b.min === undefined || value >= b.min)
        && (b.max === undefined || value <= b.max);
    }
    if (b.input === 'checkbox') { return typeof value === 'boolean'; }
    return true;
  }

  // Where a rejected spec is reported. Vega-Lite leaves an empty page and says
  // why in the console, which is nowhere anyone looks; put it where the plots go.
  function showError(i, err) {
    document.getElementById('vis' + i).innerHTML =
      '<pre style="color:#a00;white-space:pre-wrap">' + err + '</pre>';
  }

  // The rows of a panel whose spec names its data in `datasets`, which html_page
  // writes into a JSON block of their own, `data<i>`. They are parsed into the
  // panel's spec when the panel is shown, and taken off every spec of the panel
  // (each key starting with 'spec') when it is left, so only the panel on screen
  // holds its rows as objects. A dataset is written either as its rows or
  // grouped (see html_page), and expanded into its rows here.
  function expandRows(data) {
    if (Array.isArray(data)) { return data; }
    const rows = data.rows;
    data.groups.forEach(g => {
      const names = Object.keys(g.columns);
      const n = names.length ? g.columns[names[0]].length : 0;
      for (let j = 0; j < n; j++) {
        const row = Object.assign({}, g.fields);
        names.forEach(name => {
          const value = g.columns[name][j];
          if (value !== null) { row[name] = value; }
        });
        rows.push(row);
      }
    });
    return rows;
  }
  function loadData(i) {
    const block = document.getElementById('data' + i);
    if (!block) { return; }
    const datasets = JSON.parse(block.textContent);
    Object.keys(datasets).forEach(name => { datasets[name] = expandRows(datasets[name]); });
    panels[i].spec.datasets = datasets;
  }
  function releaseData(i) {
    if (!document.getElementById('data' + i)) { return; }
    Object.keys(panels[i]).filter(k => k.startsWith('spec')).forEach(k => {
      delete panels[i][k].datasets;
    });
  }

  // The params of `spec` bound to scales (the pan and zoom of a view), at every
  // depth of its views.
  function scaleParams(spec, found = []) {
    if (Array.isArray(spec)) {
      spec.forEach(s => scaleParams(s, found));
    } else if (spec && typeof spec === 'object') {
      (spec.params || []).forEach(p => { if (p.bind === 'scales') { found.push(p); } });
      Object.keys(spec)
        .filter(k => k !== 'params' && k !== 'datasets' && k !== 'data')
        .forEach(k => scaleParams(spec[k], found));
    }
    return found;
  }

  // The extents `view` is zoomed to: for each param named in `names` whose
  // selection holds an interval, its extent on every channel it selects.
  function zoomOf(view, names) {
    const zoom = {};
    names.forEach(name => {
      try {
        const tuple = view.data(name + '_store')[0];
        if (!tuple) { return; }
        zoom[name] = {};
        tuple.fields.forEach((f, k) => { zoom[name][f.channel] = tuple.values[k]; });
      } catch (e) {}
    });
    return zoom;
  }

  // Clear a panel's controls and embed `spec` into it, handing the view back.
  // The embeds of a panel run one at a time, in the order asked: each starts
  // after the one before it has finished. A panel left while it was being
  // embedded has its view and plots released when the embed finishes, and hands
  // back undefined. The spec is copied when the embed is asked for, so an embed
  // still waiting when its panel is left keeps the rows it was asked with.
  //
  // The first embed asked after a panel is shown starts zoomed to the extents
  // in `zooms` that the panel was left with: the spec is copied without its rows,
  // and every param bound to scales that `zooms` names starts with its extents
  // as its value. `scaleNames` holds the names of the params bound to scales in
  // the spec each panel's view was embedded from.
  //
  // `embeds` holds the vega-embed result of each panel's view. A view is
  // released through its result's finalize, which also removes the listeners
  // vega-embed added beside the view; those hold the spec and its rows. The
  // queue in `embedding` resolves to nothing, so it holds no view once its embed
  // has finished.
  const embedding = [];
  const embeds = [];
  const zooms = [];
  const scaleNames = [];
  let zoomed = null;
  function embedInto(i, spec) {
    let asked = Object.assign({}, spec);
    const zoom = zoomed === i ? zooms[i] : null;
    zoomed = null;
    if (zoom && Object.keys(zoom).length) {
      asked = JSON.parse(JSON.stringify(Object.assign({}, spec, {datasets: undefined})));
      if (spec.datasets) { asked.datasets = spec.datasets; }
      scaleParams(asked).forEach(p => { if (p.name in zoom) { p.value = zoom[p.name]; } });
    }
    const names = scaleParams(asked).map(p => p.name);
    const run = (embedding[i] || Promise.resolve()).then(() => {
      if (embeds[i]) { embeds[i].finalize(); embeds[i] = null; views[i] = null; }
      document.getElementById('controls' + i).innerHTML = '';
      return vegaEmbed('#vis' + i, asked,
                {actions: {export: true, source: false, compiled: false, editor: false},
                 bind: '#controls' + i})
        .then(result => {
          if (i !== current) {
            result.finalize();
            document.getElementById('vis' + i).innerHTML = '';
            document.getElementById('controls' + i).innerHTML = '';
            return undefined;
          }
          embeds[i] = result;
          scaleNames[i] = names;
          return (views[i] = result.view);
        })
        .catch(err => { showError(i, err); });
    });
    embedding[i] = run.then(() => undefined);
    return run;
  }

__RENDER__

  // Only the panel on screen holds a view and its rows. The panel left keeps its
  // bound param values and the extents it is zoomed to, its shared ones that
  // differ from the value the panel was shown with go into `shared`, and its
  // view, plots and rows are released. A panel is embedded when it is shown:
  // vega sizes a chart from its container, and a hidden one has no width. It is
  // shown with the values and the zoom it was left with, its values overridden
  // by every value in `shared` that its own shared param of the same name
  // accepts. A shared param that `shared` does not hold yet goes into it with
  // the value the panel is shown with.
  function show(i) {
    if (current === i) { return; }
    if (current !== null && views[current]) {
      const view = views[current];
      carried[current] = {};
      (panels[current].spec.params || []).filter(p => p.bind).forEach(p => {
        try {
          const value = view.signal(p.name);
          carried[current][p.name] = value;
          if (isShared(p) && value !== shown[p.name]) { shared[p.name] = value; }
        } catch (e) {}
      });
      zooms[current] = zoomOf(view, scaleNames[current]);
      embeds[current].finalize();
      embeds[current] = null;
      views[current] = null;
      document.getElementById('vis' + current).innerHTML = '';
      document.getElementById('controls' + current).innerHTML = '';
    }
    if (current !== null) { releaseData(current); }
    current = i;
    Array.from(panelsEl.children).forEach((p, j) => p.hidden = j !== i);
    Array.from(tabsEl.children).forEach((b, j) => b.className = j === i ? 'active' : '');
    loadData(i);
    const carry = Object.assign({}, carried[i] || {});
    shown = {};
    (panels[i].spec.params || []).filter(isShared).forEach(p => {
      if (p.name in shared && accepts(p, shared[p.name])) { carry[p.name] = shared[p.name]; }
      shown[p.name] = p.name in carry ? carry[p.name] : p.value;
      if (!(p.name in shared)) { shared[p.name] = shown[p.name]; }
    });
    zoomed = i;
    render(i, Object.keys(carry).length ? carry : null);
  }

  panels.forEach((panel, i) => {
    const button = document.createElement('button');
    button.textContent = panel.title;
    button.onclick = () => show(i);
    tabsEl.appendChild(button);

    const div = document.createElement('div');
    div.hidden = true;
    div.innerHTML = '<div class="controls" id="controls' + i + '"></div>'
                  + '<div class="vis" id="vis' + i + '"></div>';
    panelsEl.appendChild(div);
  });

  show(0);
</script>
</body>
</html>
"""


def records_of(frame):
    """Return the rows of `frame` as dicts, in order, each without the fields it
    holds a null, a NaN or an infinity in.

    Vega reads a missing field as invalid, the same as a NaN, and JSON has no
    NaN or infinity. The rows are grouped by which of their fields are missing,
    and each group is converted by one `to_dict` call over the columns it
    fills."""

    if frame.empty:
        return []
    null = frame.isna().to_numpy()
    for j, dtype in enumerate(frame.dtypes):
        if pd.api.types.is_float_dtype(dtype):
            null[:, j] |= np.isinf(frame.iloc[:, j].to_numpy())
    patterns, group = np.unique(null, axis=0, return_inverse=True)
    group = group.reshape(-1)
    records = [{} for _ in range(len(frame))]
    for k, pattern in enumerate(patterns):
        rows = np.flatnonzero(group == k)
        filled = frame.iloc[rows, np.flatnonzero(~pattern)]
        for i, record in zip(rows, filled.to_dict(orient="records")):
            records[i] = record
    return records


def html_page(title: str, panels: list, render_js: str, local_params: tuple = ()) -> str:
    """Build one interactive page and return it as text. The page loads Vega,
    Vega-Lite and Vega-Embed from a CDN, so opening it needs internet access.
    `title` is HTML-escaped into the page's <title>.

    `render_js` is the JavaScript that draws a panel: it must define
    `render(i, carry)`, which embeds panel `i` (see embedInto) carrying the
    values in `carry`. The shell calls it every time a panel is shown, with the
    bound param values the panel had when it was last left, or null when there
    are none. A param bound to an input (a dropdown, a slider, a checkbox) is
    shared across panels by name, unless `local_params` names it: its shared
    value is the one the first panel holding it was shown with, then the one it
    was last changed to in a panel, and it overrides the panel's own when the
    panel's input accepts it. A param named in `local_params` keeps a value of
    its own in every panel. Only the panel on screen holds a view. A panel
    shown again starts zoomed to the extents it was left with: every param bound
    to scales whose selection held an interval starts with that interval as its
    value, in the first embed the shell asks for after the panel is shown.

    A panel whose `spec` holds `datasets` has them written into a JSON block of
    their own, `<script type="application/json" id="data<i>">`, and left out of
    the spec. The shell parses the block into `spec.datasets` when the panel is
    shown and deletes `datasets` from every key of the panel starting with
    "spec" when it is left. `panels` itself is not modified. A NaN or an
    infinity in `datasets` raises a ValueError, since the block is JSON.

    A dataset is either a list of rows or a grouped form,
    `{"rows": [...], "groups": [{"fields": {...}, "columns": {...}}, ...]}`.
    The grouped form stands for its `rows`, followed by one row per position of
    each group's column arrays, all of equal length: the group's `fields` plus
    each column's value at that position, with a null leaving the field out of
    the row. The shell expands it into those rows when the panel is shown."""

    shell_panels, blocks = [], []
    for i, panel in enumerate(panels):
        spec = panel["spec"]
        if "datasets" in spec:
            # Every `<` written as its JSON unicode escape: JSON holds one only
            # inside a string, where the escape reads back as the same text, and
            # a `</script>` in a label would otherwise end the block. The block
            # is read with JSON.parse, which rejects NaN and Infinity, so a
            # non-finite value raises here.
            text = json.dumps(spec["datasets"], allow_nan=False).replace("<", "\\u003c")
            blocks.append(f'<script type="application/json" id="data{i}">{text}</script>')
            panel = {
                **panel,
                "spec": {k: v for k, v in spec.items() if k != "datasets"},
            }
        shell_panels.append(panel)

    # The panels are JSON inside a <script> too, so every `<` is escaped the same
    # way as in the data blocks.
    values = {
        "__TITLE__": escape(title),
        "__RENDER__": render_js,
        "__LOCAL_PARAMS__": json.dumps(list(local_params)),
        "__PANELS_JSON__": json.dumps(shell_panels).replace("<", "\\u003c"),
        "__DATA__": "\n".join(blocks),
    }
    return re.sub("|".join(values), lambda m: values[m.group(0)], _PAGE_TEMPLATE)
