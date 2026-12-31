"""Draw visitation heatmaps from memory.npz files as one interactive page per
sweep.

Writes <folder>/plots/<sweep>_heatmaps.html for every sweep that --sweep names, a
self-contained Vega-Lite page with one tab per environment. The page loads Vega,
Vega-Lite and Vega-Embed from a CDN, so opening it needs internet access.
Environments get separate tabs because their maps have different shapes and hold
counts on incomparable scales. Only the environments the sweep declares are
drawn, unless some entry declares none, in which case every environment in the
data is.

Layout

The grid is laid out as in interactive_curves.py: one block per config_sweep
entry, titled by the hyperparameters the entry fixes to a single value, and one
cell per combination of the hyperparameters the entry varies. A cell holds one
heatmap of one run, so the global_sweep keys, which interactive_curves.py draws
as curves, get a dropdown each instead. A configuration with no memory.npz yet
keeps its cell and draws an empty map.

A run is drawn when its whole configuration is one the sweep COMPOSES: the keys
an entry names, plus everything the config files it selects and
configs/default.yaml fill in under them. Agreeing with the keys the entry writes
down is not enough. Runs that no entry composes are reported and dropped.
Composing goes through Hydra, so this script needs hydra installed and
CONFIG_DIR readable.

Controls

  Memory checkpoint
                a slider over the checkpoints of the replay memory the visits
                are counted up to (see --progression_step), shown as a
                percentage of the memory, to six decimals. Its step is the
                greatest common divisor of the checkpoints' percentages, so
                every checkpoint is reachable whatever --progression_step is. A
                position between two checkpoints draws the last one at or below
                it.
  Map           the map drawn, named by its key.
  Seed          the seed drawn. Seeds are not averaged: every seed is read, and
                one is shown at a time. --rng_seed cuts the dropdown down to the
                seeds it names.
  <global key>  one dropdown per global_sweep key with more than one value.
                "(all)" splits every row of the grid into one row per value.
  Shared scale  pins the colour scale of each map to the range that map takes
                across the whole environment. There is one range per map, since
                the maps hold different quantities. Unticked, every cell takes
                its range from its own map.
  Log scale     colours the maps by log(count + 1). Each tab keeps its own.
  Flip rows/cols
                swaps the rows and the columns of every block, in every tab.

Every other control is shared by the tabs that have it: a tab opens with the
value it was last changed to in another tab, or else the value the first tab
holding it opened with, when its own control offers that value.

Hovering over a bin shows its count, the percentage of the memory it was
counted over, and its position.

Options

--sweep takes one or more sweeps and writes a page for each of them. The
cfg.yaml files are read once, the configurations of every sweep are composed in
one pool, a configuration that several sweeps declare once, and every memory.npz
is read once, whatever the number of sweeps that draw its run. Two sweeps with
the same file name are refused, since their pages would have the same name. A
sweep that leaves nothing to draw gets a warning and no page, and the other
sweeps still get theirs.

--include and --exclude narrow the runs whose memories are loaded, which keeps
the page down to a size a browser can open when a sweep declares many
hyperparameters.

Example

    python interactive_heatmaps.py -f data_encoders --sweep=encoders --progression_step 0.1
"""

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from fractions import Fraction
from itertools import repeat
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.utils.id import flatten_cfg, read_run_cfg
from src.utils.matching import load_config_group, value_str
from src.utils.misc import make_vprint, pool_workers
from src.utils.plot import (
    ENV,
    SEED,
    NothingToDraw,
    SweepLayout,
    add_config_group_args,
    compose_sweeps,
    for_each_sweep,
    html_page,
    iter_cells,
    label_of,
    load_sweeps,
    log_blocks,
    memory_fractions,
    page_target,
    report_pages,
    select_runs,
    values_of,
    vega_field_name,
)
from src.utils.heatmaps import memory_maps, pooled_range
from src.utils.slurm import parse_seeds

SUBPLOT_SIZE = 1.3  # inches per heatmap, the size a cell is drawn from
NEEDED_MEM_KEYS = ("obs", "count")
NO_SEED = -1  # a configuration that has not saved a memory for any seed

# The seed a row carries is the directory name, not cfg.yaml's own
# experiment.rng_seed, which every seed of a configuration shares. SEED is
# outside the "hyperparameter" section, so it can never become an axis of the
# grid either way.

parser = argparse.ArgumentParser()
parser.add_argument(
    "-f", "--folder",
    required=True,
    metavar="DIR",
    help="Data directory holding <config_id>/<rng_seed>/memory.npz.",
)
parser.add_argument(
    "--sweep",
    nargs="+",
    required=True,
    metavar="SWEEP",
    help="Sweep files in SWEEP_DIR (names without .yaml, or paths), one page per "
         "sweep. A sweep decides the layout of its page: one block per "
         "config_sweep entry, an axis per key it declares, and a cell for every "
         "configuration it expects, run or not.",
)
add_config_group_args(parser)
parser.add_argument(
    "--include",
    nargs="+",
    default=[],
    metavar="KEY=VALUE",
    help="Keep only matching runs. Same KEY twice is OR, different KEYs are AND.",
)
parser.add_argument(
    "--exclude",
    nargs="+",
    default=[],
    metavar="KEY=VALUE",
    help="Drop matching runs.",
)
parser.add_argument(
    "--rng_seed",
    nargs="+",
    default=[],
    metavar="SEEDS",
    help="Draw only these seeds: ints are literal seeds, a-b an inclusive range. "
         "E.g. --rng_seed=0, --rng_seed 0-5 9. Omit to draw every seed found.",
)
parser.add_argument(
    "--progression_step",
    type=float,
    default=1.0,
    help="Step (in (0, 1]) between memory-fraction checkpoints. E.g. 0.25 gives "
         "checkpoints at 25/50/75/100%% of the memory. Default 1.0 = the full "
         "memory only.",
)
parser.add_argument("-v", "--verbose", action="store_true")
args = parser.parse_args()

try:
    FRACTIONS = memory_fractions(args.progression_step)
except ValueError as err:
    parser.error(f"--progression_step {err}")

# Configuration directories whose cfg.yaml is missing or cannot be read or
# resolved, collected while the runs are read and reported once.
missing_cfg = []
bad_cfg = []

vprint = make_vprint(args.verbose)


@dataclass
class Dropdowns:
    """The `global_sweep` keys a page has a dropdown for, and the names it gives
    every hyperparameter.

    `labels` names the hyperparameters (see sweep_labels). `keys` are the
    `global_sweep` keys with more than one value that the data records, `fields`
    the name each of them has on the rows (see vega_field_name), `options` the
    values each takes as value_str renders them, in the order its dropdown lists
    them, and `combos` every combination of those values, as {field: value}, the
    first key outermost."""

    labels: dict
    keys: list
    fields: dict
    options: dict
    combos: list


def dropdowns_of(df, global_sweep, labels):
    """Return the Dropdowns of a page drawing the runs of `df` under
    `global_sweep`, naming the hyperparameters by `labels`.

    A key the data does not record cannot be filtered, so it is left out rather
    than emptying the page. The environment splits the tabs and the seed has a
    dropdown of its own, so neither is one of these however the sweep declares
    them."""

    keys = [
        k for k, declared in global_sweep.items()
        if len(declared) > 1
        and k not in ("environment", "experiment.rng_seed")
        and ("hyperparameter", k) in df.columns
    ]
    fields = {k: vega_field_name(labels, k) for k in keys}
    options = {
        k: [value_str(v) for v in values_of(df, ("hyperparameter", k), global_sweep[k])]
        for k in keys
    }
    combos = [{}]
    for k in keys:
        combos = [{**c, fields[k]: v} for c in combos for v in options[k]]
    return Dropdowns(labels, keys, fields, options, combos)


def runs_of(cell, dropdowns, duplicates):
    """The runs a cell stands for, as [(run name, seed, {field: value})].

    A cell holds one run per (seed, combination of the `global_sweep` keys), since
    those keys are not on the grid, and the dropdowns pick which of them is drawn
    -- one per dropdown, or, on "(all)", every one of them, split across the grid's
    rows. The third element is what the page filters and splits on, keyed by the
    field names the rows carry (see Dropdowns).

    One run per (seed, combination): a cell draws one map, so a second run
    passing the same filters would be painted over the first. The later ones are
    left out and appended to `duplicates` as (run name, name of the run kept),
    which is reported rather than silently resolved -- two runs in one cell means
    a hyperparameter the sweep does not declare is varying under it."""

    # Each `global_sweep` column rendered by value_str once per cell.
    strs = {
        key: cell[("hyperparameter", key)].map(value_str).to_list()
        for key in dropdowns.keys
    }
    found, seen = [], {}
    for j, (name, seed) in enumerate(zip(cell.index, cell[SEED])):
        values = {dropdowns.fields[k]: strs[k][j] for k in dropdowns.keys}
        shown_as = (int(seed), tuple(values.values()))
        if shown_as in seen:
            duplicates.append((name, seen[shown_as]))
            continue
        seen[shown_as] = name
        found.append((name, int(seed), values))
    return found


def load_memory_maps(mem_file, env_cfg, fractions):
    """Read one run's memory.npz, count its maps and return (outcome, value).

    `outcome` is "maps" with {fraction: {map key: 2D array}} (see memory_maps),
    "unreadable" or "failed" with the text of the error the file's reading or
    the maps' counting raised, or "no_counter" with None when the environment
    has no tabular counter. Defined at module level, so the process pool of the
    main block can run it."""

    try:
        with np.load(mem_file) as data:
            mem = {k: data[k] for k in data.files if k in NEEDED_MEM_KEYS}
    except Exception as e:
        return "unreadable", str(e)
    try:
        per_fraction = memory_maps(mem, env_cfg=env_cfg, fractions=fractions)
    except Exception as e:
        return "failed", str(e)
    if per_fraction is None:
        return "no_counter", None
    return "maps", per_fraction


def resolve_runs(root, keep_seeds=None):
    """Walk the data directory and return (seed directories to read, configuration
    directories with nothing to draw).

    Every seed of every configuration is read, and the page's dropdown chooses
    which one is drawn, so that the maps of two seeds can be compared without
    reading the data twice. `keep_seeds`, when given, is the set of seeds the
    dropdown is cut down to; every other seed directory is skipped.

    The second list is what a configuration still running looks like -- or one
    whose only seeds were cut by `keep_seeds` -- and it is read too: its
    hyperparameters are what put a column in the grid, so it holds its place
    there and draws empty instead of dropping out and shifting the rest along."""

    found, without = [], []
    for cfg_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        seeds = sorted(
            (
                p for p in cfg_dir.iterdir()
                if p.is_dir() and p.name.isdigit()
                and (p / "memory.npz").is_file()
                and (keep_seeds is None or int(p.name) in keep_seeds)
            ),
            key=lambda p: int(p.name),
        )
        found.extend(seeds)
        if not seeds and (cfg_dir / "cfg.yaml").is_file():
            without.append(cfg_dir)
    return found, without


# How a panel of this page is drawn, handed to plot.html_page and dropped into
# the shell it keeps (which defines `panels`, `views`, `embedInto` and `show`).
RENDER_JS = """
  // The page's one range input is the checkpoint slider, whose value is a
  // percentage of the memory. Vega writes the bare number in a span after the
  // input, and the sign is drawn after that span, so the controls rebuilt on
  // every embed get it too.
  const percentStyle = document.createElement('style');
  percentStyle.textContent =
    '.controls input[type="range"] + span::after { content: "%"; }';
  document.head.appendChild(percentStyle);

  // Rows and columns trade places for every tab at once, so that two of them are
  // never read side by side under different orientations. `flipState` is the one
  // each panel's spec is currently built for: a tab drawn under the other is
  // swapped when it is next shown, since the shell embeds a tab every time it is
  // shown.
  const flipState = panels.map(() => false);
  let flipped = false;

  // `carry` is every bound param's value, kept across a rebuild. The rows split
  // by the keys whose dropdown is on "(all)" (split_<field>), and the facet cannot
  // regroup in place, so moving a dropdown onto or off "(all)" embeds the spec
  // again with the split to match.
  function render(i, carry) {
    const spec = panels[i].spec;
    // A facet's channels are fixed when the spec is compiled, so the swap lives
    // in the spec, and every rebuild -- this one and the ones "(all)" asks for --
    // keeps it.
    if (flipState[i] !== flipped) {
      flipState[i] = flipped;
      spec.vconcat.forEach(b => {
        [b.facet.row, b.facet.column] = [b.facet.column, b.facet.row];
      });
    }
    const splits = spec.params.filter(p => p.name.startsWith('split_'))
                              .map(p => p.name.slice('split_'.length));
    spec.params.forEach(p => {
      if (carry && p.name in carry) { p.value = carry[p.name]; }
    });
    splits.forEach(f => {
      spec.params.find(p => p.name === 'split_' + f).value =
        spec.params.find(p => p.name === 'p_' + f).value === 'All';
    });
    embedInto(i, spec).then(function (view) {
      // Undefined when the spec was rejected, and the shell has put the error
      // where the plots go, or when the tab was left while it was embedded.
      if (!view) { return; }
      const carried = () => Object.fromEntries(
        spec.params.filter(p => p.bind).map(p => [p.name, view.signal(p.name)]));
      splits.forEach(f => {
        view.addSignalListener('p_' + f, (name, value) => {
          // null for a moment while the dropdown changes.
          if (value == null || (value === 'All') === view.signal('split_' + f)) { return; }
          // Not from inside the listener: the view is in the middle of an update.
          const kept = carried();
          setTimeout(() => render(i, kept), 0);
        });
      });
      // Rows and columns trade places in every block, and in every other tab
      // the next time it is shown. Its own text says which way it is round: the
      // tab it was pressed on may have been left and come back to since.
      const flip = document.createElement('button');
      flip.textContent = flipped ? 'Unflip rows/cols' : 'Flip rows/cols';
      flip.onclick = () => {
        flipped = !flipped;
        render(i, carried());
      };
      document.getElementById('controls' + i).appendChild(flip);
    });
  }
"""


def percent_of(fraction):
    """Return a fraction of the memory as a percentage, rounded to six decimals,
    as a Fraction."""

    return Fraction(str(round(fraction * 100, 6)))


def build_spec(
    datasets,
    blocks,
    keys,
    fractions,
    seeds,
    grid,
    log_default,
    shared_default,
    shared_ranges,
    cell_px,
    dropdowns,
):
    """Vega-Lite spec: one heatmap per cell, a slider over the checkpoints and
    dropdowns over the maps, the seeds and the `global_sweep` keys of
    `dropdowns` (see Dropdowns).

    `datasets` holds the rows of each block under the name `block_<index>`, in
    the grouped form html_page expands.

    Every seed is in the data and one is shown at a time, so switching seed
    redraws from what is already loaded and the grid keeps its shape.

    The filters are applied inside the mark rather than before the facet, so a
    cell with no run stays an empty cell instead of collapsing the grid.

    `grid` is the (height, width) of the maps, and it pins the x and y domains. A
    bin never visited holds zero, which `orient` turns into NaN and which
    therefore contributes no row, so an ordinal scale left to infer its domain
    takes it from the bins that happen to be filled -- and a policy visiting few
    of them, or an early checkpoint, would draw those few stretched across the
    whole panel and shift them as the slider fills the map in."""

    # The slider moves over the checkpoints' percentages of the memory, in steps
    # of their greatest common divisor, so every checkpoint is a position it can
    # land on: a --progression_step that does not divide 1 puts the appended full
    # memory off the step's own grid, and the step shrinks to reach it. The
    # percentages are exact fractions (see percent_of), so a checkpoint between
    # two whole percentages keeps its own position. A position between two
    # checkpoints draws the last checkpoint at or below it, whose index in
    # `fractions` is `p_i`. The comparison allows for the rounding of the
    # browser's arithmetic on the slider's value.
    percents = [percent_of(f) for f in fractions]
    denominator = math.lcm(*(p.denominator for p in percents))
    step = Fraction(
        math.gcd(*(int(p * denominator) for p in percents)),
        denominator,
    )
    index_expr = " : ".join(
        [
            f"p_pct >= {float(p)} - 1e-9 ? {i}"
            for i, p in reversed(list(enumerate(percents)))
        ]
        + ["0"]
    )

    params = [
        {
            "name": "p_pct",
            "value": float(percents[-1]),
            "bind": {
                "input": "range",
                "min": float(percents[0]),
                "max": float(percents[-1]),
                "step": float(step),
                "name": "Memory checkpoint: ",
            },
        },
        {"name": "p_i", "expr": index_expr},
        {
            "name": "p_key",
            "value": keys[0],
            # The map's own key, as the data writes it: the page has no plot
            # config to read display names from.
            "bind": {"input": "select", "options": keys, "name": "Map: "},
        },
        {
            "name": "p_seed",
            "value": seeds[0],
            "bind": {"input": "select", "options": seeds, "name": "Seed: "},
        },
        {
            "name": "p_shared",
            "value": bool(shared_default),
            "bind": {"input": "checkbox", "name": "Shared scale: "},
        },
        {
            "name": "p_log",
            "value": bool(log_default),
            "bind": {"input": "checkbox", "name": "Log scale: "},
        },
    ]
    # One dropdown per `global_sweep` key. A cell holds one map, so "(all)" does not
    # overlay the values the way interactive_curves.py overlays curves: it splits
    # every row of the grid into one row per value, one under the other.
    labels, options = dropdowns.labels, dropdowns.options
    for key in dropdowns.keys:
        field = dropdowns.fields[key]
        params.append({
            "name": f"p_{field}",
            "value": options[key][0],
            # Shown as "(all)"; the value stays 'All', which the filters and the
            # page's rebuild compare against.
            "bind": {
                "input": "select",
                "options": ["All"] + options[key],
                "labels": ["(all)"] + options[key],
                "name": f"{labels[key]}: ",
            },
        })
        # Unbound: the page sets it from the dropdown above (see _rowx).
        params.append({"name": f"split_{field}", "value": False})
    # log1p, not log: a bin holding a single visit stays distinguishable from an
    # empty one, and the counts start at 1 rather than at 0.
    value_expr = "p_log ? log(datum.count + 1) : datum.count"
    shown = " && ".join(
        ["datum._key === p_key", "datum._seed === p_seed", "datum._i === p_i"]
        + [
            f"(p_{f} === 'All' || datum.{f} === p_{f})"
            for f in dropdowns.fields.values()
        ]
    )
    # The group a datum lands in on the facet's row channel -- its column channel
    # once the page's flip button has swapped the two, which is what the "row" in
    # these names is: the orientation the page opens under, not the only one it
    # draws. It is its grid row, split by the value of every key on
    # "All". Which keys split is `split_<field>`, set by the page from the
    # dropdowns when it embeds the spec, and the page embeds it again whenever a
    # dropdown moves onto or off "All". Following the dropdown in place does not
    # work: a Vega dataset ends in a Sieve, which drops the record of which fields
    # changed, so the facet never moves a modified row -- and a crossed facet
    # never drops a cell it has drawn, so rows added and removed leave empty maps
    # behind.
    #
    # The group is prefixed with its place in the order and sorted as text, and
    # the header strips the prefix off again: the grid's rows in the sweep's
    # order, and within one the values in the dropdowns' order (that of
    # `dropdowns.combos`, first key outermost). A sort by another field would cost
    # an aggregate over every row.
    #
    # A value the dropdown does not offer -- a run the sweep does not declare --
    # is not in the list, and `indexof` answers -1 for it. Taken as an index that
    # would place the group before the one it belongs after, and on top of
    # whichever group is already there; it is pinned to 0 instead, which draws it
    # first among its own. Its label carries the value, so it still has a group of
    # its own to be drawn in.
    # Values reach the expression through json.dumps, never repr: a Python repr
    # of a list of strings is valid JavaScript by coincidence, and stops being so
    # the moment a label holds a quote or a backslash.
    split_label, split_index, stride = "", "", len(dropdowns.combos)
    for k in dropdowns.keys:
        f = dropdowns.fields[k]
        stride //= len(options[k])
        prefix = json.dumps(f" {labels[k]}=")
        split_label += f" + (split_{f} ? {prefix} + datum.{f} : '')"
        split_index += (
            f" + (split_{f} ? "
            f"max(indexof({json.dumps(options[k])}, datum.{f}), 0)"
            f" * {stride} : 0)"
        )

    # The bounds "Shared scale" pins the colour to, one pair per map: the maps of
    # one environment hold different quantities on different scales, and a single
    # pooled pair would compress the smaller of them into one colour. The map is
    # a dropdown, so the bound follows it as an expression.
    #
    # Both units are computed here rather than in the page: the log values come
    # out of numpy, where a bound the logarithm is undefined for can be dropped,
    # while a NaN written into an expression is an identifier Vega does not know
    # and would leave the tab showing a parse error instead of maps.
    #
    # A map with no finite bounds falls through to null, which is Vega's "take
    # the domain from the data" -- the same thing the box being unticked does.
    def bounds_expr(end, logged):
        """The `domainMin` or `domainMax` a map is pinned to under "Shared
        scale", as a Vega expression choosing on the map dropdown."""

        parts = []
        for key, pair in shared_ranges.items():
            value = float(pair[end])
            if not np.isfinite(value):
                continue
            if logged:
                # log1p is undefined at or below -1; the linear bound is not.
                if value <= -1:
                    continue
                value = float(np.log1p(value))
            parts.append(f"p_key === {json.dumps(key)} ? {value!r}")
        return " : ".join(parts + ["null"])

    color_scale = {
        "scheme": "viridis",
        "domainMin": {
            "expr": f"!p_shared ? null : (p_log ? ({bounds_expr(0, True)})"
                    f" : ({bounds_expr(0, False)}))"
        },
        "domainMax": {
            "expr": f"!p_shared ? null : (p_log ? ({bounds_expr(1, True)})"
                    f" : ({bounds_expr(1, False)}))"
        },
    }

    def block_spec(index, block):
        # The sweep's order, not the alphabetical one a nominal field defaults to.
        row_order = [
            label_of(labels, block.row_params, v) or " " for v in block.row_combos
        ]
        col_order = [
            label_of(labels, block.col_params, v) or " " for v in block.col_combos
        ]
        # Width of the order prefix on a row (see _rowx).
        digits = len(str(len(row_order) * len(dropdowns.combos)))

        # Ticking "Shared scale" pins every map to the range of the whole
        # environment; unticking it hands each cell back its own. Both are the
        # same scale with a different domain, so the box moves a signal and the
        # view recomputes only what depends on it -- where rewriting `resolve`
        # would mean compiling and embedding the spec again, which on a page this
        # size means re-reading every row.
        #
        # One bar per cell either way. Under a shared domain they all read the
        # same, which is a repetition; a single bar would need the blocks to share
        # a scale, and that is the `resolve` this avoids touching.
        legend = {"title": None}
        resolve = {"scale": {"color": "independent"}}

        return {
            # Anchored to the cells, so every block's title starts at its first
            # column whatever the width of its row headers.
            "title": {"text": block.label, "anchor": "start", "frame": "group"},
            # The block's own rows, named by its position.
            "data": {"name": f"block_{index}"},
            "transform": [
                {
                    "calculate":
                        f"pad('' + (max(indexof({json.dumps(row_order)}, "
                        f"datum._row), 0) * "
                        f"{len(dropdowns.combos)}{split_index}), {digits}, '0', "
                        f"'left') + '|' + datum._row{split_label}",
                    "as": "_rowx",
                },
            ],
            "facet": {
                # A row's label styling is config.headerRow's, so that flipping
                # rows and columns (a button on the page) swaps these two alone.
                "row": {
                    "field": "_rowx",
                    "type": "nominal",
                    "title": None,
                    "header": {
                        "labelExpr": f"slice(datum.value, {digits + 1})",
                    },
                },
                "column": {
                    "field": "_col",
                    "type": "nominal",
                    "title": None,
                    "sort": col_order,
                },
            },
            "spec": {
                "width": cell_px,
                "height": cell_px,
                "layer": [
                    {
                        # One invisible rect per cell, drawn from the placeholder
                        # row every cell has. Without it a cell whose run has not
                        # finished holds nothing a mark can draw -- its only datum
                        # has no count, which the rect mark filters out as an
                        # invalid value -- and the facet drops the empty group
                        # instead of leaving a gap. This layer cannot be filtered
                        # away: it encodes no quantity, only a position, so the
                        # group always renders, bordered and headed like the rest.
                        "transform": [{"filter": "datum._placeholder === true"}],
                        "mark": {"type": "rect", "opacity": 0},
                        "encoding": {
                            "x": {
                                "field": "x",
                                "type": "ordinal",
                                "axis": None,
                                "scale": {"domain": list(range(grid[1]))},
                            },
                            "y": {
                                "field": "y",
                                "type": "ordinal",
                                "axis": None,
                                "scale": {"domain": list(range(grid[0]))},
                            },
                        },
                    },
                    {
                        "transform": [
                            {"filter": shown},
                            {"calculate": value_expr, "as": "_value"},
                        ],
                        "mark": {"type": "rect"},
                        "encoding": {
                            "x": {
                                "field": "x",
                                "type": "ordinal",
                                "axis": None,
                                "scale": {"domain": list(range(grid[1]))},
                            },
                            "y": {
                                "field": "y",
                                "type": "ordinal",
                                "axis": None,
                                "scale": {"domain": list(range(grid[0]))},
                            },
                            "color": {
                                "field": "_value",
                                "type": "quantitative",
                                "scale": color_scale,
                                "legend": legend,
                            },
                            # The tooltip reads the count, never its logarithm,
                            # and names the checkpoint the slider is on.
                            "tooltip": [
                                {"field": "count", "type": "quantitative"},
                                {
                                    "field": "_pct",
                                    "type": "quantitative",
                                    "title": "memory %",
                                },
                                {"field": "x", "type": "ordinal"},
                                {"field": "y", "type": "ordinal"},
                            ],
                        },
                    },
                ],
            },
            "resolve": resolve,
        }

    return {
        "$schema": "https://vega.github.io/schema/vega-lite/v5.json",
        "datasets": datasets,
        "params": params,
        "vconcat": [block_spec(i, block) for i, block in enumerate(blocks)],
        "config": {
            "view": {"stroke": "#888"},
            "axis": {"grid": False},
            "headerRow": {"labelAngle": 0, "labelAlign": "left"},
        },
    }


def read_runs():
    """Read the cfg.yaml of every run under --folder and return (frame, run
    configs, memory files). The frame holds a row per run, named
    <config_id>/<rng_seed>, with its flat config and its seed; the two dicts map
    a run's name to its config and to its memory.npz, which is None for a
    configuration with no memory saved yet."""

    root = Path(args.folder)
    if not root.is_dir():
        raise SystemExit(f"{root} is not a directory.")

    keep_seeds = set(parse_seeds(args.rng_seed)) if args.rng_seed else None
    if keep_seeds is not None:
        print(f"Drawing seed(s) {sorted(keep_seeds)} only.")

    run_dirs, without_memory = resolve_runs(root, keep_seeds)
    if without_memory:
        names = [p.name for p in without_memory]
        print(
            f"WARNING: {len(names)} configuration(s) have no memory.npz to draw and "
            f"are drawn empty: {names[:5]}{' ...' if len(names) > 5 else ''}. "
            f"memory.npz is only written when results.save_memory=True."
        )
    if not run_dirs:
        raise SystemExit(
            f"No <config_id>/<rng_seed>/memory.npz under {root}"
            + (f" for seed(s) {sorted(keep_seeds)}." if keep_seeds else ".")
        )

    flat_cfgs, run_cfgs, mem_files, run_seeds = {}, {}, {}, {}

    def read_cfg(cfg_dir, name, mem_file, seed):
        """Put one entry in the frame. A `mem_file` of None is a configuration with
        nothing to draw yet, and it is here for its hyperparameters alone. The
        cfg.yaml of `cfg_dir` is read once and reused for every seed."""

        cfg_file = cfg_dir / "cfg.yaml"
        if not cfg_file.is_file():
            missing_cfg.append(cfg_dir.name)
            return
        _, run_cfg, reason = read_run_cfg(cfg_file)
        if reason is not None:
            vprint(f"  WARNING: {cfg_file} {reason}.")
            bad_cfg.append(cfg_dir.name)
            return
        # Interpolations kept, as src.utils.id.composed_config keeps them: the two
        # are compared key by key below, and a key dropped from one side and not the
        # other is a key the comparison reads as missing from the run.
        flat_cfgs[name] = flatten_cfg(run_cfg, drop_interpolations=False)
        run_cfgs[name] = run_cfg
        mem_files[name] = mem_file
        run_seeds[name] = seed

    for seed_dir in run_dirs:
        # cfg.yaml sits one level up, shared by every seed of the configuration.
        read_cfg(
            seed_dir.parent,
            f"{seed_dir.parent.name}/{seed_dir.name}",
            seed_dir / "memory.npz",
            int(seed_dir.name),
        )
    # Configurations still running keep a place in the grid: no seed of theirs has a
    # memory, so they are empty under every seed the dropdown offers.
    for cfg_dir in without_memory:
        read_cfg(cfg_dir, f"{cfg_dir.name}/-", None, NO_SEED)

    if missing_cfg:
        names = sorted(set(missing_cfg))
        print(
            f"WARNING: {len(names)} configuration(s) have a memory but no cfg.yaml "
            f"and are not drawn: {names[:5]}{' ...' if len(names) > 5 else ''}."
        )
    if bad_cfg:
        names = sorted(set(bad_cfg))
        print(
            f"WARNING: {len(names)} configuration(s) have a cfg.yaml that cannot be "
            f"read or resolved and are not drawn: {names[:5]}"
            f"{' ...' if len(names) > 5 else ''}. -v gives the reason for each."
        )

    if not flat_cfgs:
        raise SystemExit(
            f"Found {len(run_dirs)} memory.npz but no readable cfg.yaml beside any of them."
        )

    df = pd.DataFrame.from_dict(flat_cfgs, orient="index")
    df.columns = pd.MultiIndex.from_tuples([("hyperparameter", c) for c in df.columns])
    df[SEED] = pd.Series(run_seeds)
    vprint(f"\nRead {len(df)} run(s) from {root}")
    return df, run_cfgs, mem_files


def write_page(layout, sweep_name, all_maps):
    """Write the page of a sweep to <folder>/plots/<sweep_name>_heatmaps.html,
    drawn from the runs `layout` (a SweepLayout under `curves=False`) lays out
    and their maps in `all_maps`, and return its path. Raise NothingToDraw when
    the sweep leaves nothing to draw.

    `all_maps` is {run name: {fraction: {map key: 2D array}}} (see memory_maps),
    and it may hold runs of other sweeps."""

    df, labels = layout.df, layout.labels

    # After the filters, not before: a seed no remaining run has would still be
    # offered by the dropdown, and the page opens on the first seed of the list, so
    # it would open on empty cells.
    #
    # Plain ints: the seeds reach the Vega-Lite spec through json.dumps, which has no
    # encoder for numpy scalars. NO_SEED is not one of them -- it belongs to no run.
    seeds = sorted({int(s) for s in df[SEED].unique() if int(s) != NO_SEED})
    if not seeds:
        raise NothingToDraw("No run with a saved memory is left after the filters.")
    vprint(f"Seed(s) drawn: {seeds}")

    # `global_sweep` keys with more than one value: one dropdown each, and one field
    # per key on every row for the dropdown to filter on. A cell gets a placeholder
    # for every combination of their values it was run with, so "All" has a row to
    # open for every value it holds, even one whose run has not finished.
    dropdowns = dropdowns_of(df, layout.global_sweep, labels)
    if dropdowns.keys:
        vprint(f"Dropdowns: {[labels[k] for k in dropdowns.keys]}")

    # Where each checkpoint sits in the list: the rows carry this position, and the
    # page turns the slider's percentage into it (see build_spec).
    fraction_index = {f: i for i, f in enumerate(FRACTIONS)}

    maps = {name: all_maps[name] for name in df.index if name in all_maps}
    if not maps:
        raise NothingToDraw(
            "No run produced a map. The environments may have no tabular counter."
        )

    map_keys = sorted({
        k for per_frac in maps.values() for per_key in per_frac.values() for k in per_key
    })
    vprint(f"Maps: {map_keys}, drawn for {len(maps)} run(s)")

    page_title, out_path = page_target(args.folder, sweep_name, "heatmaps")

    panels = []
    total_rows = 0
    # Runs a cell already holds a map for, reported with the page: a cell draws one
    # map, so a second run of the same seed and dropdown values would be painted
    # over the first with nothing on the page to say so.
    duplicate_runs = []

    for env in sorted(df[ENV].unique(), key=str):
        # Named as the data writes it, overrides and all: the page has no plot config
        # to read display names from, and a tab has to be findable by the name the
        # runs were recorded under.
        env_name = str(env)
        df_env = df[df[ENV] == env]
        vprint(f"\n{'=' * 60}\nEnvironment: {env_name}\n{'=' * 60}")

        blocks, _curve_axes = layout.blocks(df_env)
        if not blocks:
            continue
        log_blocks(blocks, vprint)

        # Pooled per map, not over all of them at once: "Shared scale" pins the
        # colour to the range of the map on screen, and a visit count and a validity
        # mask do not share a range.
        env_by_key = {}
        for name in df_env.index:
            if name in maps:
                for per_key in maps[name].values():
                    for key, m in per_key.items():
                        env_by_key.setdefault(key, []).append(m)
        env_arrays = [m for arrays in env_by_key.values() for m in arrays]
        if not env_arrays:
            vprint(f"No map for {env_name}, skipping.")
            continue
        env_ranges = {k: pooled_range(arrays) for k, arrays in env_by_key.items()}

        # One dataset per block, which the block names as its data, so a block
        # reads its own rows only. Each is in the grouped form html_page expands:
        # the placeholders of its cells as rows, and one group per map of every
        # checkpoint of its runs, holding the map's fields once and its bins as
        # arrays.
        datasets = {}
        n_rows = 0
        for b_i, block in enumerate(blocks):
            data = datasets[f"block_{b_i}"] = {"rows": [], "groups": []}
            for _, row_vals, _, col_vals, cell in iter_cells(block):
                cell_id = {
                    "_block": b_i,
                    "_row": label_of(labels, block.row_params, row_vals) or " ",
                    "_col": label_of(labels, block.col_params, col_vals) or " ",
                }
                cell_runs = runs_of(cell, dropdowns, duplicate_runs)
                # The combinations this cell holds a run for, whether or not that run
                # has saved a memory yet. A combination it was never run with opens a
                # row under "All" that nothing can ever fill, so it gets no
                # placeholder; a cell holding no run at all is a configuration the
                # sweep expects and nothing has been read for, and it keeps one of
                # each rather than dropping out of the grid.
                ran = {
                    tuple(values[dropdowns.fields[k]] for k in dropdowns.keys)
                    for _, _, values in cell_runs
                }
                combos = [
                    combo for combo in dropdowns.combos
                    if tuple(combo[dropdowns.fields[k]] for k in dropdowns.keys) in ran
                ] or dropdowns.combos
                # One placeholder row per cell and combination, so that "All" finds
                # one in each of its rows, whatever ran for it. It is what
                # gives the facet a value to make a cell out of, and it passes the
                # filter inside the mark rather than being dropped by it, so the
                # cell is never left without a row: a configuration still running
                # keeps its place in the grid and draws as an empty map, bordered
                # and titled like the rest. It has no count, which Vega reads as
                # invalid: it paints nothing and stays out of the colour scale.
                data["rows"] += [
                    {
                        **cell_id,
                        **combo,
                        "_placeholder": True,
                        "_seed": -1,
                        "_i": -1,
                        "_pct": -1,
                        "_key": "",
                        "x": 0,
                        "y": 0,
                    }
                    for combo in combos
                ]

                # The bins of every map of the cell: a group per map, its fields
                # beside the bins' positions and counts.
                for name, seed, values in cell_runs:
                    if name not in maps:
                        continue
                    base = {**cell_id, "_seed": seed, **values}
                    for frac, per_key in maps[name].items():
                        # A checkpoint outside the ones asked for has no position on
                        # the slider and cannot be selected.
                        frac_i = fraction_index.get(frac)
                        if frac_i is None:
                            continue
                        for key, arr in per_key.items():
                            m = np.atleast_2d(arr)
                            ys, xs = np.nonzero(~np.isnan(m))
                            if not len(xs):
                                continue
                            data["groups"].append({
                                "fields": {
                                    **base,
                                    "_i": frac_i,
                                    "_pct": float(percent_of(frac)),
                                    "_key": key,
                                },
                                # Finite: the bins taken are the ones not NaN.
                                "columns": {
                                    "x": xs.tolist(),
                                    "y": ys.tolist(),
                                    "count": m[ys, xs].astype(float).tolist(),
                                },
                            })
                            n_rows += len(xs)
            n_rows += len(data["rows"])
        if not n_rows:
            vprint(f"Nothing to draw for {env_name}, skipping.")
            continue
        # One environment, one counter, so every map of this panel is the same
        # grid; the largest covers a run whose env config differs in some other way.
        shapes = [np.atleast_2d(m).shape for m in env_arrays]
        grid = (max(s[0] for s in shapes), max(s[1] for s in shapes))
        total_rows += n_rows
        vprint(f"  Panel: {env_name}  ({n_rows} rows, {grid[0]}x{grid[1]} bins)")
        panels.append({
            "title": env_name,
            "spec": build_spec(
                datasets,
                blocks,
                map_keys,
                FRACTIONS,
                seeds,
                grid,
                log_default=False,
                shared_default=False,
                shared_ranges={
                    k: (float(lo), float(hi)) for k, (lo, hi) in env_ranges.items()
                },
                cell_px=int(SUBPLOT_SIZE * 60),
                dropdowns=dropdowns,
            ),
        })
    if not panels:
        raise NothingToDraw("No environment produced a map.")

    if duplicate_runs:
        shown = [f"{name} (behind {kept})" for name, kept in duplicate_runs[:5]]
        print(
            f"WARNING: {len(duplicate_runs)} run(s) share a cell, a seed and the same "
            f"dropdown values with another, and only the first is drawn: {shown}"
            f"{' ...' if len(duplicate_runs) > 5 else ''}. "
            f"Use --include/--exclude to pick between them."
        )

    html = html_page(page_title, panels, RENDER_JS, local_params=("p_log",))
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)

    # Every checkpoint, map and seed is in the file, and one of each is on screen:
    # the page is as big as everything the dropdowns can reach. Said out loud,
    # because the way it goes wrong is a browser that stops responding rather than
    # an error anyone can read.
    size_mb = len(html.encode("utf-8")) / 1e6
    print(
        f"\n{len(maps)} run(s), {len(FRACTIONS)} checkpoint(s), "
        f"{len(panels)} tab(s), {total_rows} row(s), {size_mb:.1f} MB -> {out_path}"
    )
    if size_mb > 50:
        print(
            "WARNING: a page this size is slow to open and may hang the browser. "
            "A coarser --progression_step, or --include/--exclude, cuts it down."
        )
    return out_path


# The worker processes of compose_configs and of the memory pool below re-import
# this module under the spawn start method, and they need only the definitions
# above.
if __name__ == "__main__":
    try:
        sweeps = load_sweeps(args.sweep)
    except ValueError as e:
        parser.error(f"--sweep: {e}")

    # Everything below up to the loop that draws the sweeps is done once, whatever
    # the number of sweeps.
    df, run_cfgs, mem_files = read_runs()

    env_configs = load_config_group(args.environments) if args.environments else {}
    algo_configs = load_config_group(args.algorithms) if args.algorithms else {}

    # One pool for the configurations of every sweep, each composed once however
    # many sweeps declare it.
    compose_sweeps(sweeps.values(), progress=True)

    def layout_of(sweep_name, global_sweep, sweep):
        """Return the SweepLayout of the runs one sweep draws."""

        try:
            runs = select_runs(
                df,
                global_sweep,
                sweep,
                env_configs,
                algo_configs,
                args.include,
                args.exclude,
                "drawn",
                vprint,
            )
        except ValueError as e:
            parser.error(str(e))
        # The grid, laid out the way interactive_curves.py lays it out.
        # `curves=False`: a cell holds one map, so there is nothing to draw several
        # of in one of them and the `global_sweep` keys become dropdowns instead of
        # curve axes.
        return SweepLayout(
            runs,
            sweep,
            global_sweep,
            curves=False,
            verb="drawn",
            vprint=vprint,
        )

    layouts, skipped = for_each_sweep(sweeps, layout_of, "runs")
    if not layouts:
        report_pages([], skipped)

    # --- Load the memories -------------------------------------------------

    vprint(f"\nCheckpoints: {FRACTIONS}")

    # The memories of the runs of every sweep, each read once however many sweeps
    # draw it. The runs with nothing saved yet are in the frames to hold their
    # cells, not to be drawn. The others are read in a pool of pool_workers
    # processes, each worker holding one memory at a time, and come back in the
    # order of `to_load`.
    maps = {}  # run name -> {fraction: {map key: 2D array}}
    drawn = dict.fromkeys(
        name for layout in layouts.values() for name in layout.df.index
    )
    to_load = [name for name in drawn if mem_files[name] is not None]
    if to_load:
        workers = pool_workers(len(to_load))
        with ProcessPoolExecutor(workers) as pool:
            outcomes = pool.map(
                load_memory_maps,
                [mem_files[name] for name in to_load],
                [run_cfgs[name]["environment"] for name in to_load],
                repeat(FRACTIONS),
            )
            for name, (outcome, value) in tqdm(
                zip(to_load, outcomes),
                total=len(to_load),
                desc="Memories",
                unit="run",
            ):
                if outcome == "unreadable":
                    tqdm.write(f"WARNING: could not read {mem_files[name]}: {value}")
                elif outcome == "failed":
                    tqdm.write(f"WARNING: could not compute maps for {name}: {value}")
                elif outcome == "no_counter":
                    vprint(f"{name}: environment has no tabular counter, skipping.")
                else:
                    maps[name] = value

    # --- Draw the sweeps ---------------------------------------------------

    written, unwritten = for_each_sweep(
        {name: sweeps[name] for name in layouts},
        lambda name, _global_sweep, _sweep: write_page(layouts[name], name, maps),
        "page",
    )
    report_pages(written, skipped + unwritten)
