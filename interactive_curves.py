"""Draw training curves from a pre-built results.parquet as one interactive page.

Writes <folder>/plots/<sweep>_curves.html, a self-contained Vega-Lite page with
one tab per environment, followed by the "avg. AUC", "rliable" and "parameters"
tabs. The page loads Vega, Vega-Lite and Vega-Embed from a CDN, so opening it
needs internet access.

Layout

--sweep is required, and the layout mirrors it. An environment tab holds one
block of subplots per config_sweep entry, titled by the hyperparameters the entry
fixes to a single value. The subplots of a block are the combinations of the
hyperparameters the entry varies, and a subplot holds one curve per global_sweep
combination. Only the environments the sweep declares get a tab, unless some
entry declares none, in which case every environment in the data gets one.

A run is plotted when its whole configuration is one the sweep COMPOSES: the keys
an entry names, plus everything the config files it selects and
configs/default.yaml fill in under them. Agreeing with the keys the entry writes
down is not enough. A run goes to the block of the entry that composes its
configuration, and runs that no entry composes are reported and dropped.
Composing goes through Hydra, so this script needs hydra installed and
CONFIG_DIR readable.

Every row ends in an extra "all" subplot, pooling every run of that row. In the
violin modes it is the density over the means of every curve of the row; in the
curve and bar modes it is their average. It pools only the curves the curve
dropdowns leave on screen.

Controls

  Statistic     the statistic plotted. It has no "(all)", since statistics have
                different units.
  <curve key>   one dropdown per curve hyperparameter. "(all)" keeps every
                curve; a value keeps only the curves holding it.
  Seed          written under --with_seeds. "(all)" is the mean and its
                confidence band; a single seed is that run's own curve.
  Show          what a subplot draws, listed below.
  Smoothing     a slider over the half-width of a moving average applied to the
                curves: 0, 5, 10, 15 or 20 points on either side of each point.
                At 0 the curves are the raw values. Each tab keeps its own.
  Log scale     puts the y axis into a symlog. Each tab keeps its own.
  Same y-lim    puts every subplot of the tab on one y range, running from the
                lowest value drawn in it to the highest. It is taken over what is
                on screen, so it follows the statistic, the mode and the curve
                dropdowns. Each tab keeps its own.

Every other control is shared by the tabs that have it: a tab opens with the
value it was last changed to in another tab, or else the value the first tab
holding it opened with, when its own control offers that value.

Dragging pans the x axis and the wheel zooms it; with shift held, both act on the
y axis. Each block pans and zooms on its own, except for the y axis under "Same
y-lim", which every block shares.

Show modes

  Curves mean   the training curves themselves: the mean over seeds and its
                confidence band.
  Curves IQM    the interquartile mean over seeds at every point, with its 95%
                bootstrap interval. Written under --with_rliable. A point where
                any seed of the curve has no value is left out of it. With
                fewer than four seeds no seed is cut and the IQM is the mean;
                the interval is over resamples of those few seeds, so it takes
                few distinct values.
  AUC Bars      one bar per curve: the area under it divided by the training
                steps it covers, so the bar is in the units of the y axis and
                configurations trained for different lengths stay comparable.
  Time Bars     one bar per curve: the wall-clock minutes its runs took, averaged
                over its seeds. A run is timed once, whatever statistics it
                recorded, so these bars ignore the Statistic dropdown, which
                does not list `time`.
  Violin AUC    one violin per subplot: the density over the curves the subplot
  Violin max    pools, i.e. the global_sweep combinations, each scored by the
  Violin final  mean over its seeds -- with the quartile bar, the median and a
                dot per curve. The three differ only in what a run scores: the
                area under its curve, its best point, or its last. Under
                --all_seeds the violin, the quartile bar, the median and the
                dots are over every run, a dot per run.

Other tabs

These are tabs of their own, not modes of "Show". Each is written only when it
has something to draw.

"avg. AUC" is the AUC Bars mode with the environment averaged away, one
statistic at a time, in the same grid and colours as the environment tabs.

"rliable" (Agarwal et al., NeurIPS 2021), written under --with_rliable,
aggregates the runs of every environment with stratified-bootstrap intervals. It
scores every run by its final value or its area under the curve, chosen with the
"Type" dropdown, and normalizes each environment's scores by the lowest and
highest score of any run of that environment and statistic on the page. An
environment where every run has the same score cannot be normalized, and it is
left out with a warning. A configuration is one cell's curve, matched across
environments by its block, row, column and curve. The aggregates and the
profiles are drawn only for the configurations with runs in every environment,
and the probability of improvement of a pair is over the environments where both
configurations have runs. A configuration without runs in some environment gets
a warning naming them.

Environments holding different numbers of a configuration's runs are padded, and
each is weighed the same whatever its run count, except in the IQM, which pools
the runs. The tab shows the median, IQM, mean and optimality gap of each
configuration, the probability of improvement of every pair of configurations
within one sweep entry, and the performance profiles. The normalization is
relative to the runs on the page, so the estimates change when a configuration
is added or removed, and they are not comparable with plot_results.py's, which
normalizes by fixed bounds.

"parameters" regroups the same runs by one hyperparameter at a time, chosen from
a dropdown. A row of its grid is an environment and the last row pools them; a
column is one of the three scores (AUC, max, final); and a cell holds a violin
per value that hyperparameter takes, over the curves holding that value, each
scored by the mean over its seeds, with a dot per curve. Under --all_seeds the
violins are over every run, with a dot per run. Only runs whose sweep entry
varies the hyperparameter are counted; entries that fix it or do not declare it
are left out.

Options

--stats picks the statistics to plot. By default every statistic in the data is
plotted, which can make the HTML file very large.

--include and --exclude narrow the runs plotted.

--with_seeds adds the Seed dropdown and one curve per run, so the page holds
every run's points besides the means.

--all_seeds draws the violins of the violin modes and of the "parameters" tab
over every run.

--with_rliable adds the "Curves IQM" mode and the "rliable" tab, and
--rliable_reps sets the number of bootstrap replicates behind their intervals.

Example

    python interactive_curves.py -f data_example --sweep=example --stats train test value_loss
"""

import argparse
import itertools
import json
import os
from ast import literal_eval
from concurrent.futures import Future, ProcessPoolExecutor

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.utils.aggregate import (
    METRICS,
    aggregate_metrics,
    interval_estimates,
    iqm,
    performance_profile,
    probability_of_improvement_interval,
    stack_runs,
)
from src.utils.id import CONFIG_ID, decode_stat
from src.utils.matching import (
    assign_configs,
    is_null,
    load_config_group,
    null_mask,
    split_config_label,
    value_str,
)
from src.utils.misc import make_vprint, pool_workers
from src.utils.plot import (
    ALGO,
    ENV,
    ENV_ID,
    SEED,
    STEPS_STAT,
    TIME,
    SweepLayout,
    add_config_group_args,
    apply_filters,
    area_over_span,
    ci_bounds,
    declared_environments,
    html_page,
    hyperparameter_to_label,
    iter_cells,
    keep_composed_runs,
    keep_declared_environments,
    label_of,
    mask_of,
    records_of,
    series_of,
    swept_keys,
    value_strs,
    vega_field_name,
)
from src.utils.sweep import expand_sweep, load_sweep

parser = argparse.ArgumentParser()
parser.add_argument(
    "-f", "--folder",
    required=True,
    metavar="DIR",
    help="Data directory to read.",
)
parser.add_argument("--parquet", default="results.parquet")
add_config_group_args(parser)
parser.add_argument(
    "--stats",
    nargs="+",
    default=[],
    metavar="NAME",
    help="Statistics to plot, by name and in this order. Default: every statistic "
         "in the data.",
)
parser.add_argument(
    "--sweep",
    required=True,
    help="Sweep file in SWEEP_DIR (name without .yaml, or a path). It decides the "
         "layout: one block per config_sweep entry, and an axis per key it "
         "declares.",
)
parser.add_argument(
    "--include",
    nargs="+",
    default=[],
    metavar="KEY=VALUE",
    help="Keep only matching rows. Same KEY twice is OR, different KEYs are AND.",
)
parser.add_argument(
    "--exclude",
    nargs="+",
    default=[],
    metavar="KEY=VALUE",
    help="Drop matching rows.",
)
parser.add_argument(
    "--with_rliable",
    action="store_true",
    help="Add the rliable tab.",
)
parser.add_argument(
    "--rliable_reps",
    type=int,
    default=2000,
    help="Bootstrap replicates behind every interval of the rliable tab.",
)
parser.add_argument(
    "--all_seeds",
    action="store_true",
    help="Draw the violins, quartiles, medians and dots of the violin modes and "
         "the parameters tab over every run, a dot per run.",
)
parser.add_argument(
    "--with_seeds",
    action="store_true",
    help="Add the per-seed curves and the seed dropdown.",
)
parser.add_argument("-v", "--verbose", action="store_true")
args = parser.parse_args()

# Moving-average half-widths the slider offers, evenly spaced so it can step
# through them. A window covers 2 * span + 1 points, and 0 is the raw curve.
SMOOTH_SPANS = [0, 5, 10, 15, 20]

# One cell of the grid.
CELL_WIDTH = 160
CELL_HEIGHT = 120

# A facet header's `key=value, key=value` label as one line per pair. The split
# falls only before a `key=`, so a list or dict value keeps its own ", ".
HEADER_LINES = "split(datum.value, regexp(', (?=[A-Za-z0-9_.]+=)'))"

# What a subplot draws. Every filter and expression that names a mode names it
# from here: a mode spelled out twice is a mode that can be renamed in one place
# and quietly stop selecting anything in the other.
#
# The violin modes are told apart by their shared prefix rather than by being
# listed, since which score they take is the only thing that separates them.
VIOLIN_PREFIX = "Violin"
CURVES_MEAN = "Curves mean"
CURVES_IQM = "Curves IQM"
AUC_BARS = "AUC Bars"
TIME_BARS = "Time Bars"
VIOLIN_AUC = f"{VIOLIN_PREFIX} AUC"
VIOLIN_MAX = f"{VIOLIN_PREFIX} max"
VIOLIN_FINAL = f"{VIOLIN_PREFIX} final"
MODES = [
    CURVES_MEAN,
    *([CURVES_IQM] if args.with_rliable else []),
    AUC_BARS,
    TIME_BARS,
    VIOLIN_AUC,
    VIOLIN_MAX,
    VIOLIN_FINAL,
]

# The name of the column that pools a whole row.
ALL_COL = "all"
# What the pooled column is drawn in: one colour of its own, since it is not one
# of the curves the legend names but the average over all of them.
POOLED_COLOR = "#444444"
# A curve's legend label, one `name=value` per line: the label is split at each
# ", " followed by the next name and its "=", so a ", " inside a value stays.
LEGEND_LABEL_EXPR = "split(datum.label, regexp(', (?=[^,= ]+=)'))"

# The fields that tell the runs of a block's seed rows apart: the cell, the
# curve, the statistic and the run within the curve.
SEED_RUN_KEYS = ["_row", "_col", "_curve", "statistic", "_run"]

# TIME is where a run records how long it took: one number for the whole run, in
# seconds, which is why it cannot be a curve and gets a mode of its own.

# How many recorded times did not read as a finite number. Timing bars missing
# because the values did not decode look the same as bars missing because no run
# was timed, so the two cases are counted separately and reported.
unreadable_times = 0

# The process pool that bootstraps the rows of the "Curves IQM" mode while the
# curves are read (see rows_of), set by the main block under --with_rliable.
IQM_POOL = None

# The most (point, seed) values of a curve iqm_rows bootstraps in one call of
# interval_estimates, so the memory each worker of IQM_POOL takes is bounded
# however long the curve and however many its seeds.
IQM_CELLS_PER_SLICE = 2_000

# The curves whose seeds were scored over different numbers of points (see
# count_ragged). Nothing on the page shows it, so they are collected and
# reported. A set of curves rather than a count: rows_of runs once per
# (curve, statistic), and a curve ragged in four statistics is one ragged curve.
ragged_curves = set()


vprint = make_vprint(args.verbose)


def axes_of(block, row_vals, col_vals, curve_vals):
    """The three axes a curve sits on, as (hyperparameter columns, their values)
    pairs, so a caller can walk all of them the same way.

    Together they are what identifies a curve: everything the rows, columns and
    curves of this block vary. Callers that need one flat mapping of
    hyperparameter to value build it by updating over these three."""

    return (
        (block.row_params, row_vals),
        (block.col_params, col_vals),
        (curve_params, curve_vals),
    )


def iter_curves(cell):
    """Walk a cell's curves, yielding (index, values, rows) for each one that has
    runs behind it.

    The index is the curve's position among every combination the figure draws, not
    among the ones this cell happens to hold, so a curve keeps its colour and its
    place across cells and a cell missing one leaves a gap rather than shifting the
    rest along. The curve parameters are rendered by value_str once per cell (see
    value_strs)."""

    strs = value_strs(cell, curve_params)
    for i, curve_vals in enumerate(curve_combos):
        curve = cell[mask_of(cell, curve_params, curve_vals, strs)]
        if not curve.empty:
            yield i, curve_vals, curve


def rows_of(frame, stat):
    """The rows one curve contributes and the seeds behind them, as
    `(rows, seeds)`. `rows` maps a row kind, the `_kind` its rows carry, to a
    DataFrame of them: "agg", the mean and CI through the same ci_bounds the
    figures use; "iqm" under --with_rliable, a Future of IQM_POOL that resolves
    to the DataFrame of iqm_rows, possibly empty; "seed", one raw value per
    (seed, x) under --with_seeds; "auc", one area for the bars; and "violin",
    the scores of every run. A DataFrame kind with no row is left out, and
    `rows` is empty when the statistic does not decode as a curve.

    `seeds` is what actually became a curve, which is not what the frame holds:
    series_of drops a seed recorded twice and one whose curve has no finite
    point, and counting the frame's rows would report more seeds than the band
    was drawn from. It is returned rather than decoded again by the caller --
    decoding is the expensive part of this function.

    The values are the raw ones. Smoothing is a moving average over the points
    either side, which a Vega-Lite window transform does in the page -- carrying a
    copy of every curve per window would multiply the data instead."""

    decoded = series_of(frame, stat)
    if decoded is None:
        return {}, []
    series, x, _, seeds = decoded
    values = series.to_numpy(dtype=float)
    # `alive` is carried, not dropped: it is how many seeds still had a value at
    # that point. Where it is 1 the half-width is 0 and the band is drawn from a
    # single run, so it is kept per point and shown in the tooltip.
    mean, half, alive = ci_bounds(values.T)
    drawn = ~np.isnan(mean)
    rows = {
        "agg": pd.DataFrame({
            "x": x[drawn],
            "mean": mean[drawn],
            "ci_lo": (mean - half)[drawn],
            "ci_hi": (mean + half)[drawn],
            "alive": alive[drawn],
            "_kind": "agg",
        }),
    }
    if args.with_rliable:
        rows["iqm"] = IQM_POOL.submit(iqm_rows, values, x, args.rliable_reps)
    # `_run` is the column a run came from: two configurations of one curve can
    # share a seed number, and each run is drawn and smoothed as its own line.
    if args.with_seeds:
        run, point = np.nonzero(~np.isnan(values.T))
        seed_ids = np.array(
            [int(s) if s is not None and pd.notna(s) else None for s in seeds],
            dtype=object,
        )
        rows["seed"] = pd.DataFrame({
            "x": x[point],
            "value": values.T[run, point],
            "seed": seed_ids[run],
            "_run": run,
            "_kind": "seed",
        })
    # Scored once and used twice: the bar is the average of these, and the violin
    # is their density.
    scores = scores_of(series, x)
    count_ragged(frame, scores)
    # One row per curve for the bars: the same area the --auc figure draws, so the
    # two agree, and it is over every seed by construction.
    area = auc_of(scores)
    if area is not None:
        auc_mean, auc_half = area
        rows["auc"] = pd.DataFrame([{
            "auc": auc_mean,
            "auc_lo": auc_mean - auc_half,
            "auc_hi": auc_mean + auc_half,
            "_kind": "auc",
        }])
    # One row per run for the violins, holding the score. A violin is the density
    # over these, so it needs the runs themselves rather than the average of them
    # the bar carries.
    if scores:
        rows["violin"] = pd.DataFrame({
            **{
                k: [s[k] for s in scores]
                for k in scores[0] if not k.startswith("_")
            },
            "_run": np.arange(len(scores)),
            "_kind": "violin",
        })
    rows = {
        kind: part for kind, part in rows.items()
        if isinstance(part, Future) or len(part)
    }
    return rows, seeds


def iqm_rows(values, x, reps):
    """Return the rows of the "Curves IQM" mode for one curve as a DataFrame: the
    IQM over its seeds at every point, with its 95% bootstrap interval over
    `reps` replicates. `values` is the (points, seeds) array of the curve and
    `x` its steps.

    The bootstrap resamples whole runs, so every seed needs a value at every
    point it is taken at, and a point where any seed has none is left out. The
    points are bootstrapped in slices of at most IQM_CELLS_PER_SLICE values. The
    replicates depend only on the number of seeds, so every slice draws the same
    ones, and the intervals equal those of the whole curve bootstrapped at once."""

    kept = np.all(np.isfinite(values), axis=1)
    if not kept.any():
        return pd.DataFrame()
    # (points, seeds, one environment): the metrics reduce the last two axes.
    scores = values[kept][:, :, None]
    size = max(1, IQM_CELLS_PER_SLICE // scores.shape[1])
    parts = [
        interval_estimates(iqm, scores[start:start + size], reps=reps)
        for start in range(0, len(scores), size)
    ]
    point, lo, hi = (np.concatenate(p) for p in zip(*parts))
    return pd.DataFrame({
        "x": x[kept],
        "iqm": point,
        "iqm_lo": lo,
        "iqm_hi": hi,
        "_kind": "iqm",
    })


def scores_of(series, x):
    """The three scores of every seed of a curve, one dict per run.

    `score_auc` is the area under the curve over the recorded steps `x`, divided
    by the span it covers, which rewards getting there early as well as ending
    high;
    `score_final` is where it ended;
    `score_max` its best point.
    All three are carried, and the page picks between them -- they are three
    numbers per run against a curve's hundreds.

    `_n_finite`, which is how many points each was taken over, comes with them
    for count_ragged; it is stripped before the scores reach a row.

    Non-finite points are dropped rather than propagated: one inf anywhere in a
    curve would carry through the area and end up as an axis limit. A seed with no
    finite point at all scores nothing and is left out."""

    scores = []
    for values in series.to_numpy(dtype=float).T:
        finite = np.isfinite(values)
        if finite.any():
            values = values[finite]
            scores.append({
                "score_auc": area_over_span(values, x[finite]),
                "score_max": float(values.max()),
                "score_final": float(values[-1]),
                "_n_finite": int(len(values)),
            })
    return scores


def count_ragged(frame, scores):
    """Note a curve whose seeds were scored over different numbers of points.

    `score_auc` is taken over the points a seed HAS, so a seed that stopped
    early is scored over its own span rather than over the training run. That is
    not a like-for-like comparison with the seeds beside it -- a run still
    climbing when it died scores higher for having died -- and nothing on the
    page says it happened, so it is collected here and reported per environment.

    Noted by the runs the curve is drawn from, so a curve ragged in several
    statistics is counted once: it is one curve either way, and the report says
    curves."""

    if len({s["_n_finite"] for s in scores}) > 1:
        ragged_curves.add(tuple(frame.index))


def auc_of(scores):
    """Reduce a cell's seeds to one number and return (mean area under the curve,
    half-width of its 95% confidence interval), or None when no seed has a curve.

    `scores` is what scores_of returned for the cell. The area is the trapezoid
    rule over the recorded steps of the points a seed has, divided by the span
    they cover, so it comes out in the units of the y axis -- the average value
    over training rather than a number that grows with the number of steps. A
    seed that died early is scored over its own span (see count_ragged).

    Taken per seed and then averaged, so the interval says how much the seeds
    disagreed, the same thing the shaded band around the curves says."""

    per_seed = np.array([s["score_auc"] for s in scores])
    if not len(per_seed):
        return None
    mean, half, _alive = ci_bounds(per_seed.reshape(-1, 1))
    return float(mean[0]), float(half[0])


def time_of(frame):
    """The wall-clock row one curve contributes: the mean minutes its runs took
    and the half-width of the 95% interval over them, or None when nothing was
    timed.

    One row per curve, not per (curve, statistic): a run is timed once whatever
    it recorded, so the row carries no statistic and the bars drawn from it stay
    put as the statistic dropdown moves.

    Seeds are deduplicated the way series_of does it, for the same reason -- a
    (configuration, seed) recorded twice would count one run's time twice.

    A duration is read as a number the column already holds or as a JSON scalar
    encoding one, since the statistic block is written both ways. Anything else,
    a list among them, is counted as unreadable rather than guessed at: there is
    no reading of several numbers as one duration that is not an assumption."""

    global unreadable_times

    if TIME not in frame.columns:
        return None
    times = frame[TIME]
    if SEED in frame.columns:
        # Only among the rows that record one: duplicated counts two NaNs as the
        # same value, so runs recording no seed would collapse into one. A
        # recorded seed never equals a NaN one, so the rows recording no seed
        # leave the flags of the others unchanged.
        run_key = [CONFIG_ID, SEED] if CONFIG_ID in frame.columns else [SEED]
        seeded = frame[SEED].notna().to_numpy()
        duplicate = frame[run_key].duplicated().to_numpy()
        # The first row of each seeded run, then every row recording no seed.
        times = times.iloc[np.concatenate([
            np.flatnonzero(seeded & ~duplicate),
            np.flatnonzero(~seeded),
        ])]
    minutes = []
    for raw in times.dropna():
        decoded = decode_stat(raw)
        value = (
            float(decoded)
            if isinstance(decoded, (int, float, np.integer, np.floating))
            and not isinstance(decoded, bool)
            else None
        )
        if value is None or not np.isfinite(value):
            # One count for both: a value that did not parse and an infinity are
            # equally absent from the bars.
            unreadable_times += 1
        else:
            # Recorded in seconds, drawn in minutes: converted here, so the bar,
            # its interval and the floor under it are all in the same unit.
            minutes.append(value / 60.0)
    if not minutes:
        return None
    mean, half, _alive = ci_bounds(np.array(minutes).reshape(-1, 1))
    return {
        "time": float(mean[0]),
        "time_lo": float(mean[0] - half[0]),
        "time_hi": float(mean[0] + half[0]),
        "n_times": len(minutes),
        "_kind": "time",
    }


def declared_rows(df_env, env_stem):
    """Walk what the sweep declares for `env_stem`, yielding (configuration, its
    rows) for every combination, run or not.

    A configuration whose runs all failed has no row to be found by, so the walk
    goes over the sweep rather than over the data.

    A sweep may declare several environments while this is called once per
    environment, so combinations belonging to another environment are skipped.

    Rows are selected one value per key: a null goes through null_mask, a key
    the data has no column for constrains nothing, and any other value is
    compared through value_str. The declared columns are rendered once per call
    and each null mask is computed once per key."""

    configs = list(expand_sweep(global_sweep, sweep))
    strs = value_strs(
        df_env,
        list(dict.fromkeys(("hyperparameter", k) for hp in configs for k in hp)),
    )
    nulls = {}
    for hp in configs:
        if "environment" in hp and value_str(hp["environment"]) != env_stem:
            continue
        mask = pd.Series(True, index=df_env.index)
        for key, value in hp.items():
            col = ("hyperparameter", key)
            if is_null(value):
                if col not in nulls:
                    nulls[col] = null_mask(df_env, col)
                mask &= nulls[col]
            elif col in strs:
                mask &= strs[col] == value_str(value)
        yield hp, df_env[mask]


def seeds_of(frame):
    """Return the seeds present in `frame`, sorted and deduplicated, or an empty
    list when the data records no seed at all."""

    if SEED not in frame.columns:
        return []
    return sorted(int(s) for s in frame[SEED].dropna().unique())


def recap(env_stem, df_env):
    """Print which seeds are on disk per configuration.

    The configurations come from the sweep file, so one that never ran is listed
    with no seeds instead of being absent."""

    declared = list(declared_rows(df_env, env_stem))
    keys = [
        k for k in dict.fromkeys(k for hp, _ in declared for k in hp)
        if len({value_str(hp.get(k)) for hp, _ in declared}) > 1
    ]
    # A sweep declaring one configuration has no key to tell it from another, so
    # it is named by its environment rather than left as a blank row.
    rows = [
        (
            ", ".join(f"{LABELS[k]}={value_str(hp.get(k))}" for k in keys)
            or env_stem,
            seeds_of(sub),
        )
        for hp, sub in declared
    ]

    if not rows:
        return
    empty = sum(1 for _, seeds in rows if not seeds)
    width = max(len(label) for label, _ in rows) + 2
    num_width = len(str(len(rows))) + 2
    print(f"\n{len(rows)} configuration(s), {empty} with no run at all")
    print(f"{'':<{num_width}} {'Configuration':<{width}} Seeds found")
    print(f"{'-' * num_width} {'-' * width} {'-' * 20}")
    for i, (label, seeds) in enumerate(rows, 1):
        print(f"{'[' + str(i) + ']':<{num_width}} {label:<{width}} {seeds}")


# How a panel of this page is drawn, handed to plot.html_page and dropped into
# the shell it keeps (which defines `panels`, `views`, `embedInto` and `show`).
RENDER_JS = """
  // Which axis each panel is showing, and whether its cells share one y scale.
  // A scale's type and resolve are fixed when the spec is compiled, so the boxes
  // pick between specs rather than moving a signal.
  const logAxis = [];
  const sameY = [];

  // Everything the reader has chosen, carried across the re-embed so that ticking
  // the box changes the axis and nothing else. Read off the spec rather than
  // listed here: a panel has a dropdown per curve hyperparameter, and those are
  // named after the data, so a list written by hand drops exactly the ones the
  // reader was using.
  function carriedNames(i) {
    return (panels[i].spec.params || []).filter(p => p.bind).map(p => p.name);
  }

  function render(i, carry) {
    const spec = panels[i]['spec' + (logAxis[i] ? '_log' : '') + (sameY[i] ? '_same_y' : '')]
                 || panels[i].spec;
    // The alternative spec ships without rows; it shares the ones already here.
    if (!spec.datasets) { spec.datasets = panels[i].spec.datasets; }
    if (carry) {
      spec.params.forEach(p => {
        if (p.name in carry) { p.value = carry[p.name]; }
      });
    }
    return embedInto(i, spec).then(function (view) {
      // Undefined when the spec was rejected, and the shell has put the error
      // where the plots go, or when the tab was left while it was embedded.
      if (!view) { return; }
      // No alternative spec, no control: a panel with one axis would otherwise
      // offer a box that re-embeds the same chart.
      if (!panels[i].spec_log) { return; }
      const controls = document.getElementById('controls' + i);
      [[logAxis, 'Log scale'], [sameY, 'Same y-lim']].forEach(([state, text]) => {
        const label = document.createElement('label');
        const box = document.createElement('input');
        box.type = 'checkbox';
        box.checked = !!state[i];
        box.onchange = () => {
          state[i] = box.checked;
          const carried = {};
          carriedNames(i).forEach(name => {
            try { carried[name] = view.signal(name); } catch (e) {}
          });
          render(i, carried);
        };
        label.appendChild(box);
        label.appendChild(document.createTextNode(' ' + text));
        controls.appendChild(label);
      });
    });
  }
"""


def sorted_values(values):
    """Hyperparameter values in numeric order where they all are numbers, textual
    order otherwise -- the order every other axis of the page puts them in."""

    try:
        return sorted(values, key=float)
    except (TypeError, ValueError):
        return sorted(values, key=str)


def build_avg_auc_spec(rows, block_labels, curve_domain):
    """Build the panel that averages the AUC bars over the environments, and
    return it, or None when there is nothing to average.

    The environment tabs each answer "how did this configuration do here"; this
    one answers "how did it do overall", which is the number a table in a paper
    reports. The grid is the same, so a bar sits where its curve sat, in the same
    colour: only the environment dimension is gone, averaged away.

    The interval is the interval of the mean of the independent per-environment
    estimates, sqrt(sum(h_i ** 2)) / n for the n per-environment half-widths h_i,
    taken below and above the mean separately. It carries how much the SEEDS
    disagreed, not how much the environments did -- two environments of
    different difficulty would otherwise show as uncertainty about a
    configuration that is behaving consistently in both."""

    if not rows:
        return None
    frame = pd.DataFrame(rows)
    frame["_below2"] = (frame["auc"] - frame["auc_lo"]) ** 2
    frame["_above2"] = (frame["auc_hi"] - frame["auc"]) ** 2
    keys = ["statistic", "_block", "_row", "_col", "_curve", "_curve_i"]
    averaged = frame.groupby(keys, as_index=False).agg(
        auc=("auc", "mean"),
        below2=("_below2", "sum"),
        above2=("_above2", "sum"),
        n=("auc", "size"),
        n_envs=("_env", "nunique"),
    )
    averaged["auc_lo"] = averaged["auc"] - np.sqrt(averaged["below2"]) / averaged["n"]
    averaged["auc_hi"] = averaged["auc"] + np.sqrt(averaged["above2"]) / averaged["n"]
    averaged = averaged.drop(columns=["below2", "above2", "n"])

    # The same floor the per-environment bars stand on: 0, or below the lowest
    # interval when one reaches below 0, so a negative average stands beside its
    # neighbours.
    lowest = averaged.groupby("statistic")["auc_lo"].transform("min")
    averaged["auc_base"] = np.minimum(0.0, lowest - 0.1 * lowest.abs())

    statistics = sorted(averaged["statistic"].unique())
    # The pooled column goes last, as it does on the environment tabs.
    col_orders = {
        int(b): sorted(
            g["_col"].dropna().unique().tolist(),
            key=lambda c: (c == ALL_COL, str(c)),
        )
        for b, g in averaged.groupby("_block")
    }
    curve_labels = [
        c for _, c in sorted(
            {(int(i), c) for i, c in zip(averaged["_curve_i"], averaged["_curve"])}
        )
    ]

    def block_spec(index, label):
        return {
            "title": {"text": label, "anchor": "start", "frame": "group"},
            "transform": [{"filter": f"datum._block === {index}"}],
            "facet": {
                "row": {
                    "field": "_row",
                    "type": "nominal",
                    "title": None,
                    "header": {
                        "labelAngle": 0,
                        "labelAlign": "left",
                        "labelExpr": HEADER_LINES,
                    },
                },
                "column": {
                    "field": "_col",
                    "type": "nominal",
                    "title": None,
                    "sort": col_orders.get(index, "ascending"),
                    "header": {"labelExpr": HEADER_LINES},
                },
            },
            "spec": {
                "width": CELL_WIDTH,
                "height": CELL_HEIGHT,
                "transform": [{"filter": "datum.statistic === p_statistic"}],
                "layer": [
                    {
                        "mark": {
                            "type": "bar",
                            "stroke": "black",
                            "strokeWidth": 0.6,
                        },
                        "encoding": {
                            # Ordinal, not the training steps the per-environment
                            # bars stand in: an average over environments has no
                            # step axis to stand on, and the curve order is the
                            # only thing the position has to carry.
                            "x": {
                                "field": "_curve",
                                "type": "nominal",
                                "axis": None,
                                "sort": curve_labels,
                            },
                            "y": {
                                "field": "auc",
                                "type": "quantitative",
                                "title": None,
                                "scale": {"zero": False},
                            },
                            "y2": {"field": "auc_base"},
                            "color": {
                                "field": "_curve",
                                "type": "nominal",
                                "title": None,
                                "scale": {"domain": curve_domain},
                                "legend": {
                                    "values": curve_labels,
                                    "labelExpr": LEGEND_LABEL_EXPR,
                                },
                            },
                            "tooltip": [
                                {
                                    "field": "_curve",
                                    "type": "nominal",
                                    "title": "curve",
                                },
                                {
                                    "field": "auc",
                                    "type": "quantitative",
                                    "title": "mean area",
                                    "format": ".3f",
                                },
                                {
                                    "field": "n_envs",
                                    "type": "quantitative",
                                    "title": "environments",
                                },
                            ],
                        },
                    },
                    {
                        "mark": {"type": "rule", "strokeWidth": 0.8},
                        "encoding": {
                            "x": {
                                "field": "_curve",
                                "type": "nominal",
                                "axis": None,
                                "sort": curve_labels,
                            },
                            "y": {
                                "field": "auc_lo",
                                "type": "quantitative",
                                "title": None,
                            },
                            "y2": {"field": "auc_hi"},
                        },
                    },
                ],
            },
            "resolve": {"scale": {"y": "independent"}},
        }

    return {
        "$schema": "https://vega.github.io/schema/vega-lite/v5.json",
        "data": {
            "values": [
                {k: v for k, v in record.items() if v == v}
                for record in averaged.to_dict(orient="records")
            ]
        },
        "params": [{
            "name": "p_statistic",
            "value": statistics[0],
            "bind": {
                "input": "select",
                "options": statistics,
                "name": "Statistic: ",
            },
        }],
        "vconcat": [block_spec(i, label) for i, label in block_labels],
        # One legend for the whole tab, above the blocks and unabbreviated, as on
        # the environment tabs: at the side it is cut to the width of a column,
        # and these labels are whole configurations.
        "resolve": {"scale": {"color": "shared"}},
        "config": {
            "view": {"stroke": "#888"},
            "axis": {"grid": False},
            "legend": {"orient": "top", "labelLimit": 0, "symbolOpacity": 1},
        },
    }


RLIABLE_SCORES = {"score_final": "Final", "score_auc": "AUC"}
PROFILE_TAUS = np.linspace(0.0, 1.0, 51)


def common_envs(per_env_a, per_env_b):
    """Return the indices of the environments where both configurations have
    runs, given each one's runs per environment."""

    return [k for k, (a, b) in enumerate(zip(per_env_a, per_env_b)) if len(a) and len(b)]


def rliable_records(runs):
    """The rliable estimates of every (statistic, score) as three lists of
    records: the aggregate metrics per configuration, the probability of
    improvement per pair of configurations of one sweep entry, and the
    performance profile per configuration.

    Each environment's scores are min-max normalized over every run of that
    environment and statistic, so the normalized scores span [0, 1]; an
    environment where every run scored the same is left out, with a warning, and
    the environments each estimate is over are carried as `n_envs`. A
    configuration is (block, row, column, curve), and its aggregates and profile
    are over the remaining environments, written only for a configuration with
    runs in all of them; a configuration missing some of them gets a warning per
    score naming those environments. A probability of improvement is over the
    environments where both configurations of the pair have runs. Environments
    holding different numbers of runs are padded (see aggregate.stack_runs), not
    cut."""

    frame = pd.DataFrame(runs)
    keys = ["_block", "_row", "_col", "_curve"]
    agg_rows, poi_rows, profile_rows = [], [], []
    jobs = []

    def name_of(key, label, with_block=True):
        parts = [label] if with_block else []
        parts += [p for p in key[1:] if p.strip()]
        return " | ".join(parts) or label

    for stat, by_stat in frame.groupby("statistic", sort=True):
        for score, kind in RLIABLE_SCORES.items():
            low = by_stat.groupby("_env")[score].min()
            high = by_stat.groupby("_env")[score].max()
            envs = [e for e in low.index if high[e] > low[e]]
            flat = [e for e in low.index if e not in envs]
            if flat:
                print(
                    f"WARNING: rliable tab, {stat} ({kind}): every run scored the "
                    f"same in {flat}, which cannot be normalized and is left out."
                )
            if not envs:
                continue

            scores, per_envs, labels = {}, {}, {}
            for key, config in by_stat.groupby(keys, sort=False):
                per_env = [
                    (config.loc[config["_env"] == e, score].to_numpy(dtype=float)
                     - low[e]) / (high[e] - low[e])
                    for e in envs
                ]
                if not any(len(p) for p in per_env):
                    continue
                block_label = config["_block_label"].iloc[0] or f"entry {key[0] + 1}"
                missing = [e for e, p in zip(envs, per_env) if not len(p)]
                if missing:
                    print(
                        f"WARNING: rliable tab, {stat} ({kind}): "
                        f"{name_of(key, block_label)} has no runs in {missing}; "
                        f"it is left out of the aggregates and the profile, and "
                        f"its probabilities of improvement are over the "
                        f"environments each pair shares."
                    )
                else:
                    scores[key] = stack_runs(per_env)
                per_envs[key] = per_env
                labels[key] = block_label
            if not per_envs:
                continue
            pairs = [
                (a, b)
                for a, b in itertools.combinations(per_envs, 2)
                if a[0] == b[0] and common_envs(per_envs[a], per_envs[b])
            ]
            jobs.append((
                {"statistic": stat, "type": kind},
                scores,
                per_envs,
                labels,
                pairs,
            ))

    # Gathered first and computed after, so the bar knows how many estimates
    # there are: an aggregate and a profile per configuration, and one per pair.
    progress = tqdm(
        total=sum(2 * len(scores) + len(pairs) for _, scores, _, _, pairs in jobs),
        desc="rliable",
        unit="estimate",
    )
    for base, scores, per_envs, labels, pairs in jobs:
        for key, s in scores.items():
            point, lo, hi = interval_estimates(
                aggregate_metrics,
                s,
                reps=args.rliable_reps,
            )
            for k, metric in enumerate(METRICS):
                agg_rows.append({
                    **base,
                    "_part": "aggregate",
                    "metric": metric,
                    "config": name_of(key, labels[key]),
                    "_curve": key[3],
                    "value": float(point[k]),
                    "lo": float(lo[k]),
                    "hi": float(hi[k]),
                    "n_runs": int(np.isfinite(s).sum()),
                    "n_envs": s.shape[-1],
                })
            progress.update()

        for a, b in pairs:
            common = common_envs(per_envs[a], per_envs[b])
            value, lo, hi = probability_of_improvement_interval(
                stack_runs([per_envs[a][k] for k in common]),
                stack_runs([per_envs[b][k] for k in common]),
                reps=args.rliable_reps,
            )
            poi_rows.append({
                **base,
                "_part": "poi",
                "block": labels[a],
                "pair": f"{name_of(a, labels[a], False)} vs. "
                        f"{name_of(b, labels[b], False)}",
                "_curve": a[3],
                "value": float(value),
                "lo": float(lo),
                "hi": float(hi),
                "n_envs": len(common),
            })
            progress.update()

        for key, s in scores.items():
            profile, lo, hi = interval_estimates(
                lambda x: performance_profile(x, PROFILE_TAUS),
                s,
                reps=args.rliable_reps,
            )
            profile_rows += [
                {
                    **base,
                    "_part": "profile",
                    "config": name_of(key, labels[key]),
                    "block": labels[key],
                    "_block": int(key[0]),
                    "_row": key[1],
                    "_col": key[2],
                    "_curve": key[3],
                    "tau": float(tau),
                    "frac": float(profile[t]),
                    "lo": float(lo[t]),
                    "hi": float(hi[t]),
                    "n_envs": s.shape[-1],
                }
                for t, tau in enumerate(PROFILE_TAUS)
            ]
            progress.update()
    progress.close()
    return agg_rows, poi_rows, profile_rows


def build_rliable_spec(runs, curve_domain):
    """The rliable panel, or None when no configuration has runs. A "Statistic"
    and a "Type" dropdown pick what every chart of it shows: the aggregate
    metrics, one column per metric and a bar per
    configuration spanning its interval with a tick at the estimate; the
    probability of improvement, a row of pairs per sweep entry with a rule at
    0.5; and the performance profiles. Colours follow `curve_domain`, as on the
    other tabs."""

    if not runs:
        return None
    agg_rows, poi_rows, profile_rows = rliable_records(runs)
    if not agg_rows:
        return None
    statistics = sorted({r["statistic"] for r in agg_rows})
    # The y axes are ordered by a number each record carries, the position of its
    # configuration or pair in the order they were computed. Vega-Lite compiles a
    # sort LIST into one nested condition per value, and a list of a thousand
    # pairs is deep enough to overflow the browser's stack.
    for rows, field in ((agg_rows, "config"), (poi_rows, "pair")):
        order = {v: k for k, v in enumerate(dict.fromkeys(r[field] for r in rows))}
        for r in rows:
            r["_order"] = order[r[field]]
    by_order = {"field": "_order", "op": "min"}
    color = {
        "field": "_curve",
        "type": "nominal",
        "title": None,
        "scale": {"domain": curve_domain},
        "legend": {"labelExpr": LEGEND_LABEL_EXPR},
    }

    def interval_layers(y_field, y_sort, x_title):
        return [
            {
                "mark": {"type": "bar", "opacity": 0.75},
                "encoding": {
                    "y": {
                        "field": y_field,
                        "type": "nominal",
                        "title": None,
                        "sort": y_sort,
                        "axis": {"labelLimit": 0},
                    },
                    "x": {
                        "field": "lo",
                        "type": "quantitative",
                        "title": x_title,
                        "scale": {"zero": False},
                    },
                    "x2": {"field": "hi"},
                    "color": color,
                    "tooltip": [
                        {"field": y_field, "type": "nominal"},
                        {"field": "value", "type": "quantitative", "format": ".3f"},
                        {"field": "lo", "type": "quantitative", "format": ".3f"},
                        {"field": "hi", "type": "quantitative", "format": ".3f"},
                        {
                            "field": "n_envs",
                            "type": "quantitative",
                            "title": "environments",
                        },
                    ],
                },
            },
            {
                "mark": {
                    "type": "tick",
                    "color": "black",
                    "thickness": 2,
                    "orient": "vertical",
                },
                "encoding": {
                    "y": {"field": y_field, "type": "nominal", "sort": y_sort},
                    "x": {"field": "value", "type": "quantitative"},
                },
            },
        ]

    selected = "datum.statistic === p_statistic && datum.type === p_type"
    charts = [
        {
            "title": "Aggregate metrics (normalized score)",
            "transform": [
                {"filter": "datum._part === 'aggregate'"},
                {"filter": selected},
            ],
            "facet": {
                "column": {
                    "field": "metric",
                    "type": "nominal",
                    "title": None,
                    "sort": list(METRICS),
                    "header": {"labelPadding": 2},
                },
            },
            "spec": {
                "width": CELL_WIDTH,
                "height": {"step": 16},
                "layer": interval_layers("config", by_order, None),
            },
            "resolve": {"scale": {"x": "independent"}},
        },
    ]
    if poi_rows:
        charts.append({
            "title": "Probability of improvement P(X > Y)",
            "transform": [
                {"filter": "datum._part === 'poi'"},
                {"filter": selected},
            ],
            "facet": {
                "row": {
                    "field": "block",
                    "type": "nominal",
                    "title": None,
                    "header": {
                        "labelAngle": 0,
                        "labelAlign": "left",
                        "labelExpr": HEADER_LINES,
                    },
                },
            },
            "spec": {
                "width": 2 * CELL_WIDTH,
                "height": {"step": 16},
                "layer": [
                    *interval_layers("pair", by_order, None),
                    {
                        "mark": {"type": "rule", "strokeDash": [4, 3]},
                        "encoding": {"x": {"datum": 0.5}},
                    },
                ],
            },
            "resolve": {"scale": {"y": "independent"}},
        })
    # The grid of the environment tabs: a block per sweep entry, a subplot per
    # cell and a profile per curve, in the curve's colour.
    blocks = sorted({(r["_block"], r["block"]) for r in profile_rows})

    def profile_block(index, label):
        return {
            "title": {"text": label, "anchor": "start", "frame": "group"},
            "transform": [
                {"filter": "datum._part === 'profile'"},
                {"filter": selected},
                {"filter": f"datum._block === {index}"},
            ],
            "facet": {
                "row": {
                    "field": "_row",
                    "type": "nominal",
                    "title": None,
                    "header": {
                        "labelAngle": 0,
                        "labelAlign": "left",
                        "labelExpr": HEADER_LINES,
                    },
                },
                "column": {
                    "field": "_col",
                    "type": "nominal",
                    "title": None,
                    "header": {"labelExpr": HEADER_LINES},
                },
            },
            "spec": {
                "width": CELL_WIDTH,
                "height": CELL_HEIGHT,
                "layer": [
                    {
                        "mark": {"type": "area", "opacity": 0.2},
                        "encoding": {
                            "x": {"field": "tau", "type": "quantitative", "title": "τ"},
                            "y": {"field": "lo", "type": "quantitative"},
                            "y2": {"field": "hi"},
                            "color": color,
                        },
                    },
                    {
                        "mark": {"type": "line", "strokeWidth": 1.5},
                        "encoding": {
                            "x": {"field": "tau", "type": "quantitative", "title": "τ"},
                            "y": {
                                "field": "frac",
                                "type": "quantitative",
                                "title": "Fraction of runs > τ",
                                "scale": {"domain": [0, 1]},
                            },
                            "color": color,
                            "tooltip": [
                                {"field": "config", "type": "nominal"},
                                {
                                    "field": "tau",
                                    "type": "quantitative",
                                    "format": ".2f",
                                },
                                {
                                    "field": "frac",
                                    "type": "quantitative",
                                    "format": ".3f",
                                },
                                {
                                    "field": "n_envs",
                                    "type": "quantitative",
                                    "title": "environments",
                                },
                            ],
                        },
                    },
                ],
            },
        }

    charts.append({
        "title": "Performance profiles (normalized score)",
        "vconcat": [profile_block(index, label) for index, label in blocks],
    })

    return {
        "$schema": "https://vega.github.io/schema/vega-lite/v5.json",
        "data": {
            "values": [
                {k: v for k, v in record.items() if v == v}
                for record in agg_rows + poi_rows + profile_rows
            ]
        },
        "params": [
            {
                "name": "p_statistic",
                "value": statistics[0],
                "bind": {
                    "input": "select",
                    "options": statistics,
                    "name": "Statistic: ",
                },
            },
            {
                "name": "p_type",
                "value": RLIABLE_SCORES["score_final"],
                "bind": {
                    "input": "select",
                    "options": list(RLIABLE_SCORES.values()),
                    "name": "Type: ",
                },
            },
        ],
        "vconcat": charts,
        "spacing": 40,
        "resolve": {"scale": {"color": "shared"}},
        "config": {
            "view": {"stroke": "#888"},
            "axis": {"grid": False},
            "legend": {"orient": "top", "labelLimit": 0, "symbolOpacity": 1},
        },
    }


def build_param_spec(rows):
    """The last panel: one hyperparameter at a time, whatever varies under it.

    A row of the grid is an environment and the last row pools them; a column is
    one of the three scores; and a cell holds a violin per value the chosen
    hyperparameter takes. So it answers "does this setting matter, and the same
    way everywhere" in one picture, where the environment tabs answer it one
    environment and one sweep entry at a time.

    Only runs whose sweep entry VARIES the hyperparameter are in it (see where
    `param_rows` is filled). An entry that pins it is not evidence about it, and
    one that never declared it at all -- an algorithm the hyperparameter does not
    apply to, say -- would otherwise pile all its runs onto whichever value came
    first."""

    # A hyperparameter belongs in the dropdown only if the runs disagree about
    # it: one that came out the same everywhere is a single violin and nothing to
    # compare it with.
    reserved = (
        "_env",
        "statistic",
        "_unit",
        "_run",
        "score_auc",
        "score_max",
        "score_final",
    )
    candidates = {}
    for key in sorted({k for r in rows for k in r if k not in reserved}):
        values = sorted_values({r[key] for r in rows if key in r})
        if len(values) > 1:
            candidates[key] = values
    if not candidates:
        return None

    names = {k: vega_field_name(LABELS, k) for k in candidates}
    stats = sorted({r["statistic"] for r in rows})

    # One record per run, carrying the value and the slot it takes for every
    # hyperparameter it varies -- and nothing at all for the ones it does not, so
    # `_val` comes out null there and the run drops out.
    #
    # `_unit` numbers the curve a run belongs to, by its environment, block, row,
    # column and curve: a violin is over the mean of each curve's runs, with a
    # dot per curve.
    #
    # The jitter is computed here, from the golden-ratio sequence over `_unit`,
    # so a curve's runs share it: an expression using random() would re-scatter
    # the dots on every signal change. Under --all_seeds `_k` is the same
    # sequence over the records, a run's own offset.
    unit_index = {u: k for k, u in enumerate(dict.fromkeys(r["_unit"] for r in rows))}
    values = []
    for n, r in enumerate(rows):
        rec = {k: r[k] for k in reserved}
        rec["_unit"] = unit_index[r["_unit"]]
        rec["_j"] = ((rec["_unit"] * 0.6180339887498949) % 1.0) - 0.5
        if args.all_seeds:
            rec["_k"] = ((n * 0.6180339887498949) % 1.0) - 0.5
        for key, seen in candidates.items():
            if key in r:
                rec[f"hp_{names[key]}"] = r[key]
                rec[f"i_{names[key]}"] = seen.index(r[key])
        values.append(rec)
    # The pooled row is every run again under one name, so the last row of the
    # grid asks the question of the whole sweep.
    values += [{**rec, "_env": ALL_COL} for rec in values]

    def by_param(prefix):
        """The chosen hyperparameter's `prefix_` column, as a ternary over the
        candidates: one dropdown reaching one column per hyperparameter."""

        return " : ".join(
            f"p_param === '{names[k]}' ? datum.{prefix}_{names[k]}" for k in candidates
        ) + " : null"

    # Slots are shared across hyperparameters, so the tick labels are padded to
    # the widest list: a Vega expression that indexes past the end of a short one
    # would print "undefined" under the empty slots.
    widest = max(len(v) for v in candidates.values())
    ticks = " : ".join(
        f"p_param === '{names[k]}' ? {json.dumps(v + [''] * (widest - len(v)))}"
        for k, v in candidates.items()
    ) + " : []"
    x_enc = {
        "type": "quantitative",
        "title": None,
        "scale": {"zero": False},
        "axis": {
            "tickMinStep": 1,
            # Every value is labeled, however close its neighbours.
            "labelOverlap": False,
            "labelAngle": 0,
            "grid": False,
            "labelExpr": f"datum.value === floor(datum.value) && datum.value >= 0"
                         f" ? ({ticks})[datum.value] : ''",
        },
    }
    y_enc = {"type": "quantitative", "title": None, "scale": {"zero": False}}
    cell_width = min(460, max(180, 52 * widest))

    # Each curve's score: the mean over its runs, with how many runs it is over.
    # The violins, the quartiles and the dots are over these, or over the runs
    # themselves under --all_seeds.
    curve_mean = {
        "aggregate": [
            {"op": "mean", "field": "score", "as": "score"},
            {"op": "valid", "field": "score", "as": "_n"},
        ],
        "groupby": ["_env", "_score_kind", "_unit", "_i", "_j", "_val"],
    }
    violin_scores = [] if args.all_seeds else [curve_mean]
    if args.all_seeds:
        dot_transform = [{"calculate": "datum._i + 0.3 * datum._k", "as": "_dot_x"}]
        dot_tooltip = [
            {"field": "_val", "type": "nominal", "title": "value"},
            {
                "field": "score",
                "type": "quantitative",
                "title": "score",
                "format": ".3f",
            },
        ]
    else:
        dot_transform = [
            curve_mean,
            {"calculate": "datum._i + 0.3 * datum._j", "as": "_dot_x"},
        ]
        dot_tooltip = [
            {"field": "_val", "type": "nominal", "title": "value"},
            {
                "field": "score",
                "type": "quantitative",
                "title": "mean score",
                "format": ".3f",
            },
            {"field": "_n", "type": "quantitative", "title": "runs"},
        ]

    return {
        "$schema": "https://vega.github.io/schema/vega-lite/v5.json",
        "data": {"values": values},
        "params": [
            {
                "name": "p_param",
                "value": names[next(iter(candidates))],
                "bind": {
                    "input": "select",
                    "options": list(names.values()),
                    "name": "Hyperparameter: ",
                },
            },
            {
                "name": "p_statistic",
                "value": stats[0],
                "bind": {
                    "input": "select",
                    "options": stats,
                    "name": "Statistic: ",
                },
            },
        ],
        # Cut before the facet, not inside it: a run that does not vary the chosen
        # hyperparameter has no slot to be drawn in, so there is no cell to empty.
        "transform": [
            {"filter": "datum.statistic === p_statistic"},
            {"calculate": by_param("hp"), "as": "_val"},
            {"calculate": by_param("i"), "as": "_i"},
            {"filter": "datum._val != null"},
            {
                "fold": ["score_auc", "score_max", "score_final"],
                "as": ["_score_kind", "score"],
            },
        ],
        "facet": {
            "row": {
                "field": "_env",
                "type": "nominal",
                "sort": sorted(dict.fromkeys(r["_env"] for r in rows)) + [ALL_COL],
                "title": None,
                "header": {"labelAngle": 0, "labelAlign": "left"},
            },
            "column": {
                "field": "_score_kind",
                "type": "nominal",
                "title": None,
                "sort": ["score_auc", "score_max", "score_final"],
                "header": {
                    "labelExpr": "datum.value === 'score_auc' ? 'AUC'"
                                 " : datum.value === 'score_max'"
                                 " ? 'max' : 'final'",
                },
            },
        },
        "spec": {
            "width": cell_width,
            "height": CELL_HEIGHT,
            "layer": [
                # One violin per slot, each normalised by its own peak so a value
                # with two curves is as wide as one with twenty -- the shape is
                # the point, and the dots say how many there were.
                {
                    "transform": [
                        *violin_scores,
                        {
                            "density": "score",
                            "groupby": ["_i"],
                            "steps": 48,
                            "as": ["_v", "_d"],
                        },
                        {
                            "joinaggregate": [
                                {"op": "max", "field": "_d", "as": "_dmax"},
                            ],
                            "groupby": ["_i"],
                        },
                        {
                            "calculate": "datum._i - datum._d / datum._dmax * 0.4",
                            "as": "_x_lo",
                        },
                        {
                            "calculate": "datum._i + datum._d / datum._dmax * 0.4",
                            "as": "_x_hi",
                        },
                    ],
                    "mark": {
                        "type": "area",
                        "orient": "horizontal",
                        "opacity": 0.55,
                        "stroke": "#333",
                        "strokeWidth": 0.6,
                        "clip": True,
                    },
                    "encoding": {
                        "y": {"field": "_v", **y_enc},
                        "x": {"field": "_x_lo", **x_enc},
                        "x2": {"field": "_x_hi"},
                        "color": {"value": "#7f7f7f"},
                        # One path per slot. Without it the areas of two slots
                        # are one shape, drawn as a band of stripes across the
                        # cell -- an area mark joins whatever shares its colour.
                        "detail": {"field": "_i", "type": "nominal"},
                    },
                },
                # The quartiles and the median, as in the environment tabs.
                {
                    "transform": [
                        *violin_scores,
                        {
                            "aggregate": [
                                {"op": "q1", "field": "score", "as": "_q1"},
                                {"op": "q3", "field": "score", "as": "_q3"},
                                {"op": "median", "field": "score", "as": "_med"},
                            ],
                            "groupby": ["_i"],
                        },
                        {"calculate": "datum._i - 0.06", "as": "_m_lo"},
                        {"calculate": "datum._i + 0.06", "as": "_m_hi"},
                    ],
                    "layer": [
                        {
                            "mark": {
                                "type": "rule",
                                "strokeWidth": 2,
                                "color": "#d62728",
                                "clip": True,
                            },
                            "encoding": {
                                "y": {"field": "_q1", **y_enc},
                                "y2": {"field": "_q3"},
                                "x": {"field": "_i", **x_enc},
                            },
                        },
                        {
                            "mark": {
                                "type": "rule",
                                "strokeWidth": 3,
                                "color": "black",
                                "clip": True,
                            },
                            "encoding": {
                                "y": {"field": "_med", **y_enc},
                                "x": {"field": "_m_lo", **x_enc},
                                "x2": {"field": "_m_hi"},
                            },
                        },
                    ],
                },
                # The curve means themselves, or the runs under --all_seeds,
                # scattered across the slot.
                {
                    "transform": dot_transform,
                    "mark": {
                        "type": "point",
                        "filled": True,
                        "size": 14,
                        "opacity": 0.7,
                        "color": "white",
                        "stroke": "black",
                        "strokeWidth": 0.6,
                        "clip": True,
                    },
                    "encoding": {
                        "y": {"field": "score", **y_enc},
                        "x": {"field": "_dot_x", **x_enc},
                        "tooltip": dot_tooltip,
                    },
                },
            ],
        },
        "resolve": {"scale": {"y": "independent"}},
        "config": {"view": {"stroke": "#ccc"}, "axisY": {"minExtent": 30}},
    }


def seed_groups(frame):
    """Return the seed rows in `frame` as the groups of html_page's grouped form,
    one per run of a curve and statistic. A group's `fields` are the fields its
    rows share, without the missing ones (see records_of), and its columns are
    `x` and `value`, with null for a value that is not finite."""

    if frame.empty:
        return []
    shared = [c for c in frame.columns if c not in ("x", "value")]
    run_of = frame.groupby(SEED_RUN_KEYS, sort=False, dropna=False).ngroup().to_numpy()
    order = np.argsort(run_of, kind="stable")
    starts = np.flatnonzero(np.diff(run_of[order], prepend=-1))
    fields = records_of(frame[shared].iloc[order[starts]])
    x = frame["x"].to_numpy()[order]
    value = frame["value"].to_numpy(dtype=float)[order]
    value = np.where(np.isfinite(value), value, None)
    bounds = [*starts, len(order)]
    return [
        {
            "fields": fields[k],
            "columns": {
                "x": x[bounds[k]:bounds[k + 1]].tolist(),
                "value": value[bounds[k]:bounds[k + 1]].tolist(),
            },
        }
        for k in range(len(starts))
    ]


def panel_data(long_df, filter_fields, block_labels):
    """Return what the spec of one environment's panel reads from its rows, as a
    dict. build_spec takes it, and the four variants of a panel (log axis, same
    y-lim) share one.

    `filter_fields` and `block_labels` are build_spec's. The keys are `seeds`,
    the seeds the rows record; `curve_labels`, the curves the legend lists;
    `col_orders`, the column order of each block; `spans`, the (first, last)
    step of each statistic; `n_slots`, the number of bar slots in a cell;
    `options`, the values of each filter field; `symlog_constant`, the
    threshold of the log axis, or None when no field has one; and `datasets`,
    the rows of each block under the name `block_<index>`, in html_page's
    grouped form when the block has seed rows."""

    # An extra column at the end of every row, holding that row's runs over
    # again: one violin per configuration says how each did, and this one says
    # how the row did.
    #
    # A violin row's `_unit_i` numbers the curve it belongs to by its block, row,
    # column and curve, so its runs are averaged together in the pooled column
    # too, where curves of different columns share a name.
    violin = long_df["_kind"] == "violin"
    units = long_df.loc[violin, ["_block", "_row", "_col", "_curve"]]
    long_df = long_df.assign(
        _unit_i=units.groupby(list(units.columns), sort=False, dropna=False).ngroup(),
    )

    # The violins are copied into the pooled column here. A violin is over the
    # mean of each curve's runs, so the runs have to be here to be averaged. The
    # curve, area and timing rows are copied in the page (see block_spec).
    pooled = long_df[long_df["_kind"] == "violin"].assign(_col=ALL_COL)
    long_df = pd.concat([long_df, pooled], ignore_index=True)

    # Under --all_seeds a violin row's `_run_i` numbers it among every violin row,
    # pooled copies included, and its dot's offset is taken over that number.
    if args.all_seeds:
        violin = long_df["_kind"] == "violin"
        long_df.loc[violin, "_run_i"] = np.arange(violin.sum())

    # Plain ints: the seeds reach the spec through json.dumps, which has no
    # encoder for numpy scalars.
    recorded_seeds = long_df.get("seed", pd.Series(dtype=float)).dropna().unique()
    seeds = sorted({int(s) for s in recorded_seeds})

    # The colour scale is told its domain rather than left to read it off the
    # data. In Violins mode nothing on screen is coloured by curve, and a colour
    # scale whose every source is filtered out leaves an empty legend that takes
    # the layout to infinity with it. It also pins a curve to one colour in every
    # mode and every block, however few of them a block draws.
    #
    # The domain is `curve_domain`, every environment's curves, so a curve is one
    # colour on every tab. The legend lists only this environment's, in
    # `_curve_i` order: the order the bars stand in, which it should read left
    # to right with.
    curve_labels = [
        c for _, c in sorted({
            (int(i), c)
            for i, c in zip(long_df["_curve_i"], long_df["_curve"])
            if pd.notna(i) and pd.notna(c)
        })
    ]

    # The pooled column goes last; the rest keep the alphabetical order the facet
    # would have given them on its own. It is listed for every block, since the
    # rows the page copies into it are not in the data.
    col_orders = {
        int(b): sorted(
            set(g["_col"].dropna().unique().tolist()) | {ALL_COL},
            key=lambda c: (c == ALL_COL, str(c)),
        )
        for b, g in long_df.groupby("_block")
    }

    # Every mode is drawn on the curves' x scale: a scale-bound zoom cannot
    # live on a channel that resolves independently, so the bars, the timing bars
    # and the violins cannot have an x scale of their own. A shared scale takes
    # its domain from whatever is on screen, which would be a different domain
    # per mode and per block -- and one the zoom pins to the training steps the
    # moment the view is dragged. So the bars, the timing bars and the violins
    # are placed IN training steps, across the run they summarise, and two
    # invisible points per block hold the domain at exactly that span whichever
    # mode is showing.
    #
    # The span runs from the first step the statistic is recorded at to the
    # last, and is taken per statistic: one first recorded after the run's first
    # logged step starts later than the others. The anchors carry their
    # statistic and the positions below read the statistic dropdown, so the
    # domain and everything placed in it follow the statistic on screen.
    curve_x = long_df[long_df["x"].notna() & long_df["statistic"].notna()]
    spans = {}
    for stat, g in curve_x.groupby("statistic"):
        lo, hi = float(g["x"].min()), float(g["x"].max())
        spans[stat] = (lo, hi if hi > lo else lo + 1.0)
    first_cell = long_df.groupby("_block")[["_row", "_col"]].first()
    anchors = [
        {"_block": int(b), "_row": row, "_col": col, "_anchor": 1, "statistic": stat, "x": x}
        for b, (row, col) in first_cell.iterrows()
        for stat, span in spans.items()
        for x in span
    ]
    # The span is cut into one slot per curve INDEX rather than per curve present,
    # so a cell missing a curve leaves a gap instead of shifting the rest along,
    # and every block puts the same curve in the same place. A bar is 80% of its
    # slot: wide enough to read, never wide enough to touch its neighbour.
    n_slots = int(long_df["_curve_i"].max()) + 2

    options = {
        field: sorted(long_df[field].dropna().unique().tolist(), key=str)
        for field, _ in filter_fields
    }

    # The log axis is a symlog: linear within `constant` of zero, logarithmic
    # beyond it (see build_spec).
    #
    # The constant is where the changeover sits. Small values are the ones a log
    # axis is for, so it is the 10th percentile of the non-zero magnitudes in the
    # panel -- big enough to keep the noise around zero from filling the axis,
    # small enough to leave the decades above it spread out.
    #
    # One constant for the panel, not one per statistic: the scale is compiled
    # into the spec, and the statistic is a dropdown that moves under it. A panel
    # whose statistics differ by orders of magnitude gets a changeover that suits
    # whichever of them dominates the tenth percentile.
    def symlog_constant(values):
        """The threshold a symlog axis stays linear within, from the data itself,
        or 1 when the statistic has nothing to go on."""

        magnitudes = np.abs(values[np.isfinite(values) & (values != 0)])
        if not magnitudes.size:
            return 1.0
        return float(max(np.percentile(magnitudes, 10), np.finfo(float).tiny))

    # Minutes and the units of the statistic on one scale: the layers of a cell
    # share it, so the constant cannot differ per mode. The changeover is taken
    # per field and the smaller of them kept, rather than over the two poured
    # together: a curve contributes a point per step and a timing row contributes
    # one, so a pooled percentile would be the curves' alone and the timing bars
    # would sit in whatever part of the axis was left. The smaller constant leaves
    # both sets of magnitudes above it.
    constants = [
        symlog_constant(long_df[f].to_numpy(dtype=float))
        for f in ("mean", "time") if f in long_df
    ]

    # A row is an aggregate, a seed's curve, an area, or a timing, and each
    # carries only its own fields -- so every row would be written with a NaN in
    # the fields of the others, about 60% of the page here, and an object no JSON
    # parser will read. records_of leaves out the fields a row holds a null or
    # NaN in, which Vega reads as invalid, the same as a NaN.
    #
    # One dataset per block, which the block names as its data, so a block reads
    # its own rows only. Under --with_seeds the dataset is in html_page's grouped
    # form: the seed rows of one run share every field but `x` and `value`, so a
    # run is one group holding those two as columns (see seed_groups).
    block_rows = {index: [] for index, _ in block_labels}
    block_groups = {index: [] for index, _ in block_labels}
    for index, rows in long_df.groupby("_block"):
        seeded = (rows["_kind"] == "seed").to_numpy()
        block_rows[int(index)] = records_of(rows[~seeded])
        block_groups[int(index)] = seed_groups(rows[seeded])
    for anchor in anchors:
        block_rows[anchor["_block"]].append(anchor)
    datasets = {
        f"block_{index}": (
            {"rows": block_rows[index], "groups": block_groups[index]}
            if block_groups[index] else block_rows[index]
        )
        for index, _ in block_labels
    }

    return {
        "seeds": seeds,
        "curve_labels": curve_labels,
        "col_orders": col_orders,
        "spans": spans,
        "n_slots": n_slots,
        "options": options,
        "symlog_constant": min(constants) if constants else None,
        "datasets": datasets,
    }


def build_spec(
    panel,
    filter_fields,
    block_labels,
    curve_domain,
    log_axis=False,
    same_y=False,
):
    """Vega-Lite spec: one dropdown-bound param per filter field, combined into
    one expression applied inside the layer marks. Filtering before the facet
    would delete whole columns from the grid instead of emptying cells.

    `panel` is what panel_data returned for the environment's rows.

    `block_labels` is [(sweep entry index, its label)]. The index is what a row
    carries in `_block`, and it is the entry's own number rather than the block's
    place in the list -- an entry with no runs in this environment leaves no
    block, and the numbers have to mean the same thing in every environment.

    `curve_domain` is every curve of every environment, in the order the colour
    scheme is handed out in, so a curve is one colour on every tab."""

    seeds = panel["seeds"]
    curve_labels = panel["curve_labels"]
    col_orders = panel["col_orders"]
    spans = panel["spans"]

    # The start and the length of the span of the statistic on screen, as
    # expressions.
    x_lo = f"{json.dumps({s: lo for s, (lo, _) in spans.items()})}[p_statistic]"
    x_len = f"{json.dumps({s: hi - lo for s, (lo, hi) in spans.items()})}[p_statistic]"
    # Neither zero nor rounded out to a nice number: the domain is the span the
    # anchors hold.
    x_scale = {"zero": False, "nice": False}

    bar_step = f"({x_len}) / {panel['n_slots']}"

    def bar_at(side):
        """The x of a bar's left edge, middle or right edge, as an expression."""

        return f"({x_lo}) + {bar_step} * (datum._curve_i + 1 + {side * 0.4})"

    # The violin stands in the middle of the same span, four fifths of it wide at
    # its widest, with the quartile box on its centre line.
    v_mid = f"(({x_lo}) + ({x_len}) / 2)"
    v_half = f"0.4 * ({x_len})"
    # The curve means are scattered across the middle of it rather than stacked
    # on the centre line, so curves that scored alike stay countable. The offsets
    # are the golden-ratio sequence over the curve's `_unit_i`, or over the run's
    # `_run_i` under --all_seeds, rather than random(): a Vega expression is
    # re-evaluated on every signal change, and dots that jump when a dropdown
    # moves read as new data.
    dot_index = "_run_i" if args.all_seeds else "_unit_i"
    jitter = (
        f"{v_mid} + 0.3 * ({x_len}) * ((((datum.{dot_index})"
        f" * 0.6180339887498949) % 1) - 0.5)"
    )

    def labeled(options):
        """What a dropdown shows for its options: the value 'All', which the
        filters compare against, reads "(all)"."""

        return ["(all)" if o == "All" else str(o) for o in options]

    seed_options = ["All"] + seeds
    # 'All' is every seed at once, which is the mean and its confidence band; one
    # seed is that run's own curve. Without --with_seeds the parameter stays at
    # 'All' with no dropdown, since the filters read it.
    params = [{"name": "p_seed", "value": "All"}]
    if args.with_seeds:
        params[0]["bind"] = {
            "input": "select",
            "options": seed_options,
            "labels": labeled(seed_options),
            "name": "Seed: ",
        }
    terms = []
    for field, name in filter_fields:
        options = panel["options"][field]
        # No 'All' for the statistic: mixing units in one chart is meaningless.
        if field != "statistic":
            options = ["All"] + options
        params.append({
            "name": f"p_{field}",
            "value": options[0] if options else "",
            "bind": {
                "input": "select",
                "options": options,
                "labels": labeled(options),
                "name": f"{name[:1].upper()}{name[1:]}: ",
            },
        })
        terms.append(
            f"datum.{field} === p_{field}" if field == "statistic"
            else f"(p_{field} === 'All' || datum.{field} === p_{field})"
        )
    params.append({
        "name": "p_mode",
        "value": MODES[0],
        "bind": {"input": "select", "options": MODES, "name": "Show: "},
    })
    params.append({
        "name": "p_smooth",
        "value": 0,
        "bind": {
            "input": "range",
            "min": SMOOTH_SPANS[0],
            "max": SMOOTH_SPANS[-1],
            "step": SMOOTH_SPANS[1] - SMOOTH_SPANS[0],
            "name": "Smoothing: ",
        },
    })
    shared = " && ".join(terms)
    # The curve, area and timing rows reach the pooled column as copies (see
    # block_spec). The cells' own layers leave the copies out, and the pooled
    # layers take only them.
    own = f"datum._col !== '{ALL_COL}'"
    copy = f"datum._col === '{ALL_COL}'"
    # The modes are alternatives, not overlays: a cell draws whichever the "Show"
    # dropdown is on, and every layer of the others filters to nothing.
    agg_filter = (
        f"p_mode === '{CURVES_MEAN}' && p_seed === 'All' && datum._kind === 'agg' "
        f"&& {own} && ({shared})"
    )
    iqm_filter = (
        f"p_mode === '{CURVES_IQM}' && p_seed === 'All' && datum._kind === 'iqm' "
        f"&& {own} && ({shared})"
    )
    # Either curve mode draws a single seed's own curve when one is picked: a
    # mean or an IQM over one run is that run.
    curve_mode = f"(p_mode === '{CURVES_MEAN}' || p_mode === '{CURVES_IQM}')"
    seed_filter = (
        f"{curve_mode} && p_seed !== 'All' && datum._kind === 'seed' "
        f"&& datum.seed === p_seed && ({shared})"
    )
    # The area is taken over every seed, so it is the same bar whichever seed the
    # dropdown is on -- it answers a question about the configuration, not a run.
    # Named by MODES, not spelled out again: a mode renamed there and not here
    # filters to nothing, and an empty cell is all it says about itself.
    auc_filter = (
        f"p_mode === '{AUC_BARS}' && datum._kind === 'auc' && {own} && ({shared})"
    )
    # The pooled column's own two: the copies of the row's curves and areas that
    # pass the same dropdowns as the cells beside it, averaged in the page. The
    # curve copies follow the curve mode and ignore the seed dropdown.
    agg_all_filter = (
        f"{copy} && ((p_mode === '{CURVES_MEAN}' && datum._kind === 'agg')"
        f" || (p_mode === '{CURVES_IQM}' && datum._kind === 'iqm'))"
        f" && ({shared})"
    )
    auc_all_filter = (
        f"{copy} && p_mode === '{AUC_BARS}' && datum._kind === 'auc' && ({shared})"
    )
    # A run is timed once, whatever it recorded, so a timing row carries no
    # statistic: it reads the curve dropdowns and not that one. Filtered on the
    # statistic it would read `undefined === <value>` and empty every cell.
    curve_shared = " && ".join(
        term for (field, _), term in zip(filter_fields, terms) if field != "statistic"
    ) or "true"
    time_filter = (
        f"p_mode === '{TIME_BARS}' && datum._kind === 'time' && {own}"
        f" && ({curve_shared})"
    )
    time_all_filter = (
        f"{copy} && p_mode === '{TIME_BARS}' && datum._kind === 'time'"
        f" && ({curve_shared})"
    )
    # Every run, seeds included, which is what each curve's mean is taken over --
    # so the seed dropdown does not narrow it either.
    # `(p_mode || '')`, not `p_mode`: a select binding is momentarily null while
    # the dropdown changes, and indexof() of null throws -- which aborts the
    # dataflow in the middle of the update and leaves the cells it had not
    # reached empty until something else redraws them.
    violin_filter = (
        f"indexof(p_mode || '', '{VIOLIN_PREFIX}') === 0"
        f" && datum._kind === 'violin' && ({shared})"
    )
    # Which of the three numbers a run carries the violin is of. Picked in the
    # page rather than at build time: three scalars per run cost little next to
    # the curve they came from, and the mode is a dropdown.
    # Named by MODES like the filters: a mode that fell through to score_auc would
    # draw a plausible violin of the wrong number. All three are spelled out and
    # the fallthrough is null, so a mode renamed there and not here leaves the
    # cell empty instead.
    pick_score = [
        {
            "calculate": (
                f"p_mode === '{VIOLIN_AUC}' ? datum.score_auc"
                f" : p_mode === '{VIOLIN_MAX}' ? datum.score_max"
                f" : p_mode === '{VIOLIN_FINAL}' ? datum.score_final"
                f" : null"
            ),
            "as": "score",
        }
    ]
    # Each curve's score: the mean over its runs, with how many runs it is over.
    curve_means = [
        *pick_score,
        {
            "aggregate": [
                {"op": "mean", "field": "score", "as": "score"},
                {"op": "valid", "field": "score", "as": "_n"},
            ],
            "groupby": ["_unit_i", "_curve"],
        },
    ]
    # What the violins, the quartiles and the dots are over: the curve means, or
    # every run under --all_seeds.
    violin_scores = pick_score if args.all_seeds else curve_means

    # A scale's `type` is the one thing a Vega-Lite param cannot drive, so the log
    # axis is the values put into log space and the ticks labeled back out of it.
    #
    # A symlog axis: linear within `constant` of zero, logarithmic beyond it.
    # That is what a log scale means for data that goes negative -- it is
    # increasing everywhere, it puts zero at zero, and it never sends two values
    # to the same place, none of which is true of sign(y) * log(|y|), which folds
    # everything inside (-1, 1) onto the wrong side and drops zero entirely.
    #
    # Vega draws it, so the ticks and labels are its own: no transform in the
    # data, no expression to invert them, and the tooltips read the same numbers
    # as the axis. The cost is that a scale's `type` is the one thing a param
    # cannot drive, so the toggle rebuilds the spec and re-embeds it (see render
    # in RENDER_JS) rather than flipping a signal.
    #
    # The constant comes from the rows, in panel_data.
    y_scale = {"zero": False}
    if log_axis and panel["symlog_constant"] is not None:
        y_scale["type"] = "symlog"
        y_scale["constant"] = panel["symlog_constant"]
    y_axis = {
        # Minutes in the timing mode and the statistic's own units everywhere
        # else. Nothing else on the cell says which, and the two are not
        # comparable numbers.
        #
        # A space rather than nothing in the other modes: a title that appears and
        # disappears takes its band of the gutter with it, and every cell of the
        # tab would shift sideways as the mode changed. This one is always drawn
        # and carries text only in the timing mode.
        #
        # It is also the only title on the channel -- the y encodings carry none
        # of their own -- since a field definition's `title` and an axis's set
        # the same thing and only one of them is read.
        "title": {"expr": f"p_mode === '{TIME_BARS}' ? 'minutes' : ' '"},
    }
    # "Same y-lim": one y scale for every cell of every block, so its domain runs
    # from the lowest configuration to the highest.
    y_resolve = "shared" if same_y else "independent"

    def layer(filt, mark, y, tooltip=None, smooth=False, calc=(), **encoding):
        """Return one mark's layer. `filt` is its filter expression, or None for a
        mark inside a group whose parent filters (see `group`)."""

        fields = [y] + ([encoding["y2"]["field"]] if "y2" in encoding else [])
        transforms = [{"filter": filt}] if filt else []
        if smooth:
            # The moving average, computed in the page over the `p_smooth` points
            # either side rather than carried in the data; at 0 it is the raw
            # curve. Each field is averaged into `_smooth_<field>`, which the
            # encoding and the tooltip read: the window runs again on the same
            # rows whenever the slider moves, and reads its input fields as they
            # are, unsmoothed. Grouping by curve and run keeps one run's window
            # off its neighbours.
            transforms.append({
                "window": [
                    {"op": "mean", "field": f, "as": f"_smooth_{f}"} for f in fields
                ],
                "frame": [{"signal": "-p_smooth"}, {"signal": "p_smooth"}],
                "sort": [{"field": "x"}],
                "groupby": ["_curve", "_run"],
            })
            y = f"_smooth_{y}"
            if "y2" in encoding:
                encoding["y2"] = {
                    **encoding["y2"],
                    "field": f"_smooth_{encoding['y2']['field']}",
                }
            if tooltip:
                tooltip = [
                    {
                        **t,
                        "field": f"_smooth_{t['field']}",
                        "title": t.get("title", t["field"]),
                    }
                    if t["field"] in fields else t
                    for t in tooltip
                ]
        calcs = list(calc)
        enc = {
            # Bars and violins are placed in training steps too, but at positions
            # that mean nothing as a number, so the axis reads only for the
            # curves. Blanked rather than dropped: an axis appearing and
            # disappearing would resize the cell under the pointer.
            "x": {
                "field": "x",
                "type": "quantitative",
                "title": "Training steps",
                "scale": x_scale,
                "axis": {
                    "labelExpr": f"{curve_mode} ? datum.label : ''",
                },
            },
            "y": {
                "field": y,
                "type": "quantitative",
                "scale": y_scale,
                "axis": y_axis,
            },
            "color": {
                "field": "_curve",
                "type": "nominal",
                "title": None,
                "scale": {"domain": curve_domain},
                "legend": {"values": curve_labels, "labelExpr": LEGEND_LABEL_EXPR},
            },
            **encoding,
        }
        if tooltip:
            enc["tooltip"] = tooltip
        return {"transform": [*transforms, *calcs], "mark": mark, "encoding": enc}

    def tooltip(*fields):
        """A tooltip list from (field, type, extra keys) triples."""

        return [{"field": f, "type": t, **rest} for f, t, rest in fields]

    def group(filt, *layers):
        """Return `layers` under a parent layer that filters on `filt` and does
        nothing else.

        Vega copies every row a dataset receives from its source when one of the
        dataset's transforms adds or overwrites a field, before any filter of its
        own runs. A parent that only filters is a dataset that copies nothing,
        and the layers under it copy only the rows it passes."""

        return {"transform": [{"filter": filt}], "layer": list(layers)}

    # The rows any layer can draw under the "Show" mode and the statistic on
    # screen, and the anchors (see below), which every mode reads. Every layer of
    # a cell sits under one parent filtering on this (see `group`), so the rows of
    # the other modes and of the other statistic are never copied. A timing row
    # carries no statistic (see `time_filter`). A seed row passes only for the
    # seed on screen, since "(all)" draws the mean.
    mode_rows = (
        "datum._anchor === 1 || ("
        "(datum._kind === 'time' || datum.statistic === p_statistic) && ("
        f"({curve_mode} && (indexof(['agg', 'iqm'], datum._kind) >= 0"
        " || (datum._kind === 'seed' && datum.seed === p_seed)))"
        f" || (p_mode === '{AUC_BARS}' && datum._kind === 'auc')"
        f" || (p_mode === '{TIME_BARS}' && datum._kind === 'time')"
        f" || (indexof(p_mode || '', '{VIOLIN_PREFIX}') === 0"
        " && datum._kind === 'violin')"
        "))"
    )

    def pooled_average(value, lo, hi, groupby, keep=()):
        """Return the transforms that average the rows reaching a pooled cell into
        one per `groupby` value. `value` becomes the mean of their values, and
        `lo` and `hi` the interval of the mean of independent estimates,
        sqrt(sum(h_i ** 2)) / n for the n half-widths h_i, taken below and above
        the mean separately. `n_curves` is how many rows each mean is over, and
        each field of `keep` carries its lowest value through."""

        return [
            {"calculate": f"pow(datum.{value} - datum.{lo}, 2)", "as": "_lo2"},
            {"calculate": f"pow(datum.{hi} - datum.{value}, 2)", "as": "_hi2"},
            {
                # The facet adds its own fields to the groupby, so the average is
                # per cell.
                "aggregate": [
                    {"op": "mean", "field": value, "as": value},
                    {"op": "sum", "field": "_lo2", "as": "_lo2"},
                    {"op": "sum", "field": "_hi2", "as": "_hi2"},
                    {"op": "valid", "field": value, "as": "n_curves"},
                    *[{"op": "min", "field": f, "as": f} for f in keep],
                ],
                "groupby": list(groupby),
            },
            {
                "calculate": f"datum.{value} - sqrt(datum._lo2) / datum.n_curves",
                "as": lo,
            },
            {
                "calculate": f"datum.{value} + sqrt(datum._hi2) / datum.n_curves",
                "as": hi,
            },
        ]

    def curve_layers(index):
        """The band, the mean and the per-seed lines, smoothed over the window
        the slider is on.

        The zoom bindings ride on the mean line and only there: every layer they
        sit on instantiates them, and two instances collide on the signal names
        Vega gives them. Scales are shared within a block, so a block moves as a
        whole and blocks move independently of each other."""

        line = layer(
            None,
            {"type": "line", "clip": True},
            "mean",
            tooltip(
                ("_curve", "nominal", {"title": "curve"}),
                ("x", "quantitative", {"title": "step"}),
                ("mean", "quantitative", {"format": ".3f"}),
                # How many seeds were still running AT THIS POINT, not how many
                # the configuration started with: where that is 1 the band has no
                # width and is drawn from a single run.
                ("alive", "quantitative", {"title": "seeds alive"}),
            ),
            smooth=True,
        )
        line = {
            **line,
            "params": [
                {
                    "name": f"zoom_x{index}",
                    "select": {
                        "type": "interval",
                        "encodings": ["x"],
                        "zoom": "wheel![!event.shiftKey]",
                        "translate": (
                            "[mousedown[!event.shiftKey], window:mouseup] "
                            "> window:mousemove!"
                        ),
                    },
                    "bind": "scales",
                },
                {
                    # One name across the blocks when they share the y scale:
                    # the scale follows a single selection, and a block
                    # zooming under another name would move nothing.
                    "name": "zoom_y" if same_y else f"zoom_y{index}",
                    "select": {
                        "type": "interval",
                        "encodings": ["y"],
                        "zoom": "wheel![event.shiftKey]",
                        "translate": (
                            "[mousedown[event.shiftKey], window:mouseup] "
                            "> window:mousemove!"
                        ),
                    },
                    "bind": "scales",
                },
            ],
        }
        return [
            group(
                agg_filter,
                layer(
                    None,
                    {"type": "area", "opacity": 0.2, "clip": True},
                    "ci_lo",
                    y2={"field": "ci_hi"},
                    smooth=True,
                ),
                line,
            ),
            # The "Curves IQM" mode: the same band and line, of the IQM.
            group(
                iqm_filter,
                layer(
                    None,
                    {"type": "area", "opacity": 0.2, "clip": True},
                    "iqm_lo",
                    y2={"field": "iqm_hi"},
                    smooth=True,
                ),
                layer(
                    None,
                    {"type": "line", "clip": True},
                    "iqm",
                    tooltip(
                        ("_curve", "nominal", {"title": "curve"}),
                        ("x", "quantitative", {"title": "step"}),
                        ("iqm", "quantitative", {"title": "IQM", "format": ".3f"}),
                    ),
                    smooth=True,
                ),
            ),
            # detail: keep each run's path separate instead of letting
            # Vega-Lite join runs that share a color.
            layer(
                seed_filter,
                {"type": "line", "clip": True, "opacity": 0.7, "strokeWidth": 1},
                "value",
                tooltip(
                    ("_curve", "nominal", {"title": "curve"}),
                    ("seed", "nominal", {"title": "seed"}),
                    ("x", "quantitative", {"title": "step"}),
                    ("value", "quantitative", {"format": ".3f"}),
                ),
                smooth=True,
                detail={"field": "_run", "type": "nominal"},
            ),
        ]

    def block_spec(index, label):
        block = {
            # Anchored to the cells, so every block's title starts at its first
            # column whatever the width of its row headers.
            "title": {"text": label, "anchor": "start", "frame": "group"},
            # The block's own rows, named by its sweep entry's index (see
            # panel_data).
            "data": {"name": f"block_{index}"},
            # Everything the dropdowns decide is filtered inside the marks,
            # so a cell empties rather than leaving the grid. The pooled column
            # stays in every mode for the same reason: taking it away changes the
            # facet's own columns, and the only way to do that is to rebuild the
            # view -- three seconds against the one it costs to leave an empty
            # cell at the end of each row.
            #
            # Every curve, area and timing row is flattened into a second copy
            # with `_col` set to the pooled column, so the pooled layers average
            # whatever the dropdowns leave of the row. The copies are made in the
            # page, so they take memory in the browser and no space in the file.
            "transform": [
                {
                    "calculate": (
                        "indexof(['agg', 'iqm', 'auc', 'time'], datum._kind) >= 0"
                        f" ? [datum._col, '{ALL_COL}'] : [datum._col]"
                    ),
                    "as": "_cols",
                },
                {"flatten": ["_cols"], "as": ["_col"]},
            ],
            "facet": {
                "row": {
                    "field": "_row",
                    "type": "nominal",
                    "title": None,
                    "header": {
                        "labelAngle": 0,
                        "labelAlign": "left",
                        "labelExpr": HEADER_LINES,
                    },
                },
                "column": {
                    "field": "_col",
                    "type": "nominal",
                    "title": None,
                    "sort": col_orders.get(index, "ascending"),
                    "header": {"labelExpr": HEADER_LINES},
                },
            },
            "spec": {
                "width": CELL_WIDTH,
                "height": CELL_HEIGHT,
                "layer": [
                    # The curve layers, whose window frame follows the slider.
                    *curve_layers(index),
                    # The bars the --auc figure draws, on the same grid and the
                    # same scales: one bar per curve in its own colour with a black
                    # edge, and a black rule over the confidence interval. They
                    # stand at `bar_at`, i.e. in training steps, and carry their
                    # width as x/x2 rather than a pixel size, so a zoomed or
                    # resized view spaces them the way it spaces everything else.
                    group(
                        auc_filter,
                        layer(
                            None,
                            {
                                "type": "bar",
                                "stroke": "black",
                                "strokeWidth": 0.6,
                                "clip": True,
                            },
                            "auc",
                            tooltip(
                                ("_curve", "nominal", {"title": "curve"}),
                                (
                                    "auc",
                                    "quantitative",
                                    {"title": "area", "format": ".3f"},
                                ),
                                ("n_seeds", "quantitative", {"title": "seeds"}),
                            ),
                            calc=[
                                {"calculate": bar_at(-1), "as": "_bar_lo"},
                                {"calculate": bar_at(1), "as": "_bar_hi"},
                            ],
                            x={
                                "field": "_bar_lo",
                                "type": "quantitative",
                                "title": None,
                                "scale": x_scale,
                            },
                            x2={"field": "_bar_hi"},
                            # Where the bar starts (see the floor in the main
                            # loop).
                            y2={"field": "auc_base"},
                        ),
                        layer(
                            None,
                            {"type": "rule", "clip": True, "strokeWidth": 0.8},
                            "auc_lo",
                            y2={"field": "auc_hi"},
                            calc=[{"calculate": bar_at(0), "as": "_bar_mid"}],
                            x={
                                "field": "_bar_mid",
                                "type": "quantitative",
                                "title": None,
                                "scale": x_scale,
                            },
                            color={"value": "black"},
                        ),
                    ),
                    # The wall-clock bars, in the same slots and drawn the same
                    # way: the height is minutes rather than the units of the y
                    # axis, so the only thing that says which is which is the
                    # "Show" dropdown they are chosen from.
                    group(
                        time_filter,
                        layer(
                            None,
                            {
                                "type": "bar",
                                "stroke": "black",
                                "strokeWidth": 0.6,
                                "clip": True,
                            },
                            "time",
                            tooltip(
                                ("_curve", "nominal", {"title": "curve"}),
                                (
                                    "time",
                                    "quantitative",
                                    {"title": "minutes", "format": ".1f"},
                                ),
                                (
                                    "n_times",
                                    "quantitative",
                                    {"title": "runs timed"},
                                ),
                            ),
                            calc=[
                                {"calculate": bar_at(-1), "as": "_bar_lo"},
                                {"calculate": bar_at(1), "as": "_bar_hi"},
                            ],
                            x={
                                "field": "_bar_lo",
                                "type": "quantitative",
                                "title": None,
                                "scale": x_scale,
                            },
                            x2={"field": "_bar_hi"},
                            y2={"field": "time_base"},
                        ),
                        layer(
                            None,
                            {"type": "rule", "clip": True, "strokeWidth": 0.8},
                            "time_lo",
                            y2={"field": "time_hi"},
                            calc=[{"calculate": bar_at(0), "as": "_bar_mid"}],
                            x={
                                "field": "_bar_mid",
                                "type": "quantitative",
                                "title": None,
                                "scale": x_scale,
                            },
                            color={"value": "black"},
                        ),
                    ),
                    # --- The pooled column ------------------------------------
                    # One curve and two bars, each the average of the copies of
                    # the row's curves, areas or timings that pass the dropdowns.
                    {
                        "transform": [
                            {"filter": agg_all_filter},
                            # An IQM copy carries its value and band in fields of
                            # its own, read here under the mean's names, so one
                            # set of pooled layers draws either curve mode.
                            {
                                "calculate": (
                                    "datum._kind === 'iqm' ? datum.iqm : datum.mean"
                                ),
                                "as": "mean",
                            },
                            {
                                "calculate": (
                                    "datum._kind === 'iqm'"
                                    " ? datum.iqm_lo : datum.ci_lo"
                                ),
                                "as": "ci_lo",
                            },
                            {
                                "calculate": (
                                    "datum._kind === 'iqm'"
                                    " ? datum.iqm_hi : datum.ci_hi"
                                ),
                                "as": "ci_hi",
                            },
                            # One point per x, over the curves that HAVE a point
                            # there, so where one of them ends the line steps to
                            # the average of the rest. `n_curves` says how many,
                            # in the tooltip.
                            *pooled_average("mean", "ci_lo", "ci_hi", ["x"]),
                            # Smoothed like every other curve. The slider moves
                            # one signal, and a layer that does not read it is a
                            # curve that stays jagged while its neighbours settle.
                            # An empty groupby, not a missing one: the facet
                            # pushes its own fields into it, and Vega-Lite reads
                            # the key to do it, so leaving it out is a crash.
                            # Averaged into `_smooth_<field>`, as in `layer`.
                            {
                                "window": [
                                    {"op": "mean", "field": f, "as": f"_smooth_{f}"}
                                    for f in ("mean", "ci_lo", "ci_hi")
                                ],
                                "frame": [
                                    {"signal": "-p_smooth"},
                                    {"signal": "p_smooth"},
                                ],
                                "sort": [{"field": "x"}],
                                "groupby": [],
                            },
                        ],
                        "layer": [
                            {
                                "mark": {
                                    "type": "area",
                                    "opacity": 0.2,
                                    "clip": True,
                                    "color": POOLED_COLOR,
                                },
                                "encoding": {
                                    "x": {
                                        "field": "x",
                                        "type": "quantitative",
                                        "title": None,
                                        "scale": x_scale,
                                    },
                                    "y": {
                                        "field": "_smooth_ci_lo",
                                        "type": "quantitative",
                                        "scale": y_scale,
                                        "axis": y_axis,
                                    },
                                    "y2": {"field": "_smooth_ci_hi"},
                                },
                            },
                            {
                                "mark": {
                                    "type": "line",
                                    "clip": True,
                                    "color": POOLED_COLOR,
                                },
                                "encoding": {
                                    "x": {
                                        "field": "x",
                                        "type": "quantitative",
                                        "title": None,
                                        "scale": x_scale,
                                    },
                                    "y": {
                                        "field": "_smooth_mean",
                                        "type": "quantitative",
                                        "scale": y_scale,
                                        "axis": y_axis,
                                    },
                                    "tooltip": tooltip(
                                        ("x", "quantitative", {"title": "step"}),
                                        (
                                            "_smooth_mean",
                                            "quantitative",
                                            {"title": "mean", "format": ".3f"},
                                        ),
                                        # How many of the row's curves reach
                                        # this point: where it drops, the line
                                        # steps because a curve ended, not
                                        # because the runs did anything.
                                        (
                                            "n_curves",
                                            "quantitative",
                                            {"title": "curves averaged"},
                                        ),
                                    ),
                                },
                            },
                        ],
                    },
                    {
                        "transform": [
                            {"filter": auc_all_filter},
                            *pooled_average(
                                "auc",
                                "auc_lo",
                                "auc_hi",
                                [],
                                keep=["auc_base"],
                            ),
                            # One bar, in the middle of the span the others share.
                            {
                                "calculate": f"{v_mid} - 0.4 * {bar_step}",
                                "as": "_bar_lo",
                            },
                            {
                                "calculate": f"{v_mid} + 0.4 * {bar_step}",
                                "as": "_bar_hi",
                            },
                            {"calculate": v_mid, "as": "_bar_mid"},
                        ],
                        "layer": [
                            {
                                "mark": {
                                    "type": "bar",
                                    "stroke": "black",
                                    "strokeWidth": 0.6,
                                    "clip": True,
                                    "color": POOLED_COLOR,
                                },
                                "encoding": {
                                    "x": {
                                        "field": "_bar_lo",
                                        "type": "quantitative",
                                        "title": None,
                                        "scale": x_scale,
                                    },
                                    "x2": {"field": "_bar_hi"},
                                    "y": {
                                        "field": "auc",
                                        "type": "quantitative",
                                        "scale": y_scale,
                                        "axis": y_axis,
                                    },
                                    "y2": {"field": "auc_base"},
                                    "tooltip": tooltip(
                                        (
                                            "auc",
                                            "quantitative",
                                            {"title": "area", "format": ".3f"},
                                        ),
                                    ),
                                },
                            },
                            {
                                "mark": {
                                    "type": "rule",
                                    "clip": True,
                                    "strokeWidth": 0.8,
                                    "color": "black",
                                },
                                "encoding": {
                                    "x": {
                                        "field": "_bar_mid",
                                        "type": "quantitative",
                                        "title": None,
                                        "scale": x_scale,
                                    },
                                    "y": {
                                        "field": "auc_lo",
                                        "type": "quantitative",
                                        "scale": y_scale,
                                        "axis": y_axis,
                                    },
                                    "y2": {"field": "auc_hi"},
                                },
                            },
                        ],
                    },
                    # The row's own timing bar, averaged over the curves of it
                    # the dropdowns leave, in the middle of the same span the
                    # pooled area bar stands in.
                    {
                        "transform": [
                            {"filter": time_all_filter},
                            *pooled_average(
                                "time",
                                "time_lo",
                                "time_hi",
                                [],
                                keep=["time_base"],
                            ),
                            {
                                "calculate": f"{v_mid} - 0.4 * {bar_step}",
                                "as": "_bar_lo",
                            },
                            {
                                "calculate": f"{v_mid} + 0.4 * {bar_step}",
                                "as": "_bar_hi",
                            },
                            {"calculate": v_mid, "as": "_bar_mid"},
                        ],
                        "layer": [
                            {
                                "mark": {
                                    "type": "bar",
                                    "stroke": "black",
                                    "strokeWidth": 0.6,
                                    "clip": True,
                                    "color": POOLED_COLOR,
                                },
                                "encoding": {
                                    "x": {
                                        "field": "_bar_lo",
                                        "type": "quantitative",
                                        "title": None,
                                        "scale": x_scale,
                                    },
                                    "x2": {"field": "_bar_hi"},
                                    "y": {
                                        "field": "time",
                                        "type": "quantitative",
                                        "scale": y_scale,
                                        "axis": y_axis,
                                    },
                                    "y2": {"field": "time_base"},
                                    "tooltip": tooltip(
                                        (
                                            "time",
                                            "quantitative",
                                            {"title": "minutes", "format": ".1f"},
                                        ),
                                    ),
                                },
                            },
                            {
                                "mark": {
                                    "type": "rule",
                                    "clip": True,
                                    "strokeWidth": 0.8,
                                    "color": "black",
                                },
                                "encoding": {
                                    "x": {
                                        "field": "_bar_mid",
                                        "type": "quantitative",
                                        "title": None,
                                        "scale": x_scale,
                                    },
                                    "y": {
                                        "field": "time_lo",
                                        "type": "quantitative",
                                        "scale": y_scale,
                                        "axis": y_axis,
                                    },
                                    "y2": {"field": "time_hi"},
                                },
                            },
                        ],
                    },
                    # The two ends of the statistic's span, drawn as nothing. They
                    # are here for the x scale alone (see `anchors`), in every mode
                    # and past every dropdown but the statistic, so the domain is
                    # the same span whichever mode is showing and whichever curves
                    # a block has.
                    {
                        "transform": [
                            {
                                "filter": "datum._anchor === 1"
                                          " && datum.statistic === p_statistic",
                            },
                        ],
                        "mark": {"type": "point", "opacity": 0},
                        "encoding": {
                            "x": {
                                "field": "x",
                                "type": "quantitative",
                                "title": None,
                                "scale": x_scale,
                            },
                        },
                    },
                    # One violin per cell: the density over the curves the cell
                    # pools, which are the global_sweep combinations, each scored
                    # by the mean over its seeds, or over every run under
                    # --all_seeds.
                    #
                    # The density is normalised by its own peak and laid out as
                    # x/x2 about the middle of the span, so the shape is symmetric
                    # and every violin is the same width -- Vega-Lite's stacking
                    # would decide both from the data instead.
                    group(
                        violin_filter,
                        {
                            "transform": [
                                *violin_scores,
                                {"calculate": "datum.score", "as": "_score"},
                                # An empty groupby, not a missing one: the facet
                                # pushes its own fields into it, which is what
                                # makes this one density per cell -- and
                                # Vega-Lite reads the key to do it, so leaving it
                                # out is a crash.
                                {
                                    "density": "_score",
                                    "steps": 64,
                                    "as": ["_v", "_d"],
                                    "groupby": [],
                                },
                                {
                                    "joinaggregate": [
                                        {"op": "max", "field": "_d", "as": "_dmax"},
                                    ],
                                    "groupby": [],
                                },
                                {
                                    "calculate":
                                        f"{v_mid} - datum._d / datum._dmax * {v_half}",
                                    "as": "_v_lo",
                                },
                                {
                                    "calculate":
                                        f"{v_mid} + datum._d / datum._dmax * {v_half}",
                                    "as": "_v_hi",
                                },
                            ],
                            "mark": {
                                "type": "area",
                                "orient": "horizontal",
                                "opacity": 0.55,
                                "stroke": "#333",
                                "strokeWidth": 0.6,
                                "clip": True,
                            },
                            "encoding": {
                                "y": {
                                    "field": "_v",
                                    "type": "quantitative",
                                    "scale": y_scale,
                                    "axis": y_axis,
                                },
                                "x": {
                                    "field": "_v_lo",
                                    "type": "quantitative",
                                    "title": None,
                                    "scale": x_scale,
                                },
                                "x2": {"field": "_v_hi"},
                                "color": {"value": "#7f7f7f"},
                            },
                        },
                        # The quartiles of the curve means, or of the runs under
                        # --all_seeds, down the middle of it and their median
                        # across them.
                        {
                            "transform": [
                                *violin_scores,
                                {"calculate": "datum.score", "as": "_score"},
                                {
                                    "aggregate": [
                                        {"op": "q1", "field": "_score", "as": "_q1"},
                                        {"op": "q3", "field": "_score", "as": "_q3"},
                                        {
                                            "op": "median",
                                            "field": "_score",
                                            "as": "_med",
                                        },
                                    ],
                                    "groupby": [],
                                },
                                {"calculate": v_mid, "as": "_v_mid"},
                                {
                                    "calculate": f"{v_mid} - 0.035 * ({x_len})",
                                    "as": "_m_lo",
                                },
                                {
                                    "calculate": f"{v_mid} + 0.035 * ({x_len})",
                                    "as": "_m_hi",
                                },
                            ],
                            "layer": [
                                {
                                    "mark": {
                                        "type": "rule",
                                        "strokeWidth": 2,
                                        "color": "#d62728",
                                        "clip": True,
                                    },
                                    "encoding": {
                                        "y": {
                                            "field": "_q1",
                                            "type": "quantitative",
                                            "scale": y_scale,
                                            "axis": y_axis,
                                        },
                                        "y2": {"field": "_q3"},
                                        "x": {
                                            "field": "_v_mid",
                                            "type": "quantitative",
                                            "title": None,
                                            "scale": x_scale,
                                        },
                                    },
                                },
                                {
                                    "mark": {
                                        "type": "rule",
                                        "strokeWidth": 3,
                                        "color": "black",
                                        "clip": True,
                                    },
                                    "encoding": {
                                        "y": {
                                            "field": "_med",
                                            "type": "quantitative",
                                            "scale": y_scale,
                                            "axis": y_axis,
                                        },
                                        "x": {
                                            "field": "_m_lo",
                                            "type": "quantitative",
                                            "title": None,
                                            "scale": x_scale,
                                        },
                                        "x2": {"field": "_m_hi"},
                                    },
                                },
                            ],
                        },
                        # The curve means themselves, or the runs under
                        # --all_seeds, at the height each scored: a density drawn
                        # over six points looks like a distribution it has not
                        # earned. Which curve a dot belongs to is in its tooltip
                        # -- the dots are one colour.
                        layer(
                            None,
                            {
                                "type": "point",
                                "filled": True,
                                "size": 14,
                                "opacity": 0.7,
                                "stroke": "black",
                                "strokeWidth": 0.6,
                                "clip": True,
                            },
                            "score",
                            tooltip(
                                ("_curve", "nominal", {"title": "curve"}),
                                (
                                    "score",
                                    "quantitative",
                                    {"title": "score", "format": ".3f"},
                                ),
                            ) if args.all_seeds else tooltip(
                                ("_curve", "nominal", {"title": "curve"}),
                                (
                                    "score",
                                    "quantitative",
                                    {"title": "mean score", "format": ".3f"},
                                ),
                                ("_n", "quantitative", {"title": "runs"}),
                            ),
                            calc=[
                                *violin_scores,
                                {"calculate": jitter, "as": "_dot_x"},
                            ],
                            x={
                                "field": "_dot_x",
                                "type": "quantitative",
                                "title": None,
                                "scale": x_scale,
                            },
                            color={"value": "white"},
                        ),
                    ),
                ],
            },
            "resolve": {"scale": {"y": y_resolve, "color": "shared"}},
        }
        # Every layer of a cell under one parent filtering on the mode and the
        # statistic on screen (see `mode_rows`).
        block["spec"]["layer"] = [group(mode_rows, *block["spec"]["layer"])]
        return block

    return {
        "$schema": "https://vega.github.io/schema/vega-lite/v5.json",
        # The same lists in every variant of the panel. The log-axis and same-y
        # variants are written without them (see where the panels are built).
        "datasets": panel["datasets"],
        "params": params,
        "vconcat": [block_spec(i, label) for i, label in block_labels],
        "resolve": {"scale": {"y": y_resolve, "color": "shared"}},
        "config": {
            "legend": {"orient": "top", "labelLimit": 0, "symbolOpacity": 1},
            # Floor for the y-axis gutter: independent scales size it per cell,
            # so switching statistic would otherwise resize every block.
            "axisY": {"minExtent": 30},
        },
    }


# The worker processes of compose_configs and of IQM_POOL re-import this module
# under the spawn start method, and they need only the definitions above.
if __name__ == "__main__":
    if args.with_rliable:
        IQM_POOL = ProcessPoolExecutor(pool_workers())
    parquet_path = os.path.join(args.folder, args.parquet)
    df = pd.read_parquet(parquet_path)
    vprint(f"\nLoaded parquet file from: {parquet_path}")
    if all(isinstance(c, str) and c.startswith("(") for c in df.columns):
        df.columns = pd.MultiIndex.from_tuples([literal_eval(c) for c in df.columns])

    global_sweep, sweep = load_sweep(args.sweep)
    vprint(
        f"Sweep {args.sweep}: {len(sweep)} block(s), "
        f"curves from {list(global_sweep)}"
    )

    # Labels are decided over the whole set of hyperparameters at once: a name is the
    # last dotted segment where that is unique and longer where it is not, so every
    # key that will ever be labeled has to be here -- the data's columns and the
    # sweep's keys, which need not be columns.
    LABELS = hyperparameter_to_label(
        sorted(
            {c[1] for c in df.columns if c[0] == "hyperparameter"}
            | set(global_sweep)
            | {k for entry in sweep for k in entry}
        )
    )

    swept = swept_keys(global_sweep, sweep)

    env_configs = load_config_group(args.environments) if args.environments else {}
    df[ENV] = (
        assign_configs(df, env_configs, swept) if env_configs
        else df[ENV_ID].map(value_str)
    )

    algo_configs = load_config_group(args.algorithms) if args.algorithms else {}
    if algo_configs:
        df[ALGO] = assign_configs(
            df, algo_configs, swept, overridden_by=(df[ENV], env_configs)
        )

    # Every statistic of a run is drawn against the steps it recorded, so they are
    # decoded here, once per run, and series_of receives them already decoded.
    if STEPS_STAT in df.columns:
        df[STEPS_STAT] = df[STEPS_STAT].map(decode_stat, na_action="ignore")

    for pairs, flag, keep in (
        (args.include, "--include", True),
        (args.exclude, "--exclude", False),
    ):
        try:
            df, filter_messages = apply_filters(df, pairs, flag, keep)
        except ValueError as e:
            parser.error(str(e))
        for message in filter_messages:
            vprint(message)

    # Only the environments the sweep declares. The parquet file holds whatever ran
    # in the folder, and a sweep that names two of them is a figure about those two.
    #
    # An entry that declares no environment of its own and finds none in
    # global_sweep constrains none of them, so there is nothing to filter by and the
    # data decides as before -- the same reading `declared_rows` gives an entry with
    # no `environment` key. `declared_envs` stays None there, so what follows can
    # tell "declared nothing" from "declared these".
    #
    # Matched on the stem, as the sweep names an environment by its config file
    # while an overridden run is labeled `<stem> (key=value)`.
    declared_envs = None
    # Nothing left to filter, and nothing the sweep did: --include/--exclude emptied
    # the frame, and the exit below would put the sweep's name to their doing.
    if not df.empty:
        declared_envs = declared_environments(sweep, global_sweep)
        if declared_envs is None:
            vprint(
                "\nAt least one sweep entry declares no environment, so every "
                "environment in the data is plotted."
            )
        df = keep_declared_environments(df, declared_envs, "plotted")

    # Only the runs the sweep composes.
    df = keep_composed_runs(df, sweep, global_sweep, "plotted", vprint)

    # The y limits a labels file can carry are left out on purpose: an explicit domain
    # overrides a scale-bound zoom, and the y axis would stop moving.

    envs_present = sorted(df[ENV].unique(), key=str)
    vprint(f"\n{len(envs_present)} environment(s) found: {envs_present}")

    # The grid. `curves=True`: the keys `global_sweep` declares become the curve
    # axes, a line per combination drawn over each other in one cell, which is the
    # dimension interactive_heatmaps.py spends on a dropdown instead.
    layout = SweepLayout(df, sweep, global_sweep, LABELS, curves=True, vprint=vprint)

    # The same root every plotting script writes under, so one data directory holds
    # all of their output side by side.
    out_dir = os.path.join(args.folder, "plots")
    os.makedirs(out_dir, exist_ok=True)
    # Browser tab name: the data directory, then the sweep it was laid out from.
    sweep_name = os.path.splitext(os.path.basename(args.sweep))[0]
    folder_name = os.path.basename(os.path.normpath(args.folder))
    page_title = f"{folder_name} ({sweep_name}) - curves"
    # File name: the sweep the page was laid out from, and what it draws.
    out_path = os.path.join(out_dir, f"{sweep_name}_curves.html")

    total_cells = 0
    panels = []
    # (environment, rows, filter fields, blocks), drawn once every environment has
    # been read: the curves' colours are decided over all of them (curve_domain).
    env_tabs = []
    param_rows = []
    # One row per (configuration, environment) bar, kept to be averaged over the
    # environments once they have all been drawn.
    avg_auc_rows = []
    # {sweep entry index: its label}, so the averaged panel names a block by the
    # entry it came from rather than by where it landed in one environment's list.
    avg_block_labels = {}
    # One row per (run, statistic) with its two scores and the configuration it
    # belongs to, for the rliable tab.
    rliable_runs = []

    for env in envs_present:
        # An overridden run is labeled `<stem> (key=value)`, and the sweep names an
        # environment by its config file, so the stem is what a declared
        # configuration is matched against.
        env_stem = split_config_label(str(env))[0]
        # The tab is named as the data writes it, overrides and all: the page has no
        # plot config to read display names from, and a tab has to be findable by the
        # name the runs were recorded under.
        env_name = str(env)
        df_env = df[df[ENV] == env]
        vprint(f"\n{'=' * 60}\nEnvironment: {env_name}\n{'=' * 60}")

        blocks, curve_axes = layout.blocks(df_env)
        if not blocks:
            vprint(f"Nothing to plot for {env_name}, skipping.")
            continue
        curve_params = [c for c, _ in curve_axes]
        curve_combos = list(itertools.product(*[v for _, v in curve_axes]))
        for block in blocks:
            vprint(
                f"Block {block.label or block.index + 1}: "
                f"{len(block.row_combos)}x{len(block.col_combos)} cell(s), "
                f"columns {[c[1] for c in block.col_params]}, "
                f"rows {[c[1] for c in block.row_params]}"
            )
        vprint(f"Curves: {[c[1] for c in curve_params]} -> {len(curve_combos)} per cell")

        if args.verbose:
            recap(env_stem, df_env)

        # `time` is not among them: it has a mode of its own, and offering it here
        # would draw a run's duration a second time, in seconds, as a curve, as an
        # AUC bar and as a violin on the parameters tab. Neither is `steps`, the x
        # axis of every curve.
        not_stats = (TIME, STEPS_STAT)
        stats_found = sorted(
            {c[1] for c in df_env.columns if c[0] == "statistic" and c not in not_stats}
        )
        if args.stats:
            # `time` and `steps` are ignored rather than reported absent -- they are
            # not statistics to select here -- but only where the data records them:
            # a name that is nowhere in the parquet file should still be reported,
            # whichever name it is.
            recorded = {c[1] for c in not_stats if c in df_env.columns}
            absent = [s for s in args.stats if s not in stats_found and s not in recorded]
            if absent:
                print(f"WARNING: --stats not found in the data for {env_name}: {absent}")
            stats = [s for s in args.stats if s in stats_found]
        else:
            stats = stats_found
        if not stats:
            # Loud when --stats asked for something: the environment leaves no tab,
            # and the reason is in what was asked for rather than in the data. The
            # timing bars go with it -- they are a mode of a tab that is not drawn.
            message = (
                f"No statistic to plot for {env_name}, skipping it and its "
                f"timing bars."
            )
            if args.stats:
                print(f"WARNING: {message}")
            else:
                vprint(message)
            continue
        vprint(f"Statistics: {stats}")

        # Only curve hyperparameters get a dropdown: row/column ones already have
        # their own cell, so filtering one would just blank cells out.
        fields = {"statistic": "statistic"}
        for c in curve_params:
            fields.setdefault(vega_field_name(LABELS, c[1]), LABELS[c[1]])

        # The rows as DataFrames, one per curve and row kind (see rows_of), and the
        # fields of the curve each one belongs to, which are set on its rows once
        # every curve has been read.
        parts, part_bases = [], []
        # The curve is the outer loop and the statistic the inner one, the other way
        # round from the grid: a run's time belongs to the curve rather than to
        # anything it recorded, so it is written once per curve and the statistics
        # are walked underneath it.
        progress = tqdm(
            total=sum(len(b.row_combos) * len(b.col_combos) for b in blocks),
            desc=env_name,
            unit="cell",
        )
        for block in blocks:
            for _, row_vals, _, col_vals, cell in iter_cells(block):
                for curve_i, curve_vals, curve in iter_curves(cell):
                    base = {
                        # The sweep entry, not the block's place in the list: see
                        # where the blocks are built.
                        "_block": block.index,
                        "_row": label_of(LABELS, block.row_params, row_vals) or " ",
                        "_col": label_of(LABELS, block.col_params, col_vals) or " ",
                        "_curve": label_of(LABELS, curve_params, curve_vals) or " ",
                        # Where the bar sits: the curve's own index, so a cell
                        # missing a curve leaves a gap instead of shifting the
                        # rest along, as the AUC bars are drawn.
                        "_curve_i": curve_i,
                    }
                    # Only the axes: the last panel groups runs by a hyperparameter
                    # that varies under them, so a block holding one value of it --
                    # or none at all -- is not part of that comparison and is left
                    # out of the field entirely.
                    varied = {}
                    for params, values in axes_of(block, row_vals, col_vals, curve_vals):
                        base.update({
                            vega_field_name(LABELS, p[1]): value_str(v)
                            for p, v in zip(params, values)
                        })
                        varied.update({
                            p[1]: value_str(v) for p, v in zip(params, values)
                        })
                    timing = time_of(curve)
                    if timing is not None:
                        parts.append(pd.DataFrame([timing]))
                        part_bases.append(base)
                    for stat in stats:
                        decoded, seeds = rows_of(curve, stat)
                        if not decoded:
                            continue
                        stat_base = {
                            **base,
                            "statistic": stat,
                            # The seeds that reached the figure, not the rows the
                            # frame holds: series_of drops a duplicate seed and one
                            # whose curve has no finite point, and counting those
                            # would report more seeds than the band was drawn from.
                            "n_seeds": len(seeds),
                        }
                        parts += decoded.values()
                        part_bases += [stat_base] * len(decoded)
                        violins = decoded.get("violin")
                        scores = [] if violins is None else violins[
                            ["_run", "score_auc", "score_max", "score_final"]
                        ].to_dict(orient="records")
                        param_rows += [
                            {
                                "_env": env_name,
                                "statistic": stat,
                                "_unit": (
                                    f"{env_name}|{block.index}|{base['_row']}"
                                    f"|{base['_col']}|{base['_curve']}"
                                ),
                                **s,
                                **varied,
                            }
                            for s in scores
                        ]
                        rliable_runs += [
                            {
                                "_env": env_name,
                                "statistic": stat,
                                "_block": block.index,
                                "_block_label": block.label,
                                "_row": base["_row"],
                                "_col": base["_col"],
                                "_curve": base["_curve"],
                                "score_final": s["score_final"],
                                "score_auc": s["score_auc"],
                            }
                            for s in scores
                        ]
                progress.update()
        progress.close()

        # A time that did not read as a finite number leaves a bar silently absent,
        # so the count is reported and reset for the next environment.
        if unreadable_times:
            print(
                f"WARNING: {unreadable_times} recorded time(s) in {env_name} did not "
                f"read as a finite number, so they are not in the timing bars."
            )
            unreadable_times = 0

        # Nothing on the page says a curve's seeds were scored over different spans,
        # so the count is reported and reset the same way.
        if ragged_curves:
            print(
                f"WARNING: {len(ragged_curves)} curve(s) in {env_name} have seeds "
                f"whose curves end at different points, so each was scored over its "
                f"own span rather than over the same one."
            )
            ragged_curves.clear()

        # The IQM rows come back from IQM_POOL (see rows_of). A curve with no point
        # every seed recorded has none, and its part is dropped with its fields.
        resolved = [
            (part.result() if isinstance(part, Future) else part, part_base)
            for part, part_base in zip(parts, part_bases)
        ]
        resolved = [(part, part_base) for part, part_base in resolved if len(part)]
        parts = [part for part, _ in resolved]
        part_bases = [part_base for _, part_base in resolved]

        # A timing row alone is not a panel: it has no x of its own, and the grid is
        # laid out on the span the curves cover.
        if not any(part["_kind"].iat[0] != "time" for part in parts):
            vprint(f"No decodable curve for {env_name}, skipping.")
            continue
        total_cells += sum(len(b.col_combos) * len(b.row_combos) for b in blocks)

        # Each part's curve fields, repeated to its length and set beside its rows. A
        # field the rows carry themselves takes precedence over a curve field of the
        # same name.
        part_rows = pd.concat(parts, ignore_index=True)
        bases = pd.DataFrame(part_bases).take(
            np.repeat(np.arange(len(parts)), [len(part) for part in parts])
        )
        bases = bases.drop(
            columns=[c for c in bases.columns if c in part_rows.columns]
        ).reset_index(drop=True)
        long_df = pd.concat([bases, part_rows], axis=1)

        # The area bars stand on 0, so a bar's length is its value, or below the
        # lowest interval when one reaches below 0: a negative area is a real
        # result, and a bar hanging down from zero beside one standing up from it
        # compares badly. One floor per statistic, shared by every cell of every block.
        areas = long_df["_kind"] == "auc"
        if areas.any():
            lowest = long_df[areas].groupby("statistic")["auc_lo"].transform("min")
            long_df.loc[areas, "auc_base"] = np.minimum(0.0, lowest - 0.1 * lowest.abs())
        # No run takes negative time, so the timing bars stand on 0.
        timed = long_df["_kind"] == "time"
        if timed.any():
            long_df.loc[timed, "time_base"] = 0.0
        avg_auc_fields = (
            "statistic", "_block", "_row", "_col",
            "_curve", "_curve_i", "auc", "auc_lo", "auc_hi",
        )
        if areas.any():
            avg_auc_rows += [
                {"_env": env_name, **r}
                for r in long_df.loc[areas, list(avg_auc_fields)].to_dict(orient="records")
            ]
        # The averaged panel stacks the environments on each other by sweep entry, so
        # it needs a name for every entry ANY environment drew -- not only the ones
        # the first environment happened to have runs for.
        for block in blocks:
            avg_block_labels.setdefault(block.index, block.label)

        # One panel per environment, written as one file after the loop: the
        # environments are what you flip between, so they belong in one page.
        env_tabs.append((
            env_name,
            long_df,
            list(fields.items()),
            [(b.index, b.label) for b in blocks],
        ))
        vprint(
            f"  Panel: {env_name}  ({len(long_df)} rows, {len(fields)} filters, "
            f"{len(blocks)} block(s))"
        )

    if IQM_POOL is not None:
        IQM_POOL.shutdown()

    # Environments the sweep declares that left no run at all. The loop above walks
    # what the data holds, so it never reaches them.
    if declared_envs is not None:
        absent_envs = sorted(
            declared_envs - {split_config_label(str(e))[0] for e in envs_present}
        )
        if absent_envs:
            print(
                f"WARNING: {len(absent_envs)} environment(s) the sweep declares have "
                f"no run in the data: {absent_envs}"
            )

    # An empty Time Bars mode looks the same whether the runs were never timed or
    # the column did not decode, so the case that reached no environment is named.
    timed_anywhere = any(
        (frame["_kind"] == "time").any() for _, frame, _, _ in env_tabs
    )
    if env_tabs and not timed_anywhere:
        print(
            "WARNING: no run recorded a readable time, so the Time Bars mode draws "
            "nothing."
        )

    # Every curve any environment drew, in `_curve_i` order and each once. It is the
    # colour scale's domain on every tab: Vega hands out a scheme's colours by
    # position in the domain, so a domain per tab would shift a curve's colour
    # wherever an environment is missing a curve that comes before it.
    curve_domain = list(dict.fromkeys(
        c for _, c in sorted({
            (int(i), c)
            for _, frame, _, _ in env_tabs
            for i, c in zip(frame["_curve_i"], frame["_curve"])
            if pd.notna(i) and pd.notna(c)
        })
    ))

    for env_name, long_df, filter_fields, laid_out in env_tabs:
        # Read from the rows once and shared by the four specs of the panel.
        panel = panel_data(long_df, filter_fields, laid_out)
        panels.append({
            "title": env_name,
            "spec": build_spec(panel, filter_fields, laid_out, curve_domain),
            # The same panel with a symlog y axis, which the page swaps in when the
            # box is ticked: a scale's type cannot be driven by a signal, so the
            # alternative is written out rather than computed in the browser.
            #
            # Written WITHOUT its data: the two specs differ in one scale and agree on
            # every row, and the rows are the whole weight of the page. The page hands
            # this one the other's datasets before embedding it.
            "spec_log": {
                k: v for k, v in build_spec(
                    panel, filter_fields, laid_out, curve_domain, log_axis=True
                ).items()
                if k != "datasets"
            },
            # "Same y-lim", on either axis: a scale's resolve is fixed at compile time
            # just as its type is. Without data for the same reason.
            **{
                f"spec{'_log' if log else ''}_same_y": {
                    k: v for k, v in build_spec(
                        panel,
                        filter_fields,
                        laid_out,
                        curve_domain,
                        log_axis=log,
                        same_y=True,
                    ).items()
                    if k != "datasets"
                }
                for log in (False, True)
            },
        })

    if not panels:
        raise SystemExit("No environment produced a curve, so no page was written.")

    # After the environments and before the parameters: the same bars with the
    # environment dimension averaged away, which is the number a table would report.
    avg_auc_spec = build_avg_auc_spec(
        avg_auc_rows, sorted(avg_block_labels.items()), curve_domain
    )
    if avg_auc_spec is None:
        vprint("\nNo area to average, so the avg. AUC tab was not written.")
    else:
        panels.append({"title": "avg. AUC", "spec": avg_auc_spec})
        vprint(
            f"\navg. AUC: {len(avg_auc_rows)} bar(s) over "
            f"{len({r['_env'] for r in avg_auc_rows})} environment(s)"
        )

    # The runs of every environment aggregated with bootstrap intervals, beside the
    # averaged bars.
    if args.with_rliable:
        rliable_spec = build_rliable_spec(rliable_runs, curve_domain)
        if rliable_spec is None:
            vprint(
                "\nNo configuration has runs in an environment it can be normalized "
                "in, so the rliable tab was not written."
            )
        else:
            panels.append({"title": "rliable", "spec": rliable_spec})

    # Last tab, after the environments: the same runs regrouped by one hyperparameter
    # at a time rather than by the sweep's layout.
    param_spec = build_param_spec(param_rows) if param_rows else None
    if param_spec is None:
        print(
            "No hyperparameter varies under any sweep entry, so the "
            "parameters tab was not written."
        )
    else:
        panels.append({"title": "parameters", "spec": param_spec})
        vprint(f"\nparameters: {len(param_rows)} run score(s)")

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html_page(page_title, panels, RENDER_JS, local_params=("p_smooth",)))

    print(
        f"\n{len(envs_present)} environment(s), {total_cells} grid cell(s) total, "
        f"{len(panels)} tab(s) -> {out_path}"
    )
