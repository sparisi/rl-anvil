import os
import tempfile
from contextlib import contextmanager
import numpy as np
import random
from tqdm import tqdm

# The process umask, read once at import, before any thread starts: os.umask
# both sets and returns the mask, so reading it sets it to 0 for a moment, and a
# file another thread creates in that moment gets no masking.
_UMASK = os.umask(0)
os.umask(_UMASK)

# ProcessPoolExecutor on Windows accepts at most this many workers.
MAX_WINDOWS_WORKERS = 61


def default_workers() -> int:
    """Return the number of CPUs this process may run on: the CPU affinity where
    the platform reports it (a SLURM allocation sets it), os.cpu_count()
    otherwise.
    """

    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def pool_workers(n_tasks: int | None = None, workers: int | None = None) -> int:
    """Return the number of worker processes for a pool running `n_tasks` tasks:
    `workers`, or default_workers() when `workers` is None or 0, at most `n_tasks`
    when `n_tasks` is given, and at most MAX_WINDOWS_WORKERS on Windows.
    """

    workers = workers or default_workers()
    if n_tasks is not None:
        workers = min(workers, n_tasks)
    if os.name == "nt":
        workers = min(workers, MAX_WINDOWS_WORKERS)
    return workers


# https://stackoverflow.com/a/47722393/754136
def random_choice(p: np.array, rng_generator: np.random.Generator, axis: int = -1):
    """
    Vectorized np.random.choice (can be slow for large sizes).
    Slices that sum to 0 fall back to a uniform distribution. A NaN in `p`
    raises a ValueError.
    """

    if np.isnan(p).any():
        raise ValueError("random_choice: the probabilities hold NaN.")
    p = np.where(p.sum(axis, keepdims=True) == 0, 1.0, p)
    p = p / p.sum(axis, keepdims=True)
    r = np.expand_dims(rng_generator.random(np.delete(p.shape, axis)), axis=axis)
    cdf = p.cumsum(axis=axis)
    # The draw is scaled by the last cumulative value, which rounding can leave
    # below 1, so some entry always exceeds it.
    return (cdf > r * np.take(cdf, [-1], axis=axis)).argmax(axis=axis)


def random_argmax(
    x: np.array,
    rng_generator: np.random.Generator,
    axis: int = None,
    rtol: float = 0.0,
):
    """
    Random tiebreak for np.argmax() if there are multiple entries with the same
    max value.
    It is possible to consider the max within some relative tolerance rtol < 1:
    x >= max(x) - |max(x)| * rtol
    A NaN in `x` raises a ValueError: the max of a slice holding NaN is NaN,
    and no entry of the slice equals it.
    """

    x_max = x.max(axis=axis, keepdims=axis is not None)
    if np.isnan(x_max).any():
        raise ValueError("random_argmax: the values hold NaN.")
    mask = x == x_max if rtol == 0.0 else x >= x_max - np.abs(x_max) * rtol
    if axis is None:
        return int(rng_generator.choice(np.flatnonzero(mask)))
    return random_choice(mask, rng_generator, axis)


def random_argmin(
    x: np.array,
    rng_generator: np.random.Generator,
    axis: int = None,
    rtol: float = 0.0,
):
    """
    Random tiebreak for np.argmin() if there are multiple entries with the same
    min value.
    It is possible to consider the min within some relative tolerance rtol < 1:
    x <= min(x) + |min(x)| * rtol
    """

    # Cast first: negation wraps around for unsigned integers and fails for
    # booleans. float64 holds every float and every integer up to 2**53 exactly.
    return random_argmax(-x.astype(np.float64), rng_generator, axis=axis, rtol=rtol)


# https://en.wikipedia.org/wiki/Pairing_function
def cantor_pairing(x: int, y: int) -> int:
    """
    Cantor pairing function to uniquely encode two
    natural numbers into a single natural number.

    Args:
        x (int): first number,
        y (int): second number,

    Returns:
        A unique integer computed from x and y.
    """

    return (x + y) * (x + y + 1) // 2 + y


def set_rng_seed(seed: int = None) -> None:
    """
    Set random number generator seed across modules
    with random/stochastic computations.

    Args:
        seed (int)
    """

    np.random.seed(seed)
    random.seed(seed)


def pprint_4d(arr):
    """
    Utility to pretty print 4D np.array.
    Example:

    >>> arr = np.random.rand(2, 3, 4, 2)
    >>> pprint_4d(arr)

        [[0.8   0.239 0.776 0.59      | 0.338 0.383 0.996 0.508]
         [0.149 0.004 0.963 0.645     | 0.974 0.349 0.314 0.686]
         [    -     -     -     -     |     -     -     -     -]
         [0.917 0.438 0.875 0.876     | 0.684 0.976 0.993 0.904]
         [0.463 0.661 0.835 0.023     | 0.555 0.609 0.69  0.47 ]
         [    -     -     -     -     |     -     -     -     -]
         [0.997 0.155 0.027 0.001     | 0.44  0.783 0.678 0.272]
         [0.164 0.5   0.369 0.734     | 0.526 0.692 0.138 0.614]]

    Outer rows are for the 2nd dimension.
    Outer columns are for the 4th dimension.
    Inner matrices are for dimensions (1, 3).
    """

    a, b, c, d = arr.shape
    tmp = arr.reshape(a * b, c * d, order="F")
    tmp = np.insert(tmp, np.arange(a, a * b, a), np.nan, 0)
    tmp = np.insert(tmp, np.arange(c, c * d, c), np.inf, 1)

    with np.printoptions(
        precision=3,
        suppress=True,
        threshold=np.inf,
        linewidth=np.inf,
        infstr="|",
        nanstr="-",
        edgeitems=1_000,
    ):
        print(tmp)


def mesh_combo(*args):
    """
    Simple meshgrid + flatten to get all combinations of many arrays.
    """

    return np.stack([i.flatten() for i in np.meshgrid(*args)]).T


def format_value(v) -> str:
    """
    Format one statistic for printing: integers as integers, floats with at most
    four decimals and no trailing zeros, everything else as str().
    """

    if isinstance(v, int) and not isinstance(v, bool):
        return f"{v:d}"
    if isinstance(v, float):
        return f"{v:.4f}".rstrip("0").rstrip(".")
    return str(v)


def format_dict_row(
    d: dict,
    print_keys: bool = False,
    sort_keys: bool = False,
    col_width: int = None,
) -> tuple:
    """
    Return a string for a dictionary as a nicely aligned table row, optionally
    printing the header as well.
    Useful for printing a stream of statistics passed as dict.

    Args:
        d (dict): dictionary of values,
        print_keys (bool): if True, return the header row as well,
        sort_keys (bool): if True, sort keys alphabetically,
        col_width (int): width of each column. If None, it is set to the minimum
            width possible,

    Example:
    >>> import numpy as np
    >>> rng = np.random.default_rng(42)
    >>> for i in range(5):
    ...    results = {
    ...      "loss": rng.random() + (rng.random() < 0.5) * (rng.uniform(0.1, 1.0) * 1e5),
    ...      "updates": rng.integers(10),
    ...      "clipped": rng.random() < 0.5,
    ...    }
    ...    (header_str, row_str) = format_dict_row(results, print_keys=(i==0), col_width=14)
    ...    if header_str is not None:
    ...       print(header_str)  # colorize if you want
    ...    print(row_str)
    ...
              loss |        updates |        clipped
        87274.5867 |              0 |           True
            0.9756 |              6 |           True
        93409.2994 |              7 |          False
        59913.0742 |              6 |           True
            0.8276 |              7 |          False
    """

    keys = sorted(d.keys()) if sort_keys else list(d.keys())
    row = []
    col_width = [col_width] * len(keys)
    for i, k in enumerate(keys):
        s = format_value(d[k])
        if col_width[i] is None:
            col_width[i] = max(len(k), len(s))
        row.append(f"{s:>{col_width[i]}}")

    row_str = " | ".join(row)
    header = " | ".join(f"{k:>{w}}" for k, w in zip(keys, col_width)) if print_keys else None
    return (header, row_str)


# The messages warn_once has already printed, so that a sweep where every cell
# holds runs of two training lengths says so once rather than once per cell per
# statistic.
_WARNED: set = set()


def warn_once(message):
    """Print `message` with tqdm.write the first time it is given and never
    again."""

    if message not in _WARNED:
        _WARNED.add(message)
        tqdm.write(str(message))


@contextmanager
def atomic_open(path: str, mode: str = "wb", encoding: str | None = None):
    """Open a temporary file beside `path` with `mode` and `encoding` (None for
    binary modes), yield it, and move it to `path` once the block completes. If
    the block raises, the temporary file is removed and `path` is left as it
    was. The file gets the mode open() would give it, 0o666 masked by the
    process umask (_UMASK)."""

    fd, tmp_path = tempfile.mkstemp(dir=os.path.dirname(path) or ".", prefix=".tmp-")
    try:
        with os.fdopen(fd, mode, encoding=encoding) as f:
            yield f
        # mkstemp creates the file with mode 0o600.
        os.chmod(tmp_path, 0o666 & ~_UMASK)
        os.replace(tmp_path, path)
    except BaseException:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def make_vprint(verbose):
    """Return a function that, when `verbose` is true, joins its arguments with
    spaces and prints them with tqdm.write, and does nothing otherwise. Keyword
    arguments go to tqdm.write (`end`, `file`)."""

    def vprint(*args, **kwargs):
        if verbose:
            tqdm.write(" ".join(str(a) for a in args), **kwargs)

    return vprint


class StatsTracker:
    """
    Simple class to keep tracks of statistics and return their mean.
    """

    def __init__(self):
        self.sums = {}
        self.counts = {}

    def update(self, **kwargs):
        for key, value in kwargs.items():
            if key not in self.sums:
                self.sums[key] = 0.0
                self.counts[key] = 0
            self.sums[key] += np.asarray(value).mean()
            self.counts[key] += 1

    def reset(self):
        self.sums.clear()
        self.counts.clear()

    def get(self):
        return {
            key: self.sums[key] / self.counts[key]
            for key in self.sums
            if self.counts[key] > 0
        }

    def __str__(self):
        if not self.sums:
            return f"{self.__class__.__name__} (empty)"
        lines = [f"{k}: {v:.4f}" for k, v in self.get().items()]
        return "\n".join(lines)

    __repr__ = __str__  # optional: make repr match str


def sample_from_gym_space(space, n: int, rng_generator: np.random.Generator):
    """
    Batched version of gymnasium.spaces.Box.sample(): draws `n` samples, each
    dimension uniform if both-sided bounded, shifted exponential if one-sided,
    normal if unbounded. Returns a float64 array of shape (n,) + space.shape,
    whatever the dtype of `space`; integer Boxes are not floored.
    """

    ub = ~space.bounded_below & ~space.bounded_above
    lb = space.bounded_below & ~space.bounded_above
    hb = ~space.bounded_below & space.bounded_above
    bb = space.bounded_below & space.bounded_above
    out = np.empty((n,) + space.shape, dtype=np.float64)
    out[:, ub] = rng_generator.normal(size=(n, ub.sum()))
    out[:, lb] = rng_generator.exponential(size=(n, lb.sum())) + space.low[lb]
    out[:, hb] = space.high[hb] - rng_generator.exponential(size=(n, hb.sum()))
    out[:, bb] = rng_generator.uniform(space.low[bb], space.high[bb], size=(n, bb.sum()))
    return out
