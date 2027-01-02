r"""Sequential importance sampling for an evidence over variables that are independent in the prior.

The integral is :math:`Z = \int L(x)\, \prod_k p_k(x_k)\, dx`, with a likelihood :math:`L` that may tie the
variables to each other in any way. A point is drawn one variable after the other (Kong, Liu and Wong, 1994),
each by a sum over that variable alone (the "griddy" draw of Ritter and Tanner, 1992). The prior of a variable is
cut into cells by given values, with a cell for each of its tails. A cell :math:`j` has its share
:math:`m_j` of the prior and a guide :math:`g_j \ge 0`, which the caller computes from the variables that the
point has so far. The cell is drawn with the probability

.. math:: q_j = 0.9\, \frac{m_j g_j}{\sum_i m_i g_i} + 0.1\, m_j ,

a defensive mixture with the prior (Hesterberg, 1995), and the variable within its cell by the prior, cut to the
cell. The prior over the density of the draw is then :math:`m_j / q_j`, which is 10 at most. The weight of a point
is the product of these over its variables times :math:`L` at the point, and the mean of the weights estimates
:math:`Z`.

What holds of it. The mean of the weights has no bias, whatever the guide is, as long as the guide of a point does
not depend on the other points of the same call. Its logarithm is too low on average, to leading order by half its
squared error. The bound of 10 is for one variable: for :math:`d` variables the prior over the density of the draw
can reach :math:`10^d`, so the weights have a variance wherever those of draws from the prior have one, and no more
is promised.

What its numbers do not say. The error and the effective size are of the points that were drawn. A region that the
guide gives no weight is reached by the tenth of the prior alone, in every variable that has to lie there, and so
is a part of a cell that is far from the median by which the cell was judged. Points can miss such a region, with a
small error and an effective size near their number.

A guide may look ahead (Lin, Chen and Liu, 2013), and it may be fitted to the points of an earlier call, a first
pass. Given that pass the points are independent and the evidence has no bias. So the points of a pass are not to
be added to those that it guided.

References
----------
Hesterberg, T. (1995). Weighted average importance sampling and defensive mixture distributions. Technometrics 37.

Kong, A., Liu, J. S. and Wong, W. H. (1994). Sequential imputations and Bayesian missing data problems. Journal
of the American Statistical Association 89.

Lin, M., Chen, R. and Liu, J. S. (2013). Lookahead strategies for sequential Monte Carlo. Statistical Science 28.

Ritter, C. and Tanner, M. A. (1992). Facilitating the Gibbs sampler: the Gibbs stopper and the griddy-Gibbs
sampler. Journal of the American Statistical Association 87.
"""

from dataclasses import dataclass
from operator import index

import numpy as np
from scipy.special import logsumexp, softmax

__all__ = ["DEFENSIVE", "WeightedPoints", "sequential_importance"]

DEFENSIVE = 0.1
"""The share of every draw that is from the prior."""
TINY = np.finfo(float).tiny
"""The least share of the prior that a float holds with all its digits."""


@dataclass(frozen=True)
class WeightedPoints:
    """Points with what they are weighed by.

    ``points`` (count, variables) are the points, ``log_ratio`` (count,) the log of their prior over the density
    that they were drawn from, and ``log_likelihood`` (count,) that of the likelihood at them.

    Where no point has a likelihood, the evidence is estimated as zero: ``log_evidence`` is minus infinity with an
    infinite error, and ``weights`` and ``effective_size`` are zero. A mean of the evidences of several calls has to
    count such a call, or it is too high.
    """

    points: np.ndarray
    log_ratio: np.ndarray
    log_likelihood: np.ndarray

    @property
    def log_weights(self):
        """The log of the weights, whose mean is the evidence."""
        return self.log_ratio + self.log_likelihood

    @property
    def log_evidence(self):
        """The log of the mean of the weights."""
        return float(logsumexp(self.log_weights) - np.log(len(self.log_ratio)))

    @property
    def weights(self):
        """The weights, which sum to one."""
        best = self.log_likelihood.max()
        return softmax(self.log_ratio + (self.log_likelihood - best)) if best > -np.inf else np.zeros(len(self.log_ratio))

    @property
    def effective_size(self):
        """How even the weights are, as a number of points: one where a single point has all the weight, and all
        the points where they weigh the same."""
        total = np.sum(self.weights**2)
        return float(1 / total) if total else 0.0

    @property
    def log_evidence_error(self):
        """The standard error of the mean of the weights over that mean, which is about that of ``log_evidence``
        where it is small. Infinite for a single point, which has no scatter to tell it by."""
        weights = self.weights
        return float(np.sqrt(len(weights)) * weights.std(ddof=1)) if len(weights) > 1 and weights.any() else np.inf


def sequential_importance(priors, edges, guide, log_likelihood, rng, count=None, start=None, log_ratio=None):
    """Draw weighted points, one variable after the other, each by a sum over the cells of its prior.

    Parameters
    ----------
    priors : sequence
        The prior of every variable that is drawn: a continuous distribution with ``cdf``, ``sf``, ``ppf`` and
        ``isf``, as a frozen distribution of ``scipy.stats`` has them, each accurate in its own tail. The variables
        are independent in the prior.
    edges : sequence of array-like
        For every variable the values that cut its prior into cells, in increasing order. The first cell is all
        that lies below the first value and the last all that lies above the last one, so ``n`` values make
        ``n + 1`` cells. Without values a variable is drawn by its prior. Every cell needs a share of the prior that
        a float can hold, which a normal prior has out to 37 standard deviations.
    guide : callable
        ``guide(points, candidates)`` gives the log of the guide of every cell of the next variable, for every
        point: an array (count, cells), to which the same number may be added for all cells of a point. ``points``
        (count, columns so far) has what the points have already, with the columns of ``start`` first, and
        ``candidates`` (cells,) the median of the prior in every cell. Minus infinity gives a cell no weight but
        that of the prior. Row ``i`` is point ``i`` in every call, and must not depend on the other rows.
    log_likelihood : callable
        ``log_likelihood(points)`` gives the log of the likelihood (count,) at the points (count, columns).
    rng : numpy.random.Generator, numpy.random.RandomState or the stream of an ensemble
        The stream to draw from, by one call ``uniform(size=(2, count))`` for each variable.
    count : int, optional
        The number of points, where they begin without a variable.
    start : array-like, shape (count, columns), optional
        What the points begin with, in place of ``count``: values that the caller drew, or the points of an
        earlier call that get variables more. These columns come first in the points. It needs ``log_ratio``.
    log_ratio : array-like, shape (count,), optional
        With ``start``: the log of its prior over the density that it was drawn from. That is the ``log_ratio`` of
        the call that made the points, not its ``log_weights``, and zeros where the caller drew them from their prior.

    Returns
    -------
    WeightedPoints
        The likelihood is evaluated once, at the whole points, so that of an earlier call is not in the weights
        a second time.
    """
    if (count is None) == (start is None) or (start is None) != (log_ratio is None):
        raise ValueError("give the number of points, or the points to begin with and their log_ratio, and not both")
    points = np.empty((index(count), 0)) if start is None else np.array(start, dtype=float)
    if points.ndim != 2 or len(points) == 0 or not np.isfinite(points).all():
        raise ValueError(f"the points to begin with must be finite and of the shape (count, columns), got {points.shape}")
    ratio = np.zeros(len(points)) if log_ratio is None else np.array(log_ratio, dtype=float)
    if ratio.shape != (len(points),) or not np.isfinite(ratio).all():
        raise ValueError(f"log_ratio must have one finite number for each of the {len(points)} points, got {ratio.shape}")
    if len(priors) != len(edges):
        raise ValueError(f"{len(priors)} priors and the cells of {len(edges)} variables")
    rows = np.arange(len(points))
    for k, (prior, cuts) in enumerate(zip(priors, edges)):
        below, above, mass = _cells(prior, cuts, k)
        # shortcut: every cell of every point is held at once; cut the points into parts where that is too much
        logs = np.array(guide(points, _within(prior, below, above, mass, 0.5)), dtype=float)
        if logs.shape != (len(points), len(mass)):
            raise ValueError(f"the guide of variable {k} must have the shape {(len(points), len(mass))}, got {logs.shape}")
        if not np.all(logs < np.inf):
            raise ValueError(f"the guide of variable {k} is not a number, or infinite, for some cell")
        logs[np.isneginf(logs).all(axis=1)] = 0.0  # no weight for any cell leaves the prior
        # the largest guide of a point comes off before the shares go in: a large one would take their digits
        share = softmax(np.log(mass) + (logs - logs.max(axis=1, keepdims=True)), axis=1)
        chance = (1 - DEFENSIVE) * share + DEFENSIVE * mass
        pick, place = rng.uniform(size=(2, len(points)))
        cell = np.minimum((pick[:, None] > np.cumsum(chance, axis=1)).sum(axis=1), len(mass) - 1)
        value = _within(prior, below[cell], above[cell], mass[cell], place)
        ratio = ratio + np.log(mass[cell]) - np.log(chance[rows, cell])
        points = np.column_stack([points, value])
    likelihood = np.asarray(log_likelihood(points), dtype=float)
    if likelihood.shape != (len(points),) or not np.all(likelihood < np.inf):
        raise ValueError("log_likelihood must give one number for each point, none not a number or infinite upwards")
    return WeightedPoints(points, ratio, likelihood)


def _cells(prior, cuts, k):
    """Of every cell of a prior: the share of the prior below it, the share above it, and its own share. Each
    is taken from the nearer end of the prior, so that a cell far out in a tail keeps its digits."""
    cuts = np.asarray(cuts, dtype=float)
    lower, upper = np.concatenate([[0.0], prior.cdf(cuts), [1.0]]), np.concatenate([[1.0], prior.sf(cuts), [0.0]])
    below, above = lower[:-1], upper[1:]
    mass = np.where(lower[1:] <= 0.5, lower[1:] - below, np.where(upper[:-1] <= 0.5, upper[:-1] - above, 1 - below - above))
    if not np.all(mass >= TINY):
        raise ValueError(f"the cells of variable {k} need finite values in increasing order within its prior, and each a "
                         f"share of the prior of {TINY:.0e} or more")
    return below, above, mass


def _within(prior, below, above, mass, place):
    """The value that has the part ``place`` of its cell below it, by the prior cut to the cell."""
    low, high = np.clip([below + place * mass, above + (1 - place) * mass], TINY, 0.5)
    return np.where(low < 0.5, prior.ppf(low), prior.isf(high))
