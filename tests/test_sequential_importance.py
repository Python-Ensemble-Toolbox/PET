"""``misc.sequential_importance`` against evidences that are known in closed form, over seeds."""

import numpy as np
import pytest
from scipy import integrate, stats
from scipy.special import logsumexp

from misc.sampling import GlobalRandomStream
from misc.sequential_importance import DEFENSIVE, WeightedPoints, _cells, _within, sequential_importance

SEEDS, COUNT = 40, 2000
LIMIT, FAIR = 3.38, (0.66, 1.37)
"""Six densities are tested together, each by the mean of 40 runs. With these limits a right method misses one
of them one time in a hundred: 3.38 standard errors for a mean, by Student's t with 39 degrees of freedom, and
this range for the standard deviation of 40 deviations that each have the error that its run reports."""
LIMIT_ALONE, FAIR_ALONE = 2.71, (0.71, 1.30)
"""The same for a density that is tested on its own."""

NORMAL, LOGNORMAL, UNIFORM = stats.norm(0.0, 1.0), stats.lognorm(s=0.3, scale=11.5), stats.uniform(6.0, 12.0)
WIDE = np.linspace(-8.0, 8.0, 161)
LONG = np.arange(LOGNORMAL.ppf(5e-4), LOGNORMAL.isf(5e-4) + 0.3, 0.3)
CUT = [(NORMAL, np.linspace(-2.0, 2.0, 21)), (LOGNORMAL, LONG), (UNIFORM, np.linspace(6.3, 17.7, 39))]
SEEN = np.array([0.5, -1.0, 2.0, 0.0, 1.5])


def product():
    """Four variables, each seen once with an error of 0.5. The guide takes that error for twice as large."""
    seen = SEEN[:4]
    return (
        [NORMAL] * 4,
        [WIDE] * 4,
        lambda points, candidates: across(points, stats.norm.logpdf(seen[points.shape[1]], candidates, 1.0)),
        lambda points: stats.norm.logpdf(seen, points, 0.5).sum(axis=1),
        stats.norm.logpdf(seen, 0.0, np.sqrt(1.25)).sum(),
    )


def two_places():
    """One variable that the likelihood allows at 2 and, half as much, at -1.5."""

    def likelihood(x):
        return np.logaddexp(stats.norm.logpdf(x, 2.0, 0.2), np.log(0.5) + stats.norm.logpdf(x, -1.5, 0.3))

    places = np.array([stats.norm.pdf(2.0, 0.0, np.sqrt(1.04)), 0.5 * stats.norm.pdf(-1.5, 0.0, np.sqrt(1.09))])
    return (
        [NORMAL],
        [WIDE],
        lambda points, candidates: across(points, likelihood(candidates)),
        lambda points: likelihood(points[:, 0]),
        np.log(places.sum()),
    )


def chain(count=5):
    """Variables of which the first and every step to the next are seen with an error of 0.4. The guide of a
    variable has the step to it and not the one from it."""
    step = np.eye(count) - np.eye(count, k=-1)

    def guide(points, candidates):
        before = points[:, -1:] if points.shape[1] else 0.0
        return stats.norm.logpdf(SEEN[points.shape[1]], candidates - before, 0.4) + np.zeros((len(points), 1))

    cover = step @ step.T + 0.16 * np.eye(count)
    return (
        [NORMAL] * count,
        [WIDE] * count,
        guide,
        lambda points: stats.norm.logpdf(SEEN[:count], points @ step.T, 0.4).sum(axis=1),
        stats.multivariate_normal(np.zeros(count), cover).logpdf(SEEN[:count]),
    )


def far_out():
    """A variable that is seen 7.5 standard deviations out in its prior."""
    return (
        [NORMAL],
        [WIDE],
        lambda points, candidates: across(points, stats.norm.logpdf(7.5, candidates, 0.3)),
        lambda points: stats.norm.logpdf(7.5, points[:, 0], 0.3),
        stats.norm.logpdf(7.5, 0.0, np.sqrt(1.09)),
    )


def lognormal_tail():
    """A lognormal variable that is seen above all but a thousandth of its prior, beyond its last cell."""
    exact = integrate.quad(lambda x: LOGNORMAL.pdf(x) * stats.norm.pdf(32.0, x, 0.5), 20.0, 44.0, epsabs=0, epsrel=1e-12)
    return (
        [LOGNORMAL],
        [LONG],
        lambda points, candidates: across(points, stats.norm.logpdf(32.0, candidates, 0.5)),
        lambda points: stats.norm.logpdf(32.0, points[:, 0], 0.5),
        np.log(exact[0]),
    )


def uniform_sum():
    """Two uniform variables whose sum is seen. The guide of the first has the second at the middle of its prior."""
    cuts = np.linspace(6.0, 18.0, 41)[1:-1]

    def guide(points, candidates):
        if points.shape[1] == 0:
            return across(points, stats.norm.logpdf(20.0, candidates + 12.0, 4.0))
        return stats.norm.logpdf(20.0, points[:, :1] + candidates, 1.0)

    def density(total):
        return (12.0 - abs(total - 24.0)) / 144.0 * stats.norm.pdf(20.0, total, 1.0)

    exact = integrate.quad(density, 12.0, 36.0, points=[20.0, 24.0], epsabs=0, epsrel=1e-12)
    return (
        [UNIFORM] * 2,
        [cuts] * 2,
        guide,
        lambda points: stats.norm.logpdf(20.0, points.sum(axis=1), 1.0),
        np.log(exact[0]),
    )


CASES = {case.__name__: case for case in (product, two_places, chain, far_out, lognormal_tail, uniform_sum)}


def across(points, logs):
    """The same guide (cells,) for every point."""
    return np.broadcast_to(logs, (len(points), len(logs)))


def allowed(inside):
    """The log of a likelihood that is one inside a region and zero outside of it."""
    return np.where(inside, 0.0, -np.inf)


def held(results, exact, limit=LIMIT, fair=FAIR):
    """Whether runs have the evidence right on average and report errors that are fair."""
    logs = np.array([result.log_evidence for result in results]) - exact
    errors = np.array([result.log_evidence_error for result in results])
    off = np.expm1(logs)
    assert abs(off.mean()) <= limit * off.std(ddof=1) / np.sqrt(len(off)), (off.mean(), off.std(ddof=1))
    assert fair[0] <= np.std(logs / errors, ddof=1) <= fair[1], np.std(logs / errors, ddof=1)


@pytest.mark.parametrize("name", CASES)
def test_an_evidence_in_closed_form_is_met_on_average_with_errors_that_are_fair(name):
    priors, edges, guide, likelihood, exact = CASES[name]()
    results = [
        sequential_importance(priors, edges, guide, likelihood, np.random.default_rng([seed, 1]), count=COUNT)
        for seed in range(SEEDS)
    ]
    held(results, exact)
    assert all(result.points.shape == (COUNT, len(priors)) for result in results)
    assert max(result.log_ratio.max() for result in results) <= len(priors) * np.log(1 / DEFENSIVE) + 1e-9
    assert min(result.effective_size for result in results) > 100


def test_the_second_place_of_a_variable_has_its_share_of_the_weight():
    priors, edges, guide, likelihood, _ = two_places()
    places = np.array([stats.norm.pdf(2.0, 0.0, np.sqrt(1.04)), 0.5 * stats.norm.pdf(-1.5, 0.0, np.sqrt(1.09))])
    shares = []
    for seed in range(SEEDS):
        result = sequential_importance(priors, edges, guide, likelihood, np.random.default_rng([seed, 2]), count=COUNT)
        shares.append(result.weights[result.points[:, 0] < 0.25].sum())
    off = np.array(shares) - places[1] / places.sum()
    assert abs(off.mean()) <= LIMIT * off.std(ddof=1) / np.sqrt(SEEDS)
    assert 0.05 < places[1] / places.sum() < 0.95 and min(shares) > 0.0


def test_points_that_the_likelihood_rules_out_count_in_the_mean():
    """Two variables whose sum has to be above 1."""
    results = [
        sequential_importance([NORMAL] * 2, [WIDE] * 2, lambda points, candidates: across(points, 0.5 * candidates),
                              lambda points: allowed(points.sum(axis=1) > 1.0), np.random.default_rng([seed, 1]), count=COUNT)
        for seed in range(SEEDS)
    ]
    held(results, stats.norm.logsf(np.sqrt(0.5)), LIMIT_ALONE, FAIR_ALONE)


def test_a_call_in_which_no_point_has_a_likelihood_is_an_evidence_of_zero():
    """A tenth of the prior has a likelihood, and a call has five points: most calls have no point there."""
    stream = np.random.default_rng(13)
    drawn = [
        sequential_importance([NORMAL], [[]], lambda points, candidates: np.zeros((len(points), 1)),
                              lambda points: allowed(points[:, 0] > NORMAL.isf(0.1)), stream, count=5)
        for _ in range(4000)
    ]
    evidences = np.exp([result.log_evidence for result in drawn])
    assert abs(evidences.mean() - 0.1) < 3 * evidences.std() / np.sqrt(len(evidences)) < 0.01
    empty = [result for result in drawn if result.log_evidence == -np.inf]
    assert len(empty) > len(drawn) / 2
    assert all(result.log_evidence_error == np.inf and result.effective_size == 0 and not result.weights.any() for result in empty)


@pytest.mark.parametrize("prior, cuts", CUT)
def test_the_prior_over_the_density_of_a_draw_is_ten_at_most_and_a_draw_lies_wherever_its_prior_does(prior, cuts):
    def one_cell(points, candidates):
        logs = np.full((len(points), len(candidates)), -np.inf)
        logs[:, 3] = 0.0
        return logs

    drawn = sequential_importance([prior], [cuts], one_cell, lambda points: np.zeros(len(points)), np.random.default_rng(3), count=200_000)
    share = prior.cdf(cuts[3]) - prior.cdf(cuts[2])
    assert np.exp(drawn.log_ratio.max()) <= 1 / DEFENSIVE + 1e-9
    assert np.exp(drawn.log_ratio.min()) == pytest.approx(share / (1 - DEFENSIVE + DEFENSIVE * share), rel=1e-9)
    other = (drawn.points[:, 0] <= cuts[2]) | (drawn.points[:, 0] > cuts[3])
    assert other.mean() == pytest.approx(DEFENSIVE * (1 - share), rel=0.05)
    assert drawn.points.min() < cuts[0] and drawn.points.max() > cuts[-1]
    assert abs(drawn.log_evidence) < 5 * drawn.log_evidence_error

    flat = sequential_importance([prior], [cuts], lambda points, candidates: np.zeros((len(points), len(candidates))),
                                 lambda points: np.zeros(len(points)), np.random.default_rng(4), count=200_000)
    assert np.abs(flat.log_ratio).max() < 1e-12
    assert stats.kstest(flat.points[:, 0], prior.cdf).pvalue > 1e-3
    assert np.mean(flat.points[:, 0] > cuts[-1]) == pytest.approx(prior.sf(cuts[-1]), rel=0.2, abs=2e-4)


def test_the_shares_of_the_cells_are_exact_far_out_in_both_tails():
    below, above, mass = _cells(NORMAL, np.linspace(-12.0, 12.0, 241), 0)
    assert abs(mass.sum() - 1) < 1e-12
    assert mass[0] == pytest.approx(NORMAL.cdf(-12.0), rel=1e-12) and mass[-1] == pytest.approx(NORMAL.sf(12.0), rel=1e-12)
    assert mass[1] == pytest.approx(mass[-2], rel=1e-9) and 0 < mass[0] < 1e-30
    assert below[0] == 0 and above[-1] == 0


def test_a_value_has_its_part_of_a_cell_below_it_far_out_on_both_sides():
    cuts = np.linspace(-12.0, 12.0, 241)
    below, above, mass = _cells(NORMAL, cuts, 0)
    for place in (0.01, 0.5, 0.99):
        found = _within(NORMAL, below, above, mass, place)
        low, high = NORMAL.logcdf(found), NORMAL.logsf(found)
        assert np.abs(low - np.log(below + place * mass))[:121].max() < 1e-10
        assert np.abs(high - np.log(above + (1 - place) * mass))[121:].max() < 1e-10
        assert np.all(found[1:] >= cuts - 1e-9) and np.all(found[:-1] <= cuts + 1e-9)

    def halves(points, candidates):
        assert np.abs(np.log(NORMAL.sf(candidates) / (above + 0.5 * mass)))[121:].max() < 1e-10
        return across(points, np.zeros(len(candidates)))

    sequential_importance([NORMAL], [cuts], halves, lambda points: np.zeros(len(points)), np.random.default_rng(10), count=2)


def test_points_that_no_cell_guides_are_drawn_by_the_prior_beside_those_that_one_does():
    def guide(points, candidates):
        logs = across(points, stats.norm.logpdf(1.0, candidates, 0.2)).copy()
        logs[::2] = -np.inf
        return logs

    drawn = sequential_importance([NORMAL], [WIDE], guide, lambda points: np.zeros(len(points)), np.random.default_rng(11), count=4000)
    assert np.abs(drawn.log_ratio[::2]).max() < 1e-12 and np.mean(np.abs(drawn.log_ratio[1::2]) < 1e-12) < 0.01
    assert abs(drawn.points[::2].mean()) < 0.1 and drawn.points[1::2].mean() == pytest.approx(0.9, abs=0.1)


@pytest.mark.parametrize("prior, cuts", CUT)
@pytest.mark.parametrize("end", [0.0, 1.0 - 2.0**-53])
def test_a_stream_at_an_end_of_its_range_draws_a_value_of_the_end_cell(prior, cuts, end):
    class Ends:
        def uniform(self, size):
            return np.full(size, end)

    drawn = sequential_importance([prior], [cuts], lambda points, candidates: across(points, np.zeros(len(candidates))),
                                  lambda points: np.zeros(len(points)), Ends(), count=3)
    assert np.isfinite(drawn.points).all() and np.abs(drawn.log_ratio).max() < 1e-12
    assert np.all(drawn.points >= cuts[-1] if end else drawn.points <= cuts[0])


@pytest.mark.parametrize("constant", [1e16, -1e16])
def test_a_number_in_common_on_a_guide_or_a_likelihood_changes_no_draw_and_no_weight(constant):
    def run(slope, guide=0.0, likelihood=0.0):
        return sequential_importance([NORMAL], [[-1.0, 0.0, 0.3, 4.0]], lambda points, candidates: across(points, slope * candidates + guide),
                                     lambda points: np.full(len(points), likelihood), np.random.default_rng(12), count=COUNT)

    plain, moved = run(0.0), run(0.0, guide=constant)
    assert np.array_equal(plain.points, moved.points) and np.abs(moved.log_ratio).max() < 1e-12
    plain, moved = run(1.0), run(1.0, likelihood=constant)
    assert np.ptp(plain.weights) > 1e-4 and moved.weights == pytest.approx(plain.weights, rel=1e-12)
    assert moved.weights.sum() == pytest.approx(1, rel=1e-12) and 0 < moved.effective_size < COUNT


def test_what_points_say_is_what_their_weights_say():
    with np.errstate(divide="ignore"):
        drawn = WeightedPoints(np.zeros((4, 1)), np.log([1.0, 2.0, 1.0, 1.0]), np.log([1.0, 1.0, 3.0, 0.0]))
    assert drawn.log_evidence == pytest.approx(np.log(6 / 4))
    assert drawn.weights == pytest.approx([1 / 6, 2 / 6, 3 / 6, 0.0])
    assert drawn.effective_size == pytest.approx(36 / 14)
    assert drawn.log_evidence_error == pytest.approx(np.sqrt(5 / 3 / 4) / 1.5)
    assert WeightedPoints(np.zeros((1, 1)), np.zeros(1), np.zeros(1)).log_evidence_error == np.inf


def test_points_may_begin_with_values_of_the_caller_and_with_those_of_a_parent():
    priors, edges, guide, likelihood, exact = chain()
    begun, grown = [], []
    for seed in range(SEEDS):
        stream = np.random.default_rng([seed, 5])
        first = stream.normal(size=(COUNT, 1))
        begun.append(sequential_importance(priors[1:], edges[1:], guide, likelihood, stream, start=first, log_ratio=np.zeros(COUNT)))
        _, _, _, shorter, _ = chain(3)
        parent = sequential_importance(priors[:3], edges[:3], guide, shorter, stream, count=COUNT)
        child = sequential_importance(priors[3:], edges[3:], guide, likelihood, stream, start=parent.points, log_ratio=parent.log_ratio)
        assert np.array_equal(child.points[:, :3], parent.points) and np.all(child.log_ratio != parent.log_ratio)
        grown.append(child)
    held(begun, exact)
    held(grown, exact)
    assert np.all(begun[0].log_ratio <= 4 * np.log(1 / DEFENSIVE) + 1e-9)


def test_a_guide_from_a_first_pass_leaves_the_evidence_right_and_its_points_out():
    priors, edges, guide, likelihood, exact = chain()
    results = []
    for seed in range(SEEDS):
        stream = np.random.default_rng([seed, 6])
        first = sequential_importance(priors, edges, guide, likelihood, stream, count=200)
        mean = first.weights @ first.points
        spread = np.sqrt(first.weights @ (first.points - mean) ** 2 + 0.16)

        def ahead(points, candidates, mean=mean, spread=spread):
            at = points.shape[1]
            logs = guide(points, candidates)
            if at + 1 < len(priors):
                logs = logs + stats.norm.logpdf(SEEN[at + 1], mean[at + 1] - candidates, spread[at + 1])
            return logs

        results.append(sequential_importance(priors, edges, ahead, likelihood, stream, count=COUNT))
    held(results, exact)
    assert all(len(result.points) == COUNT for result in results)


def test_a_guide_without_weight_for_any_cell_leaves_the_prior():
    drawn = sequential_importance([NORMAL], [WIDE], lambda points, candidates: np.full((len(points), len(candidates)), -np.inf),
                                  lambda points: np.zeros(len(points)), np.random.default_rng(7), count=1000)
    assert np.abs(drawn.log_ratio).max() < 1e-12 and drawn.effective_size == pytest.approx(1000)


@pytest.mark.parametrize("stream", [np.random.default_rng, np.random.RandomState, None])
def test_the_streams_of_numpy_and_of_an_ensemble_draw_the_same_twice(stream):
    priors, edges, guide, likelihood, exact = chain()

    def run():
        if stream is None:
            np.random.seed(8)
        return sequential_importance(priors, edges, guide, likelihood, GlobalRandomStream() if stream is None else stream(8), count=500)

    first, second = run(), run()
    assert np.array_equal(first.points, second.points) and first.log_evidence == second.log_evidence
    assert abs(first.log_evidence - exact) < 6 * first.log_evidence_error
    assert first.log_evidence == pytest.approx(logsumexp(first.log_ratio + first.log_likelihood) - np.log(500))


@pytest.mark.parametrize(
    "change, match",
    [
        ({"guide": lambda points, candidates: np.full((len(points), len(candidates)), np.nan)}, "not a number"),
        ({"guide": lambda points, candidates: np.full((len(points), len(candidates)), np.inf)}, "infinite"),
        ({"guide": lambda points, candidates: np.zeros(len(candidates))}, "shape"),
        ({"edges": [WIDE[::-1]]}, "increasing order"),
        ({"edges": [np.array([0.0, np.inf])]}, "finite"),
        ({"edges": [np.array([0.0, 37.6])]}, "a share of the prior of 2e-308 or more"),
        ({"edges": [[5.0, 7.0]], "priors": [UNIFORM]}, "within its prior"),
        ({"priors": [stats.norm(0.0, -1.0)]}, "a share of the prior"),
        ({"edges": [WIDE, WIDE]}, "1 priors"),
        ({"count": None}, "not both"),
        ({"count": 2.7}, "integer"),
        ({"start": np.zeros((10, 1)), "log_ratio": np.zeros(10)}, "not both"),
        ({"log_ratio": np.zeros(10)}, "not both"),
        ({"count": None, "start": np.zeros((10, 1))}, "and their log_ratio"),
        ({"count": None, "start": np.zeros(10), "log_ratio": np.zeros(10)}, "shape"),
        ({"count": None, "start": np.full((10, 1), np.nan), "log_ratio": np.zeros(10)}, "finite"),
        ({"count": None, "start": np.zeros((10, 1)), "log_ratio": np.zeros(9)}, "one finite number for each"),
        ({"count": None, "start": np.zeros((10, 1)), "log_ratio": np.full(10, -np.inf)}, "one finite number for each"),
        ({"log_likelihood": lambda points: np.full(len(points), np.nan)}, "log_likelihood"),
        ({"log_likelihood": lambda points: np.full(len(points), np.inf)}, "log_likelihood"),
        ({"log_likelihood": lambda points: np.zeros((len(points), 1))}, "log_likelihood"),
    ],
)
def test_what_cannot_be_summed_is_refused(change, match):
    given = {
        "priors": [NORMAL],
        "edges": [WIDE],
        "guide": lambda points, candidates: np.zeros((len(points), len(candidates))),
        "log_likelihood": lambda points: np.zeros(len(points)),
        "rng": np.random.default_rng(9),
        "count": 10,
    } | change
    with pytest.raises((ValueError, TypeError), match=match):
        sequential_importance(**given)
