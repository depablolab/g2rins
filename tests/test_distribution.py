# (C) 2025 Gervasio Zaldivar, Yuan Tian
# SPDX-License-Identifier: GPL-3.0-only
import numpy as np
import pytest
from scipy import stats

import g2rins

EPSILON = 0.15
NSTAT = 2000


@pytest.fixture
def rng():
    """Make statistical checks reproducible and independent of test order."""
    return np.random.default_rng(0)


def test_empty_serialize():
    vector = g2rins.StochasticDistribution.get_empty_serial_vector()
    instance = g2rins.StochasticDistribution.from_serial_vector(vector)
    assert instance is None


@pytest.mark.parametrize("a", [0.01, 0.05, 0.1, 0.3, 0.5])
def test_flory_schulz(a, rng):
    """Number fraction of the most probable distribution: geometric repeat-unit
    counts with mean 1/a (a unit repeat-unit mass makes the counts readable as masses)."""

    def mean(a):
        return 1 / a

    def variance(a):
        return (1 - a) / a**2

    def skew(a):
        return (2 - a) / np.sqrt(1 - a)

    value = int(1 / a + 1)
    if value % 2:
        flory_schulz = g2rins.StochasticDistribution.make(f"flory_schulz({a})")
    else:
        flory_schulz = g2rins.FlorySchulz.make(f"flory_schulz({a})")

    assert isinstance(flory_schulz, g2rins.FlorySchulz)
    assert isinstance(flory_schulz, g2rins.CountLaw)
    flory_schulz.bind_repeat_unit_mass(1.0)
    assert flory_schulz.mean_count() == pytest.approx(1 / a)

    # Seeded, because the skewness of a sample this size misses EPSILON by chance in about one run of 300.
    random_mw = flory_schulz.draw_mw(rng=rng)
    assert flory_schulz.prob_mw(random_mw) > 0

    data = np.asarray([flory_schulz.draw_mw(rng=rng) for i in range(4 * NSTAT)])

    assert np.abs((np.mean(data) - mean(a)) / mean(a)) < EPSILON
    assert np.abs((np.var(data) - variance(a)) / variance(a)) < EPSILON
    assert np.abs((stats.skew(data) - skew(a)) / skew(a)) < EPSILON
    assert str(flory_schulz) == f"|flory_schulz({a})|"
    assert flory_schulz.generable

    serial_vector = flory_schulz.get_serial_vector()
    new_instance = g2rins.StochasticDistribution.from_serial_vector(serial_vector)
    assert str(new_instance) == str(flory_schulz)


def test_flory_schulz_propagates_deterministic_sampling_failure(monkeypatch):
    """A deterministic inverse failure must be reported after one attempt.

    Retrying every RuntimeError recursively masks the original diagnostic and
    eventually exhausts the Python stack.
    """
    flory_schulz = g2rins.StochasticDistribution.make("flory_schulz(0.2)")
    flory_schulz.bind_repeat_unit_mass(1.0)
    expected_error = RuntimeError("deterministic inverse failure")
    calls = 0

    def fail_once_then_reject_retry(self, distribution, rng, lower, upper, kwargs):
        nonlocal calls
        calls += 1
        if calls > 1:
            raise AssertionError("Flory-Schulz retried a deterministic failure")
        raise expected_error

    monkeypatch.setattr(
        g2rins.StochasticDistribution,
        "_draw_bounded_mw",
        fail_once_then_reject_retry,
    )

    with pytest.raises(RuntimeError) as caught:
        flory_schulz.draw_mw(
            rng=np.random.default_rng(0),
            lower=10.0,
            upper=20.0,
        )

    assert caught.value is expected_error
    assert calls == 1


def test_flory_schulz_unbounded_draw_uses_stable_exact_sampler():
    """Unbounded draws must not depend on SciPy's generic discrete inverse."""
    flory_schulz = g2rins.StochasticDistribution.make("flory_schulz(0.01)")
    flory_schulz.bind_repeat_unit_mass(1.0)
    actual_rng = np.random.default_rng(0)
    expected_rng = np.random.default_rng(0)

    actual = [flory_schulz.draw_mw(rng=actual_rng) for _ in range(100)]
    expected = [expected_rng.geometric(0.01) for _ in range(100)]

    np.testing.assert_array_equal(actual, expected)


def test_count_law_needs_bound_masses():
    """A count law without bound masses cannot be read in g/mol; binding fixes
    the mass lattice M_end + N * M_unit that draws, bounds and probabilities use."""
    poisson = g2rins.StochasticDistribution.make("poisson(2000.0)")
    assert isinstance(poisson, g2rins.CountLaw)
    with pytest.raises(RuntimeError):
        poisson.draw_mw(np.random.default_rng(0))
    with pytest.raises(RuntimeError):
        poisson.mean_mw()
    serial_vector = poisson.get_serial_vector()
    assert str(g2rins.StochasticDistribution.from_serial_vector(serial_vector)) == str(poisson)

    repeat_unit_mass, end_group_mass = 44.053, 32.042
    poisson.bind_repeat_unit_mass(repeat_unit_mass, end_group_mass)
    assert poisson.mean_mw() == pytest.approx(2000.0)
    assert poisson.support_mw() == (pytest.approx(end_group_mass), np.inf)
    rng = np.random.default_rng(1)
    for _ in range(50):
        mw = poisson.draw_mw(rng, lower=1900.0, upper=2100.0)
        assert 1900.0 <= mw <= 2100.0
        count = (mw - end_group_mass) / repeat_unit_mass
        assert count == pytest.approx(round(count))
        assert poisson.prob_mw(mw) > 0
    # prob_mw is a density per g/mol: the lattice probabilities times the lattice spacing sum to one.
    lattice = end_group_mass + repeat_unit_mass * np.arange(400)
    assert sum(poisson.prob_mw(float(mw)) for mw in lattice) * repeat_unit_mass == pytest.approx(1.0)

    # An Mn at or below the end-group mass is read as zero repeat units.
    poisson.bind_repeat_unit_mass(repeat_unit_mass, 2500.0)
    assert poisson.mean_count() == 0.0
    assert poisson.mean_mw() == pytest.approx(2500.0)
    assert poisson.draw_mw(rng, lower=1.0, upper=3000.0) == pytest.approx(2500.0)


def test_count_law_bounds_keep_their_lattice_points():
    """A bound on a lattice mass M_end + N * M_unit keeps its own count, although the mass
    converts back to the count off by a rounding error (25 repeat units read as 24.999999999999996)."""
    repeat_unit_mass, end_group_mass = 44.053, 32.042
    poisson = g2rins.StochasticDistribution.make("poisson(2000.0)")
    poisson.bind_repeat_unit_mass(repeat_unit_mass, end_group_mass)
    rng = np.random.default_rng(0)

    def lattice_mass(count):
        return end_group_mass + count * repeat_unit_mass

    for count in range(201):
        assert poisson.draw_mw(rng, lower=lattice_mass(count), upper=lattice_mass(count)) == lattice_mass(count)
    assert poisson.draw_mw(rng, lower=1133.367, upper=1133.367) == pytest.approx(1133.367)

    # Inclusive bounds whose count conversion lands just below (50 units) and just above (46 units) the count.
    assert max(poisson.draw_mw(rng, upper=lattice_mass(50)) for _ in range(400)) == lattice_mass(50)
    assert min(poisson.draw_mw(rng, lower=lattice_mass(46)) for _ in range(400)) == lattice_mass(46)

    # Only rounding error is absorbed: bounds 0.001 g/mol inside two adjacent lattice points hold neither, and the error reports g/mol.
    lower, upper = lattice_mass(24) + 1e-3, lattice_mass(25) - 1e-3
    with pytest.raises(g2rins.exception.EmptyTruncatedDistributionSupport) as caught:
        poisson.draw_mw(rng, lower=lower, upper=upper)
    assert (caught.value.lower, caught.value.upper) == (lower, upper)

    # The range form of prob_mw covers the counts in (previous, value].
    counts = stats.poisson(mu=poisson.mean_count())
    for count in range(1, 81):
        mass_range = g2rins.util.RememberAdd(lattice_mass(count))
        mass_range += 2 * repeat_unit_mass
        assert poisson.prob_mw(mass_range) == pytest.approx(counts.pmf(count + 1) + counts.pmf(count + 2))


@pytest.mark.parametrize(("mu", "sigma"), [(100.0, 10.0), (200.0, 100.0), (500.0, 1.0), (600.0, 0.0)])
def test_gauss(mu, sigma, rng):
    def mean(mu, sigma):
        return mu

    def variance(mu, sigma):
        return sigma**2

    def skew(mu, sigma):
        return 0

    gauss = g2rins.StochasticDistribution.make(f"gauss({mu}, {sigma})")
    assert isinstance(gauss, g2rins.Gauss)

    example = gauss.draw_mw(rng=rng)
    assert gauss.prob_mw(example) > 0

    data = np.asarray([gauss.draw_mw(rng=rng) for i in range(NSTAT)])

    assert np.abs((np.mean(data) - mean(mu, sigma)) / mean(mu, sigma)) < EPSILON
    if sigma > 0:
        assert np.abs((np.var(data) - variance(mu, sigma)) / variance(mu, sigma)) < EPSILON

    assert str(gauss) == f"|gauss({mu}, {sigma})|"
    assert gauss.generable

    serial_vector = gauss.get_serial_vector()
    new_instance = g2rins.StochasticDistribution.from_serial_vector(serial_vector)
    assert str(new_instance) == str(gauss)


@pytest.mark.parametrize(("low", "high"), [(10.0, 100.0), (200.0, 1000.0), (50.0, 100.0), (0.0, 600.0)])
def test_uniform(low, high, rng):
    def mean(low, high):
        return 0.5 * (low + high)

    def variance(low, high):
        return 1 / 12.0 * (high - low) ** 2

    def skew(low, high):
        return 0

    uniform = g2rins.StochasticDistribution.make(f"uniform({low}, {high})")
    assert isinstance(uniform, g2rins.Uniform)

    assert uniform.prob_mw(uniform.draw_mw(rng=rng)) > 0

    data = np.asarray([uniform.draw_mw(rng=rng) for i in range(NSTAT)])

    assert np.abs((np.mean(data) - mean(low, high)) / mean(low, high)) < EPSILON
    assert np.abs((np.var(data) - variance(low, high)) / variance(low, high)) < EPSILON

    assert str(uniform) == f"|uniform({low}, {high})|"
    assert uniform.generable

    serial_vector = uniform.get_serial_vector()
    new_instance = g2rins.StochasticDistribution.from_serial_vector(serial_vector)
    assert str(new_instance) == str(uniform)


@pytest.mark.parametrize(("Mw", "factor"), [(11.3e3, 4)])
def test_schulz_zimm(Mw, factor, rng):
    def mean(Mn, z):
        return Mn

    def variance(Mn, z):
        return Mn**2 / z

    Mn = Mw / (1 / factor + 1)
    schulz_zimm = g2rins.StochasticDistribution.make(f"schulz_zimm({Mw}, {Mn})")
    assert isinstance(schulz_zimm, g2rins.SchulzZimm)
    z = schulz_zimm._z

    data = []
    for _i in range(100 * NSTAT):
        data.append(schulz_zimm.draw_mw(rng=rng))
    data = np.asarray(data)

    # x = np.linspace(1e3, 40e3, 1000).astype(int)
    # plt.plot(x, schulz_zimm._distribution.pmf(x, z=schulz_zimm._z, Mn=schulz_zimm._Mn))
    # plt.show()

    assert np.abs((np.mean(data) - mean(Mn, z)) / mean(Mn, z)) < EPSILON
    assert np.abs((np.var(data) ** 0.5 - variance(Mn, z) ** 0.5) / variance(Mn, z) ** 0.5) < EPSILON
    assert str(schulz_zimm) == f"|schulz_zimm({Mw}, {Mn})|"
    assert schulz_zimm.generable

    serial_vector = schulz_zimm.get_serial_vector()
    new_instance = g2rins.StochasticDistribution.from_serial_vector(serial_vector)
    assert str(new_instance) == str(schulz_zimm)


@pytest.mark.parametrize(("M", "D"), [(11.3e3, 1.1), (5.3e3, 1.5), (20.3e3, 2.0)])
def test_log_normal(M, D, rng):
    def mean(M, D):
        return M

    log_normal = g2rins.StochasticDistribution.make(f"log_normal({M}, {D})")
    assert isinstance(log_normal, g2rins.LogNormal)

    data = []
    for _i in range(NSTAT):
        d = log_normal.draw_mw(rng=rng)
        data.append(d)
    data = np.asarray(data)

    # import matplotlib.pyplot as plt
    # x = np.linspace(1e3, 40e3, 1000)
    # plt.plot(x, log_normal._distribution.pdf(x, M=log_normal._M, D=log_normal._D))
    # plt.show()

    assert np.abs((np.mean(data) - mean(M, D))) / mean(M, D) < EPSILON
    assert str(log_normal) == f"|log_normal({M}, {D})|"
    assert log_normal.generable

    serial_vector = log_normal.get_serial_vector()
    new_instance = g2rins.StochasticDistribution.from_serial_vector(serial_vector)
    assert str(new_instance) == str(log_normal)


@pytest.mark.parametrize("M", [11.3e3, 5.3e3, 20.3e3])
def test_poisson(M, rng):
    """poisson(Mn) counts repeat units: once the masses are bound the mass mean
    is Mn and the mass variance is (Mn - M_end) * M_unit."""
    repeat_unit_mass, end_group_mass = 44.053, 18.015

    def mean(M):
        return M

    def variance(M):
        return (M - end_group_mass) * repeat_unit_mass

    poisson = g2rins.StochasticDistribution.make(f"poisson({M})")
    assert isinstance(poisson, g2rins.Poisson)
    poisson.bind_repeat_unit_mass(repeat_unit_mass, end_group_mass)
    assert poisson.mean_count() == pytest.approx((M - end_group_mass) / repeat_unit_mass)
    assert poisson.mean_mw() == pytest.approx(M)

    data = []
    for _i in range(NSTAT):
        d = poisson.draw_mw(rng=rng)
        data.append(d)
    data = np.asarray(data)

    assert np.abs((np.mean(data) - mean(M))) / mean(M) < EPSILON
    assert np.abs((np.var(data) - variance(M))) / variance(M) < EPSILON
    assert str(poisson) == f"|poisson({M})|"
    assert poisson.generable

    serial_vector = poisson.get_serial_vector()
    new_instance = g2rins.StochasticDistribution.from_serial_vector(serial_vector)
    assert str(new_instance) == str(poisson)


def test_count_law_bounds_take_a_lattice_mass_only_within_roundoff():
    """A bound is a lattice mass only up to floating-point roundoff. For methoxy-PEG 2000
    (44.053 g/mol per repeat unit, 32.042 g/mol of end groups), bounds 5e-7 g/mol inside the
    masses of 44 and 45 repeat units hold neither, so the interval is empty; snapped with a
    relative tolerance of 1e-9 on the count, all 100 draws at seed 7 returned one of the two
    masses outside it."""
    repeat_unit_mass, end_group_mass = 44.053, 32.042
    poisson = g2rins.StochasticDistribution.make("poisson(2000)")
    poisson.bind_repeat_unit_mass(repeat_unit_mass, end_group_mass)
    rng = np.random.default_rng(7)
    lower, upper = end_group_mass + 44 * repeat_unit_mass + 5e-7, end_group_mass + 45 * repeat_unit_mass - 5e-7
    with pytest.raises(g2rins.exception.EmptyTruncatedDistributionSupport) as caught:
        poisson.draw_mw(rng, lower=lower, upper=upper)
    assert (caught.value.lower, caught.value.upper) == (lower, upper)

    # The mass computed for exactly 46 units does not convert back to 46 in floating point and is still 46 units.
    exact = end_group_mass + 46 * repeat_unit_mass
    assert (exact - end_group_mass) / repeat_unit_mass != 46
    assert poisson.draw_count(rng, lower=exact, upper=exact) == 46
    assert poisson.draw_mw(rng, lower=exact, upper=exact) == exact
    # One float spacing off is roundoff; a billionth of a g/mol is a different mass.
    assert poisson.draw_count(rng, lower=np.nextafter(exact, np.inf), upper=np.nextafter(exact, np.inf)) == 46
    with pytest.raises(g2rins.exception.EmptyTruncatedDistributionSupport):
        poisson.draw_mw(rng, lower=exact + 1e-9, upper=exact + 1e-9)


def test_poisson_at_its_end_group_mass_has_one_outcome():
    """A poisson at or below its end-group mass draws zero repeat units and nothing else: its
    support is that one mass, and bounds that leave it out are an empty interval at once (the
    draw used to search the counts above it and end in a RuntimeError). Here the target of
    methoxy-PEG 2000 is typed in kg/mol."""
    poisson = g2rins.StochasticDistribution.make("poisson(2.0)")
    poisson.bind_repeat_unit_mass(44.053, 32.042)
    rng = np.random.default_rng(0)
    assert poisson.mean_count() == 0.0
    assert poisson.support_mw() == (32.042, 32.042)
    assert {poisson.draw_mw(rng) for _ in range(20)} == {32.042}
    assert poisson.draw_mw(rng, lower=1.0, upper=40.0) == 32.042
    with pytest.raises(g2rins.exception.EmptyTruncatedDistributionSupport):
        poisson.draw_mw(rng, lower=32.1)
    assert poisson.first_mw_at_or_above(1.0) == 32.042
    assert poisson.first_mw_at_or_above(32.1) == np.inf

    # The same where a negative sequence offset puts the line of the masses below the target.
    # The RAFT multiblock of 3000 and 5000 g/mol blocks (mean block 4000.114 g/mol, 221.336 g/mol
    # of end groups, offset -516.927 g/mol) with its 16 kg/mol target typed in kg/mol: read from
    # the line, which starts at -295.591 g/mol, the law drew 0.078 blocks per chain, although
    # no chain is lighter than its end groups. A target at the end groups is no block either.
    for target in ("16", "221.336"):
        multiblock = g2rins.StochasticDistribution.make(f"poisson({target})")
        multiblock.bind_repeat_unit_mass(4000.114, 221.336, -516.927)
        assert multiblock.mean_count() == 0.0
        assert multiblock.support_mw() == (221.336, 221.336)
        assert multiblock.mean_mw() == 221.336
        assert {multiblock.draw_count(rng) for _ in range(200)} == {0}
    # One g/mol above its end groups the law is read from the line again.
    multiblock = g2rins.StochasticDistribution.make("poisson(222.336)")
    multiblock.bind_repeat_unit_mass(4000.114, 221.336, -516.927)
    assert multiblock.mean_count() == pytest.approx((222.336 - 221.336 + 516.927) / 4000.114)


def test_first_mass_a_nested_budget_can_take():
    """The lightest target above a floor: a count law offers only whole repeat-unit counts, so
    above 1 g/mol a poly(caprolactone) block of 2 kg/mol without end-group mass starts at one
    repeat unit (114.144 g/mol), not at its support's lower end of zero."""
    poisson = g2rins.StochasticDistribution.make("poisson(2000.0)")
    poisson.bind_repeat_unit_mass(114.144, 0.0)
    assert poisson.support_mw()[0] == 0.0
    assert poisson.first_mw_at_or_above(1.0) == pytest.approx(114.144)
    flory_schulz = g2rins.StochasticDistribution.make("flory_schulz(0.05)")
    flory_schulz.bind_repeat_unit_mass(114.144, 18.015)  # a chain with its H and OH ends
    assert flory_schulz.first_mw_at_or_above(1.0) == pytest.approx(132.159)
    gauss = g2rins.StochasticDistribution.make("gauss(2000, 200)")
    assert gauss.first_mw_at_or_above(1.0) == 1.0
    uniform = g2rins.StochasticDistribution.make("uniform(1500, 2500)")
    assert uniform.first_mw_at_or_above(1.0) == 1500.0
    assert uniform.first_mw_at_or_above(2501.0) == np.inf
    # The mean of the draws a nested budget can take: nothing of gauss(2000, 200) lies below the
    # floor, 1.4 % of the broad gauss(2200, 1000) does.
    assert gauss.mean_mw_above(1.0) == pytest.approx(2000.0)
    assert g2rins.StochasticDistribution.make("gauss(2200.0, 1000.0)").mean_mw_above(1.0) == pytest.approx(2236.06, abs=0.05)


def test_count_law_sequence_offset_moves_the_counts_and_not_the_end_groups():
    """A count law binds a sequence offset next to its end-group mass: what the repeat units of a
    chain weigh beyond count times the mean unit. For a RAFT multiblock of 3000 and 5000 g/mol
    blocks written with the light block first (mean block 4000.114 g/mol, 221.336 g/mol of end
    groups, offset -516.927 g/mol), poisson(16000) reads its count from the three masses, and
    no molecular weight is given below the end groups, though the line itself starts below zero."""
    unit, end, offset = 4000.114, 221.336, -516.927
    poisson = g2rins.StochasticDistribution.make("poisson(16000)")
    poisson.bind_repeat_unit_mass(unit, end, offset)
    rng = np.random.default_rng(0)
    assert poisson.mean_count() == pytest.approx((16000.0 - end - offset) / unit)
    assert poisson.mean_mw() == pytest.approx(16000.0 - offset * np.exp(-poisson.mean_count()))
    assert poisson.mw_of_count(0) == end
    assert poisson.support_mw()[0] == end
    assert poisson.mw_of_count(1) == pytest.approx(end + offset + unit)
    # Bounds are read on the line of the three masses: four blocks stand for this mass and no other count does.
    four_blocks = end + offset + 4 * unit
    assert poisson.draw_count(rng, lower=four_blocks, upper=four_blocks) == 4
    assert poisson.draw_mw(rng, lower=four_blocks, upper=four_blocks) == four_blocks
    assert poisson.first_mw_at_or_above(1.0) == end
    assert poisson.draw_mw(rng, lower=end, upper=end) == end
    with pytest.raises(g2rins.exception.EmptyTruncatedDistributionSupport):
        poisson.draw_mw(rng, upper=100)
    assert all(poisson.draw_mw(rng) >= end for _ in range(200))

    # Without an offset the two masses read as before.
    plain = g2rins.StochasticDistribution.make("poisson(16000)")
    plain.bind_repeat_unit_mass(unit, end)
    assert plain.mw_of_count(3) == end + 3 * unit
    assert plain.mean_count() == pytest.approx((16000.0 - end) / unit)
    # The end-group mass is a mass; the offset is any finite number.
    with pytest.raises(ValueError):
        plain.bind_repeat_unit_mass(unit, -1.0)
    with pytest.raises(ValueError):
        plain.bind_repeat_unit_mass(unit, end, np.inf)


def test_count_at_the_end_group_floor_of_a_multiblock():
    """Bounds, the first mass and the means read the masses a law reports, the end-group floor
    included. For the RAFT multiblock written with its light block first (mean block 4000.114
    g/mol, 221.336 g/mol of end groups, sequence offset -516.927 g/mol) a draw of no block
    lies at -295.591 g/mol on the line and is reported at the end groups; one block is
    reported at 3704.523 g/mol. At poisson(16000) 1.7 % of the draws are such chains."""
    unit, end, offset = 4000.114, 221.336, -516.927
    law = g2rins.StochasticDistribution.make("poisson(16000)")
    law.bind_repeat_unit_mass(unit, end, offset)
    mean_count = (16000.0 - end - offset) / unit
    no_block = stats.poisson.pmf(0, mean_count)
    one_block = end + offset + unit
    rng = np.random.default_rng(7)
    assert {law.draw_count(rng, lower=end, upper=end) for _ in range(20)} == {0}
    # The mean of the reported masses lies above the target by the lift of the draws of no block.
    assert law.mean_mw() == pytest.approx(16000.0 - offset * no_block)
    assert law.mean_mw_above(end) == pytest.approx(law.mean_mw())
    assert law.first_mw_at_or_above(np.nextafter(end, np.inf)) == pytest.approx(one_block)
    # Above the end groups a chain holds one block or more: E[N | N >= 1] = mean / P(N >= 1).
    assert law.mean_mw_above(end + 1.0) == pytest.approx(end + offset + unit * mean_count / (1.0 - no_block))
    # A cut-off far in the tail, a thousand blocks: the survival function underflows there, and
    # the mean above it is still that of the law.
    counts = np.arange(1000, 1012)
    weights = np.exp(stats.poisson.logpmf(counts, mean_count) - stats.poisson.logpmf(1000, mean_count))
    assert law.mean_mw_above(end + offset + 1000 * unit) == pytest.approx(end + offset + unit * np.average(counts, weights=weights), rel=1e-12)

    # prob_mw reads the reported masses too. The draws of no block are found at the end groups:
    # in a range that ends there or holds them, and in the density at that mass. Read from the
    # line, the range (220.336, 221.336] held nothing and the 1.7 % lay at -295.591 g/mol.
    one_block_share = stats.poisson.pmf(1, mean_count)
    up_to_the_end_groups = g2rins.util.RememberAdd(0.0)
    up_to_the_end_groups += end
    assert law.prob_mw(up_to_the_end_groups) == pytest.approx(no_block)
    around_the_end_groups = g2rins.util.RememberAdd(end - 1.0)
    around_the_end_groups += 2.0
    assert law.prob_mw(around_the_end_groups) == pytest.approx(no_block)
    below_the_end_groups = g2rins.util.RememberAdd(end + offset - 1.0)
    below_the_end_groups += 2.0
    assert law.prob_mw(below_the_end_groups) == 0.0
    up_to_one_block = g2rins.util.RememberAdd(end)
    up_to_one_block += one_block - end + 1.0
    assert law.prob_mw(up_to_one_block) == pytest.approx(one_block_share)
    assert law.prob_mw(end) == pytest.approx(no_block / unit)
    assert law.prob_mw(end - 1.0) == 0.0
    assert law.prob_mw(end + offset) == 0.0
    assert law.prob_mw(one_block) == pytest.approx(one_block_share / unit)
    # A density per g/mol: over the masses the law reports it sums to one.
    reported = [end] + [end + offset + count * unit for count in range(1, 40)]
    assert sum(law.prob_mw(mass) for mass in reported) * unit == pytest.approx(1.0)


def test_several_counts_share_the_end_group_floor():
    """Constructed, not a polymer, and so an exception to the rule that test inputs are real
    polymers: a binding no string produces, kept because no real binding puts two counts at
    the end-group mass. With 100 g/mol per unit, 100 g/mol of end groups and a sequence offset
    of -100 g/mol, a draw of no unit lies at 0 g/mol on the line and is lifted to the end
    groups, where a draw of one unit lies anyway. Bounds, means and probabilities take the two
    counts together."""
    law = g2rins.StochasticDistribution.make("poisson(150)")
    law.bind_repeat_unit_mass(100, 100, -100)
    rng = np.random.default_rng(7)
    assert {law.draw_count(rng, lower=100, upper=100) for _ in range(40)} == {0, 1}
    # Only the draw of no unit is lifted, by 100 g/mol.
    assert law.mean_mw() == pytest.approx(150 + 100 * np.exp(-1.5))
    assert law.mean_mw_above(100) == pytest.approx(law.mean_mw())
    assert law.first_mw_at_or_above(np.nextafter(100.0, np.inf)) == 200
    # The next mass is 200 g/mol. E[N | N >= 2] = mean * P(N >= 1) / P(N >= 2).
    assert law.mean_mw_above(101) == pytest.approx(150 * stats.poisson.sf(0, 1.5) / stats.poisson.sf(1, 1.5))
    at_the_floor = stats.poisson.cdf(1, 1.5)
    up_to_the_floor = g2rins.util.RememberAdd(0.0)
    up_to_the_floor += 100.0
    assert law.prob_mw(up_to_the_floor) == pytest.approx(at_the_floor)
    assert law.prob_mw(100.0) == pytest.approx(at_the_floor / 100)
    assert law.prob_mw(99.0) == 0.0
    assert law.prob_mw(200.0) == pytest.approx(stats.poisson.pmf(2, 1.5) / 100)


def test_mean_above_a_cut_off_is_in_molecular_weight_units():
    """The mean of the draws at or above a molecular weight, for a count law and for a
    log-normal law. Methoxy-PEG, 44.053 g/mol per unit and 32.042 g/mol of end groups: the
    chains of flory_schulz(0.05) that weigh 500 g/mol or more hold 11 units or more, and a
    geometric law that has drawn 10 units holds 20 more on average, so they average 30 units,
    1353.632 g/mol. The chains of poisson(2000) above 2100 g/mol hold 47 units or more. A
    polymer with log_normal(2000, 1.5) has 45 % of its chains below 1500 g/mol; the others
    average 2818.48 g/mol."""
    unit, end = 44.053, 32.042
    flory = g2rins.StochasticDistribution.make("flory_schulz(0.05)")
    flory.bind_repeat_unit_mass(unit, end)
    assert flory.mean_mw_above(500) == pytest.approx(end + 30 * unit)
    poisson = g2rins.StochasticDistribution.make("poisson(2000)")
    poisson.bind_repeat_unit_mass(unit, end)
    mean_count = (2000.0 - end) / unit
    # E[N | N >= 47] = mean * P(N >= 46) / P(N >= 47)
    assert poisson.mean_mw_above(2100) == pytest.approx(end + unit * mean_count * stats.poisson.sf(45, mean_count) / stats.poisson.sf(46, mean_count))
    log_normal = g2rins.StochasticDistribution.make("log_normal(2000,1.5)")
    sigma = np.sqrt(np.log(1.5))
    reference = stats.lognorm(s=sigma, scale=2000.0 * np.exp(-sigma * sigma / 2))
    assert log_normal.mean_mw_above(1500) == pytest.approx(reference.expect(lambda mass: mass, lb=1500, conditional=True), rel=1e-6)
    assert log_normal.mean_mw_above(1500) == pytest.approx(2818.48, abs=0.01)
    assert log_normal.mean_mw_above(1.0) == pytest.approx(2000.0)
