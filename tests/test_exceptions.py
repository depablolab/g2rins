# (C) 2025 Gervasio Zaldivar, Yuan Tian
# SPDX-License-Identifier: GPL-3.0-only

import copy
import pickle
import warnings

import lark
import numpy as np
import pytest

import g2rins
from g2rins.atom import AtomSymbol


@pytest.mark.parametrize(
    "diagnostic",
    [
        g2rins.exception.ParsingError("missing symbol"),
        g2rins.exception.MissingAtomSymbol("Atom"),
        g2rins.exception.TooManyTokens("Atom", "C", "N"),
        g2rins.exception.UnsupportedBondDescriptor("[<]", "O=[<]C[>]", 2),
        g2rins.exception.IncompatibleBondTypeBondConnector("=", "-", "C=[<][>]C"),
        g2rins.exception.UnsupportedChiralConnectorPosition("[C@H]", ("[<]", "[<1]"), "[<]|[<1][C@H](C)C[>]", "[<,<1]"),
    ],
)
@pytest.mark.parametrize("copy_method", ["pickle", "deepcopy"])
def test_parser_and_descriptor_diagnostics_preserve_context(diagnostic, copy_method):
    restored = pickle.loads(pickle.dumps(diagnostic)) if copy_method == "pickle" else copy.deepcopy(diagnostic)
    assert type(restored) is type(diagnostic)
    assert restored.args == diagnostic.args
    assert vars(restored) == vars(diagnostic)
    assert str(restored) == str(diagnostic)


@pytest.mark.parametrize(
    "diagnostic",
    (
        g2rins.exception.DeadSamplingPath("nested target"),
        g2rins.exception.EmptyTruncatedDistributionSupport(
            "nested distribution",
            1.0,
            2.0,
        ),
        g2rins.exception.DiscardedSamplingPaths(
            3,
            (("DeadSamplingPath", 2), ("EmptyTruncatedDistributionSupport", 1)),
        ),
        g2rins.exception.NoValidGenerationSource(False),
        g2rins.exception.NoValidGenerationSource(True),
        g2rins.exception.TruncatedNestedDistribution("|gauss(900.0, 400.0)|", "|uniform(1000.0, 1000.0)|", 0.381, 1, 0),
    ),
)
def test_sampling_path_diagnostics_pickle_roundtrip(diagnostic):
    """Sampling diagnostics must cross future process-worker boundaries intact."""
    restored = pickle.loads(pickle.dumps(diagnostic))

    assert type(restored) is type(diagnostic)
    assert restored.args == diagnostic.args
    assert str(restored) == str(diagnostic)


@pytest.mark.parametrize("invalid_name", ("Alfred", "Hitch"))
def test_unknown_distribution(invalid_name):
    with pytest.raises(lark.exceptions.UnexpectedCharacters):
        g2rins.G2rins.make("C{[$] [$]CC[$];; [$]}" + f"|{invalid_name}(4, 3)|C")

    with pytest.raises(g2rins.exception.UnknownDistribution):
        g2rins.StochasticDistribution.make(f"{invalid_name}(4, 3)")


def test_unsupported_big_smiles_features(big_smiles_features_unsupported):
    for smi in big_smiles_features_unsupported:
        with pytest.raises(g2rins.exception.UnsupportedBigSMILES):
            try:
                g2rins.G2rins.make(smi)
            except lark.exceptions.VisitError as exc:
                raise exc.__context__  # trunk-ignore(ruff/B904)


@pytest.mark.skip(reason="TODO: rewrite these so they pass the G2RINS grammar and reach the UnsupportedBigSMILES refusal instead of failing to parse")
def test_big_smiles_features_to_rewrite(big_smiles_features_to_rewrite):
    for smi in big_smiles_features_to_rewrite:
        with pytest.raises(g2rins.exception.UnsupportedBigSMILES):
            try:
                g2rins.G2rins.make(smi)
            except lark.exceptions.VisitError as exc:
                raise exc.__context__  # trunk-ignore(ruff/B904)


@pytest.mark.parametrize("invalid_smiles", [])
def test_double_bond_symbol_smiles(invalid_smiles):
    with pytest.raises(g2rins.exception.DoubleBondSymbolDefinition):
        g2rins.Smiles.make(invalid_smiles)


invalid_bond_connector_sequence = [
    "{[] [>]CC[>][<];; []}|gauss(400.,50.)|",
    "{[] [<]N(CC[>][<])N[>], [>]CC[<]; [$][H], [<]Br; []}|gauss(100.,20.)|",
    "{[<] [<]NN[>], [$]CC[$][$]; [$][H], [<]Br; [>]}|gauss(400.,20.)|",
    "{[<] [<]NN[>], [>]CC[<]; [$][$][H], [<]Br; [>]}|gauss(100.,14.)|",
]


@pytest.mark.parametrize("stochastic_smi", invalid_bond_connector_sequence)
def test_bond_connector_sequence(stochastic_smi):
    with pytest.raises(g2rins.exception.ConcatenatedBondConnectors):
        try:
            g2rins.StochasticObject.make(stochastic_smi)
        except lark.exceptions.VisitError as exc:
            raise exc.__context__  # trunk-ignore(ruff/B904)


valid_concatenated_bond_connectors = [
    "{[] [>]CC[>][<];; []}",
    "{[] [<]N(CC[>][<])N[>], [>]CC[<]; [$][H], [<]Br; []}",
    "{[<] [<]NN[>], [$]CC[$][$]; [$][H], [<]Br; [>]}",
]


@pytest.mark.parametrize("stochastic_smi", valid_concatenated_bond_connectors)
def test_valid_concatenated_bond_connectors(stochastic_smi):
    g2rins.StochasticObject.make(stochastic_smi)


invalid_monomer_stochastic = [
    "{[] [$]CC;; []}",
    "{[] CC ;;[]}",
    "{[] [$]CC[$], CC; [$]Br; []}",
    "{[$] [$]CC[$], [$]CC; [$]Br ;[$]}",
    "{[<] [>]CC, [<]C([$])C[>]; [$]Br; [>]}",
]


@pytest.mark.parametrize("stochastic_smi", invalid_monomer_stochastic)
def test_invalid_monomer_stochastic(stochastic_smi):
    with pytest.raises(g2rins.exception.MonomerHasTwoOrMoreBondConnectors):
        try:
            g2rins.StochasticObject.make(stochastic_smi)
        except lark.exceptions.VisitError as exc:
            raise exc.__context__  # trunk-ignore(ruff/B904)

    with pytest.raises(g2rins.exception.IncorrectNumberOfBondConnectors):
        try:
            g2rins.StochasticObject.make(stochastic_smi)
        except lark.exceptions.VisitError as exc:
            raise exc.__context__  # trunk-ignore(ruff/B904)


invalid_end_stochastic = [
    "{[] [$]CC[$]; C; []}",
    "{[] [$]CC[$]; [$]Br, N; []}",
]


@pytest.mark.parametrize("stochastic_smi", invalid_end_stochastic)
def test_invalid_end_stochastic(stochastic_smi):
    with pytest.raises(g2rins.exception.EndGroupHasBondConnectors):
        try:
            g2rins.StochasticObject.make(stochastic_smi)
        except lark.exceptions.VisitError as exc:
            raise exc.__context__  # trunk-ignore(ruff/B904)

    with pytest.raises(g2rins.exception.IncorrectNumberOfBondConnectors):
        try:
            g2rins.StochasticObject.make(stochastic_smi)
        except lark.exceptions.VisitError as exc:
            raise exc.__context__  # trunk-ignore(ruff/B904)


@pytest.mark.parametrize(
    "smi",
    [
        "{[] [$]CCC[$];; []}|poisson(10)|",
        "{[] [$][C-][$];; []}|flory_schulz(0.8)|",
    ],
)
def test_warn_empty_terminal_bond_connector_without_end_groups(smi):
    with pytest.warns(g2rins.exception.NoExplicitInitiation):
        g2rins.G2rins.make(smi)
    with pytest.warns(g2rins.exception.NoExplicitTermination):
        g2rins.G2rins.make(smi)


@pytest.mark.parametrize("smi", [])
def test_warn_no_initiation_for_stochastic_object(smi):
    with pytest.warns(g2rins.exception.NoInitiationForStochasticObject):
        obj = g2rins.G2rins.make(smi)
        obj.get_graph_creator()


@pytest.mark.parametrize("smi", ["{[$] [>]CC[<];; [>]}|flory_schulz(0.9)|"])
def test_warn_stochastic_missing_path(smi):
    with pytest.warns(g2rins.exception.StochasticMissingPath):
        obj = g2rins.G2rins.make(smi)
        obj.get_graph_creator()


@pytest.mark.parametrize("smi", ["{[] [<]CC(C[NH3+])[>].[Cl-].[Cl-]; C[>]; [<][H] []}|poisson(500.0)|"])
def test_warn_counterion_fallback_and_imbalance(smi):
    # The surplus second Cl- finds no remaining opposite-charge site (falls
    # back to the first atom) and leaves the unit with a net charge.
    with pytest.warns(g2rins.exception.UnmatchedCounterion):
        g2rins.G2rins.make(smi).get_graph_creator()
    with pytest.warns(g2rins.exception.CounterionChargeImbalance):
        g2rins.G2rins.make(smi).get_graph_creator()


def test_warn_truncated_nested_distribution():
    smi = "{[] [<]CC(C)O[>]; {[] [<]CCO[>]; CO[>]; [<]}|gauss(900.0, 400.0)|[>]; [<][H] []}|uniform(1000.0, 1000.0)|"
    graph_creator = g2rins.G2rins.make(smi).get_graph_creator()
    with pytest.warns(g2rins.exception.TruncatedNestedDistribution) as caught:
        ensemble_creator = graph_creator.get_ensemble_creator()
    (warning,) = (w.message for w in caught if isinstance(w.message, g2rins.exception.TruncatedNestedDistribution))
    assert (warning.inner, warning.outer) == ("|gauss(900.0, 400.0)|", "|uniform(1000.0, 1000.0)|")
    assert (warning.inner_id, warning.outer_id) == (1, 0)
    assert warning.overlapped_mass == pytest.approx(0.40, abs=0.05)
    # Once per ensemble creator: creating an ensemble does not repeat it.
    with warnings.catch_warnings():
        warnings.simplefilter("error", g2rins.exception.TruncatedNestedDistribution)
        ensemble_creator.create_ensemble(1, seed=0)


def test_no_warning_for_separated_nested_distribution():
    smi = "{[] [<]CC(C)O[>]; {[] [<]CCO[>]; CO[>]; [<]}|gauss(900.0, 100.0)|[>]; [<][H] []}|gauss(3000.0, 300.0)|"
    graph_creator = g2rins.G2rins.make(smi).get_graph_creator()
    with warnings.catch_warnings():
        warnings.simplefilter("error", g2rins.exception.TruncatedNestedDistribution)
        graph_creator.get_ensemble_creator()


# One nested object as the initiator of its parent: object 1 nested in object 0.
NESTED_PAIR_SMI = "{{[] [<]CC(C)O[>]; {{[] [<]CCO[>]; CO[>]; [<]}}|{nested}|[>]; [<][H] []}}|{parent}|"


def _nested_overlap_warnings(smi):
    """Overlap warnings raised while the ensemble creator of a string is built."""
    graph_creator = g2rins.G2rins.make(smi).get_graph_creator()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        graph_creator.get_ensemble_creator()
    return [w.message for w in caught if isinstance(w.message, g2rins.exception.TruncatedNestedDistribution)]


def test_warn_nested_object_without_atoms_of_its_own():
    """A lactide chain grown from benzyl alcohol with multiblock segments, each segment
    (object 1) a run of 2000 g/mol caprolactone blocks (object 2) and 1000 g/mol glycolide
    blocks (object 3). Object 1 holds no atoms of its own, so no node lists it first; it is
    still compared with its parent, object 0. The user mistake: the segment is given the
    8000 g/mol of the whole chain, so half of its draws exceed the chain's."""
    blocks = "[<]{[>] [<]C(=O)CCCCCO[>];; [<]}|gauss(2000.0, 200.0)|[>], [<]{[>] [<]C(=O)CO[>];; [<]}|gauss(1000.0, 100.0)|[>]"
    smi = f"{{[] [<]C(=O)C(C)O[>], [<]{{[>] {blocks};; [<]}}|gauss(8000.0, 1500.0)|[>]; c1ccccc1CO[>]; [<][H] []}}|gauss(8000.0, 800.0)|"
    (warning,) = _nested_overlap_warnings(smi)
    assert (warning.inner, warning.outer) == ("|gauss(8000.0, 1500.0)|", "|gauss(8000.0, 800.0)|")
    assert (warning.inner_id, warning.outer_id) == (1, 0)
    assert warning.overlapped_mass == pytest.approx(0.50, abs=0.05)


@pytest.mark.parametrize(
    ("parent", "warns"),
    [
        # Exact overlaps of mPEG 2000, gauss(2000, 200), with the diblock: 8.3% and 2.6%, on either side of the 5% threshold.
        ("gauss(2500.0, 300.0)", True),
        ("gauss(2700.0, 300.0)", False),
    ],
)
def test_nested_overlap_threshold(parent, warns):
    found = _nested_overlap_warnings(NESTED_PAIR_SMI.format(nested="gauss(2000.0, 200.0)", parent=parent))
    assert bool(found) is warns


def test_warn_each_overlapping_nested_object():
    """Two nested objects with the same distribution are both reported and told apart by their ids:
    the caprolactone and lactide blocks of a multiblock grown from benzyl alcohol, 2000 g/mol
    each. The user mistake: the multiblock is given little more than the mass of one block."""
    nested = "gauss(2000.0, 400.0)"
    smi = f"{{[] [<]{{[>] [<]C(=O)CCCCCO[>];; [<]}}|{nested}|[>], [<]{{[>] [<]C(=O)C(C)O[>];; [<]}}|{nested}|[>]; c1ccccc1CO[>]; [<][H] []}}|gauss(2500.0, 300.0)|"
    found = _nested_overlap_warnings(smi)
    assert sorted((warning.inner_id, warning.outer_id) for warning in found) == [(1, 0), (2, 0)]
    for warning in found:
        assert (warning.inner, warning.outer) == ("|gauss(2000.0, 400.0)|", "|gauss(2500.0, 300.0)|")
        # Exact overlap of gauss(2000, 400) with gauss(2500, 300): 15.9%.
        assert warning.overlapped_mass == pytest.approx(0.16, abs=0.04)
    assert len({str(warning) for warning in found}) == 2


@pytest.mark.parametrize(
    ("nested", "parent"),
    [
        # mPEG 2000 inside a diblock that stops on its mass, the diblock's target too close to the block's.
        ("uniform(1800.0, 2200.0)", "uniform(2000.0, 2400.0)"),
        ("schulz_zimm(2200.0, 2000.0)", "schulz_zimm(2900.0, 2500.0)"),
        ("log_normal(2000.0, 1.1)", "log_normal(2500.0, 1.2)"),
        ("poisson(2000.0)", "gauss(2500.0, 300.0)"),
        # Not how mPEG is made (flory_schulz is a step-growth law): the check has to draw from every law.
        ("flory_schulz(0.02)", "gauss(4000.0, 400.0)"),
    ],
)
def test_warn_truncated_nested_distribution_for_every_distribution(nested, parent):
    """A pair that overlaps is reported whatever the nested distribution is: a distribution the check failed to draw from would be skipped silently."""
    (warning,) = _nested_overlap_warnings(NESTED_PAIR_SMI.format(nested=nested, parent=parent))
    assert (warning.inner, warning.outer) == (f"|{nested}|", f"|{parent}|")


@pytest.mark.parametrize(
    ("nested", "parent", "overlapped_mass"),
    [
        # mPEG 2000 in a poly(propylene oxide) diblock of 2300 and of 2500 g/mol: 11% and 7% of the mPEG draws exceed the diblock's.
        ("gauss(2000.0, 200.0)", "poisson(2300.0)", 0.11),
        ("poisson(2000.0)", "poisson(2500.0)", 0.07),
    ],
)
def test_warn_nested_overlap_under_a_poisson_parent_grown_from_the_nested_object(nested, parent, overlapped_mass):
    """A Poisson parent whose chains all start from the nested object grows to the molecular weight drawn from its law:
    that target limits the nested one, so the pair is compared like a pair of mass laws."""
    (warning,) = _nested_overlap_warnings(NESTED_PAIR_SMI.format(nested=nested, parent=parent))
    assert (warning.inner, warning.outer) == (f"|{nested}|", f"|{parent}|")
    assert warning.overlapped_mass == pytest.approx(overlapped_mass, abs=0.03)


def test_no_nested_overlap_warning_under_a_flory_schulz_parent():
    """A flory_schulz parent stops on its repeat-unit count, also where its chains start from the nested object, and sets no limit:
    mPEG 2000 with a short poly(propylene oxide) block, 23% of its draws above the diblock's, is not reported.
    Not how such a block is made (flory_schulz is a step-growth law): the rule is the one of the law, not of the chemistry."""
    assert _nested_overlap_warnings(NESTED_PAIR_SMI.format(nested="gauss(2000.0, 300.0)", parent="flory_schulz(0.2)")) == []


# Nested objects as the repeat units of their parent: caprolactone blocks (object 1) and lactide blocks (object 2) grown from benzyl alcohol.
NESTED_BLOCKS_SMI = "{{[] [<]{{[>] [<]C(=O)CCCCCO[>];; [<]}}|{nested}|[>], [<]{{[>] [<]C(=O)C(C)O[>];; [<]}}|{nested}|[>]; c1ccccc1CO[>]; [<][H] []}}|{parent}|"


@pytest.mark.parametrize("parent", ["poisson(2500.0)", "flory_schulz(0.2)"])
def test_no_nested_overlap_warning_under_a_parent_that_stops_on_a_count(parent):
    """A parent that stops on a repeat-unit count sets no limit for its nested objects, so a nested distribution that reaches
    above it is not truncated. A multiblock of 2000 g/mol blocks whose chain is given 2500 g/mol, or five blocks on average
    by step growth: the chain holds the blocks drawn for it, each with its own target. Under gauss(2500, 300) both blocks are
    reported, 16% of their draws above the chain's."""
    assert len(_nested_overlap_warnings(NESTED_BLOCKS_SMI.format(nested="gauss(2000.0, 400.0)", parent="gauss(2500.0, 300.0)"))) == 2
    assert _nested_overlap_warnings(NESTED_BLOCKS_SMI.format(nested="gauss(2000.0, 400.0)", parent=parent)) == []


# Three levels: an mPEG block (object 2) in a poly(propylene oxide) diblock (object 1) in a poly(butylene oxide) chain (object 0).
NESTED_TRIPLE_SMI = "{{[] [<]CC(CC)O[>]; {{[] [<]CC(C)O[>]; {{[] [<]CCO[>]; CO[>]; [<]}}|{inner}|[>]; [<]}}|{middle}|[>]; [<][H] []}}|{outer}|"


@pytest.mark.parametrize(
    ("inner", "middle", "outer", "pairs"),
    [
        # Exact overlap of the mPEG block with the diblock: 15.9%. None of its draws exceeds the whole chain's.
        ("gauss(2000.0, 400.0)", "gauss(2500.0, 300.0)", "gauss(8000.0, 800.0)", [(2, 1)]),
        # The diblock has a Poisson law and starts from the mPEG block, so it grows to its drawn mass and limits the block: both pairs
        # are reported (34% and 19%). The mPEG block is not compared with the whole chain, although 13% of its draws exceed the
        # chain's. The user mistake: the chain is given little more than the diblock.
        ("gauss(2000.0, 300.0)", "poisson(2300.0)", "gauss(2400.0, 200.0)", [(1, 0), (2, 1)]),
    ],
)
def test_nested_overlap_compares_the_immediate_parent_only(inner, middle, outer, pairs):
    """A nested target is drawn below the target of its immediate parent, whatever the levels above hold."""
    found = _nested_overlap_warnings(NESTED_TRIPLE_SMI.format(inner=inner, middle=middle, outer=outer))
    assert [(warning.inner_id, warning.outer_id) for warning in found] == pairs


def test_two_builds_report_the_same_overlapped_mass():
    """The check draws from a generator with a fixed seed, so building the same string again reports the same number."""
    smi = NESTED_PAIR_SMI.format(nested="gauss(2000.0, 400.0)", parent="gauss(2500.0, 300.0)")
    (first,), (second,) = _nested_overlap_warnings(smi), _nested_overlap_warnings(smi)
    assert first.overlapped_mass == second.overlapped_mass


def test_nested_overlap_check_leaves_the_random_streams_alone():
    """The check draws from a generator of its own: numpy's global state and the library generator are as they were before the build."""
    graph_creator = g2rins.G2rins.make(NESTED_PAIR_SMI.format(nested="gauss(2000.0, 400.0)", parent="gauss(2500.0, 300.0)")).get_graph_creator()
    numpy_state = np.random.get_state()
    library_state = g2rins.util.get_global_rng().bit_generator.state
    with pytest.warns(g2rins.exception.TruncatedNestedDistribution):
        graph_creator.get_ensemble_creator()
    for before, after in zip(numpy_state, np.random.get_state(), strict=True):
        assert np.array_equal(before, after)
    assert g2rins.util.get_global_rng().bit_generator.state == library_state


def test_nested_distribution_that_cannot_draw_does_not_fail_the_build():
    """A typo case: mPEG 2000 with the bounds typed in the wrong order. uniform with its low bound above its high bound cannot draw. The overlap check skips the pair, so building the ensemble creator neither raises nor warns about it."""
    smi = NESTED_PAIR_SMI.format(nested="uniform(2200.0, 1800.0)", parent="gauss(5000.0, 500.0)")
    assert _nested_overlap_warnings(smi) == []


@pytest.mark.parametrize("numpy_invalid", ["warn", "raise"])
def test_nested_distribution_that_draws_nan_does_not_fail_the_build(numpy_invalid):
    """A typo case: a lactide block kept in the string with weight 0, its dispersity typed as 0.9. log_normal with a
    dispersity below 1 draws NaN, which numpy reports as an invalid value. No chain uses the block, so the chains are
    built as they were before the check existed, also where warnings are errors or numpy raises on invalid values."""
    smi = "{[] [<]{[>] [<]C(=O)CCCCCO[>];; [<]}|gauss(2000.0, 200.0)|[>], [<]{[>] [<]C(=O)C(C)O[>];; [<]}|log_normal(2000.0, 0.9)|[>]|0|; c1ccccc1CO[>]; [<][H] []}|gauss(8000.0, 800.0)|"
    graph_creator = g2rins.G2rins.make(smi).get_graph_creator()
    with warnings.catch_warnings(), np.errstate(invalid=numpy_invalid):
        warnings.simplefilter("error")
        ensemble_creator = graph_creator.get_ensemble_creator()
        ensemble = ensemble_creator.create_ensemble(3, seed=0, output_format="smiles", ensemble_info=True)
    assert len(ensemble.chains) == 3


@pytest.mark.parametrize("total", ["1220.465", "1220.464999999999"])
def test_nested_count_target_within_roundoff_of_the_parent_target_is_not_overlap(total):
    """A rounding case: mPEG 1000 with a poisson law in a diblock whose fixed total is the mass of mPEG with 27 EO
    units, typed to three decimals or computed a few floating-point spacings low. The mass the law gives 27 units can
    lie a spacing above the typed number and lies above the computed one. The sampler reads such a total as that mass
    and builds the block, so the block is not overlap: either total reports what a total one thousandth of a g/mol
    higher reports, the 12% of blocks with 28 units or more."""
    (at_the_mass,), (above_it,) = (
        _nested_overlap_warnings(NESTED_PAIR_SMI.format(nested="poisson(1000.0)", parent=f"uniform({parent_total}, {parent_total})")) for parent_total in (total, "1220.466")
    )
    assert at_the_mass.overlapped_mass == above_it.overlapped_mass
    assert at_the_mass.overlapped_mass == pytest.approx(0.12, abs=0.04)


def test_nested_count_law_below_its_end_group_mass_is_all_overlap():
    """A constructed boundary: an mPEG block whose poisson mean is typed below the mass of its methoxy end, so every
    target is that end-group mass (CountLawBelowEndGroups says so), in a diblock whose fixed total lies one
    floating-point spacing below it. The sampler allows for roundoff where it turns a limit into a repeat-unit count,
    not at the end-group mass: no nested target fits and no chain is built, so all of the block's draws are overlap."""
    nested = "poisson(31.0)"
    # The end-group mass as the law holds it does not depend on the parent, so it is read from a build with a usual diblock.
    with pytest.warns(g2rins.exception.CountLawBelowEndGroups):
        usual = g2rins.G2rins.make(NESTED_PAIR_SMI.format(nested=nested, parent="gauss(5000.0, 500.0)")).get_graph_creator().get_ensemble_creator()
    end_group_mass = usual.get_distributions()[1].support_mw()[0]
    total = float(np.nextafter(end_group_mass, 0.0))
    graph_creator = g2rins.G2rins.make(NESTED_PAIR_SMI.format(nested=nested, parent=f"uniform({total!r}, {total!r})")).get_graph_creator()
    with pytest.warns(g2rins.exception.TruncatedNestedDistribution) as caught:
        ensemble_creator = graph_creator.get_ensemble_creator()
    (warning,) = (w.message for w in caught if isinstance(w.message, g2rins.exception.TruncatedNestedDistribution))
    assert (warning.inner_id, warning.outer_id, warning.overlapped_mass) == (1, 0, 1.0)
    assert ensemble_creator.get_distributions()[1].support_mw()[0] == end_group_mass
    with pytest.raises(g2rins.exception.EmptyTruncatedDistributionSupport), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ensemble_creator.create_ensemble(1, seed=0, max_number_of_discarded_chains=1)


@pytest.mark.parametrize(
    "smi",
    [
        "{[] [<]=CC[>]; [H][>]; [<][H] []}|gauss(400,10)|",
        "{[] [$]=CC[$]; [H][$]; [$][H] []}|gauss(400,10)|",
        "{[] [<]=CC#[>]; C[>]; [<][H] []}|gauss(500, 50)|",
    ],
)
def test_incompatible_bond_order_at_bond_connectors_raises(smi):
    # Connector paths are merged when the generative graph is requested, so the error surfaces there, not at parse time.
    with pytest.raises(g2rins.exception.IncompatibleBondTypeBondConnector):
        g2rins.G2rins.make(smi).get_graph_creator().get_generative_graph()


def test_incompatible_bond_order_error_from_a_string_round_trips():
    # A polyene misspelt with '=' on one bond connector only.
    with pytest.raises(g2rins.exception.IncompatibleBondTypeBondConnector) as caught:
        g2rins.G2rins.make("{[] [<]=CC[>]; [H][>]; [<][H] []}|gauss(400,10)|").get_graph_creator().get_generative_graph()
    diagnostic = caught.value
    assert (diagnostic.bond_type_lhs, diagnostic.bond_type_rhs) in {("=", "-"), ("-", "=")}
    for restored in (pickle.loads(pickle.dumps(diagnostic)), copy.deepcopy(diagnostic)):
        assert type(restored) is g2rins.exception.IncompatibleBondTypeBondConnector
        assert restored.args == diagnostic.args
        assert vars(restored) == vars(diagnostic)
        assert str(restored) == str(diagnostic)


def test_bonds_inside_a_unit_build():
    # The = and # join atoms of the unit; its bond connectors write no bond symbol.
    smi = "{[] [<]C=CC#C[>]; C[>]; [<][H] []}|gauss(500, 50)|"
    g2rins.G2rins.make(smi).get_graph_creator().get_generative_graph(include_bond_connectors=False)


undefined_distribution = [
    "{[] [$]CC[$]; [$]C; []}",
]


@pytest.mark.parametrize("smi", undefined_distribution)
def test_undefined_distribution(smi):
    with pytest.raises(g2rins.exception.UndefinedDistribution):
        obj = g2rins.G2rins.make(smi)
        obj.get_graph_creator()


# TODO: implement tests for IncorrectNumberOfBondProbabilities and EmptyBondConnectorInTerminalBondConnectorList. Add nested examples.


def test_too_many_tokens_round_trips_with_atom_symbol_tokens():
    """Real symbol tokens have no equality, so compare by type and rendering."""
    first, second = AtomSymbol.make("C"), AtomSymbol.make("N")
    diagnostic = g2rins.exception.TooManyTokens("Atom", first, second)
    for restored in (pickle.loads(pickle.dumps(diagnostic)), copy.deepcopy(diagnostic)):
        assert type(restored) is g2rins.exception.TooManyTokens
        assert str(restored) == str(diagnostic)
        assert [str(token) for token in restored.args] == ["Atom", "C", "N"]
        assert str(restored.token) == "N"
        assert str(restored.existing_token) == "C"
