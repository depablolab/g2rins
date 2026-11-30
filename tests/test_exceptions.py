# (C) 2025 Gervasio Zaldivar, Yuan Tian
# SPDX-License-Identifier: GPL-3.0-only

import pickle
import warnings

import lark
import numpy as np
import pytest

import g2rins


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
    """Object 1 holds no atoms of its own (its only unit is object 2), so no
    node lists it first; it is still compared with its parent, object 0. Half
    of uniform(100, 300) lies above the parent's fixed target of 200."""
    smi = "{[] [<]CC[>], [<]{[>] [<]{[>] [<]NN[>];; [<]}|uniform(30, 40)|[>];; [<]}|uniform(100, 300)|[>]; Cl[>]; [<][H] []}|uniform(200, 200)|"
    (warning,) = _nested_overlap_warnings(smi)
    assert (warning.inner, warning.outer) == ("|uniform(100.0, 300.0)|", "|uniform(200.0, 200.0)|")
    assert (warning.inner_id, warning.outer_id) == (1, 0)
    assert warning.overlapped_mass == pytest.approx(0.50, abs=0.05)


@pytest.mark.parametrize(
    ("nested", "warns"),
    [
        # Exact overlaps with gauss(1000, 100): 7.9% and 3.9%, on either side of the 5% threshold.
        ("gauss(800.0, 100.0)", True),
        ("gauss(750.0, 100.0)", False),
    ],
)
def test_nested_overlap_threshold(nested, warns):
    found = _nested_overlap_warnings(NESTED_PAIR_SMI.format(nested=nested, parent="gauss(1000.0, 100.0)"))
    assert bool(found) is warns


def test_warn_each_overlapping_nested_object():
    """Two nested objects with the same distribution are both reported and told apart by their ids."""
    nested = "gauss(900.0, 400.0)"
    smi = f"{{[] [<]CC(C)O[>], [<]{{[>] [<]CCO[>];; [<]}}|{nested}|[>], [<]{{[>] [<]NN[>];; [<]}}|{nested}|[>]; C[>]; [<][H] []}}|uniform(1000.0, 1000.0)|"
    found = _nested_overlap_warnings(smi)
    assert sorted((warning.inner_id, warning.outer_id) for warning in found) == [(1, 0), (2, 0)]
    for warning in found:
        assert (warning.inner, warning.outer) == ("|gauss(900.0, 400.0)|", "|uniform(1000.0, 1000.0)|")
        assert warning.overlapped_mass == pytest.approx(0.40, abs=0.05)
    assert len({str(warning) for warning in found}) == 2


@pytest.mark.parametrize(
    ("nested", "parent"),
    [
        ("uniform(900.0, 1100.0)", "uniform(1000.0, 1200.0)"),
        ("schulz_zimm(1500.0, 1000.0)", "schulz_zimm(6000.0, 4000.0)"),
        ("log_normal(1000.0, 1.2)", "log_normal(1200.0, 1.3)"),
        ("poisson(2500.0)", "poisson(3000.0)"),
        ("flory_schulz(0.02)", "flory_schulz(0.02)"),
    ],
)
def test_warn_truncated_nested_distribution_for_every_distribution(nested, parent):
    """A pair that overlaps is reported whatever its two distributions are: a distribution the check failed to draw from would be skipped silently."""
    (warning,) = _nested_overlap_warnings(NESTED_PAIR_SMI.format(nested=nested, parent=parent))
    assert (warning.inner, warning.outer) == (f"|{nested}|", f"|{parent}|")


def test_nested_overlap_check_leaves_the_random_streams_alone():
    """The check draws from a generator of its own: numpy's global state and the library generator are as they were before the build."""
    graph_creator = g2rins.G2rins.make(NESTED_PAIR_SMI.format(nested="gauss(900.0, 400.0)", parent="uniform(1000.0, 1000.0)")).get_graph_creator()
    numpy_state = np.random.get_state()
    library_state = g2rins.util.get_global_rng().bit_generator.state
    with pytest.warns(g2rins.exception.TruncatedNestedDistribution):
        graph_creator.get_ensemble_creator()
    for before, after in zip(numpy_state, np.random.get_state(), strict=True):
        assert np.array_equal(before, after)
    assert g2rins.util.get_global_rng().bit_generator.state == library_state


def test_nested_distribution_that_cannot_draw_does_not_fail_the_build():
    """schulz_zimm with Mw below Mn cannot draw. The overlap check skips the pair, so building the ensemble creator neither raises nor warns about it."""
    smi = NESTED_PAIR_SMI.format(nested="schulz_zimm(900.0, 1000.0)", parent="gauss(3000.0, 300.0)")
    assert _nested_overlap_warnings(smi) == []


@pytest.mark.parametrize("smi", [])
def test_warn_incompatible_bond_type_bond_connectors(smi):
    with pytest.warns(g2rins.exception.IncompatibleBondTypeBondConnector):
        obj = g2rins.G2rins.make(smi)
        obj.get_graph_creator()


undefined_distribution = [
    "{[] [$]CC[$]; [$]C; []}",
]


@pytest.mark.parametrize("smi", undefined_distribution)
def test_undefined_distribution(smi):
    with pytest.raises(g2rins.exception.UndefinedDistribution):
        obj = g2rins.G2rins.make(smi)
        obj.get_graph_creator()


# TODO: implement tests for IncorrectNumberOfBondProbabilities and EmptyBondConnectorInTerminalBondConnectorList. Add nested examples.
