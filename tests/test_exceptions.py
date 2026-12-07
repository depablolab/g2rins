# (C) 2025 Gervasio Zaldivar, Yuan Tian
# SPDX-License-Identifier: GPL-3.0-only

import copy
import pickle
import warnings

import lark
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
        g2rins.exception.MismatchedBondConnectorLists("[<]|[>]", "[>]", 2, 1),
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
        g2rins.exception.NoValidGenerationSource(),
        g2rins.exception.RepeatUnitInitiation("{[] [<]CC[>];; [<,>][H] []}|poisson(10)|", ("[<]CC[>]",)),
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


@pytest.mark.parametrize(
    "smi",
    [
        pytest.param(
            "{[] [<]CCO[>]; {[] [<]CC(C)O[>];; [<]|[>]}|poisson(500)|[>]|[<]; [<,>]Br []}|poisson(1000)|",
            id="only-initiator-is-a-nested-object-without-one",
        ),
    ],
)
def test_warn_no_initiation_for_stochastic_object(smi):
    with pytest.warns(g2rins.exception.NoInitiationForStochasticObject):
        obj = g2rins.G2rins.make(smi)
        obj.get_graph_creator()


TERMINATION_DECLARATION_CASES = [
    pytest.param(
        # Inner [<]Cl and outer [<]Br both reach the NN exit: the nearer
        # declaration wins and the outer edge is dropped.
        "{[] [<]CC[>], [<]{[>] [<]NN([>1])[>];; [<]Cl [<]|[<1]}|poisson(100)|[>]|[>1]; [>]I; [<]Br, [<1]F []}|poisson(400)|",
        g2rins.exception.ShadowedTerminationDeclaration,
        id="shadowed",
    ),
    pytest.param(
        # The NN side port declares no terminator of its own, so the enclosing
        # object's [<1]F caps it and controls when.
        "{[] [<]CC[>], [<]{[>] [<]NN([>1])[>];; [<]|[<1]}|poisson(100)|[>]|[>1]; [>]Cl; [<]Br, [<1]F []}|poisson(400)|",
        g2rins.exception.InheritedTermination,
        id="inherited",
    ),
    pytest.param(
        # [<1]Cl is declared beside the unit, but its bond connector belongs to
        # the enclosing object, which fires the cap and carries its mass.
        "{[] [<1]CC(C(=O)O)[>1]; {[] [<0]C(C)(C(=O)OCCOC(=O)C(C)(C)[>1])C[>0]; COC(=O)C(C)[>0]; [<0]Br, [<1]Cl [<1]}|gauss(4000.0, 500.0)|[>1]; [<1]Br []}|gauss(8000.0, 1000.0)|",
        g2rins.exception.ForeignControlledTermination,
        id="foreign-controlled",
    ),
    pytest.param(
        # A nested object used as the initiator: its block ends inherit the
        # enclosing object's Cl through the terminal bond connector path.
        "{[] [<]CCO[>]; {[] [<]CC(C)O[>]; O([>])[>]; [<]}|poisson(440)|[>]; [<]Cl []}|poisson(2200)|",
        g2rins.exception.InheritedTermination,
        id="inherited-initiator-section",
    ),
    pytest.param(
        # Same string with no terminator anywhere: the block ends hand their
        # growth to the enclosing object and nothing can cap them.
        "{[] [<]CCO[>]; {[] [<]CC(C)O[>]; O([>])[>]; [<]}|poisson(440)|[>]; []}|poisson(2200)|",
        g2rins.exception.MissingTermination,
        id="missing",
    ),
]


@pytest.mark.parametrize(("smi", "category"), TERMINATION_DECLARATION_CASES)
def test_warn_termination_declaration(smi, category):
    with pytest.warns(category):
        g2rins.G2rins.make(smi).get_graph_creator().get_generative_graph(include_bond_connectors=False)


@pytest.mark.parametrize(
    "smi",
    [
        "{[] [<]CC[>]; C[>]; [<][H] []}|poisson(50)|",
        "C{[>][<]CC(C)[>];;[<]}|poisson(900)|[H]",
        "{[] [<|.8|]CCO[>|.8|], [<|.2|]CC(C)O[>|.2|]; [>][H] ; [<]Br []}|log_normal(1400, 1.15)|",
        # Nested objects whose exits reach a written endcap ([H] in the unit
        # text) or that are only ENTERED from the site: realized with the
        # unit, never left open, so no warning.
        "{[] [<]CC({[<] [<]NN[>];; [>]}|poisson(80)|[H])C({[<] [<]C(C)O[>];; [>]}|poisson(80)|[H])C[>]; [<][H]; [>][H] []}|poisson(400)|",
        "{[] [<]CC({[<] [<]NN({[<] [<]C(C)O[>];; [>]}|poisson(80)|[H])[>];; [>]}|poisson(200)|[H])CC[>]; [<][H]; []}|poisson(800)|",
    ],
)
def test_terminator_declared_beside_its_unit_is_silent(smi):
    """Capping a site in the step that grows it is the canonical case and must
    stay quiet; only configurations that hand control to another stochastic
    object are worth a warning."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        g2rins.G2rins.make(smi).get_graph_creator().get_generative_graph(include_bond_connectors=False)
    reported = [str(entry.message) for entry in caught if isinstance(entry.message, g2rins.exception.TerminationDeclarationWarning)]
    assert not reported, reported


def test_object_without_initiator_warns_no_explicit_initiation_only():
    """NoExplicitInitiation already reports an object that declares no initiator; NoInitiationForStochasticObject would repeat it."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        g2rins.G2rins.make("{[] [<]CCO[>];; [<,>][H] []}|poisson(1000)|").get_graph_creator()
    categories = {warning.category for warning in caught}
    assert g2rins.exception.NoExplicitInitiation in categories
    assert g2rins.exception.NoInitiationForStochasticObject not in categories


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


@pytest.mark.parametrize("smi", ["{[] [<]=CC[>]; [H][>]; [<][H] []}|gauss(400,10)|", "{[] [$]=CC[$]; [H][$]; [$][H] []}|gauss(400,10)|"])
def test_incompatible_bond_order_at_bond_connectors_raises(smi):
    # Connector paths are merged when the generative graph is requested, so the error surfaces there, not at parse time.
    with pytest.raises(g2rins.exception.IncompatibleBondTypeBondConnector):
        g2rins.G2rins.make(smi).get_graph_creator().get_generative_graph()


undefined_distribution = [
    "{[] [$]CC[$]; [$]C; []}",
]


@pytest.mark.parametrize("smi", undefined_distribution)
def test_undefined_distribution(smi):
    with pytest.raises(g2rins.exception.UndefinedDistribution):
        obj = g2rins.G2rins.make(smi)
        obj.get_graph_creator()


@pytest.mark.parametrize(
    "smi",
    [
        pytest.param(
            "{[] [<]CCO[>], [<]|[>]{[>] [<]CC(C)O[>];; [<]|[>]}|poisson(100)|[>]|[<];; [<,>][H] []}|poisson(600)|",
            id="bond-connector-list-meets-single-left-terminal",
        ),
        pytest.param(
            "{[] [<]CCO[>], [<]{[>]|[<] [<]CC(C)O[>];; [<]}|poisson(100)|[>];; [<,>][H] []}|poisson(600)|",
            id="single-bond-connector-meets-left-terminal-list",
        ),
        pytest.param(
            "{[] [<]CCO[>], [<]{[>] [<]CC(C)O[>];; [<]|[>]}|poisson(100)|[>];; [<,>][H] []}|poisson(600)|",
            id="right-terminal-list-meets-single-bond-connector",
        ),
        pytest.param(
            "{[] [<]CCO[>], [<]{[>] [<]CC(C)O[>];; [<]}|poisson(100)|[>]|[<];; [<,>][H] []}|poisson(600)|",
            id="single-right-terminal-meets-bond-connector-list",
        ),
        pytest.param(
            "[H]{[>]|[<] [<]CC[>];; [<]|[>]}|poisson(10)|[H]",
            id="atoms-meet-terminal-lists-outside-every-object",
        ),
    ],
)
def test_mismatched_bond_connector_lists_are_a_parsing_error(smi):
    """Lists pair by position, so a list meeting a single connector, an atom or a shorter list is rejected.

    Inside a stochastic object the parser raises it; a junction outside every object raises it when the
    graph creator is built.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(g2rins.exception.MismatchedBondConnectorLists):
            try:
                g2rins.G2rins.make(smi).get_graph_creator()
            except lark.exceptions.VisitError as exc:
                raise exc.__context__  # trunk-ignore(ruff/B904)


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
