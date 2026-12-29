# (C) 2025 Gervasio Zaldivar, Yuan Tian
# SPDX-License-Identifier: GPL-3.0-only

import copy
import json
import pickle
import warnings
from pathlib import Path

import networkx as nx
import numpy as np
import pytest
from rdkit import Chem

import g2rins
from g2rins.ensemble_creator import EnsembleCreator, _connection_bond_orders
from g2rins.exception import (
    IncompatibleBondTypeBondConnector,
    InvalidUnitPSmiles,
    NoValidGenerationSource,
    UnitJunctionValenceError,
    UnitKekulizationError,
)
from g2rins.nx_rdkit_mol import mol_graph_to_rdkit_mol

PEI = "{[] [<]CCN([>])[>]; [<][H]; O[>], [<][H] []}|poisson(200)|"
HYPERBRANCHED_CH = "{[] [<][CH]([>])[>]; [<][H]; [>][H] []}|poisson(100)|"
PARTNERLESS_INITIATOR = "{[] [<]CCO[>]; N([>])([>])[>1]; [<][H] []}|poisson(300)|"
PARTNERLESS_REPEAT = "{[] [<]CCN([>])[>1]; O[>]; [<][H] []}|poisson(300)|"
PARTNERLESS_SINGLE_SITE = "{[] [<]CC([>1])O[>]; CO[>]; [<][H] []}|poisson(300)|"
PARTNERLESS_CASES = [
    pytest.param(PARTNERLESS_INITIATOR, "I0", "N([*:1])[*:2]", id="B1-split-initiator"),
    pytest.param(PARTNERLESS_REPEAT, "R0", "C(C[*:1])N[*:2]", id="B5-split-repeat"),
    pytest.param(PARTNERLESS_SINGLE_SITE, "R0", "C(C[*:1])O[*:2]", id="B4-single-site-control"),
]
POLYENE = "{[] [<]=CC=[>]; C=[>]; [<]=C []}|gauss(300, 30)|"
POLYYNE = "{[] [<]#CC#[>]; C#[>]; [<]#C []}|gauss(300, 30)|"
# The methyl-capped [>2] and the double-bonded =[>1] split their carbon.
BRANCHED_POLYENE = "{[] [<1]=CC([>2])=[>1]; C=[>1]; [<1]=C, [<2]C []}|gauss(400, 40)|"
POLYPHENYLENE = "{[] [<]c1ccc([>])cc1; [H][>]; [<][H] []}|gauss(600, 60)|"
# The undecorated [<] would meet the hydrogen initiator with a single bond and
# the preceding unit's =[>] with a double bond.
MIXED_JUNCTION_ORDERS = "{[] [<]CC=[>]; [H][>]; [<]=C []}|gauss(300, 30)|"
# Real polymers written with the unit cut on a backbone double bond:
# tert-butyl-capped polyenes, the polyazomethine of terephthalaldehyde and
# p-phenylenediamine with aldehyde ends, and poly(p-phenylene vinylene) with
# the vinyl ends that metathesis of 1,4-divinylbenzene leaves.
CAPPED_POLYENE = "{[] [<]=CC=[>]; CC(C)(C)C=[>]; [<]=CC(C)(C)C []}|gauss(300, 30)|"
POLYAZOMETHINE = "{[] [<]=Cc1ccc(C=Nc2ccc(N=[>])cc2)cc1; O=[>]; [<]=Cc1ccc(C=O)cc1 []}|gauss(1500, 150)|"
PPV = "{[] [<]=Cc1ccc(C=[>])cc1; C=[>]; [<]=C []}|gauss(1000, 100)|"
# A typo of CAPPED_POLYENE: '=' on the quaternary carbon, which then has five bonds.
CAPPED_POLYENE_TYPO = "{[] [<]=CC=[>]; CC(C)(C)=[>]; [<]=C(C)(C)C []}|gauss(300, 30)|"
JUNCTION_ORDER_CASES = [
    pytest.param(CAPPED_POLYENE, {"I0": "CC(C)(C)C=[*:1]", "R0": "[*:1]=CC=[*:2]", "T0": "[*:1]=CC(C)(C)C"}, id="tert-butyl-capped-polyene"),
    pytest.param(POLYAZOMETHINE, {"I0": "O=[*:1]", "R0": "[*:1]=Cc1ccc(C=Nc2ccc(N=[*:2])cc2)cc1", "T0": "[*:1]=Cc1ccc(C=O)cc1"}, id="polyazomethine"),
    pytest.param(PPV, {"I0": "C=[*:1]", "R0": "[*:1]=Cc1ccc(C=[*:2])cc1", "T0": "[*:1]=C"}, id="poly-phenylene-vinylene"),
    pytest.param(POLYENE, {"I0": "C=[*:1]", "R0": "[*:1]=CC=[*:2]", "T0": "[*:1]=C"}, id="double"),
    pytest.param(POLYYNE, {"I0": "C#[*:1]", "R0": "[*:1]#CC#[*:2]", "T0": "[*:1]#C"}, id="triple"),
    pytest.param(BRANCHED_POLYENE, {"I0": "C=[*:1]", "R0": "[*:1]=CC([*:2])=[*:3]", "T0": "[*:1]=C", "T1": "[*:1]C"}, id="double-on-split-atom"),
    # A star is a non-ring dummy: a ring-to-ring junction bonds it singly.
    pytest.param(POLYPHENYLENE, {"I0": "[H][*:1]", "R0": "[*:1]c1ccc([*:2])cc1", "T0": "[*:1][H]"}, id="aromatic"),
    pytest.param("{[] [<]c1=cc=cc=c1[>]; [H][>]; [<][H] []}|gauss(600, 60)|", {"I0": "[H][*:1]", "R0": "[*:1]c1ccccc1[*:2]", "T0": "[*:1][H]"}, id="phenylene-explicit-double-bonds"),
]

# Keep every input, including ordinary units that can expose an over-strict
# validator. Names and expected outcomes are keyed by input text, so reordering
# smi.json cannot move the expected failure onto a different input.
CORPUS_CASES = json.loads(Path(__file__).with_name("unit_psmiles_corpus.json").read_text(encoding="utf-8"))
CORPUS_TEXTS = json.loads(Path(__file__).with_name("smi.json").read_text(encoding="utf-8"))["g2rins"]
CORPUS_ERRORS = {None: None, "NoValidGenerationSource": NoValidGenerationSource}


def test_corpus_metadata_covers_inputs():
    assert set(CORPUS_CASES) == set(CORPUS_TEXTS), "Give every corpus input a descriptive test ID and expected outcome."
    assert all(isinstance(case, dict) and isinstance(case.get("id"), str) for case in CORPUS_CASES.values()), "Each corpus case needs a string test ID."
    assert len({case["id"] for case in CORPUS_CASES.values()}) == len(CORPUS_CASES), "Corpus test IDs must be unique."


def _make_creator(text):
    return g2rins.G2rins.make(text).get_graph_creator().get_ensemble_creator()


def _create_one(text, output_format="mol_graph", max_number_of_discarded_chains=100):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _make_creator(text).create_ensemble(
            1,
            output_format=output_format,
            ensemble_info=True,
            max_number_of_discarded_chains=max_number_of_discarded_chains,
            seed=0,
        )


def _canonical(smiles):
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None
    return Chem.MolToSmiles(mol)


def _parse_with_explicit_hydrogens(smiles):
    params = Chem.SmilesParserParams()
    params.removeHs = False
    return Chem.MolFromSmiles(smiles, params)


def _assert_public_unit_contract(creator, result):
    graph = creator._generative_graph
    labels = g2rins.derive_unit_labels(graph)
    for unit_id, info in result.units.items():
        template_nodes = [node for node in graph if labels.unit_id[node] == unit_id]
        expected_maps = sorted(labels.bond_id[node] for node in template_nodes if node in labels.bond_id)
        expected_real_atoms = sum(graph.nodes[node]["atomic_num"] > 0 for node in template_nodes)

        # Keep explicit [H] unit atoms: the default parser folds some of them
        # into neighboring atoms, which would make a serialized round-trip look
        # as though the renderer had lost a real template node.
        mol = _parse_with_explicit_hydrogens(info["psmiles"])
        assert mol is not None
        dummy_atoms = [atom for atom in mol.GetAtoms() if atom.GetAtomicNum() == 0]
        assert sorted(atom.GetAtomMapNum() for atom in dummy_atoms) == expected_maps
        assert all(atom.GetDegree() == 1 for atom in dummy_atoms)
        assert sum(atom.GetAtomicNum() > 0 for atom in mol.GetAtoms()) == expected_real_atoms


@pytest.mark.parametrize(
    ("text", "reference", "expected_neighbor_atomic_nums", "expected_real_atoms"),
    [
        (PEI, "[*:1]CCN([*:2])[*:3]", {1: 6, 2: 7, 3: 7}, 3),
        (HYPERBRANCHED_CH, "[CH]([*:1])([*:2])[*:3]", {1: 6, 2: 6, 3: 6}, 1),
    ],
)
def test_hyperbranched_unit_psmiles_uses_placeholders_as_stars(text, reference, expected_neighbor_atomic_nums, expected_real_atoms):
    creator = _make_creator(text)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = creator.create_ensemble(1, output_format="smiles", ensemble_info=True, seed=0)

    psmiles = result.units["R0"]["psmiles"]
    assert _canonical(psmiles) == _canonical(reference)
    mol = _parse_with_explicit_hydrogens(psmiles)
    dummy_atoms = [atom for atom in mol.GetAtoms() if atom.GetAtomicNum() == 0]
    assert sorted(atom.GetAtomMapNum() for atom in dummy_atoms) == [1, 2, 3]
    assert all(atom.GetDegree() == 1 for atom in dummy_atoms)
    assert sum(atom.GetAtomicNum() > 0 for atom in mol.GetAtoms()) == expected_real_atoms
    assert {atom.GetAtomMapNum(): atom.GetNeighbors()[0].GetAtomicNum() for atom in dummy_atoms} == expected_neighbor_atomic_nums
    _assert_public_unit_contract(creator, result)


def _hydrogen_total(smiles):
    return sum(atom.GetAtomicNum() == 1 for atom in Chem.AddHs(_parse_with_explicit_hydrogens(smiles)).GetAtoms())


@pytest.mark.parametrize(("text", "references"), JUNCTION_ORDER_CASES)
def test_unit_psmiles_stars_bond_at_the_junction_order(text, references):
    creator = _make_creator(text)
    result = creator.create_ensemble(5, output_format="smiles", ensemble_info=True, seed=0)
    assert {unit_id: _canonical(info["psmiles"]) for unit_id, info in result.units.items()} == {unit_id: _canonical(reference) for unit_id, reference in references.items()}
    _assert_public_unit_contract(creator, result)
    # Every junction of these chains joins two units at its site's order, so
    # the units' hydrogens, star bonds included, add up to the chains'.
    assert sum(info["count"] * _hydrogen_total(info["psmiles"]) for info in result.units.values()) == sum(_hydrogen_total(chain) for chain in result.chains)


@pytest.mark.parametrize(
    "text",
    [
        pytest.param(MIXED_JUNCTION_ORDERS, id="mixed-orders-at-one-site"),
        # The two misspelt strings of the PR 25 review: an end group with an
        # unwritten bond on a site whose partner writes '='.
        pytest.param("{[] [<]=CC=[>]; [H][>]; [<][H] []}|gauss(300, 30)|", id="review-hydrogen-end-groups-on-a-polyene"),
        pytest.param("{[] [<]N([>1])C[>]; C[>]; [<][H], [<1]=O []}|gauss(300, 30)|", id="review-unwritten-site-meets-double-bonded-oxygen"),
        pytest.param("{[] [<]=Cc1ccc(C=[>])cc1; c1ccccc1[>]; [<]c1ccccc1 []}|gauss(1000, 100)|", id="ppv-phenyl-cap-with-unwritten-bond"),
    ],
)
def test_mismatched_junction_orders_are_refused_when_the_graph_is_built(text):
    # A bond connector written without a bond symbol is single, so these
    # strings are refused before any unit pSMILES is rendered.
    with pytest.raises(IncompatibleBondTypeBondConnector):
        g2rins.G2rins.make(text).get_graph_creator().get_generative_graph()


def test_unit_psmiles_star_stays_single_where_a_graph_mixes_junction_orders():
    # Vinyl-terminated polyethylene, the end group cut on its double bond. The
    # string, with '[<]=C', is refused when the graph is built, but the graph
    # that version 1.1.0 exported from it can still be handed to EnsembleCreator.
    graph = g2rins.G2rins.make("{[] [<]CC[>]; [H][>]; [<]C []}|gauss(1000, 100)|").get_graph_creator().get_generative_graph()
    for _u, _v, data in graph.edges(data=True):
        if data["termination_weight"] > 0:
            data["bond_type"] = 2
    creator = EnsembleCreator(graph)
    result = creator.create_ensemble(5, output_format="smiles", ensemble_info=True, seed=0)
    # The repeat unit's [>] bonds singly to the next unit and doubly to the end
    # group. No single order fits every chain there, so its star keeps the
    # SMILES default, while the end group's star keeps its double bond.
    references = {"I0": "[H][*:1]", "R0": "[*:1]CC[*:2]", "T0": "[*:1]=C"}
    assert {unit_id: _canonical(info["psmiles"]) for unit_id, info in result.units.items()} == {unit_id: _canonical(reference) for unit_id, reference in references.items()}
    _assert_public_unit_contract(creator, result)


@pytest.mark.parametrize("output_format", ["mol_graph", "smiles"])
def test_over_valent_junction_names_its_unit(output_format):
    creator = _make_creator(CAPPED_POLYENE_TYPO)
    if output_format == "smiles":
        # The chains themselves cannot be written; that error comes first.
        with pytest.raises(Chem.AtomValenceException):
            creator.create_ensemble(2, output_format="smiles", ensemble_info=True, seed=0)
        return
    # Without unit records the molecule graphs are returned as before.
    assert len(creator.create_ensemble(2, seed=0)) == 2
    with pytest.raises(UnitJunctionValenceError) as caught:
        creator.create_ensemble(2, ensemble_info=True, seed=0)
    error = caught.value
    assert (error.unit_id, error.unit_text, error.site_bond_orders) in {("I0", "CC(C)(C)=[>]", ((1, 2),)), ("T0", "[<]=C(C)(C)C", ((1, 2),))}
    assert isinstance(error.__cause__, Chem.AtomValenceException)
    assert error.unit_id in str(error) and repr(error.unit_text) in str(error) and "site 1 at bond order 2" in str(error)
    restored = pickle.loads(pickle.dumps(error))
    assert restored.args == error.args and str(restored) == str(error)


@pytest.mark.parametrize(
    ("initiator", "terminator"),
    [("c1ccccc1=[>]", "[<]=c1ccccc1")],
    ids=["explicit-cap-double-bond"],
)
def test_ppv_phenyl_cap_reports_unit_kekulization_error(initiator, terminator):
    text = f"{{[] [<]=Cc1ccc(C=[>])cc1; {initiator}; {terminator} []}}|gauss(1000, 100)|"

    with pytest.raises(UnitKekulizationError) as caught:
        _create_one(text)

    error = caught.value
    assert (error.unit_id, error.unit_text) in {("I0", initiator), ("T0", terminator)}
    assert type(error.unit_text) is str and type(error.detail) is str
    assert isinstance(error.__cause__, Chem.KekulizeException)
    assert error.detail and error.detail == str(error.__cause__)
    assert all(part in str(error) for part in (error.unit_id, error.unit_text, error.detail))
    restored = pickle.loads(pickle.dumps(error))
    assert isinstance(restored, UnitKekulizationError)
    assert restored.args == error.args and vars(restored) == vars(error) and str(restored) == str(error)


def test_pyridone_unit_keeps_its_aromatic_ring_and_carbonyl():
    text = "{[] [<]c1cc([>])c(=O)[nH]c1; C[>]; [<]C []}|gauss(400, 40)|"
    result = _create_one(text)
    assert result.units["R0"]["psmiles"] == _canonical("[*:1]c1cc([*:2])c(=O)[nH]c1")


def test_unit_validator_rejects_stars_that_drop_the_junction_order(monkeypatch):
    creator = _make_creator(POLYENE)
    original = creator._unit_graph_with_stars

    def single_bond_renderer(unit_graph, origin_bond_id, origin_bond_order, *args):
        return original(unit_graph, origin_bond_id, dict.fromkeys(origin_bond_order, 1), *args)

    monkeypatch.setattr(creator, "_unit_graph_with_stars", single_bond_renderer)
    with pytest.raises(InvalidUnitPSmiles) as caught:
        creator.create_ensemble(1, output_format="smiles", ensemble_info=True, seed=0)
    error = caught.value
    assert error.expected_maps == error.actual_maps and not error.invalid_dummy_degrees
    assert error.expected_real_atom_count == error.actual_real_atom_count
    assert error.expected_hydrogen_counts != error.actual_hydrogen_counts


@pytest.mark.parametrize(
    ("unit", "expected"),
    [
        ("[<][C@H](F)[>]", "F[C@H]([*:1])[*:2]"),
        ("[<][C@H]([>])F", "F[C@@H]([*:1])[*:2]"),
        ("[<][C@@H]([>])F", "F[C@H]([*:1])[*:2]"),
    ],
)
def test_unit_psmiles_preserves_stereo_at_split_atom(unit, expected):
    result = _create_one(f"{{[] {unit}; [<][H]; [>][H] []}}|uniform(140,140)|")
    assert result.units["R0"]["psmiles"] == expected


def test_unit_psmiles_uses_incoming_connector_ranks_on_terminator():
    result = _create_one("{[] [<]CC([>1])C[>]; [>][H]; [<][C@H]([<1])F []}|uniform(250,250)|")
    assert result.units["T0"]["psmiles"] == "F[C@@H]([*:1])[*:2]"


@pytest.mark.parametrize(
    ("repeat", "expected"),
    [
        (r"[<]/C=C\[>]", r"[*:1]/C=C\[*:2]"),
        (r"[<]/C=C/[>]", r"[*:1]/C=C/[*:2]"),
        (r"[<]C/C=C\[>]", r"[*:1]C/C=C\[*:2]"),
        (r"[<]C=C/[>]", "[*:1]C=C[*:2]"),
    ],
)
@pytest.mark.parametrize("ends", ["C/[>]; [<]/C", "C/[<]; [>]/C"], ids=["forward", "reverse"])
def test_unit_psmiles_retains_only_the_directions_written_on_its_sites(repeat, expected, ends):
    # The end groups mark both junctions. Only the repeat's own marks
    # describe its isolated geometry, including when it is placed reversed.
    result = _create_one(f"{{[] {repeat}; {ends} []}}|uniform(260,275)|")
    assert _canonical(result.units["R0"]["psmiles"]) == _canonical(expected)


def test_marked_connector_on_a_split_alkene_carbon_keeps_its_own_star():
    result = _create_one(r"{[] [<]/C=C(/[>])[>1]; CCC[>]; [<]C, [<1]Cl []}|uniform(260,275)|")
    assert _canonical(result.units["R0"]["psmiles"]) == _canonical("[*:1]/C=C(/[*:2])[*:3]")


# Two polymers whose repeat unit carries a stereocentre and is cut on a double bond. Each case is the string, the pSMILES
# of the repeat unit, and the start, unit and end of the chain written by hand.
# - Poly(ethyl 2-ylideneacetate) from ethyl diazoacetate, cut on the carbonyl of its ester: the doubly bonded star stands
#   beside the stereocentre.
# - Poly(methylphenylphosphazene) from a trifluoroethoxy N-silylphosphoranimine, cut on its P=N bond: the doubly bonded
#   star is a neighbor of the stereocentre. Bonded singly, it leaves the phosphorus a hydrogen and no configuration.
@pytest.mark.parametrize("mark", ["@", "@@"])
@pytest.mark.parametrize(
    ("text", "reference", "start", "unit", "end"),
    [
        (
            "{[] [<][C@H](C(=[>1])OCC)[>]; [<]OC; [>][H], [<1]=O []}|uniform(3450,3550)|",
            "[*:3][C@H](C(=[*:1])OCC)[*:2]",
            "[H]",
            "[C@H](C(=O)OCC)",
            "OC",
        ),
        (
            "{[] [<]=[P@](C)(c1ccccc1)N=[>]; C[Si](C)(C)N=[>]; [<]=P(C)(c1ccccc1)OCC(F)(F)F []}|uniform(5400,5600)|",
            "[*:1]=[P@](C)(c1ccccc1)N=[*:2]",
            "C[Si](C)(C)N=",
            "[P@](C)(c1ccccc1)N=",
            "P(C)(c1ccccc1)OCC(F)(F)F",
        ),
    ],
    ids=["ylideneacetate-cut-on-its-carbonyl", "phosphazene-cut-on-its-double-bond"],
)
def test_unit_cut_on_a_double_bond_keeps_its_configuration(text, reference, start, unit, end, mark):
    creator = _make_creator(text.replace("@", mark))
    result = creator.create_ensemble(1, output_format="smiles", ensemble_info=True, seed=0)
    assert _canonical(result.units["R0"]["psmiles"]) == _canonical(reference.replace("@", mark))
    _assert_public_unit_contract(creator, result)
    count = result.units["R0"]["count"]
    assert count >= 35
    assert _canonical(result.chains[0]) == _canonical(start + unit.replace("@", mark) * count + end)


@pytest.mark.parametrize("mark", ["@@", "@"], ids=["split_cw", "split_ccw"])
def test_split_stereocentre_beside_a_double_bond_site_keeps_its_configuration(mark):
    """One repeat unit with a stereocentre that carries two connectors and a third connector written with a double bond.

    The unit is made up, not a known polymer: it joins the bond order of a site and the configuration of a split atom.
    """
    creator = _make_creator(f"{{[] [<][C{mark}]([>])(F)C=[>1]; Br[>]; [<]Cl, [<1]=C []}}|uniform(3000,3060)|")
    result = creator.create_ensemble(1, output_format="smiles", ensemble_info=True, seed=0)
    assert _canonical(result.units["R0"]["psmiles"]) == _canonical(f"[*:3][C{mark}]([*:2])(F)C=[*:1]")
    assert _canonical(result.units["T1"]["psmiles"]) == _canonical("[*:1]=C")
    _assert_public_unit_contract(creator, result)
    count = result.units["R0"]["count"]
    assert count >= 45
    by_hand = "Cl"
    for _ in range(count):
        by_hand = f"[C{mark}]({by_hand})(F)C=C"
    assert _canonical(result.chains[0]) == _canonical("Br" + by_hand)


@pytest.mark.parametrize("text", [PEI, PARTNERLESS_REPEAT, BRANCHED_POLYENE], ids=["active-sites", "inactive-site", "double-bond-site"])
def test_unit_star_renderer_does_not_mutate_sampled_snapshot(text):
    creator = _make_creator(text)
    labels = g2rins.derive_unit_labels(creator._generative_graph)
    origin_bond_id = {str(node): bond_id for node, bond_id in labels.bond_id.items()}
    origin_bond_order = {str(node): order for node, order in _connection_bond_orders(creator._generative_graph).items()}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        units = creator.sample_mol_graph(rng=np.random.default_rng(0), molecule_info=True)[1]
    repeat_unit = next(unit for unit in units if labels.unit_id[next(iter(unit.nodes(data=True)))[1]["origin_idx"]] == "R0")
    nodes_before = [(node, dict(data)) for node, data in repeat_unit.nodes(data=True)]
    edges_before = [(u, v, dict(data)) for u, v, data in repeat_unit.edges(data=True)]

    star_graph = creator._unit_graph_with_stars(repeat_unit, origin_bond_id, origin_bond_order)

    assert [(node, dict(data)) for node, data in repeat_unit.nodes(data=True)] == nodes_before
    assert [(u, v, dict(data)) for u, v, data in repeat_unit.edges(data=True)] == edges_before
    assert any("connection" in data for _, data in star_graph.nodes(data=True))
    assert not any("connection" in data for _, data in repeat_unit.nodes(data=True))


def test_placeholder_bond_ids_and_bond_records_remain_unchanged():
    creator = _make_creator(PEI)
    labels = g2rins.derive_unit_labels(creator._generative_graph)
    graph_data = g2rins.generative_graph_json_data(creator._generative_graph)
    placeholder_bond_ids = sorted(node["bond_id"] for node in graph_data["graph"]["nodes"] if node["unit_id"] == "R0" and node["atomic_num"] == 0)
    assert placeholder_bond_ids == [2, 3]
    assert sorted(labels.bond_id[node] for node, data in creator._generative_graph.nodes(data=True) if labels.unit_id[node] == "R0" and data["atomic_num"] == 0) == [2, 3]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = creator.create_ensemble(1, output_format="smiles", ensemble_info=True, seed=0)
    r0_endpoints = {endpoint for record in result.bonds for endpoint in record["labels"] if endpoint.startswith("R0.")}
    assert {"R0.2", "R0.3"} <= r0_endpoints


def test_sequence_phantom_contraction_preserves_junction_edge_attributes():
    unit = nx.Graph()
    unit.add_node("real", atomic_num=7)
    unit.add_node("phantom", atomic_num=0, is_connector_placeholder=True, origin_idx="split-site")
    unit.add_node("C0", atomic_num=0, is_connector_placeholder=False, connection=0, origin_idx="far-side-placeholder")
    unit.add_edge("real", "phantom", bond_type=1, aromatic=False, source="static")
    unit.add_edge("phantom", "C0", bond_type=2, aromatic=False, source="junction")

    EnsembleCreator._contract_sequence_phantoms([[unit]], {"split-site": 1})

    assert "phantom" not in unit
    assert unit.has_edge("real", "C0")
    assert unit["real"]["C0"] == {"bond_type": 2, "aromatic": False, "source": "junction"}
    assert unit.nodes["C0"]["connection"] == 0
    assert unit.nodes["C0"]["is_connector_placeholder"] is False

    edges_after_first_pass = list(unit.edges(data=True))
    EnsembleCreator._contract_sequence_phantoms([[unit]], {"split-site": 1})
    assert list(unit.edges(data=True)) == edges_after_first_pass


def test_generated_sequence_graphs_mark_every_connection_site():
    result = _create_one(PEI, output_format="mol_graph")
    mapped_count = 0
    unmapped_count = 0
    for chain_sequences in result.sequences:
        for sequence in chain_sequences:
            for unit in sequence:
                for node, data in unit.nodes(data=True):
                    if data.get("atomic_num") != 0:
                        continue
                    # Both kinds are degree-one dummies hanging off a real atom.
                    assert unit.degree[node] == 1
                    neighbor = next(iter(unit.neighbors(node)))
                    assert unit.nodes[neighbor]["atomic_num"] > 0
                    if "connection" in data:
                        mapped_count += 1
                        assert data["is_connector_placeholder"] is False
                        assert set(data) == {"atomic_num", "is_connector_placeholder", "aromatic", "charge", "num_explicit_h", "origin_idx", "connection"}
                    else:
                        # A split site with no recorded connection keeps its
                        # placeholder: dropping it would render an interior
                        # fragment as a complete small molecule.
                        unmapped_count += 1
                        assert data["is_connector_placeholder"] is True
    assert mapped_count > 0
    assert unmapped_count > 0


@pytest.mark.parametrize("output_format", ["mol_graph", "smiles"])
def test_converted_sequence_units_have_degree_one_dummies(output_format):
    result = _create_one(PEI, output_format=output_format)
    mapped_count = 0
    for chain_sequences in result.sequences:
        for sequence in chain_sequences:
            for unit in sequence:
                mol = mol_graph_to_rdkit_mol(unit, kekulize=False) if output_format == "mol_graph" else Chem.MolFromSmiles(unit)
                assert mol is not None
                for atom in mol.GetAtoms():
                    if atom.GetAtomicNum() == 0:
                        assert atom.GetDegree() == 1
                        mapped_count += atom.GetAtomMapNum() > 0
    assert mapped_count > 0


@pytest.mark.parametrize(
    ("smiles", "expected_maps", "expected_hydrogen_counts"),
    [
        ("[*:1]CCN([*:2])[*:3]", [1, 2, 3], [(6, 2), (6, 2), (7, 0)]),
        ("[*:1]=CC=[*:2]", [1, 2], [(6, 1), (6, 1)]),
    ],
)
def test_unit_psmiles_validator_accepts_the_reference_structure(smiles, expected_maps, expected_hydrogen_counts):
    mol = Chem.MolFromSmiles(smiles)
    EnsembleCreator._validate_unit_psmiles_mol("R0", mol, expected_maps, len(expected_hydrogen_counts), expected_hydrogen_counts)


def test_invalid_unit_psmiles_accepts_six_arguments():
    args = ("R0", (1, 2), (1,), ((3, 0, 2),), 4, 3)
    error = InvalidUnitPSmiles(*args)

    assert error.args[:6] == args
    assert error.expected_hydrogen_counts == ()
    assert error.actual_hydrogen_counts == ()


def test_invalid_unit_psmiles_loads_v1_1_0_pickle():
    # Produced with pickle protocol 4 by the v1.1.0 exception class.
    legacy_pickle = (
        b"\x80\x04\x95\xd2\x00\x00\x00\x00\x00\x00\x00\x8c\x10g2rins.exception\x94\x8c\x12InvalidUnitPSmiles"
        b"\x94\x93\x94(\x8c\x02R0\x94K\x01K\x02\x86\x94K\x01\x85\x94K\x03K\x00K\x02\x87\x94\x85\x94K\x04K\x03t\x94R\x94}\x94(\x8c\x07unit_id\x94"
        b"h\x03\x8c\rexpected_maps\x94h\x04\x8c\x0b"
        b"actual_maps\x94h\x05\x8c\x15invalid_dummy_degrees\x94h\x07\x8c\x18"
        b"expected_real_atom_count\x94K\x04\x8c\x16actual_real_atom_count\x94K\x03ub."
    )

    restored = pickle.loads(legacy_pickle)
    expected = InvalidUnitPSmiles("R0", (1, 2), (1,), ((3, 0, 2),), 4, 3)

    assert isinstance(restored, InvalidUnitPSmiles)
    assert restored.args == expected.args
    assert vars(restored) == vars(expected)
    assert str(restored) == str(expected)


@pytest.mark.parametrize("copy_method", ["pickle", "deepcopy"])
def test_invalid_unit_psmiles_preserves_normalized_diagnostics(copy_method):
    error = InvalidUnitPSmiles("R0", iter([1, 2]), iter([0, 1, 2]), iter([(3, 0, 2)]), np.int64(4), np.int64(3), iter([[np.int64(6), np.int64(1)]]), iter([(6, 2)]))
    expected_args = ("R0", (1, 2), (0, 1, 2), ((3, 0, 2),), 4, 3, ((6, 1),), ((6, 2),))
    assert error.args == expected_args
    assert type(error.args[4]) is int and type(error.args[5]) is int
    assert all(type(value) is int for pair in error.args[6] for value in pair)
    restored = pickle.loads(pickle.dumps(error)) if copy_method == "pickle" else copy.deepcopy(error)
    assert restored.args == expected_args
    assert vars(restored) == vars(error)
    assert str(restored) == str(error)
    for field in (
        "unit_id",
        "expected_maps",
        "actual_maps",
        "invalid_dummy_degrees",
        "expected_real_atom_count",
        "actual_real_atom_count",
        "expected_hydrogen_counts",
        "actual_hydrogen_counts",
    ):
        assert f"{field}={getattr(error, field)!r}" in str(error)


@pytest.mark.parametrize(
    ("smiles", "expected_maps", "expected_real_atoms", "expected_hydrogen_counts"),
    [
        ("[*:1]CCN([*:2])[*:3].*", [1, 2, 3], 3, [(6, 2), (6, 2), (7, 0)]),
        ("[*:1]CCN([*:2])[*:2]", [1, 2, 3], 3, [(6, 2), (6, 2), (7, 0)]),
        ("C[*:1]C", [1], 2, [(6, 3), (6, 3)]),
        ("[*:1]CCN([*:2])[*:3]", [1, 2, 3], 4, [(6, 2), (6, 2), (7, 0)]),
    ],
)
def test_unit_psmiles_validator_rejects_invalid_public_units(smiles, expected_maps, expected_real_atoms, expected_hydrogen_counts):
    mol = Chem.MolFromSmiles(smiles)
    with pytest.raises(InvalidUnitPSmiles) as caught:
        EnsembleCreator._validate_unit_psmiles_mol("R0", mol, expected_maps, expected_real_atoms, expected_hydrogen_counts)
    assert caught.value.unit_id == "R0"
    assert caught.value.expected_maps == tuple(sorted(expected_maps))
    assert caught.value.expected_hydrogen_counts == tuple(sorted(expected_hydrogen_counts))


def test_unit_psmiles_validator_rejects_hydrogen_counts_that_differ_from_the_template():
    # A double-bond junction rendered with single-bonded stars: maps, star
    # degrees and the atom count all match the template.
    mol = Chem.MolFromSmiles("C(C[*:2])[*:1]")
    with pytest.raises(InvalidUnitPSmiles) as caught:
        EnsembleCreator._validate_unit_psmiles_mol("R0", mol, [1, 2], 2, [(6, 1), (6, 1)])
    assert caught.value.expected_hydrogen_counts == ((6, 1), (6, 1))
    assert caught.value.actual_hydrogen_counts == ((6, 2), (6, 2))
    assert caught.value.actual_maps == (1, 2) and caught.value.actual_real_atom_count == 2


def test_json_export_stops_before_writing_invalid_unit_psmiles(tmp_path, monkeypatch):
    creator = _make_creator(PEI)
    original = creator._unit_graph_with_stars

    def malformed_renderer(unit_graph, origin_bond_id, *args, **kwargs):
        star_graph = original(unit_graph, origin_bond_id, *args, **kwargs)
        star_graph.add_node(("invalid-unmapped-star", len(star_graph)), atomic_num=0, aromatic=False, charge=0)
        return star_graph

    monkeypatch.setattr(creator, "_unit_graph_with_stars", malformed_renderer)
    json_path = tmp_path / "invalid-ensemble.json"
    with warnings.catch_warnings(), pytest.raises(InvalidUnitPSmiles):
        warnings.simplefilter("ignore")
        creator.create_ensemble(1, output_format="smiles", json_file=str(json_path), seed=0)
    assert not json_path.exists()


@pytest.mark.parametrize(("text", "unit_id", "reference"), PARTNERLESS_CASES)
def test_partnerless_connector_unit_psmiles(text, unit_id, reference):
    creator = _make_creator(text)
    result = creator.create_ensemble(1, output_format="mol_graph", ensemble_info=True, seed=0)
    assert _canonical(result.units[unit_id]["psmiles"]) == _canonical(reference)
    _assert_public_unit_contract(creator, result)
    assert all(data["atomic_num"] > 0 for chain in result.chains for _, data in chain.nodes(data=True))
    dummy_count = 0
    for sequence in result.sequences[0]:
        for unit in sequence:
            for node, data in unit.nodes(data=True):
                if data["atomic_num"] != 0:
                    continue
                dummy_count += 1
                assert unit.degree[node] == 1
                assert unit.nodes[next(iter(unit.neighbors(node)))]["atomic_num"] > 0
    assert dummy_count > 0


@pytest.mark.parametrize(
    ("text", "unit_id", "expected_fragment"),
    [
        pytest.param(PARTNERLESS_INITIATOR, "I0", "*N*", id="partnerless-initiator"),
        pytest.param(PARTNERLESS_REPEAT, "R0", "*NCC", id="partnerless-repeat"),
    ],
)
@pytest.mark.parametrize("output_format", ["mol_graph", "smiles"])
def test_partnerless_sequence_fragments_omit_inactive_sites(text, unit_id, expected_fragment, output_format):
    creator = _make_creator(text)
    labels = g2rins.derive_unit_labels(creator.generative_graph)
    inactive_origins = {str(node) for node, data in creator.generative_graph.nodes(data=True) if data.get("is_connector_placeholder") and node not in labels.bond_id}
    active_origins = {str(node) for node in labels.bond_id}
    assert len(inactive_origins) == 1
    result = creator.create_ensemble(1, output_format=output_format, ensemble_info=True, seed=0)
    _assert_public_unit_contract(creator, result)
    unit_mol = _parse_with_explicit_hydrogens(result.units[unit_id]["psmiles"])
    assert [atom.GetTotalNumHs() for atom in unit_mol.GetAtoms() if atom.GetAtomicNum() == 7] == [1]
    nitrogen_fragments = 0
    for sequence in result.sequences[0]:
        for unit in sequence:
            if output_format == "mol_graph":
                assert not inactive_origins.intersection(data["origin_idx"] for _, data in unit.nodes(data=True))
                for _, data in unit.nodes(data=True):
                    if data.get("is_connector_placeholder"):
                        assert data["origin_idx"] in active_origins
                mol = mol_graph_to_rdkit_mol(unit, kekulize=False)
            else:
                mol = _parse_with_explicit_hydrogens(unit)
            assert mol is not None
            for atom in mol.GetAtoms():
                if atom.GetAtomicNum() == 0:
                    assert atom.GetDegree() == 1
                    atom.SetAtomMapNum(0)
            nitrogens = [atom for atom in mol.GetAtoms() if atom.GetAtomicNum() == 7]
            if nitrogens:
                nitrogen_fragments += 1
                assert [atom.GetTotalNumHs() for atom in nitrogens] == [1]
                assert Chem.MolToSmiles(mol) == _canonical(expected_fragment)
    assert nitrogen_fragments > 0


@pytest.mark.parametrize(("text", "unit_id", "reference"), PARTNERLESS_CASES)
def test_partnerless_connector_json_only_export(text, unit_id, reference, tmp_path):
    creator = _make_creator(text)
    path = tmp_path / "ensemble.json"
    chains = creator.create_ensemble(1, output_format="smiles", json_file=str(path), seed=0)
    exported = json.loads(path.read_text())
    assert exported["ensemble"]["chains"] == chains
    assert _canonical(exported["ensemble"]["units"][unit_id]["psmiles"]) == _canonical(reference)
    placeholders = [node for node in exported["graph"]["nodes"] if node["atomic_num"] == 0]
    if text == PARTNERLESS_SINGLE_SITE:
        assert not placeholders
    else:
        assert placeholders and all(node["is_connector_placeholder"] for node in placeholders)
        assert len([node for node in placeholders if "bond_id" not in node]) == 1
    assert creator.create_ensemble(1, output_format="smiles", seed=0) == chains


def test_partnerless_initiator_parallel_matches_serial():
    creator = _make_creator(PARTNERLESS_INITIATOR)
    serial = creator.create_ensemble(2, output_format="smiles", ensemble_info=True, seed=0)
    parallel = creator.create_ensemble(2, output_format="smiles", ensemble_info=True, seed=0, parallel=True, n_workers=2)
    assert parallel == serial
    _assert_public_unit_contract(creator, parallel)


def test_unit_renderer_drops_only_identified_inactive_placeholders():
    unit = nx.Graph()
    unit.add_node("real", atomic_num=7, origin_idx="real", is_connector_placeholder=False)
    unit.add_node("inactive", atomic_num=0, origin_idx="inactive", is_connector_placeholder=True)
    unit.add_node("wildcard", atomic_num=0, origin_idx="wildcard", is_connector_placeholder=False)
    unit.add_edges_from([("real", "inactive"), ("real", "wildcard")])
    rendered = EnsembleCreator._unit_graph_with_stars(unit, {}, {})
    assert set(rendered) == {"real", "wildcard"}
    assert rendered.has_edge("real", "wildcard")
    assert set(unit) == {"real", "inactive", "wildcard"}


def test_sequence_finalizer_drops_only_identified_inactive_placeholders():
    unit = nx.Graph()
    unit.add_node("real", atomic_num=7, origin_idx="real", is_connector_placeholder=False)
    unit.add_node("inactive", atomic_num=0, origin_idx="inactive", is_connector_placeholder=True)
    unit.add_node("active", atomic_num=0, origin_idx="active", is_connector_placeholder=True)
    unit.add_node("wildcard", atomic_num=0, origin_idx="wildcard", is_connector_placeholder=False)
    unit.add_node("stub", atomic_num=0, origin_idx="far-side", is_connector_placeholder=False, connection=0)
    unit.add_edges_from(("real", node) for node in ("inactive", "active", "wildcard", "stub"))

    EnsembleCreator._contract_sequence_phantoms([[unit]], {"active": 1})

    assert set(unit) == {"real", "active", "wildcard", "stub"}
    assert set(unit.neighbors("real")) == {"active", "wildcard", "stub"}
    assert "connection" not in unit.nodes["active"]
    assert unit.nodes["stub"]["connection"] == 0


@pytest.mark.parametrize(
    "text",
    [pytest.param(text, id=case["id"] if isinstance(case, dict) and isinstance(case.get("id"), str) else f"corpus-{index}") for index, (text, case) in enumerate(CORPUS_CASES.items())],
)
def test_corpus_unit_psmiles_follow_template_contract(text):
    case = CORPUS_CASES[text]
    assert isinstance(case, dict), "Corpus case metadata must be an object."
    error_name = case.get("expected_error")
    assert error_name is None or isinstance(error_name, str), "Expected error must be a known name."
    assert error_name in CORPUS_ERRORS, f"Unknown expected error: {error_name!r}"
    expected_error = CORPUS_ERRORS[error_name]
    creator = _make_creator(text)
    if expected_error is not None:
        # This input intentionally has no default source. Any unexpected
        # NoValidGenerationSource from another case must fail the test.
        with pytest.raises(expected_error):
            creator.create_ensemble(1, ensemble_info=True, seed=0)
        return
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = creator.create_ensemble(1, output_format="mol_graph", ensemble_info=True, max_number_of_discarded_chains=2, seed=0)
    assert result is not None
    _assert_public_unit_contract(creator, result)


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("{[] [<][NH2+]C[>]; [>][H]; [<][H] []}|uniform(100,100)|", id="charged-neighbor"),
        # poisson(600): a chain long enough that a junction between two ring
        # atoms is realized, which is what puts an aromatic bond on a stub.
        pytest.param("{[] [<]c1ccc([>])cc1[>]; [<][H]; [>][H] []}|poisson(600)|", id="aromatic-neighbor"),
    ],
)
@pytest.mark.parametrize("output_format", ["mol_graph", "smiles"])
def test_sequence_stubs_are_neutral_and_non_aromatic(text, output_format):
    creator = _make_creator(text)
    result = creator.create_ensemble(1, output_format=output_format, ensemble_info=True, seed=0)
    stub_count = 0
    replaced_count = 0  # stubs that stand for a charged or aromatic atom (at a capped ring position it is a hydrogen)
    for sequence in result.sequences[0]:
        for unit in sequence:
            if output_format == "mol_graph":
                for node, data in unit.nodes(data=True):
                    if "connection" in data:
                        stub_count += 1
                        assert data["atomic_num"] == 0
                        assert data["charge"] == 0
                        assert data["aromatic"] is False
                        assert data["num_explicit_h"] == -1
                        source = creator.generative_graph.nodes[data["origin_idx"]]
                        replaced_count += source["charge"] > 0 or source["aromatic"]
                        for neighbor in unit.neighbors(node):
                            assert unit[node][neighbor]["aromatic"] is False
            else:
                mol = _parse_with_explicit_hydrogens(unit)
                assert mol is not None
                # A stub bond left aromatic survives fragment-mode conversion and
                # only fails here, on the kekulizing sanitization a caller runs.
                Chem.SanitizeMol(Chem.Mol(mol))
                for atom in mol.GetAtoms():
                    if atom.GetAtomicNum() == 0 and atom.GetAtomMapNum() > 0:
                        stub_count += 1
                        assert atom.GetFormalCharge() == 0
                        assert not atom.GetIsAromatic()
    assert stub_count > 0
    assert output_format == "smiles" or replaced_count > 0


@pytest.mark.parametrize(
    ("text", "expected", "collapsed"),
    [
        pytest.param("{[] [$][C-][$]; [$][H];[$][H] []}|gauss(300.,20.)|", "*[CH-]*", "[CH3-]", id="divalent-carbanion"),
        pytest.param("{[] [<]CC[>], [<]C(F)(F)[>]; [<][H]; [>][H] []}|poisson(200)|", "*C(*)(F)F", "FCF", id="difluoro-comonomer"),
    ],
)
def test_interior_sequence_fragments_keep_their_connection_sites(text, expected, collapsed):
    """An interior unit must not render as a complete small molecule.

    Dropping a split site the sampler did not record turns a divalent carbanion
    into methanide, inflating its hydrogen count, so composition computed from
    sequences is wrong while chains stay correct.
    """
    creator = _make_creator(text)
    result = creator.create_ensemble(1, output_format="smiles", ensemble_info=True, seed=0)
    fragments = {unit for group in result.sequences[0] for unit in group}
    assert expected in fragments
    assert collapsed not in fragments


# Poly(methylphenylsilane), n-butyl and proton ends: the silicon is a stereocentre and carries both connectors.
PMPS = "{[] [<][Si@](C)(c1ccccc1)[>]; [<]CCCC; [>][H] []}|uniform(410,430)|"


def test_unit_record_of_a_stereocentre_with_two_connectors():
    unit = _create_one(PMPS).units["R0"]
    # [>] is bond 1 and [<] bond 2: the written unit with its stars in place of the connectors.
    assert unit["psmiles"] == _canonical("[*:2][Si@](C)(c1ccccc1)[*:1]")
    subgraph = unit["subgraph"]
    silicon = next(node for node, data in subgraph.nodes(data=True) if data["chiral"])
    assert sorted(data["chiral_neighbor_rank"][0] for _u, _v, data in subgraph.out_edges(silicon, data=True)) == [0, 1, 2, 3]


@pytest.mark.parametrize(
    ("end_group", "written"),
    [("[<][C@H](O)c1ccccc1", "[*:1][C@H](O)c1ccccc1"), ("O[C@H](c1ccccc1)[<]", "O[C@H](c1ccccc1)[*:1]")],
    ids=["connector-first", "connector-last"],
)
@pytest.mark.parametrize("n_units", range(1, 9))
def test_end_group_psmiles_does_not_depend_on_chain_length(end_group, written, n_units):
    """Isotactic polystyrene with a chiral carbinol end group.

    The atom ids of the end group grow with the chain. While stereo was read from the order in which a unit copy
    listed its nodes, the copy listed them in set order and the end group came out inverted at 3 and 7 styrene
    units. Stereo is read by atom name now, so that order no longer matters.
    """
    target = int(57.11 + 107.13 + n_units * 104.15) - 10
    result = _create_one(f"{{[] [<]C[C@H](c1ccccc1)[>]; [>]CCCC; {end_group} []}}|uniform({target},{target + 20})|")
    assert result.units["T0"]["psmiles"] == _canonical(written)
