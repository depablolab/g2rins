# (C) 2025 Gervasio Zaldivar, Yuan Tian
# SPDX-License-Identifier: GPL-3.0-only

"""Stereochemistry and isotopes: graph encoding, sampled molecules and RDKit conversion."""

import re
import warnings

import lark
import numpy as np
import pytest

import g2rins
from g2rins.chem_resource import (
    atom_mass,
    atomic_masses,
    chirality_codes,
    isotope_masses,
)
from g2rins.exception import (
    ChiralityNotApplied,
    ChiralNeighborOrderMissing,
    CisTransReferenceMissing,
    IncompatibleGenerativeGraphSchema,
    InconsistentChiralityClass,
    UnknownIsotopeMass,
    UnsupportedChiralConnectorPosition,
    UnsupportedChiralLonePairPosition,
)

LEFT_CONNECTOR = re.compile(r"\[<[^\]]*\]")
RIGHT_CONNECTOR = re.compile(r"\[>[^\]]*\]")
EMPTY_BRANCH = re.compile(r"\([-=#$:/\\]?\)")


def _chain(units, mw):
    return f"[H]{{[>]{', '.join(units)};;[<]}}|uniform({mw},{mw})|[H]"


def _graph(text):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return g2rins.G2rins.make(text).get_graph_creator().get_generative_graph()


def _sample(text, seed=0):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        creator = g2rins.G2rins.make(text).get_graph_creator().get_ensemble_creator()
        return creator.sample_mol_graph(rng=np.random.default_rng(seed))


def _canonical(mol_graph):
    Chem = pytest.importorskip("rdkit.Chem")
    return Chem.MolToSmiles(Chem.RemoveHs(g2rins.mol_graph_to_rdkit_mol(mol_graph)))


def _double_bond_geometries(mol_graph):
    """(E/Z label, bears a Cl) of every stereo double bond of the sampled molecule."""
    Chem = pytest.importorskip("rdkit.Chem")
    mol = g2rins.mol_graph_to_rdkit_mol(mol_graph)
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    labels = {Chem.BondStereo.STEREOE: "E", Chem.BondStereo.STEREOZ: "Z"}
    geometries = []
    for bond in mol.GetBonds():
        if bond.GetStereo() in labels:
            has_cl = any(nbr.GetAtomicNum() == 17 for atom in (bond.GetBeginAtom(), bond.GetEndAtom()) for nbr in atom.GetNeighbors())
            geometries.append((labels[bond.GetStereo()], has_cl))
    return geometries


def _nested(units, n):
    """Plain SMILES of an n-unit chain between two hydrogens: each unit is written into the [>] of the previous one."""
    text = "[H]"
    for i in reversed(range(n)):
        text = RIGHT_CONNECTOR.sub(lambda _match, text=text: text, LEFT_CONNECTOR.sub("", units[i % len(units)]))
    return "[H]" + text


def _unit_heavy_atoms(unit):
    Chem = pytest.importorskip("rdkit.Chem")
    bare = EMPTY_BRANCH.sub("", RIGHT_CONNECTOR.sub("", LEFT_CONNECTOR.sub("", unit))).strip("-=#$:/\\")
    return Chem.MolFromSmiles(bare).GetNumHeavyAtoms()


def _assert_chain_is_the_written_isomer(units, mw, alternatives=()):
    """The sampled chain is the molecule the units spell out when read as plain SMILES, whatever order the sampler visits the atoms."""
    Chem = pytest.importorskip("rdkit.Chem")
    text = _chain(units, mw)
    mol_graph = _sample(text)
    n = sum(1 for _node, data in mol_graph.nodes(data=True) if data["atomic_num"] > 1) // _unit_heavy_atoms(units[0])
    # Folding the written end hydrogens into the reference makes terminal CH2
    # groups explicit to stereo perception, even when their H bond has a slash.
    remove = Chem.RemoveHsParameters()
    remove.removeDefiningBondStereo = True
    expected = {Chem.MolToSmiles(Chem.RemoveHs(Chem.MolFromSmiles(_nested(order, n)), remove)) for order in (units, *alternatives)}
    assert _canonical(mol_graph) in expected, text


@pytest.mark.parametrize(
    ("unit", "mw"),
    [
        ("[<]C/C=C/C[>]", 220),
        ("[<]C/C=C\\C[>]", 220),
        ("[<]C[C@H](C)[>]", 170),
        ("[<]C[C@@H](C)[>]", 170),
        ("[<][C@H](C)C[>]", 170),
        ("[<]C[C@H]([>])C", 170),
        ("[<]C/C=C(\\[>])C", 220),
        ("[<][C@H]1CCCC[C@@H]1[>]", 250),
        ("[<]C[C@H](C1=CCCCC1)[>]", 370),
        ("[<]/C=C/C[>]", 220),
        ("[<]C/C=C/[>]", 220),
        ("[<]C/C=C\\[>]", 220),
        ("[<]CC/1CCCCC/C=C1[>]", 250),
        ("[<]CC1CCCCC/C=C/1[>]", 250),
    ],
    ids=[
        "trans",
        "cis",
        "chiral_at",
        "chiral_atat",
        "chiral_first_atom",
        "connector_in_branch_chiral",
        "connector_in_branch_alkene",
        "ring_two_centers",
        "chiral_with_ring_substituent",
        "mark_on_left_connector_bond",
        "mark_on_right_connector_bond",
        "cis_across_connector_bond",
        "mark_at_opening_ring_digit",
        "mark_at_closing_ring_digit",
    ],
)
def test_sampled_chain_is_the_written_isomer(unit, mw):
    _assert_chain_is_the_written_isomer([unit], mw)


def test_two_alternating_units_keep_their_own_configuration():
    units = ["[<|0 0 0 1|]C[C@H](C)[>|0 0 1 0|]", "[<|0 1 0 0|]C[C@@H](C)[>|1 0 0 0|]"]
    _assert_chain_is_the_written_isomer(units, 170, alternatives=[units[::-1]])


def test_entry_side_does_not_change_the_molecule():
    left = _canonical(_sample("[H]{[>][<]C[C@H](C)[>];;[<]}|uniform(170,170)|[H]"))
    right = _canonical(_sample("[H]{[<][<]C[C@H](C)[>];;[>]}|uniform(170,170)|[H]"))
    assert "@" in left
    assert left == right


@pytest.mark.parametrize("text", ["[H]{[>][<]C[C@H](C)[>];;[<]}|uniform(170,170)|[H]", r"{[] [<]/C=C/[>]; C[>]; [<]C []}|uniform(260,275)|"])
def test_stereo_attributes_of_the_template_and_of_a_sampled_molecule(text):
    graph = _graph(text)
    for _node, data in graph.nodes(data=True):
        assert isinstance(data["chiral"], int)
        assert isinstance(data["isotope"], int)
    for _u, _v, data in graph.edges(data=True):
        assert data["cis_trans_mark"] in (0, 1, 2)
        assert data["cis_trans_flip"] in (0, 1)
        assert isinstance(data["chiral_neighbor_rank"], list) and len(data["chiral_neighbor_rank"]) == 2
    # A sampled molecule keeps the codes and the marks. It stores positions as neighbor lists on its chiral atoms,
    # and the generation-only flip bit stays out of it.
    sampled = _sample(text)
    for node, data in sampled.nodes(data=True):
        assert isinstance(data["chiral"], int) and isinstance(data["isotope"], int)
        # A chiral atom lists its neighbors in writing order; no other atom carries the list.
        assert ("chiral_neighbors" in data) == bool(data["chiral"])
        # The sampler's own bookkeeping does not leave the sampler.
        assert "chiral_slot" not in data and "realized_partner" not in data
        # An entry is the name (unit_index, unit_atom) of a bonded atom.
        bonded = {(sampled.nodes[other]["unit_index"], sampled.nodes[other]["unit_atom"]) for other in sampled.neighbors(node)}
        for neighbor in data.get("chiral_neighbors", []):
            assert neighbor is None or neighbor == "implicit" or neighbor in bonded
    for u, v, data in sampled.edges(data=True):
        assert data["cis_trans_mark"] in (0, 1, 2)
        # A mark names the atom it is read from; written positions live on the atoms, not on the bonds.
        ends = [(sampled.nodes[end]["unit_index"], sampled.nodes[end]["unit_atom"]) for end in (u, v)]
        assert (data.get("cis_trans_from") in ends) == bool(data["cis_trans_mark"])
        assert "chiral_neighbor_rank" not in data and "cis_trans_flip" not in data


POLYACETYLENE = [
    (r"{[] [<]/C=C\[>]; [H][>]; [<][H] []}|gauss(400,10)|", "Z"),
    (r"{[] [$]\C=C/[$]; [H][$]; [$][H] []}|gauss(400,10)|", "Z"),
    (r"{[] [$]/C=C/[$]; [H][$]; [$][H] []}|gauss(400,10)|", "E"),
    (r"{[] [<]C=C/[>]; [H][>]; [<][H] []}|gauss(400,10)|", "E"),
]


@pytest.mark.parametrize(("text", "geometry"), POLYACETYLENE, ids=["cis_both_marks", "cis_dollar", "trans_dollar", "trans_one_mark"])
def test_every_junction_keeps_the_written_double_bond_geometry(text, geometry):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        creator = g2rins.G2rins.make(text).get_graph_creator().get_ensemble_creator()
    for seed in range(3):
        geometries = _double_bond_geometries(creator.sample_mol_graph(rng=np.random.default_rng(seed)))
        assert len(geometries) >= 3
        assert {label for label, _has_cl in geometries} == {geometry}, text


def test_a_terminator_with_the_opposite_junction_mark_is_re_expressed():
    geometries = _double_bond_geometries(_sample(r"{[] [<]/C=C\[>]; [H][>]; [<]/C=C/Cl []}|gauss(400,10)|"))
    assert [label for label, has_cl in geometries if has_cl] == ["E"]
    assert {label for label, has_cl in geometries if not has_cl} == {"Z"}


@pytest.mark.parametrize(("mark", "geometry"), [("/", "E"), ("\\", "Z")])
@pytest.mark.parametrize("cap", ["[H]", "[2H]"])
def test_terminal_polyacetylene_geometry_depends_on_the_realized_hydrogens(mark, geometry, cap):
    Chem = pytest.importorskip("rdkit.Chem")
    graph = _sample(f"{{[] [<]/C=C{mark}[>]; [>]CCCC; [<]{cap} []}}|uniform(260,275)|")
    mol = g2rins.mol_graph_to_rdkit_mol(graph)
    hydrogen = next(atom for atom in mol.GetAtoms() if atom.GetAtomicNum() == 1)
    terminal = next(bond for bond in hydrogen.GetNeighbors()[0].GetBonds() if bond.GetBondType() == Chem.BondType.DOUBLE)
    specified = {"E": Chem.BondStereo.STEREOE, "Z": Chem.BondStereo.STEREOZ}[geometry]
    assert terminal.GetStereo() == (Chem.BondStereo.STEREONONE if cap == "[H]" else specified)
    interior = [bond for bond in mol.GetBonds() if bond.GetBondType() == Chem.BondType.DOUBLE and bond.GetIdx() != terminal.GetIdx()]
    assert len(interior) >= 3
    assert all(bond.GetStereo() == specified for bond in interior)


@pytest.mark.parametrize(
    ("text", "junctions"),
    [
        (POLYACETYLENE[0][0], [(2, 1)] * 2),
        (POLYACETYLENE[1][0], [(1, 1)] * 4),
        (POLYACETYLENE[2][0], [(1, 0), (1, 1), (2, 0), (2, 1)]),
        (POLYACETYLENE[3][0], [(1, 0), (2, 0)]),
    ],
    ids=["cis_both_marks", "cis_dollar", "trans_dollar", "trans_one_mark"],
)
def test_junction_bond_carries_the_source_mark_and_the_flip_bit(text, junctions):
    graph = _graph(text)
    propagation = [(data["cis_trans_mark"], data["cis_trans_flip"]) for _u, _v, data in graph.edges(data=True) if data["propagation_weight"] > 0]
    assert sorted(propagation) == junctions
    assert all(data["cis_trans_flip"] == 0 for _u, _v, data in graph.edges(data=True) if data["static"])


def test_cis_trans_mark_is_flipped_on_the_reverse_edge():
    graph = _graph("[H]{[>][<]C/C=C\\C[>];;[<]}|uniform(220,220)|[H]")
    marked = [(u, v, data["cis_trans_mark"]) for u, v, data in graph.edges(data=True) if data["cis_trans_mark"]]
    assert {mark for _u, _v, mark in marked} == {1, 2}
    for u, v, mark in marked:
        assert any(data["cis_trans_mark"] == 3 - mark for data in graph.get_edge_data(v, u).values())


def test_isotope_is_carried_into_graph_molecule_and_smiles():
    pytest.importorskip("rdkit.Chem")
    text = _chain(["[<]C[13CH2][>]"], 100)
    assert {data["isotope"] for _node, data in _graph(text).nodes(data=True)} == {0, 13}
    mol_graph = _sample(text)
    assert {data["isotope"] for _node, data in mol_graph.nodes(data=True)} == {0, 13}
    mol = g2rins.mol_graph_to_rdkit_mol(mol_graph)
    assert sorted({atom.GetIsotope() for atom in mol.GetAtoms()}) == [0, 13]
    assert "[13CH2]" in g2rins.mol_graph_to_smiles(mol_graph)


def test_written_isotope_twelve_differs_from_unspecified():
    assert {data["isotope"] for _node, data in _graph("[12CH3]C").nodes(data=True)} == {0, 12}


def test_atom_mass_uses_the_isotopic_mass():
    assert atom_mass(6, 0) == atomic_masses[6]
    assert atom_mass(6, 13) == isotope_masses[(6, 13)] == pytest.approx(13.00335)
    assert atom_mass(1, 2) == pytest.approx(2.01410)
    with pytest.warns(UnknownIsotopeMass):
        assert atom_mass(6, 11) == 11.0


# Poly(methylphenylsilane) from a masked disilene: n-butyl from the initiator, a proton from the quench. The silicon is the
# stereocentre and carries both connectors. The two ends differ on purpose: between equal ends an all-@ chain is its own
# mirror image, so it could not tell @ from @@.
PMPS = "{{[] [<][Si{mark}](C)(c1ccccc1)[>]; [<]CCCC; [>][H] []}}|uniform(410,430)|"
# Poly(ethyl 2-ylideneacetate) from ethyl diazoacetate, methoxy and proton ends: the backbone carbon carries both connectors.
POLY_ETHYL_YLIDENEACETATE = "{[] [<][C@H](C(=O)OCC)[>]; [<]OC; [>][H] []}|uniform(370,380)|"


def _written(smiles):
    """Canonical SMILES of a chain written by hand, with its explicit hydrogens folded in."""
    Chem = pytest.importorskip("rdkit.Chem")
    params = Chem.SmilesParserParams()
    params.removeHs = False
    return Chem.MolToSmiles(Chem.RemoveHs(Chem.MolFromSmiles(smiles, params)))


@pytest.mark.parametrize(
    ("text", "unit", "end"),
    [
        # The chain is the unit text repeated between the hydrogen on [<] (left) and the group on [>] (right).
        (PMPS.format(mark="@"), "[Si@](C)(c1ccccc1)", "CCCC"),
        (PMPS.format(mark="@@"), "[Si@@](C)(c1ccccc1)", "CCCC"),
        (PMPS.format(mark="@TH1"), "[Si@](C)(c1ccccc1)", "CCCC"),
        (POLY_ETHYL_YLIDENEACETATE, "[C@H](C(=O)OCC)", "OC"),
    ],
    ids=["silane-@", "silane-@@", "silane-@TH1", "ylideneacetate"],
)
def test_one_atom_backbone_is_the_written_isomer(text, unit, end):
    with warnings.catch_warnings():
        warnings.simplefilter("error", ChiralityNotApplied)
        graph = _sample(text)
        # One stereocentre per repeat unit: the number of units is read from the sample.
        count = sum(1 for _node, data in graph.nodes(data=True) if data["chiral"])
        assert count >= 3
        chain = "[H]" + unit * count + end
        mirror = chain.replace("@@", "%").replace("@", "@@").replace("%", "@")
        assert _written(chain) != _written(mirror), "the reference must not be its own mirror image"
        assert _canonical(graph) == _written(chain)


@pytest.mark.parametrize("include_bond_connectors", [False, True])
def test_split_atom_keeps_the_written_position_of_every_connector(include_bond_connectors):
    """Each connector of an atom with several connectors moves to a placeholder; the bond to that placeholder keeps its rank."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        graph = g2rins.G2rins.make(PMPS.format(mark="@")).get_graph_creator().get_generative_graph(include_bond_connectors=include_bond_connectors)
    silicon = next(node for node, data in graph.nodes(data=True) if data["chiral"])
    assert graph.nodes[silicon]["chiral"] == chirality_codes[("TH", 1)]
    # [<] 0, methyl 1, phenyl 2, [>] 3
    assert sorted(data["chiral_neighbor_rank"][0] for _u, _v, data in graph.out_edges(silicon, data=True)) == [0, 1, 2, 3]


def _nest(unit_with_slot, n, innermost):
    """Nest n copies of a unit into one another at NEXT, the last one holding `innermost`."""
    text = innermost
    for _ in range(n):
        text = unit_with_slot.replace("NEXT", text)
    return text


@pytest.mark.parametrize(
    ("unit", "unit_with_slot", "target"),
    [
        # poly(methylphenylsilane): the silicon carries both connectors
        ("[<][Si@](C)(c1ccccc1)[>]", "[Si@](C)(c1ccccc1)(NEXT)", 420),
        ("[<][Si@](C)([>])c1ccccc1", "[Si@](C)(NEXT)c1ccccc1", 420),
        ("[<][Si@]([>])(C)c1ccccc1", "[Si@](NEXT)(C)c1ccccc1", 420),
        # poly(alpha-methylstyrene): the quaternary carbon carries one connector
        ("[<]C[C@](C)(c1ccccc1)[>]", "C[C@](C)(c1ccccc1)(NEXT)", 412),
        ("[<]C[C@](C)([>])c1ccccc1", "C[C@](C)(NEXT)c1ccccc1", 412),
    ],
    ids=["silane-last", "silane-middle", "silane-first", "methylstyrene-last", "methylstyrene-middle"],
)
@pytest.mark.parametrize("end", ["[H]", "[Si](C)(C)C"], ids=["open", "trimethylsilyl"])
def test_chain_end_keeps_the_written_configuration(unit, unit_with_slot, target, end):
    """Butyl-started short chain whose last [>] is left open (the site takes a hydrogen) or capped with trimethylsilyl.

    The hydrogen of an open end stands where the connector was written, wherever that is among the neighbors.
    """
    capped = end != "[H]"
    target += 72 if capped else 0
    text = f"{{[] {unit}; [>]CCCC; {'[<][Si](C)(C)C' if capped else ''} []}}|uniform({target - 8},{target + 8})|"
    graph = _sample(text)
    # One stereocentre per repeat unit: the number of units is read from the sample.
    count = sum(1 for _node, data in graph.nodes(data=True) if data["chiral"])
    assert count >= 3
    chain = "CCCC" + _nest(unit_with_slot, count, end)
    mirror = chain.replace("@@", "%").replace("@", "@@").replace("%", "@")
    assert _written(chain) != _written(mirror), "the reference must not be its own mirror image"
    assert _canonical(graph) == _written(chain)


# Six common polymers in their stereoregular forms, and cellulose. A case is the repeat unit, the two end groups as the
# string writes them, the same two ends as they stand in a chain written by hand, the molar-mass window, and what every
# repeat unit must show. The windows of a few kg/mol give 12 to 50 repeat units.
#
# - Polypropylene: n-propyl and isobutyl ends, as hydrogen leaves them with a metallocene catalyst.
# - Polystyrene: a methyl group on the first methylene and a hydrogen on the last methine, the saturated ends of
#   syndiotactic polystyrene from titanium catalysts.
# - Poly(methyl methacrylate): tert-butyl and hydrogen ends, from tert-butylmagnesium bromide (isotactic) or
#   tert-butyllithium with a trialkylaluminium (syndiotactic) in toluene at -78 C, quenched with methanol.
# - Polyisoprene and polybutadiene: all-cis and all-trans 1,4 chains with butyl and hydrogen ends.
# - Polylactide: the benzyl ester and hydroxyl ends of a ring-opening polymerization started by benzyl alcohol. The
#   repeat unit is one lactide (two lactoyl units), and an L- and a D-lactide for the heterotactic chain.
# - Cellulose: beta-D-glucose units joined from C1 to O4, the unit written from C4 to O1, with a hydroxyl group at both
#   ends. It is here for a unit whose stereocentres sit in a ring, which none of the six polymers has.
#
# A syndiotactic chain is written with two monomer units per repeat unit, the second with the other mark. The two ends
# of every chain differ on purpose: between equal ends a tactic chain could be its own mirror image.
POLYMERS = {
    "isotactic-PP": ("[<]C[C@H](C)[>]", "[H][>]", "[<]CCC", "[H]", "CCC", (2100, 2140), "m"),
    "syndiotactic-PP": ("[<]C[C@H](C)C[C@@H](C)[>]", "[H][>]", "[<]CCC", "[H]", "CCC", (2100, 2180), "r"),
    "isotactic-PS": ("[<]C[C@H](c1ccccc1)[>]", "C[>]", "[<][H]", "C", "[H]", (5200, 5300), "m"),
    "syndiotactic-PS": ("[<]C[C@H](c1ccccc1)C[C@@H](c1ccccc1)[>]", "C[>]", "[<][H]", "C", "[H]", (5200, 5400), "r"),
    "isotactic-PMMA": ("[<]C[C@](C)(C(=O)OC)[>]", "CC(C)(C)[>]", "[<][H]", "CC(C)(C)", "[H]", (5000, 5100), "m"),
    "syndiotactic-PMMA": ("[<]C[C@](C)(C(=O)OC)C[C@@](C)(C(=O)OC)[>]", "CC(C)(C)[>]", "[<][H]", "CC(C)(C)", "[H]", (5000, 5200), "r"),
    # Isotactic again, written another way: the outgoing connector stands before the ester group, which turns the mark
    # around, and in the second case no terminator is written, so the last site takes its hydrogen as an open end.
    "isotactic-PMMA-two-units": ("[<]C[C@](C)(C(=O)OC)C[C@@](C)([>])C(=O)OC", "CC(C)(C)[>]", "[<][H]", "CC(C)(C)", "[H]", (5000, 5200), "m"),
    "isotactic-PMMA-open-end": ("[<]C[C@](C)([>])C(=O)OC", "CC(C)(C)[>]", "", "CC(C)(C)", "[H]", (5000, 5100), "m"),
    "cis-1,4-PI": ("[<]C/C=C(C)\\C[>]", "CCC(C)[>]", "[<][H]", "CCC(C)", "[H]", (3400, 3460), "Z"),
    "trans-1,4-PI": ("[<]C/C=C(C)/C[>]", "CCC(C)[>]", "[<][H]", "CCC(C)", "[H]", (3400, 3460), "E"),
    "cis-1,4-PB": ("[<]C/C=C\\C[>]", "CCCC[>]", "[<][H]", "CCCC", "[H]", (2700, 2750), "Z"),
    "trans-1,4-PB": ("[<]C/C=C/C[>]", "CCCC[>]", "[<][H]", "CCCC", "[H]", (2700, 2750), "E"),
    "PLLA": ("[<]O[C@@H](C)C(=O)O[C@@H](C)C(=O)[>]", "[<]OCc1ccccc1", "[>][H]", "[H]", "OCc1ccccc1", (3600, 3750), "SS"),
    "PDLA": ("[<]O[C@H](C)C(=O)O[C@H](C)C(=O)[>]", "[<]OCc1ccccc1", "[>][H]", "[H]", "OCc1ccccc1", (3600, 3750), "RR"),
    "syndiotactic-PLA": ("[<]O[C@@H](C)C(=O)O[C@H](C)C(=O)[>]", "[<]OCc1ccccc1", "[>][H]", "[H]", "OCc1ccccc1", (3600, 3750), "SR"),
    "heterotactic-PLA": ("[<]O[C@@H](C)C(=O)O[C@@H](C)C(=O)O[C@H](C)C(=O)O[C@H](C)C(=O)[>]", "[<]OCc1ccccc1", "[>][H]", "[H]", "OCc1ccccc1", (3600, 3900), "SS" + "RR"),
    "cellulose": ("[<][C@H]([C@@H](CO)O2)[C@H](O)[C@@H](O)[C@@H]2O[>]", "[<][H]", "O[>]", "O", "[H]", (3240, 3280), "beta-D-glucose"),
}


def _polymer(name):
    """The G2RINS string of a case of POLYMERS."""
    unit, initiator, terminator, _start, _end, (low, high), _shows = POLYMERS[name]
    return f"{{[] {unit}; {initiator}; {terminator} []}}|uniform({low},{high})|"


def _repeated(unit, count, start, end):
    """A chain written by hand: the unit text `count` times between two end groups.

    Every [>] takes the rest of the chain in the place where it is written, and `start` stands at the first [<].
    """
    chain = end
    for _ in range(count):
        chain = unit.replace("[<]", "").replace("[>]", chain)
    return start + chain


def _unit_count(mol_graph, unit, start, end):
    """Number of repeat units of a sampled chain, from its heavy atoms."""
    Chem = pytest.importorskip("rdkit.Chem")
    one, two = (Chem.MolFromSmiles(_repeated(unit, count, start, end)).GetNumHeavyAtoms() for count in (1, 2))
    heavy = sum(1 for _node, data in mol_graph.nodes(data=True) if data["atomic_num"] > 1)
    more, rest = divmod(heavy - one, two - one)
    assert rest == 0
    return more + 1


def _equals_its_mirror_image(mol):
    Chem = pytest.importorskip("rdkit.Chem")
    mirror = Chem.Mol(mol)
    for atom in mirror.GetAtoms():
        if atom.GetChiralTag() in (Chem.ChiralType.CHI_TETRAHEDRAL_CW, Chem.ChiralType.CHI_TETRAHEDRAL_CCW):
            atom.InvertChirality()
    return Chem.MolToSmiles(mol) == Chem.MolToSmiles(mirror)


def _diads(mol_graph):
    """The relative configuration of neighboring stereocentres along a vinyl chain: "m" or "r" for every pair.

    A pair is cut out of the chain with the methylene between its two centres, and the same cap is put on its two outer
    backbone bonds. For an m diad (like configurations) the capped piece equals its mirror image, for an r diad
    (unlike configurations) it does not (IUPAC Recommendations 2020, Pure and Applied Chemistry 92, 1769). R/S descriptors
    cannot tell this: along an isotactic chain they change where the longer branch changes sides. Only pairs whose two
    outer backbone atoms are methylene groups are read.
    """
    Chem = pytest.importorskip("rdkit.Chem")
    mol = Chem.RemoveHs(g2rins.mol_graph_to_rdkit_mol(mol_graph))
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    distances = Chem.GetDistanceMatrix(mol)
    path = Chem.GetShortestPath(mol, *(int(index) for index in divmod(int(distances.argmax()), mol.GetNumAtoms())))
    centres = [index for index, atom in enumerate(path) if mol.GetAtomWithIdx(atom).GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED]

    def methylene(index):
        atom = mol.GetAtomWithIdx(path[index])
        return atom.GetSymbol() == "C" and atom.GetDegree() == 2 and atom.GetTotalNumHs() == 2

    diads = ""
    for first, second in zip(centres, centres[1:], strict=False):
        if second - first != 2 or first == 0 or second == len(path) - 1 or not (methylene(first - 1) and methylene(second + 1)):
            continue
        outer_bonds = [mol.GetBondBetweenAtoms(path[first - 1], path[first]).GetIdx(), mol.GetBondBetweenAtoms(path[second], path[second + 1]).GetIdx()]
        atoms_of_piece = []
        pieces = Chem.GetMolFrags(Chem.FragmentOnBonds(mol, outer_bonds, dummyLabels=[(0, 0), (0, 0)]), asMols=True, fragsMolAtomMapping=atoms_of_piece)
        piece = next(piece for piece, atoms in zip(pieces, atoms_of_piece, strict=True) if path[first] in atoms)
        Chem.AssignStereochemistry(piece, cleanIt=True, force=True)
        diads += "m" if _equals_its_mirror_image(piece) else "r"
    return diads


def _double_bonds(mol):
    """How many carbon-carbon double bonds of a molecule are Z, E, or without a geometry ("none")."""
    Chem = pytest.importorskip("rdkit.Chem")
    labels = {Chem.BondStereo.STEREOZ: "Z", Chem.BondStereo.STEREOE: "E"}
    found = {}
    for bond in mol.GetBonds():
        if bond.GetBondType() == Chem.BondType.DOUBLE and bond.GetBeginAtom().GetSymbol() == bond.GetEndAtom().GetSymbol() == "C":
            label = labels.get(bond.GetStereo(), "none")
            found[label] = found.get(label, 0) + 1
    return found


def _descriptors(mol):
    """R/S descriptors of the stereocentres of a molecule, in their order along its longest path."""
    Chem = pytest.importorskip("rdkit.Chem")
    mol = Chem.RemoveHs(mol)
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    distances = Chem.GetDistanceMatrix(mol)
    from_end = distances[int(distances.argmax()) // mol.GetNumAtoms()]
    return "".join(label for _distance, label in sorted((from_end[atom.GetIdx()], atom.GetProp("_CIPCode")) for atom in mol.GetAtoms() if atom.HasProp("_CIPCode")))


@pytest.mark.parametrize("name", list(POLYMERS))
def test_polymer_chain_is_the_chain_written_by_hand(name):
    """A chain of 12 to 50 repeat units is the unit text repeated between its two end groups."""
    unit, _initiator, _terminator, start, end, _window, _shows = POLYMERS[name]
    graph = _sample(_polymer(name))
    count = _unit_count(graph, unit, start, end)
    assert count >= 12
    chain = _repeated(unit, count, start, end)
    if "@" in chain:
        mirror = chain.replace("@@", "%").replace("@", "@@").replace("%", "@")
        assert _written(chain) != _written(mirror), "the reference must not be its own mirror image"
    assert _canonical(graph) == _written(chain)


@pytest.mark.parametrize("name", [name for name, case in POLYMERS.items() if case[-1] in ("m", "r")])
def test_tactic_vinyl_polymer_has_one_kind_of_diad(name):
    """In an isotactic chain every pair of neighboring stereocentres is an m diad, in a syndiotactic chain an r diad."""
    diads = _diads(_sample(_polymer(name)))
    assert len(diads) >= 40
    assert set(diads) == {POLYMERS[name][-1]}


@pytest.mark.parametrize("name", [name for name, case in POLYMERS.items() if case[-1] in ("Z", "E")])
def test_diene_polymer_has_one_double_bond_geometry(name):
    """Every cis-1,4 unit is a Z double bond and every trans-1,4 unit an E double bond.

    The hydrogen end of polyisoprene sits on the methylene next to C(CH3), so the last double bond carries two methyl
    groups on one carbon and has no geometry. In polybutadiene every unit keeps its geometry.
    """
    Chem = pytest.importorskip("rdkit.Chem")
    unit, _initiator, _terminator, start, end, _window, geometry = POLYMERS[name]
    graph = _sample(_polymer(name))
    mol = Chem.RemoveHs(g2rins.mol_graph_to_rdkit_mol(graph))
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    two_methyls = len(mol.GetSubstructMatches(Chem.MolFromSmarts("[CH3]C([CH3])=C")))
    assert two_methyls == (1 if name.endswith("PI") else 0)
    expected = {geometry: _unit_count(graph, unit, start, end) - two_methyls} | ({"none": 1} if two_methyls else {})
    assert _double_bonds(mol) == expected


# Poly(phenylacetylene) of about 5 kg/mol. Rhodium catalysts give the cis-transoidal chain; the trans chain is written here as
# its isomer. The chain starts with the triphenylvinyl group of the vinyl-rhodium initiator [(tfb)Rh(CPh=CPh2)(PPh3)], which
# polymerizes phenylacetylene in a living way (Kobunshi Ronbunshu 2007, 64, 643), and ends with a hydrogen. A cis unit is an
# E double bond, because the phenyl group ranks above the chain.
#
# No polymer of POLYMERS reaches these junctions: here both ends of a unit are atoms of its double bond. For each geometry,
# every case is the same chain with the marks written in another place: geometry, repeat unit, initiator, terminators.
TRIPHENYLVINYL = "C(c1ccccc1)(=C(c1ccccc1)c1ccccc1)"
POLY_PHENYLACETYLENE = {
    # The mark stands on the phenyl group, and the last unit is written out as a styryl end.
    "cis-mark-on-phenyl": ("E", r"[<]/C=C(/c1ccccc1)[>]", TRIPHENYLVINYL + "[>]", r"[<]/C=C/c1ccccc1"),
    "cis-grown-from-the-styryl-end": ("E", r"[<]/C=C(/c1ccccc1)[>]", r"[<]/C=C/c1ccccc1", TRIPHENYLVINYL + "[>]"),
    "cis-from-the-phenyl-carbon": ("E", r"[>]C(\c1ccccc1)=C/[<]", TRIPHENYLVINYL + "[>]", r"[<]/C=C/c1ccccc1"),
    "trans-mark-on-phenyl": ("Z", r"[<]/C=C(\c1ccccc1)[>]", TRIPHENYLVINYL + "[>]", r"[<]\C=C/c1ccccc1"),
    # The phenyl group has a connector of its own, and the mark stands there.
    "cis-mark-on-phenyl-connector": ("E", r"[<]/C=C(/[>1])[>]", TRIPHENYLVINYL + "[>]", r"[<]/C=C/c1ccccc1, [<1]c1ccccc1"),
    "trans-mark-on-phenyl-connector": ("Z", r"[<]/C=C(\[>1])[>]", TRIPHENYLVINYL + "[>]", r"[<]\C=C/c1ccccc1, [<1]c1ccccc1"),
    # The mark stands on the connector toward the next unit, which stays open at the last unit and holds its hydrogen.
    "cis-open-end": ("E", r"[<]/C=C(c1ccccc1)\[>]", TRIPHENYLVINYL + "[>]", ""),
    "trans-open-end": ("Z", r"[<]/C=C(c1ccccc1)/[>]", TRIPHENYLVINYL + "[>]", ""),
    "cis-open-end-phenyl-connector": ("E", r"[<]/C=C(\[>])[>1]", TRIPHENYLVINYL + "[>]", "[<1]c1ccccc1"),
    "trans-open-end-phenyl-connector": ("Z", r"[<]/C=C(/[>])[>1]", TRIPHENYLVINYL + "[>]", "[<1]c1ccccc1"),
}


@pytest.mark.parametrize("name", list(POLY_PHENYLACETYLENE))
def test_poly_phenylacetylene_keeps_its_geometry_wherever_the_mark_is_written(name):
    """The chain is the one written by hand with a mark on every backbone bond, up to and including its last unit."""
    Chem = pytest.importorskip("rdkit.Chem")
    geometry, unit, initiator, terminators = POLY_PHENYLACETYLENE[name]
    graph = _sample(f"{{[] {unit}; {initiator}; {terminators} []}}|uniform(5400,5500)|")
    # 20 heavy atoms in the triphenylvinyl group, 8 in every unit
    count, rest = divmod(sum(1 for _node, data in graph.nodes(data=True) if data["atomic_num"] > 1) - 20, 8)
    assert rest == 0 and count >= 50
    # Along the chain a trans unit keeps the direction of the mark and a cis unit turns it round.
    chain, mark = TRIPHENYLVINYL, "/"
    for _ in range(count):
        chain += f"{mark}C=C(c1ccccc1)"
        if geometry == "E":
            mark = {"/": "\\", "\\": "/"}[mark]
    assert _canonical(graph) == _written(f"{chain}{mark}[H]")
    # The double bond of the triphenylvinyl group has no geometry.
    assert _double_bonds(Chem.RemoveHs(g2rins.mol_graph_to_rdkit_mol(graph))) == {geometry: count, "none": 1}
    assert not any("connector_cis_trans_mark" in data for _node, data in graph.nodes(data=True))


@pytest.mark.parametrize("unit", [r"[<]/C(C)=C\CC[>]", r"[<]/C(C)=C/CC[>]"], ids=["cis-1,4-PI", "trans-1,4-PI"])
def test_open_connector_at_the_methyl_carbon_of_polyisoprene_keeps_the_geometry(unit):
    """1,4-Polyisoprene cut at its double bond: the first unit holds a hydrogen where its connector, and the mark, was written."""
    graph = _sample(f"{{[] {unit}; [<]CCCC; []}}|uniform(3400,3460)|")
    count = _unit_count(graph, unit, "[H]", "CCCC")
    assert count >= 45
    assert _canonical(graph) == _written(_repeated(unit, count, "[H]", "CCCC"))


def test_open_end_next_to_a_conjugated_side_group_keeps_the_geometry_of_both():
    """The last unit of a cis polyacetylene whose side groups have a double bond next to the backbone.

    This polymer, of 3-methyl-3-penten-1-yne, is made up: no other string here has a second double bond at an open end.
    The mark of the open connector moves to the bond between the two double bonds, and both have to agree with it.
    """
    Chem = pytest.importorskip("rdkit.Chem")
    for side_group in (r"C(/C)=C/C", r"C(\C)=C\C", r"C(C)=C/C"):
        graph = _sample(rf"{{[] [<]/C=C(\[>]){side_group}; C[>]; []}}|uniform(1180,1230)|")
        count, rest = divmod(sum(1 for _node, data in graph.nodes(data=True) if data["atomic_num"] > 1) - 1, 6)
        assert rest == 0 and count >= 14
        # In the third string only the far end of the side group is marked, so its double bond has no geometry. It must not
        # get one from the moved mark: the mark is not moved, and the last double bond of the backbone has no geometry either.
        expected = {"E": count - 1, "none": count + 1} if side_group == r"C(C)=C/C" else {"E": 2 * count}
        assert _double_bonds(Chem.RemoveHs(g2rins.mol_graph_to_rdkit_mol(graph))) == expected, side_group


# SMILES as PubChem gives them: L-lactide (3S,6S) is CID 107983, D-lactide (3R,6R) is CID 5325924 and meso-lactide (3R,6S) is CID 6950374.
LACTIDES = {"L": "C[C@H]1C(=O)O[C@H](C(=O)O1)C", "D": "C[C@@H]1C(=O)O[C@@H](C(=O)O1)C", "meso": "C[C@@H]1C(=O)O[C@H](C(=O)O1)C"}


@pytest.mark.parametrize(("name", "lactides"), [("PLLA", ["L"]), ("PDLA", ["D"]), ("syndiotactic-PLA", ["meso"]), ("heterotactic-PLA", ["L", "D"])])
def test_polylactide_has_the_configuration_of_its_lactide(name, lactides):
    """The lactoyl centres of a chain have the descriptors of the lactide it is made of, in the order of the repeat unit."""
    Chem = pytest.importorskip("rdkit.Chem")
    unit, _initiator, _terminator, start, end, _window, pattern = POLYMERS[name]
    graph = _sample(_polymer(name))
    count = _unit_count(graph, unit, start, end)
    found = _descriptors(g2rins.mol_graph_to_rdkit_mol(graph))
    assert sorted(found) == sorted("".join(_descriptors(Chem.MolFromSmiles(LACTIDES[lactide])) for lactide in lactides) * count)
    assert found in (pattern * count, (pattern * count)[::-1])


# One chain per kind of stereo reference. The six polymers give a stereocentre with one connector, a quaternary one,
# marks inside a unit and a chiral end group (a sec-butyl end with a written configuration). Two kinds need other
# polymers: a stereocentre that carries both connectors, here poly(methylphenylsilane) with an open end, and marks on
# the junction bonds, here polyacetylene.
STEREO_CHAINS = {
    "isotactic-PP": _polymer("isotactic-PP"),
    "syndiotactic-PS": _polymer("syndiotactic-PS"),
    "isotactic-PMMA": _polymer("isotactic-PMMA"),
    "cis-1,4-PI-chiral-end": "{[] [<]C/C=C(C)\\C[>]; CC[C@H](C)[>]; [<][H] []}|uniform(3400,3460)|",
    "trans-1,4-PB": _polymer("trans-1,4-PB"),
    "PLLA": _polymer("PLLA"),
    "silane-open-end": "{[] [<][Si@](C)([>])c1ccccc1; [>]CCCC; []}|uniform(900,920)|",
    "trans-acetylene": "{[] [$]/C=C/[$]; CCCC[$]; [$][H] []}|uniform(260,275)|",
    "cis-acetylene": "{[] [<]/C=C\\[>]; [>]CCCC; [<][H] []}|uniform(260,275)|",
    # A polydiacetylene with hydrogen ends: the mark of its first double bond sits on the bond to an end-group hydrogen.
    # RDKit's RemoveHs returns the other isomer for some bond orders unless that bond begins at the double-bond atom.
    "polydiacetylene": "{[] [<]/C(COS(=O)(=O)c1ccc(C)cc1)=C(COS(=O)(=O)c1ccc(C)cc1)/C#C[>]; [H][>]; [<][H] []}|uniform(4200,4300)|",
}


@pytest.mark.parametrize("text", list(STEREO_CHAINS.values()), ids=list(STEREO_CHAINS))
def test_stereo_does_not_depend_on_node_or_bond_order(text):
    """The same molecule with its nodes and bonds listed in another order, and bond ends swapped, is the same isomer."""
    import random

    import networkx as nx

    graph = _sample(text)
    reference = _canonical(graph)
    assert "@" in reference or "/" in reference
    rng = random.Random(0)
    for _ in range(10):
        nodes = list(graph.nodes(data=True))
        edges = [(u, v, data) if rng.random() < 0.5 else (v, u, data) for u, v, data in graph.edges(data=True)]
        rng.shuffle(nodes)
        rng.shuffle(edges)
        reordered = nx.Graph()
        reordered.add_nodes_from(nodes)
        reordered.add_edges_from(edges)
        assert _canonical(reordered) == reference


@pytest.mark.parametrize("name", ["isotactic-PMMA", "cis-1,4-PI-chiral-end", "trans-1,4-PB", "PLLA", "silane-open-end", "cis-acetylene"])
def test_stereo_survives_the_json_file(name, tmp_path):
    """Chains written as mol graphs and read back give the same isomers, in whatever order the file lists them."""
    import json
    import random

    import networkx as nx

    path = tmp_path / "ensemble.json"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        creator = g2rins.G2rins.make(STEREO_CHAINS[name]).get_graph_creator().get_ensemble_creator()
        chains = creator.create_ensemble(2, output_format="mol_graph", json_file=str(path), seed=0)
    stored = json.loads(path.read_text())["ensemble"]["chains"]
    rng = random.Random(0)
    for chain_data, chain in zip(stored, chains, strict=True):
        isomer = _canonical(chain)
        assert "@" in isomer or "/" in isomer
        assert _canonical(nx.node_link_graph(chain_data, edges="edges")) == isomer
        # The same file content with its nodes and bonds in another order and bond ends exchanged.
        nodes = list(chain_data["nodes"])
        edges = [edge | {"source": edge["target"], "target": edge["source"]} if rng.random() < 0.5 else edge for edge in chain_data["edges"]]
        rng.shuffle(nodes)
        rng.shuffle(edges)
        assert _canonical(nx.node_link_graph(chain_data | {"nodes": nodes, "edges": edges}, edges="edges")) == isomer


@pytest.mark.parametrize("text", list(STEREO_CHAINS.values()), ids=list(STEREO_CHAINS))
def test_stereo_does_not_depend_on_node_ids(text):
    """A relabeled molecule is the same isomer: stereo references name atoms by unit_index and unit_atom, not by node id."""
    import networkx as nx

    graph = _sample(text)
    reference = _canonical(graph)
    assert "@" in reference or "/" in reference
    # Every id shifted, and ids of another type.
    assert _canonical(nx.relabel_nodes(graph, {node: node + 1000 for node in graph})) == reference
    assert _canonical(nx.relabel_nodes(graph, {node: f"atom{node}" for node in graph})) == reference
    # Two bonded atoms exchange their ids, and so do two neighbors of every chiral atom.
    exchanges = list(graph.edges)[::7]
    for node, data in graph.nodes(data=True):
        if data["chiral"]:
            exchanges.append(tuple(list(graph.neighbors(node))[:2]))
    for first, second in exchanges:
        assert _canonical(nx.relabel_nodes(graph, {first: second, second: first})) == reference
    # A methyl carbon at a chain end is deleted and the remaining atoms are renumbered.
    trimmed = graph.copy()
    trimmed.remove_node(min(node for node in graph if graph.degree(node) == 1 and graph.nodes[node]["atomic_num"] == 6))
    assert _canonical(nx.convert_node_labels_to_integers(trimmed)) == _canonical(trimmed)


def _sequences(text, output_format="smiles"):
    """The sequence groups of one sampled chain."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        creator = g2rins.G2rins.make(text).get_graph_creator().get_ensemble_creator()
        return creator.create_ensemble(1, output_format=output_format, ensemble_info=True, seed=0).sequences[0]


def _unit_with_hydrogens(unit):
    """The fragment a repeat unit is recorded as: the unit with a hydrogen at each connector, as canonical SMILES."""
    return _written(unit.replace("[<]", "[H]").replace("[>]", "[H]"))


# SMILES as PubChem gives it for beta-D-glucose, CID 64689.
BETA_D_GLUCOSE = "C([C@@H]1[C@H]([C@@H]([C@H]([C@@H](O1)O)O)O)O)O"


def test_cellulose_unit_is_beta_d_glucose():
    """One cellulose unit between its two hydroxyl ends is beta-D-glucose."""
    unit, _initiator, _terminator, start, end, _window, _shows = POLYMERS["cellulose"]
    assert _written(_repeated(unit, 1, start, end)) == _written(BETA_D_GLUCOSE)


# The cases of POLYMERS whose repeat unit keeps a stereocentre or a marked double bond in its sequence fragment.
STEREO_FRAGMENTS = ["syndiotactic-PS", "syndiotactic-PMMA", "isotactic-PMMA-two-units", "cis-1,4-PB", "trans-1,4-PB", "PLLA", "PDLA", "syndiotactic-PLA", "heterotactic-PLA", "cellulose"]


@pytest.mark.parametrize("name", STEREO_FRAGMENTS)
def test_sequence_fragments_keep_the_written_configuration(name):
    """Every repeat unit of a chain is recorded as the same fragment: the written unit with a hydrogen at each connector."""
    by_hand = _unit_with_hydrogens(POLYMERS[name][0])
    assert "@" in by_hand or "/" in by_hand
    marked = [_written(fragment) for group in _sequences(_polymer(name)) for fragment in group if "@" in fragment or "/" in fragment]
    assert len(marked) >= 12
    assert set(marked) == {by_hand}


@pytest.mark.parametrize("mark", ["\\", "/"], ids=["cis-1,4-PI", "trans-1,4-PI"])
def test_fragments_of_polyisoprene_cut_at_its_double_bond_keep_the_geometry(mark):
    """Polyisoprene from sec-butyllithium, ended by a proton, with every unit cut at C(CH3) and a mark on its connector.

    A fragment shows a hydrogen at that connector: the repeat unit is 2-pentene and the end group 2-butene, each with
    the geometry it has in the chain.
    """
    unit, end = f"[<]/C(C)=C{mark}CC[>]", f"[<]/C(C)=C{mark}C"
    text = f"{{[] {unit}; CCC(C)C[>]; {end} []}}|uniform(3400,3460)|"
    # The chain by hand has its units cut between two methylene groups, so the end group completes one more unit.
    graph = _sample(text)
    isoprene = f"[<]C/C(C)=C{mark}C[>]"
    count = _unit_count(graph, isoprene, "CCC(C)", "[H]")
    assert _canonical(graph) == _written(_repeated(isoprene, count, "CCC(C)", "[H]"))
    _start, chain = _sequences(text)
    assert len(chain) == count >= 45
    assert {_written(fragment) for fragment in chain[:-1]} == {_unit_with_hydrogens(unit)}
    assert _written(chain[-1]) == _unit_with_hydrogens(end)


@pytest.mark.parametrize("mark", ["\\", "/"], ids=["cis-1,4-PI", "trans-1,4-PI"])
def test_fragment_of_an_atom_with_two_connectors_keeps_the_geometry(mark):
    """Polyisoprene with its methyl group on a connector of its own: the mark stands on the connector of the chain.

    Each unit is listed with a mapped stub for its methyl group and an unmapped dummy for the next unit. The dummy is the
    one of the two that takes the mark.
    """
    groups = _sequences(f"{{[] [<]CC/C=C([>1]){mark}[>]; CCCC[>]; [<1]C []}}|uniform(1400,1460)|")
    units = [re.sub(r"\[\*:\d+\]", "[*:1]", fragment) for group in groups for fragment in group if "*:" in fragment and "=" in fragment]
    assert len(units) >= 15
    assert {_written(unit) for unit in units} == {_written(f"[H]CC/C=C([*:1]){mark}*")}


@pytest.mark.parametrize(("site", "mark"), [("/", "\\"), ("\\", "/")], ids=["cis-1,4-PB", "trans-1,4-PB"])
def test_mark_at_a_connector_without_a_partner_is_kept(site, mark):
    """1,4-Polybutadiene with one of its two marks at a site [>1] that nothing in the string can bond to.

    The chain is the one of POLYMERS. The unit pSMILES and the fragments show no bond at that site, so the mark is read
    from the other connector, in the opposite direction.
    """
    text = f"{{[] [<]CC/C=C({site}[>1])[>]; CCC[>]; [<]C []}}|uniform(2700,2750)|"
    graph = _sample(text)
    butadiene = f"[<]C/C=C{mark}C[>]"
    count = _unit_count(graph, butadiene, "CCCC", "[H]")
    assert count >= 45
    assert _canonical(graph) == _written(_repeated(butadiene, count, "CCCC", "[H]"))
    ensemble = g2rins.EnsembleCreator(_graph(text)).create_ensemble(1, output_format="smiles", ensemble_info=True, seed=0)
    assert _written(ensemble.units["R0"]["psmiles"]) == _written(f"[*:1]CC/C=C{mark}[*:2]")
    assert {_written(fragment) for group in ensemble.sequences[0] for fragment in group if "=" in fragment} == {_written(f"[H]CC/C=C{mark}*")}


def test_initiator_fragment_keeps_a_stereocentre_that_carries_the_stub():
    """The sec-butyl end of isotactic polystyrene keeps its configuration when a stub replaces the chain."""
    groups = _sequences("{[] [<]C[C@H](c1ccccc1)[>]; CC[C@H](C)[>]; [<][H] []}|uniform(5200,5300)|")
    assert [_written(fragment) for fragment in groups[0]] == [_written("CC[C@H](C)[*:1]")]


def test_junction_fragment_keeps_a_stereocentre_that_carries_two_stubs():
    """A polystyrene and a cis-1,4-polyisoprene arm of about 2 kg/mol coupled on methylphenylsilane: the silicon keeps its configuration, with one stub per arm."""
    text = "C[Si@](c1ccccc1)({[>] [<][C@H](c1ccccc1)C[>];; [<]}|uniform(2050,2150)|C(C)CC)({[>] [<]C/C(C)=C\\C[>];; [<]}|uniform(2000,2080)|C(C)CC)"
    groups = _sequences(text)
    # Stub [*:k] stands for the first unit of group k. The styrene arm is written first on the silicon, whichever arm grew first.
    styrene, isoprene = sorted((1, 2), key=lambda index: "c1ccccc1" not in groups[index][0])
    core = f"C[Si@](c1ccccc1)([*:{styrene}])[*:{isoprene}]"
    assert _written(core) != _written(core.replace("@", "@@"))
    assert [_written(fragment) for fragment in groups[0]] == [_written(core)]
    assert min(len(groups[styrene]), len(groups[isoprene])) >= 15


def test_fragment_graph_is_the_written_unit_when_copied_as_a_subgraph():
    """A sequence unit graph copied as the subgraph of its real atoms, as the guide's unit_smiles helper copies it, is the written unit.

    Poly(L-lactide): a subgraph copy lists a few nodes in set order, which is not their id order for some of the units.
    """
    Chem = pytest.importorskip("rdkit.Chem")
    labels = []
    for unit in _sequences(_polymer("PLLA"), output_format="mol_graph")[1]:
        real_atoms = [node for node, data in unit.nodes(data=True) if data["atomic_num"] > 0]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            labels.append(Chem.MolToSmiles(g2rins.mol_graph_to_rdkit_mol(unit.subgraph(real_atoms).copy(), kekulize=False)))
    marked = [label for label in labels if "@" in label]
    assert len(marked) >= 12
    assert set(marked) == {_unit_with_hydrogens(POLYMERS["PLLA"][0])}


# Isotactic polystyrene capped with one alpha-methylstyrene unit. The cap's outgoing site [>2] has no [<2] in
# the string, so it takes a hydrogen, and that hydrogen stands where the connector was written. The cap is written from
# its methylene, with an atom before the stereocentre, and from the stereocentre itself, with none before it.
@pytest.mark.parametrize(
    "cap",
    [
        "[<]C[C@]([>2])(C)c1ccccc1",
        "[<]C[C@](C)([>2])c1ccccc1",
        "[<]C[C@](C)(c1ccccc1)[>2]",
        "[C@]([>2])(C)(c1ccccc1)C[<]",
        "[C@](C)([>2])(c1ccccc1)C[<]",
        "[C@](C)(c1ccccc1)([>2])C[<]",
        "[C@](C)(c1ccccc1)(C[<])[>2]",
    ],
    ids=["written-second", "written-third", "written-last", "centre-first-1", "centre-first-2", "centre-first-3", "centre-first-4"],
)
def test_connector_without_a_partner_leaves_its_hydrogen_at_the_written_position(cap):
    graph = _sample(f"{{[] [<]C[C@H](c1ccccc1)[>]; [>]CCCC; {cap} []}}|uniform(480,500)|")
    # The number of styrene units is read from the sample: 4 heavy atoms in the butyl group, 9 in the cap, 8 per unit.
    count, rest = divmod(sum(1 for _node, data in graph.nodes(data=True) if data["atomic_num"] > 1) - 13, 8)
    assert rest == 0 and count >= 3
    # The chain as it leaves the cap's methylene: styrene units read from their methine, then the butyl group.
    polystyrene = "[C@@H](c1ccccc1)C" * count + "CCCC"
    by_hand = cap.replace("[>2]", "[H]")
    chain = "C(" + polystyrene + ")" + by_hand[len("[<]C") :] if by_hand.startswith("[<]C") else by_hand.replace("C[<]", "C" + polystyrene)
    opposite_cap = chain.replace("[C@]", "[C@@]")
    assert _written(chain) != _written(opposite_cap)
    assert _canonical(graph) == _written(chain)


def test_sequence_fragment_with_stubs_can_be_relabeled():
    """A stub is named by its connection index, so a fragment is the same isomer after its nodes are relabeled."""
    import networkx as nx

    Chem = pytest.importorskip("rdkit.Chem")

    def smiles(fragment):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return Chem.MolToSmiles(g2rins.mol_graph_to_rdkit_mol(fragment, kekulize=False))

    # Polystyrene grown from (1-bromoethyl)benzene: one stub on the stereocentre of the initiator fragment.
    initiator = _sequences("{[] [<]C[C@H](c1ccccc1)[>]; C[C@H](c1ccccc1)[>]; [<]Br []}|uniform(500,530)|", output_format="mol_graph")[0][0]
    assert smiles(initiator) == _written("C[C@H](c1ccccc1)[*:1]")
    assert smiles(nx.convert_node_labels_to_integers(initiator)) == smiles(initiator)
    assert smiles(nx.relabel_nodes(initiator, {node: f"atom{node}" for node in initiator})) == smiles(initiator)
    # A polystyrene and a cis-1,4-polyisoprene arm on methylphenylsilane: two stubs on the silicon.
    text = "C[Si@](c1ccccc1)({[>] [<][C@H](c1ccccc1)C[>];; [<]}|uniform(205,215)|C(C)CC)({[>] [<]C/C(C)=C\\C[>];; [<]}|uniform(200,210)|C(C)CC)"
    junction = _sequences(text, output_format="mol_graph")[0][0]
    first, second = (node for node, data in junction.nodes(data=True) if data["atomic_num"] == 0)
    assert "@" in smiles(junction)
    assert smiles(nx.convert_node_labels_to_integers(junction)) == smiles(junction)
    assert smiles(nx.relabel_nodes(junction, {first: second, second: first})) == smiles(junction)


def test_three_coordinate_centre_written_first_keeps_its_configuration():
    """An isotactic polystyrene chain starts at its chiral sec-butyl end, with hydrogen as its first neighbor."""
    graph = _sample("{[] [<]C[C@H](c1ccccc1)[>]; [C@@H](C)(CC)[>]; [<][H] []}|uniform(2600,2700)|")
    count, rest = divmod(sum(1 for _node, data in graph.nodes(data=True) if data["atomic_num"] > 1) - 4, 8)
    assert rest == 0 and count >= 12
    chain = "[C@@H](C)(CC)" + "C[C@H](c1ccccc1)" * count + "[H]"
    assert _written(chain) != _written(chain.replace("@@", "@")), "the reference must not be its own mirror image"
    assert _canonical(graph) == _written(chain)


def test_phosphorus_with_a_hydrogen_keeps_its_configuration_in_poly_tert_butylphosphinoborane():
    """[tBuPH-BH2]n: every phosphorus carries a hydrogen, a tert-butyl and two borons; the PH2 end is no stereocentre."""
    Chem = pytest.importorskip("rdkit.Chem")
    units = {"@": "[P@H+](C(C)(C)C)[BH2-]", "@@": "[P@@H+](C(C)(C)C)[BH2-]"}
    written = {}
    for mark, unit in units.items():
        graph = _sample(f"{{[] [<]{unit}[>]; [H][>]; [<][H] []}}|uniform(500,525)|")
        assert sum(1 for _node, data in graph.nodes(data=True) if data["atomic_num"] == 15) == 5
        written[mark] = _written("[PH2+](C(C)(C)C)[BH2-]" + unit * 3 + unit.replace("[BH2-]", "[BH3-]"))
        assert _canonical(graph) == written[mark]
    assert written["@"] != written["@@"], "the reference must not be its own mirror image"

    # The reported polymer is atactic: its 31P spectrum shows mm, mr, rm and rr triads. The chain here is the syndiotactic
    # arrangement of that polymer, the two hands in turn within one repeat unit, at a tenth of the reported Mn.
    alternating = {}
    for first, second in (("@", "@@"), ("@@", "@")):
        pair = units[first] + units[second]
        graph = _sample(f"{{[] [<]{pair}[>]; [H][>]; [<][H] []}}|log_normal(2780,1.6)|")
        mol = Chem.RemoveHs(g2rins.mol_graph_to_rdkit_mol(graph))
        phosphorus = [atom for atom in mol.GetAtoms() if atom.GetAtomicNum() == 15]
        centres = [atom.GetChiralTag() for atom in phosphorus if atom.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED]
        pairs, rest = divmod(len(phosphorus), 2)
        assert rest == 0 and pairs >= 6
        assert sorted(atom.GetTotalNumHs() for atom in phosphorus) == [1] * (len(phosphorus) - 1) + [2]
        assert len(centres) == len(phosphorus) - 1
        # The first phosphorus of the chain is the PH2 end, so the written chain starts at the second hand of the pair.
        chain = "[PH2+](C(C)(C)C)[BH2-]" + units[second] + pair * (pairs - 1)
        alternating[first] = _written(chain.removesuffix("[BH2-]") + "[BH3-]")
        assert Chem.MolToSmiles(mol) == alternating[first]
    assert alternating["@"] != alternating["@@"], "the reference must not be its own mirror image"


def test_phosphorus_with_a_hydrogen_and_a_lone_pair_keeps_its_configuration_at_the_chain_end():
    """NMe3-capped linear [tBuPH-BH2]n: the head phosphorus has a tert-butyl, a boron, a hydrogen and a lone pair."""
    Chem = pytest.importorskip("rdkit.Chem")
    unit = "[P@H+](C(C)(C)C)[BH2-]"
    written = {}
    for mark in ("@", "@@"):
        head = f"CC(C)(C)[P{mark}H][BH2-]"
        graph = _sample(f"{{[] [<]{unit}[>]; {head}[>]; [<][N+](C)(C)C []}}|uniform(460,475)|")
        assert sum(1 for _node, data in graph.nodes(data=True) if data["atomic_num"] == 15) == 4
        written[mark] = _written(head + unit * 3 + "[N+](C)(C)C")
        assert _canonical(graph) == written[mark]
    assert written["@"] != written["@@"], "the reference must not be its own mirror image"

    # The 31P signals resemble the triad-assigned atactic polymer. The chain here has the two hands in turn within one
    # repeat unit, at a tenth of the reported Mn. The second case is the first with every mark swapped.
    alternating = {}
    for first, second in (("@", "@@"), ("@@", "@")):
        head = f"CC(C)(C)[P{first}H][BH2-]"
        pair = "".join(f"[P{mark}H+](C(C)(C)C)[BH2-]" for mark in (first, second))
        graph = _sample(f"{{[] [<]{pair}[>]; {head}[>]; [<][N+](C)(C)C []}}|log_normal(2070,2.2)|")
        mol = Chem.RemoveHs(g2rins.mol_graph_to_rdkit_mol(graph))
        phosphorus = [atom for atom in mol.GetAtoms() if atom.GetAtomicNum() == 15]
        pairs, rest = divmod(len(phosphorus) - 1, 2)
        assert rest == 0 and pairs >= 2
        assert Chem.GetFormalCharge(mol) == 0
        assert sorted(atom.GetFormalCharge() for atom in phosphorus) == [0] + [1] * (len(phosphorus) - 1)
        assert [atom.GetTotalNumHs() for atom in phosphorus] == [1] * len(phosphorus)
        assert all(atom.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED for atom in phosphorus)
        alternating[first] = _written(head + pair * pairs + "[N+](C)(C)C")
        assert Chem.MolToSmiles(mol) == alternating[first]
        assert len(Chem.FindMolChiralCenters(mol, includeUnassigned=True, useLegacyImplementation=False)) == len(phosphorus)
    assert alternating["@"] != alternating["@@"], "the reference must not be its own mirror image"


# Phenylphosphine added to 1,4-divinylbenzene (Journal of Polymer Science Part A 1994, 32, 475: a soluble polymer with
# Mw 20,000 from a small excess of the phosphine). With the phosphine in excess both ends are P-H groups. The paper is cited for
# the structure only: the chain here has one hand at every phosphorus. The unit is written in two ways, with the outgoing
# connector before and after the phenyl group, which turns the mark round.
def _phosphine_units(mark):
    other = {"@": "@@", "@@": "@"}[mark]
    return f"[<]CCc1ccc(cc1)CC[P{mark}]([>])c1ccccc1", f"[<]CCc1ccc(cc1)CC[P{other}](c1ccccc1)[>]"


@pytest.mark.parametrize("mark", ["@", "@@"])
def test_phosphorus_with_a_lone_pair_keeps_its_configuration_at_an_open_end(mark):
    """The last phosphorus has a phenyl group, the chain, a lone pair and a hydrogen in the place of its open connector."""
    mirror = {"@": "@@", "@@": "@"}[mark]
    for unit, mirrored_unit in zip(_phosphine_units(mark), _phosphine_units(mirror), strict=True):
        graph = _sample(f"{{[] {unit}; c1ccccc1P[>]; []}}|uniform(4900,5140)|")
        count = sum(1 for _node, data in graph.nodes(data=True) if data["atomic_num"] == 15) - 1
        assert count >= 18
        by_hand = _written(_repeated(unit, count, "c1ccccc1P", "[H]"))
        assert by_hand != _written(_repeated(mirrored_unit, count, "c1ccccc1P", "[H]")), "the reference must not be its own mirror image"
        assert _canonical(graph) == by_hand


@pytest.mark.parametrize("mark", ["@", "@@"])
def test_phosphorus_with_a_lone_pair_keeps_its_configuration_in_the_fragments(mark):
    """Both ways of writing the unit are listed as one fragment: the unit with a hydrogen at each connector."""
    for unit in _phosphine_units(mark):
        _start, chain = _sequences(f"{{[] {unit}; c1ccccc1P[>]; []}}|uniform(4900,5140)|")
        assert len(chain) >= 18
        assert {_written(fragment) for fragment in chain} == {_unit_with_hydrogens(_phosphine_units(mark)[0])}


# A limit that the README names: a lone-pair centre with three single bonds and one ring-closure digit on it comes out as the
# mirror image of what RDKit reads from the same text. The first four units are expected to fail until that is corrected, and the
# marker is strict, so that it has to go with the correction. The last two are read as written and have to stay so: the centre has a
# double bond, or two ring digits. All six units are made up, not known polymers: no polymer in this file has such an atom.
RING_DIGIT_LIMIT = pytest.mark.xfail(raises=AssertionError, strict=True, reason="README: a ring digit on a lone-pair centre with three single bonds gives the mirror image")
RING_LONE_PAIR_UNITS = [
    pytest.param("[<]CC(C[P{mark}]1CCCC1C)[>]", id="phospholane", marks=RING_DIGIT_LIMIT),
    pytest.param("[<]C[P{mark}]1CCCC1C[>]", id="phospholane-in-the-backbone", marks=RING_DIGIT_LIMIT),
    pytest.param("[<]CC(C[N{mark}]1CC1C)[>]", id="aziridine", marks=RING_DIGIT_LIMIT),
    pytest.param("[<]CC(C[S{mark}+]1CCCC1C)[>]", id="thiolanium", marks=RING_DIGIT_LIMIT),
    pytest.param("[<]CC(CC1CCC[S{mark}]1=O)[>]", id="ring-sulfoxide"),
    pytest.param("[<]CC(C1CCC2CCC[P{mark}]12)[>]", id="two-ring-digits"),
]


def _ring_polymer(unit):
    """A chain of 9 to 15 units between two methyl groups, and the record of its repeat unit."""
    pytest.importorskip("rdkit.Chem")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        creator = g2rins.G2rins.make(f"{{[] {unit}; C[>]; [<]C []}}|uniform(1450,1550)|").get_graph_creator().get_ensemble_creator()
        result = creator.create_ensemble(1, output_format="smiles", ensemble_info=True, seed=0)
    return result.chains[0], result.units["R0"]


def _is_the_written_isomer(smiles, by_hand, mirror):
    """Whether a molecule is the written isomer and not its mirror image. A third molecule fails the test, also where a failure is expected."""
    found, by_hand, mirror = (_written(text) for text in (smiles, by_hand, mirror))
    if by_hand == mirror or found not in (by_hand, mirror):
        pytest.fail(f"neither the written isomer nor its mirror image: {found}")
    return found == by_hand


@pytest.mark.parametrize("mark", ["@", "@@"])
@pytest.mark.parametrize("unit", RING_LONE_PAIR_UNITS)
def test_ring_atom_with_a_lone_pair_keeps_its_configuration_in_the_chain(unit, mark):
    """The chain is the one RDKit reads from the unit text repeated between the two methyl groups."""
    written, mirrored = unit.format(mark=mark), unit.format(mark={"@": "@@", "@@": "@"}[mark])
    chain, record = _ring_polymer(written)
    assert _is_the_written_isomer(chain, *(_repeated(text, record["count"], "C", "C") for text in (written, mirrored)))


@pytest.mark.parametrize("mark", ["@", "@@"])
@pytest.mark.parametrize("unit", RING_LONE_PAIR_UNITS)
def test_ring_atom_with_a_lone_pair_keeps_its_configuration_in_the_unit_psmiles(unit, mark):
    """The unit pSMILES is the one RDKit reads from the unit text with a mapped star at each connector."""
    written, mirrored = unit.format(mark=mark), unit.format(mark={"@": "@@", "@@": "@"}[mark])
    _chain, record = _ring_polymer(written)
    assert _is_the_written_isomer(record["psmiles"], *(text.replace("[<]", "[*:1]").replace("[>]", "[*:2]") for text in (written, mirrored)))


def test_mark_on_a_carbon_with_two_neighbors_and_two_hydrogens_is_refused():
    """A typo, not a polymer: polypropylene written without its methyl leaves a CH2 with a mark."""
    unit = "[<]C[C@H][>]"
    with pytest.raises(lark.exceptions.VisitError) as caught:
        g2rins.G2rins.make(f"{{[] {unit}; [H][>]; [<][H] []}}|uniform(400,440)|")
    error = caught.value.orig_exc
    assert isinstance(error, InconsistentChiralityClass)
    assert error.atom_text == "[C@H]"
    assert error.unit_text == unit and unit in str(error)


def test_explicit_hydrogen_added_to_a_stereocentre_keeps_the_isomer():
    """A caller may write the hydrogen of a stereocentre as an atom: it takes the position the neighbor list keeps for it."""
    graph = _sample(_polymer("isotactic-PP"))
    explicit = graph.copy()
    new = max(graph.nodes) + 1
    for node, data in graph.nodes(data=True):
        if data["chiral"]:
            explicit.add_node(new, atomic_num=1, aromatic=False, charge=0, num_explicit_h=-1, chiral=0, isotope=0, is_connector_placeholder=False)
            explicit.add_edge(node, new, bond_type=1, aromatic=False, cis_trans_mark=0)
            new += 1
    assert explicit.number_of_nodes() >= graph.number_of_nodes() + 12
    assert _canonical(explicit) == _canonical(graph)


def test_template_whose_chiral_atom_has_two_neighbors_at_one_position_is_refused():
    """Without a written position of its own for every neighbor, the order around a chiral atom cannot be read.

    Two graphs get there: one made without positions, and one whose stereocentre has a connector without a partner
    with the position taken off the bond to its placeholder. Both are refused when the creator is built.
    """
    without_positions = _graph(_polymer("isotactic-PP"))
    for _u, _v, data in without_positions.edges(data=True):
        data["chiral_neighbor_rank"] = [0, 0]
    with pytest.raises(IncompatibleGenerativeGraphSchema, match="same written position"):
        g2rins.EnsembleCreator(without_positions)
    # Polystyrene capped with alpha-methylstyrene: the stereocentre carries the chain and a site [>2] without a partner.
    older = _graph("{[] [<]C[C@H](c1ccccc1)[>]; [>]CCCC; C[C@]([<])([>2])c1ccccc1 []}|uniform(470,500)|")
    g2rins.EnsembleCreator(older)
    without_partner = [
        node
        for node, data in older.nodes(data=True)
        if data["is_connector_placeholder"] and all(d["static"] for _u, _v, d in [*older.out_edges(node, data=True), *older.in_edges(node, data=True)])
    ]
    assert len(without_partner) == 1
    for _u, _v, data in [*older.out_edges(without_partner[0], data=True), *older.in_edges(without_partner[0], data=True)]:
        data["chiral_neighbor_rank"] = [0, 0]
    with pytest.raises(IncompatibleGenerativeGraphSchema, match="same written position"):
        g2rins.EnsembleCreator(older)


def test_template_with_two_junction_positions_for_one_connector_is_refused():
    """A placeholder of a chiral atom carries no position on its junction bonds, whatever the values."""
    template = _graph(PMPS.format(mark="@"))
    for placeholder in (node for node, data in template.nodes(data=True) if data["is_connector_placeholder"]):
        # (edge data, index of the placeholder's own position in the rank pair) of its junction bonds
        junctions = [(data, 0) for _u, _v, data in template.out_edges(placeholder, data=True) if not data["static"]]
        junctions += [(data, 1) for _u, _v, data in template.in_edges(placeholder, data=True) if not data["static"]]
        if len(junctions) >= 2:
            break
    assert len(junctions) >= 2
    for position, (data, own) in zip((7, 9), junctions, strict=False):
        ranks = list(data["chiral_neighbor_rank"])
        ranks[own] = position
        data["chiral_neighbor_rank"] = ranks
    with pytest.raises(IncompatibleGenerativeGraphSchema, match="written positions"):
        g2rins.EnsembleCreator(template)


def _without_unpaired_ranks(template):
    """A copy of a generative graph whose chiral atoms lack chiral_unpaired_ranks, as a graph written before that attribute existed."""
    stripped = template.copy()
    for _node, data in stripped.nodes(data=True):
        data.pop("chiral_unpaired_ranks", None)
    return stripped


# Isotactic polypropylene, poly(methylphenylsilane) (the silicon carries both connectors) and polystyrene from
# a butyl initiator capped with alpha-methylstyrene, whose stereocentre is written first and has its site [>2] without a
# partner written last. Without the attribute the last one cannot be told from a cap written [C@H](C)(c1ccccc1)C[<].
@pytest.mark.parametrize(
    "text",
    [_polymer("isotactic-PP"), PMPS.format(mark="@"), "{[] [<]C[C@H](c1ccccc1)[>]; [>]CCCC; [C@](C)(c1ccccc1)(C[<])[>2] []}|uniform(470,500)|"],
    ids=["isotactic-PP", "poly(methylphenylsilane)", "open-site-written-last"],
)
def test_template_whose_chiral_atoms_lack_chiral_unpaired_ranks_is_refused(text):
    """A graph written before the positions of connectors without a partner were stored has to be rebuilt from its string."""
    template = _graph(text)
    g2rins.EnsembleCreator(template)
    with pytest.raises(IncompatibleGenerativeGraphSchema, match="chiral_unpaired_ranks.*rebuild it from the original G2RINS string"):
        g2rins.EnsembleCreator(_without_unpaired_ranks(template))


def test_every_chiral_atom_of_a_template_carries_chiral_unpaired_ranks():
    """The list is empty without such a connector, and no other atom carries it."""

    def lists(text):
        return [data.get("chiral_unpaired_ranks") for _node, data in _graph(text).nodes(data=True) if data["chiral"]]

    assert lists(_polymer("isotactic-PP")) == [[]]
    assert lists(PMPS.format(mark="@")) == [[]]
    assert lists("{[] [<]C[C@H](c1ccccc1)[>]; [>]CCCC; [C@](C)([>2])(c1ccccc1)C[<] []}|uniform(470,500)|") == [[], [2]]
    assert lists("{[] [<]C[C@H](c1ccccc1)[>]; [>]CCCC; [C@](C)(c1ccccc1)(C[<])[>2] []}|uniform(470,500)|") == [[], [4]]
    template = _graph(_polymer("isotactic-PP"))
    assert all("chiral_unpaired_ranks" not in data for _node, data in template.nodes(data=True) if not data["chiral"])


def test_template_without_chiral_atoms_needs_no_chiral_unpaired_ranks():
    """Regular dienes encode their stereo entirely on bonds."""
    for text in (_polymer("cis-1,4-PI"), _polymer("trans-1,4-PB")):
        template = _graph(text)
        assert all("chiral_unpaired_ranks" not in data for _node, data in template.nodes(data=True))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            graph = g2rins.EnsembleCreator(template).sample_mol_graph(rng=np.random.default_rng(0))
        assert graph.number_of_nodes() > 20


# Poly(methylphenylsilane), whose silicon carries both connectors, and polystyrene capped with alpha-methylstyrene,
# whose stereocentre carries the chain and a site [>2] without a partner.
@pytest.mark.parametrize(
    "text",
    [PMPS.format(mark="@"), "{[] [<]C[C@H](c1ccccc1)[>]; [>]CCCC; C[C@]([<])([>2])c1ccccc1 []}|uniform(470,500)|"],
    ids=["both-connectors-have-partners", "one-connector-has-no-partner"],
)
def test_junction_bond_with_the_position_of_a_chiral_atoms_connector_is_refused(text):
    """The position of a split-atom connector stands on the bond between the atom and its placeholder, never on a junction bond."""
    template = _graph(text)
    for placeholder in (node for node, data in template.nodes(data=True) if data["is_connector_placeholder"]):
        atom, position = next((v, data["chiral_neighbor_rank"][1]) for _u, v, data in template.out_edges(placeholder, data=True) if data["static"])
        # (edge data, index of the placeholder's own position in the rank pair) of its junction bonds
        junctions = [(data, 0) for _u, _v, data in template.out_edges(placeholder, data=True) if not data["static"]]
        junctions += [(data, 1) for _u, _v, data in template.in_edges(placeholder, data=True) if not data["static"]]
        if template.nodes[atom]["chiral"] and junctions:
            break
    assert template.nodes[atom]["chiral"] and junctions and position != 0
    assert all(data["chiral_neighbor_rank"][own] == 0 for data, own in junctions)
    g2rins.EnsembleCreator(template)
    data, own = junctions[0]
    ranks = list(data["chiral_neighbor_rank"])
    ranks[own] = position
    data["chiral_neighbor_rank"] = ranks
    with pytest.raises(IncompatibleGenerativeGraphSchema, match="written positions"):
        g2rins.EnsembleCreator(template)


def test_template_whose_chirality_class_does_not_fit_its_neighbors_is_refused():
    """Unsupported geometry on an otherwise valid isotactic polypropylene template."""
    template = _graph(_polymer("isotactic-PP"))
    centre = next(node for node, data in template.nodes(data=True) if data["chiral"])
    assert template.nodes[centre]["chiral"] == 1
    template.nodes[centre]["chiral"] = 3
    with pytest.raises(IncompatibleGenerativeGraphSchema, match="tetrahedral chirality"):
        g2rins.EnsembleCreator(template)


@pytest.mark.parametrize("mark", ["@AL1", "@SP1", "@TB1", "@OH1"])
def test_non_tetrahedral_marks_are_refused_in_polymer_generation(mark):
    unit = f"[<]C[C{mark}H](C)[>]"
    with pytest.raises(lark.exceptions.VisitError) as caught:
        _graph(_chain([unit], 400))
    assert isinstance(caught.value.orig_exc, InconsistentChiralityClass)


@pytest.mark.parametrize("mark", ["@SP1", "@SP2", "@SP3"])
def test_square_planar_mark_can_be_removed_to_generate_unspecified_geometry(mark):
    text = f"Cl[Pt{mark}](Cl)(N)N"
    with pytest.raises(InconsistentChiralityClass) as caught:
        _graph(text)
    assert caught.value.unit_text == text
    # Four neighbors are written: the message names the unsupported class, not the degree.
    assert "supports tetrahedral" in str(caught.value) and "written degree" not in str(caught.value)
    Chem = pytest.importorskip("rdkit.Chem")
    unmarked = text.replace(mark, "")
    assert _canonical(_sample(unmarked)) == Chem.MolToSmiles(Chem.MolFromSmiles(unmarked))


def test_leading_lone_pair_reports_atom_and_unit():
    text = "[S@](C)(=O)CC"
    with pytest.raises(UnsupportedChiralLonePairPosition) as caught:
        _graph(text)
    assert caught.value.atom_text == "[S@]"
    assert caught.value.unit_text == text
    Chem = pytest.importorskip("rdkit.Chem")
    assert _canonical(_sample("C[S@](=O)CC")) == Chem.MolToSmiles(Chem.MolFromSmiles(text))


def test_too_few_ligands_in_a_caller_built_template():
    graph = _graph("CCC")
    centre = next(node for node in graph if len(set(graph.neighbors(node))) == 2)
    graph.nodes[centre].update(chiral=1, chiral_unpaired_ranks=[])
    with pytest.raises(IncompatibleGenerativeGraphSchema, match="two when it binds one hydrogen and holds a lone pair"):
        g2rins.EnsembleCreator(graph)


def test_explicit_hydrogen_on_a_fragment_stereocentre_keeps_the_isomer():
    """In a fragment the neighbor list can name an atom that is not there; a hydrogen written as an atom takes that position.

    Polystyrene capped with alpha-methylstyrene whose stereocentre carries a site without a partner: in the cap's
    fragment the placeholder of that site is removed and the list still names it.
    """
    Chem = pytest.importorskip("rdkit.Chem")
    groups = _sequences("{[] [<]C[C@H](c1ccccc1)[>]; [>]CCCC; C[C@]([<])([>2])c1ccccc1 []}|uniform(470,500)|", output_format="mol_graph")
    fragment = groups[-1][-1]
    centre = next(node for node, data in fragment.nodes(data=True) if data.get("chiral"))
    present = {(data.get("unit_index"), data.get("unit_atom")) for _node, data in fragment.nodes(data=True)}
    assert any(isinstance(entry, tuple) and entry[0] != "connection" and entry not in present for entry in fragment.nodes[centre]["chiral_neighbors"])

    def smiles(graph):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return Chem.MolToSmiles(Chem.RemoveHs(g2rins.mol_graph_to_rdkit_mol(graph, kekulize=False), sanitize=False))

    explicit = fragment.copy()
    explicit.add_node("H", atomic_num=1, aromatic=False, charge=0, num_explicit_h=-1, chiral=0, isotope=0, is_connector_placeholder=False)
    explicit.add_edge(centre, "H", bond_type=1, aromatic=False, cis_trans_mark=0)
    assert "@" in smiles(fragment)
    assert smiles(explicit) == smiles(fragment)


def test_template_keys_with_the_same_string_form_keep_their_atoms_apart():
    """A template may use the integer 1 and the string "1" as keys of two atoms: an atom is named from its node, not from the string form of the key."""
    import networkx as nx

    template = _graph(_polymer("isotactic-PP"))
    centre = next(node for node, data in template.nodes(data=True) if data["chiral"])
    first, second = sorted({v for _u, v, data in template.out_edges(centre, data=True) if data["static"]}, key=str)
    renamed = nx.relabel_nodes(template, {first: 1, second: "1"})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        expected = _canonical(g2rins.EnsembleCreator(template).sample_mol_graph(rng=np.random.default_rng(0)))
        graph = g2rins.EnsembleCreator(renamed).sample_mol_graph(rng=np.random.default_rng(0))
    assert "@" in expected
    assert _canonical(graph) == expected


def test_multigraph_with_one_edge_per_bond_converts_like_the_graph():
    """The converter reads bonds through edges(), so the networkx class of the graph does not matter."""
    import networkx as nx

    Chem = pytest.importorskip("rdkit.Chem")
    graph = _sample(_polymer("isotactic-PP"))
    expected = Chem.MolToSmiles(g2rins.mol_graph_to_rdkit_mol(graph))
    assert "@" in expected
    assert Chem.MolToSmiles(g2rins.mol_graph_to_rdkit_mol(nx.MultiGraph(graph))) == expected


def test_stereoregular_repeat_with_two_alternative_partners_at_one_site():
    # The methine of isotactic polypropylene connects to the propyl
    # initiator through <1 or the previous repeat through <.
    text = "{[] [<,<1][C@H](C)C[>]; CCC[>1]; [<][H] []}|uniform(650,670)|"
    graph = _sample(text)
    count = sum(bool(data["chiral"]) for _, data in graph.nodes(data=True))
    assert count > 10
    assert _canonical(graph) == _written("CCC" + "[C@H](C)C" * count + "[H]")
    with pytest.raises(UnsupportedChiralConnectorPosition):
        _graph(text.replace("[<,<1]", "[<]|[<1]"))


def test_template_with_two_placeholders_of_a_chiral_atom_at_one_position_is_refused():
    """A generative graph made by hand that puts both connector placeholders of a stereocentre at one written position.

    Poly(methylphenylsilane): each placeholder is a bonding site of its own, and the silicon takes one neighbor at
    each position, so the ensemble creator refuses the graph.
    """
    template = _graph(PMPS.format(mark="@"))
    silicon = next(node for node, data in template.nodes(data=True) if data["chiral"])
    placeholders = [v for _u, v in template.out_edges(silicon) if template.nodes[v]["is_connector_placeholder"]]
    assert len(placeholders) == 2
    for placeholder in placeholders:
        for data in [*template.get_edge_data(silicon, placeholder).values(), *template.get_edge_data(placeholder, silicon).values()]:
            data["chiral_neighbor_rank"] = [0, 0]
    with pytest.raises(IncompatibleGenerativeGraphSchema, match="same written position"):
        g2rins.EnsembleCreator(template)


@pytest.mark.parametrize(
    "text",
    [PMPS.format(mark="@"), "{[] [<]C[C@H](c1ccccc1)[>]; C[C@H](c1ccccc1)[>]; [<]Br []}|uniform(500,530)|"],
    ids=["poly(methylphenylsilane)", "polystyrene-from-(1-bromoethyl)benzene"],
)
def test_sequence_fragments_carry_no_stereo_bookkeeping(text):
    """The sampler's slot table and the partner a placeholder reached stay in the sampler: a returned fragment names its neighbors and nothing else."""
    fragments = [fragment for group in _sequences(text, output_format="mol_graph") for fragment in group]
    # A stub has no chirality code; the atoms of the unit do.
    assert any(data.get("chiral") for fragment in fragments for _node, data in fragment.nodes(data=True))
    for fragment in fragments:
        for _node, data in fragment.nodes(data=True):
            assert "chiral_slot" not in data and "realized_partner" not in data


def test_marked_bond_between_two_atoms_of_one_name_is_refused():
    """Two copies of one trans-polyacetylene chain coupled at their hydrogen ends by a caller who kept the unit_index values of both.

    The two ends of the new bond carry the same name, so its mark cannot say which of them it is read from. The
    conversion refuses the bond; it does not read the mark from whichever end the graph lists second.
    """
    import networkx as nx

    chain = _sample(STEREO_CHAINS["trans-acetylene"])
    (hydrogen,) = [node for node, data in chain.nodes(data=True) if data["atomic_num"] == 1]
    (end,) = chain.neighbors(hydrogen)
    shift = max(chain.nodes) + 1
    pair = nx.union(chain, nx.relabel_nodes(chain, {node: node + shift for node in chain}))
    pair.remove_nodes_from([hydrogen, hydrogen + shift])
    # The two chains side by side are read without complaint: names only have to differ around one atom or bond.
    assert "/" in _canonical(pair)
    name = (chain.nodes[end]["unit_index"], chain.nodes[end]["unit_atom"])
    pair.add_edge(end, end + shift, bond_type=1, aromatic=False, cis_trans_mark=1, cis_trans_from=name)
    with pytest.raises(ValueError, match="both named"):
        g2rins.mol_graph_to_rdkit_mol(pair)


def test_chiral_atom_without_a_neighbor_order_is_left_unspecified():
    """Isotactic polypropylene whose stereocentres lost their neighbor lists, as in a graph a caller rebuilt without them.

    With no list on the atom and no written position on its bonds, a configuration could only follow the order in
    which the graph lists its bonds. The centres are left unspecified and counted in a warning.
    """
    graph = _sample(_polymer("isotactic-PP"))
    centres = sum(1 for _node, data in graph.nodes(data=True) if data["chiral"])
    assert centres >= 12
    for _node, data in graph.nodes(data=True):
        data.pop("chiral_neighbors", None)
    with pytest.warns(ChiralNeighborOrderMissing) as record:
        smiles = _canonical(graph)
    assert [warning.message.token for warning in record if isinstance(warning.message, ChiralNeighborOrderMissing)] == [centres]
    assert all(isinstance(warning.message, ChiralityNotApplied) for warning in record if isinstance(warning.message, ChiralNeighborOrderMissing))
    assert "@" not in smiles


def _without_stereo_names(graph):
    """A sampled graph in the older layout: no names, a rank pair and a mark read in the direction edges() lists a bond."""
    import networkx as nx

    names = {node: (data["unit_index"], data["unit_atom"]) for node, data in graph.nodes(data=True)}
    old = nx.Graph()
    old.add_nodes_from((node, {key: value for key, value in data.items() if key not in ("unit_index", "unit_atom", "chiral_neighbors")}) for node, data in graph.nodes(data=True))
    for u, v, data in graph.edges(data=True):
        ranks = [graph.nodes[a]["chiral_neighbors"].index(names[b]) if graph.nodes[a].get("chiral_neighbors") else 0 for a, b in ((u, v), (v, u))]
        mark = data.get("cis_trans_mark", 0)
        if mark and data["cis_trans_from"] != names[u]:
            mark = 3 - mark
        kept = {key: value for key, value in data.items() if key not in ("cis_trans_from", "cis_trans_mark")}
        old.add_edge(u, v, **kept, cis_trans_mark=mark, chiral_neighbor_rank=ranks)
    return old


@pytest.mark.parametrize("name", ["isotactic-PMMA", "cis-1,4-PB"])
def test_polymer_in_the_older_layout_is_read_without_its_stereo(name):
    """Isotactic PMMA and cis-1,4-polybutadiene with ranks and marks but no names: no configuration, no geometry, two warnings."""
    Chem = pytest.importorskip("rdkit.Chem")
    graph = _sample(_polymer(name))
    centres = sum(1 for _node, data in graph.nodes(data=True) if data["chiral"])
    marks = sum(1 for _u, _v, data in graph.edges(data=True) if data["cis_trans_mark"])
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        mol = g2rins.mol_graph_to_rdkit_mol(_without_stereo_names(graph))
    counted = {type(w.message): w.message.token for w in record if isinstance(w.message, (ChiralNeighborOrderMissing, CisTransReferenceMissing))}
    assert counted == ({ChiralNeighborOrderMissing: centres} if centres else {}) | ({CisTransReferenceMissing: marks} if marks else {})
    assert all(atom.GetChiralTag() == Chem.ChiralType.CHI_UNSPECIFIED for atom in mol.GetAtoms())
    assert set(_double_bonds(Chem.RemoveHs(mol))) <= {"none"}
