# (C) 2025 Gervasio Zaldivar, Yuan Tian
# SPDX-License-Identifier: GPL-3.0-only

import threading
import warnings

from .chem_resource import chirality_code_classes
from .exception import (
    ChiralityNotApplied,
    ChiralNeighborOrderMissing,
    CisTransReferenceMissing,
)

# Map zero means "unmapped" in RDKit; sequence connection indices start at zero.
_ATOM_MAP_OFFSET = 1

# RDKit's SMILES writer recurses per atom in C++; the default stack overflows
# (hard 0xC00000FD on Windows) near 3k atoms. Empirically a 2000-atom linear
# chain is safe on the default stack and 4000 crashes, so gate with margin.
_BIG_STACK_ATOM_THRESHOLD = 2000
_BIG_STACK_SIZE = 0x0FFFF000  # just under CPython's 256 MiB Windows cap

# threading.stack_size is process-global: serialize set/start/restore.
_STACK_SIZE_LOCK = threading.Lock()


def _run_with_big_stack(fn, *args):
    """Run fn(*args) on a daemon thread with a ~256 MiB stack.

    A KeyboardInterrupt in the caller abandons the thread; a long RDKit call
    also holds the GIL, so the interrupt lands only once that call returns.
    """
    result, error = [], []

    def runner():
        try:
            result.append(fn(*args))
        except BaseException as exc:
            error.append(exc)

    try:
        with _STACK_SIZE_LOCK:
            old_size = threading.stack_size(_BIG_STACK_SIZE)
            try:
                thread = threading.Thread(target=runner, daemon=True)
                thread.start()  # stack size is read at start(), not at Thread()
            finally:
                threading.stack_size(old_size)
    except (ValueError, RuntimeError):
        warnings.warn(
            "Could not start a big-stack thread; running RDKit conversion inline. " "Molecules over ~3000 atoms may crash the process (stack overflow).",
            RuntimeWarning,
            stacklevel=3,
        )
        thread = None
    if thread is None:
        return fn(*args)  # outside the except handler: clean tracebacks
    while thread.is_alive():
        thread.join(timeout=0.5)  # interruptible between calls, not during one
    if error:
        raise error[0]
    if not result:
        raise RuntimeError("big-stack conversion thread finished without a result")
    return result[0]


def _apply_chirality(mol, mol_idx, code, ranks, Chem):
    """Set the chiral tag of atom ``mol_idx`` from its chirality code and the written ranks of its bonds in bond order.

    Returns the chirality class when it cannot be applied to the RDKit molecule, else None.
    """
    klass, order = chirality_code_classes[code]
    if klass != "TH":
        return klass
    atom = mol.GetAtomWithIdx(mol_idx)
    # RDKit reads the tag in bond order. Account for the permutation from
    # writing order, including an implicit ligand that RDKit places last.
    swaps = sum(a > b for i, a in enumerate(ranks) for b in ranks[i + 1 :])
    if len(ranks) == 3:
        swaps += next(position for position in range(4) if position not in ranks) % 2 == 0
    clockwise = (order == 2) != bool(swaps % 2)
    atom.SetChiralTag(Chem.ChiralType.CHI_TETRAHEDRAL_CW if clockwise else Chem.ChiralType.CHI_TETRAHEDRAL_CCW)
    return None


def mol_graph_to_rdkit_mol(mol_graph, kekulize=True):
    r"""
    RDKit molecule of a mol graph.

    Stereo is read by identity, so it depends neither on the order in which the
    graph lists its nodes or the two ends of a bond, nor on the node ids:

    - **unit_index**, **unit_atom** (node): the number of the unit an atom was
      placed with and its position in that unit. The pair is the name of the
      atom. A sequence stub or a star has no unit and is named
      ``("connection", n)`` by its **connection** index. Any other node is
      named by its id.
    - **chiral** (node): chirality code, 0 for none.
    - **chiral_neighbors** (node, chiral atoms): the neighbors in writing order,
      each a name, None for a position no bond took (it holds a hydrogen), or
      "implicit" for the bracket H or lone pair. The code refers to this order.
      A hydrogen node that the list does not name takes one of the positions
      that hold a hydrogen.
    - **cis_trans_mark** (edge): 0 none, 1 "/", 2 "\", read from the atom named
      by **cis_trans_from**.

    The names travel with the nodes, so a graph may be relabeled. The neighbors
    of one chiral atom, and the two ends of a marked bond, need different names:
    give two molecules different ``unit_index`` values before bonding them to
    each other. Equal names there raise ValueError.

    Stereo is read from these references only. A chiral atom without
    **chiral_neighbors** is left unspecified (ChiralNeighborOrderMissing), and a
    mark on a bond without **cis_trans_from** is not set
    (CisTransReferenceMissing): bond ranks and the order in which ``edges()``
    yields a bond follow the order of the graph's nodes, so they are not read.
    """
    try:
        from rdkit import Chem
    except ImportError as exc:
        raise RuntimeError("RDKit is  an optional dependency, but to generate RDKit molecules it is required. Please install RDKit for example with `pip install rdkit`.") from exc

    def convert_bond_type(bond_attr):
        if bond_attr["aromatic"]:
            return Chem.BondType.AROMATIC
        if bond_attr["bond_type"] == 1:
            return Chem.BondType.SINGLE
        if bond_attr["bond_type"] == 2:
            return Chem.BondType.DOUBLE
        if bond_attr["bond_type"] == 3:
            return Chem.BondType.TRIPLE
        if bond_attr["bond_type"] == 4:
            return Chem.BondType.QUADRUPLE

    bond_dirs = {1: Chem.BondDir.ENDUPRIGHT, 2: Chem.BondDir.ENDDOWNRIGHT}

    mol = Chem.RWMol()
    graph_idx_to_mol_idx = {}
    neighbor_ranks = {}  # mol atom index -> written rank of each of its bonds, in the order the bonds were added
    for graph_idx, data in mol_graph.nodes(data=True):
        atom = Chem.Atom(data["atomic_num"])
        atom.SetIsAromatic(data["aromatic"])
        atom.SetFormalCharge(data["charge"])
        if int(data.get("isotope") or 0) > 0:
            atom.SetIsotope(int(data["isotope"]))
        # Preserve the written H count of aromatic bracket atoms that specify one
        # (e.g. [nH]); a negative value (or a caller-supplied None) leaves RDKit to
        # infer implicit H by valence. This is a public API taking a caller-built
        # graph, so tolerate a missing/None attribute rather than raising.
        # Never on dummy atoms (atomic_num 0): a caller-supplied H count must not
        # render as a phantom hydrogen on a [*:n] connection stub.
        num_explicit_h = data.get("num_explicit_h", -1)
        if num_explicit_h is not None and num_explicit_h >= 0 and data["atomic_num"] > 0:
            atom.SetNumExplicitHs(int(num_explicit_h))
            atom.SetNoImplicit(True)
        if "connection" in data:
            atom.SetAtomMapNum(data["connection"] + _ATOM_MAP_OFFSET)

        graph_idx_to_mol_idx[graph_idx] = mol.AddAtom(atom)

    # A stereo reference names an atom by (unit_index, unit_atom), and a sequence stub or a star by its connection
    # index. These attributes travel with the node, so the graph can be relabeled. Any other node (an older graph) is
    # named by its node id. A name read back from a JSON file is a list; it is compared as a tuple.
    def frozen(value):
        return tuple(frozen(item) for item in value) if isinstance(value, (list, tuple)) else value

    def stereo_name(node, data):
        if data.get("unit_index") is not None and data.get("unit_atom") is not None:
            return (data["unit_index"], data["unit_atom"])
        if data.get("connection") is not None:
            return ("connection", data["connection"])
        return node

    names = {node: stereo_name(node, data) for node, data in mol_graph.nodes(data=True)}
    neighbor_names = {node: [frozen(name) for name in data["chiral_neighbors"]] for node, data in mol_graph.nodes(data=True) if data.get("chiral_neighbors") is not None}
    taken = set()
    # Chiral atoms without a neighbor list, and marked bonds without the atom their mark is read from: not read.
    without_order = set()
    without_reference = set()
    # The positions of a chiral atom that hold a hydrogen in this graph: an empty one, the implicit marker, and one
    # that names no atom bonded to it here (in a sequence fragment the list can name an atom of another unit or a
    # placeholder that was removed). A hydrogen node the list does not name (a caller wrote the hydrogen as an atom)
    # takes one of them.
    bonded_names = {node: set() for node in neighbor_names}
    for u, v, attr in mol_graph.edges(data=True):
        if attr["bond_type"] != 0:
            for node, other in ((u, v), (v, u)):
                if node in bonded_names:
                    bonded_names[node].add(names[other])
    hydrogen_positions = {node: [index for index, name in enumerate(listed) if name is None or name == "implicit" or name not in bonded_names[node]] for node, listed in neighbor_names.items()}
    for node, listed in neighbor_names.items():
        bonded = [other for other in mol_graph.neighbors(node) if any(attr["bond_type"] != 0 for attr in _bond_attributes(mol_graph, node, other))]
        if "implicit" in {names[other] for other in bonded}:
            raise ValueError(f"Atom {node!r} is bonded to an atom named 'implicit', the marker of a virtual ligand. Give that atom another name.")
        unnamed = [other for other in bonded if names[other] not in listed and mol_graph.nodes[other]["atomic_num"] == 1]
        # Unnamed hydrogen atoms take hydrogen positions in bond order; that order decides only when they differ.
        if len(hydrogen_positions[node]) > 1 and any(int(mol_graph.nodes[other].get("isotope") or 0) for other in unnamed):
            raise ValueError(f"Ambiguous hydrogen positions at atom {node!r}: name each isotopic hydrogen in chiral_neighbors.")
    double_bond_atoms = {node for u, v, attr in mol_graph.edges(data=True) if attr["bond_type"] == 2 and not attr["aromatic"] for node in (u, v)}
    marked_hydrogen_bonds = []

    for u, v, attr in mol_graph.edges(data=True):
        # bond_type 0 = association edge (e.g, ion pair): no covalent bond, the
        # counterion renders as a separate "." fragment.
        if attr["bond_type"] == 0:
            continue
        # A mark is read from the atom it names. A mark without that name is not set: read in the order edges() yields
        # the bond, it would follow the order of the graph's nodes.
        named = frozen(attr.get("cis_trans_from"))
        if named is not None and attr.get("cis_trans_mark", 0):
            if named != names[u] and named != names[v]:
                raise ValueError(f"The cis/trans mark of bond {u!r}-{v!r} is read from {named!r}, which is not an end of that bond.")
            if names[u] == names[v]:
                raise ValueError(f"The two ends of bond {u!r}-{v!r} are both named {named!r}; its cis/trans mark cannot tell which of them it is read from.")
        begin, end = (v, u) if named is not None and named == names[v] else (u, v)
        mark = attr.get("cis_trans_mark", 0)
        if mark and named is None:
            without_reference.add((u, v))
            mark = 0
        # RDKit reads a mark from the begin atom of its bond. The bond begins at its double-bond atom, with the mark
        # turned round when that is the other end: for some bond orders RemoveHs returns the other isomer when a
        # hydrogen is the begin atom of its marked bond.
        if mark and begin not in double_bond_atoms and end in double_bond_atoms:
            begin, end, mark = end, begin, 3 - mark
        num_bonds = mol.AddBond(graph_idx_to_mol_idx[begin], graph_idx_to_mol_idx[end], convert_bond_type(attr))
        mol.GetBondWithIdx(num_bonds - 1).SetBondDir(bond_dirs.get(mark, Chem.BondDir.NONE))
        if mark and begin in double_bond_atoms and mol_graph.nodes[end]["atomic_num"] == 1 and not mol_graph.nodes[end].get("isotope"):
            marked_hydrogen_bonds.append(num_bonds - 1)
        for node, other in ((u, v), (v, u)):
            neighbors = neighbor_names.get(node)
            if neighbors is None:
                # No neighbor list: nothing to read, see below.
                continue
            if names[other] not in neighbors and mol_graph.nodes[other]["atomic_num"] == 1 and hydrogen_positions[node]:
                rank = hydrogen_positions[node].pop(0)
            else:
                if names[other] not in neighbors:
                    raise ValueError(f"Atom {node!r} is bonded to {other!r} (named {names[other]!r}), which is not among its chiral_neighbors {neighbors!r}.")
                if (node, names[other]) in taken:
                    raise ValueError(f"Atom {node!r} is bonded to two atoms named {names[other]!r}; its chiral_neighbors cannot tell them apart.")
                taken.add((node, names[other]))
                rank = neighbors.index(names[other])
            neighbor_ranks.setdefault(graph_idx_to_mol_idx[node], []).append(rank)

    not_applied = set()
    for graph_idx, data in mol_graph.nodes(data=True):
        code = int(data.get("chiral") or 0)
        # Without a neighbor list a tag would follow the order in which the graph lists its nodes: none is set.
        if code and graph_idx not in neighbor_names:
            without_order.add(graph_idx)
        elif code:
            mol_idx = graph_idx_to_mol_idx[graph_idx]
            ranks = neighbor_ranks.get(mol_idx, [])
            listed = neighbor_names[graph_idx]
            if len(ranks) == 2 and len(listed) == 4 and "implicit" in listed:
                # A lone pair beside an empty position: RDKit reads the hydrogen there after the two bonds, the lone pair last.
                lone_pair = listed.index("implicit")
                ranks = [*ranks, *(position for position in range(4) if position not in ranks and position != lone_pair), lone_pair]
            klass = _apply_chirality(mol, mol_idx, code, ranks, Chem)
            if klass is not None:
                not_applied.add(klass)
    for klass in sorted(not_applied):
        warnings.warn(ChiralityNotApplied(klass), stacklevel=2)
    if without_order:
        warnings.warn(ChiralNeighborOrderMissing(len(without_order)), stacklevel=2)
    if without_reference:
        warnings.warn(CisTransReferenceMissing(len(without_reference)), stacklevel=2)
    if kekulize:
        Chem.SanitizeMol(mol)
        mol.UpdatePropertyCache()
    else:
        # Fragment mode (per-unit bookkeeping): a unit is a static-connected piece,
        # so an aromatic ring atom that bears an inter-unit (non-static) bond has a
        # dangling valence here and cannot be kekulized in isolation, even though
        # the assembled molecule kekulizes fine. Skip only kekulization; the
        # dangling (under-valent) bond does not trip the valence check.
        Chem.SanitizeMol(mol, sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_KEKULIZE)
        mol.UpdatePropertyCache(strict=False)
    # After valence perception, an ordinary H cap and an implicit H on the
    # same alkene carbon are equivalent. Remove only the direction on the
    # cap bond; a neighboring conjugated double bond can still need its mark.
    for bond_idx in marked_hydrogen_bonds:
        bond = mol.GetBondWithIdx(bond_idx)
        if bond.GetBeginAtom().GetTotalNumHs():
            bond.SetBondDir(Chem.BondDir.NONE)
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    return mol


def rdkit_mol_to_smiles(mol):
    """Chem.MolToSmiles guarded against stack overflow on very large molecules."""
    from rdkit import Chem

    if mol.GetNumAtoms() < _BIG_STACK_ATOM_THRESHOLD:
        return Chem.MolToSmiles(mol)
    return _run_with_big_stack(Chem.MolToSmiles, mol)


def mol_graph_to_smiles(mol_graph, kekulize=True):
    """Convert a mol graph to a canonical SMILES string; safe for very large graphs."""
    return rdkit_mol_to_smiles(mol_graph_to_rdkit_mol(mol_graph, kekulize=kekulize))


def _bond_attributes(graph, u, v):
    """Attribute dicts of the edges between u and v, for a Graph or a MultiGraph."""
    data = graph.get_edge_data(u, v)
    return list(data.values()) if graph.is_multigraph() else [data]
