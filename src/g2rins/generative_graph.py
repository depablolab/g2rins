# (C) 2025 Gervasio Zaldivar, Yuan Tian
# SPDX-License-Identifier: GPL-3.0-only

import json
import math
import uuid
import warnings
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass, field
from enum import IntEnum

import networkx as nx
import numpy as np
from scipy.stats import rankdata

try:
    from typing import Self
except ImportError:
    from typing_extensions import Self

from .chem_resource import (
    atom_color_mapping,
    atom_name_mapping,
    atom_name_num,
    smi_bond_mapping,
)
from .exception import (
    DoubleBondSymbolDefinition,
    ForeignControlledTermination,
    G2RINSWarning,
    IncompatibleBondTypeBondConnector,
    IncompatibleGenerativeGraphSchema,
    InheritedTermination,
    MismatchedBondConnectorLists,
    MissingTermination,
    ShadowedTerminationDeclaration,
    TooManyStochasticObjects,
    UnsupportedBondDescriptor,
)
from .util import _determine_darkness_from_hex

_PROPAGATION_NAME = "propagation_weight"
_TERMINATION_NAME = "termination_weight"
_TRANSITION_NAME = "transition_weight"
_STATIC_NAME = "static"
_EDGE_STOCHASTIC_ID_NAME = "stochastic_id"
_AROMATIC_NAME = "aromatic"
_BOND_TYPE_NAME = "bond_type"
_ATOM_CHIRAL_TOKEN_NAME = "atom_chiral_token"
_BOND_SYMBOL_RAW_NAME = "bond_symbol_raw"
_DOUBLE_BOND_STEREO_DEFINED_NAME = "double_bond_stereo_defined"
_CONNECTOR_PLACEHOLDER_NAME = "is_connector_placeholder"
_TRANSITION_ROLE_NAME = "transition_role"
_CHIRAL_NAME = "chiral"
_ISOTOPE_NAME = "isotope"
_CIS_TRANS_MARK_NAME = "cis_trans_mark"
_CHIRAL_NEIGHBOR_RANK_NAME = "chiral_neighbor_rank"
_CIS_TRANS_FLIP_NAME = "cis_trans_flip"
_NON_STATIC_ATTR = (_PROPAGATION_NAME, _TERMINATION_NAME, _TRANSITION_NAME)
_STOCHASTIC_TREE_DEPTH = 10


class TransitionRole(IntEnum):
    """Role of a transition edge, carried by ``transition_role`` on every generative-graph edge.

    NONE marks an edge that is not a transition. A STOCHASTIC transition is mediated by a bond
    connector of the managing stochastic object and competes as a weighted option at that
    level. A FORCED_ENTRY enters a nested stochastic object from its parent with no parent
    bond connector on the path. A FORCED_EXIT leaves one or more nested stochastic objects
    through their terminal bond connectors without crossing a bond connector of the nearest
    common ancestor of source and target or of any object above it, so no level that stays
    open has a decision to make; it is stamped with that common ancestor and fires when the
    outermost object it leaves finalizes. A GLOBAL transition crosses stochastic families
    (stochastic id -1) and fires after every instance has terminated. The integer encoding is
    stable across versions.
    """

    NONE = 0
    STOCHASTIC = 1
    FORCED_ENTRY = 2
    FORCED_EXIT = 3
    GLOBAL = 4


def _bond_order(bond_type):
    return smi_bond_mapping.get(str(bond_type), 1)


def _reverse_edge_data(edge_data):
    """Edge attributes as seen from the opposite endpoint: a "/" read one way is a "\\" read the other, and the neighbor ranks swap."""
    reversed_data = dict(edge_data)
    if edge_data.get(_CIS_TRANS_MARK_NAME):
        reversed_data[_CIS_TRANS_MARK_NAME] = 3 - edge_data[_CIS_TRANS_MARK_NAME]
    if _CHIRAL_NEIGHBOR_RANK_NAME in edge_data:
        reversed_data[_CHIRAL_NEIGHBOR_RANK_NAME] = edge_data[_CHIRAL_NEIGHBOR_RANK_NAME][::-1]
    return reversed_data


def is_static_edge(edge_data):
    if _STATIC_NAME in edge_data:
        return edge_data[_STATIC_NAME]
    weight = 0
    for attr in _NON_STATIC_ATTR:
        if attr in edge_data:
            weight += edge_data[attr]
    return not weight > 0


def _mark_defined_double_bond_stereochemistry(generative_graph):
    """Mark double bonds whose written directional context fully defines E/Z."""
    def directional_token_sets(atom_idx, partner_idx):
        tokens_by_bond = {}

        def add_token(other_idx, edge_data):
            if other_idx == partner_idx or edge_data.get(_BOND_TYPE_NAME, 1) != 1:
                return
            token = edge_data.get(_BOND_SYMBOL_RAW_NAME)
            if token in {"/", "\\"}:
                tokens_by_bond.setdefault(frozenset((atom_idx, other_idx)), set()).add(token)

        for _u_idx, v_idx, _key, edge_data in generative_graph.out_edges(
            atom_idx, keys=True, data=True
        ):
            add_token(v_idx, edge_data)
        for u_idx, _v_idx, _key, edge_data in generative_graph.in_edges(
            atom_idx, keys=True, data=True
        ):
            add_token(u_idx, edge_data)
        return tokens_by_bond

    for u_idx, v_idx, edge_data in generative_graph.edges(data=True):
        if edge_data.get(_BOND_TYPE_NAME, 1) != 2:
            continue
        left_tokens = list(directional_token_sets(u_idx, v_idx).values())
        right_tokens = list(directional_token_sets(v_idx, u_idx).values())
        is_defined = (
            len(left_tokens) == 1
            and len(right_tokens) == 1
            and all(len(tokens) == 1 for tokens in left_tokens + right_tokens)
        )
        if is_defined:
            edge_data[_DOUBLE_BOND_STEREO_DEFINED_NAME] = True


_DERIVED_NODE_FIELDS = ("unit_id", "bond_id")


def _stochastic_ancestors(stochastic_obj):
    """Yield the enclosing stochastic objects of ``stochastic_obj``, nearest first."""
    ancestor = stochastic_obj.stochastic_parent
    while ancestor is not None:
        yield ancestor
        ancestor = ancestor.stochastic_parent


def _transition_role_value(edge, data):
    """Validated integer ``transition_role`` of one edge; raises IncompatibleGenerativeGraphSchema."""
    if _TRANSITION_ROLE_NAME not in data:
        raise IncompatibleGenerativeGraphSchema(
            _TRANSITION_ROLE_NAME,
            "edges",
            node_id=edge,
            detail=(
                "A graph saved before this field existed cannot be migrated, because a forced exit and a stochastic exit look the same in the graph; "
                "rebuild it from the G2RINS string stored in its graph attribute 'g2rins_string'."
            ),
        )
    value = data[_TRANSITION_ROLE_NAME]
    valid = isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)) and int(value) in {int(role) for role in TransitionRole}
    if not valid:
        raise IncompatibleGenerativeGraphSchema(
            _TRANSITION_ROLE_NAME,
            "edges",
            node_id=edge,
            reason="invalid",
            detail=f"Expected an integer in {[int(role) for role in TransitionRole]}; received {value!r}.",
        )
    return int(value)


def _check_transition_role(edge, data):
    """Validate ``transition_role`` against the edge's transition weight and stochastic id.

    NONE is the role of every edge without a transition weight and of no edge with one;
    GLOBAL is the role of exactly the transitions stamped -1. Sampling decides by the role, so
    a graph that contradicts itself here is refused instead of silently mis-firing.
    """
    role = _transition_role_value(edge, data)
    is_transition = data.get(_TRANSITION_NAME, 0) > 0
    if (role == TransitionRole.NONE) != (not is_transition):
        raise IncompatibleGenerativeGraphSchema(
            _TRANSITION_ROLE_NAME,
            "edges",
            node_id=edge,
            reason="invalid",
            detail=f"Role {role} on an edge with transition weight {data.get(_TRANSITION_NAME, 0)!r}; NONE (0) is the role of exactly the edges without a transition weight.",
        )
    if is_transition and (role == TransitionRole.GLOBAL) != (data.get(_EDGE_STOCHASTIC_ID_NAME) == -1):
        raise IncompatibleGenerativeGraphSchema(
            _TRANSITION_ROLE_NAME,
            "edges",
            node_id=edge,
            reason="invalid",
            detail=f"Role {role} with stochastic id {data.get(_EDGE_STOCHASTIC_ID_NAME)!r}; GLOBAL (4) is the role of exactly the transitions stamped -1.",
        )
    return role


def _atomic_number(node, data):
    """Validate a generation node's integer identity and normalize its type."""
    if "atomic_num" not in data:
        raise IncompatibleGenerativeGraphSchema("atomic_num", "nodes", node_id=node)
    atomic_num = data["atomic_num"]
    if not isinstance(atomic_num, (int, np.integer)) or isinstance(atomic_num, (bool, np.bool_)):
        raise IncompatibleGenerativeGraphSchema(
            "atomic_num",
            "nodes",
            node_id=node,
            reason="invalid",
            detail=f"Expected an integer; received {atomic_num!r}.",
        )
    return int(atomic_num)


def _connector_placeholder_flag(node, data):
    """Validate node identity and return a Python bool without mutating data."""
    if "atomic_num" not in data:
        raise IncompatibleGenerativeGraphSchema("atomic_num", "nodes", node_id=node)
    if data["atomic_num"] == 0 and _CONNECTOR_PLACEHOLDER_NAME not in data:
        raise IncompatibleGenerativeGraphSchema(_CONNECTOR_PLACEHOLDER_NAME, "zero-number nodes", node_id=node)
    placeholder = data.get(_CONNECTOR_PLACEHOLDER_NAME, False)
    if not isinstance(placeholder, (bool, np.bool_)):
        raise IncompatibleGenerativeGraphSchema(
            _CONNECTOR_PLACEHOLDER_NAME,
            "nodes",
            node_id=node,
            reason="invalid",
            detail=f"Expected a Python or NumPy boolean; received {placeholder!r}.",
        )
    if placeholder and data["atomic_num"] != 0:
        raise IncompatibleGenerativeGraphSchema(
            _CONNECTOR_PLACEHOLDER_NAME,
            "nodes",
            node_id=node,
            reason="invalid",
            detail="True is only valid when atomic_num is zero.",
        )
    return bool(placeholder)


def _is_connector_placeholder(data):
    """True for an internal split-atom connector placeholder.

    The flag is the single placeholder predicate. Zero-number nodes without it
    are user wildcards in template graphs and mapped connection stubs or stars
    in rendered unit graphs, which carry an explicit ``connection`` instead.
    """
    return bool(data.get(_CONNECTOR_PLACEHOLDER_NAME, False))


def _static_neighbors(graph, node):
    """Distinct static neighbors of ``node``, ignoring edge direction and self-loops."""
    neighbors = {v for _u, v, data in graph.edges(node, data=True) if v != node and is_static_edge(data)}
    if graph.is_directed():
        neighbors.update(u for u, _v, data in graph.in_edges(node, data=True) if u != node and is_static_edge(data))
    return neighbors


def _normalize_connector_placeholder_flags(nodes):
    """Validate and normalize flags in detached node dictionaries."""
    for node, data in nodes:
        placeholder = _connector_placeholder_flag(node, data)
        if _CONNECTOR_PLACEHOLDER_NAME in data:
            data[_CONNECTOR_PLACEHOLDER_NAME] = placeholder


def mark_legacy_connector_placeholders(generative_graph):
    """Copy a legacy graph, treating its unmarked zero-number nodes as placeholders.

    Calling this helper explicitly asserts that every unmarked zero-number node
    that could be a placeholder is one, never a user wildcard. Prefer rebuilding
    from source when available. For datasets without source, the caller must know
    how zero-number nodes were encoded; topology alone cannot recover their intent.

    A placeholder always has exactly one static neighbor, its split atom. An
    unmarked zero-number node with any other static degree (a terminal ``[<]*``,
    a backbone ``C*C``) is provably a user wildcard and is marked False so that
    EnsembleCreator reports it as UnsupportedWildcardGeneration instead of
    silently dropping it. A pendant wildcard such as ``CC(*)O`` has static
    degree one and remains indistinguishable from a partnerless placeholder.

    A G2RINSWarning reports these assumptions when any nodes are marked. Existing
    flags are validated and preserved, including False on known user wildcards.
    The input graph and its nested attributes are unchanged. This helper only
    migrates placeholder identity; it does not repair other schema attributes.
    """
    graph = deepcopy(generative_graph)
    marked = 0
    wildcards = 0
    for node, data in graph.nodes(data=True):
        if data.get("atomic_num") == 0 and _CONNECTOR_PLACEHOLDER_NAME not in data:
            if len(_static_neighbors(graph, node)) == 1:
                data[_CONNECTOR_PLACEHOLDER_NAME] = True
                marked += 1
            else:
                data[_CONNECTOR_PLACEHOLDER_NAME] = False
                wildcards += 1
    _normalize_connector_placeholder_flags(graph.nodes(data=True))
    if marked or wildcards:
        sentences = []
        if marked:
            sentences.append(f"Assuming {marked} unmarked zero-number nodes are internal connector placeholders.")
        if wildcards:
            sentences.append(f"Marked {wildcards} unmarked zero-number nodes with a static degree other than one as user wildcards.")
        if marked:
            # Only meaningful where something was assumed to be a placeholder.
            sentences.append("Legacy pendant user wildcards cannot be distinguished; use this migration only when their absence is known.")
        warnings.warn(" ".join(sentences), G2RINSWarning, stacklevel=2)
    return graph


@dataclass(frozen=True)
class UnitLabels:
    """Derived unit/bond annotations of a generative graph (see :func:`derive_unit_labels`)."""

    unit_id: dict
    bond_id: dict
    unit_nodes: dict = field(default_factory=dict)


def _validate_json_numpy_dtype(dtype, path):
    """Reject date/time fields before NumPy discards their type information."""
    if dtype.kind in "Mm":
        raise TypeError(f"Unsupported JSON value at {path}: {dtype.name}")
    if dtype.subdtype is not None:
        _validate_json_numpy_dtype(dtype.subdtype[0], path)
    elif dtype.names is not None:
        for name in dtype.names:
            _validate_json_numpy_dtype(dtype.fields[name][0], f"{path}[{name!r}]")


def _json_safe(value, path="$"):
    """Recursively convert NumPy data to Python JSON types.

    NumPy integers, real floats, booleans and strings have native JSON
    equivalents; arrays and structured scalars become nested lists. Types with
    no JSON equivalent (including complex numbers, bytes and datetimes) raise
    TypeError identifying their location instead of silently becoming strings.
    Non-finite floats and keys that collide when encoded raise ValueError.
    """
    if isinstance(value, (np.generic, np.ndarray)):
        # item()/tolist() can turn timestamps into integers or None, including
        # fields nested inside structured records and subarrays.
        _validate_json_numpy_dtype(value.dtype, path)
    if isinstance(value, np.floating):
        # longdouble.item() can return another NumPy scalar on platforms with
        # extended precision, so convert explicitly to Python's JSON float.
        return _json_safe(float(value), path)
    if isinstance(value, np.generic):
        native_value = value.item()
        if isinstance(native_value, np.generic):
            raise TypeError(f"Unsupported JSON value at {path}: {type(value).__name__}")
        return _json_safe(native_value, path)
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist(), path)
    if isinstance(value, dict):
        result = {}
        encoded_keys = set()
        for key, item in value.items():
            native_key = _json_safe(key, path)
            if native_key is not None and not isinstance(native_key, (str, int, float, bool)):
                raise TypeError(f"Unsupported JSON key at {path}: {type(native_key).__name__}")
            encoded_key = native_key if isinstance(native_key, str) else json.dumps(native_key, allow_nan=False)
            if encoded_key in encoded_keys:
                raise ValueError(f"Duplicate JSON key at {path}: {encoded_key!r}")
            encoded_keys.add(encoded_key)
            result[native_key] = _json_safe(item, f"{path}[{native_key!r}]")
        return result
    if isinstance(value, (list, tuple)):
        return [_json_safe(item, f"{path}[{index}]") for index, item in enumerate(value)]
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"Non-finite JSON value at {path}: {value!r}")
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"Unsupported JSON value at {path}: {type(value).__name__}")


def _verified_unit_texts(generative_graph, labels):
    """Return source texts whose saved unit membership still matches the labels.

    ``unit_node_ids`` records the node membership each text was composed
    against, so changed node membership yields no text rather than a mislabeled
    one. This does not detect atom or bond edits that preserve node membership.

    Absence of that key means the graph was written before it existed, not that
    nothing matches: rather than discard its texts, fall back to the weaker
    guard used then, accepting them only if every saved unit id is still a
    derived unit id, which catches a renamed or removed unit but not a
    membership change within one. A key that is present but empty or malformed
    is evidence of a current graph asserting no membership, so it verifies
    nothing and no text is returned.
    """
    texts = generative_graph.graph.get("unit_g2rins", {})
    if not isinstance(texts, dict):
        return {}
    if "unit_node_ids" not in generative_graph.graph:
        derived = set(labels.unit_id.values())
        if not set(texts).issubset(derived):
            return {}
        return {unit_id: text for unit_id, text in texts.items() if isinstance(text, str)}
    saved_units = generative_graph.graph["unit_node_ids"]
    if not isinstance(saved_units, dict):
        return {}
    verified = {}
    for unit_id, nodes in labels.unit_nodes.items():
        saved_nodes = saved_units.get(unit_id)
        text = texts.get(unit_id)
        if not isinstance(text, str) or not isinstance(saved_nodes, (list, tuple)):
            continue
        try:
            matches = set(saved_nodes) == set(nodes)
        except TypeError:
            # Optional provenance from an external graph may be malformed.
            continue
        if matches:
            verified[unit_id] = text
    return verified


def derive_unit_labels(generative_graph, node_sort_key=None):
    """
    Derive a ``unit_id`` for every node and a ``bond_id`` for every connection
    atom of a generative graph (see :meth:`GraphCreator.get_generative_graph`).

    The labels are annotations computed on demand, never stored on the graph.
    The derivation reads only properties every generative graph carries — the static
    edge flag, the non-static weights, ``init_weight`` and the node order — so
    it works on parsed and generated graphs alike.

    A *unit* is a maximal group of nodes connected through static bonds; units
    are joined to one another only by non-static (propagation / transition /
    termination) bonds. Each unit is classified by its role in the generation
    and labelled accordingly:

    - Initiators   ``I{n}``: positive init_weight (entry points of the
      generation); they only have outgoing non-static edges.
    - Repeat units ``R{n}``: init_weight == -1, with a propagation path back
      to the unit: a walk that leaves the unit through one connection atom
      and returns through another, using propagation bonds as the only
      connections between units.
    - Linkers      ``L{n}``: init_weight == -1, with an outgoing non-static
      edge but no propagation path back to the unit; they join blocks without
      being stochastically repeated.
    - Terminators  ``T{n}``: init_weight == -1, reached by incoming non-static
      edges but with no outgoing non-static edge.

    The path test considers only the bonds a generation traversal can form
    (the rule that hides unused bonds in
    :meth:`GraphCreator.get_dot_string`); a graph with no initiator keeps
    every bond.

    Initiators and terminators are numbered by their first atom in node order.
    Repeat units and linkers are numbered by *generation*: a breadth-first
    traversal of the unit-level graph along non-static edges starting from the
    initiators, so units adjacent to an initiator get the lowest numbers, the
    next shell the following ones, and so on (ties broken by node order);
    units not reachable from any initiator fall to the end.

    A *connection atom* is a node with at least one incident non-static edge.
    Its ``bond_id`` labels the atom's open-bond position within its unit;
    connection atoms are numbered 1, 2, ... per unit in node order, matching
    the ``[*:n]`` star map numbers of the unit's P-SMILES.

    ``node_sort_key`` orders the nodes for the numbering. The default is node
    insertion order — parse order on parsed graphs, emission order on
    generated ones — which is reproducible while node ids (UUIDs) are not.

    Returns a :class:`UnitLabels` with ``unit_id`` (node -> e.g. ``"R0"``),
    ``bond_id`` (connection node -> int) and ``unit_nodes`` (unit id -> the
    unit's nodes as a tuple in derivation order, the partition behind both).
    """
    if node_sort_key is None:
        _node_order = {node: index for index, node in enumerate(generative_graph.nodes())}

        def node_sort_key(graph_node):
            return _node_order[graph_node]

    static_unit_graph = nx.Graph()
    static_unit_graph.add_nodes_from(generative_graph.nodes())
    for u, v, d in generative_graph.edges(data=True):
        if is_static_edge(d):
            static_unit_graph.add_edge(u, v)

    # `units[i]` is the sorted node list of unit i; `node_to_unit` maps every
    # node to its unit index. The unit order is deterministic (by node order).
    units = sorted(
        (sorted(component, key=node_sort_key) for component in nx.connected_components(static_unit_graph)),
        key=lambda component: node_sort_key(component[0]),
    )
    node_to_unit = {n: i for i, unit_nodes in enumerate(units) for n in unit_nodes}

    # Propagation bonds the generation can form, as unordered connection-atom
    # pairs (mirrored directions collapse; without initiators nothing prunes).
    used_edges = GraphCreator._used_nonstatic_edges(generative_graph, node_to_unit)
    propagation_bonds = {frozenset((u, v)) for u, v, k, d in generative_graph.edges(keys=True, data=True) if d.get(_PROPAGATION_NAME, 0) > 0 and (used_edges is None or (u, v, k) in used_edges)}

    # Walk states per connection atom: "bonded" = arrived through a bond,
    # "crossed" = arrived through the unit interior. A propagation path back
    # to a unit exists iff one of its bonded->crossed crossings lies on a
    # cycle of bond steps alternating with distinct-atom unit crossings.
    walk_graph = nx.DiGraph()
    unit_ports = defaultdict(set)
    for bond in propagation_bonds:
        pair = tuple(bond)
        walk_graph.add_edge((pair[0], "crossed"), (pair[-1], "bonded"))
        walk_graph.add_edge((pair[-1], "crossed"), (pair[0], "bonded"))
        for port in bond:
            unit_ports[node_to_unit[port]].add(port)
    for ports in unit_ports.values():
        for entry in ports:
            for exit_port in ports:
                if entry != exit_port:
                    walk_graph.add_edge((entry, "bonded"), (exit_port, "crossed"))

    state_component = {}
    for component_index, component in enumerate(nx.strongly_connected_components(walk_graph)):
        for state in component:
            state_component[state] = component_index

    repeated_units = {
        unit_index
        for unit_index, ports in unit_ports.items()
        for entry in ports
        for exit_port in ports
        if entry != exit_port and state_component[(entry, "bonded")] == state_component[(exit_port, "crossed")]
    }

    # Classify every unit by its role in the generation.
    unit_role = []
    for unit_index, unit_nodes in enumerate(units):
        is_initiator = any(generative_graph.nodes[n]["init_weight"] > 0 for n in unit_nodes)
        has_outgoing_non_static = any(not is_static_edge(d) for n in unit_nodes for _u, _v, d in generative_graph.out_edges(n, data=True))
        if is_initiator:
            unit_role.append("I")
        elif not has_outgoing_non_static:
            unit_role.append("T")
        elif unit_index in repeated_units:
            unit_role.append("R")
        else:
            unit_role.append("L")

    # Directed unit-level graph over non-static edges: an edge u_unit -> v_unit
    # for every non-static bond between two different units. The BFS distance
    # from the initiator units along this graph is the unit's "generation".
    unit_digraph = nx.DiGraph()
    unit_digraph.add_nodes_from(range(len(units)))
    for u, v, d in generative_graph.edges(data=True):
        if not is_static_edge(d):
            source_unit, target_unit = node_to_unit[u], node_to_unit[v]
            if source_unit != target_unit:
                unit_digraph.add_edge(source_unit, target_unit)

    # Multi-source breadth-first search: every initiator unit starts at
    # generation 0 and each shell of successors gets the next number.
    initiator_units = [i for i, role in enumerate(unit_role) if role == "I"]
    generation = {}
    if initiator_units:
        for depth, layer in enumerate(nx.bfs_layers(unit_digraph, initiator_units)):
            for unit_index in layer:
                generation[unit_index] = depth

    def _generation_then_atom(repeat_idx):
        return generation.get(repeat_idx, float("inf")), node_sort_key(units[repeat_idx][0])

    ordered_by_role = {
        "I": sorted((i for i, r in enumerate(unit_role) if r == "I"), key=lambda i: node_sort_key(units[i][0])),
        "R": sorted((i for i, r in enumerate(unit_role) if r == "R"), key=_generation_then_atom),
        "L": sorted((i for i, r in enumerate(unit_role) if r == "L"), key=_generation_then_atom),
        "T": sorted((i for i, r in enumerate(unit_role) if r == "T"), key=lambda i: node_sort_key(units[i][0])),
    }

    unit_id_by_index = {}
    for prefix, unit_indexes in ordered_by_role.items():
        for counter, unit_index in enumerate(unit_indexes):
            unit_id_by_index[unit_index] = f"{prefix}{counter}"

    unit_id = {}
    nodes_by_unit = {}
    for unit_index, unit_nodes in enumerate(units):
        nodes_by_unit[unit_id_by_index[unit_index]] = tuple(unit_nodes)
        for n in unit_nodes:
            unit_id[n] = unit_id_by_index[unit_index]

    connection_nodes = {n for u, v, d in generative_graph.edges(data=True) if not is_static_edge(d) for n in (u, v)}
    bond_id = {}
    for unit_nodes in units:
        counter = 1
        for n in unit_nodes:
            if n in connection_nodes:
                bond_id[n] = counter
                counter += 1

    return UnitLabels(unit_id=unit_id, bond_id=bond_id, unit_nodes=nodes_by_unit)


@dataclass
class _TerminationResolution:
    """What :func:`_resolve_termination_levels` decided for one open site."""

    node: object
    rank: int
    declared_level: int
    firing_level: int
    terminators: tuple
    shadowed: tuple


def _declaration_rank(stochastic_id_tree, level):
    """How far out the stochastic object that declared a terminator sits: 0
    when the site's own object declares it, one more per step outward.
    Levels outside the site's ancestry rank last."""
    for rank, ancestor in enumerate(stochastic_id_tree):
        if ancestor != -2 and ancestor == level:
            return rank
    return len(stochastic_id_tree)


def _resolve_termination_levels(generative_graph):
    """Decide which declared terminator caps each open site, and which
    stochastic object fires it.

    Precedence: the declaration nearest the site wins, so a terminator
    declared in the site's own stochastic object is wired over one reached
    outward through the terminal bond connector path. The farther edges are
    removed rather than left to compete in the terminate draw, because a
    generative graph should carry no edge that can never fire.

    Firing level: a site is capped when the object owning its bond descriptor
    finishes, which need not be the object that declared the terminator. A
    site whose descriptor belongs to an enclosing object keeps growing after
    its own object terminated, so a terminator declared beside it would never
    fire. The surviving edges are re-stamped to the owning object, which both
    the terminate pass and the average-cap estimate read, so the same cap is
    priced and delivered. Runs before weight normalization so the survivors
    renormalize among themselves.
    """
    resolutions = []
    for node in generative_graph.nodes():
        stochastic_id_tree = generative_graph.nodes[node]["stochastic_id_tree"]
        terminations = []
        growth_levels = set()
        for _source, target, key, data in generative_graph.out_edges(node, keys=True, data=True):
            level = data[_EDGE_STOCHASTIC_ID_NAME]
            if data[_TRANSITION_NAME] > 0 or data[_PROPAGATION_NAME] > 0:
                growth_levels.add(level)
            elif data[_TERMINATION_NAME] > 0:
                terminations.append((_declaration_rank(stochastic_id_tree, level), level, target, key))
        if not terminations:
            continue

        kept_rank = min(rank for rank, _level, _target, _key in terminations)
        kept = [entry for entry in terminations if entry[0] == kept_rank]
        shadowed = [entry for entry in terminations if entry[0] != kept_rank]
        for _rank, _level, target, key in shadowed:
            generative_graph.remove_edge(node, target, key)

        declared_level = kept[0][1]
        firing_level = declared_level
        # Only a real stochastic object can fire a cap: an instance is always
        # registered under a declared object, never under the global level.
        owning_levels = [level for level in growth_levels if level >= 0]
        if owning_levels and kept_rank < len(stochastic_id_tree):
            firing_level = max(owning_levels, key=lambda level: _declaration_rank(stochastic_id_tree, level))
            for _rank, _level, target, key in kept:
                generative_graph.edges[node, target, key][_EDGE_STOCHASTIC_ID_NAME] = firing_level

        resolutions.append(
            _TerminationResolution(
                node=node,
                rank=kept_rank,
                declared_level=declared_level,
                firing_level=firing_level,
                terminators=tuple(target for _rank, _level, target, _key in kept),
                shadowed=tuple(target for _rank, _level, target, _key in shadowed),
            )
        )
    return resolutions


def _warn_termination_levels(generative_graph, unit_id_map, unit_g2rins, resolutions):
    """Report each resolution once per open site: a shadowed declaration, a
    cap inherited from an enclosing object, a local cap that only an enclosing
    object can fire, and a site that can hand growth to another object with no
    terminator reaching it at all."""
    reported = set()

    def describe(node):
        label = unit_id_map.get(node, "?")
        return label, unit_g2rins.get(label, "")

    def terminator_texts(nodes):
        return sorted({describe(node)[1] for node in nodes})

    def emit(key, warning):
        if key not in reported:
            reported.add(key)
            warnings.warn(warning, stacklevel=1)

    for resolution in resolutions:
        label, text = describe(resolution.node)
        terminators = terminator_texts(resolution.terminators)
        depth = len(generative_graph.nodes[resolution.node]["stochastic_id_tree"])
        if resolution.shadowed:
            shadowed = terminator_texts(resolution.shadowed)
            emit(
                ("shadowed", label, tuple(terminators), tuple(shadowed)),
                ShadowedTerminationDeclaration(label, text, terminators, shadowed),
            )
        if 0 < resolution.rank < depth:
            emit(
                ("inherited", label, tuple(terminators)),
                InheritedTermination(label, text, terminators, resolution.declared_level),
            )
        elif resolution.rank == 0 and resolution.firing_level != resolution.declared_level:
            emit(
                ("foreign", label, tuple(terminators)),
                ForeignControlledTermination(label, text, terminators, resolution.declared_level, resolution.firing_level),
            )

    capped = {resolution.node for resolution in resolutions}
    for node in generative_graph.nodes():
        if node in capped:
            continue
        label = unit_id_map.get(node, "")
        # Only a repeat-unit or linker site whose growth continues at an
        # ENCLOSING stochastic object's discretion can be left open without a
        # cap (the edge's level is an ancestor of the site): that object may
        # stop before growing through it. Everything else is consumed where
        # it stands — propagation feeds the growth or mirrors it, initiator
        # sites are the origin of the growth (their capping is a separate
        # design question), a transition INTO a nested object written in the
        # unit's own text is realized with the unit, a transition into a
        # terminator unit is a written endcap, and -1 marks cross-family
        # arms, whose consumption is decided elsewhere.
        if not label.startswith(("R", "L")):
            continue
        stochastic_id_tree = generative_graph.nodes[node]["stochastic_id_tree"]
        if any(
            data[_TRANSITION_NAME] > 0 and data[_EDGE_STOCHASTIC_ID_NAME] >= 0 and data[_EDGE_STOCHASTIC_ID_NAME] in stochastic_id_tree and not unit_id_map.get(target, "").startswith("T")
            for _source, target, data in generative_graph.out_edges(node, data=True)
        ):
            emit(("missing", label), MissingTermination(label, unit_g2rins.get(label, "")))


def generative_graph_json_data(generative_graph):
    """
    JSON-serializable dict for a generative graph: a self-describing ``format`` block
    plus the node-link ``graph`` (:func:`networkx.node_link_data`) with the
    derived annotations of :func:`derive_unit_labels` injected into each node
    dict (``unit_id`` on every node, ``bond_id`` on connection atoms).

    Load the graph back with
    ``networkx.node_link_graph(data["graph"], edges="edges")``; strip the
    ``derived_node_fields`` before ML training.

    ``is_connector_placeholder`` is a structural node attribute and must be
    retained: True identifies an internal split-atom placeholder, while False
    identifies a user-written atom, including a wildcard. Wildcards can be
    exported but cause UnsupportedWildcardGeneration when an EnsembleCreator
    is built. Format version 2 requires explicit identity on every zero-number
    node; ambiguous older graphs must be rebuilt from their original G2RINS
    strings or explicitly migrated before export or generation. Graphs without zero-number nodes may
    omit the attribute. Python and NumPy boolean flags are accepted and exported
    as JSON booleans without changing the input graph. The returned payload is
    detached, including nested node, edge, and graph-level attributes. NumPy
    scalars with JSON equivalents and arrays are normalized throughout those
    attributes. Unsupported values such as complex numbers raise TypeError with
    their location. Non-finite floats and keys that collide when JSON encodes
    them raise ValueError. Negative descriptor IDs remain supported for raw
    graph export; their unavailable NaN charges become null. Atom-number type
    validation remains the ensemble creator's responsibility. To migrate
    a source-less legacy dataset with known placeholder semantics, explicitly use
    :func:`mark_legacy_connector_placeholders`.

    Direct Gamma MWD graphs retain their v4 schema and 16-wide distribution
    arrays in node-link metadata. Inconsistent widths/replicas, unknown
    versions and retired NB artifacts are rejected before export. No recipe
    context or chemistry-specific distribution binding is required.

    Inactive split-atom placeholders are retained, even when their descriptor
    has no compatible partner. They have no bond_id and are omitted from unit
    pSMILES. The graph and DOT view preserve these encoded connector sites;
    a partnerless descriptor on an unsplit atom needs no extra node. The export
    represents the generative graph, not a contracted molecular structure.
    """
    from ._mwd_transport import validate_mwd_transport
    validate_mwd_transport(generative_graph)
    # node_link_data builds fresh top-level node dictionaries. Only those are
    # edited here; _json_safe detaches every nested container before returning.
    data = nx.node_link_data(generative_graph, edges="edges")
    _normalize_connector_placeholder_flags((node["id"], node) for node in data["nodes"])
    for edge_dict in data["edges"]:
        _transition_role_value((edge_dict["source"], edge_dict["target"]), edge_dict)
    labels = derive_unit_labels(generative_graph)
    for node_dict in data["nodes"]:
        node = node_dict["id"]
        charge = node_dict.get("charge")
        atomic_num = node_dict["atomic_num"]
        if isinstance(atomic_num, (int, np.integer)) and atomic_num < 0 and isinstance(charge, (float, np.floating)) and np.isnan(charge):
            node_dict["charge"] = None
        node_dict["unit_id"] = labels.unit_id[node]
        if node in labels.bond_id:
            node_dict["bond_id"] = labels.bond_id[node]
    return {
        "format": {
            "version": 2,
            "derived_node_fields": list(_DERIVED_NODE_FIELDS),
            "note": (
                "unit_id and bond_id are derived annotations injected at export, not stored graph"
                " attributes; a bond id labels the atom's open-bond position within its unit and"
                " matches the [*:n] star map of the unit's P-SMILES. In ensemble files, unit"
                " subgraph nodes carry unit_id only. Strip derived_node_fields before ML training."
            ),
        },
        "graph": _json_safe(data),
    }


class _HalfBond:
    def __init__(self, node, node_id: str, bond_attributes: dict, rank: int = 0):
        self.node = node
        self.node_id = node_id
        self.bond_attributes = bond_attributes
        # Position of this bond among the node's neighbors in SMILES writing order (preceding atom first); chirality marks refer to it.
        self.rank = rank

    def with_rank(self, rank: int) -> "_HalfBond":
        return _HalfBond(self.node, self.node_id, self.bond_attributes, rank)

    def __str__(self):
        return f"HalfBond({str(self.node)}, {self.node_id}, {self.bond_attributes})"


class _PartialGraph:

    def __init__(self, g: None | nx.MultiDiGraph = None):
        if g is None:
            g = nx.MultiDiGraph()
        self.g = g

        self.left_half_bonds: list[_HalfBond] = []
        self.right_half_bonds: list[_HalfBond] = []
        self.ring_bond_map: dict[int, _HalfBond] = {}

    def merge(self, other: Self, half_bond_tuples: list[tuple[_HalfBond, _HalfBond]]) -> Self:
        """
        Strictly only merges the graphs, handling of left/right bond halves has to be performed before hand.
        It does handle the merging of ring bonds though.

        """

        if len(other.left_half_bonds) != 0:
            raise ValueError(other.left_half_bonds)
        if len(other.right_half_bonds) != 0:
            raise ValueError(other.right_half_bonds)

        half_bond_tuples = list(half_bond_tuples)

        new_ring_bond_map = self.ring_bond_map
        ring_bond_pairs = []
        for ring_bond_idx in other.ring_bond_map:
            if ring_bond_idx in new_ring_bond_map:
                ring_bond_pairs.append((new_ring_bond_map[ring_bond_idx], other.ring_bond_map[ring_bond_idx]))
                del new_ring_bond_map[ring_bond_idx]
            else:
                new_ring_bond_map[ring_bond_idx] = other.ring_bond_map[ring_bond_idx]

        self.ring_bond_map = new_ring_bond_map

        self.g = nx.union(self.g, other.g)

        for opening, closing in ring_bond_pairs:
            self._close_ring_bond(opening, closing)

        for self_bond, other_bond in half_bond_tuples:
            if ("matching_index" in self.g.nodes[self_bond.node_id]) and ("matching_index" in other.g.nodes[other_bond.node_id]):
                if self.g.nodes[self_bond.node_id]["matching_index"] == other.g.nodes[other_bond.node_id]["matching_index"]:
                    self.add_half_bond_edge(self_bond, other_bond)
            else:
                self.add_half_bond_edge(self_bond, other_bond)

    def add_half_bond_edge(self, self_half_bond_edge: _HalfBond, other_half_bond_edge: _HalfBond) -> None:
        overlapping_keys = self_half_bond_edge.bond_attributes.keys() & other_half_bond_edge.bond_attributes.keys()
        if len(overlapping_keys) > 0:
            raise ValueError(overlapping_keys)

        new_bond_attributes = self_half_bond_edge.bond_attributes | other_half_bond_edge.bond_attributes
        new_bond_attributes[_CHIRAL_NEIGHBOR_RANK_NAME] = [self_half_bond_edge.rank, other_half_bond_edge.rank]
        self.g.add_edge(self_half_bond_edge.node_id, other_half_bond_edge.node_id, **new_bond_attributes)

    def add_ring_bond(self, ring_bond, half_bond: _HalfBond) -> bool:
        # The digit's own bond symbol belongs to the ring bond alone, so it goes on a copy of the atom's half-bond attributes.
        half_bond = _HalfBond(half_bond.node, half_bond.node_id, dict(half_bond.bond_attributes), half_bond.rank)
        symbol = ring_bond.bond_symbol
        if symbol is not None:
            half_bond.bond_attributes[_BOND_TYPE_NAME] = symbol
            if symbol.cis_trans_mark:
                half_bond.bond_attributes[_CIS_TRANS_MARK_NAME] = symbol.cis_trans_mark

        if ring_bond.idx in self.ring_bond_map:
            self._close_ring_bond(self.ring_bond_map.pop(ring_bond.idx), half_bond)
            return False

        self.ring_bond_map[ring_bond.idx] = half_bond
        return True

    def _close_ring_bond(self, opening: _HalfBond, closing: _HalfBond) -> None:
        closing = _HalfBond(closing.node, closing.node_id, dict(closing.bond_attributes), closing.rank)
        # The edge runs from the opening digit to the closing one, so a mark written at the closing digit is read the other way.
        if closing.bond_attributes.get(_CIS_TRANS_MARK_NAME):
            closing.bond_attributes[_CIS_TRANS_MARK_NAME] = 3 - closing.bond_attributes[_CIS_TRANS_MARK_NAME]
        both_directional = bool(opening.bond_attributes.get(_CIS_TRANS_MARK_NAME) and closing.bond_attributes.get(_CIS_TRANS_MARK_NAME))
        for key in (_BOND_TYPE_NAME, _CIS_TRANS_MARK_NAME):
            if key in opening.bond_attributes and key in closing.bond_attributes:
                # Two directional symbols are read along the string, so their marks, not their spellings, decide whether they agree.
                if not (both_directional and key == _BOND_TYPE_NAME) and str(opening.bond_attributes[key]) != str(closing.bond_attributes[key]):
                    raise DoubleBondSymbolDefinition(self, closing.bond_attributes[key], opening.bond_attributes)
                del closing.bond_attributes[key]
        self.add_half_bond_edge(opening, closing)

    def __str__(self):
        return f"PartialGraph({self.g}, {self.left_half_bonds}, {self.right_half_bonds}, {self.ring_bond_map})"

    def __getitem__(self, idx):
        return self.g.nodes[idx]


def _check_positional_pairing(left_graph, right_half_bonds, right_graph, left_half_bonds, left_token, right_token):
    """Lists of bond connectors pair by position with the list they meet.

    Members of a bond connector list or of a terminal bond connector list carry
    a matching index and bond only to the entry with the same index on the
    other side. When either side of a junction is such a list, both sides must
    offer the same number of half bonds; otherwise the unmatched entries would
    never bond and the string would generate silently wrong chains. A side
    without half bonds (a weight token, an empty right terminal) has nothing
    to pair; an empty left terminal offers its initiators' half bonds.
    """
    if not right_half_bonds or not left_half_bonds:
        return
    indexed = any("matching_index" in left_graph.nodes[half_bond.node_id] for half_bond in right_half_bonds) or any(
        "matching_index" in right_graph.nodes[half_bond.node_id] for half_bond in left_half_bonds
    )
    if indexed and len(right_half_bonds) != len(left_half_bonds):
        raise MismatchedBondConnectorLists(left_token, right_token, len(right_half_bonds), len(left_half_bonds))


def _docstring_format(*args, **kwargs):
    def dec(obj):
        obj.__doc__ = obj.__doc__.format(*args, **kwargs)
        return obj

    return dec


class GraphCreator:
    """Build graphs from parsed structures, rejecting ambiguous bond sites.

    Raw graphs with explicit descriptors remain available for parsing and
    inspection. Removing descriptors for generation or JSON export rejects
    descriptors between unit atoms with UnsupportedBondDescriptor.
    """

    def __init__(self, final_partial_graph: _PartialGraph, text: str = ""):
        self._partial_graph = final_partial_graph
        self._graph_without_bond_connectors = None
        self._g = self._partial_graph.g
        self.text: str = text

        self._g = GraphCreator._mark_aromatic_bonds(self.g)
        self._duplicate_static_edges()
        self._assign_stochastic_ids()
        self._build_molar_amount_dict()
        self._bc_idx_set = self._create_bc_idx_set(self.g)
        self._split_atoms_with_multiple_bond_connectors()

    def _validate_bond_descriptor_anchors(self):
        from .atom import Atom

        graph = self._g
        for node, data in graph.nodes(data=True):
            if node not in self._bc_idx_set:
                continue
            neighbors = {v for _, v, edge_data in graph.out_edges(node, data=True) if is_static_edge(edge_data) and isinstance(graph.nodes[v]["obj"], Atom)}
            if len(neighbors) > 1:
                raise UnsupportedBondDescriptor(data["obj"], data.get("token_text", self.text), len(neighbors))

    @staticmethod
    def _create_bc_idx_set(graph):
        from .bond import BondConnector

        bc_idx_set = set()
        for node_idx, data in graph.nodes(data=True):
            if isinstance(data["obj"], BondConnector):
                bc_idx_set.add(node_idx)
        return bc_idx_set

    @staticmethod
    def _create_bracket_atom(string):
        from .atom import BracketAtom

        return BracketAtom.make(string)

    def _build_molar_amount_dict(self):

        for node_idx, data in self._g.nodes(data=True):
            if "molar_amount" in data:

                if "molar_amount" in data:
                    for sto_obj, molar_amount in data["molar_amount"].items():
                        stochastic_id = self._stochastic_id_map[sto_obj]
                        try:
                            data["molar_amount_dict"][stochastic_id] = molar_amount
                        except KeyError:
                            data["molar_amount_dict"] = {stochastic_id: molar_amount}

    def _assign_stochastic_ids(self):
        self._stochastic_id_map = {-1: -1}
        for _node, data in self._g.nodes(data=True):
            if "stochastic_obj" in data:
                if id(data["stochastic_obj"]) not in self._stochastic_id_map:
                    self._stochastic_id_map[id(data["stochastic_obj"])] = max(self._stochastic_id_map.values()) + 1
                stochastic_id = self._stochastic_id_map[id(data["stochastic_obj"])]
                data["stochastic_id"] = stochastic_id
        # Ids index fixed-size per-node vectors (molecular_weight_distribution,
        # unit_molar_amounts, stochastic_id_tree) of length _STOCHASTIC_TREE_DEPTH;
        # an id beyond that raised a bare IndexError deep in graph construction.
        n_stochastic_objects = len(self._stochastic_id_map) - 1  # minus the -1 sentinel
        if n_stochastic_objects > _STOCHASTIC_TREE_DEPTH:
            raise TooManyStochasticObjects(n_stochastic_objects, _STOCHASTIC_TREE_DEPTH)

    def _split_atoms_with_multiple_bond_connectors(self):
        graph = self.g
        bc_idx_set = self._bc_idx_set
        list_of_multiple_bonds = {}
        for node in graph.nodes():
            if node not in bc_idx_set:
                attached_bc = []
                for _u, v in graph.out_edges(node):
                    if v in bc_idx_set and v not in attached_bc:
                        attached_bc.append(v)
                if len(attached_bc) > 1:
                    list_of_multiple_bonds[node] = list(attached_bc)
        for node in list_of_multiple_bonds:
            for bc in list_of_multiple_bonds[node]:
                node_to_bc_edges_data = list(graph.get_edge_data(node, bc).values())
                bc_to_node_edges_data = list(graph.get_edge_data(bc, node).values())
                self._g.remove_edges_from([(node, bc, k) for k in list(graph[node][bc].keys())])
                self._g.remove_edges_from([(bc, node, k) for k in list(graph[bc][node].keys())])
                new_node_idx = str(uuid.uuid4())
                self._g.add_node(new_node_idx, **{_CONNECTOR_PLACEHOLDER_NAME: True})
                self._g.nodes[new_node_idx]["smi_text"] = "[*]"
                obj = self._create_bracket_atom("[*]")
                self._g.nodes[new_node_idx]["obj"] = obj
                try:
                    self._g.nodes[new_node_idx]["stochastic_obj"] = graph.nodes[node]["stochastic_obj"]
                except KeyError:
                    pass
                try:
                    self._g.nodes[new_node_idx]["stochastic_id"] = self._stochastic_id_map[id(graph.nodes[node]["stochastic_obj"])]
                except KeyError:
                    pass
                for attrs in node_to_bc_edges_data:
                    self._g.add_edge(new_node_idx, bc, **deepcopy(attrs))
                for attrs in bc_to_node_edges_data:
                    self._g.add_edge(bc, new_node_idx, **deepcopy(attrs))
                self._g.add_edge(node, new_node_idx)
                self._g.add_edge(new_node_idx, node)

    @staticmethod
    def _mark_aromatic_bonds(graph):
        from .atom import Atom
        for edge in graph.edges(data=True):
            node_a = graph.nodes()[edge[0]]["obj"]
            node_b = graph.nodes()[edge[1]]["obj"]
            if isinstance(node_a, Atom) and isinstance(node_b, Atom):
                if node_a.aromatic and node_b.aromatic and edge[2].get(_BOND_TYPE_NAME) != ".":
                    edge[2][_AROMATIC_NAME] = True
        return graph

    def _duplicate_static_edges(self):
        for u, v, _k, d in list(self._g.edges(keys=True, data=True)):
            if is_static_edge(d):
                reversed_d = _reverse_edge_data(d)
                alternate_direction_data = self._g.get_edge_data(v, u)
                edge_found = False
                if alternate_direction_data is not None:
                    for key in alternate_direction_data:
                        if reversed_d == alternate_direction_data[key]:
                            edge_found = True
                if not edge_found:
                    self._g.add_edge(v, u, **reversed_d)

    def __str__(self):
        return f"GraphCreator({self.g})"

    @property
    def g(self):
        return self._g.copy()

    def get_graph_without_bond_connectors(self):
        self._validate_bond_descriptor_anchors()

        def conditional_traversal(graph, source, stop_condition):
            stopped_nodes = set()
            visited = set()

            def dfs(node):
                if node in visited:
                    return
                visited.add(node)
                if stop_condition(node):
                    stopped_nodes.add(node)
                    return
                for neighbor in graph.neighbors(node):
                    dfs(neighbor)

            dfs(source)
            return stopped_nodes

        graph = self.g.copy()
        bc_idx_set = self._bc_idx_set
        outer_self = self

        class BondConnectorPath:
            def __init__(self, edge_path: list[tuple], graph):
                self.graph = graph
                self.edge_path = edge_path
                self._stochastic_id_map = outer_self._stochastic_id_map
                node_path: list = []
                data_path: list = []
                last_node = None
                have_last = False
                for edge in self.edge_path:
                    data = graph.get_edge_data(*edge)
                    data_path.append(data)
                    for node in edge[:2]:
                        if not have_last:
                            node_path.append(node)
                            last_node = node
                            have_last = True
                        else:
                            if last_node != node:
                                node_path.append(node)
                                last_node = node
                self.node_path = node_path
                self.data_path = data_path
                self._weight, self._combined_attr = self.create_combined_attr()

            def create_combined_attr(self) -> tuple[float, dict | None]:
                if not self.only_bond_connectors:
                    # A path through atoms never becomes a bond; its bond symbols are not compared.
                    return 0.0, None
                data = {}
                weight = 1.0
                weight_type_list = []
                non_static_attribute_list = list(_NON_STATIC_ATTR)
                for d in self.data_path:
                    if _STATIC_NAME in d:
                        if _STATIC_NAME in data:
                            data[_STATIC_NAME] &= d[_STATIC_NAME]
                        else:
                            data[_STATIC_NAME] = d[_STATIC_NAME]
                    if _AROMATIC_NAME in d:
                        if _AROMATIC_NAME in data:
                            data[_AROMATIC_NAME] |= d[_AROMATIC_NAME]
                        else:
                            data[_AROMATIC_NAME] = d[_AROMATIC_NAME]
                    if _BOND_TYPE_NAME in d and _BOND_TYPE_NAME not in data:
                        data[_BOND_TYPE_NAME] = d[_BOND_TYPE_NAME]

                    non_static_weights = [d[attr] if attr in d else 0 for attr in non_static_attribute_list]
                    if max(non_static_weights) > 0:
                        for attr, w in zip(non_static_attribute_list, non_static_weights):
                            if w > 0:
                                current_type = attr
                                weight *= w
                    else:
                        current_type = _STATIC_NAME
                    weight_type_list.append(current_type)

                # The path runs source atom -> bond connectors -> target atom; its first and last edges are the two half bonds.
                # Only their bond order has to agree: an unwritten bond is single, and so are the cis/trans symbols / and \.
                source_bond, target_bond = (d.get(_BOND_TYPE_NAME, "-") for d in (self.data_path[0], self.data_path[-1]))
                if _bond_order(source_bond) != _bond_order(target_bond):
                    raise IncompatibleBondTypeBondConnector(str(source_bond), str(target_bond))
                # The merged bond carries the source's written mark; a target that wrote the opposite mark on its side is
                # placed with all its marks inverted (cis_trans_flip), which keeps the double-bond geometry written in both units.
                source_mark = self.data_path[0].get(_CIS_TRANS_MARK_NAME, 0)
                target_mark = self.data_path[-1].get(_CIS_TRANS_MARK_NAME, 0)
                data[_CIS_TRANS_MARK_NAME] = source_mark or target_mark
                data[_CIS_TRANS_FLIP_NAME] = int(bool(source_mark and target_mark and source_mark != target_mark))
                # The ranks at the two atoms of the path are the ranks the merged bond gets.
                data[_CHIRAL_NEIGHBOR_RANK_NAME] = [self.data_path[0].get(_CHIRAL_NEIGHBOR_RANK_NAME, [0, 0])[0], self.data_path[-1].get(_CHIRAL_NEIGHBOR_RANK_NAME, [0, 0])[1]]

                last_rank = 0
                max_rank = 0
                for edge in self.edge_path:
                    u, v = edge[:2]
                    if "stochastic_obj" in graph.nodes[u]:
                        if "stochastic_obj" in graph.nodes[v]:
                            if self.graph.nodes[u]["stochastic_obj"].stochastic_parent is not None:
                                source_parent = self._stochastic_id_map[id(graph.nodes[u]["stochastic_obj"].stochastic_parent)]
                                if graph.nodes[v]["stochastic_id"] == source_parent:
                                    last_rank += 1
                            if self.graph.nodes[v]["stochastic_obj"].stochastic_parent is not None:
                                target_parent = self._stochastic_id_map[id(graph.nodes[v]["stochastic_obj"].stochastic_parent)]
                                if graph.nodes[u]["stochastic_id"] == target_parent:
                                    last_rank -= 1
                            # A hop between the terminals of two sibling objects climbs to
                            # their shared parent and descends again, so a join never reads
                            # as a descent from the source's own unit.
                            u_so = graph.nodes[u]["stochastic_obj"]
                            v_so = graph.nodes[v]["stochastic_obj"]
                            if u_so is not v_so and u_so.stochastic_parent is not None and u_so.stochastic_parent is v_so.stochastic_parent:
                                max_rank = max(max_rank, last_rank + 1)
                        #    if termination: rank +=1 ?
                        else:
                            last_rank += 1
                    max_rank = max(max_rank, last_rank)
                data["rank"] = [max_rank, last_rank]
                source_node = self.node_path[0]
                if "stochastic_obj" in graph.nodes[source_node]:
                    source_so_id = self._stochastic_id_map[id(graph.nodes[source_node]["stochastic_obj"])]
                    forced_nested_sto_id = None
                    if max_rank == 0 and last_rank < 0:
                        first_descendant_so_id = None
                        parent_bc_present = False
                        for bc_node in self.node_path[1 : len(self.node_path) - 1]:
                            if "stochastic_obj" not in graph.nodes[bc_node]:
                                continue
                            bc_so_id = self._stochastic_id_map[id(graph.nodes[bc_node]["stochastic_obj"])]
                            if bc_so_id == source_so_id:
                                parent_bc_present = True
                                break
                            if first_descendant_so_id is None:
                                first_descendant_so_id = bc_so_id
                        if not parent_bc_present and first_descendant_so_id is not None:
                            forced_nested_sto_id = first_descendant_so_id
                    if forced_nested_sto_id is not None:
                        data["sto_id"] = forced_nested_sto_id
                        data["role"] = int(TransitionRole.FORCED_ENTRY)
                    else:
                        source_so = graph.nodes[source_node]["stochastic_obj"]
                        managing_so = source_so
                        for _ in range(max_rank):
                            if managing_so.stochastic_parent is not None:
                                managing_so = managing_so.stochastic_parent
                            else:
                                break
                        data["sto_id"] = self._stochastic_id_map[id(managing_so)]
                        data["role"] = int(TransitionRole.STOCHASTIC)

                        # Special case -- "forced exit" transition: the target lies outside the
                        # source's SO (an ancestor's own text, or a sibling SO joined directly) and
                        # no bond connector of the nearest common ancestor or above lies on the
                        # path, so no level that stays open has a stochastic decision to make. The
                        # connectors of the SOs the path leaves (the source and any SO between it
                        # and the common ancestor) only say where each of them ends; the exit is
                        # owed when the outermost of them finalizes. It is stamped with the
                        # nearest common ancestor: the parent for a literal tail, the shared
                        # parent for a join between two nested objects.
                        target_node = self.node_path[-1]
                        if "stochastic_obj" in graph.nodes[target_node]:
                            target_so = graph.nodes[target_node]["stochastic_obj"]
                            target_chain = [target_so, *_stochastic_ancestors(target_so)]
                            # Two SOs without a common ancestor belong to different families: that
                            # transition is global (stamped -1 below), not a forced exit.
                            common_so = next((so for so in [source_so, *_stochastic_ancestors(source_so)] if any(so is other for other in target_chain)), None)
                            if common_so is not None and target_so is not source_so and not any(so is source_so for so in target_chain):
                                deciding_ids = {self._stochastic_id_map[id(so)] for so in [common_so, *_stochastic_ancestors(common_so)]}
                                interior_ids = {
                                    self._stochastic_id_map[id(graph.nodes[bc_node]["stochastic_obj"])]
                                    for bc_node in self.node_path[1 : len(self.node_path) - 1]
                                    if "stochastic_obj" in graph.nodes[bc_node]
                                }
                                if not interior_ids & deciding_ids:
                                    data["sto_id"] = self._stochastic_id_map[id(common_so)]
                                    data["role"] = int(TransitionRole.FORCED_EXIT)
                else:
                    data["sto_id"] = None
                    data["role"] = int(TransitionRole.STOCHASTIC)

                last_weight_type = _STATIC_NAME
                for weight_type in weight_type_list:
                    if last_weight_type != _STATIC_NAME and weight_type != _STATIC_NAME:
                        return 0.0, None
                    last_weight_type = weight_type
                weight_type = _STATIC_NAME
                for attr in [_PROPAGATION_NAME, _TRANSITION_NAME, _TERMINATION_NAME]:
                    if attr in weight_type_list:
                        weight_type = attr
                if max_rank == 0 and last_rank < 0:
                    zeroth_node = self.node_path[0]
                    first_node = self.node_path[1]
                    if "stochastic_obj" in graph.nodes[zeroth_node] and "stochastic_obj" in graph.nodes[first_node]:
                        if graph.nodes[zeroth_node]["stochastic_id"] == graph.nodes[first_node]["stochastic_id"]:
                            if self.init_weight is None:
                                weight_type = _PROPAGATION_NAME
                if weight > 0:
                    data[weight_type] = weight
                return weight, data

            def __len__(self):
                return len(self.node_path)

            @property
            def only_bond_connectors(self):
                return len(self.node_path) > 2 and set(self.node_path[1 : len(self.node_path) - 1]).issubset(bc_idx_set)

            def contains_bc(self, bc_idx):
                return bc_idx in self.node_path

            @property
            def weight(self):
                return self._weight

            @property
            def combined_attr(self):
                return self._combined_attr

            def non_zero_weight(self):
                return self.weight > 0

            def valid(self, bc_idx):
                return (
                    self.only_bond_connectors
                    and self.contains_bc(bc_idx)
                    and (self.combined_attr is not None)
                    and (self.weight > 0)
                )

            def get_stochastic_transition_path(self):
                stochastic_id_list = []
                for node in self.node_path:
                    try:
                        stochastic_id = self.graph.nodes[node]["stochastic_id"]
                    except KeyError:
                        stochastic_id = -1
                    if len(stochastic_id_list) == 0 or stochastic_id_list[len(stochastic_id_list) - 1] != stochastic_id:
                        stochastic_id_list += [stochastic_id]
                return stochastic_id_list

            @property
            def num_stochastic_transitions(self):
                return len(self.get_stochastic_transition_path())

            def __str__(self):
                string = str(graph.nodes[self.node_path[0]]["obj"]) + " "
                for edge, data in zip(self.edge_path, self.data_path):
                    string += str(data) + "\n"
                    string += str(graph.nodes[edge[1]]["obj"]) + " "
                return string

            @property
            def init_weight(self):
                init_weight = None
                if len(self.node_path) > 1:
                    node_idx = self.node_path[1]
                    node_init_weight = self.graph.nodes[node_idx].get("init_weight", None)
                    if node_init_weight is not None and node_init_weight > 0:
                        init_weight = node_init_weight
                return init_weight

        class GraphDecider:
            def __init__(self, bc_idx_set, in_idx):
                self.bc_idx_set = bc_idx_set
                self.in_idx = in_idx

            def __call__(self, x):
                return (x not in self.bc_idx_set) and (x != self.in_idx)

        def connector_paths(source, target):
            """Preserve DFS edge order, pruning paths that can never be valid.

            Valid paths have connector-only interiors and cannot contain two
            adjacent non-static edges. Enumerating all atom paths first can be
            exponential for a branched model before either check is applied.
            """
            visited = {source}
            path = []

            def walk(node, previous_nonstatic=False):
                for u, v, key, data in graph.out_edges(node, keys=True, data=True):
                    if v in visited or (v != target and v not in bc_idx_set):
                        continue
                    nonstatic = any(data.get(attr, 0) > 0 for attr in _NON_STATIC_ATTR)
                    if previous_nonstatic and nonstatic:
                        continue
                    path.append((u, v, key))
                    if v == target:
                        yield list(path)
                    else:
                        visited.add(v)
                        yield from walk(v, nonstatic)
                        visited.remove(v)
                    path.pop()

            yield from walk(source)

        edges_to_add = []
        _graph_node_order = {node: index for index, node in enumerate(graph.nodes())}
        for bc_idx in sorted(bc_idx_set, key=_graph_node_order.__getitem__):
            for in_edge in graph.in_edges(bc_idx, data=True):
                in_idx = in_edge[0]
                if in_idx not in bc_idx_set:
                    traversal_condition = GraphDecider(bc_idx_set, in_idx)
                    non_bond_connector_successor = conditional_traversal(graph, in_idx, traversal_condition)
                    for target in sorted(non_bond_connector_successor, key=_graph_node_order.__getitem__):
                        for path in connector_paths(in_idx, target):
                            bond_connector_path = BondConnectorPath(path, graph)
                            if bond_connector_path.valid(bc_idx):
                                data = bond_connector_path.combined_attr
                                edges_to_add.append((in_idx, target, data))
                                if bond_connector_path.init_weight is not None:
                                    graph.nodes[in_idx]["init_weight"] = bond_connector_path.init_weight
                                graph.nodes[in_idx]["weight"] = graph.nodes[bc_idx]["obj"].weight
        for bc_idx in sorted(bc_idx_set, key=_graph_node_order.__getitem__):
            in_edges = set(graph.in_edges(bc_idx, keys=True))
            out_edges = set(graph.out_edges(bc_idx, keys=True))
            loop_edges = in_edges.intersection(out_edges)
            for loop_edge in sorted(loop_edges, key=lambda edge: (_graph_node_order[edge[0]], _graph_node_order[edge[1]], edge[2])):
                for in_u, in_v, in_k, in_data in graph.in_edges(bc_idx, keys=True, data=True):
                    if is_static_edge(in_data):
                        for out_u, out_v, out_k, out_data in graph.out_edges(bc_idx, keys=True, data=True):
                            if is_static_edge(out_data):
                                path = [(in_u, in_v, in_k), loop_edge, (out_u, out_v, out_k)]
                                bond_connector_path = BondConnectorPath(path, graph)
                                if bond_connector_path.valid(bc_idx):
                                    data = bond_connector_path.combined_attr
                                    edges_to_add.append((in_u, out_v, data))
        for edge in edges_to_add:
            graph.add_edge(edge[0], edge[1], **edge[2])
        graph.remove_nodes_from(bc_idx_set)
        for node in graph.nodes():
            total_weight = 0
            for _u, _v, _k, d in graph.out_edges(node, keys=True, data=True):
                if _TRANSITION_NAME in d:
                    total_weight += d[_TRANSITION_NAME]
            if total_weight > 0:
                for u, v, k, d in graph.out_edges(node, keys=True, data=True):
                    if _TRANSITION_NAME in d:
                        graph.edges[u, v, k][_TRANSITION_NAME] /= total_weight
        graph = GraphCreator._mark_aromatic_bonds(graph)
        return graph

    @_docstring_format(
        propagation_name=_PROPAGATION_NAME,
        termination_name=_TERMINATION_NAME,
        transition_name=_TRANSITION_NAME,
        static_name=_STATIC_NAME,
        stochastic_id_name=_EDGE_STOCHASTIC_ID_NAME,
        transition_role_name=_TRANSITION_ROLE_NAME,
        aromatic_name=_AROMATIC_NAME,
        bond_type_name=_BOND_TYPE_NAME,
        chiral_name=_CHIRAL_NAME,
        isotope_name=_ISOTOPE_NAME,
        cis_trans_mark_name=_CIS_TRANS_MARK_NAME,
        cis_trans_flip_name=_CIS_TRANS_FLIP_NAME,
        chiral_neighbor_rank_name=_CHIRAL_NEIGHBOR_RANK_NAME,
        smi_bond_mapping=smi_bond_mapping,
    )
    def get_generative_graph(self, include_bond_connectors=False, return_extra_graph_info=False):
        """Build the generative graph.

        Nodes (Atoms) have the following properties:

        - **atomic_num**: int Atomic number, can be converted to Chemical Symbol Name or one-hot encoding.
        - **is_connector_placeholder**: bool True only for internal split-atom connector placeholders. User-written atoms, including wildcards, carry False.
        - **{aromatic_name}**: bool Indicating the aromaticity of the atom.
        - **charge**: float Nominal charge (not partial charge in Force-Fields) in elementary unit *e*.
        - **{chiral_name}**: int Chirality of the atom as a stable code: 0 none, 1 @TH1, 2 @TH2, 3 @AL1, 4 @AL2, 5-7 @SP1-@SP3, 8-27 @TB1-@TB20, 28-57 @OH1-@OH30 (chem_resource.chirality_codes). A bare @ or @@ is resolved to the class of the atom's written degree (2 AL, 3-4 TH, 5 TB, 6 OH). The code is read against the atom's neighbors sorted by **{chiral_neighbor_rank_name}**.
        - **{isotope_name}**: int Mass number written for the atom ([13C] gives 13); 0 when unspecified.
        - **molecular_weight_distribution**: array[float] representing the molecular weight distribution of each stochastic object in the graph. The index of each vector is the stochastic id.
        - **mol_molecular_weight** float Molecular Weight of the total molecular weight in the system from this molecular species. If this is unspecified by the string, negative values are used.
        - **total_molecular_weight** float Molecular Weight of the entire material system, this is equal to the sum **mol_molecular_weight** of the comprising molecules. If only one molecule species is present, they are identical. If this is unspecified by the string, negative values are used.
        - **unit_molar_amounts** vector[float] Molar amount of the unit (repeat unit, initiator, or terminator) to which the node belongs, at each stochastic object. Default is 1.0.
        - **init_weight** float Molecular Weight fractions for entry points into the graph generation. If no molecular weights are specified, 1.0 is used. Negative values indicate nodes that are not starting positions for the generation.
        - **gen_weight** float Weight to select this atom for the next generation step.
        - **gen_hierarchy**: int Hierarchy for the selection of the atom for the next generation step. Default is 0. Atoms with a higher hierarchy number will be chosen first.
        - **stochastic_id_tree**: vector[int] Identification of the stochastic objects to which the node belongs. The vector is ordered from nearest to farthest ancestor (e.g., first element is node stochastic id, second element is parent, third is grandparent, etc.).  All elements are -1 if not a stochastic object, element is -2 if ancestor is absent.

        Edges (Bonds) have the following properties:

        - **{static_name}**: bool indicating static edges, that are always present.
        - **{propagation_name}**: float Propagation probability. If bond connectors are connecting between monomer repeat units inside stochastic objects, this indicates the probability \in [0, 1].
        - **{termination_name}**: float Termination Probabilities. If bond connectors terminate with end-groups after the molecular weight is reached, this is the probability \in [0, 1].
        - **{transition_name}**: float Transition Probabilities. If transitioning between stochastic objects, this is the probability to take.
        - **{stochastic_id_name}**: integer Stochastic-object id that manages the bond. Transition bonds carry the managing SO's id (-1 for cross-family/global transitions fired after all SOs terminate); termination bonds carry the target terminator's SO id; propagation and static bonds carry the source node's SO id. -2 marks edges of the include_bond_connectors=True graph, where no assignment is performed.
        - **{transition_role_name}**: int Role of the bond (the ``TransitionRole`` encoding, stable across versions, present on every edge): 0 not a transition; 1 stochastic -- mediated by a bond connector of the managing stochastic object, competes as a weighted option at that level; 2 forced entry -- into a nested stochastic object with no parent bond connector on the path; 3 forced exit -- out of a nested stochastic object through its terminal bond connector with no bond connector of an enclosing object on the path, fires when the instance owning the source finalizes; 4 global -- stochastic id -1. The graph with bond connectors carries 0 on every edge, its transitions are not contracted.
        - **{bond_type_name}**: int Integer category that maps to different bond_types as follows{smi_bond_mapping}. Category 0 is an association edge (e.g. an ion pair with a trailing counterion): the atoms travel together with the unit but share no covalent bond.
        - **{aromatic_name}**: bool Indicates aromatic bonds.
        - **{cis_trans_mark_name}**: int Cis/trans mark of a directional single bond read from u to v: 0 none, 1 "/", 2 "\\"; the reverse edge carries the opposite mark. On a bond that joins two units it is the mark written in the source unit (the target's when the source wrote none).
        - **{cis_trans_flip_name}**: int 1 on a bond that joins two units when the target unit wrote the opposite mark on its side of the junction: that unit is placed with all its marks inverted, which keeps the geometry written in both units. 0 otherwise.
        - **{chiral_neighbor_rank_name}**: [int, int] Position of the bond among the written neighbors of u and of v: 0 the preceding atom, then ring closures, branches and the following atom in writing order. The **{chiral_name}** code of an atom refers to its neighbors sorted by this rank.

        The graph carries the G2RINS string it was generated from as the
        graph-level attribute **g2rins_string**, and a mapping from unit_id to
        the G2RINS text of the token each unit originates from as the
        graph-level attribute **unit_g2rins**. The graph-level **unit_node_ids**
        mapping saves each unit's node IDs as a list at parse time. Consumers
        use it to verify unit membership before quoting source text: removed
        nodes or reassigned labels make that text unavailable. Older graphs
        without this mapping retain unit text only if every saved unit ID is
        still derived. A present but empty or malformed map verifies no text.
        These attributes
        are optional parser provenance, never required for generation.

        Unit and bond labels (``unit_id``, ``bond_id``) are NOT stored on
        nodes; they are derived annotations — compute them on demand with
        :func:`derive_unit_labels`. The node and edge properties listed above
        are the full graph contract: a generative model emitting
        **atomic_num**, **is_connector_placeholder**, **{aromatic_name}**, **charge**, **num_explicit_h**,
        **init_weight**, the **{static_name}** edge flag, the three
        non-static weights and an integer **{transition_role_name}** on every
        edge produces a graph that every consumer, including the label
        derivation, can handle. Generation and export require
        **{transition_role_name}**: 0 on every edge without a transition
        weight, 4 on the transitions stamped -1, and consistent with the
        edge's weight and stamp at construction; a graph that omits or
        contradicts it is refused with ``IncompatibleGenerativeGraphSchema``.
        Generation requires an explicit boolean
        **is_connector_placeholder** on zero-number nodes: True identifies an
        internal placeholder; False identifies a user wildcard, which can be
        parsed and exported but cannot be used for ensemble generation. Older
        graphs without zero-number nodes may omit this attribute.

        Legacy distributions retain 12-wide vectors. Models containing direct
        mwd(Mw, Mn) Gamma number-target-mass distributions use 16-wide vectors
        and g2rins-distribution-vector/v4; retired NB slots stay empty. No
        recipe binding or count-led realization is performed. Existing node,
        connector, edge, ownership and extra-info behavior is unchanged.
        """
        from .distribution import Mwd, StochasticDistribution

        graph_with_bond_connectors = self.g.copy()
        stochastic_objects = {data["stochastic_id"]: data["stochastic_obj"]
                              for _, data in graph_with_bond_connectors.nodes(data=True)
                              if "stochastic_obj" in data}
        has_mwd = any(isinstance(obj.stochastic_generation, Mwd)
                      for obj in stochastic_objects.values())
        extra_graph_info = {}
        extra_graph_info_reverse = {}

        if include_bond_connectors:
            graph = self.g.copy()
        else:
            graph = self.get_graph_without_bond_connectors().copy()

        generative_graph = nx.MultiDiGraph()
        generative_graph.graph["g2rins_string"] = self.text

        layout = 16 if has_mwd else 12
        MW_distribution_array = [StochasticDistribution.get_empty_serial_vector(layout=layout)
                                 for _ in range(_STOCHASTIC_TREE_DEPTH)]
        for stochastic_id, obj in stochastic_objects.items():
            MW_distribution_array[stochastic_id] = obj.stochastic_generation.get_serial_vector(layout=layout)
        if has_mwd:
            from ._mwd_transport import MWD_SCHEMA
            generative_graph.graph["molecular_weight_distribution_schema"] = MWD_SCHEMA

        # Written degree of each atom: its distinct bond ranks (alternative connectors share one) plus the bracket H count.
        ranks_at_node = defaultdict(set)
        for u, v, d in graph.edges(data=True):
            if _CHIRAL_NEIGHBOR_RANK_NAME in d and str(d.get(_BOND_TYPE_NAME, "")) != ".":
                ranks_at_node[u].add(d[_CHIRAL_NEIGHBOR_RANK_NAME][0])
                ranks_at_node[v].add(d[_CHIRAL_NEIGHBOR_RANK_NAME][1])

        for node, data in graph.nodes(data=True):
            obj = data["obj"]
            try:
                aromatic = obj.aromatic
            except AttributeError:
                aromatic = False
            # atom_name_num carries the lowercase aromatic aliases (c, n, se, ...).
            atomic_symbol = str(obj.symbol)
            try:
                atomic_num = int(atom_name_num[atomic_symbol])
            except KeyError:
                string = str(obj)
                if string in extra_graph_info_reverse:
                    atomic_num = extra_graph_info_reverse[string]
                else:
                    idx = min(extra_graph_info, default=0) - 1
                    atomic_num = idx
                    extra_graph_info[idx] = string
                    extra_graph_info_reverse[string] = idx

            try:
                gen_weight = obj.weight
            except AttributeError:
                try:
                    gen_weight = data["weight"]
                except KeyError:
                    gen_weight = -1

            try:
                charge = obj.charge
            except AttributeError:
                charge = float("nan")

            chiral = 0
            chiral_spec = getattr(obj, "chiral", None)
            if chiral_spec is not None:
                h_count = getattr(obj, "h_count", None)
                chiral = chiral_spec.code(len(ranks_at_node[node]) + (h_count.num if h_count is not None else 0), str(obj))
            isotope_spec = getattr(obj, "isotope", None)
            isotope = isotope_spec.num_nuclei if isotope_spec is not None else 0

            # Explicit hydrogen count of AROMATIC bracket atoms that write one
            # (e.g. [nH]). Only aromatic atoms need this: it is the one case where
            # valence inference fails (an aromatic ring bond is over-counted, and
            # RDKit cannot tell a pyrrole-type N-H from a pyridine-type N), so the
            # written count is required for the ring to kekulize and for the tracked
            # MW to match. -1 means "infer H from valence" and is used for every
            # non-aromatic atom: the written H count is a monomer-level property
            # that does NOT survive polymerization when the sampler realizes a
            # different coordination (branch points, chain termini, unfired bond
            # connectors), whereas valence inference correctly adapts. Forcing the
            # written count on non-aromatic atoms produced radicals when
            # under-coordinated and over-valence crashes when over-coordinated.
            num_explicit_h = -1
            if aromatic:
                try:
                    h_count = obj.h_count
                    if h_count is not None:
                        num_explicit_h = h_count.num
                except AttributeError:
                    num_explicit_h = -1
            atom_chiral_token = None
            try:
                written_chiral = obj.chiral
                if written_chiral is not None:
                    atom_chiral_token = str(written_chiral)
            except AttributeError:
                pass

            if "stochastic_obj" not in data or data["stochastic_obj"].stochastic_generation is None:
                stochastic_id = -1
            else:
                stochastic_id = data["stochastic_id"]

            mol_molecular_weight = -1.0
            if "mol_molecular_weight" in data and data["mol_molecular_weight"] is not None:
                mol_molecular_weight = data["mol_molecular_weight"]

            total_molecular_weight = -1.0
            if "total_molecular_weight" in data and data["total_molecular_weight"] is not None:
                total_molecular_weight = data["total_molecular_weight"]

            init_weight = -1.0
            if "init_weight" in data and data["init_weight"] is not None:
                init_weight = data["init_weight"]

            molar_amount = [1.0] * _STOCHASTIC_TREE_DEPTH
            if "molar_amount_dict" in data:
                for key, value in data["molar_amount_dict"].items():
                    molar_amount[int(key)] = value

            stochastic_id_tree = [-1] * _STOCHASTIC_TREE_DEPTH

            if stochastic_id != -1:
                stochastic_id_tree = [-2] * _STOCHASTIC_TREE_DEPTH
                stochastic_id_tree[0] = stochastic_id
                depth_idx = 1
                if "stochastic_obj" in data:
                    current_stochastic_obj = data["stochastic_obj"]
                    while current_stochastic_obj.stochastic_parent is not None:
                        stochastic_id_tree[depth_idx] = self._stochastic_id_map[id(current_stochastic_obj.stochastic_parent)]
                        current_stochastic_obj = current_stochastic_obj.stochastic_parent
                        depth_idx += 1

            node_attributes = {
                "atomic_num": atomic_num,
                _CONNECTOR_PLACEHOLDER_NAME: data.get(_CONNECTOR_PLACEHOLDER_NAME, False),
                _AROMATIC_NAME: aromatic,
                "charge": charge,
                "num_explicit_h": int(num_explicit_h),
                _CHIRAL_NAME: chiral,
                _ISOTOPE_NAME: isotope,
                "molecular_weight_distribution": MW_distribution_array,
                "mol_molecular_weight": mol_molecular_weight,
                "total_molecular_weight": total_molecular_weight,
                "unit_molar_amounts": molar_amount,
                "init_weight": float(init_weight),
                "gen_weight": float(gen_weight),
                "gen_hierarchy": 0,
                "stochastic_id_tree": stochastic_id_tree,
            }
            if atom_chiral_token is not None:
                node_attributes[_ATOM_CHIRAL_TOKEN_NAME] = atom_chiral_token
            generative_graph.add_node(node, **node_attributes)

        for u, v, _k, d in graph.edges(keys=True, data=True):

            d.setdefault(_STATIC_NAME, is_static_edge(d))
            d.setdefault(_PROPAGATION_NAME, 0)
            d.setdefault(_TERMINATION_NAME, 0)
            d.setdefault(_TRANSITION_NAME, 0)
            d.setdefault(_EDGE_STOCHASTIC_ID_NAME, -2)  # -2 = unassigned; real ids start at 0, -1 is the global level
            d.setdefault(_TRANSITION_ROLE_NAME, int(TransitionRole.NONE))

            if _BOND_TYPE_NAME in d:
                bond_symbol_raw = str(d[_BOND_TYPE_NAME])
                if bond_symbol_raw in ("/", "\\"):
                    d[_BOND_SYMBOL_RAW_NAME] = bond_symbol_raw
                d[_BOND_TYPE_NAME] = smi_bond_mapping.get(bond_symbol_raw, 1)
            else:
                d[_BOND_TYPE_NAME] = 1
            d.setdefault(_AROMATIC_NAME, False)
            d.setdefault(_CIS_TRANS_MARK_NAME, 0)
            d.setdefault(_CIS_TRANS_FLIP_NAME, 0)
            d.setdefault(_CHIRAL_NEIGHBOR_RANK_NAME, [0, 0])

            generative_graph.add_edge(u, v, **d)

        _mark_defined_double_bond_stereochemistry(generative_graph)

        if not include_bond_connectors:
            for node in generative_graph.nodes():
                source_so_id = generative_graph.nodes[node]["stochastic_id_tree"][0]

                for _u, _v, _k, d in generative_graph.out_edges(node, keys=True, data=True):
                    if d.get(_TRANSITION_NAME, 0) > 0:
                        # Transition edges: sto_id = managing SO if source and target share ancestry
                        # (one is ancestor of the other, or they share a common ancestor);
                        # -1 (external control) if either node has no SO or they are in different families.
                        source_ids = {x for x in generative_graph.nodes[_u]["stochastic_id_tree"] if x >= 0}
                        target_ids = {x for x in generative_graph.nodes[_v]["stochastic_id_tree"] if x >= 0}

                        if source_ids & target_ids:
                            d[_EDGE_STOCHASTIC_ID_NAME] = d["sto_id"]
                            d[_TRANSITION_ROLE_NAME] = d.get("role", int(TransitionRole.STOCHASTIC))
                        else:
                            d[_EDGE_STOCHASTIC_ID_NAME] = -1
                            d[_TRANSITION_ROLE_NAME] = int(TransitionRole.GLOBAL)
                    elif d.get(_TERMINATION_NAME, 0) > 0:
                        # Termination edges: stochastic_id = target node's SO.
                        # A node in an inner SO may have terminators at multiple SO levels;
                        # the target terminator's SO determines which cascade level it belongs to.
                        target_so_id = generative_graph.nodes[_v]["stochastic_id_tree"][0]
                        d[_EDGE_STOCHASTIC_ID_NAME] = target_so_id
                    else:
                        # Stochastic and static edges: stochastic_id = source node's SO.
                        d[_EDGE_STOCHASTIC_ID_NAME] = source_so_id
                for _u, _v, _k, d in generative_graph.out_edges(node, keys=True, data=True):
                    d.pop("rank", None)
                    d.pop("sto_id", None)
                    d.pop("role", None)

            termination_resolutions = _resolve_termination_levels(generative_graph)

        # Set the generation hierarchy of nodes when more than one node can transition from the same SO.
        # First, we set the lowest level of the stochastic tree.
        sto_id_to_node_indexes = {}

        for node, data in generative_graph.nodes(data=True):
            stochastic_id = data["stochastic_id_tree"][0]
            try:
                sto_id_to_node_indexes[stochastic_id] += [node]
            except KeyError:
                sto_id_to_node_indexes[stochastic_id] = [node]
        sto_id_to_transition_edge = {}
        for stochastic_id, node_indexes in sto_id_to_node_indexes.items():
            transition_node_to_target = {}
            for node in node_indexes:
                for u, v, d in generative_graph.out_edges(node, data=True):
                    if d[_TRANSITION_NAME] > 0 and (generative_graph.nodes[v]["stochastic_id_tree"][0] != stochastic_id):
                        try:
                            sto_id_to_transition_edge[stochastic_id] += [(u, v)]
                        except KeyError:
                            sto_id_to_transition_edge[stochastic_id] = [(u, v)]
                        try:
                            transition_node_to_target[node] += [v]
                        except KeyError:
                            transition_node_to_target[node] = [v]

            targets_stochastic_level = []
            transition_node_indexes = list(transition_node_to_target.keys())

            for node, target in transition_node_to_target.items():
                node_stochastic_id_tree = generative_graph.nodes[node]["stochastic_id_tree"]
                # Note: this way of establishing hierarchy only works when all possible transitions from each node are directed to the same stochastic object:
                target_stochastic_id = generative_graph.nodes[target[0]]["stochastic_id_tree"][0]
                # TODO: consider siblings, cousins etc. Consider nodes with multiple targets that might be part of different SO
                try:
                    index = node_stochastic_id_tree.index(target_stochastic_id)
                except ValueError:
                    index = 0
                targets_stochastic_level.append(index)

            gen_hierarchy = len(set(targets_stochastic_level)) - 1

            try:
                min_level = min(targets_stochastic_level)
                while True:
                    indexes = [i for i, level in enumerate(targets_stochastic_level) if level == min_level]
                    for i in indexes:
                        generative_graph.nodes[transition_node_indexes[i]]["gen_hierarchy"] = gen_hierarchy
                    gen_hierarchy = gen_hierarchy - 1
                    try:
                        min_level = min([level for level in targets_stochastic_level if level > min_level])
                    except ValueError:
                        break
            except ValueError:
                pass
        # Normalization of bond weights

        for node in generative_graph.nodes():

            total_propagation_weight = 0.0
            if include_bond_connectors:
                total_transition_weight = 0.0
            else:
                # Keyed by the edge's stochastic_id, which is a raw SO id: it can be
                # -1 (cross-family transitions) and is not bounded by the nesting
                # depth, so a fixed-size list would alias -1 into the last slot and
                # crash for graphs with more SOs than _STOCHASTIC_TREE_DEPTH.
                total_transition_weight = defaultdict(float)
            total_termination_weight = 0.0

            for u, v, d in generative_graph.out_edges(node, data=True):
                if d[_PROPAGATION_NAME] > 0:
                    total_propagation_weight += d[_PROPAGATION_NAME]
                if d[_TRANSITION_NAME] > 0:
                    if include_bond_connectors:
                        total_transition_weight += d[_TRANSITION_NAME]
                    else:
                        hierarchy_level = d[_EDGE_STOCHASTIC_ID_NAME]
                        total_transition_weight[hierarchy_level] += d[_TRANSITION_NAME]
                if d[_TERMINATION_NAME] > 0:
                    total_termination_weight += d[_TERMINATION_NAME]

            for u, v, d in generative_graph.out_edges(node, data=True):
                if d[_PROPAGATION_NAME] > 0:
                    d[_PROPAGATION_NAME] /= total_propagation_weight
                if d[_TRANSITION_NAME] > 0:
                    if include_bond_connectors:
                        d[_TRANSITION_NAME] /= total_transition_weight
                    else:
                        hierarchy_level = d[_EDGE_STOCHASTIC_ID_NAME]
                        d[_TRANSITION_NAME] /= total_transition_weight[hierarchy_level]
                if d[_TERMINATION_NAME] > 0:
                    d[_TERMINATION_NAME] /= total_termination_weight

        # unit_id -> G2RINS text of the token each unit originates from.
        # token_text is parser provenance: it is read from the generative graph
        # and never copied onto generative_graph nodes (unit/bond labels are likewise
        # not stored -- consumers derive them with derive_unit_labels).
        labels = derive_unit_labels(generative_graph)
        unit_g2rins = {}
        for n, unit_id in labels.unit_id.items():
            if unit_id not in unit_g2rins and "token_text" in graph.nodes[n]:
                unit_g2rins[unit_id] = graph.nodes[n]["token_text"]
        generative_graph.graph["unit_g2rins"] = unit_g2rins
        generative_graph.graph["unit_node_ids"] = {unit_id: list(nodes) for unit_id, nodes in labels.unit_nodes.items()}

        if not include_bond_connectors:
            _warn_termination_levels(generative_graph, labels.unit_id, unit_g2rins, termination_resolutions)

        if return_extra_graph_info:
            return generative_graph, extra_graph_info
        return generative_graph

    def write_generative_graph_json(self, filename):
        """Write the self-describing generative graph JSON."""
        data = generative_graph_json_data(self.get_generative_graph())
        with open(filename, "w") as file_handle:
            json.dump(data, file_handle, indent=2)

    _DEFAULT_EDGE_COLOR = {
        _STATIC_NAME: "#000000",
        _PROPAGATION_NAME: "#ff0000",
        _TRANSITION_NAME: "#00ff00",
        _TERMINATION_NAME: "#0000ff",
    }
    _DEFAULT_BOND_TO_ARROW = {
        0: "normal",
        1: "normal",
        2: "diamond",
        3: "dot",
        4: "box",
    }

    @staticmethod
    def _used_nonstatic_edges(graph, node_to_unit):
        """
        Identify the non-static bonds that survive a generation traversal of
        `graph` starting from the initiator units (see :meth:`get_dot_string`).

        A non-static bond ``X -> Y`` is *used* iff ``X``'s unit is entered
        through at least one node other than ``X``; initiator units have no such
        restriction. Reaching a unit through a new node can unlock bonds that
        were previously blocked, so the search is iterated to a fixed point.

        `node_to_unit` maps every node to its unit id (see
        :func:`derive_unit_labels`).

        Returns a set of ``(source, target, key)`` edge identifiers, or ``None``
        if the graph has no initiator unit (the caller then prunes nothing).
        """
        from collections import defaultdict, deque

        unit_to_nodes = defaultdict(list)
        initiator_units = set()
        for node, node_data in graph.nodes(data=True):
            unit_id = node_to_unit[node]
            unit_to_nodes[unit_id].append(node)
            if node_data.get("init_weight", -1) > 0:
                initiator_units.add(unit_id)

        if not initiator_units:
            return None

        entry_nodes = defaultdict(set)  # unit_id -> nodes it was entered through

        def _can_exit(check_unit, check_node):
            # Initiators always generate outward; any other unit may exit from a
            # node only if it was entered through some other node.
            if check_unit in initiator_units:
                return True
            return any(entry != check_node for entry in entry_nodes[check_unit])

        used_edges = set()
        queue = deque(initiator_units)
        queued = set(initiator_units)
        while queue:
            unit_id = queue.popleft()
            queued.discard(unit_id)
            for source in unit_to_nodes[unit_id]:
                if not _can_exit(unit_id, source):
                    continue
                for _source, target, key, edge_data in graph.out_edges(source, keys=True, data=True):
                    if is_static_edge(edge_data):
                        continue
                    used_edges.add((source, target, key))
                    target_unit = node_to_unit[target]
                    if target not in entry_nodes[target_unit]:
                        entry_nodes[target_unit].add(target)
                        if target_unit not in queued:
                            queue.append(target_unit)
                            queued.add(target_unit)
        return used_edges

    def get_dot_string(self, include_bond_connectors=False, edge_colors=None, bond_to_arrow=None, node_prefix="", max_digits_count: int = -1, color_by="atom", hide_unused_nonstatic_bonds=True):
        """
        Render the generative graph as a Graphviz DOT string.

        With ``include_bond_connectors=False`` (default) descriptors are removed
        first, so a descriptor embedded between two unit atoms raises
        UnsupportedBondDescriptor here as it does for generation and JSON export;
        pass ``include_bond_connectors=True`` to draw the raw parsed graph.

        Parameters
        ----------
        color_by: str
            How to color the node fill. ``"atom"`` (default) colors each node
            by its chemical element. ``"unit"`` colors each node by its unit
            (see :meth:`get_generative_graph`): every role gets a colour family --
            initiators blue, repeat units purple, linkers green, terminators
            orange -- and units within a role are shaded apart, so the atoms of
            a unit share a fill color while distinct units stay distinguishable.
        hide_unused_nonstatic_bonds: bool
            When True (default) and ``include_bond_connectors`` is False, omit
            the non-static bonds that a generation traversal from the initiators
            never uses (a bond ``X -> Y`` is unused when ``X``'s unit is only
            ever entered through ``X``). No effect when bond connectors are
            included or when the graph has no initiator.
        """

        if edge_colors is None:
            edge_colors = self._DEFAULT_EDGE_COLOR
        if bond_to_arrow is None:
            bond_to_arrow = self._DEFAULT_BOND_TO_ARROW
        if color_by not in ("atom", "unit"):
            raise ValueError(f"color_by must be 'atom' or 'unit', got {color_by!r}")

        graph, extra_graph_info = self.get_generative_graph(include_bond_connectors=include_bond_connectors, return_extra_graph_info=True)

        node_to_unit = None
        if color_by == "unit" or (hide_unused_nonstatic_bonds and not include_bond_connectors):
            node_to_unit = derive_unit_labels(graph).unit_id

        # Non-static bonds that a generation traversal from the initiators never
        # uses are hidden (default case only); None means "draw every bond".
        used_nonstatic_edges = None
        if hide_unused_nonstatic_bonds and not include_bond_connectors:
            used_nonstatic_edges = self._used_nonstatic_edges(graph, node_to_unit)

        # Optional per-unit coloring: each unit role gets its own colour family
        # -- initiators blue, repeat units purple, linkers green, terminators
        # orange -- and the units within a role are shaded apart so every
        # unit_id still maps to a distinct fill.
        unit_id_color_map = {}
        if color_by == "unit":
            import colorsys

            role_base_hue = {"I": 0.60, "R": 0.79, "L": 0.33, "T": 0.07}

            units_by_role = {}
            for unit_id in set(node_to_unit.values()):
                units_by_role.setdefault(unit_id[0], []).append(unit_id)

            for role, role_unit_ids in units_by_role.items():
                base_hue = role_base_hue.get(role, 0.0)
                role_unit_ids = sorted(role_unit_ids, key=lambda uid: int(uid[1:]))
                count = len(role_unit_ids)
                for index, unit_id in enumerate(role_unit_ids):
                    # Shade within the family; a lone unit lands in the middle.
                    shade = (index + 1) / (count + 1)
                    hue = (base_hue + (shade - 0.5) * 0.04) % 1.0
                    saturation = 0.45 + 0.45 * shade
                    value = 0.95 - 0.30 * shade
                    red, green, blue = colorsys.hsv_to_rgb(hue, saturation, value)
                    unit_id_color_map[unit_id] = "#{:02x}{:02x}{:02x}".format(int(red * 255), int(green * 255), int(blue * 255))

        dot_str = "digraph{\n"
        dot_str += f'label="{self.text}";\n'
        for node in graph.nodes(data=True):
            if node[1]["atomic_num"] >= 0:
                label = f"{atom_name_mapping[node[1]['atomic_num']]}"
                color = "#" + atom_color_mapping[node[1]["atomic_num"]]
            else:
                label = extra_graph_info[node[1]["atomic_num"]]
                color = "#FFFFFF"

            if color_by == "unit":
                color = unit_id_color_map[node_to_unit[node[0]]]

            extra_attr = f'style=filled, fillcolor="{color}", '
            if _determine_darkness_from_hex(color):
                extra_attr += "fontcolor=white,"

            dot_str += f'"{node_prefix}{node[0]}" [{extra_attr} label="{label}"];\n'

        for u, v, _k, d in graph.edges(keys=True, data=True):
            if used_nonstatic_edges is not None and not is_static_edge(d) and (u, v, _k) not in used_nonstatic_edges:
                continue
            bond_type = d[_BOND_TYPE_NAME]
            color = "black"
            value = 1.0
            for key in edge_colors:
                if d[key] > 0:
                    color = edge_colors[key]
                    value = d[key]
            style = "solid"
            if d[_AROMATIC_NAME]:

                style = "dashed"
            if max_digits_count < 0:
                dot_str += f'"{node_prefix}{u}" -> "{node_prefix}{v}" [arrowhead="{bond_to_arrow[bond_type]}", label="{float(value)}", color="{color}", style="{style}"];\n'
            else:
                if "." not in str(value):
                    formatted_value = float(value)
                else:
                    float_value = float(value)
                    str_value = str(float_value)
                    integer_part, decimal_part = str_value.split(".")
                    if len(decimal_part) < max_digits_count:
                        formatted_value = float_value
                    else:
                        format_str = "{:." + str(max_digits_count) + "f}"
                        formatted_value = format_str.format(float(value))
                dot_str += f'"{node_prefix}{u}" -> "{node_prefix}{v}" [arrowhead="{bond_to_arrow[bond_type]}", label="{formatted_value}", color="{color}", style="{style}"];\n'
        dot_str += "}\n"
        return dot_str

    def get_ensemble_creator(self):
        """Create the standard target-mass ensemble sampler."""
        from .ensemble_creator import EnsembleCreator

        graph = self.get_generative_graph(include_bond_connectors=False)
        return EnsembleCreator(graph)
