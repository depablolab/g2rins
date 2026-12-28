# (C) 2025 Gervasio Zaldivar, Yuan Tian
# SPDX-License-Identifier: GPL-3.0-only

import concurrent.futures
import copy
import functools
import itertools
import json
import math
import multiprocessing.spawn
import os
import pickle
import warnings
from collections import Counter, OrderedDict, deque
from collections.abc import Collection, Iterable, Sequence
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Optional

import networkx as nx
import numpy as np
from rdkit import Chem, rdBase

from .chem_resource import (
    atom_color_mapping,
    atom_mass,
    atom_name_mapping,
    atomic_masses,
    smi_bond_mapping,
)
from .distribution import CountLaw, Poisson, StochasticDistribution
from .exception import (
    AllZeroSamplingWeights,
    CountLawBelowEndGroups,
    CountLawFitNotConverged,
    CountLawUnresolved,
    DeadSamplingPath,
    DiscardedSamplingPaths,
    EmptyTruncatedDistributionSupport,
    ForcedOvershootNoBoundary,
    IncompatibleGenerativeGraphSchema,
    IncompleteStochasticGeneration,
    InvalidGenerationSource,
    InvalidUnitPSmiles,
    NoValidGenerationSource,
    PossibleNonRepresentativePolymerChain,
    TooManyDiscardedChains,
    TruncatedNestedDistribution,
    UndershootSnapshotMissed,
    UnitJunctionValenceError,
    UnitKekulizationError,
    UnsupportedWildcardGeneration,
    UnvalidatedGenerationSource,
)
from .generative_graph import (
    _AROMATIC_NAME,
    _BOND_TYPE_NAME,
    _CHIRAL_NAME,
    _CHIRAL_NEIGHBOR_RANK_NAME,
    _CHIRAL_UNPAIRED_RANKS_NAME,
    _CIS_TRANS_FLIP_NAME,
    _CIS_TRANS_MARK_NAME,
    _CONNECTOR_MARK_NAME,
    _CONNECTOR_PLACEHOLDER_NAME,
    _DERIVED_NODE_FIELDS,
    _EDGE_STOCHASTIC_ID_NAME,
    _ISOTOPE_NAME,
    _NON_STATIC_ATTR,
    _PROPAGATION_NAME,
    _STATIC_NAME,
    _TERMINATION_NAME,
    _TRANSITION_NAME,
    _TRANSITION_ROLE_NAME,
    TransitionRole,
    _atomic_number,
    _check_transition_role,
    _connector_placeholder_flag,
    _is_connector_placeholder,
    _json_safe,
    _reverse_edge_data,
    _static_neighbors,
    _verified_unit_texts,
    derive_unit_labels,
    generative_graph_json_data,
    is_static_edge,
)
from .nx_rdkit_mol import (
    _ATOM_MAP_OFFSET,
    mol_graph_to_rdkit_mol,
    mol_graph_to_smiles,
    rdkit_mol_to_smiles,
)
from .util import _determine_darkness_from_hex, get_global_rng

# Lazy-snapshot tuning. The sample loop only deepcopies + terminates the partial
# graph (for the undershoot reference used in stochastic MW rounding) when the
# NEXT growth step could cross the active SO's target MW. The lookahead is
# adaptive — an instance's first activation always snapshots, afterwards this
# margin times the largest observed per-activation mass gain is used. A missed
# crossing falls back to overshoot and warns UndershootSnapshotMissed.
# (A previous fixed floor of 0.25x the target MW kept a whole-molecule deepcopy
# running on most iterations of the last quarter of every chain.)
_LOOKAHEAD_MARGIN = 3.0

# A nested distribution is reported above this overlapped mass, estimated from this many draws per distribution.
_NESTED_OVERLAP_THRESHOLD = 0.05
_NESTED_OVERLAP_DRAWS = 1000

# Debug hook: when set to a list, sample_mol_graph appends one dict per
# crossing / retire / finalize decision. Diagnostic only, no runtime cost
# when None.
_DECISION_TRACE = None


def _normalized_probabilities(weights, context: str):
    """Normalize a draw or report its all-zero total as a domain error.

    The attempt tracker decides whether the failed decision is fatal or belongs
    to a conditionally reached path.
    """
    weights = np.asarray(weights, dtype=float)
    total = weights.sum()
    if not total > 0:
        raise AllZeroSamplingWeights(context)
    return weights / total


@functools.lru_cache(maxsize=None)
def _rdkit_implicit_hydrogens(atomic_num: int, charge: int, occupied_valence: int, aromatic: bool) -> int:
    """Hydrogens RDKit assigns an atom of this element/charge/aromaticity
    whose existing bond orders sum to occupied_valence.

    RDKit's implicit-H rule has no simple closed form (multivalent elements
    climb allowed-valence tiers, charges partly behave isoelectronically —
    N+ fills like C, Cl+ like S — but S- climbs its own tiers, metals get
    none, and AROMATIC atoms never climb past their default valence: thiophene
    sulfur at ring valence 3 gets zero H where non-aromatic S(3) gets one);
    every arithmetic approximation tried here broke on some element, so ask
    RDKit itself and cache per (element, charge, valence, aromatic) — the key
    space is tiny and the sample loop then pays a dict hit.

    The occupied valence is expressed as an explicit-H stand-in on a lone
    probe atom (RDKit defines valence as bond-order sum plus specified H
    count), because a scaffold with real bonds cannot carry the aromatic
    flag: a lone aromatic atom outside a ring fails SanitizeMol's
    kekulization, while UpdatePropertyCache(strict=False) runs exactly the
    valence/implicit-H perception the sanitized molecule ends up with
    (verified atom-by-atom against sanitized aromatic ring molecules).
    """
    atom = Chem.Atom(atomic_num)
    atom.SetFormalCharge(charge)
    atom.SetIsAromatic(aromatic)
    atom.SetNumExplicitHs(occupied_valence)  # valence stand-in, not real hydrogens
    probe = Chem.RWMol()
    probe_atom = probe.GetAtomWithIdx(probe.AddAtom(atom))
    with rdBase.BlockLogs():
        probe_atom.UpdatePropertyCache(strict=False)  # strict=False: over-valent input yields 0, not a throw
    # NOT GetTotalNumHs(): that would count the stand-in explicit Hs.
    return int(probe_atom.GetNumImplicitHs())


def _transition_competes_at(attr, sto_gen_id):
    """A transition edge at ``sto_gen_id`` that competes as a draw: forced exits never do."""
    return attr.get(_EDGE_STOCHASTIC_ID_NAME) == sto_gen_id and attr.get(_TRANSITION_ROLE_NAME) != TransitionRole.FORCED_EXIT


def _forced_exit_owner(generative_graph, half_bond, attr):
    """Stochastic id of the object whose finalization fires the forced exit ``attr`` on
    ``half_bond``: the outermost object the exit leaves, just below its stamp (the nearest
    common ancestor) on the source atom's chain, or None if ``attr`` is no forced exit."""
    if attr.get(_TRANSITION_ROLE_NAME) != TransitionRole.FORCED_EXIT:
        return None
    tree = list(generative_graph.nodes[half_bond.node_idx]["stochastic_id_tree"])
    return tree[tree.index(attr[_EDGE_STOCHASTIC_ID_NAME]) - 1]


def _molar_at(molar_amounts, sto_gen_id):
    try:
        return float(molar_amounts[sto_gen_id])
    except (IndexError, KeyError, TypeError):
        return 1.0


def _level_target_weights(generative_graph, target_idx, edge_weights, molar_amounts, sto_gen_id):
    """Weights that draw one target among ``target_idx`` level by level from ``sto_gen_id``.

    The repeat units of ``sto_gen_id`` compete by edge weight times their molar amount at
    that level; a repeat unit that is itself a nested object competes with the summed
    edge weight of its targets (the edge weights split the bond-connector weights level by
    level, so that sum is the unit's own bond weight) and passes its share to that
    object's units, which compete the same way inside it, down to the target atom's
    object. Without such a target the weights are edge weight times molar amount at
    ``sto_gen_id``, as before.
    """
    paths = []
    for idx in target_idx:
        tree = list(generative_graph.nodes[idx]["stochastic_id_tree"])
        paths.append(tree[: tree.index(sto_gen_id) + 1][::-1] if sto_gen_id in tree else [sto_gen_id])
    if all(len(path) == 1 for path in paths):
        return np.asarray([float(weight) * _molar_at(molar, sto_gen_id) for weight, molar in zip(edge_weights, molar_amounts, strict=True)], dtype=float)
    shares = np.zeros(len(target_idx), dtype=float)

    def split(members, depth, share):
        level = paths[members[0]][depth]
        groups = {}
        for i in members:
            key = paths[i][depth + 1] if len(paths[i]) > depth + 1 else ("unit", i)
            groups.setdefault(key, []).append(i)
        group_weights = {key: sum(float(edge_weights[i]) for i in group) * _molar_at(molar_amounts[group[0]], level) for key, group in groups.items()}
        total = sum(group_weights.values())
        if total <= 0:
            return
        for key, group in groups.items():
            if isinstance(key, tuple):
                shares[group[0]] = share * group_weights[key] / total
            else:
                split(group, depth + 1, share * group_weights[key] / total)

    split(list(range(len(target_idx))), 0, 1.0)
    return shares


def _infer_hydrogen_count(atomic_num: int, charge, total_bond: int, num_explicit_h=-1, aromatic=False) -> int:
    """Number of hydrogens completing an atom's valence for MW tracking.

    A bracket atom that wrote its H count (num_explicit_h >= 0; aromatic-only
    by graph construction) fixes the count exactly. Everything else must match
    the molecule RDKit builds, so the count is delegated to RDKit (cached).
    A single default valence per element was wrong for multivalent elements:
    chem_resource stores phosphorus as 5, so P+ tracked six hydrogens where
    the RDKit molecule realizes four (PH4+), and neutral phosphines gained two
    phantom hydrogens. Aromaticity must be part of the question: an aromatic
    sulfur at ring valence 3 binds no hydrogen (thiophene), while delegating
    without the flag let it climb to the tetravalent tier and credited every
    thiophene ring a phantom hydrogen.
    """
    if num_explicit_h is not None and num_explicit_h >= 0:
        return int(num_explicit_h)
    # Missing/NaN charge (unparsed) counts as neutral.
    charge = int(charge) if charge is not None and np.isfinite(charge) else 0
    return _rdkit_implicit_hydrogens(int(atomic_num), charge, int(total_bond), bool(aromatic))


def _detach_tracebacks(error):
    """Drop traceback frames from ``error`` and its cause/context chain.

    A retained discard cause would otherwise pin the failed attempt's whole
    sampling state (partial graphs and deepcopied checkpoints) in memory for
    the remaining retries.
    """
    stack = [error]
    seen = set()
    while stack:
        exc = stack.pop()
        if exc is None or id(exc) in seen:
            continue
        seen.add(id(exc))
        exc.__traceback__ = None
        stack.append(exc.__cause__)
        stack.append(exc.__context__)
    return error


def _unit_ports(generative_graph, unit_nodes):
    """Connector ports of a static unit: its nodes touched by a non-static edge
    (in or out), each with the highest bond order it can form."""
    ports = {}
    for node in unit_nodes:
        for edges in (generative_graph.out_edges(node, data=True), generative_graph.in_edges(node, data=True)):
            for _u, _v, data in edges:
                if not data["static"]:
                    ports[node] = max(ports.get(node, 0), int(data.get(_BOND_TYPE_NAME, 1)))
    return ports


def _unit_mass(generative_graph, unit_nodes, ports):
    """Mass of a static unit with every port bonded, hydrogens inferred as the
    sampler infers them: static bond orders to real atoms, the aromatic
    increment, and one bond per port charged to the port's real anchor."""
    nodes = generative_graph.nodes
    occupied = {node: 0 for node in unit_nodes}
    aromatic_nodes = set()
    for node in unit_nodes:
        for _u, v, data in generative_graph.out_edges(node, data=True):
            if data["static"] and nodes[v].get("atomic_num", 0) > 0:
                occupied[node] += int(data.get(_BOND_TYPE_NAME, 0))
                if data.get(_AROMATIC_NAME):
                    aromatic_nodes.add(node)
    for port, order in ports.items():
        if nodes[port].get("atomic_num", 0) > 0:
            anchors = [port]
        else:
            anchors = [v for _u, v, data in generative_graph.out_edges(port, data=True) if data["static"] and nodes[v].get("atomic_num", 0) > 0]
        for anchor in anchors:
            occupied[anchor] = occupied.get(anchor, 0) + order
    mass = 0.0
    for node in unit_nodes:
        data = nodes[node]
        atomic_num = int(data.get("atomic_num", 0))
        if atomic_num <= 0:
            continue
        total_bond = occupied[node] + (1 if node in aromatic_nodes else 0)
        num_h = _infer_hydrogen_count(atomic_num, data.get("charge", 0), total_bond, data.get("num_explicit_h", -1), bool(data.get(_AROMATIC_NAME, False)))
        mass += atom_mass(atomic_num, data.get(_ISOTOPE_NAME, 0)) + num_h * atomic_masses[1]
    return mass


# Consecutive repeat-unit counts over which a count law's end-group mass is averaged, and the passes its fit may take.
_COUNT_LAW_FIT_WINDOW = 64
_COUNT_LAW_FIT_PASSES = 60
# Most iterations the long-run unit frequencies of a growing chain may take to settle.
_COUNT_LAW_STATIONARY_STEPS = 4000
# Most combinations of growth paths one chain start is told apart into.
_COUNT_LAW_PATH_COMBINATIONS = 64


def _split_starts_by_growth_path(starts, matrix, first_states):
    """Tell chain starts apart by the growth path each of their open ports ends on.

    ``matrix[i, j]`` is the expected number of states ``j`` that a placed state ``i`` grows
    next, and ``first_states(port)`` gives the states one open port of a start places first.
    A lineage is the run of states that follows one port for as long as every state opens
    exactly one port and is part of no set of states that grows for ever. It ends at the
    first state that is part of such a set, opens several ports, or opens none. The growth
    path of that end is the sets of states growing for ever that it leads to; none means the
    chain dies out there. A chain is on one path per port, and paths that differ do not mix:
    a mean over them lets the path that branches set the long-run frequencies whatever its
    share, and counts in the chains the sampler rejects because they stop growing.

    A start whose ports each end on one path is returned as it is, and so is one whose
    chains all grow in single file without dying: the mean over its paths is exact there.
    Any other start is replaced by one start per combination of paths, with the share of the
    start times the probability of the combination, and under ``"vector"`` its first states
    given the combination. A state a lineage passes before its path is decided is copied
    once per path, with the transitions it has given that the lineage reaches the path.

    Returns the starts, the matrix extended by the copies, and for every added row the state
    it copies.
    """
    n_states = len(matrix)
    if not n_states or not any(alternative["open"] and "state" not in alternative for alternative in starts):
        return starts, matrix, []
    row_sums = matrix.sum(axis=1)
    graph = nx.DiGraph()
    graph.add_nodes_from(range(n_states))
    graph.add_edges_from((int(source), int(target)) for source, target in zip(*np.nonzero(matrix > 0), strict=True))
    lasting = {}  # state -> the set of states it grows for ever in, named by its first state
    for members in nx.strongly_connected_components(graph):
        members = sorted(members)
        if len(members) == 1 and not matrix[members[0], members[0]] > 0:
            continue
        if float(np.max(np.abs(np.linalg.eigvals(matrix[np.ix_(members, members)])))) >= 1.0 - 1e-9:
            lasting.update(dict.fromkeys(members, members[0]))
    in_file = [state not in lasting and abs(float(row_sums[state]) - 1.0) <= 1e-9 for state in range(n_states)]
    reached_from = {}

    def reached(state):
        if state not in reached_from:
            reached_from[state] = frozenset({state, *nx.descendants(graph, state)})
        return reached_from[state]

    def path_of(state):
        return frozenset(lasting[other] for other in reached(state) if other in lasting)

    copies = {}  # (state, path) -> {state or (state, path): weight}: the transitions of a state given that its lineage reaches the path
    paths_of = {}

    def port_paths(port):
        """Growth paths one open port ends on, each with its probability and the first states given
        it; None when there is one path only or the lineage cannot be followed."""
        if port in paths_of:
            return paths_of[port]
        paths_of[port] = None
        first = np.asarray(first_states(port), dtype=float)
        if abs(float(first.sum()) - 1.0) > 1e-9:
            return None
        seen = set()
        frontier = [int(state) for state in np.flatnonzero(first > 0)]
        while frontier:
            state = frontier.pop()
            if state in seen:
                continue
            seen.add(state)
            if in_file[state]:
                frontier.extend(int(target) for target in np.flatnonzero(matrix[state] > 0))
        passing = sorted(state for state in seen if in_file[state])
        ends = sorted(state for state in seen if not in_file[state])
        paths = sorted({path_of(end) for end in ends}, key=sorted)
        if len(paths) < 2:
            return None
        chances = {}  # path -> {state: probability that a lineage at the state reaches the path}
        try:
            among = np.eye(len(passing)) - matrix[np.ix_(passing, passing)]
            for path in paths:
                onto = matrix[np.ix_(passing, [end for end in ends if path_of(end) == path])].sum(axis=1)
                chance = dict(zip(passing, (float(value) for value in np.linalg.solve(among, onto)), strict=True)) if passing else {}
                chance.update({end: 1.0 if path_of(end) == path else 0.0 for end in ends})
                chances[path] = chance
        except np.linalg.LinAlgError:
            return None
        if not all(math.isfinite(value) for chance in chances.values() for value in chance.values()):
            return None
        undecided = {state for state in passing if sum(chances[path][state] > 1e-12 for path in paths) > 1}
        found = []
        for path in paths:
            chance = chances[path]
            probability = float(sum(first[state] * chance[state] for state in sorted(seen)))
            if probability <= 1e-12:
                continue
            for state in sorted(undecided):
                if chance[state] > 1e-12 and (state, path) not in copies:
                    copies[state, path] = {
                        ((int(target), path) if int(target) in undecided else int(target)): float(matrix[state, target]) * chance[int(target)] / chance[state]
                        for target in np.flatnonzero(matrix[state] > 0)
                        if chance[int(target)] > 1e-12
                    }
            given = {((state, path) if state in undecided else state): float(first[state]) * chance[state] / probability for state in sorted(seen) if first[state] > 0 and chance[state] > 1e-12}
            found.append((path, probability, given))
        paths_of[port] = found if len(found) > 1 else None
        return paths_of[port]

    split = []  # per start: None, or its (share, first states) per combination of paths
    for alternative in starts:
        split.append(None)
        if not alternative["open"] or "state" in alternative:
            continue
        ports = {}  # the paths of a port, as (probability, first states) each -> ports that have exactly these paths
        dies = False
        states_reached = set()
        for port, multiplicity in alternative["open"].items():
            first = np.asarray(first_states(port), dtype=float)
            for state in np.flatnonzero(first > 0):
                states_reached |= reached(int(state))
            found = port_paths(port)
            if found is not None and multiplicity <= 1.0 + 1e-9:
                options, number = [(probability, {key: multiplicity * value for key, value in given.items()}) for _path, probability, given in found], 1
            elif found is not None and abs(multiplicity - round(multiplicity)) <= 1e-9:
                options, number = [(probability, given) for _path, probability, given in found], int(round(multiplicity))
            else:
                found = None
                options, number = [(1.0, {int(state): float(multiplicity * first[state]) for state in np.flatnonzero(first > 0)})], 1
            dies = dies or (found is not None and any(not path for path, _probability, _given in found))
            alike = tuple(
                (probability, tuple(sorted(given.items(), key=lambda item: (item[0][0], sorted(item[0][1])) if isinstance(item[0], tuple) else (item[0], [-1])))) for probability, given in options
            )
            ports[alike] = ports.get(alike, 0) + number
        branches = sum(alternative["open"].values()) > 1.0 + 1e-9 or any(row_sums[state] > 1.0 + 1e-9 for state in states_reached)
        # Ports with the same paths are interchangeable: what matters is how many of them are on each path.
        if (
            all(len(options) == 1 for options in ports)
            or not (branches or dies)
            or math.prod(math.comb(number + len(options) - 1, number) for options, number in ports.items()) > _COUNT_LAW_PATH_COMBINATIONS
        ):
            continue
        choices = []
        for options, number in ports.items():
            choices.append([])
            for chosen in itertools.combinations_with_replacement(range(len(options)), number):
                probability = float(math.factorial(number))
                given = {}
                for index in range(len(options)):
                    on_path = chosen.count(index)
                    probability *= options[index][0] ** on_path / math.factorial(on_path)
                    for key, value in options[index][1]:
                        if on_path:
                            given[key] = given.get(key, 0.0) + on_path * value
                choices[-1].append((probability, given))
        combinations = []
        for combination in itertools.product(*choices):
            share = alternative["share"]
            given = {}
            for probability, part in combination:
                share *= probability
                for key, value in part.items():
                    given[key] = given.get(key, 0.0) + value
            combinations.append((share, given))
        split[-1] = combinations

    if not any(split):
        return starts, matrix, []
    used = {}
    frontier = [key for combinations in split if combinations for _share, given in combinations for key in given if isinstance(key, tuple)]
    while frontier:
        key = frontier.pop()
        if key not in used:
            used[key] = None
            frontier.extend(target for target in copies[key] if isinstance(target, tuple))
    used = {key: n_states + offset for offset, key in enumerate(sorted(used, key=lambda key: (key[0], sorted(key[1]))))}
    extended = np.zeros((n_states + len(used), n_states + len(used)))
    extended[:n_states, :n_states] = matrix
    for key, index in used.items():
        for target, weight in copies[key].items():
            extended[index, used[target] if isinstance(target, tuple) else target] += weight
    told_apart = []
    for alternative, combinations in zip(starts, split, strict=True):
        if not combinations:
            told_apart.append(alternative)
            continue
        for share, given in combinations:
            vector = np.zeros(len(extended))
            for key, value in given.items():
                vector[used[key] if isinstance(key, tuple) else key] += value
            told_apart.append({**alternative, "share": share, "vector": vector})
    return told_apart, extended, [key[0] for key in used]


class _CountedUnits:
    """Which placed units count as one repeat unit of which stochastic object: the rule the
    count-law estimate and the sampler share, so a drawn count means the same in both.

    ``trees`` gives every node's stochastic objects, innermost first. ``carried`` maps an
    object to the nested objects that ride with one of its repeat units, ``uncounted_nodes``
    are the entry nodes of pieces that ride with a unit as well, ``count_stopped`` the objects
    whose instances stop on a drawn repeat-unit count, and ``repeat_unit_nodes`` the nodes a
    chain can start at without an initiator. The template is immutable, so sampling snapshots
    share it instead of copying it.
    """

    def __init__(self, trees, carried, uncounted_nodes, count_stopped, repeat_unit_nodes):
        self.trees = trees
        self.carried = carried
        self.uncounted_nodes = uncounted_nodes
        self.count_stopped = count_stopped
        self.repeat_unit_nodes = repeat_unit_nodes

    def __deepcopy__(self, memo):
        return self


def _bind_count_laws(generative_graph, distributions, static_components, node_to_component, start_weights, repeat_unit_start_weights=None):
    """Bind every count law (poisson, flory_schulz) to the mean repeat-unit mass
    and the end-group mass of its stochastic object, both estimated from the
    generative graph; returns ``{sto_gen_id: (repeat_unit_mass, end_group_mass)}``,
    the sequence offsets ``{sto_gen_id: offset}`` (what the repeat units of a
    chain weigh beyond their count times the repeat-unit mass, where the chain
    grows in single file; zero otherwise) and the :class:`_CountedUnits` rule
    the sampler stops its counts by (None without a count law).

    Each object is read as a growth chain over (unit, entry port) states: from
    a placed unit every other port picks its next unit with the sampler's rule
    (edge weight times the target's molar amount). Which open port grows next
    is drawn with the ports' own weights: per generation a port fires with its
    weight relative to the heaviest growing port of the object and waits
    otherwise (a single growing port is a forced draw), and a port without a
    positive weight is never opened. The long-run frequencies of
    that chain give the mass a further repeat unit adds, caps included (the
    slope of the expected mass in the repeat-unit count); growing the expected
    chain generation by generation up to the law's mean count gives the mass
    at that count, and port conservation (a placed unit consumes one open port
    and opens its others) gives the open ports at termination, hence the caps
    the object places and the ports a nested object exposes to its parent.
    Alternative initiators open their ports with the sampler's start weights
    (``start_weights``, per starting node), so a chain starts at one of them;
    a port of that initiator that grows nothing stays open for the whole
    chain, so it is capped or exposed like the ports open at termination.
    Objects are processed deepest first: a nested object enters its parent's
    chain as one unit of its expected mass, a nested initiator as end-group
    mass, and a nested object without exits rides with the unit carrying it.
    A nested object is placed wherever growth enters it, through any unit it
    holds at any depth, and also when it follows itself.

    A chain starts at one alternative and stays on the path it opens, so every
    start alternative is grown on its own and the results are combined with
    the start probabilities. Without an initiator and with nothing entering
    from outside, a chain starts at a repeat unit with all its ports open,
    with the sampler's start probabilities (``repeat_unit_start_weights``,
    per starting node). The end-group mass is the chain mass minus count times
    slope, averaged over the counts the law draws; a chain holds at least the
    one repeat unit the sampler places before it can stop.

    The sampler stops an instance of a bound count law on the count drawn for
    it, with one exception: a Poisson object whose chains all start from one
    nested object and whose repeat units hold no nested object (a block grown
    from a macroinitiator). The law of such an object is that of everything
    grown up to its level, and the nested initiator differs in mass from chain
    to chain, so its instances grow to the molecular weight of the drawn count
    as under a mass law, and that weight limits the targets of the objects
    nested in it. Every other object with a nested initiator keeps the count
    stop: a flory_schulz object, an object that also starts from an initiator
    of its own level or from a second nested object, and an object with a
    nested object in or as a repeat unit. The spread of its nested initiator
    adds to that of the whole chain.
    """
    if not any(isinstance(distribution, CountLaw) for distribution in distributions):
        return {}, {}, None
    nodes = generative_graph.nodes
    repeat_unit_start_weights = {} if repeat_unit_start_weights is None else repeat_unit_start_weights

    def level_tree(node):
        return [int(level) for level in nodes[node]["stochastic_id_tree"]]

    # An object whose units are all nested objects holds no node of its own, so every level of a node's tree is registered.
    parent_of = {}
    for node in generative_graph:
        tree = [level for level in level_tree(node) if level >= 0]
        for position, level in enumerate(tree):
            parent_of.setdefault(level, tree[position + 1] if position + 1 < len(tree) else None)
    children_of = {}
    for sto_id, parent in parent_of.items():
        if parent is not None:
            children_of.setdefault(parent, set()).add(sto_id)

    def depth(sto_id):
        count = 0
        while sto_id is not None:
            sto_id = parent_of.get(sto_id)
            count += 1
        return count

    # A unit's nodes are read in graph order: the order of a set changes from one build to the next, and with it the last digit of a sum.
    position = {node: index for index, node in enumerate(generative_graph)}
    units = [sorted(component, key=position.__getitem__) for component in static_components]
    ports = [_unit_ports(generative_graph, unit) for unit in units]
    masses = [_unit_mass(generative_graph, unit, unit_ports) for unit, unit_ports in zip(units, ports, strict=True)]
    out_edges = {}
    for u, v, data in generative_graph.edges(data=True):
        if not data["static"]:
            out_edges.setdefault(u, []).append((v, data))

    def molar(node, sto_id):
        return float(nodes[node]["unit_molar_amounts"][sto_id])

    # Probability that a chain of a level starts in each of its initiator alternatives (an
    # initiator unit of the level or a nested initiator), summed over their starting nodes.
    start_share = {}
    for node, weight in start_weights.items():
        tree = [level for level in level_tree(node) if level >= 0]
        for position, level in enumerate(tree):
            branch = ("unit", node_to_component[node]) if position == 0 else ("child", tree[position - 1])
            start_share[level, branch] = start_share.get((level, branch), 0.0) + float(weight)
    level_total = {}
    for (level, _branch), weight in start_share.items():
        level_total[level] = level_total.get(level, 0.0) + weight
    start_share = {key: weight / level_total[key[0]] for key, weight in start_share.items() if level_total[key[0]] > 0}

    uncounted_nodes = set()  # entry nodes of unit pieces that ride with a repeat unit instead of being one
    carried = {}  # object -> nested objects that ride with one of its repeat units
    count_stopped = set()  # objects with a resolved count law whose instances stop on the drawn count: all but Poisson blocks grown from one nested object
    mean_mass = {}  # object -> expected mass of one instance
    exposed = {}  # object -> {port: expected open ports that continue outside the object}
    bindings = {}
    offsets = {}  # object -> sequence offset of its count law

    def bind_object(sto_id):
        """Bind the law of one stochastic object, its nested objects already bound."""
        children = children_of.get(sto_id, set())
        inside = {sto_id}  # this object and the objects nested in it, at any depth
        pending = [sto_id]
        while pending:
            nested = children_of.get(pending.pop(), set())
            inside |= nested
            pending.extend(nested)

        def branch(node):
            """Where a node sits in this object: sto_id for its own units, the nested object (a child of this one) that holds it at any depth, None outside."""
            tree = level_tree(node)
            if sto_id not in tree:
                return None
            position = tree.index(sto_id)
            return sto_id if position == 0 else tree[position - 1]

        def entry_weight(u, v, data):
            """Weight with which the edge u -> v places a unit of this level or enters a nested object (0 otherwise)."""
            weight = float(data[_PROPAGATION_NAME]) + float(data[_TRANSITION_NAME])
            if weight <= 0:
                return 0.0
            level = branch(v)
            edge_level = int(data[_EDGE_STOCHASTIC_ID_NAME])
            source_tree = level_tree(u)
            if level == sto_id and (edge_level == sto_id or sto_id not in source_tree):
                return weight * molar(v, sto_id)
            # A nested object is entered by an edge of this level (from its own exit too, when it follows itself), by an outside unit, or by its own edge from outside it.
            if level in children and (edge_level == sto_id or sto_id not in source_tree or (edge_level == level and level not in source_tree)):
                return weight * molar(v, edge_level)
            return 0.0

        def rides(u, data):
            """Whether the edge places a further piece of the repeat unit (or chain start) that u belongs to: the text of a unit enters the nested object it carries,
            and goes on after it, by a forced transition."""
            return int(data[_TRANSITION_ROLE_NAME]) in (TransitionRole.FORCED_ENTRY, TransitionRole.FORCED_EXIT) and sto_id in level_tree(u)

        def growth_targets(port):
            """Units a port grows next at this level, with the sampler's weights."""
            targets = [(v, entry_weight(port, v, data)) for v, data in out_edges.get(port, [])]
            return [(v, weight) for v, weight in targets if weight > 0]

        def state_of(node):
            level = branch(node)
            return ("unit", node) if level == sto_id else ("child", level)

        # Chain states (unit entered through a port, or nested object entered) and the ports that enter them.
        states = {}
        sources_of = {}
        entered_by_growth = set()  # states that a transition other than a forced one places
        for u, edges in out_edges.items():
            for v, data in edges:
                weight = entry_weight(u, v, data)
                if weight <= 0:
                    continue
                state = state_of(v)
                states.setdefault(state, len(states))
                entries = sources_of.setdefault(state, {})
                entries[u] = entries.get(u, 0.0) + weight
                if not rides(u, data):
                    entered_by_growth.add(state)
        entered_units = {node_to_component[node] for kind, node in states if kind == "unit"}

        def is_chain_source(port):
            level = branch(port)
            if level == sto_id:
                return node_to_component[port] in entered_units
            return ("child", level) in states

        def opens(port):
            """Whether the sampler opens the port: without a positive weight it neither grows nor gets an end group."""
            return float(nodes[port]["gen_weight"]) > 0

        # A declared repeat unit that carries a nested object reaches the chain in pieces: the
        # atoms growth enters first, the nested object, and what its exit continues into (atoms,
        # or a second nested object joined to the first). Only the first piece is a repeat unit
        # of the count, whether it is atoms or the nested object a unit begins with. The other
        # pieces are entered by forced transitions only, and ride with the unit.
        # The atoms that follow a nested initiator (the linker of a macroinitiator) ride with the
        # chain start in the same way.
        placed_children = {key for kind, key in entered_by_growth if kind == "child"}
        carried_children = {key for kind, key in states if kind == "child"} - placed_children

        def classify_ports(kind, mass, port_multiplicities):
            """Mass of a placed state and the ports it opens: those that grow further and those that only cap or exit."""
            emitting = {}
            quiet = {}
            for port, multiplicity in port_multiplicities:
                if not opens(port):
                    continue
                targets = growth_targets(port)
                total = sum(weight for _v, weight in targets)
                if not targets:
                    quiet[port] = quiet.get(port, 0.0) + multiplicity
                    continue
                if kind == "unit" and all(branch(v) in children and not exposed.get(branch(v)) for v, _w in targets):
                    # A port that only grows nested objects without exits carries them as side arms.
                    mass += sum(weight / total * mean_mass[branch(v)] for v, weight in targets)
                    continue
                emitting[port] = emitting.get(port, 0.0) + multiplicity
            return mass, emitting, quiet

        state_mass = []
        created_emitting = []  # ports a placed state opens that grow further
        created_quiet = []  # ports a placed state opens that only cap or exit
        counted = []  # 1 for a state that is one repeat unit of this object, 0 for a piece riding with one
        for (kind, key), _index in states.items():
            if kind == "unit":
                unit = node_to_component[key]
                mass, emitting, quiet = classify_ports(kind, masses[unit], [(port, 1.0) for port in ports[unit] if port != key])
            else:
                mass, emitting, quiet = classify_ports(kind, mean_mass[key], list(exposed.get(key, {}).items()))
            state_mass.append(mass)
            created_emitting.append(emitting)
            created_quiet.append(quiet)
            counted.append(1.0 if (kind, key) in entered_by_growth else 0.0)
        if not any(counted):
            counted = [1.0] * len(counted)
        uncounted_nodes.update(key for (kind, key), index in states.items() if kind == "unit" and not counted[index])
        carried[sto_id] = frozenset(carried_children)

        # Start alternatives: a chain of this object starts at ONE of them. An initiator unit opens
        # its ports, a nested initiator the ports it exposes, an outside unit the single port it
        # enters by. Each alternative is grown on its own and the results are combined with the
        # start probabilities, so a path that branches cannot outweigh the share of chains on it.
        alternatives = {}
        port_total = {}
        outside_total = 0.0
        for state in states:
            for port, weight in sources_of[state].items():
                if is_chain_source(port):
                    continue
                port_total[port] = port_total.get(port, 0.0) + weight
                level = branch(port)
                if level == sto_id:
                    key = ("unit", node_to_component[port])
                    alternative = alternatives.setdefault(key, {"share": start_share.get((sto_id, key), 0.0), "open": {}, "mass": masses[key[1]], "quiet": {}})
                    alternative["open"][port] = 1.0
                elif level in children:
                    key = ("child", level)
                    alternative = alternatives.setdefault(key, {"share": start_share.get((sto_id, key), 0.0), "open": {}, "mass": mean_mass[level], "quiet": {}})
                    alternative["open"][port] = exposed.get(level, {}).get(port, 0.0)
                else:
                    alternative = alternatives.setdefault(("outside", port), {"share": 0.0, "open": {port: 1.0}, "mass": 0.0, "quiet": {}})
                    alternative["share"] += weight
                    outside_total += weight
        for key, alternative in alternatives.items():
            if key[0] == "outside":
                alternative["share"] /= outside_total
            alternative["open"] = {port: count for port, count in alternative["open"].items() if count > 0 and opens(port)}
            if key[0] == "unit":
                # Ports of the starting initiator unit that only cap or exit: nothing grows from them, so they never close.
                alternative["quiet"] = {port: 1.0 for port in ports[key[1]] if opens(port) and not growth_targets(port)}
        starts = [alternative for alternative in alternatives.values() if alternative["share"] > 0]

        # Nothing opens this object (no initiator, nothing outside enters it): its chains start at
        # a repeat unit. The start unit is placed with ALL its ports open, and each candidate has
        # the sampler's own start probability, so the scale of the molar amounts cancels.
        start_state = {}
        if not any(alternative["open"] for alternative in starts):
            candidates = sorted(entered_units)
            shares = [sum(float(repeat_unit_start_weights.get(node, 0.0)) for node in units[unit]) for unit in candidates]
            if sum(shares) <= 0:
                shares = [molar(units[unit][0], sto_id) for unit in candidates]
            if sum(shares) > 0:
                starts = []
                for unit, share in zip(candidates, shares, strict=True):
                    if share <= 0:
                        continue
                    mass, emitting, quiet = classify_ports("unit", masses[unit], [(port, 1.0) for port in ports[unit]])
                    start_state[unit] = len(state_mass)
                    state_mass.append(mass)
                    created_emitting.append(emitting)
                    created_quiet.append(quiet)
                    counted.append(1.0)
                    starts.append({"share": share / sum(shares), "open": {}, "mass": 0.0, "quiet": {}, "state": start_state[unit]})

        # A port fires with its draw weight relative to the heaviest growing port, else it waits; a single growing port is a forced draw.
        n_units = len(state_mass)
        firing = {}
        if any(sum(alternative["open"].values()) > 1.0 + 1e-9 for alternative in starts) or any(sum(created.values()) > 1.0 + 1e-9 for created in created_emitting):
            draw_weight = {port: float(nodes[port]["gen_weight"]) for created in (*(alternative["open"] for alternative in starts), *created_emitting) for port in created}
            heaviest = max(draw_weight.values())
            firing = {port: weight / heaviest for port, weight in draw_weight.items() if weight < heaviest}
        waiting_state = {port: n_units + offset for offset, port in enumerate(firing)}  # a zero-mass state per slower port
        n_states = n_units + len(waiting_state)
        state_mass = np.asarray(state_mass + [0.0] * len(waiting_state), dtype=float)
        counted = np.asarray(counted + [0.0] * len(waiting_state), dtype=float)  # waits are not units
        created_emitting += [{port: 1.0} for port in waiting_state]
        created_quiet += [{} for _ in waiting_state]
        matrix = np.zeros((n_states, n_states))
        for index, created in enumerate(created_emitting):
            for port, multiplicity in created.items():
                targets = growth_targets(port)
                total = sum(weight for _v, weight in targets)
                for v, weight in targets:
                    matrix[index, states[state_of(v)]] += multiplicity * firing.get(port, 1.0) * weight / total
                if port in waiting_state:
                    matrix[index, waiting_state[port]] += multiplicity * (1.0 - firing[port])

        def start_vector(alternative):
            """States a chain is in after its first generation, given the alternative it starts at."""
            if "vector" in alternative:
                return alternative["vector"].copy()
            vector = np.zeros(n_states)
            if "state" in alternative:
                vector[alternative["state"]] = 1.0
                return vector
            for state, index in states.items():
                for port, weight in sources_of[state].items():
                    count = alternative["open"].get(port, 0.0)
                    if count and not is_chain_source(port):
                        vector[index] += count * firing.get(port, 1.0) * weight / port_total[port]
            for port, index in waiting_state.items():
                vector[index] += alternative["open"].get(port, 0.0) * (1.0 - firing[port])
            return vector

        # A port of a chain start can lead to several growth paths (a linear and a branching one,
        # or one that dies out), and a chain is on ONE of them per port. The mean over them is no
        # chain: the path that branches would set the long-run frequencies whatever its share, and
        # a path that dies holds no chain the sampler keeps. Such a start is told apart into the
        # chains of each path, with the probability of entering it.
        starts, matrix, copied = _split_starts_by_growth_path(starts, matrix, lambda port: start_vector({"open": {port: 1.0}}))
        waits = np.zeros(n_states, dtype=bool)
        waits[list(waiting_state.values())] = True
        if copied:
            state_mass = np.concatenate([state_mass, state_mass[copied]])
            counted = np.concatenate([counted, counted[copied]])
            waits = np.concatenate([waits, waits[copied]])
            created_emitting += [created_emitting[index] for index in copied]
            created_quiet += [created_quiet[index] for index in copied]
            n_states = len(matrix)

        def cap_mass(port):
            """Expected mass an open port of this level ends with: the end group the level attaches to
            it, or, when no level has an end group for it, the hydrogens its atom takes instead of the bond."""
            total = 0.0
            mass = 0.0
            capped_elsewhere = False
            for v, data in out_edges.get(port, []):
                weight = float(data[_TERMINATION_NAME])
                if weight <= 0:
                    continue
                if int(data[_EDGE_STOCHASTIC_ID_NAME]) == sto_id:
                    weight *= molar(v, sto_id)
                    total += weight
                    mass += weight * masses[node_to_component[v]]
                else:
                    capped_elsewhere = True
            if total > 0:
                return mass / total
            if capped_elsewhere:
                return 0.0
            unit = node_to_component[port]
            other_ports = {other: order for other, order in ports[unit].items() if other != port}
            return max(_unit_mass(generative_graph, units[unit], other_ports) - masses[unit], 0.0)

        def leaves(port):
            """Whether an open port continues outside this object (to a unit outside it, or by a transition of an enclosing object) instead of being capped here."""
            return any(float(data[_TRANSITION_NAME]) > 0 and (branch(v) is None or int(data[_EDGE_STOCHASTIC_ID_NAME]) not in inside) for v, data in out_edges.get(port, []))

        port_ends = {}
        ports_in_progress = set()

        def settle(port):
            """Mass one open port adds once the level has stopped, the caps in that mass, and the outside
            exits. The sampler still finishes the units it placed: a nested object a unit carries is
            grown, and so are the atoms that follow it when its exit leads nowhere else. Any other
            port is capped here or exposed."""
            if port in port_ends:
                return port_ends[port]
            mass = 0.0
            caps = 0.0
            exits = {}
            share = 0.0
            targets = growth_targets(port)
            if targets and port not in ports_in_progress:
                ports_in_progress.add(port)
                total = sum(weight for _v, weight in targets)
                indices = [states[state_of(v)] for v, _weight in targets]
                only_rides = all(not counted[index] for index in indices)
                for (v, weight), index in zip(targets, indices, strict=True):
                    if not (branch(v) in carried_children or only_rides):
                        continue
                    part = weight / total
                    share += part
                    mass += part * state_mass[index]
                    for created in (created_emitting[index], created_quiet[index]):
                        for next_port, multiplicity in created.items():
                            next_mass, next_caps, next_exits = settle(next_port)
                            mass += part * multiplicity * next_mass
                            caps += part * multiplicity * next_caps
                            for exit_port, count in next_exits.items():
                                exits[exit_port] = exits.get(exit_port, 0.0) + part * multiplicity * count
                ports_in_progress.discard(port)
            rest = 1.0 - share
            if rest > 1e-12:
                if leaves(port):
                    exits[port] = exits.get(port, 0.0) + rest
                else:
                    cap = rest * cap_mass(port)
                    mass += cap
                    caps += cap
            if port not in ports_in_progress:
                port_ends[port] = (mass, caps, exits)
            return mass, caps, exits

        # Pieces and nested objects that ride with a repeat unit are placed with it, whenever that is.
        riding = np.flatnonzero((counted == 0) & ~waits)
        placed_apart = np.setdiff1d(np.arange(n_states), riding)

        def stationary_frequencies(vector):
            """Long-run state frequencies of a chain that keeps growing, from the state mix it has reached.

            They are the stationary vector of the generation matrix, which is also what the
            sampler's growth of one open port at a time settles on. Each iterate keeps the chain
            as it stands next to its next generation (the same stationary vector), so it settles
            on a cycle of units too: whole generations alternate for ever there, and their average
            weighs a generation by its turn in the cycle instead of by the units in it. A piece
            that rides with a repeat unit is folded into that unit first: the sampler finishes
            every unit it placed, so a growing chain holds each such piece once per unit and not
            the smaller share of the pieces already placed at any one time."""
            folded = False
            reduced, current = matrix, vector
            if riding.size and placed_apart.size:
                among_riding = np.eye(riding.size) - matrix[np.ix_(riding, riding)]
                try:
                    onward = np.linalg.solve(among_riding, matrix[np.ix_(riding, placed_apart)])  # from a riding piece to the next states placed apart
                    start = vector[placed_apart] + vector[riding] @ onward
                    folded = bool(np.all(np.isfinite(onward))) and float(start.sum()) > 0
                except np.linalg.LinAlgError:
                    folded = False
                if folded:
                    reduced = matrix[np.ix_(placed_apart, placed_apart)] + matrix[np.ix_(placed_apart, riding)] @ onward
                    current = start / start.sum()
            for _ in range(_COUNT_LAW_STATIONARY_STEPS):
                grown = current @ reduced
                growth = grown.sum()
                if growth <= 0:
                    break
                following = grown + growth * current
                following /= following.sum()
                settled = float(np.abs(following - current).sum()) < 1e-13
                current = following
                if settled:
                    break
            if not folded:
                return current
            frequencies = np.zeros(n_states)
            frequencies[placed_apart] = current
            frequencies[riding] = np.linalg.solve(among_riding.T, current @ matrix[np.ix_(placed_apart, riding)])
            return frequencies

        def long_run_slope(v0):
            """Mass a further repeat unit adds on the path a start vector opens, caps included, and the
            caps in that mass, from the long-run state frequencies (the stationary vector of the
            generation matrix); 0 if nothing grows. The third value says whether the path keeps
            growing: one that dies out gives the frequencies of its short run."""
            if not n_states or v0.sum() <= 0:
                return 0.0, 0.0, False
            lasts = False
            frequency = np.zeros(n_states)
            vector = v0 / v0.sum()
            if waiting_state:
                # Waiting slows the chain down by the smallest firing rate: run it that many times longer first, by squaring.
                jump = matrix
                for _ in range(min(int(np.ceil(np.log2(200.0 / min(firing.values())))), 60)):
                    jump = jump @ jump
                    jump /= jump.max()
                ahead = vector @ jump
                vector = ahead / ahead.sum() if ahead.sum() > 0 else vector
            # Whole generations first: they shed one-time units, and a chain that dies out keeps the visits of its short run.
            for _ in range(200):
                frequency += vector
                vector = vector @ matrix
                total = vector.sum()
                if total <= 0:
                    break
                vector /= total
            else:
                # Each generation above is scaled to one, so a path that dies out by chance (a unit that
                # repeats or ends) never runs dry there. It keeps growing only if the states it reaches
                # hold a set that renews itself: a growth factor of one or more.
                reached = v0 > 0
                while True:
                    wider = reached | ((reached.astype(float) @ (matrix > 0)) > 0)
                    if np.array_equal(wider, reached):
                        break
                    reached = wider
                reached = np.flatnonzero(reached)
                lasts = float(np.max(np.abs(np.linalg.eigvals(matrix[np.ix_(reached, reached)])))) >= 1.0 - 1e-9
                frequency = stationary_frequencies(vector)
            per_unit = float(frequency @ counted)
            if per_unit <= 0:
                return 0.0, 0.0, False
            frequency = frequency / per_unit  # per repeat unit: pieces riding with one and waits are not units
            emitting_rate = {}
            quiet_rate = {}
            for index in range(n_states):
                for port, multiplicity in created_emitting[index].items():
                    emitting_rate[port] = emitting_rate.get(port, 0.0) + frequency[index] * multiplicity
                for port, multiplicity in created_quiet[index].items():
                    quiet_rate[port] = quiet_rate.get(port, 0.0) + frequency[index] * multiplicity
            emitting_total = sum(emitting_rate.values())
            frontier_growth = max(emitting_total - float(frequency.sum()), 0.0)  # every placed state and every wait uses up one open port
            path_slope = float(frequency @ state_mass)
            quiet_caps = sum(rate * cap_mass(port) for port, rate in quiet_rate.items() if not leaves(port))
            path_slope += quiet_caps
            frontier_caps = 0.0
            if emitting_total > 0:
                frontier_caps = frontier_growth * sum(rate / emitting_total * cap_mass(port) for port, rate in emitting_rate.items() if not leaves(port))
                path_slope += frontier_caps
            return path_slope, quiet_caps + frontier_caps, lasts

        doublings = [(matrix, np.eye(n_states))]  # (matrix^(2^k), sum of the lower powers)

        def skip_generations(v0, current, visits, target_units):
            """Jump whole generations by doubling while the generation after the jump still ends below the target (waits make generations place few units)."""
            while len(doublings) < 64 and float((v0 @ doublings[-1][1] + v0 @ doublings[-1][0]) @ counted) < target_units:
                power, partial = doublings[-1]
                doublings.append((power @ power, partial + power @ partial))
            for power, partial in reversed(doublings):
                jumped_visits = visits + current @ partial
                jumped = current @ power
                if float((jumped_visits + jumped) @ counted) < target_units:
                    current, visits = jumped, jumped_visits
            return current, visits

        def close(alternative, visits, open_ports):
            """Mass of a chain stopped with these state visits and open ports, the caps in that mass, and the ports it exposes outside the object."""
            open_ports = dict(open_ports)
            for index in np.nonzero(visits)[0]:
                for port, multiplicity in created_quiet[index].items():
                    open_ports[port] = open_ports.get(port, 0.0) + visits[index] * multiplicity
            for port, count in alternative["quiet"].items():
                open_ports[port] = open_ports.get(port, 0.0) + count
            mass = alternative["mass"] + float(visits @ state_mass)
            caps = 0.0
            exits = {}
            for port, count in open_ports.items():
                if count <= 0:
                    continue
                port_mass, port_caps, port_exits = settle(port)
                mass += count * port_mass
                caps += count * port_caps
                for exit_port, exit_count in port_exits.items():
                    exits[exit_port] = exits.get(exit_port, 0.0) + count * exit_count
            return mass, caps, exits

        def grow(alternative, targets):
            """Expected mass, the caps in it and the outside exits of a chain started at one alternative
            after each of ``targets`` repeat units (ascending), generation by generation from the
            ports it opens, each with whether the chain reaches that count."""
            v0 = start_vector(alternative)
            visits = np.zeros(n_states)
            pending = list(targets)
            results = []
            if not all(math.isfinite(target) for target in pending):
                # A law without a finite mean (a malformed one) asks for nothing that can be grown.
                return [(*close(alternative, visits, alternative["open"]), False)] * len(pending)
            idle = 0  # generations in a row that placed no repeat unit
            while pending and pending[0] <= 0:
                results.append((*close(alternative, visits, alternative["open"]), True))
                pending.pop(0)
            if not pending:
                return results
            current = v0.copy()
            previous_emissions = dict(alternative["open"])
            placed = 0.0
            if waiting_state:
                current, visits = skip_generations(v0, current, visits, pending[0])
                if visits.any():  # a jump is followed by a full generation, so the emissions before it are never read
                    placed, previous_emissions = float(visits @ counted), {}
            while pending:
                generation_total = float(current @ counted)  # repeat units placed in this generation
                idle = 0 if generation_total > 0 else idle + 1
                if current.sum() <= 1e-12 or idle > n_states:
                    # The chain has died out, or only moves between pieces that are no repeat units: it never reaches the remaining targets.
                    results.extend([(*close(alternative, visits, previous_emissions), False)] * len(pending))
                    break
                emissions = {}
                for index in np.nonzero(current)[0]:
                    for port, multiplicity in created_emitting[index].items():
                        emissions[port] = emissions.get(port, 0.0) + current[index] * multiplicity
                while pending and generation_total > 0 and placed + generation_total >= pending[0]:
                    fraction = min(max((pending[0] - placed) / generation_total, 0.0), 1.0)
                    open_ports = {port: (1.0 - fraction) * count for port, count in previous_emissions.items()}
                    for port, count in emissions.items():
                        open_ports[port] = open_ports.get(port, 0.0) + fraction * count
                    results.append((*close(alternative, visits + fraction * current, open_ports), True))
                    pending.pop(0)
                visits += current
                placed += generation_total
                previous_emissions = emissions
                current = current @ matrix
            return results

        # Slope: mass a further repeat unit adds. Each start alternative has its own long-run
        # frequencies; chains keep to the alternative they started at, so the slopes combine with
        # the start probabilities of the alternatives that grow.
        slopes = [long_run_slope(start_vector(alternative)) for alternative in starts]
        growing = [(alternative, path_slope, path_caps) for alternative, (path_slope, path_caps, _lasts) in zip(starts, slopes, strict=True) if path_slope > 0]
        growing_share = sum(alternative["share"] for alternative, _slope, _caps in growing)
        # A path that dies out holds no chain of the counts beyond its last unit (the sampler rejects
        # those chains), so where other paths keep growing, a further repeat unit is one of theirs.
        lasting = [(alternative, path_slope, path_caps) for alternative, (path_slope, path_caps, lasts) in zip(starts, slopes, strict=True) if path_slope > 0 and lasts]
        further = lasting if lasting and len(lasting) < len(growing) else growing
        further_share = sum(alternative["share"] for alternative, _slope, _caps in further) if further is lasting else growing_share
        slope = sum(alternative["share"] * path_slope for alternative, path_slope, _caps in further) / further_share if further_share > 0 else 0.0
        # The caps in the slope: the end groups a repeat unit brings along are no end groups of the chain.
        cap_slope = sum(alternative["share"] * path_caps for alternative, _slope, path_caps in further) / further_share if further_share > 0 else 0.0
        # Chains that cannot place a repeat unit are left out when others can: the sampler rejects them.
        paths = (
            [(alternative["share"] / growing_share, alternative) for alternative, _slope, _caps in growing]
            if growing_share > 0
            else [(alternative["share"], alternative) for alternative in starts]
        )

        def grows_in_single_file():
            """Whether one port grows at a time at this level. The estimate places a whole generation of
            units at once and the sampler one unit at a time: in single file the two build the same
            chain, so the estimated mass is exact at every count and not only in its long-run slope."""
            if waiting_state:
                return False
            reduced, fold = matrix, None
            if riding.size:
                if not placed_apart.size:
                    return False
                try:
                    fold = np.linalg.solve(np.eye(riding.size) - matrix[np.ix_(riding, riding)], matrix[np.ix_(riding, placed_apart)])
                except np.linalg.LinAlgError:
                    return False
                if not np.all(np.isfinite(fold)):
                    return False
                reduced = matrix[np.ix_(placed_apart, placed_apart)] + matrix[np.ix_(placed_apart, riding)] @ fold
            if np.any(reduced.sum(axis=1) > 1.0 + 1e-9):
                return False
            for _share, alternative in paths:
                first = start_vector(alternative)
                first = first[placed_apart] + (first[riding] @ fold if fold is not None else 0.0)
                if float(np.sum(first)) > 1.0 + 1e-9:
                    return False
            return True

        uncounted = np.flatnonzero(counted == 0)

        def start_mass(alternative):
            """Mass of the chain start: the initiator (a nested one with its whole mass) and the pieces
            placed before the first repeat unit, such as the linker after a nested initiator."""
            mass = alternative["mass"]
            if "state" in alternative or not uncounted.size:
                return mass
            entered = start_vector(alternative)[uncounted]
            if not entered.any():
                return mass
            try:
                # Visits of the states between the start and the first repeat unit.
                visits = np.linalg.solve((np.eye(uncounted.size) - matrix[np.ix_(uncounted, uncounted)]).T, entered)
            except np.linalg.LinAlgError:
                return mass
            return mass + float(visits @ state_mass[uncounted]) if np.all(np.isfinite(visits)) else mass

        fixed = {}  # repeat-unit count -> (chain mass minus count times slope, the end groups in it, outside exits, whether the chain reaches the count)

        def fixed_part(points):
            """Fixed part of the chain mass (mass minus count times slope), the end groups in it (the
            chain start and the caps beyond those a repeat unit brings along) and the outside exits,
            averaged over (count, probability) points, and whether the chain reaches all those counts."""
            missing = sorted({count for count, _weight in points} - fixed.keys())
            if missing:
                totals = [[0.0, 0.0, {}, True] for _ in missing]
                reaching = [[0.0, 0.0, {}, 0.0] for _ in missing]  # the same sums over the paths that reach the count, and their share
                for share, alternative in paths:
                    start = start_mass(alternative)
                    for total, kept, (mass, caps, exits, reached) in zip(totals, reaching, grow(alternative, missing), strict=True):
                        total[0] += share * mass
                        total[1] += share * (start + caps)
                        for port, count in exits.items():
                            total[2][port] = total[2].get(port, 0.0) + share * count
                        total[3] = total[3] and reached
                        if reached:
                            kept[0] += share * mass
                            kept[1] += share * (start + caps)
                            for port, count in exits.items():
                                kept[2][port] = kept[2].get(port, 0.0) + share * count
                            kept[3] += share
                for count, (mass, ends, exits, reached), kept in zip(missing, totals, reaching, strict=True):
                    if not reached and kept[3] > 0:
                        # A path that ends before this count holds no chain of it: the sampler rejects
                        # the chain, so the chains built at this count are those of the other paths.
                        mass, ends, exits, reached = kept[0] / kept[3], kept[1] / kept[3], {port: exposure / kept[3] for port, exposure in kept[2].items()}, True
                    fixed[count] = (mass - count * slope, ends - count * cap_slope, exits, reached)
            mean_fixed = 0.0
            mean_ends = 0.0
            mean_exits = {}
            all_reached = True
            for count, weight in points:
                point_fixed, point_ends, point_exits, reached = fixed[count]
                mean_fixed += weight * point_fixed
                mean_ends += weight * point_ends
                all_reached = all_reached and reached
                for port, exposure in point_exits.items():
                    mean_exits[port] = mean_exits.get(port, 0.0) + weight * exposure
            return mean_fixed, mean_ends, {port: count for port, count in mean_exits.items() if count > 0}, all_reached

        far_window = []  # first count of the window around the mean of the last fit pass

        def drawn_counts(law):
            """Smallest and largest repeat-unit count an instance of this object draws. A nested
            instance draws its target above the 1 g/mol floor of the nested budget, which leaves
            out the zero count of a law without end-group mass."""
            first, last = law._count_support()
            if parent_of.get(sto_id) is not None:
                bounds = law._count_bounds(1.0, None)
                if bounds is not None:
                    first = bounds[0]
            return first, last

        def mean_built_count(law):
            """Mean repeat units of the chains this object builds: the law's mean over the counts an
            instance draws, with a zero draw built as one repeat unit."""
            law_first = law._count_support()[0]
            first, last = drawn_counts(law)
            if first > last:
                return 1.0
            if first > law_first:
                return law._mean_count_at_least(int(first))
            return law.mean_count() + (float(law._distribution.pmf(0)) if first < 1 else 0.0)

        def law_points(law):
            """Repeat-unit counts an instance of this object draws from its bound count law, with
            their probabilities. A window at the smallest counts is exact; when the mean lies beyond
            it, a second window around the mean stands for the remaining probability (the fixed mass
            has settled into its cycle there). A zero draw is built as one repeat unit: the sampler's
            first unit is placed before any stop."""
            first, last = drawn_counts(law)
            if first > last:
                return [(1.0, 1.0)]
            first = int(first)
            drawable = float(law._distribution.sf(first - 1))
            centre = int(math.floor(law.mean_count()))
            near_last = first + _COUNT_LAW_FIT_WINDOW - 1
            far_first = max(centre - _COUNT_LAW_FIT_WINDOW // 2 + 1, first)
            # A mean that moved by a few counts keeps the window it had: its masses are already grown.
            if far_window and abs(far_first - far_window[0]) <= _COUNT_LAW_FIT_WINDOW // 8:
                far_first = far_window[0]
            far_window[:] = [far_first]
            far_last = far_first + _COUNT_LAW_FIT_WINDOW - 1
            if math.isfinite(last):
                near_last, far_last = min(near_last, int(last)), min(far_last, int(last))
            if far_first <= near_last + 1:
                counts = np.arange(first, max(near_last, far_last) + 1)
                weights = np.asarray(law._distribution.pmf(counts), dtype=float)
            else:
                near = np.arange(first, near_last + 1)
                far = np.arange(far_first, far_last + 1)
                near_weights = np.asarray(law._distribution.pmf(near), dtype=float)
                far_weights = np.asarray(law._distribution.pmf(far), dtype=float)
                far_weights = far_weights / far_weights.sum() if far_weights.sum() > 0 else np.full(far.size, 1.0 / far.size)
                counts = np.concatenate([near, far])
                weights = np.concatenate([near_weights, far_weights * max(drawable - near_weights.sum(), 0.0)])
            if not weights.sum() > 0:
                counts, weights = np.asarray([max(centre, first)]), np.asarray([1.0])
            weights = weights / weights.sum()
            points = {}
            for count, weight in zip(counts, weights, strict=True):
                if weight > 0:
                    built = max(float(count), 1.0)
                    points[built] = points.get(built, 0.0) + float(weight)
            return sorted(points.items())

        # Fixed mass: the chain mass minus count times slope, averaged over the counts the law
        # itself draws (for poisson they depend on the fixed mass, so the two are iterated). A mass
        # law stops at its mean mass, read as a count; like every chain it holds at least the one
        # repeat unit the sampler places before it can stop.
        distribution = distributions[sto_id] if sto_id < len(distributions) else None
        count_law = isinstance(distribution, CountLaw) and slope > 0
        mass_law = distribution is not None and not isinstance(distribution, CountLaw)
        # A nested instance draws its target above the 1 g/mol floor of the nested budget.
        law_mean = (distribution.mean_mw_above(1.0) if parent_of.get(sto_id) is not None else distribution.mean_mw()) if mass_law else None

        def fit(floor):
            """Fixed mass over the counts the law draws, iterated with the law it binds. With ``floor``
            a fixed mass below zero is read as zero. Returns the fixed mass, the end groups in it,
            the outside exits, whether the fit settled, whether the chain reaches every count used,
            and the estimate of the pass after the last one."""
            far_window.clear()
            # Start from the fixed mass of the shortest chains: it is cheap to grow and close to the
            # answer, so the costly growth up to the law's mean count is done once.
            fixed_mass, end_groups, exits, reached = fixed_part([(float(count), 1.0 / _COUNT_LAW_FIT_WINDOW) for count in range(1, _COUNT_LAW_FIT_WINDOW + 1)])
            if floor:
                fixed_mass = max(fixed_mass, 0.0)
            settled = False
            new_fixed = 0.0
            for attempt in range(_COUNT_LAW_FIT_PASSES):
                if count_law:
                    # The nested floor acts on reported masses during fitting just as it does when sampling.
                    groups, offset = (fixed_mass, 0.0) if floor else split(fixed_mass, end_groups)
                    distribution.bind_repeat_unit_mass(slope, groups, offset)
                    points = law_points(distribution)
                else:
                    count = (law_mean - fixed_mass) / slope
                    points = [(max(count, 1.0) if math.isfinite(count) else 1.0, 1.0)]
                new_fixed, new_groups, exits, reached = fixed_part(points)
                if floor:
                    new_fixed = max(new_fixed, 0.0)
                if abs(new_fixed - fixed_mass) < 1e-9 * max(1.0, abs(new_fixed)):
                    fixed_mass, end_groups, settled = new_fixed, new_groups, True
                    break
                # A fit that keeps moving is damped: plain iteration can cycle between two estimates.
                fixed_mass = new_fixed if attempt < 4 else 0.5 * (fixed_mass + new_fixed)
                end_groups = new_groups
            return fixed_mass, end_groups, exits, settled, reached, new_fixed

        def split(fixed_mass, end_groups):
            """End-group mass and sequence offset of a fixed mass. The end groups are a mass and never
            negative; a difference within roundoff is no offset (every repeat unit is drawn alike)."""
            end_groups = max(end_groups, 0.0)
            offset = fixed_mass - end_groups
            if abs(offset) <= 1e-9 * max(1.0, abs(fixed_mass), slope):
                return max(fixed_mass, 0.0), 0.0
            for _ in range(4):  # keep the sum the fixed mass itself where two floats allow it
                total = end_groups + offset
                if total == fixed_mass:
                    break
                offset = float(np.nextafter(offset, math.inf if total < fixed_mass else -math.inf))
            return end_groups, offset

        end = 0.0  # the fixed mass
        end_groups = 0.0
        sequence_split = False
        if slope > 0 and (count_law or mass_law):
            result = None
            if count_law and grows_in_single_file():
                # In single file the fixed mass is exact at every count, so it can be told apart into
                # the end groups and a sequence offset: what the repeat units of a chain weigh beyond
                # count times slope, because units alternate or the first one is drawn differently.
                # The offset has either sign and may take the fixed mass below zero. A fit that does
                # not settle, or a chain that dies out before its counts, has no such reading.
                result = fit(False)
                sequence_split = result[3] and result[4] and split(result[0], result[1])[1] != 0.0
            if not sequence_split:
                # Without an offset, and wherever the mass at a count is that of whole generations
                # (several growing ports do not place them in step), the fixed mass is kept as one
                # number, floored at zero.
                result = fit(True)
            end, end_groups, exits, settled, _reached, new_end = result
            if not settled:
                warnings.warn(CountLawFitNotConverged(end, new_end, str(distribution)), stacklevel=3)
        else:
            end, end_groups, exits, _reached = fixed_part([(0.0, 1.0)])
            end = max(end, 0.0)
        if count_law:
            end_group_mass, offset = split(end, end_groups) if sequence_split else (end, 0.0)
            distribution.bind_repeat_unit_mass(slope, end_group_mass, offset)
            # The law asks for no more than its end groups: no repeat unit on average, or a mean below them.
            if distribution.mean_count() == 0.0 or offset + distribution.mean_count() * slope < 0:
                warnings.warn(CountLawBelowEndGroups(end_group_mass, str(distribution)), stacklevel=3)
            bindings[sto_id] = (slope, end_group_mass)
            offsets[sto_id] = offset
            # One kind of object leaves the count stop: a Poisson object whose chains all start from one nested object
            # and whose repeat units hold no nested object. Its law is that of everything grown up to its level and
            # the nested initiator differs in mass from chain to chain, so it grows to the mass of its drawn count,
            # like an object with a mass law. Every other object stops on the count itself, with a nested initiator
            # too: a flory_schulz law is one of the object's own repeat units, chains that start from different
            # initiators (one of this level and a nested one, or two nested ones) share one count, and a nested
            # object in or as a repeat unit needs the count stop (the sampler places the atoms after it only on a
            # level that reached its count, and a mass target would cut the targets of nested repeat units).
            chain_starts = [start for (level, start), share in start_share.items() if level == sto_id and share > 0]
            grows_to_its_mass = isinstance(distribution, Poisson) and len(chain_starts) == 1 and chain_starts[0][0] == "child" and not (placed_children or carried_children)
            if not grows_to_its_mass:
                count_stopped.add(sto_id)
            # What a parent sees is the mass of the chains built, not the law's mean: they differ at small counts.
            mean_mass[sto_id] = distribution.mw_of_count(mean_built_count(distribution))
        elif isinstance(distribution, CountLaw):
            # No repeat unit can be placed: keep the counts in g/mol so the sampler reports the dead string itself.
            warnings.warn(CountLawUnresolved(str(distribution)), stacklevel=3)
            distribution.bind_repeat_unit_mass(1.0, 0.0)
            bindings[sto_id] = (1.0, 0.0)
            offsets[sto_id] = 0.0
            mean_mass[sto_id] = distribution.mean_mw()
        elif mass_law:
            # Below one repeat unit the built chain is the shortest one, heavier than the law's mean.
            mean_mass[sto_id] = max(law_mean, end + slope) if slope > 0 else law_mean
        else:
            mean_mass[sto_id] = end
        exposed[sto_id] = exits

    for sto_id in sorted(parent_of, key=depth, reverse=True):
        bind_object(sto_id)
    trees = {node: tuple(int(level) for level in level_tree(node) if level >= 0) for node in generative_graph}
    repeat_unit_nodes = frozenset(node for node in generative_graph if float(nodes[node]["init_weight"]) <= 0)
    return bindings, offsets, _CountedUnits(trees, carried, frozenset(uncounted_nodes), frozenset(count_stopped), repeat_unit_nodes)


class _HalfAtomBond:
    def __init__(self, atom_idx: int, node_idx: str, graph, stochastic_tracker, rng):
        self.atom_idx: int = atom_idx
        self.node_idx: str = node_idx
        self.weight: float = graph.nodes[node_idx]["gen_weight"]
        self.molar_amounts: float = graph.nodes[node_idx]["unit_molar_amounts"]
        self.gen_hierarchy: int = graph.nodes[node_idx]["gen_hierarchy"]
        self.stochastic_id: int = graph.nodes[node_idx]["stochastic_id_tree"][0]
        self.parent: int = graph.nodes[node_idx]["stochastic_id_tree"][1]
        self.marks_inverted: int = 0  # 1 when the owning unit instance was placed with its cis/trans marks inverted
        self._graph = graph

        self._mode_attr_map = {}
        self._mode_target_map = {}
        self._mode_target_molar_amounts_map = {}

        self._special_target = None
        special_target_list = []
        special_target_weight = []
        special_target_molar_amounts = []

        for u, v, d in graph.out_edges(node_idx, data=True):
            if not d["static"]:
                for k in _NON_STATIC_ATTR:
                    if d[k] > 0:
                        try:
                            self._mode_attr_map[k] += [d]
                        except KeyError:
                            self._mode_attr_map[k] = [d]
                        try:
                            self._mode_target_map[k] += [v]
                        except KeyError:
                            self._mode_target_map[k] = [v]
                        try:
                            self._mode_target_molar_amounts_map[k] += [graph.nodes[v]["unit_molar_amounts"]]
                        except KeyError:
                            self._mode_target_molar_amounts_map[k] = [graph.nodes[v]["unit_molar_amounts"]]

                if d[_TRANSITION_NAME] > 0:
                    target_stochastic_id = graph.nodes[v]["stochastic_id_tree"][0]
                    target_parents_stochastic_id = graph.nodes[v]["stochastic_id_tree"][1:]
                    # A forced entry is stamped with the first object it enters, which is not the
                    # target atom's own object when that object's repeat unit begins with a nested one.
                    entered_here = d.get(_EDGE_STOCHASTIC_ID_NAME) == target_stochastic_id or d.get(_TRANSITION_ROLE_NAME) == TransitionRole.FORCED_ENTRY
                    if self.stochastic_id in target_parents_stochastic_id and entered_here and target_stochastic_id != -1:
                        special_target_list += [(v, d)]
                        special_target_weight += [d[_TRANSITION_NAME]]
                        special_target_molar_amounts += [graph.nodes[v]["unit_molar_amounts"]]

        if len(special_target_weight) > 0:
            # The entered object's repeat units compete by weight times their molar
            # amount at that object's level (not at the parent's, which every candidate
            # shares), and an entry that lands inside a nested repeat unit competes on,
            # level by level, among that object's units.
            entered = {list(graph.nodes[v]["stochastic_id_tree"])[list(graph.nodes[v]["stochastic_id_tree"]).index(self.stochastic_id) - 1] for v, _d in special_target_list}
            if len(entered) == 1:
                weights = _level_target_weights(graph, [v for v, _d in special_target_list], special_target_weight, special_target_molar_amounts, entered.pop())
            else:
                weights = np.asarray(
                    [w * m[graph.nodes[v]["stochastic_id_tree"][0]] for w, (v, _d), m in zip(special_target_weight, special_target_list, special_target_molar_amounts)], dtype=float
                )
            chosen = stochastic_tracker.choose(
                rng,
                len(special_target_list),
                weights,
                "nested special-target selection",
            )
            self._special_target = special_target_list[chosen]

    def has_any_bonds(self):
        has_bonds = False
        for key in self._mode_attr_map:
            if len(self._mode_attr_map[key]) > 0:
                has_bonds = True
        return has_bonds

    def has_mode_bonds(self, mode):
        if mode not in self._mode_attr_map:
            return False
        return len(self._mode_attr_map[mode]) > 0

    @property
    def propagation_suitable(self):
        return self.has_mode_bonds(_PROPAGATION_NAME)

    def get_mode_bonds(self, mode):
        try:
            return self._mode_attr_map[mode], self._mode_target_map[mode], self._mode_target_molar_amounts_map[mode]
        except KeyError:
            return [], [], []

    def __str__(self):
        return f"HalfAtomBond({self.atom_idx}, {self.node_idx}, {self.weight}, {self._mode_attr_map}, {self._mode_target_map})"


class _StochasticObjectTracker:
    def __init__(
        self,
        sto_gen_id_distribution,
        rng=None,
        path_is_conditional=False,
        zero_support_is_unavoidable=False,
        counted_units=None,
    ):
        self._rng = rng
        # The rule that says which placed units are repeat units of which object (None without a count law).
        # An instance of a count-stopped object stops on its drawn count, not on the mass that count stands for.
        self._counted_units = counted_units
        self._sto_atom_id_target_units = {}
        self._sto_atom_id_placed_units = {}
        self._fresh_instances = []  # instances registered since the last placed unit was counted
        self._path_is_conditional = bool(path_is_conditional)
        # Immutable per attempt.  A conservative template analysis sets this
        # only when every allowed source is proven to reach zero support.  It
        # overrides sticky branch provenance so a branch shared by exclusively
        # dead routes cannot turn a fatal model error into futile retries.
        self._zero_support_is_unavoidable = bool(zero_support_is_unavoidable)
        # Stochastic **sto_gen_id** is the id of the stochastic object as found in the generative graph.
        # Stochastic **sto_atom_id** is the id of an instance of that particular stochastic gen id.
        # In most cases they are the same as we have exactly one instance for each stochastic object.
        # However, with nested stochastic objects that is not the case.
        # Consider a linear polymer, where each back-bone monomer has a stochastic side arm like {[] [<]CC({[<] [<]NN[>] [>]}[H])CC[>] []}
        # From the outer stochastic object we only have one instance. And every "C" has the same `sto_gen_id` and `sto_atom_id` of 0.
        # But each monomer spawns a new instance of the inner stochastic object. So every "N" has the sto_gen_id of 1, but every monomer has a different stochastic atom id and counting
        self._stochastic_gen_id_to_atom_id = {}
        self._stochastic_atom_id_to_gen_id = OrderedDict()
        # {sto_gen_id: distribution}, deserialized once by the EnsembleCreator and only read here.
        # Its count laws are already bound to their masses (_bind_count_laws).
        self._sto_gen_id_distribution = sto_gen_id_distribution
        self._sto_atom_id_actual_molw = OrderedDict()
        self._sto_atom_id_expected_molw = OrderedDict()
        self._terminated_sto_atom_ids = set()
        self.parent_map = {}
        self._parent_molw = {}

    @property
    def sto_atom_id_expected_molw(self):
        return self._sto_atom_id_expected_molw

    @property
    def sto_atom_id_actual_molw(self):
        return self._sto_atom_id_actual_molw

    @property
    def path_is_conditional(self):
        return self._path_is_conditional

    @property
    def zero_support_is_unavoidable(self):
        return self._zero_support_is_unavoidable

    def mark_path_conditional(self):
        """Make later sampling dead ends eligible for chain-local rejection."""
        self._path_is_conditional = True

    def normalized_probabilities(self, weights, context, *, record_branch=True):
        """Normalize one draw and retain whether this attempt branched.

        A zero-weight decision on a provably all-dead template is always a
        fatal model error.  Otherwise, once a multi-way draw or committed
        growth makes the current state path-dependent, the same condition
        rejects only this chain.  Observational callers may disable branch
        recording while preserving the current path's classification.
        """
        try:
            probabilities = _normalized_probabilities(weights, context)
        except AllZeroSamplingWeights as error:
            if self._zero_support_is_unavoidable:
                raise
            if self._path_is_conditional:
                raise DeadSamplingPath(context) from error
            raise

        if record_branch and not self._path_is_conditional and np.count_nonzero(probabilities > 0.0) > 1:
            self._path_is_conditional = True
        return probabilities

    def choose(self, rng, n_candidates, weights, context):
        """Draw one index among ``n_candidates`` weighted by ``weights``."""
        probabilities = self.normalized_probabilities(weights, context)
        return rng.choice(n_candidates, p=probabilities)

    def has_sto_gen_id_unterminated_sto_ids(self, sto_gen_id: int):
        if sto_gen_id not in self._stochastic_gen_id_to_atom_id:
            return False
        found = False
        for sto_atom_id in self._stochastic_gen_id_to_atom_id[sto_gen_id]:
            if not self.is_terminated(sto_atom_id):
                found = True
                break
        return found

    def register_new_atom_instance(self, sto_gen_id, old_atom_id, parent_expected_molw=None, is_nested_parent=False):
        if sto_gen_id > 0:
            if not self._is_sto_gen_id_known(sto_gen_id):
                raise RuntimeError("You cannot register the an already known atomic instance as new. Please report on github.")

        try:
            new_sto_atom_id = max(self._stochastic_atom_id_to_gen_id) + 1
        except ValueError:
            new_sto_atom_id = 0

        self._stochastic_atom_id_to_gen_id[new_sto_atom_id] = sto_gen_id
        try:
            self._stochastic_gen_id_to_atom_id[sto_gen_id].add(new_sto_atom_id)
        except KeyError:
            self._stochastic_gen_id_to_atom_id[sto_gen_id] = {new_sto_atom_id}
        if self._counted_units is not None:
            self._fresh_instances.append(new_sto_atom_id)

        if sto_gen_id >= 0:
            if parent_expected_molw is not None:
                try:
                    if self._stops_on_count(sto_gen_id):
                        new_molw = self._draw_count_target(new_sto_atom_id, sto_gen_id, lower=1.0, upper=parent_expected_molw)
                    else:
                        new_molw = self._sto_gen_id_distribution[sto_gen_id].draw_mw(self._rng, lower=1.0, upper=parent_expected_molw)
                except EmptyTruncatedDistributionSupport as error:
                    if self._zero_support_is_unavoidable:
                        # Mirror normalized_probabilities: on a provably
                        # all-dead template the empty support is a model
                        # error, not per-chain budget luck.
                        raise AllZeroSamplingWeights("nested molecular-weight draw (empty truncated support)") from error
                    raise
            elif self._stops_on_count(sto_gen_id):
                new_molw = self._draw_count_target(new_sto_atom_id, sto_gen_id)
            else:
                new_molw = self._sto_gen_id_distribution[sto_gen_id].draw_mw(self._rng)
                if new_molw < 0:
                    # A negative target is meaningless and, stored as-is, would
                    # collide with the -1 "no real target" sentinel in the
                    # crossing detector so the chain would grow without a
                    # termination check; redraw conditioned on a positive
                    # target. An exact 0 stays: it is a valid lower-bound
                    # target (e.g. uniform(0,0), poisson) and terminates at the
                    # earliest molecular boundary the architecture can form.
                    new_molw = self._sto_gen_id_distribution[sto_gen_id].draw_mw(self._rng, lower=1.0)
            self._sto_atom_id_expected_molw[new_sto_atom_id] = new_molw
        else:
            self._sto_atom_id_expected_molw[new_sto_atom_id] = -1
        try:
            self._sto_atom_id_actual_molw[new_sto_atom_id] = self._parent_molw[sto_gen_id]
        except KeyError:
            self._sto_atom_id_actual_molw[new_sto_atom_id] = 0

        if is_nested_parent:
            self.parent_map[new_sto_atom_id] = [old_atom_id]

        return new_sto_atom_id

    def register_parent_atom_instances(self, sto_gen_id, old_atom_id: int, parent_sto_id_list: list[int], reuse_existing: bool = True):
        # reuse_existing=False registers a fresh instance chain even when
        # unterminated instances of the same gen ids exist (used by the -1
        # global transitions, whose arms are independent by design).
        parent_list = []

        for parent_sto_id in reversed(parent_sto_id_list):
            if parent_sto_id >= 0:
                parent_atom_id = None
                if reuse_existing and parent_sto_id in self._stochastic_gen_id_to_atom_id:
                    for existing_parent_atom_id in self._stochastic_gen_id_to_atom_id[parent_sto_id]:
                        if not self.is_terminated(existing_parent_atom_id):
                            parent_atom_id = existing_parent_atom_id
                            break
                if parent_atom_id is None:
                    if len(parent_list) > 0:
                        parent_expected_molw = self._nested_budget(parent_list[len(parent_list) - 1])
                        parent_atom_id = self.register_new_atom_instance(parent_sto_id, old_atom_id, parent_expected_molw, False)
                    else:
                        parent_atom_id = self.register_new_atom_instance(parent_sto_id, old_atom_id, None, False)
                parent_list.append(parent_atom_id)

        new_sto_atom_id = None

        if reuse_existing and sto_gen_id in self._stochastic_gen_id_to_atom_id:
            for a in self._stochastic_gen_id_to_atom_id[sto_gen_id]:
                if not self.is_terminated(a):
                    new_sto_atom_id = a
                    break
        if new_sto_atom_id is None:
            if len(parent_list) > 0:
                parent_expected_molw = self._nested_budget(parent_list[len(parent_list) - 1])
                new_sto_atom_id = self.register_new_atom_instance(sto_gen_id, old_atom_id, parent_expected_molw, False)
            else:
                new_sto_atom_id = self.register_new_atom_instance(sto_gen_id, old_atom_id, None, False)
        if len(parent_list) > 0:
            self.parent_map[new_sto_atom_id] = parent_list
            # Ancestors materialized implicitly above (growth entering a deeply
            # nested unit directly) need their own chains recorded: without
            # them add_molw never credits the outer levels and
            # pending-termination finalization treats the intermediate as
            # parentless, firing its continuation at the wrong level.
            for k, ancestor_id in enumerate(parent_list):
                if k > 0 and ancestor_id not in self.parent_map:
                    self.parent_map[ancestor_id] = parent_list[:k]

        return new_sto_atom_id, parent_list

    def add_molw(self, sto_atom_id, atomic_num, total_atom_bonds, stochastic_id_tree, num_explicit_h=-1, charge=0, aromatic=False, isotope=0):
        # A bracket atom that wrote its H count (e.g. [nH]) fixes num_H exactly;
        # other atoms infer it from the charge- and aromaticity-aware valence so
        # the tracked MW matches the RDKit molecule ([NH3+] binds more hydrogens
        # than the neutral valence implies, thiophene sulfur binds none).
        num_H = _infer_hydrogen_count(atomic_num, charge, total_atom_bonds, num_explicit_h, aromatic)
        added_mass = atom_mass(atomic_num, isotope) + num_H * atomic_masses.get(1)
        self._sto_atom_id_actual_molw[sto_atom_id] += added_mass

        # Ancestors are credited the exact same mass as the instance itself: an
        # asymmetric (unclamped) hydrogen term here subtracted phantom mass from
        # every ancestor of over-coordinated atoms, so parents overshot their
        # target before should_terminate fired.
        if self.parent_map.get(sto_atom_id):
            for parent_sto_atom_id in self.parent_map.get(sto_atom_id):
                self._sto_atom_id_actual_molw[parent_sto_atom_id] += added_mass
        return num_H

    def credit_hydrogen_delta(self, sto_atom_id, delta_h):
        """Adjust an instance's tracked mass when a realized bond changes an
        atom's hydrogen count (owner and ancestors move together, mirroring
        add_molw)."""
        if not delta_h:
            return
        mass = delta_h * atomic_masses.get(1)
        self._sto_atom_id_actual_molw[sto_atom_id] += mass
        for parent_sto_atom_id in self.parent_map.get(sto_atom_id, []):
            self._sto_atom_id_actual_molw[parent_sto_atom_id] += mass

    def _stops_on_count(self, sto_gen_id):
        return self._counted_units is not None and sto_gen_id in self._counted_units.count_stopped

    def _draw_count_target(self, sto_atom_id, sto_gen_id, lower=None, upper=None):
        """Draw the repeat-unit count of a new instance of a count law, keep it as the stop
        target, and return the molecular weight it stands for (the budget of nested objects)."""
        distribution = self._sto_gen_id_distribution[sto_gen_id]
        count = distribution.draw_count(self._rng, lower=lower, upper=upper)
        self._sto_atom_id_target_units[sto_atom_id] = count
        self._sto_atom_id_placed_units.setdefault(sto_atom_id, 0)
        # A zero draw is built as one repeat unit (the first unit is placed before any stop),
        # so that unit's nested objects need the budget of one unit, not of none.
        return distribution.mw_of_count(max(count, 1.0))

    def target_units(self, sto_atom_id):
        """Repeat units the instance was drawn to hold, or None if it stops on its mass."""
        return self._sto_atom_id_target_units.get(sto_atom_id)

    def placed_units(self, sto_atom_id):
        return self._sto_atom_id_placed_units.get(sto_atom_id, 0)

    def _nested_budget(self, parent_sto_atom_id):
        """Upper end of the target a nested instance may draw. Under a parent that stops on its
        mass it is that mass target. A parent that stops on a repeat-unit count sets no limit:
        its size is the count, and the mass the count stands for is a mean over chains, so
        cutting each nested draw at it would shorten the nested objects of short parents."""
        if parent_sto_atom_id in self._sto_atom_id_target_units:
            return math.inf
        return self._sto_atom_id_expected_molw.get(parent_sto_atom_id)

    def count_placed_unit(self, target_node, owner_sto_atom_id, starts_chain=False):
        """Credit the unit just placed (entered at ``target_node``, owned by ``owner_sto_atom_id``)
        to the instances it is one repeat unit of. It is a unit of its owner unless it is a piece
        that rides with one. A nested object is one repeat unit of its parent when the placement
        created its instance: growth that reaches a live instance again (a second arm) adds to
        that instance and is no further unit of the parent. The unit a chain starts at counts only
        when it is a repeat unit; the objects around a nested initiator are not credited."""
        counted = self._counted_units
        if counted is None:
            return
        fresh, self._fresh_instances = set(self._fresh_instances), []
        tree = counted.trees[target_node]
        if not tree:
            return
        if starts_chain:
            if target_node in counted.repeat_unit_nodes and target_node not in counted.uncounted_nodes:
                self._sto_atom_id_placed_units[owner_sto_atom_id] = self._sto_atom_id_placed_units.get(owner_sto_atom_id, 0) + 1
            return
        instance_of = {self._stochastic_atom_id_to_gen_id[instance]: instance for instance in (*self.parent_map.get(owner_sto_atom_id, []), owner_sto_atom_id)}
        for position, sto_id in enumerate(tree):
            instance = instance_of.get(sto_id)
            if instance is None:
                continue
            if position == 0:
                is_unit = target_node not in counted.uncounted_nodes
            else:
                child = tree[position - 1]
                is_unit = instance_of.get(child) in fresh and child not in counted.carried.get(sto_id, ())
            if is_unit:
                self._sto_atom_id_placed_units[instance] = self._sto_atom_id_placed_units.get(instance, 0) + 1

    def reached_count(self, sto_atom_id):
        """Whether an instance that stops on a repeat-unit count holds that many units (None if it stops on its mass)."""
        target_units = self._sto_atom_id_target_units.get(sto_atom_id)
        if target_units is None:
            return None
        return self._sto_atom_id_placed_units.get(sto_atom_id, 0) >= target_units

    def below_target(self, sto_atom_id):
        """Whether the instance stopped short of what was drawn for it: of its count for a count law, else of its mass."""
        reached = self.reached_count(sto_atom_id)
        if reached is not None:
            return not reached
        return self._sto_atom_id_actual_molw[sto_atom_id] < self._sto_atom_id_expected_molw[sto_atom_id]

    def should_terminate(self, sto_atom_id, avg_termination_weight=0.0):
        condition = self._sto_atom_id_actual_molw[sto_atom_id] >= self._sto_atom_id_expected_molw[sto_atom_id] - avg_termination_weight
        return condition
        # return self.add_molw(sto_atom_id, 0, 0, 0, None)

    def _is_sto_gen_id_known(self, sto_gen_id):
        return sto_gen_id in self._sto_gen_id_distribution

    def is_terminated(self, sto_atom_id):
        if sto_atom_id not in self._stochastic_atom_id_to_gen_id:
            raise ValueError("Unknown atom id. it cannot be terminated")
        return sto_atom_id in self._terminated_sto_atom_ids

    def terminate(self, sto_atom_id):
        if self.is_terminated(sto_atom_id):
            raise RuntimeError("You cannot terminate an already terminated stochastic ID. This is a bug, please report on github.")
        try:
            self._parent_molw[self._stochastic_atom_id_to_gen_id[sto_atom_id]] = 0
        except KeyError:
            pass
        self._terminated_sto_atom_ids.add(sto_atom_id)

    def draw_mw(self, sto_gen_id, sto_atom_id=None, rng=None) -> None | float:
        if sto_gen_id is None:
            sto_gen_id = self._stochastic_atom_id_to_sto_gen_id[sto_atom_id]

        return self._sto_gen_id_distribution[sto_gen_id].draw_mw(rng)

    def get_unterminated_sto_atom_ids(self):
        unterminated_sto_atom_ids = []

        for sto_atom_id in reversed(self._stochastic_atom_id_to_gen_id):
            if sto_atom_id not in self._terminated_sto_atom_ids:
                unterminated_sto_atom_ids += [sto_atom_id]

        return unterminated_sto_atom_ids


def _edge_ids(graph):
    """Edge identities of ``graph``, orientation-free for undirected graphs."""
    edges = graph.edges(keys=True) if graph.is_multigraph() else graph.edges
    if graph.is_directed():
        return set(edges)
    return {(frozenset(edge[:2]), *edge[2:]) for edge in edges}


def _graphs_equal(left, right, active):
    """Structural graph equality with array-aware attribute comparison."""
    if left.is_directed() != right.is_directed() or left.is_multigraph() != right.is_multigraph():
        return False
    if set(left.nodes) != set(right.nodes) or not _graph_aware_equal(left.graph, right.graph, active):
        return False
    if not all(_graph_aware_equal(left.nodes[node], right.nodes[node], active) for node in left.nodes):
        return False
    if _edge_ids(left) != _edge_ids(right):
        return False
    edges = left.edges(keys=True) if left.is_multigraph() else left.edges
    return all(_graph_aware_equal(left.edges[edge], right.edges[edge], active) for edge in edges)


def _array_equal(left, right, active):
    """Value equality of two NumPy arrays (0-d for scalars). Object arrays
    compare element-wise through :func:`_graph_aware_equal`; structured data
    compares only with structured data of the same dtype, field by field when
    a field holds Python objects; types NumPy cannot compare are unequal
    instead of raising."""
    if left.shape != right.shape:
        return False
    if left.dtype.names is not None or right.dtype.names is not None:
        # Structured data equals structured data of the same dtype only; an
        # object array holding the same tuples is a different representation.
        if left.dtype != right.dtype:
            return False
        if left.dtype.hasobject:
            return all(_array_equal(left[name], right[name], active) for name in left.dtype.names)
        return bool(np.array_equal(left, right))
    if left.dtype.kind == "O" or right.dtype.kind == "O":
        # tolist() yields Python objects, except for scalar types without a
        # Python equivalent (longdouble), which _graph_aware_equal settles
        # directly against a plain value instead of coming back here.
        return _graph_aware_equal(left.tolist(), right.tolist(), active)
    try:
        return bool(np.array_equal(left, right))
    except Exception:
        return False


def _masked_equal(left, right, active):
    """Masked arrays compare by mask and by the values that are not masked,
    field by field for structured data; an array without a mask counts as
    unmasked everywhere, and values hidden under matching masks are ignored."""
    try:
        left, right = np.ma.asarray(left), np.ma.asarray(right)
        left_mask, right_mask = np.ma.getmaskarray(left), np.ma.getmaskarray(right)
    except Exception:
        return False
    if left.shape != right.shape:
        return False
    if left.dtype.names is not None or right.dtype.names is not None:
        return left.dtype == right.dtype and all(_masked_equal(left[name], right[name], active) for name in left.dtype.names)
    if not np.array_equal(left_mask, right_mask):
        return False
    kept = ~left_mask
    return _array_equal(np.ma.getdata(left)[kept], np.ma.getdata(right)[kept], active)


def _comparison_result(left, right):
    """``left == right`` as a bool, best effort: a comparison that raises, or
    that yields anything but a boolean (an array, when NumPy broadcasts a
    scalar against a sequence), means unequal."""
    try:
        result = left == right
    except Exception:
        return False
    return bool(result) if isinstance(result, (bool, np.bool_)) else False


def _is_collection(value):
    return isinstance(value, Collection) and not isinstance(value, (str, bytes, bytearray, np.ndarray))


_RECURSIVE_TYPES = (dict, list, tuple, deque, np.ndarray, nx.Graph)


def _graph_aware_equal(left, right, active=None):
    """Structural equality for the metadata types :class:`EnsembleData`
    supports (see its docstring); other objects compare best effort.
    ``active`` holds the pairs of containers being compared up the call
    chain, so metadata that refers back to itself compares unequal instead
    of recursing, while a structure that merely shares references compares
    normally. Keep dict and sequence traversal in this frame with explicit
    loops: recursive generators add a frame per level, and on Python 3.10
    their ``all()`` calls also count toward the recursion limit. For dicts
    and sequences, this direct recursion leaves more headroom than the deep
    copy into a unit subgraph. Object arrays and structured arrays with
    object fields still use additional recursive helper calls and may reach
    the recursion limit before the deep copy does."""
    if left is right:
        return True
    if active is None:
        active = set()
    pair = None
    if isinstance(left, _RECURSIVE_TYPES) and isinstance(right, _RECURSIVE_TYPES):
        pair = (id(left), id(right))
        if pair in active:
            return False
        active.add(pair)
    try:
        if isinstance(left, nx.Graph) or isinstance(right, nx.Graph):
            return isinstance(left, nx.Graph) and isinstance(right, nx.Graph) and _graphs_equal(left, right, active)
        if isinstance(left, dict) and isinstance(right, dict):
            if left.keys() != right.keys():
                return False
            for key in left:
                if not _graph_aware_equal(left[key], right[key], active):
                    return False
            return True
        if isinstance(left, (list, tuple, deque)) and isinstance(right, (list, tuple, deque)):
            if len(left) != len(right):
                return False
            for a, b in zip(left, right, strict=True):
                if not _graph_aware_equal(a, b, active):
                    return False
            return True
        if _is_collection(left) != _is_collection(right):
            # A collection never equals a scalar or an array; NumPy would broadcast.
            return False
        if isinstance(left, np.ma.MaskedArray) or isinstance(right, np.ma.MaskedArray):
            return _masked_equal(left, right, active)
        if isinstance(left, np.ndarray) or isinstance(right, np.ndarray) or (isinstance(left, np.generic) and isinstance(right, np.generic)):
            try:
                arrays = np.asarray(left), np.asarray(right)
            except Exception:
                return False
            return _array_equal(*arrays, active)
        # A NumPy scalar against a plain value, or any other pair of objects: their
        # own comparison, guarded, so an ambiguous comparison means unequal.
        return _comparison_result(left, right)
    finally:
        if pair is not None:
            active.discard(pair)


@dataclass
class EnsembleData:
    """
    Full result of :meth:`EnsembleCreator.create_ensemble` with ``ensemble_info=True``.

    ``chains`` and ``sequences`` follow the requested ``output_format``; the
    ensemble aggregates are template-level and format-independent. ``units``
    maps each derived unit_id (see :func:`g2rins.derive_unit_labels`) to
    ``{"psmiles", "g2rins", "subgraph", "count"}``, ordered by unit role and
    number, where ``subgraph`` is a detached copy of the unit's static
    subgraph of the creator's private copy of the generative graph: original
    node ids, static edges only (multigraph keys kept), nodes in derivation
    order and edges in template order, node data as the creator holds it
    (``atomic_num`` as ``int``, the placeholder flag on every node, no derived
    export fields) plus ``unit_id`` stamped on the copy's nodes, and no
    graph-level attributes. ``bonds`` is a list of undirected linkage records
    ``{"labels": ["I0.1", "R0.1"], "nodes": [id, id], "count": n}``:
    ``labels`` endpoints are ``"<unit_id>.<bond_id>"`` strings (parse with
    ``endpoint.rsplit(".", 1)``) sorted so the same linkage always prints
    identically, and ``nodes`` holds the generative-graph node ids of the
    same two connection atoms, aligned with ``labels``. Labels survive a
    fresh parse of the same string; node ids are only valid for this parsed
    graph.

    ``subgraph`` values are networkx graphs, so a unit record is not JSON
    serializable as is: use ``json_file``, or ``nx.node_link_data(subgraph,
    edges="edges")``. Their node and edge data are deep copies, so every
    template node and edge attribute must be deep-copyable when ensemble
    information is requested (it must already be JSON-safe for ``json_file``).

    ``==`` is structural, and tested, for these metadata types: ``None``,
    ``bool``, ``int``, ``float`` (NaN unequal unless the same object),
    ``str`` and ``bytes``; NumPy scalars and arrays of numeric, boolean,
    string, object and structured dtypes, structured data only against
    structured data of the same dtype, and masked arrays by mask and
    unmasked values; ``dict`` with structurally compared values; ``list``,
    ``tuple`` and ``deque`` element-wise; networkx graphs by structure. A
    collection never equals a scalar, there is no ``equal_nan``, and
    metadata that refers back to itself compares unequal. Any other object
    compares best effort: equal when it is the same object, otherwise by its
    own ``==``, where a comparison that raises or is ambiguous means unequal;
    no structural semantics are promised for such objects.

    Each unit's pSMILES has one mapped star ``[*:n]`` per template bond_id.
    Internal split-atom placeholders with no bond_id are omitted. A star bonds
    at the order its site's junctions have in the chains, so ``[<]=CC=[>]``
    renders as ``[*:1]=CC=[*:2]``, and never aromatically. Where a descriptor
    written without a bond symbol meets partners of different orders, no one
    order fits every chain and the star bonds singly.

    A sequence fragment marks its split sites, not every connection site. A
    split site whose connection the sampler recorded carries a mapped stub
    ``[*:n]``, whose map number identifies a sampled connection, not the
    template bond_id used in unit pSMILES; in molecule graphs such a stub
    carries ``is_connector_placeholder=False`` and an explicit ``connection``
    attribute, retains the far-side ``origin_idx``, and is neutral and
    non-aromatic with no explicit hydrogen count or sampling bookkeeping copied
    from that atom, and its bond to the fragment is never aromatic. Any other
    split site keeps its placeholder as an unmapped ``*`` with
    ``is_connector_placeholder=True`` and no ``connection``, so an interior
    split unit is not rendered as a complete small molecule.

    A connection atom carrying a single descriptor has no split-atom placeholder,
    but can still receive a mapped stub when the sampler records a connection
    (for example, ``CO[>]`` can appear as ``CO[*:1]``). Fragment masses do not
    sum to the chain mass, because each fragment is hydrogen-capped when read
    in isolation. Use ``chains`` for composition and mass.
    """

    chains: list
    units: dict
    bonds: list
    sequences: list
    mol_weights: dict
    distributions: dict

    def __eq__(self, other):
        # Unit subgraphs (and molecule-graph chains or sequences) are graph
        # objects; two ensembles with the same content compare equal.
        if not isinstance(other, EnsembleData):
            return NotImplemented
        return all(_graph_aware_equal(getattr(self, name), getattr(other, name)) for name in ("chains", "units", "bonds", "sequences", "mol_weights", "distributions"))


def _bond_endpoint_sort_key(endpoint):
    unit_id, bond_id = endpoint.rsplit(".", 1)
    return unit_id[0], int(unit_id[1:]), int(bond_id)


def _bond_records(bond_counts, origin_endpoint, origin_node):
    """
    Undirected linkage records from the growth-direction ``bond_counts``
    (origin_idx pairs): both orientations of a chemical linkage merge into one
    record with summed counts. Endpoint labels are sorted by (unit role, unit
    number, bond id); ``nodes`` carries the generative-graph node key of each
    endpoint in the same order (``origin_node`` maps the sampler's string
    provenance back to the template key, which need not be a string).
    """
    merged = {}
    for (origin_u, origin_v), count in bond_counts.items():
        pair = tuple(
            sorted(
                ((origin_endpoint[origin_u], origin_u), (origin_endpoint[origin_v], origin_v)),
                key=lambda endpoint: _bond_endpoint_sort_key(endpoint[0]),
            )
        )
        merged[pair] = merged.get(pair, 0) + count
    return [
        {"labels": [label for label, _node in pair], "nodes": [origin_node[origin] for _label, origin in pair], "count": count}
        for pair, count in sorted(merged.items(), key=lambda item: tuple(_bond_endpoint_sort_key(label) for label, _node in item[0]))
    ]


_CHIRAL_NEIGHBORS_NAME = "chiral_neighbors"
_CIS_TRANS_FROM_NAME = "cis_trans_from"
# Which placed unit an atom belongs to, and which atom of that unit it is. Together they name the atom in stereo references.
_UNIT_INDEX_NAME = "unit_index"
_UNIT_ATOM_NAME = "unit_atom"
# A sequence stub or a unit star has no unit: it is named by this tag and its connection index.
_CONNECTION_NAME = "connection"
_IMPLICIT_NEIGHBOR = "implicit"
# Sampler bookkeeping of a chiral atom: {written position: index in chiral_neighbors}.
_CHIRAL_SLOT_NAME = "chiral_slot"
# Sampler bookkeeping of a connector placeholder: the atom its connector reached.
_REALIZED_PARTNER_NAME = "realized_partner"


def _holds_hydrogen_and_lone_pair(generative_graph, node):
    """
    True for an atom with two written neighbors that binds exactly one hydrogen when both are bonded.

    Such an atom has a lone pair at its fourth position (the phosphorus of a secondary phosphine, C[P@H]C). With
    two hydrogens (C[C@H]C read by valence) or none, the two neighbors leave nothing for a mark to tell apart.
    """
    node_data = generative_graph.nodes[node]
    order_at = dict.fromkeys(node_data.get(_CHIRAL_UNPAIRED_RANKS_NAME, ()), 1)
    for own, edges in ((0, generative_graph.out_edges(node, data=True)), (1, generative_graph.in_edges(node, data=True))):
        for _u, _v, data in edges:
            if data.get(_BOND_TYPE_NAME, 1) != 0:
                order_at[data.get(_CHIRAL_NEIGHBOR_RANK_NAME, [0, 0])[own]] = data.get(_BOND_TYPE_NAME, 1)
    if len(order_at) != 2:
        return False
    return _infer_hydrogen_count(node_data["atomic_num"], node_data.get("charge", 0), sum(order_at.values()), -1, node_data.get(_AROMATIC_NAME, False)) == 1


def _chiral_neighbor_slots(generative_graph, node):
    """
    Slots of a chiral template atom: ``({written position: index}, neighbors)``.

    ``neighbors`` is the atom's neighbor list in writing order with every
    position still empty (None). The position of a connector that has no
    partner in the string (chiral_unpaired_ranks of the template) is in the
    list and stays empty: it holds a hydrogen. A tetrahedral atom with three
    positions holds a hydrogen or lone pair at a fourth one, which is filled
    with the implicit marker: right after the preceding atom, where a
    bracket H or lone pair is read. An atom with two positions that binds
    one hydrogen (the phosphorus of a secondary phosphine, C[P@H]C) holds
    the hydrogen there and a lone pair at the fourth position, which is
    left out of the list: three listed neighbors are read with the lone
    pair last. Association bonds are not neighbors.
    """
    unpaired = set(generative_graph.nodes[node].get(_CHIRAL_UNPAIRED_RANKS_NAME, ()))
    positions = set()
    for own, edges in ((0, generative_graph.out_edges(node, data=True)), (1, generative_graph.in_edges(node, data=True))):
        for _u, _v, data in edges:
            if data.get(_BOND_TYPE_NAME, 1) != 0:
                positions.add(data.get(_CHIRAL_NEIGHBOR_RANK_NAME, [0, 0])[own])
    order = sorted(positions | unpaired)
    neighbors = [None] * len(order)
    index = {rank: place for place, rank in enumerate(order)}
    if len(order) == 3 or _holds_hydrogen_and_lone_pair(generative_graph, node):
        place = 1 if order[0] == 0 else 0
        neighbors.insert(place, _IMPLICIT_NEIGHBOR)
        index = {rank: at + (at >= place) for rank, at in index.items()}
    return {rank: index[rank] for rank in sorted(positions)}, neighbors


def _check_chiral_positions(generative_graph):
    """
    Refuse a chiral atom whose neighbor order cannot be read.

    Every chiral atom carries chiral_unpaired_ranks, the written positions of its connectors without a partner (an
    empty list when it has none). A graph written before that attribute existed kept those positions nowhere, and kept
    the position of a split-atom connector on the junction bonds of its placeholder. Such a graph is refused and has
    to be rebuilt from its G2RINS string. So is a graph in which a placeholder of a chiral atom carries a position on a
    junction bond: that position stands on the bond between the atom and the placeholder only.

    Also refused: two static neighbors at the same written position, connector placeholders included (a graph made
    without positions, or two connectors written at one position: each placeholder is a bonding site of its own and
    a chiral atom takes one neighbor per position), and a chirality class that does not fit the number of written
    neighbors of the atom.
    """
    for node, node_data in generative_graph.nodes(data=True):
        if not node_data.get(_CHIRAL_NAME, 0):
            continue
        if node_data[_CHIRAL_NAME] not in (1, 2):
            raise IncompatibleGenerativeGraphSchema(_CHIRAL_NAME, "nodes", node_id=node, reason="invalid", detail="Polymer generation supports tetrahedral chirality codes 1 and 2.")
        if _CHIRAL_UNPAIRED_RANKS_NAME not in node_data:
            raise IncompatibleGenerativeGraphSchema(_CHIRAL_UNPAIRED_RANKS_NAME, "chiral nodes", node_id=node)
        at_position = {}
        positions = set(node_data.get(_CHIRAL_UNPAIRED_RANKS_NAME, ()))
        for own, edges in ((0, generative_graph.out_edges(node, data=True)), (1, generative_graph.in_edges(node, data=True))):
            for u, v, data in edges:
                if data.get(_BOND_TYPE_NAME, 1) == 0:
                    continue
                positions.add(data.get(_CHIRAL_NEIGHBOR_RANK_NAME, [0, 0])[own])
                if data.get(_STATIC_NAME):
                    at_position.setdefault(data.get(_CHIRAL_NEIGHBOR_RANK_NAME, [0, 0])[own], set()).add(v if own == 0 else u)
        for placeholder in (neighbor for neighbors in at_position.values() for neighbor in neighbors if _is_connector_placeholder(generative_graph.nodes[neighbor])):
            on_junctions = set()
            for own, edges in ((0, generative_graph.out_edges(placeholder, data=True)), (1, generative_graph.in_edges(placeholder, data=True))):
                on_junctions |= {data.get(_CHIRAL_NEIGHBOR_RANK_NAME, [0, 0])[own] for _u, _v, data in edges if not data.get(_STATIC_NAME)}
            if on_junctions - {0}:
                detail = f"The connector of placeholder {placeholder!r} on the chiral atom {node!r} carries the written positions {sorted(on_junctions - {0})} on its junction bonds. A position stands on the bond between the atom and its placeholder only: rebuild the graph from its G2RINS string."
                raise IncompatibleGenerativeGraphSchema(_CHIRAL_NEIGHBOR_RANK_NAME, "edges", reason="invalid", detail=detail)
        for position, neighbors in at_position.items():
            if len(neighbors) >= 2:
                detail = (
                    f"The neighbors {sorted(map(repr, neighbors))} of the chiral atom {node!r} stand at the same written position {position}. "
                    "A chiral atom takes one neighbor at each position: give every neighbor its own position, or rebuild the graph from its G2RINS string "
                    "(one site that bonds to several kinds of partner is a single connector that lists the symbols, [<,<1])."
                )
                raise IncompatibleGenerativeGraphSchema(_CHIRAL_NEIGHBOR_RANK_NAME, "edges", reason="invalid", detail=detail)
        if len(positions) not in (3, 4) and not _holds_hydrogen_and_lone_pair(generative_graph, node):
            detail = (
                f"Tetrahedral chirality does not fit the {len(positions)} written neighbors of the atom. A chiral atom has three or four written neighbors, "
                "or two when it binds one hydrogen and holds a lone pair (C[P@H]C)."
            )
            raise IncompatibleGenerativeGraphSchema(_CHIRAL_NAME, "nodes", node_id=node, reason="invalid", detail=detail)


def _unit_subgraphs(generative_graph, unit_nodes):
    """
    Detached static subgraph per unit: the unit's nodes with their static
    edges only (non-static edges are generative rules, not template
    structure -- an induced subgraph would drag intra-unit self-transitions
    along). Node ids are kept; ``unit_id`` is stamped on the copy's nodes,
    never on the generative graph itself. Nodes follow the derivation order
    of ``unit_nodes`` and edges the template's order, so the copies do not
    depend on hash seeds; graph-level attributes are not copied.
    """
    subgraphs = {}
    for unit_id, nodes in unit_nodes.items():
        members = set(nodes)
        subgraph = generative_graph.__class__()
        subgraph.add_nodes_from((node, {**_copied_attributes(generative_graph.nodes[node], f"node {node!r}"), "unit_id": unit_id}) for node in nodes)
        subgraph.add_edges_from(
            (u, v, key, _copied_attributes(data, f"edge {(u, v, key)!r}")) for u, v, key, data in generative_graph.edges(nodes, keys=True, data=True) if v in members and data["static"]
        )
        subgraphs[unit_id] = subgraph
    return subgraphs


def _copied_attributes(data, where):
    """Deep copy of an attribute dict, naming the attribute that cannot be copied."""
    copied = {}
    for key, value in data.items():
        try:
            copied[key] = deepcopy(value)
        except Exception as error:
            raise TypeError(f"Template {where} attribute {key!r} cannot be deep-copied for the unit subgraph: {error}") from error
    return copied


def _connection_bond_orders(generative_graph):
    """
    Junction bond order of every connection node (see
    :func:`derive_unit_labels`): the order all of its non-static edges share.
    In a graph built from a string every site has one order: a descriptor
    written with a bond symbol gives each of its edges that order, one written
    without is single, and descriptors that bond at different orders are
    refused when the graph is built. A graph handed straight to
    ``EnsembleCreator`` can still carry a site whose non-static edges differ
    in order. No chain-wide order exists there, and the site keeps the SMILES
    default, a single bond.
    """
    edge_orders = {}
    for u, v, data in generative_graph.edges(data=True):
        if not is_static_edge(data):
            for node in (u, v):
                edge_orders.setdefault(node, set()).add(data.get(_BOND_TYPE_NAME, 1))
    return {node: next(iter(orders)) if len(orders) == 1 else 1 for node, orders in edge_orders.items()}


def _unit_hydrogen_counts(generative_graph, unit_nodes, bond_orders):
    """
    Sorted ``(atomic_num, hydrogen count)`` pairs for each unit's real atoms.
    Count each static bond once, include the aromatic valence increment, and
    use the pSMILES order in ``bond_orders`` for each connection site. The
    placeholders of a split atom carry its connection sites. Inactive
    placeholders contribute no bond order.
    """
    node_data = generative_graph.nodes
    hydrogen_counts = {}
    for unit_id, nodes in unit_nodes.items():
        valence = {node: 0 for node in nodes if not _is_connector_placeholder(node_data[node])}
        aromatic_atoms = set()
        bonded_pairs = set()
        for u, v, data in generative_graph.edges(nodes, data=True):
            pair = frozenset((u, v))
            if u == v or u not in valence or v not in valence or pair in bonded_pairs or not is_static_edge(data):
                continue
            bonded_pairs.add(pair)
            # convert_bond_type in nx_rdkit_mol checks the aromatic flag before the written bond order.
            # Count the sigma bond here and the pi contribution below.
            aromatic = data.get(_AROMATIC_NAME, False)
            order = 1 if aromatic else data.get(_BOND_TYPE_NAME, 1)
            for atom in pair:
                valence[atom] += order
            if aromatic:
                aromatic_atoms.update(pair)
        for atom in aromatic_atoms:
            valence[atom] += 1
        for node in nodes:
            if node in bond_orders:
                anchor = node if node in valence else next(iter(_static_neighbors(generative_graph, node)))
                valence[anchor] += bond_orders[node]
        hydrogen_counts[unit_id] = sorted(
            (
                node_data[atom]["atomic_num"],
                _infer_hydrogen_count(node_data[atom]["atomic_num"], node_data[atom]["charge"], total_bond, node_data[atom].get("num_explicit_h", -1), node_data[atom].get(_AROMATIC_NAME, False)),
            )
            for atom, total_bond in valence.items()
        )
    return hydrogen_counts


@contextmanager
def _no_main_reimport():
    # Spawned workers only re-import the caller's script so they can unpickle
    # script-defined objects; this pool ships none, so skip the re-import
    # (it is what makes unguarded Windows scripts recursively re-spawn).
    # The patch is process-global for the pool's lifetime and not reentrant:
    # anything else spawning workers in that window also skips its re-import.
    orig = multiprocessing.spawn.get_preparation_data

    def patched(name):
        data = orig(name)
        data.pop("init_main_from_path", None)
        data.pop("init_main_from_name", None)
        return data

    multiprocessing.spawn.get_preparation_data = patched
    try:
        yield
    finally:
        multiprocessing.spawn.get_preparation_data = orig


def _attempt_chain(atom_graph, collect_info, termination_flag, rng):
    """One sampling attempt, classified for the discard/retry contract shared
    by the serial loop and the parallel workers.

    Returns ``(sample, reasons, cause, deferred_warnings)``: the raw
    sample_mol_graph result (``None`` on a retryable discard), the
    discard-reason names, the rejecting :class:`DeadSamplingPath` (``None``
    for warning-only truncations; fatal errors transition instead), and the
    non-discard warnings for the caller to surface in its own process.
    """
    reasons = set()
    cause = None
    sample = None
    deferred_warnings = []
    try:
        with warnings.catch_warnings(record=True) as caught_warnings:
            warnings.simplefilter("always")
            if collect_info:
                sample = atom_graph.sample_mol_graph(termination_flag=termination_flag, molecule_info=True, rng=rng)
            else:
                sample = atom_graph.sample_mol_graph(termination_flag=termination_flag, rng=rng)
        for caught in caught_warnings:
            if issubclass(caught.category, PossibleNonRepresentativePolymerChain):
                # Truncated chain (sampler ran out of growth/transition moves
                # below the target MW): discard it instead of keeping it.
                sample = None
                reasons.add(caught.category.__name__)
            else:
                deferred_warnings.append(caught)
    except DeadSamplingPath as error:
        # The path depends on an earlier choice or realized growth, so
        # reject only this attempt. Fatal model/input errors transition.
        reasons.add(type(error).__name__)
        cause = error
    return sample, reasons, cause, deferred_warnings


def _convert_chain(sample, molecule_format, collect_info):
    """Convert one accepted sample_mol_graph result into a chain record in the
    requested output format."""
    if collect_info:
        mol_graph, molecule_units, bonds, sequences, mol_weights, distributions = sample
    else:
        mol_graph = sample
        molecule_units = bonds = sequences = mol_weights = distributions = None

    if molecule_format == "smiles":
        molecule = mol_graph_to_smiles(mol_graph)
    else:
        molecule = mol_graph

    converted_sequences = None
    if collect_info:
        # Units are static-connected fragments with dangling inter-unit
        # valences, so convert them with kekulize=False (an aromatic ring
        # at a connection point can't be kekulized in isolation).
        if molecule_format == "smiles":
            converted_sequences = [[mol_graph_to_smiles(unit, kekulize=False) for unit in sequence] for sequence in sequences]
        else:
            converted_sequences = sequences

    return {
        "molecule": molecule,
        "molecule_units": molecule_units,
        "bonds": bonds,
        "sequences": converted_sequences,
        "mol_weights": mol_weights,
        "distributions": distributions,
    }


def _portable_warning(caught):
    """Make a caught warning safe to ship across the process boundary."""
    message = caught.message
    try:
        pickle.dumps(message)
    except Exception:
        message = str(message)
    return (message, caught.category, caught.filename, caught.lineno)


def _sample_chain_batch(atom_graph, chain_jobs, molecule_format, collect_info, max_discards, termination_flag):
    """Sample a batch of chains in one worker process (module level so
    ProcessPoolExecutor can pickle it).

    ``chain_jobs`` is a list of ``(chain_index, seed_sequence)`` pairs. Each
    chain builds its own Generator once, before its retry loop, so the stream
    a chain draws from is fixed by the chain index alone (independent of
    n_workers, chunking, and the process start method) and a discarded
    attempt advances the stream instead of redrawing the same rejection.

    A chain that exhausts ``max_discards`` consecutive discards yields a
    failure entry (record=None) with its first pickled cause; the
    ensemble-level verdict belongs to the parent. Fatal errors transition.
    """
    batch = []
    for chain_index, seed_sequence in chain_jobs:
        rng = np.random.default_rng(seed_sequence)
        discards = 0
        reasons = Counter()
        first_cause = None
        deferred_warnings = []
        record = None
        while True:
            sample, attempt_reasons, cause, attempt_warnings = _attempt_chain(atom_graph, collect_info, termination_flag, rng)
            deferred_warnings.extend(attempt_warnings)
            if sample is not None:
                record = _convert_chain(sample, molecule_format, collect_info)
                break
            discards += 1
            reasons.update(attempt_reasons)
            if first_cause is None and cause is not None:
                first_cause = _detach_tracebacks(cause)
            if discards >= max_discards:
                break
        batch.append(
            {
                "chain_index": chain_index,
                "record": record,
                "discards": discards,
                "reasons": tuple(reasons.items()),
                "first_cause": first_cause,
                "warnings": [_portable_warning(caught) for caught in deferred_warnings],
            }
        )
    return batch


def _invert_cis_trans_marks(graph):
    """Turn every cis/trans mark of a graph round, on its bonds and at its connectors. Each double bond keeps its geometry."""
    for _node, data in graph.nodes(data=True):
        if data.get(_CONNECTOR_MARK_NAME):
            data[_CONNECTOR_MARK_NAME] = 3 - data[_CONNECTOR_MARK_NAME]
    for _u, _v, bond in graph.edges(data=True):
        if bond.get(_CIS_TRANS_MARK_NAME):
            bond[_CIS_TRANS_MARK_NAME] = 3 - bond[_CIS_TRANS_MARK_NAME]


def _leave_mark_to_atom(graph, placeholder):
    """A connector placeholder that is removed without having bonded leaves its cis/trans mark to the atom behind it."""
    mark = graph.nodes[placeholder].get(_CONNECTOR_MARK_NAME)
    if mark:
        (atom,) = graph.neighbors(placeholder)
        graph.nodes[atom][_CONNECTOR_MARK_NAME] = mark


def _move_marks_of_open_connectors(graph, name=lambda node: node):
    """
    Keep the double-bond geometry that was written at a connector without a bond in this graph.

    The hydrogen of such a site has no bond that could carry the mark. The other substituent of the double bond takes it,
    read the opposite way. If that bond has a mark already, as the junction of a connector that did bond has, nothing is
    done. `name` gives the name that `cis_trans_from` uses for a node of this graph.

    The other substituent can be an atom of a second double bond, which reads the moved mark too. The marks beyond that
    bond are turned round if they disagree with it. If only the far end of the second double bond is marked, its geometry
    is not specified and has to stay so: the mark is not moved.
    """

    def is_double(bond):
        return bond.get(_BOND_TYPE_NAME, 1) == 2 and not bond.get(_AROMATIC_NAME)

    for atom, data in graph.nodes(data=True):
        mark = data.get(_CONNECTOR_MARK_NAME)
        if not mark or graph.degree(atom) != 2:
            continue
        others = [(neighbor, bond) for _atom, neighbor, bond in graph.edges(atom, data=True) if not is_double(bond)]
        if len(others) != 1 or others[0][1].get(_CIS_TRANS_MARK_NAME):
            continue
        ((neighbor, bond),) = others
        around = [(end, other) for _neighbor, end, other in graph.edges(neighbor, data=True)]
        far_ends = [end for end, other in around if is_double(other)]
        if far_ends:
            marks = {other[_CIS_TRANS_MARK_NAME] if other[_CIS_TRANS_FROM_NAME] == name(neighbor) else 3 - other[_CIS_TRANS_MARK_NAME] for _end, other in around if other.get(_CIS_TRANS_MARK_NAME)}
            if mark in marks:
                beyond = nx.node_connected_component(nx.restricted_view(graph, [], [(atom, neighbor)]), neighbor)
                if atom in beyond:
                    continue
                _invert_cis_trans_marks(graph.subgraph(beyond))
            elif not marks and any(other.get(_CIS_TRANS_MARK_NAME) for _far, _end, other in graph.edges(far_ends, data=True)):
                continue
        bond[_CIS_TRANS_MARK_NAME] = 3 - mark
        bond[_CIS_TRANS_FROM_NAME] = name(atom)


class _PartialAtomGraph:
    # Ordered, so copied chain attributes keep one key order across processes.
    _ATOM_ATTRS = ("atomic_num", _CONNECTOR_PLACEHOLDER_NAME, _AROMATIC_NAME, "charge", "num_explicit_h", _CHIRAL_NAME, _ISOTOPE_NAME)
    _BOND_ATTRS = (_BOND_TYPE_NAME, _AROMATIC_NAME, _CIS_TRANS_MARK_NAME)
    # Defaults for optional node/edge attributes so a generative_graph built before an attribute
    # existed still yields an EnsembleCreator (required attributes stay strict).
    _ATOM_ATTR_DEFAULTS = {"num_explicit_h": -1, _CONNECTOR_PLACEHOLDER_NAME: False, _CHIRAL_NAME: 0, _ISOTOPE_NAME: 0}
    _BOND_ATTR_DEFAULTS = {_CIS_TRANS_MARK_NAME: 0, _CHIRAL_NEIGHBOR_RANK_NAME: [0, 0], _CIS_TRANS_FLIP_NAME: 0}
    # A bond that joins two units also carries the generation-only flip bit, consumed by merge and never stored on the molecule.
    # The junction's written positions are consumed by merge(): they fill the neighbor lists and never reach a bond.
    _JUNCTION_ATTRS = _BOND_ATTRS + (_CIS_TRANS_FLIP_NAME, _CHIRAL_NEIGHBOR_RANK_NAME)

    def __init__(self, generative_graph, static_graph, source_node, stochastic_tracker, sto_atom_id, rng, collect_info=True):
        self._atom_id = 0
        # Number of static pieces (units) placed so far. The first piece is 0; merge() numbers the rest.
        self._next_unit_index = 1
        self.generative_graph = generative_graph
        self.static_graph = static_graph
        self.stochastic_tracker = stochastic_tracker
        # Units/bonds/sequence bookkeeping costs two subgraph deepcopies per
        # grown unit; skip it entirely unless the caller asked for the info.
        self.collect_info = collect_info

        self.atom_graph = nx.Graph()
        self._open_half_bond_map: dict[int, list[_HalfAtomBond]] = {}
        self.add_static_sub_graph(source_node, sto_atom_id, rng)

        self.bonds_idx = {}
        self.units = {}
        self.sto_instance_molw_list = {}
        self.sequence = []
        self.terminal_units = []
        self.current_connection = 0

    def __deepcopy__(self, memo):
        # Snapshots must copy the mutable molecule state, but the generating and
        # static template graphs are never mutated during sampling — share them
        # instead of deep-copying them on every snapshot (they dominated the
        # cost). The tracker (including its forked rng) is still deep-copied.
        memo[id(self.generative_graph)] = self.generative_graph
        memo[id(self.static_graph)] = self.static_graph
        # Equally read-only: the molar-amount vectors the half-bonds reference and the tracker's distribution table.
        for _node, data in self.generative_graph.nodes(data=True):
            memo[id(data["unit_molar_amounts"])] = data["unit_molar_amounts"]
        distributions = self.stochastic_tracker._sto_gen_id_distribution
        memo[id(distributions)] = distributions
        new_graph = self.__class__.__new__(self.__class__)
        memo[id(self)] = new_graph
        for key, value in self.__dict__.items():
            setattr(new_graph, key, copy.deepcopy(value, memo))
        return new_graph

    def merge(self, other, self_half_bond, other_idx, bond_attr):
        self_idx = self_half_bond.atom_idx
        # Junction marks are stored as written. A source placed with inverted marks reads its junction mark inverted, and a
        # target whose written junction mark disagrees (cis_trans_flip) is placed with all its marks inverted too, so every
        # unit keeps its written double-bond geometry whatever the junction.
        marks_inverted = self_half_bond.marks_inverted ^ bond_attr.pop(_CIS_TRANS_FLIP_NAME, 0)
        if self_half_bond.marks_inverted and bond_attr.get(_CIS_TRANS_MARK_NAME):
            bond_attr[_CIS_TRANS_MARK_NAME] = 3 - bond_attr[_CIS_TRANS_MARK_NAME]
        # relabel other idx
        remapping_dict = {idx: idx + self._atom_id for idx in other.atom_graph.nodes}
        other_graph = nx.relabel_nodes(other.atom_graph, remapping_dict, copy=True)
        # Stereo references name atoms, so they follow the relabeling.
        for _node, data in other_graph.nodes(data=True):
            if _CHIRAL_NEIGHBORS_NAME in data:
                data[_CHIRAL_NEIGHBORS_NAME] = [remapping_dict.get(neighbor, neighbor) for neighbor in data[_CHIRAL_NEIGHBORS_NAME]]
        for _u, _v, data in other_graph.edges(data=True):
            if _CIS_TRANS_FROM_NAME in data:
                data[_CIS_TRANS_FROM_NAME] = remapping_dict[data[_CIS_TRANS_FROM_NAME]]
        # The incoming pieces take the next unit numbers, as their atoms take the next ids.
        for _node, data in other_graph.nodes(data=True):
            data[_UNIT_INDEX_NAME] += self._next_unit_index
        self._next_unit_index += other._next_unit_index
        # The junction takes one written position at each end and its mark is read from the source atom. A placeholder
        # already holds the position of its connector at its atom; it only records which atom the connector reached.
        self_rank, other_rank = bond_attr.pop(_CHIRAL_NEIGHBOR_RANK_NAME, (0, 0))
        self_atom = self._atom_behind(self.atom_graph, self_idx)
        other_atom = self._atom_behind(other_graph, other_idx + self._atom_id)
        if bond_attr.get(_CIS_TRANS_MARK_NAME):
            bond_attr[_CIS_TRANS_FROM_NAME] = self_atom
        for graph, end, rank, partner in ((self.atom_graph, self_idx, self_rank, other_atom), (other_graph, other_idx + self._atom_id, other_rank, self_atom)):
            data = graph.nodes[end]
            if _is_connector_placeholder(data):
                data[_REALIZED_PARTNER_NAME] = partner
            elif _CHIRAL_NEIGHBORS_NAME in data:
                neighbors = list(data[_CHIRAL_NEIGHBORS_NAME])
                neighbors[data[_CHIRAL_SLOT_NAME][rank]] = partner
                data[_CHIRAL_NEIGHBORS_NAME] = neighbors
        if marks_inverted:
            _invert_cis_trans_marks(other_graph)
        other_open_half_bond_map = {}
        for stochastic_id in other._open_half_bond_map:
            for half_bond in other._open_half_bond_map[stochastic_id]:
                new_half_bond = copy.copy(half_bond)
                new_half_bond.atom_idx += self._atom_id
                new_half_bond.marks_inverted = marks_inverted
                try:
                    other_open_half_bond_map[stochastic_id] += [new_half_bond]
                except KeyError:
                    other_open_half_bond_map[stochastic_id] = [new_half_bond]

        other_idx += self._atom_id

        # Now we can do the actual merging
        self._atom_id += other._atom_id

        # In-place merge: relabel above guarantees disjoint node ids, so we can skip
        # nx.union (which allocates a fresh graph and re-validates non-overlap).
        self.atom_graph.add_nodes_from(other_graph.nodes(data=True))
        self.atom_graph.add_edges_from(other_graph.edges(data=True))
        self.atom_graph.add_edge(self_idx, other_idx, **bond_attr)
        self._apply_realized_bond(self_idx, other_idx, bond_attr)
        for stochastic_id in other_open_half_bond_map:
            try:
                self._open_half_bond_map[stochastic_id] += other_open_half_bond_map[stochastic_id]
            except KeyError:
                self._open_half_bond_map[stochastic_id] = other_open_half_bond_map[stochastic_id]

    @staticmethod
    def _atom_behind(graph, node):
        """The atom a bond end stands for: the node itself, or the atom of a placeholder whose connector is still free."""
        if not _is_connector_placeholder(graph.nodes[node]):
            return node
        neighbors = list(graph.neighbors(node))
        if len(neighbors) != 1:
            raise RuntimeError(f"A free connector placeholder must hang on exactly one atom, found {len(neighbors)} neighbors. Please report this bug.")
        return neighbors[0]

    def get_open_half_bonds(self, sto_atom_id: int | tuple[int] | None, prefer_parent: bool = False) -> list[_HalfAtomBond]:

        if sto_atom_id is None:
            fetch_ids: tuple[int] = tuple(self._open_half_bond_map.keys())
        elif isinstance(sto_atom_id, Sequence):
            fetch_ids: tuple[int] = tuple(sto_atom_id)
        else:
            fetch_ids: tuple[int] = tuple([int(sto_atom_id)])
        open_half_bonds: list[_HalfAtomBond] = []
        for idx in fetch_ids:
            try:
                open_half_bonds += self._open_half_bond_map[idx]
            except KeyError:
                pass
        idx = range(len(open_half_bonds))
        if prefer_parent:
            parent_idx = []
            parent_bonds = []
            for i, bond in enumerate(open_half_bonds):
                if bond.parent >= 0:
                    parent_idx += [i]
                    parent_bonds += [bond]
            if len(parent_bonds) > 0:
                open_half_bonds = parent_bonds
                idx = parent_idx
        return idx, open_half_bonds

    def _apply_realized_bond(self, u_idx, v_idx, bond_attr):
        """A junction bond just became real: charge each endpoint's occupied
        valence by the bond order and re-infer its hydrogens, crediting the
        mass delta to the atom's owning stochastic instance (and ancestors).

        A phantom endpoint (split multi-connector atom placeholder) routes
        the delta to the real atom(s) behind it — the phantom collapses into
        exactly this bond at finalization.
        """
        order = bond_attr.get(_BOND_TYPE_NAME, 1)
        graph_nodes = self.atom_graph.nodes
        for endpoint, opposite in ((u_idx, v_idx), (v_idx, u_idx)):
            for real_idx in self._real_anchors(endpoint, exclude=opposite):
                data = graph_nodes[real_idx]
                data["occupied_valence"] += order
                new_h = _infer_hydrogen_count(
                    data["atomic_num"],
                    data["charge"],
                    data["occupied_valence"],
                    data.get("num_explicit_h", -1),
                    data.get(_AROMATIC_NAME, False),
                )
                delta = new_h - data["credited_h"]
                if delta:
                    data["credited_h"] = new_h
                    self.stochastic_tracker.credit_hydrogen_delta(data["owner_sto_atom_id"], delta)

    def _real_anchors(self, atom_idx, exclude):
        """Real atom(s) a junction at atom_idx ultimately binds: the atom
        itself if real, otherwise the real atoms reached through the phantom
        chain (never crossing back over the junction toward `exclude`)."""
        graph = self.atom_graph
        if not _is_connector_placeholder(graph.nodes[atom_idx]):
            return [atom_idx]
        anchors = []
        seen = {atom_idx, exclude}
        queue = [atom_idx]
        while queue:
            current = queue.pop()
            for neighbor in graph.neighbors(current):
                if neighbor in seen:
                    continue
                seen.add(neighbor)
                if not _is_connector_placeholder(graph.nodes[neighbor]):
                    anchors.append(neighbor)
                else:
                    queue.append(neighbor)
        return anchors

    def _compute_total_bond(self, node_idx: int) -> int:
        """Occupied valence an atom has the moment its static unit is
        instantiated: the bond orders of its static edges to REAL atoms, plus
        the aromatic increment.

        Connector sites and phantom placeholders are only POTENTIAL bonds:
        they contribute when a junction actually fires (merge applies the
        hydrogen delta via _apply_realized_bond), so an unfired site keeps its
        hydrogens. Counting potential sites here credited one hydrogen too few
        per unfired site, so the tracker ran light and should_terminate let
        chains grow past their target (P1-01).
        """
        total_bond = 0
        has_aromatic = False
        template_nodes = self.generative_graph.nodes

        for _u, v, attr in self.generative_graph.out_edges(node_idx, data=True):
            if attr.get("static") and not _is_connector_placeholder(template_nodes[v]):
                total_bond += attr.get("bond_type", 0)
                if attr.get("aromatic"):
                    has_aromatic = True

        if has_aromatic:
            total_bond += 1

        return total_bond

    def add_static_sub_graph(self, source, sto_atom_id, rng):
        atom_key_to_gen_key = {}
        gen_key_to_atom_key = {}

        def add_node(node_idx):
            template_atom = self.generative_graph.nodes[node_idx]
            data = self.gen_node_attr_to_atom_attr(template_atom)
            if _CONNECTOR_MARK_NAME in template_atom:
                data[_CONNECTOR_MARK_NAME] = template_atom[_CONNECTOR_MARK_NAME]
            # The integer key 1 and the string key "1" have the same origin_idx.
            # Read the position using the original key.
            unit_atom = self.static_graph.nodes[node_idx][_UNIT_ATOM_NAME]
            self.atom_graph.add_node(self._atom_id, **(data | {"origin_idx": str(node_idx), _UNIT_INDEX_NAME: 0, _UNIT_ATOM_NAME: unit_atom}))
            atom_key_to_gen_key[self._atom_id] = node_idx
            gen_key_to_atom_key[node_idx] = self._atom_id
            half_bond = _HalfAtomBond(
                self._atom_id,
                node_idx,
                self.generative_graph,
                self.stochastic_tracker,
                rng,
            )

            atom_total_bond = self._compute_total_bond(node_idx)

            stochastic_id_tree = self.generative_graph.nodes[node_idx]["stochastic_id_tree"]

            credited_h = self.stochastic_tracker.add_molw(
                sto_atom_id,
                data["atomic_num"],
                atom_total_bond,
                stochastic_id_tree,
                num_explicit_h=data.get("num_explicit_h", -1),
                charge=data["charge"],
                aromatic=data.get(_AROMATIC_NAME, False),
                isotope=data.get(_ISOTOPE_NAME, 0),
            )
            # Runtime accounting state: realized bonds added later (merge
            # junctions, phantom collapse) re-infer this atom's hydrogens and
            # credit the delta to its owning instance.
            runtime_attrs = self.atom_graph.nodes[self._atom_id]
            runtime_attrs["owner_sto_atom_id"] = sto_atom_id
            runtime_attrs["occupied_valence"] = atom_total_bond
            runtime_attrs["credited_h"] = credited_h
            self._atom_id += 1

            if half_bond.weight > 0 and half_bond.has_any_bonds():
                try:
                    self._open_half_bond_map[sto_atom_id] += [half_bond]
                except KeyError:
                    self._open_half_bond_map[sto_atom_id] = [half_bond]

        # Initiate with first node
        add_node(source)

        edges_data_map = {}

        for u, v, k in nx.edge_dfs(self.static_graph, source=source):
            for gen_atom_idx in (u, v):
                if gen_atom_idx not in gen_key_to_atom_key:
                    add_node(gen_atom_idx)

            u_atom_idx = gen_key_to_atom_key[u]
            v_atom_idx = gen_key_to_atom_key[v]
            bond_attr = self.gen_edge_attr_to_bond_attr(self.static_graph.get_edge_data(u, v, k), self._BOND_ATTRS)
            # Both directions of a static bond are in the template; keep the one from the lower to the higher atom id.
            if u_atom_idx > v_atom_idx:
                u_atom_idx, v_atom_idx, bond_attr = v_atom_idx, u_atom_idx, _reverse_edge_data(bond_attr)
            # A cis/trans mark names the atom it is read from, so it does not depend on how a graph lists the bond.
            if bond_attr.get(_CIS_TRANS_MARK_NAME):
                bond_attr[_CIS_TRANS_FROM_NAME] = u_atom_idx

            edges_data_map.setdefault((u_atom_idx, v_atom_idx), bond_attr)

        for u_atom_idx, v_atom_idx in edges_data_map:
            self.atom_graph.add_edge(u_atom_idx, v_atom_idx, **edges_data_map[(u_atom_idx, v_atom_idx)])

        # Neighbors of every chiral atom of the unit in writing order: its static neighbors (placeholders included) now,
        # the atoms its junctions reach when they are made. A position no bond takes stays None.
        for gen_idx, atom_idx in gen_key_to_atom_key.items():
            if not self.generative_graph.nodes[gen_idx].get(_CHIRAL_NAME, 0):
                continue
            slot, neighbors = _chiral_neighbor_slots(self.generative_graph, gen_idx)
            for own, edges in ((0, self.generative_graph.out_edges(gen_idx, data=True)), (1, self.generative_graph.in_edges(gen_idx, data=True))):
                for u, v, data in edges:
                    if data[_STATIC_NAME] and data.get(_BOND_TYPE_NAME, 1) != 0:
                        neighbors[slot[data.get(_CHIRAL_NEIGHBOR_RANK_NAME, [0, 0])[own]]] = gen_key_to_atom_key[v if own == 0 else u]
            self.atom_graph.nodes[atom_idx][_CHIRAL_NEIGHBORS_NAME] = neighbors
            self.atom_graph.nodes[atom_idx][_CHIRAL_SLOT_NAME] = slot

    def gen_node_attr_to_atom_attr(self, attr: dict[str, bool | float | int], keys_to_copy: None | Iterable[str] = None) -> dict[str, bool | float | int]:
        if keys_to_copy is None:
            keys_to_copy = self._ATOM_ATTRS
        return self._copy_some_dict_attr(attr, keys_to_copy)

    def gen_edge_attr_to_bond_attr(self, attr: dict[str, bool | int], keys_to_copy: None | Iterable[str] = None) -> dict[str, bool | int]:
        if keys_to_copy is None:
            keys_to_copy = self._JUNCTION_ATTRS
        return self._copy_some_dict_attr(attr, keys_to_copy)

    @staticmethod
    def _copy_some_dict_attr(dictionary: dict[str, Any], keys_to_copy: Iterable[str]) -> dict[str, Any]:
        new_dict = {}
        for k in keys_to_copy:
            if k in dictionary:
                new_dict[k] = dictionary[k]
            else:
                # Missing optional attr -> its default; missing required attr -> KeyError.
                new_dict[k] = (_PartialAtomGraph._ATOM_ATTR_DEFAULTS | _PartialAtomGraph._BOND_ATTR_DEFAULTS)[k]
        return new_dict

    def pop_target_open_half_bond(self, sto_atom_idx, target_idx) -> _HalfAtomBond:
        found_target_index = None
        try:
            for target_index, half_bond in enumerate(self._open_half_bond_map[sto_atom_idx]):
                if half_bond.node_idx == target_idx:
                    if found_target_index is not None:
                        raise RuntimeError("A matching target index was found twice, that is a bug. Please report on github.")

                    found_target_index = target_index
        except KeyError:
            pass

        if found_target_index is None:
            possible_connections = self._find_origin_to_atom(target_idx)
            if len(possible_connections) != 1:
                raise RuntimeError("There should only be one possible connection left. Please report this bug on github.")
            return possible_connections[0]

        target_half_bond = self._open_half_bond_map[sto_atom_idx].pop(found_target_index)
        return target_half_bond.atom_idx

    def _pop_random_bond(self, half_bonds, sto_atom_id, sto_gen_id, rng):
        """Pop a half-bond carrying a transition edge at level `sto_gen_id`, weighted.

        Eligibility is decided BEFORE hierarchy selection and the draw: bonds
        without an edge at the requested level (or without transition edges at
        all) are never candidates, so returning None deterministically means
        "nothing in this bucket serves this level". Deciding after a single
        weighted draw let one mismatched pick report a dead end while a
        compatible bond sat in the bucket — and the caller's truncation path
        treats that verdict as terminal for the whole molecule.
        """
        if not half_bonds:
            raise ValueError("Cannot pop from empty list")
        # A forced exit is never drawn: it fires at its source instance's finalization.
        eligible_half_bonds = [half_bond for half_bond in half_bonds if any(_transition_competes_at(attr, sto_gen_id) for attr in half_bond._mode_attr_map.get(_TRANSITION_NAME, []))]
        if not eligible_half_bonds:
            return None, []
        max_hierarchy = max(half_bond.gen_hierarchy for half_bond in eligible_half_bonds)
        hierarchical_half_bonds = [half_bond for half_bond in eligible_half_bonds if half_bond.gen_hierarchy == max_hierarchy]
        non_used_half_bonds = []
        old_transitions = {}
        new_transitions = {}
        current_sto_id = self.stochastic_tracker._stochastic_atom_id_to_gen_id[sto_atom_id]
        for half_bond in hierarchical_half_bonds:
            node_sto_id = half_bond.stochastic_id
            all_target_attr, all_target_idx, _all_target_molar_amounts = half_bond.get_mode_bonds(_TRANSITION_NAME)
            if node_sto_id != current_sto_id:
                old_transitions[half_bond] = all_target_idx
            else:
                new_transitions[half_bond] = all_target_idx

        for half_bond, all_target_idx in old_transitions.items():
            if not any(target_idx in new_all_target_idx for new_all_target_idx in new_transitions.values() for target_idx in all_target_idx):
                non_used_half_bonds.append(half_bond)

        filtered_half_bonds = [half_bond for half_bond in hierarchical_half_bonds if half_bond not in non_used_half_bonds]
        if not filtered_half_bonds:
            # Every candidate got filtered out (e.g. only converted old-SO bonds
            # remain in the bucket): report "no transition possible" instead of
            # crashing on an empty draw.
            return None, non_used_half_bonds
        if len(filtered_half_bonds) == 1:
            # Deterministic pick: skip the draw so it consumes no RNG state.
            chosen = filtered_half_bonds[0]
        else:
            weights = [half_bond.weight for half_bond in filtered_half_bonds]
            chosen = filtered_half_bonds[
                self.stochastic_tracker.choose(
                    rng,
                    len(filtered_half_bonds),
                    weights,
                    "transition bond draw",
                )
            ]
        half_bonds.remove(chosen)

        return chosen, non_used_half_bonds

    def _custody_bucket_ids(self, sto_atom_id):
        """The instance's own bucket plus its terminated descendants' buckets:
        the custody set one level's termination acts on (a frontier can end
        inside a deeper terminated instance — the rescue flavor).
        terminate_graph, cap_junction_bonds and promote_level_transitions all
        compose their scans over this set, and the average-cap estimates must
        price the same set: a cap fired from a descendant's bucket after the
        parking decision would otherwise arrive unpriced and bias the
        realized mass past the target by its weight."""
        tracker = self.stochastic_tracker
        return [sto_atom_id] + [
            bucket_id for bucket_id in self._open_half_bond_map if bucket_id != sto_atom_id and tracker.is_terminated(bucket_id) and sto_atom_id in tracker.parent_map.get(bucket_id, [])
        ]

    def _get_level_termination_bonds(self, owner_sto_atom_id, level_sto_atom_id):
        """Return open bonds owned by one instance that can terminate at a
        particular stochastic-object level: ``owner == level`` for end-group
        attachment, excluding continuation sites some level still needs.
        """
        # This helper scans ONE bucket (the owner's); terminate_graph composes
        # it over the owner plus terminated-descendant buckets. It never scans
        # sibling buckets: consuming a bond re-added into a terminated
        # sibling's bucket would double-terminate the same half-bond site
        # (over-valent atoms). The stochastic_id filter is still required:
        # unlike main, the generative graph keeps termination edges of every
        # SO level on a node, so an unfiltered scan would fire outer-owned
        # terminators at inner level.
        termination_bonds = []
        sto_gen_id = self.stochastic_tracker._stochastic_atom_id_to_gen_id[level_sto_atom_id]
        for _, half_bond in zip(*self.get_open_half_bonds(owner_sto_atom_id), strict=False):
            if self._transition_blocks_termination(half_bond, sto_gen_id):
                # A bond whose continuation some level still needs is not an
                # end: capping it would either kill that continuation or, once
                # re-opened, over-bond the atom. Transition at the terminating
                # level itself, or at a level with no live instance left, dies
                # with the termination, so such a bond's terminators may fire.
                continue
            if half_bond.has_mode_bonds(_TERMINATION_NAME):
                if any(attr.get(_EDGE_STOCHASTIC_ID_NAME) == sto_gen_id for attr in half_bond._mode_attr_map[_TERMINATION_NAME]):
                    termination_bonds += [half_bond]
        return termination_bonds

    def _transition_blocks_termination(self, half_bond, sto_gen_id):
        """True if capping this bond would kill a continuation another level
        still needs: any -1 (global) transition edge — ALWAYS protected,
        because a -1 arm's source instance is terminated at birth so instance
        liveness cannot vouch for it — or a transition edge at a level other
        than ``sto_gen_id`` that still has a live instance."""
        tracker = self.stochastic_tracker
        for attr in half_bond._mode_attr_map.get(_TRANSITION_NAME, []):
            if attr.get(_TRANSITION_ROLE_NAME) == TransitionRole.FORCED_EXIT:
                # Owed unconditionally: fired by fire_forced_exits when the outermost
                # object it leaves finalizes, whatever the owner level's liveness.
                return True
            level = attr.get(_EDGE_STOCHASTIC_ID_NAME)
            if level == -1:
                return True
            if level != sto_gen_id and tracker.has_sto_gen_id_unterminated_sto_ids(level):
                return True
        return False

    def _get_average_level_termination_mw(self, owner_sto_atom_id, level_sto_atom_id, static_graph, rng):
        # Estimation is observational: constructing candidate cap fragments can
        # initialize half-bonds with stochastic special targets, but merely
        # checking a boundary must not advance the sample's RNG stream.
        estimator_rng = copy.deepcopy(rng)

        def _get_terminator_atom_graph(source):
            return self._observational_fragment(source, static_graph, estimator_rng)

        # Price the same custody set the terminate/cap passes fire from: the
        # owner's bucket plus its terminated descendants'. A cap held in a
        # descendant's bucket is attached at finalization, so leaving it out
        # of the margin let heavy end groups overshoot the target mass.
        termination_bonds = [half_bond for bucket_id in self._custody_bucket_ids(owner_sto_atom_id) for half_bond in self._get_level_termination_bonds(bucket_id, level_sto_atom_id)]
        avg_termination_mw = 0
        # The source endpoint's hydrogen loss only depends on the attach order,
        # not on which terminator fires: share it across candidates.
        source_delta_by_order = {}

        for termination_bond in termination_bonds:
            all_attributes, all_ids, all_molar = termination_bond.get_mode_bonds(_TERMINATION_NAME)
            gen_sto_id = self.stochastic_tracker._stochastic_atom_id_to_gen_id[level_sto_atom_id]
            # Same level filter as terminate_graph: the estimate must average over
            # the terminators that termination would actually attach.
            level_indices = [i for i, attr in enumerate(all_attributes) if attr.get(_EDGE_STOCHASTIC_ID_NAME) == gen_sto_id]
            target_attributes = [all_attributes[i] for i in level_indices]
            target_ids = [all_ids[i] for i in level_indices]
            all_molar_amounts = [all_molar[i] for i in level_indices]
            molar_amounts = [molar_amount[gen_sto_id] for molar_amount in all_molar_amounts]
            target_weight = np.asarray([attr[_TERMINATION_NAME] for attr in target_attributes])
            target_molar_amount = np.asarray(molar_amounts)
            target_weight *= target_molar_amount
            target_prob = self.stochastic_tracker.normalized_probabilities(
                target_weight,
                "termination MW estimate",
                record_branch=False,
            )
            source_delta_by_order.clear()
            for i, node_id in enumerate(target_ids):
                terminator_atom_graph = _get_terminator_atom_graph(node_id)
                attach_order = target_attributes[i].get(_BOND_TYPE_NAME, 1)
                # The estimate must be the NET tracker delta the attach would
                # realize, mirroring merge/_apply_realized_bond without mutating:
                # gross cap mass overstates the margin by the hydrogens the
                # existing endpoint sheds and, for split-dummy connectors, by
                # charging the attach order to the massless dummy instead of
                # its real anchors (so their hydrogens stayed uncounted).
                terminator_weight = self._fragment_gross_mw(terminator_atom_graph, node_id, attach_order)
                if attach_order not in source_delta_by_order:
                    source_delta_by_order[attach_order] = self._source_attach_delta(termination_bond.atom_idx, attach_order)
                avg_termination_mw += target_prob[i] * (terminator_weight + source_delta_by_order[attach_order])
        return avg_termination_mw

    def _observational_fragment(self, source, static_graph, estimator_rng):
        """Build the static fragment that starts at ``source`` under a throwaway tracker, so an
        estimate can read its atoms without touching the sample's tracker or RNG stream."""
        stochastic_object_tracker = _StochasticObjectTracker(
            self.stochastic_tracker._sto_gen_id_distribution,
            estimator_rng,
            path_is_conditional=self.stochastic_tracker.path_is_conditional,
            zero_support_is_unavoidable=(self.stochastic_tracker.zero_support_is_unavoidable),
        )
        source_sto_gen_id = self.generative_graph.nodes[source]["stochastic_id_tree"][0]
        fragment_sto_atom_id = stochastic_object_tracker.register_new_atom_instance(source_sto_gen_id, self.generative_graph.nodes[source]["stochastic_id_tree"][1], None, False)
        return _PartialAtomGraph(self.generative_graph, static_graph, source, stochastic_object_tracker, fragment_sto_atom_id, estimator_rng)

    def _fragment_gross_mw(self, fragment, target_node, attach_order):
        """Mass ``fragment`` adds when attached at ``target_node`` with a bond of ``attach_order``:
        atoms plus inferred hydrogens, the attach order charged to the target's real anchors
        (never to a massless split dummy). Placeholders carry no mass and no hydrogens."""
        extra_occupied = {}
        for frag_node, data in fragment.atom_graph.nodes(data=True):
            if data["origin_idx"] == str(target_node):
                for anchor in fragment._real_anchors(frag_node, exclude=None):
                    extra_occupied[anchor] = extra_occupied.get(anchor, 0) + attach_order
                break
        gross = 0.0
        for frag_node, data in fragment.atom_graph.nodes(data=True):
            if _is_connector_placeholder(data):
                continue
            atomic_number = data["atomic_num"]
            occupied = self._compute_total_bond(data["origin_idx"]) + extra_occupied.get(frag_node, 0)
            num_H = _infer_hydrogen_count(
                atomic_number,
                data.get("charge", 0),
                occupied,
                data.get("num_explicit_h", -1),
                data.get(_AROMATIC_NAME, False),
            )
            gross += atom_mass(atomic_number, data.get(_ISOTOPE_NAME, 0)) + num_H * atomic_masses.get(1)
        return gross

    def _source_attach_delta(self, source_atom_idx, attach_order):
        """Net hydrogen mass the existing endpoint ``source_atom_idx`` sheds when a bond of
        ``attach_order`` is added to it (its real anchors, for a split dummy)."""
        delta = 0.0
        for anchor in self._real_anchors(source_atom_idx, exclude=None):
            anchor_data = self.atom_graph.nodes[anchor]
            new_h = _infer_hydrogen_count(
                anchor_data["atomic_num"],
                anchor_data["charge"],
                anchor_data["occupied_valence"] + attach_order,
                anchor_data.get("num_explicit_h", -1),
                anchor_data.get(_AROMATIC_NAME, False),
            )
            delta += (new_h - anchor_data["credited_h"]) * atomic_masses.get(1)
        return delta

    def get_average_termination_mw(self, sto_atom_id, static_graph, rng):
        return self._get_average_level_termination_mw(
            sto_atom_id,
            sto_atom_id,
            static_graph,
            rng,
        )

    def terminate_graph(self, sto_atom_id, rng):
        terminated_graph = self
        tracker = self.stochastic_tracker

        def get_termination_bonds():
            # The instance's stranded end sites can sit in a terminated
            # descendant's bucket (its frontier ended inside a nested
            # instance). Composing the per-bucket scan over those buckets is
            # safe: a consumed bond is popped from its holding bucket and
            # never re-added, so nothing double-caps.
            bucket_ids = terminated_graph._custody_bucket_ids(sto_atom_id)
            pairs = []
            for bucket_id in bucket_ids:
                for half_bond in terminated_graph._get_level_termination_bonds(bucket_id, sto_atom_id):
                    pairs.append((bucket_id, half_bond))
            return pairs

        def pop_next_termination_bond():
            pairs = get_termination_bonds()
            termination_weight = np.asarray([hb.weight for _bucket_id, hb in pairs])
            selected_idx = self.stochastic_tracker.choose(
                rng,
                len(pairs),
                termination_weight,
                "termination bond draw",
            )
            selected_bucket_id, selected_bond = pairs[selected_idx]
            bond_list = terminated_graph._open_half_bond_map[selected_bucket_id]
            for k, bond in enumerate(bond_list):
                if bond is selected_bond:
                    bond_list.pop(k)
                    break
            return selected_bond

        own_gen_sto_id = tracker._stochastic_atom_id_to_gen_id[sto_atom_id]
        transition_half_bonds = []
        foreign_termination_half_bonds = []

        for _i, half_bond in zip(*terminated_graph.get_open_half_bonds(sto_atom_id), strict=False):
            if half_bond.has_mode_bonds(_TRANSITION_NAME):
                transition_half_bonds.append(half_bond)
            elif half_bond.has_mode_bonds(_TERMINATION_NAME) and all(attr.get(_EDGE_STOCHASTIC_ID_NAME) != own_gen_sto_id for attr in half_bond._mode_attr_map[_TERMINATION_NAME]):
                # An ancestor level's declared cap rides this instance's
                # frontier without a transition partner (e.g. a side port
                # whose terminator models a post-polymerization modification,
                # deliberately declared outside the inner MW distribution):
                # dropping it with the wipe silently un-caps that chemistry.
                # It fires when the owning ancestor level terminates.
                foreign_termination_half_bonds.append(half_bond)

        consumed_half_bonds = []

        while len(get_termination_bonds()) > 0:
            termination_bond = pop_next_termination_bond()
            consumed_half_bonds.append(termination_bond)
            all_attributes, all_ids, all_molar = termination_bond.get_mode_bonds(_TERMINATION_NAME)

            # The bond was selected because at least one termination attr matches
            # this SO's level, but it may also carry other levels' terminators —
            # draw only among this level's edges.
            gen_sto_id = self.stochastic_tracker._stochastic_atom_id_to_gen_id[sto_atom_id]
            level_indices = [i for i, attr in enumerate(all_attributes) if attr.get(_EDGE_STOCHASTIC_ID_NAME) == gen_sto_id]
            target_attributes = [all_attributes[i] for i in level_indices]
            target_ids = [all_ids[i] for i in level_indices]
            all_target_molar_amounts = [all_molar[i] for i in level_indices]

            target_weight = np.asarray([attr[_TERMINATION_NAME] for attr in target_attributes])
            target_molar_amounts = [molar_amounts[gen_sto_id] for molar_amounts in all_target_molar_amounts]
            target_amounts = np.asarray(target_molar_amounts)
            target_weight *= target_amounts
            selected_target_idx = self.stochastic_tracker.choose(
                rng,
                len(target_weight),
                target_weight,
                "terminator target selection",
            )
            selected_target = target_ids[selected_target_idx]
            selected_attr = self.gen_edge_attr_to_bond_attr(target_attributes[selected_target_idx])

            other_partial_graph = _PartialAtomGraph(terminated_graph.generative_graph, terminated_graph.static_graph, selected_target, self.stochastic_tracker, sto_atom_id, rng)
            other_half_bond_atom_idx = other_partial_graph.pop_target_open_half_bond(sto_atom_id, selected_target)
            pre_merge_watermark = terminated_graph._atom_id
            terminated_graph.merge(
                other_partial_graph,
                termination_bond,
                other_half_bond_atom_idx,
                selected_attr,
            )
            last_unit = terminated_graph.add_new_unit_and_bond(pre_merge_watermark)
            terminated_graph.add_unit_to_sequence(last_unit)

        terminated_graph._open_half_bond_map[sto_atom_id] = []
        for bond in transition_half_bonds + foreign_termination_half_bonds:
            # A half-bond is one valence slot: once consumed by termination it
            # must not be re-opened for transitions (-1 or otherwise).
            if any(bond is consumed for consumed in consumed_half_bonds):
                continue
            terminated_graph._open_half_bond_map[sto_atom_id] += [bond]

        terminated_graph.stochastic_tracker.terminate(sto_atom_id)

        return terminated_graph

    def cap_junction_bonds(self, owner_sto_atom_id, level_sto_atom_id, rng):
        """Fire level_sto_atom_id-level termination edges on the owner's
        leftover open bonds, consuming each capped bond.

        A finished nested instance whose junction would continue a PARKED
        ancestor (graft-through architectures) must end the ancestor's chain
        there instead of growing it: the ancestor's under/over rounding
        already fixed its budget, and firing the transition would add units
        past the decision — or loop forever, since each new unit spawns a
        fresh nested instance that keeps the parked ancestor unfinalizable.
        _get_level_termination_bonds cannot serve here: it deliberately skips
        transition-capable bonds, whose continuation is exactly what the
        parked decision overrides. Capped mass is credited to the LEVEL
        instance (its end group), like terminate_graph would from its own
        bucket.

        The junction is not necessarily in the owner's own bucket: with three
        or more nesting levels the finished child's frontier can end inside a
        terminated descendant, whose bucket then holds the ancestor-level
        junction bond (the termination flavor of the transition rescue)."""
        tracker = self.stochastic_tracker
        gen_sto_id = tracker._stochastic_atom_id_to_gen_id[level_sto_atom_id]
        owner_gen_id = tracker._stochastic_atom_id_to_gen_id[owner_sto_atom_id]
        bucket_ids = self._custody_bucket_ids(owner_sto_atom_id)
        for bucket_id in bucket_ids:
            bucket = self._open_half_bond_map.get(bucket_id, [])
            for half_bond in list(bucket):
                exit_owners = {_forced_exit_owner(self.generative_graph, half_bond, attr) for attr in half_bond._mode_attr_map.get(_TRANSITION_NAME, [])} - {None}
                if owner_gen_id in exit_owners:
                    raise RuntimeError("A forced exit survived its instance's finalization unfired and reached the junction cap. This is a bug, please report on github.")
                if exit_owners:
                    # Owed by an enclosing object the exit leaves too: that object's
                    # finalization fires it from this bucket.
                    continue
                all_attributes, all_ids, all_molar = half_bond.get_mode_bonds(_TERMINATION_NAME)
                level_indices = [i for i, attr in enumerate(all_attributes) if attr.get(_EDGE_STOCHASTIC_ID_NAME) == gen_sto_id]
                if not level_indices:
                    continue
                target_attributes = [all_attributes[i] for i in level_indices]
                target_ids = [all_ids[i] for i in level_indices]
                target_molar_amounts = [all_molar[i][gen_sto_id] for i in level_indices]

                target_weight = np.asarray([attr[_TERMINATION_NAME] for attr in target_attributes])
                target_weight = target_weight * np.asarray(target_molar_amounts)
                selected_target_idx = self.stochastic_tracker.choose(
                    rng,
                    len(target_weight),
                    target_weight,
                    "junction terminator selection",
                )
                selected_target = target_ids[selected_target_idx]
                selected_attr = self.gen_edge_attr_to_bond_attr(target_attributes[selected_target_idx])

                other_partial_graph = _PartialAtomGraph(self.generative_graph, self.static_graph, selected_target, self.stochastic_tracker, level_sto_atom_id, rng)
                other_half_bond_atom_idx = other_partial_graph.pop_target_open_half_bond(level_sto_atom_id, selected_target)
                pre_merge_watermark = self._atom_id
                self.merge(
                    other_partial_graph,
                    half_bond,
                    other_half_bond_atom_idx,
                    selected_attr,
                )
                last_unit = self.add_new_unit_and_bond(pre_merge_watermark)
                self.add_unit_to_sequence(last_unit)
                bucket.remove(half_bond)

    def trigger_global_transitions(self, rng):
        """Fire ONE transition edge with stochastic_id == -1 after all SO instances are terminated.

        Picks one open half-bond with a -1 transition edge (weighted by bond weight), fires it
        (consuming that bond), and returns True so the while loop can grow the new SO arm before
        the next -1 fires.  Other bonds with -1 transitions remain open for subsequent calls.
        Returns False when no -1 transition bonds remain.
        """
        candidates = []
        for sid in list(self._open_half_bond_map.keys()):
            for half_bond in self._open_half_bond_map[sid]:
                if half_bond.has_mode_bonds(_TRANSITION_NAME):
                    all_target_attr, _, _ = half_bond.get_mode_bonds(_TRANSITION_NAME)
                    if any(attr.get(_EDGE_STOCHASTIC_ID_NAME) == -1 for attr in all_target_attr):
                        candidates.append((sid, half_bond))

        if not candidates:
            return False

        # Pick one half-bond weighted by the source atom's generating weight
        weights = np.asarray([hb.weight for _, hb in candidates], dtype=float)
        chosen_idx = self.stochastic_tracker.choose(
            rng,
            len(candidates),
            weights,
            "global transition bond draw",
        )
        bucket_id, half_bond = candidates[chosen_idx]

        self._open_half_bond_map[bucket_id].remove(half_bond)

        all_target_attr, all_target_idx, all_molar_amounts = half_bond.get_mode_bonds(_TRANSITION_NAME)
        minus_one_indices = [i for i, attr in enumerate(all_target_attr) if attr.get(_EDGE_STOCHASTIC_ID_NAME) == -1]

        target_attr = [all_target_attr[i] for i in minus_one_indices]
        target_idx = [all_target_idx[i] for i in minus_one_indices]
        target_molar_amounts = [all_molar_amounts[i] for i in minus_one_indices]

        target_weights = []
        for attr, idx, molar in zip(target_attr, target_idx, target_molar_amounts, strict=False):
            w = float(attr[_TRANSITION_NAME])
            target_sto_gen_id = self.generative_graph.nodes[idx]["stochastic_id_tree"][0]
            if target_sto_gen_id >= 0:
                try:
                    w *= molar[target_sto_gen_id]
                except (KeyError, IndexError, TypeError):
                    pass
            target_weights.append(w)

        target_weights = np.asarray(target_weights, dtype=float)
        chosen = self.stochastic_tracker.choose(
            rng,
            len(target_idx),
            target_weights,
            "global transition target selection",
        )

        selected_target_idx = target_idx[chosen]
        selected_attr = self.gen_edge_attr_to_bond_attr(target_attr[chosen])
        selected_target_sto_gen_id = self.generative_graph.nodes[selected_target_idx]["stochastic_id_tree"][0]
        selected_target_sto_parent_id = self.generative_graph.nodes[selected_target_idx]["stochastic_id_tree"][1:]

        # Each -1 arm is independent: register a fresh instance chain.
        new_sto_atom_id, _parent_list = self.stochastic_tracker.register_parent_atom_instances(selected_target_sto_gen_id, -1, selected_target_sto_parent_id, reuse_existing=False)

        other_graph = _PartialAtomGraph(
            self.generative_graph,
            self.static_graph,
            selected_target_idx,
            self.stochastic_tracker,
            new_sto_atom_id,
            rng,
        )
        other_half_bond_atom_idx = other_graph.pop_target_open_half_bond(new_sto_atom_id, selected_target_idx)
        pre_merge_watermark = self._atom_id
        self.merge(other_graph, half_bond, other_half_bond_atom_idx, selected_attr)
        self.stochastic_tracker.count_placed_unit(selected_target_idx, new_sto_atom_id)
        last_unit = self.add_new_unit_and_bond(pre_merge_watermark)
        self.add_unit_to_sequence(last_unit)
        self.nested_transition(new_sto_atom_id, rng)

        return True

    def _find_origin_to_atom(self, origin_idx):
        atom_id_list = []
        for node_id, data in self.atom_graph.nodes(data=True):
            if data["origin_idx"] == origin_idx:
                atom_id_list += [node_id]
        return atom_id_list

    def _find_rescue_bucket(self, sto_atom_id, sto_gen_id, mode_name):
        """Bucket of a terminated descendant of ``sto_atom_id`` that still
        holds a bond with a ``mode_name`` edge at level ``sto_gen_id``, or
        None.

        With three or more nesting levels an ancestor-level junction bond can
        sit in a terminated grandchild's bucket (the finished child's frontier
        ended inside its own nested instance), where any scan keyed on the
        finished child alone never finds it."""
        tracker = self.stochastic_tracker
        for bucket_id, bonds in self._open_half_bond_map.items():
            if bucket_id == sto_atom_id or not tracker.is_terminated(bucket_id):
                continue
            if sto_atom_id not in tracker.parent_map.get(bucket_id, []):
                continue
            for half_bond in bonds:
                if any(attr.get(_EDGE_STOCHASTIC_ID_NAME) == sto_gen_id for attr in half_bond._mode_attr_map.get(mode_name, [])):
                    return bucket_id
        return None

    def transition_graph(self, sto_atom_id, sto_gen_id, rng):
        new_sto_atom_id, success = self._transition_graph_single_bucket(sto_atom_id, sto_gen_id, rng)
        if success or sto_gen_id < 0:
            return new_sto_atom_id, success
        # A single-bucket miss is only a dead end for the whole level if no
        # terminated descendant abandoned a junction bond for it. Rescue only
        # while the level is live: the root/inter-object continuation path
        # also lands here, and rescuing a finished level would resurrect it
        # and grow the chain far past its target.
        if not self.stochastic_tracker.has_sto_gen_id_unterminated_sto_ids(sto_gen_id):
            return new_sto_atom_id, success
        rescue_bucket_id = self._find_rescue_bucket(sto_atom_id, sto_gen_id, _TRANSITION_NAME)
        if rescue_bucket_id is None:
            return new_sto_atom_id, success
        rescued_id, rescued_success = self._transition_graph_single_bucket(rescue_bucket_id, sto_gen_id, rng)
        if rescued_success:
            return rescued_id, True
        return sto_atom_id, False

    def promote_level_transitions(self, child_sto_atom_id, owner_sto_atom_id, sto_gen_id):
        """Hand a finished instance's level-``sto_gen_id`` transition sites to
        that level's live owner as ordinary propagation options, so the
        owner's next growth step is one weighted draw over ALL its options
        (chain continuation and unfired entry ports alike) instead of a
        deterministic continuation fire — the multifunctional initiation
        principle generalized to every level of the nested tree.

        The draw's contract: at each owner step the site to grow is drawn
        among the owner's open propagation-capable sites in proportion to
        their bond-descriptor weights (``gen_weight`` of the atom carrying
        the site), normalized over the sites open at that moment; the unit
        the chosen site adds is then drawn by propagation weight times the
        target unit's molar amount, so molar amounts describe the reservoir
        and never bias which site grows. A promoted site keeps the
        descriptor weight of the inner atom it sits on; a weight written on
        the port after the object's closing brace is ignored by the graph
        creator (no atom carries it and no edge arrives at it). The number
        of owner steps is set by the mass rule.

        Promotion is per-edge and lazy: only edges declared at the owner's
        level convert; transition edges of shallower levels ride along
        unchanged and are promoted, in turn, at their own level's hand-off.
        Termination modes ride along too, so a site the owner never draws is
        capped by the owner's own terminate pass when it carries owner-level
        terminators (a parked owner included). A promoted bond retaining a -1
        or live-other-level transition edge is deliberately NOT capped there
        — that continuation is still owed and the bond travels onward at its
        own level's turn — and a channel with neither terminators nor
        retained transitions is retired unfired by the terminate-time wipe,
        the weighted competition's legal zero-growth outcome. A forced exit the
        finished object owes (its terminal bond connector bonded straight to the
        enclosing unit's plain SMILES, or to a sibling object) never reaches
        promotion: fire_forced_exits delivers it first. One owed by an
        enclosing object that the exit leaves too rides along as a retained
        transition until that object finalizes.
        The finished level's own propagation modes are dropped: that level is
        decided. Scans the child's bucket plus its terminated descendants'
        buckets (a frontier can end inside a deeper instance), the same
        custody set terminate_graph composes.
        """
        tracker = self.stochastic_tracker
        bucket_ids = self._custody_bucket_ids(child_sto_atom_id)
        child_gen_id = tracker._stochastic_atom_id_to_gen_id[child_sto_atom_id]
        owner_parents = tracker.parent_map.get(owner_sto_atom_id, [])
        # Pool-native parent tag: a promoted option must rank exactly like
        # the owner's own bonds under the prefer_parent filter.
        native_parent = tracker._stochastic_atom_id_to_gen_id[owner_parents[-1]] if owner_parents else -2
        promoted_bonds = []
        for bucket_id in bucket_ids:
            kept_bonds = []
            for half_bond in self._open_half_bond_map.get(bucket_id, []):
                attr_list = half_bond._mode_attr_map.get(_TRANSITION_NAME, [])
                if any(_forced_exit_owner(self.generative_graph, half_bond, attr) == child_gen_id for attr in attr_list):
                    raise RuntimeError("A forced exit survived its instance's finalization unfired and reached promotion. This is a bug, please report on github.")
                level_indices = [i for i, attr in enumerate(attr_list) if attr.get(_EDGE_STOCHASTIC_ID_NAME) == sto_gen_id]
                if not level_indices:
                    kept_bonds.append(half_bond)
                    continue
                promoted_bond = copy.copy(half_bond)
                promoted_bond._mode_attr_map = {}
                promoted_bond._mode_target_map = {}
                promoted_bond._mode_target_molar_amounts_map = {}
                bond_attr_list = copy.deepcopy([attr_list[i] for i in level_indices])
                for bond_attr in bond_attr_list:
                    bond_attr[_PROPAGATION_NAME] = bond_attr[_TRANSITION_NAME]
                    bond_attr[_TRANSITION_NAME] = 0
                promoted_bond._mode_attr_map[_PROPAGATION_NAME] = bond_attr_list
                promoted_bond._mode_target_map[_PROPAGATION_NAME] = [half_bond._mode_target_map[_TRANSITION_NAME][i] for i in level_indices]
                promoted_bond._mode_target_molar_amounts_map[_PROPAGATION_NAME] = [half_bond._mode_target_molar_amounts_map[_TRANSITION_NAME][i] for i in level_indices]
                retained_indices = [i for i in range(len(attr_list)) if i not in level_indices]
                if retained_indices:
                    promoted_bond._mode_attr_map[_TRANSITION_NAME] = [attr_list[i] for i in retained_indices]
                    promoted_bond._mode_target_map[_TRANSITION_NAME] = [half_bond._mode_target_map[_TRANSITION_NAME][i] for i in retained_indices]
                    promoted_bond._mode_target_molar_amounts_map[_TRANSITION_NAME] = [half_bond._mode_target_molar_amounts_map[_TRANSITION_NAME][i] for i in retained_indices]
                if half_bond.has_mode_bonds(_TERMINATION_NAME):
                    promoted_bond._mode_attr_map[_TERMINATION_NAME] = list(half_bond._mode_attr_map[_TERMINATION_NAME])
                    promoted_bond._mode_target_map[_TERMINATION_NAME] = list(half_bond._mode_target_map[_TERMINATION_NAME])
                    promoted_bond._mode_target_molar_amounts_map[_TERMINATION_NAME] = list(half_bond._mode_target_molar_amounts_map[_TERMINATION_NAME])
                promoted_bond.parent = native_parent
                promoted_bonds.append(promoted_bond)
            self._open_half_bond_map[bucket_id] = kept_bonds
        for promoted_bond in promoted_bonds:
            try:
                self._open_half_bond_map[owner_sto_atom_id] += [promoted_bond]
            except KeyError:
                self._open_half_bond_map[owner_sto_atom_id] = [promoted_bond]
        return len(promoted_bonds)

    def _transition_graph_single_bucket(self, sto_atom_id, sto_gen_id, rng):
        # Early exit if no transition necessary
        if len(self.get_open_half_bonds(sto_atom_id)[0]) < 1:
            return sto_atom_id, False

        half_bonds = self._open_half_bond_map[sto_atom_id]

        transition_bond, non_used_half_bonds = self._pop_random_bond(half_bonds, sto_atom_id, sto_gen_id, rng)

        if transition_bond is None:
            # No bond in this bucket carries an edge at the requested level:
            # a deterministic dead-end verdict (the selection is level-aware,
            # so no compatible bond can have been passed over).
            return sto_atom_id, False

        # only keep target_attr and target_idx of the requested stochastic level (sto_gen_id)
        all_target_attr, all_target_idx, all_molar_amounts = transition_bond.get_mode_bonds(_TRANSITION_NAME)

        filtered_indices = [i for i, attr in enumerate(all_target_attr) if _transition_competes_at(attr, sto_gen_id)]

        if not filtered_indices:
            raise RuntimeError("A popped transition bond carries no edge at the level it was selected for. This is a bug, please report on github.")

        target_attr = [all_target_attr[i] for i in filtered_indices]
        target_idx = [all_target_idx[i] for i in filtered_indices]
        all_target_amounts = [all_molar_amounts[i] for i in filtered_indices]

        target_weights = np.asarray([attr[_TRANSITION_NAME] for attr in target_attr])
        if sto_gen_id >= 0:
            # The level's repeat units compete by weight times molar amount, and a
            # target inside a nested repeat unit competes on, level by level.
            target_weights = _level_target_weights(self.generative_graph, target_idx, target_weights, all_target_amounts, sto_gen_id)
        # A -1 (global) level has no slot in unit_molar_amounts (a negative index would
        # silently read the last SO's slot, same guard as trigger_global_transitions):
        # its weights stand as they are.
        target_id = self.stochastic_tracker.choose(
            rng,
            len(target_idx),
            target_weights,
            "transition target selection",
        )

        selected_target_idx = target_idx[target_id]

        selected_attr = self.gen_edge_attr_to_bond_attr(target_attr[target_id])
        selected_target_sto_gen_id = self.generative_graph.nodes[selected_target_idx]["stochastic_id_tree"][0]

        selected_target_sto_parent_id = self.generative_graph.nodes[selected_target_idx]["stochastic_id_tree"][1:]

        new_sto_atom_id, parent_list = self.stochastic_tracker.register_parent_atom_instances(selected_target_sto_gen_id, sto_atom_id, selected_target_sto_parent_id)

        # Transfer the source bucket's remaining same-level transition bonds,
        # converted to propagation, to the instance OF THE FIRED LEVEL. When
        # the target lies inside a nested stochastic object (own instance, own
        # MW draw) that owner differs from new_sto_atom_id: filing the bonds
        # under the landing instance pooled every sibling junction into its
        # one draw, and the terminate-time wipe then destroyed the unfired
        # ones (graft architectures could never reach the outer target). For
        # targets at the fired level itself the two owners coincide (star
        # initiators, outer-level graft-from), keeping that behavior intact.
        if sto_gen_id < 0 or selected_target_sto_gen_id == sto_gen_id:
            owner_sto_atom_id = new_sto_atom_id
        elif self.stochastic_tracker._stochastic_atom_id_to_gen_id[sto_atom_id] == sto_gen_id and not self.stochastic_tracker.is_terminated(sto_atom_id):
            owner_sto_atom_id = sto_atom_id
        else:
            # Nearest LIVE instance at the fired level. Liveness is required:
            # the root/inter-object continuation fires from a source
            # terminate_graph has already finalized, and a terminated bucket
            # is never grown, rescued, or capped again — filing the converted
            # bonds there would strand them, termination modes and all. The
            # source's ancestry serves the live cases (the rescue flavor); the
            # landing target's freshly registered parent chain serves a
            # terminated source whose target lies under the fired level. No
            # live instance at all means the level fired after its last
            # instance finished. No valid string reaches that today (the
            # own-level transition sites a bucket can hold are an initiator's,
            # consumed at sampling's first step, or a block-to-block join that
            # nothing fires yet), so fail loudly rather than file the sites
            # under another level's bucket, where propagation would fire them
            # as that level's own growth.
            owner_sto_atom_id = None
            candidates = list(reversed(self.stochastic_tracker.parent_map.get(sto_atom_id, []))) + list(reversed(parent_list))
            for ancestor in candidates:
                if self.stochastic_tracker._stochastic_atom_id_to_gen_id[ancestor] == sto_gen_id and not self.stochastic_tracker.is_terminated(ancestor):
                    owner_sto_atom_id = ancestor
                    break
            if owner_sto_atom_id is None:
                raise RuntimeError(
                    f"A level-{sto_gen_id} transition fired from a finished instance and no live instance of that level exists, "
                    "in the source's ancestry or the target's parent chain, to take custody of its remaining sites. This is a bug, please report on github."
                )

        # Converted bonds become ordinary members of the owner's pool: tag
        # them with the owner level's native parent value so prefer_parent
        # ranks them exactly like the owner's own bonds.
        owner_parents = self.stochastic_tracker.parent_map.get(owner_sto_atom_id, [])
        owner_native_parent = self.stochastic_tracker._stochastic_atom_id_to_gen_id[owner_parents[-1]] if owner_parents else -2

        list_of_new_bonds = []
        list_of_bond_idx_to_delete = []

        for j, half_bond in enumerate(half_bonds):
            prop_attr_list = half_bond._mode_attr_map.get(_TRANSITION_NAME, [])
            # A forced exit at the fired level is neither converted nor dropped: it stays a
            # transition mode on the transferred copy and fires at its own instance's finalization.
            fired_level_indices = [i for i, attr in enumerate(prop_attr_list) if _transition_competes_at(attr, sto_gen_id)]
            if not fired_level_indices:
                # No transition edge at the fired level: leave the bond
                # untouched in its bucket. Other levels' continuations (-1
                # arms for trigger_global_transitions, levels a later call
                # must fire) would be silently truncated by a mode-less copy,
                # and termination-only bonds (e.g. outer-declared side-port
                # caps) must keep their custody for the terminated-descendant
                # scan — a stripped duplicate of them in an ancestor bucket
                # masked that bucket's real growth bonds via prefer_parent
                # and stalled the molecule before its terminators fired.
                continue

            # Shallow copy: all three mode maps are rebound below, the other
            # attributes are immutable, and deepcopy dragged a full copy of the
            # generative graph along via half_bond._graph.
            new_stochastic_bond = copy.copy(half_bond)
            new_stochastic_bond._mode_attr_map = {}
            new_stochastic_bond._mode_target_map = {}
            new_stochastic_bond._mode_target_molar_amounts_map = {}

            list_of_bond_idx_to_delete.append(j)
            if half_bond.gen_hierarchy == transition_bond.gen_hierarchy and half_bond not in non_used_half_bonds:
                bond_attr_list = copy.deepcopy([prop_attr_list[i] for i in fired_level_indices])
                for bond_attr in bond_attr_list:
                    bond_attr[_PROPAGATION_NAME] = bond_attr[_TRANSITION_NAME]
                    bond_attr[_TRANSITION_NAME] = 0
                new_stochastic_bond._mode_attr_map[_PROPAGATION_NAME] = bond_attr_list
                new_stochastic_bond._mode_target_map[_PROPAGATION_NAME] = [half_bond._mode_target_map[_TRANSITION_NAME][i] for i in fired_level_indices]
                new_stochastic_bond._mode_target_molar_amounts_map[_PROPAGATION_NAME] = [half_bond._mode_target_molar_amounts_map[_TRANSITION_NAME][i] for i in fired_level_indices]
                retained_indices = [i for i in range(len(prop_attr_list)) if i not in fired_level_indices]
                if retained_indices:
                    # A mixed bond also carries other-level transition
                    # edges: keep them as transition modes on the
                    # transferred copy so their continuations survive for
                    # their own level's call.
                    new_stochastic_bond._mode_attr_map[_TRANSITION_NAME] = [prop_attr_list[i] for i in retained_indices]
                    new_stochastic_bond._mode_target_map[_TRANSITION_NAME] = [half_bond._mode_target_map[_TRANSITION_NAME][i] for i in retained_indices]
                    new_stochastic_bond._mode_target_molar_amounts_map[_TRANSITION_NAME] = [half_bond._mode_target_molar_amounts_map[_TRANSITION_NAME][i] for i in retained_indices]
                if half_bond.has_mode_bonds(_TERMINATION_NAME):
                    # Termination modes ride along with the converted copy, as
                    # in promote_level_transitions: the copy holds the same
                    # valence slot under the owner's custody, so a site the
                    # owner never grows is capped by its declared terminators
                    # instead of finalizing bare. The owner's own average-cap
                    # estimate reads the same bucket and level stamp that its
                    # terminate pass fires, so the moved cap stays priced.
                    new_stochastic_bond._mode_attr_map[_TERMINATION_NAME] = list(half_bond._mode_attr_map[_TERMINATION_NAME])
                    new_stochastic_bond._mode_target_map[_TERMINATION_NAME] = list(half_bond._mode_target_map[_TERMINATION_NAME])
                    new_stochastic_bond._mode_target_molar_amounts_map[_TERMINATION_NAME] = list(half_bond._mode_target_molar_amounts_map[_TERMINATION_NAME])

            if not new_stochastic_bond.has_any_bonds():
                # Hierarchy-filtered or non-used old-SO bonds are retired
                # whole: the fired-level edges are deliberately dropped with
                # the source entry, and (as on main) any termination modes or
                # other levels' transition edges they carried die with them —
                # the mode-less copy serves no consumer and would pollute the
                # owner bucket.
                continue
            new_stochastic_bond.parent = owner_native_parent
            list_of_new_bonds.append(new_stochastic_bond)

        self._open_half_bond_map[sto_atom_id] = [bond for j, bond in enumerate(half_bonds) if j not in list_of_bond_idx_to_delete]

        for bond in list_of_new_bonds:
            try:
                self._open_half_bond_map[owner_sto_atom_id] += [bond]
            except KeyError:
                self._open_half_bond_map[owner_sto_atom_id] = [bond]

        other_graph = _PartialAtomGraph(self.generative_graph, self.static_graph, selected_target_idx, self.stochastic_tracker, new_sto_atom_id, rng)

        other_target_idx = other_graph.pop_target_open_half_bond(new_sto_atom_id, selected_target_idx)
        pre_merge_watermark = self._atom_id
        self.merge(other_graph, transition_bond, other_target_idx, selected_attr)
        self.stochastic_tracker.count_placed_unit(selected_target_idx, new_sto_atom_id)
        last_unit = self.add_new_unit_and_bond(pre_merge_watermark)
        self.add_unit_to_sequence(last_unit)
        self.nested_transition(new_sto_atom_id, rng)

        return new_sto_atom_id, True

    def propagate_graph(self, sto_atom_id, rng, prefer_parent_bonds):

        def pop_random_stochastic_bond():
            # Find a transition bond
            stochastic_idx = []
            propagation_weight = []
            for i, half_bond in zip(*self.get_open_half_bonds(sto_atom_id, prefer_parent=prefer_parent_bonds), strict=False):
                if half_bond.propagation_suitable:
                    # TODO carefully check if stochastic bonds have the right weight here!
                    propagation_weight += [half_bond.weight]
                    stochastic_idx += [i]
            propagation_weight = np.asarray(propagation_weight)
            stochastic_prob = None
            if len(propagation_weight) > 0:
                stochastic_prob = self.stochastic_tracker.normalized_probabilities(
                    propagation_weight,
                    "stochastic growth bond draw",
                )
            stochastic_half_bond = None

            # Select one of them
            if len(stochastic_idx) > 0:
                selected_stochastic_idx = rng.choice(stochastic_idx, p=stochastic_prob)
                stochastic_half_bond = self._open_half_bond_map[sto_atom_id].pop(selected_stochastic_idx)

            return stochastic_half_bond

        stochastic_bond = pop_random_stochastic_bond()

        if stochastic_bond is None:
            raise IncompleteStochasticGeneration(self)

        target_attr, target_idx, all_target_molar_amounts = stochastic_bond.get_mode_bonds(_PROPAGATION_NAME)
        gen_sto_id = self.stochastic_tracker._stochastic_atom_id_to_gen_id[sto_atom_id]
        # The level's repeat units compete by weight times molar amount, and a target
        # inside a nested repeat unit competes on, level by level.
        target_weights = _level_target_weights(self.generative_graph, target_idx, [attr[_PROPAGATION_NAME] for attr in target_attr], all_target_molar_amounts, gen_sto_id)
        target_id = self.stochastic_tracker.choose(
            rng,
            len(target_idx),
            target_weights,
            "stochastic growth target selection",
        )
        selected_target_idx = target_idx[target_id]
        selected_attr = self.gen_edge_attr_to_bond_attr(target_attr[target_id])
        selected_target_sto_gen_id = self.generative_graph.nodes[selected_target_idx]["stochastic_id_tree"][0]
        selected_target_sto_parent_id = self.generative_graph.nodes[selected_target_idx]["stochastic_id_tree"][1:]
        new_sto_atom_id = sto_atom_id
        if self.stochastic_tracker._stochastic_atom_id_to_gen_id[sto_atom_id] != selected_target_sto_gen_id:
            for existing_atom_id in reversed(self.stochastic_tracker.get_unterminated_sto_atom_ids()):
                if self.stochastic_tracker._stochastic_atom_id_to_gen_id[existing_atom_id] == selected_target_sto_gen_id:
                    new_sto_atom_id = existing_atom_id
                    break

            if new_sto_atom_id == sto_atom_id:
                new_sto_atom_id, parent_list = self.stochastic_tracker.register_parent_atom_instances(selected_target_sto_gen_id, sto_atom_id, selected_target_sto_parent_id)
                # new_sto_atom_id = self.stochastic_tracker.register_new_atom_instance(selected_target_sto_gen_id, sto_atom_id, None, False)
            # self.stochastic_tracker.terminate(sto_atom_id)

        other_graph = _PartialAtomGraph(self.generative_graph, self.static_graph, selected_target_idx, self.stochastic_tracker, new_sto_atom_id, rng)

        other_half_bond_atom_idx = other_graph.pop_target_open_half_bond(new_sto_atom_id, selected_target_idx)
        pre_merge_watermark = self._atom_id
        self.merge(other_graph, stochastic_bond, other_half_bond_atom_idx, selected_attr)
        self.stochastic_tracker.count_placed_unit(selected_target_idx, new_sto_atom_id)
        last_unit = self.add_new_unit_and_bond(pre_merge_watermark)
        self.add_unit_to_sequence(last_unit)
        self.nested_transition(new_sto_atom_id, rng)
        return new_sto_atom_id

    def nested_transition(self, sto_atom_id, rng):

        def pop_nested_bonds():
            if sto_atom_id not in self._open_half_bond_map:
                return []
            if all(half_bond._special_target is None for half_bond in self._open_half_bond_map[sto_atom_id]):
                # Common case (no nested special targets): skip the rebuild.
                return []

            # Find a transition bond
            normal_bonds = []
            special_bonds = []

            for half_bond in self._open_half_bond_map[sto_atom_id]:
                if half_bond._special_target is not None:
                    special_bonds += [half_bond]
                else:
                    normal_bonds += [half_bond]
            self._open_half_bond_map[sto_atom_id] = normal_bonds

            return special_bonds

        for nested_transition_bond in pop_nested_bonds():
            selected_target_idx, selected_edge_attr = nested_transition_bond._special_target
            selected_attr = self.gen_edge_attr_to_bond_attr(selected_edge_attr)
            selected_target_sto_gen_id = self.generative_graph.nodes[selected_target_idx]["stochastic_id_tree"][0]

            new_sto_atom_id = sto_atom_id
            if self.stochastic_tracker._stochastic_atom_id_to_gen_id[sto_atom_id] != selected_target_sto_gen_id:
                for existing_atom_id in reversed(self.stochastic_tracker.get_unterminated_sto_atom_ids()):
                    if self.stochastic_tracker._stochastic_atom_id_to_gen_id[existing_atom_id] == selected_target_sto_gen_id:
                        new_sto_atom_id = existing_atom_id
                        break

                if new_sto_atom_id == sto_atom_id:
                    # Register with the FULL ancestor chain: add_molw credits only the
                    # ancestors listed in parent_map, so a single-parent entry starves
                    # grandparent SOs of grandchild mass and they overshoot their target.
                    selected_target_sto_parent_id = self.generative_graph.nodes[selected_target_idx]["stochastic_id_tree"][1:]
                    new_sto_atom_id, _parent_list = self.stochastic_tracker.register_parent_atom_instances(selected_target_sto_gen_id, sto_atom_id, selected_target_sto_parent_id)

            other_graph = _PartialAtomGraph(self.generative_graph, self.static_graph, selected_target_idx, self.stochastic_tracker, new_sto_atom_id, rng)

            other_half_bond_atom_idx = other_graph.pop_target_open_half_bond(new_sto_atom_id, selected_target_idx)

            pre_merge_watermark = self._atom_id
            self.merge(other_graph, nested_transition_bond, other_half_bond_atom_idx, selected_attr)
            self.stochastic_tracker.count_placed_unit(selected_target_idx, new_sto_atom_id)
            last_unit = self.add_new_unit_and_bond(pre_merge_watermark)
            self.add_unit_to_sequence(last_unit)
            self.nested_transition(new_sto_atom_id, rng)

    def fire_forced_exits(self, sto_atom_id, rng):
        """Fire every forced exit the finalized instance ``sto_atom_id`` owes; return how many.

        A forced exit (``transition_role`` FORCED_EXIT) is the literal text that follows a
        nested stochastic object inside a unit, or a sibling object joined to it directly:
        chemistry of the enclosing unit that must not depend on a later draw. It fires here,
        after the instance's own end groups and before its remaining sites are capped or
        promoted, whether or not the owner has parked. An exit that also leaves an enclosing
        object (the nested object ends that object's repeat unit) is owed by the outermost
        object it leaves and fires at that object's finalization; until then it rides with
        its site. The custody set is the instance's bucket plus its terminated descendants'
        buckets, as terminate_graph scans it; bonds fire in bucket order so a seeded run
        stays reproducible.
        """
        fired = 0
        gen_id = self.stochastic_tracker._stochastic_atom_id_to_gen_id[sto_atom_id]
        for bucket_id in self._custody_bucket_ids(sto_atom_id):
            for half_bond in list(self._open_half_bond_map.get(bucket_id, [])):
                if any(_forced_exit_owner(self.generative_graph, half_bond, attr) == gen_id for attr in half_bond._mode_attr_map.get(_TRANSITION_NAME, [])):
                    self._fire_forced_exit(bucket_id, half_bond, sto_atom_id, rng)
                    fired += 1
        return fired

    def _fire_forced_exit(self, bucket_id, half_bond, sto_atom_id, rng):
        all_attr, all_idx, all_molar = half_bond.get_mode_bonds(_TRANSITION_NAME)
        gen_id = self.stochastic_tracker._stochastic_atom_id_to_gen_id[sto_atom_id]
        indices = [i for i, attr in enumerate(all_attr) if _forced_exit_owner(self.generative_graph, half_bond, attr) == gen_id]
        # Several targets means a join into an object with several units: the
        # first unit is drawn like every other transition target, level by level
        # from the joined object (the one just below the exit's stamp), by weight
        # times molar amount (a unit declared with amount 0 is never entered). A
        # literal tail has one target.
        stamp = all_attr[indices[0]][_EDGE_STOCHASTIC_ID_NAME]
        trees = [list(self.generative_graph.nodes[all_idx[i]]["stochastic_id_tree"]) for i in indices]
        joined = {stamp if tree[0] == stamp else tree[tree.index(stamp) - 1] for tree in trees}
        if len(joined) == 1:
            weights = _level_target_weights(self.generative_graph, [all_idx[i] for i in indices], [all_attr[i][_TRANSITION_NAME] for i in indices], [all_molar[i] for i in indices], joined.pop())
        else:
            weights = np.asarray([all_attr[i][_TRANSITION_NAME] * all_molar[i][tree[0]] for i, tree in zip(indices, trees, strict=True)], dtype=float)
        if len(indices) == 1 and weights[0] > 0:
            chosen = indices[0]
        else:
            chosen = indices[self.stochastic_tracker.choose(rng, len(indices), weights, "forced exit target selection")]
        target_idx = all_idx[chosen]
        selected_attr = self.gen_edge_attr_to_bond_attr(all_attr[chosen])
        tracker = self.stochastic_tracker
        target_tree = self.generative_graph.nodes[target_idx]["stochastic_id_tree"]
        target_gen_id = target_tree[0]

        # The instance that receives the fragment and its mass. A literal tail belongs to
        # the finalized instance's own ancestor at the target's level, parked or not, taken
        # from its recorded parent chain. A join into a sibling object registers that
        # object's instance now, at the first object's finalization, under the ancestors the
        # two share: an instance is created by the fire that attaches its first unit. When
        # the joined object's repeat unit begins with a nested object, the target atom sits
        # deeper, and every level between the shared ancestors and it is registered,
        # outermost first.
        target_sto_atom_id = None
        parent_list = tracker.parent_map.get(sto_atom_id, [])
        for ancestor in reversed(parent_list):
            if tracker._stochastic_atom_id_to_gen_id[ancestor] == target_gen_id and not tracker.is_terminated(ancestor):
                target_sto_atom_id = ancestor
                break
        if target_sto_atom_id is None:
            chain = [ancestor for ancestor in parent_list if tracker._stochastic_atom_id_to_gen_id[ancestor] in target_tree]
            shared_gen_ids = {tracker._stochastic_atom_id_to_gen_id[ancestor] for ancestor in chain}
            for gen_id in [gen_id for gen_id in reversed(target_tree) if gen_id >= 0 and gen_id not in shared_gen_ids]:
                parent_expected_molw = tracker._nested_budget(chain[-1]) if chain else None
                new_sto_atom_id = tracker.register_new_atom_instance(gen_id, sto_atom_id, parent_expected_molw, False)
                if chain:
                    tracker.parent_map[new_sto_atom_id] = list(chain)
                chain.append(new_sto_atom_id)
            target_sto_atom_id = chain[-1]
        if _DECISION_TRACE is not None:
            _DECISION_TRACE.append({"kind": "forced_exit", "id": sto_atom_id, "bucket": bucket_id, "target": target_sto_atom_id, "target_gen": target_gen_id})

        self._open_half_bond_map[bucket_id].remove(half_bond)
        other_graph = _PartialAtomGraph(self.generative_graph, self.static_graph, target_idx, tracker, target_sto_atom_id, rng)
        other_target_idx = other_graph.pop_target_open_half_bond(target_sto_atom_id, target_idx)
        pre_merge_watermark = self._atom_id
        self.merge(other_graph, half_bond, other_target_idx, selected_attr)
        tracker.count_placed_unit(target_idx, target_sto_atom_id)
        last_unit = self.add_new_unit_and_bond(pre_merge_watermark)
        self.add_unit_to_sequence(last_unit)
        self.nested_transition(target_sto_atom_id, rng)

    def add_new_unit_and_bond(self, pre_merge_watermark):
        # `pre_merge_watermark` is self._atom_id captured BEFORE the most recent
        # merge: merge() relabels incoming nodes to ids >= that watermark, so the
        # newly added unit is exactly the nodes at or above it.
        # TODO: add bonds to units as in add_unit_to_sequence so mol_graph_to_rdkit_mol can be simpler
        if not self.collect_info:
            return None
        current_atom_graph = self.atom_graph
        new_nodes = [node for node in current_atom_graph.nodes() if node >= pre_merge_watermark]
        # Copy only the new unit (deepcopy of the whole molecule made generation
        # quadratic in chain length). The copy lists its nodes in ascending id
        # order, as the molecule does; a subgraph view lists a small node set
        # in set order, which varies with the ids.
        members = set(new_nodes)
        added_atom_graph = current_atom_graph.__class__(**deepcopy(current_atom_graph.graph))
        added_atom_graph.add_nodes_from((node, deepcopy(current_atom_graph.nodes[node])) for node in new_nodes)
        added_atom_graph.add_edges_from((u, v, deepcopy(data)) for u, v, data in current_atom_graph.edges(new_nodes, data=True) if u in members and v in members)
        # A merge fires exactly one half-bond, so at most one edge crosses the
        # watermark; if that invariant ever breaks, this keeps only the last.
        edge_to_add = None
        for u, v in current_atom_graph.edges():
            if v >= pre_merge_watermark > u:
                edge_to_add = current_atom_graph.nodes[u]["origin_idx"], current_atom_graph.nodes[v]["origin_idx"]

        if edge_to_add is not None:
            if edge_to_add in self.bonds_idx:
                self.bonds_idx[edge_to_add] += 1
            else:
                self.bonds_idx[edge_to_add] = 1

        if added_atom_graph.number_of_nodes() > 0:
            old_unit = None
            for _node, data in added_atom_graph.nodes(data=True):
                for unit in self.units:
                    for _other_node, other_data in unit.nodes(data=True):
                        if data["origin_idx"] == other_data["origin_idx"]:
                            old_unit = unit
                            break
            if old_unit is None:
                self.units[added_atom_graph] = 1
            else:
                self.units[old_unit] += 1
        if added_atom_graph.number_of_nodes() > 0:
            return added_atom_graph
        else:
            return None

    def _add_sequence_connection_stub(self, unit, anchor, far_side):
        """Create a neutral, non-aromatic dummy with far-side provenance.

        The realized junction bond order is preserved, but its aromatic flag is
        not: a stub is a non-ring dummy, and an aromatic bond to it cannot be
        kekulized (AtomKekulizeException, 'non-ring atom marked aromatic').
        """
        source_data = self.atom_graph.nodes[far_side]
        stub_data = {
            "origin_idx": deepcopy(source_data["origin_idx"]),
            "atomic_num": 0,
            _AROMATIC_NAME: False,
            "charge": 0,
            "num_explicit_h": -1,
            _CONNECTOR_PLACEHOLDER_NAME: False,
            "connection": self.current_connection,
        }
        stub = "C" + str(self.current_connection)
        stub_edge = deepcopy(self.atom_graph.edges[anchor, far_side])
        # The stub stands for the far atom in the stereo references of the fragment.
        anchor_atom = anchor if not _is_connector_placeholder(self.atom_graph.nodes[anchor]) else next(n for n in self.atom_graph.neighbors(anchor) if n != far_side)
        far_atom = far_side if not _is_connector_placeholder(source_data) else next(n for n in self.atom_graph.neighbors(far_side) if n != anchor)
        if stub_edge.get(_CIS_TRANS_FROM_NAME, anchor_atom) != anchor_atom:
            stub_edge[_CIS_TRANS_FROM_NAME] = stub
        if anchor == anchor_atom and _CHIRAL_NEIGHBORS_NAME in unit.nodes[anchor]:
            live = self.atom_graph.nodes[anchor][_CHIRAL_NEIGHBORS_NAME]
            unit.nodes[anchor][_CHIRAL_NEIGHBORS_NAME] = [stub if neighbor == far_atom else kept for neighbor, kept in zip(live, unit.nodes[anchor][_CHIRAL_NEIGHBORS_NAME], strict=True)]
        stub_edge[_AROMATIC_NAME] = False
        unit.add_node(stub, **stub_data)
        unit.add_edge(anchor, stub, **stub_edge)
        self.current_connection += 1

    def add_unit_to_sequence(self, last_unit):
        added_unit = deepcopy(last_unit)
        if added_unit is None:
            return
        if len(self.sequence) == 0:
            self.sequence.append([added_unit])
            return
        if len(self.sequence) == 1:
            self.sequence.append([added_unit])
            self.terminal_units.append(added_unit)
            initiator = self.sequence[0][0]
            for u, v in self.atom_graph.edges():
                if ((u, v) not in added_unit.edges()) and (v in added_unit.nodes()):
                    self._add_sequence_connection_stub(initiator, u, v)
            return

        connection = None
        for u, v in self.atom_graph.edges():
            if ((u, v) not in added_unit.edges()) and (v in added_unit.nodes()):
                connection = (u, v)
        if connection is None:
            pass
        else:
            (u, v) = connection
            found_connection = False
            for sequence_idx in range(len(self.sequence)):
                sequence = self.sequence[sequence_idx]
                for unit in sequence:
                    for node in unit.nodes():
                        if node == u:
                            found_connection = True
                            if unit in self.terminal_units:
                                self.terminal_units.remove(unit)
                                self.terminal_units.append(added_unit)
                                self.sequence[sequence_idx].append(added_unit)
                            else:
                                self._add_sequence_connection_stub(unit, u, v)
                                self.terminal_units.append(added_unit)
                                self.sequence.append([added_unit])
                            break
                        if found_connection:
                            break
                    if found_connection:
                        break
                if found_connection:
                    break


class EnsembleCreator:
    """Generate molecules from a graph with explicit connector placeholders.

    User wildcard atoms remain valid for parsing and graph export, but raise
    UnsupportedWildcardGeneration here, before any sampling. Legacy graphs
    containing unmarked zero-number nodes must be rebuilt from their input
    strings or explicitly migrated with mark_legacy_connector_placeholders;
    model-generated graphs must supply explicit flags in their
    producer. Placeholder identity cannot be recovered from topology.
    Python and NumPy boolean flags are accepted; NumPy flags are normalized
    to Python booleans in the creator's copy without changing the input graph,
    and a flag omitted on a real atom is filled in as False there.
    """

    def __init__(self, generative_graph):

        self._generative_graph = generative_graph.copy()
        wildcard_nodes = []
        placeholder_nodes = []
        for node, data in self._generative_graph.nodes(data=True):
            atomic_num = data["atomic_num"] = _atomic_number(node, data)
            # The copy carries the flag on every node: a legacy graph that omits
            # it on a real atom means False, so unit subgraphs stay uniform.
            placeholder = _connector_placeholder_flag(node, data)
            data[_CONNECTOR_PLACEHOLDER_NAME] = placeholder
            # Derived export annotations are re-derived at export; a template
            # restored from a JSON file must not carry them into the copy.
            for field in _DERIVED_NODE_FIELDS:
                data.pop(field, None)
            if atomic_num < 0:
                # Negative numbers label non-atom graph objects (descriptors); the
                # sampler would otherwise fail deep inside RDKit atom construction.
                raise IncompatibleGenerativeGraphSchema(
                    "atomic_num",
                    "nodes",
                    node_id=node,
                    reason="invalid",
                    detail=(
                        f"Expected a non-negative integer; received {atomic_num!r}. Negative values label non-atom "
                        "graph objects such as bond descriptors: build the graph with include_bond_connectors=False."
                    ),
                )
            if placeholder:
                placeholder_nodes.append(node)
            elif atomic_num == 0:
                wildcard_nodes.append(node)

        if wildcard_nodes:
            node = wildcard_nodes[0]
            # Unit labels can be derived for ML graphs too; source text is
            # optional parser provenance. Preserve the node diagnostic even
            # when malformed graph data prevents label derivation.
            unit_id = None
            unit_text = None
            try:
                labels = derive_unit_labels(self._generative_graph)
            except (KeyError, TypeError, ValueError, AttributeError, nx.NetworkXException):
                labels = None
            if labels is not None:
                unit_id = labels.unit_id.get(node)
                unit_text = _verified_unit_texts(self._generative_graph, labels).get(unit_id)
            raise UnsupportedWildcardGeneration(node, unit_id, unit_text)

        # Sampling filters every non-static decision by the per-edge stochastic id;
        # a graph built against the older schema (per-edge 'hierarchy') would not
        # error but silently generate truncated, end-group-less molecules.
        for u, v, edge_data in self._generative_graph.edges(data=True):
            if _EDGE_STOCHASTIC_ID_NAME not in edge_data:
                raise IncompatibleGenerativeGraphSchema(_EDGE_STOCHASTIC_ID_NAME)
            # Sampling decides forced fires by the transition role; a graph written before the
            # field existed, or one that contradicts its own weights and stamps, is refused.
            _check_transition_role((u, v), edge_data)

        _check_chiral_positions(self._generative_graph)

        self._distributions = self._load_distributions()
        self._static_graph = self._create_static_graph(self.generative_graph)
        # A placeholder is one half of a split atom. Its sole static neighbor
        # must be real, so contraction always has an anchor in every output mode.
        for node in placeholder_nodes:
            neighbors = _static_neighbors(self._static_graph, node)
            static_degree = len(neighbors)
            if static_degree != 1:
                detail = f"A connector placeholder must have exactly one static neighbor, its split atom; found {static_degree}."
            else:
                anchor = next(iter(neighbors))
                if self._generative_graph.nodes[anchor]["atomic_num"] > 0:
                    continue
                detail = f"A connector placeholder's static neighbor must be a real atom; node {anchor!r} is another placeholder."
            raise IncompatibleGenerativeGraphSchema(_CONNECTOR_PLACEHOLDER_NAME, "nodes", node_id=node, reason="invalid", detail=detail)
        self._static_proof_supported = all(u == v or self._static_graph.has_edge(v, u) for u, v in self._static_graph.edges())

        # The static partition: a unit is one static-connected component.
        static_components = tuple(frozenset(component) for component in nx.connected_components(self._static_graph.to_undirected(as_view=True)))
        self._static_components = static_components
        self._node_to_static_component = {node: component_id for component_id, component in enumerate(static_components) for node in component}
        # derive_unit_labels orders each component's atoms by template insertion order.
        # Store that position on the private static graph shared by all samples.
        unit_sizes = [0] * len(static_components)
        for node, data in self._static_graph.nodes(data=True):
            component = self._node_to_static_component[node]
            data[_UNIT_ATOM_NAME] = unit_sizes[component]
            unit_sizes[component] += 1
        self._starting_node_idx, self._starting_node_weight = self._create_init_weights(self.generative_graph)

        self._repeat_unit_starting_node_idx, self._repeat_unit_starting_node_weight = self._create_repeat_units_as_source(self.generative_graph)

        # Binds the count laws of self._distributions in place: every chain samples from these objects.
        self._count_law_bindings, self._count_law_offsets, self._counted_units = _bind_count_laws(
            self._generative_graph,
            self._distributions,
            static_components,
            self._node_to_static_component,
            dict(zip(self._starting_node_idx, self._starting_node_weight, strict=True)),
            dict(zip(self._repeat_unit_starting_node_idx, self._repeat_unit_starting_node_weight, strict=True)),
        )
        self._statically_empty_nested_mw_sto_gen_ids = self._find_statically_empty_nested_mw_sto_gen_ids()
        self._warn_overlapping_nested_distributions()
        if self._static_proof_supported:
            (
                self._provably_dead_construction_states,
                self._provably_immediate_zero_components,
            ) = self._find_provably_dead_construction_states()
            self._provably_zero_termination_states = self._find_provably_zero_termination_states()
        else:
            self._provably_dead_construction_states = frozenset()
            self._provably_immediate_zero_components = frozenset()
            self._provably_zero_termination_states = frozenset()
        self._source_provably_dead_cache = {}

        # A sticky branch flag is insufficient on its own: several positive
        # sources (or repeat-unit choices) may all converge on the same dead
        # nested expansion.  This conservative proof overrides that flag only
        # when every source with nonzero selection probability is known dead.
        self._automatic_zero_support_is_unavoidable = {
            False: self._all_reachable_sources_are_provably_dead(
                self._starting_node_idx,
                self._starting_node_weight,
            ),
            True: self._all_reachable_sources_are_provably_dead(
                self._repeat_unit_starting_node_idx,
                self._repeat_unit_starting_node_weight,
            ),
        }
        # Both weight vectors are immutable after this point, so whether the
        # automatic source draw branches is a per-mode constant.
        self._automatic_source_is_conditional = {
            False: np.count_nonzero(np.asarray(self._starting_node_weight) > 0.0) > 1,
            True: np.count_nonzero(np.asarray(self._repeat_unit_starting_node_weight) > 0.0) > 1,
        }

    def _load_distributions(self):
        """Deserialize the per-object molecular-weight distributions from a private copy of the graph's vectors."""
        nodes = self._generative_graph.nodes
        if not nodes:
            return []
        # The copied graph still shares its vectors with the caller's graph; sampling and export both read this snapshot.
        serial_vectors = deepcopy(nodes[next(iter(nodes))]["molecular_weight_distribution"])
        for node in nodes:
            nodes[node]["molecular_weight_distribution"] = serial_vectors
        return [StochasticDistribution.from_serial_vector(list(vector)) for vector in serial_vectors]

    def _find_statically_empty_nested_mw_sto_gen_ids(self):
        """Find nested MW draws whose truncated support is empty on every chain.

        A nested instance draws its target MW truncated to [1, parent budget],
        and the parent budget never exceeds the parent distribution's support
        upper bound for a mass-stopped parent. A count-law child entirely below
        the floor, or a child whose first eligible mass lies above the parent's
        ceiling (for a count law: no count the bounded draw can take under that
        ceiling), has no possible target, and so has a mass-law child entirely
        below the floor in a string with a count law. The caller checks whether
        a chain must enter that child. In a string without any count law a
        child below the floor is not in the set: such a string fails as it
        always did, chain by chain.
        """
        # A string without a count law keeps the errors it had before the floor was read here.
        has_count_law = self._counted_units is not None
        bounds = {}
        first_nested_mass = {}
        for sto_gen_id, distribution in enumerate(self._distributions):
            if distribution is None:
                continue
            try:
                lower, upper = distribution.support_mw()
                if not lower <= upper:  # Includes undefined (NaN) limits.
                    continue
                bounds[sto_gen_id] = (lower, upper)
                # The lightest target a nested draw can take: a count law only offers the masses
                # of whole repeat-unit counts, so its first mass above the 1 g/mol floor of the
                # nested budget can lie well above its support's lower end.
                first_nested_mass[sto_gen_id] = distribution.first_mw_at_or_above(1.0) if has_count_law else max(lower, 1.0)
            except (NotImplementedError, RuntimeError, TypeError, ValueError, OverflowError):
                bounds.pop(sto_gen_id, None)
                continue
        count_stopped = self._counted_units.count_stopped if self._counted_units is not None else frozenset()

        parent_ids = {}
        for _node, data in self._generative_graph.nodes(data=True):
            try:
                tree = data["stochastic_id_tree"]
                child = tree[0]
                parent = tree[1]
            except (KeyError, IndexError, TypeError):
                continue
            if not isinstance(child, (int, np.integer)) or child < 0:
                continue
            if not isinstance(parent, (int, np.integer)) or parent < 0:
                continue
            known = parent_ids.setdefault(int(child), int(parent))
            if known != int(parent):
                parent_ids[int(child)] = None

        empty_ids = set()
        for child, parent in parent_ids.items():
            if parent is None:
                continue
            child_bounds = bounds.get(child)
            parent_bounds = bounds.get(parent)
            if child_bounds is None or parent_bounds is None:
                continue
            child_lower = first_nested_mass[child]
            # A parent that stops on a repeat-unit count sets no budget for its nested objects.
            parent_upper = np.inf if parent in count_stopped else parent_bounds[1]
            # Positive infinity means a law has no draw at or above the nested floor,
            # even if the parent gives it an unlimited budget.
            below_floor = has_count_law and child_lower == math.inf
            above_budget = False
            if np.isfinite(child_lower) and np.isfinite(parent_upper):
                child_law = self._distributions[child]
                if isinstance(child_law, CountLaw):
                    # The counts the bounded draw itself can take under the largest budget. It reads a
                    # lattice mass within floating-point roundoff as that mass, so a comparison of the
                    # two floats would call a budget impossible that some chains meet.
                    counts = child_law._count_bounds(1.0, parent_upper)
                    above_budget = counts is None or counts[0] > counts[1]
                else:
                    above_budget = child_lower > parent_upper
            if below_floor or above_budget:
                empty_ids.add(child)

        return frozenset(empty_ids)

    def _warn_overlapping_nested_distributions(self):
        """Warn about the nested distributions that overlap the distribution of their parent.

        A nested stochastic object draws its target molecular weight below the
        target of a parent that stops on its mass.  The overlapped mass is the
        probability that a free draw of the nested distribution exceeds a draw
        of the parent's.  Every nested object is compared with its immediate
        parent, except under a parent that stops on a repeat-unit count
        (a resolved flory_schulz, and a resolved poisson unless its chains all start from one nested
        object and none of its repeat units holds one): such a parent sets no
        limit.
        """
        count_stopped = self._counted_units.count_stopped if self._counted_units is not None else frozenset()
        # An object whose units are all nested objects holds no node of its own, so every adjacent pair of a node's tree is registered.
        parent_of = {}
        for _node, data in self._generative_graph.nodes(data=True):
            tree = [int(level) for level in data["stochastic_id_tree"] if level >= 0]
            for child, parent in zip(tree, tree[1:], strict=False):
                if parent not in count_stopped:
                    parent_of[child] = parent

        distributions = self._distributions
        # A private generator keeps the check out of the random stream of the chains.
        rng = np.random.default_rng(0)
        draws = {}
        for sto_gen_id in sorted({*parent_of, *parent_of.values()}):
            try:
                # The check says nothing about a distribution by itself: a floating-point error neither warns nor raises here, it leaves a draw that is not finite.
                with np.errstate(all="ignore"):
                    samples = np.array([distributions[sto_gen_id].draw_mw(rng) for _ in range(_NESTED_OVERLAP_DRAWS)], dtype=float)
            except (NotImplementedError, RuntimeError, TypeError, ValueError, ArithmeticError, Warning):
                # A distribution that cannot draw is left to fail where it did before, when a chain asks it for a target.
                # Warning: a caller may turn warnings into errors.
                continue
            if np.isfinite(samples).all():
                draws[sto_gen_id] = samples

        def largest_target_within(count_law, limit):
            """Largest target the bounded draw of a count law reaches under a limit, -inf if it reaches none. The law's own rule:
            a limit within floating-point roundoff of one of its masses is that mass, a limit below its end-group mass admits nothing."""
            bounds = count_law._count_bounds(None, limit)
            return count_law.mw_of_count(bounds[1]) if bounds is not None and bounds[0] <= bounds[1] else -math.inf

        for child, parent in sorted(parent_of.items()):
            if child not in draws or parent not in draws:
                continue
            limits = draws[parent]
            if isinstance(distributions[child], CountLaw):
                limits = np.array([largest_target_within(distributions[child], limit) for limit in limits])
            overlapped_mass = float(np.mean(draws[child][:, None] > limits))
            if overlapped_mass > _NESTED_OVERLAP_THRESHOLD:
                warnings.warn(TruncatedNestedDistribution(str(distributions[child]), str(distributions[parent]), overlapped_mass, child, parent), stacklevel=2)

    def _find_provably_dead_construction_states(self):
        """Find ``(unit, consumed entry)`` states that must hit zero support.

        Special-target normalization happens while every static atom is built,
        so an empty group is fatal even if its half-bond is later discarded.
        Following a positive special target is different: the connection
        half-bond is consumed before ``nested_transition``, and nonpositive
        ``gen_weight`` half-bonds are never retained.  Keying the least fixed
        point by the consumed node preserves those runtime distinctions and
        prevents the conservative proof from declaring a viable unit fatal.
        Malformed data and unseeded cycles remain unknown (not dead).
        """
        graph = self._generative_graph
        groups_by_component = {component_id: [] for component_id in range(len(self._static_components))}
        immediate_zero_components = set()
        seed_dead_states = set()

        for component_id, component in enumerate(self._static_components):
            for node in component:
                try:
                    source_sto_id = graph.nodes[node]["stochastic_id_tree"][0]
                except (KeyError, IndexError, TypeError):
                    continue

                targets = []
                group_found = False
                group_unknown = False
                for _u, target, data in graph.out_edges(node, data=True):
                    try:
                        transition_weight = float(data[_TRANSITION_NAME])
                        target_tree = graph.nodes[target]["stochastic_id_tree"]
                        target_sto_id = target_tree[0]
                        is_special = (
                            not data["static"] and transition_weight > 0 and source_sto_id in target_tree[1:] and data.get(_EDGE_STOCHASTIC_ID_NAME) == target_sto_id and target_sto_id != -1
                        )
                    except (KeyError, IndexError, TypeError, ValueError):
                        continue

                    if not is_special:
                        continue
                    group_found = True
                    try:
                        molar_amount = graph.nodes[target]["unit_molar_amounts"][target_sto_id]
                        effective_weight = float(transition_weight * molar_amount)
                        target_component = self._node_to_static_component[target]
                    except (KeyError, IndexError, TypeError, ValueError):
                        group_unknown = True
                        continue

                    if not np.isfinite(effective_weight) or effective_weight < 0:
                        group_unknown = True
                    elif effective_weight > 0:
                        target_state = (target_component, target)
                        targets.append(target_state)
                        if target_sto_id in self._statically_empty_nested_mw_sto_gen_ids:
                            # Instantiating this nested object dies at its
                            # truncated MW draw before any construction, so
                            # the entered state is dead a priori.
                            seed_dead_states.add(target_state)

                if group_found:
                    followable = None
                    try:
                        gen_weight = float(graph.nodes[node]["gen_weight"])
                        if np.isfinite(gen_weight):
                            followable = gen_weight > 0
                    except (KeyError, TypeError, ValueError):
                        pass
                    group = None if group_unknown else (node, followable, tuple(targets))
                    groups_by_component[component_id].append(group)
                    if group is not None and not targets:
                        immediate_zero_components.add(component_id)

        dead_states = set(seed_dead_states)
        changed = True
        while changed:
            changed = False
            for component_id, groups in groups_by_component.items():
                consumed_nodes = (None, *self._static_components[component_id])
                for consumed_node in consumed_nodes:
                    state = (component_id, consumed_node)
                    if state in dead_states:
                        continue
                    for group in groups:
                        if group is None:
                            continue
                        source_node, followable, targets = group
                        if not targets:
                            dead_states.add(state)
                            changed = True
                            break
                        if followable is True and source_node != consumed_node and all(target in dead_states for target in targets):
                            dead_states.add(state)
                            changed = True
                            break

        return (
            frozenset(dead_states),
            frozenset(immediate_zero_components),
        )

    def _find_provably_zero_termination_states(self):
        """Find attached-unit states with a retained all-zero end-group draw.

        The normal termination estimator visits every retained termination
        half-bond, so one known all-zero target group is fatal.  This proof is
        intentionally limited to freshly attached static units: an entry
        half-bond is consumed, nonpositive generating weights are dropped, and
        any transition-capable half-bond is excluded by
        ``_get_level_termination_bonds`` (or consumed by nested transition).
        Ambiguous attributes remain unknown.
        """
        graph = self._generative_graph
        zero_states = set()

        for component_id, component in enumerate(self._static_components):
            for node in component:
                try:
                    gen_weight = float(graph.nodes[node]["gen_weight"])
                except (KeyError, TypeError, ValueError):
                    continue
                if not np.isfinite(gen_weight) or gen_weight <= 0:
                    continue

                has_transition = False
                groups = {}
                unknown_levels = set()
                malformed = False
                for _u, target, data in graph.out_edges(node, data=True):
                    if data.get("static", False):
                        continue
                    try:
                        transition_weight = float(data[_TRANSITION_NAME])
                        termination_weight = float(data[_TERMINATION_NAME])
                    except (KeyError, TypeError, ValueError):
                        malformed = True
                        break
                    if not np.isfinite(transition_weight) or transition_weight < 0 or not np.isfinite(termination_weight) or termination_weight < 0:
                        malformed = True
                        break
                    if transition_weight > 0:
                        has_transition = True
                    if termination_weight <= 0:
                        continue

                    level = data.get(_EDGE_STOCHASTIC_ID_NAME)
                    if not isinstance(level, (int, np.integer)) or level < 0:
                        malformed = True
                        break
                    try:
                        molar_amount = graph.nodes[target]["unit_molar_amounts"][level]
                        effective_weight = float(termination_weight * molar_amount)
                    except (KeyError, IndexError, TypeError, ValueError):
                        unknown_levels.add(level)
                        continue
                    if not np.isfinite(effective_weight) or effective_weight < 0:
                        unknown_levels.add(level)
                        continue
                    groups.setdefault(level, []).append(effective_weight)

                if malformed or has_transition:
                    continue

                for level, effective_weights in groups.items():
                    if level in unknown_levels or any(weight > 0 for weight in effective_weights):
                        continue
                    for consumed_node in (None, *component):
                        if consumed_node != node:
                            zero_states.add((component_id, consumed_node, level))

        return frozenset(zero_states)

    def _attached_target_is_provably_dead(self, target, source=None):
        """Known zero-support failure after attaching ``target``, or None.

        With ``source`` given, the attachment is the first growth from that
        node: every stochastic object of the target that does not hold the
        source is instantiated by it, and an object whose nested target draw
        is empty on every chain makes the attachment fail before any
        construction.
        """
        try:
            component_id = self._node_to_static_component[target]
            target_tree = self._generative_graph.nodes[target]["stochastic_id_tree"]
            sto_gen_id = target_tree[0]
        except (KeyError, IndexError, TypeError):
            return None
        if not isinstance(sto_gen_id, (int, np.integer)) or sto_gen_id < 0:
            return None
        statically_empty = getattr(self, "_statically_empty_nested_mw_sto_gen_ids", frozenset())
        # Only for a string with a count law: without one, generation and its errors stay as they were.
        if source is not None and statically_empty and getattr(self, "_counted_units", None) is not None:
            try:
                source_tree = set(self._generative_graph.nodes[source]["stochastic_id_tree"])
            except (KeyError, TypeError):
                return None
            if any(level in statically_empty for level in target_tree if level not in source_tree):
                return True
        return (component_id, target) in self._provably_dead_construction_states or (
            component_id,
            target,
            sto_gen_id,
        ) in getattr(
            self,
            "_provably_zero_termination_states",
            frozenset(),
        )

    def _global_source_is_provably_dead(self, component):
        """Prove every possible first ``-1`` arm is dead.

        The loop may stop after a non-growing arm, before later global bonds
        fire.  Therefore eventual failure of one arm is insufficient: every
        retained group must fail on its own first target/construction path.
        Unknown weights or target ownership disable the proof.
        """
        graph = self._generative_graph
        found_group = False
        for node in component:
            try:
                gen_weight = float(graph.nodes[node]["gen_weight"])
            except (KeyError, TypeError, ValueError):
                return False
            if not np.isfinite(gen_weight):
                return False
            if gen_weight <= 0:
                continue

            global_edges = []
            for _u, target, data in graph.out_edges(node, data=True):
                try:
                    transition_weight = float(data[_TRANSITION_NAME])
                except (KeyError, TypeError, ValueError):
                    return False
                if not np.isfinite(transition_weight) or transition_weight < 0:
                    return False
                if not data.get("static", False) and transition_weight > 0 and data.get(_EDGE_STOCHASTIC_ID_NAME) == -1:
                    global_edges.append((target, transition_weight))

            if not global_edges:
                continue
            found_group = True

            group_has_non_dead_target = False
            for target, transition_weight in global_edges:
                try:
                    target_sto_gen_id = graph.nodes[target]["stochastic_id_tree"][0]
                    if not isinstance(target_sto_gen_id, (int, np.integer)) or target_sto_gen_id < 0:
                        return False
                    molar_amount = graph.nodes[target]["unit_molar_amounts"][target_sto_gen_id]
                    effective_weight = float(transition_weight * molar_amount)
                except (KeyError, IndexError, TypeError, ValueError):
                    return False
                if not np.isfinite(effective_weight) or effective_weight < 0:
                    return False
                if effective_weight > 0:
                    target_is_dead = self._attached_target_is_provably_dead(target)
                    if target_is_dead is None:
                        return False
                    if not target_is_dead:
                        group_has_non_dead_target = True

            if not group_has_non_dead_target:
                continue
            return False

        return found_group

    def _source_is_provably_dead(self, source):
        """Whether this source's first growth must reach zero support.

        False means "not proved dead", not necessarily proved productive.  The
        runtime's initial max-hierarchy and owner filters are mirrored exactly
        where static data is sufficient; every ambiguity stays retryable.
        """
        cache = self._source_provably_dead_cache
        if source not in cache:
            cache[source] = self._compute_source_is_provably_dead(source)
        return cache[source]

    def _compute_source_is_provably_dead(self, source):
        if not self._static_proof_supported:
            return False

        graph = self._generative_graph
        zero_termination_states = getattr(
            self,
            "_provably_zero_termination_states",
            frozenset(),
        )
        try:
            component_id = self._node_to_static_component[source]
            component = self._static_components[component_id]
            sto_gen_id = graph.nodes[source]["stochastic_id_tree"][0]
        except (KeyError, IndexError, TypeError):
            return False

        if component_id in self._provably_immediate_zero_components:
            return True
        if not isinstance(sto_gen_id, (int, np.integer)):
            return False
        if sto_gen_id == -1:
            return self._global_source_is_provably_dead(component)
        if sto_gen_id < 0:
            return False

        eligible = []
        for node in component:
            try:
                gen_weight = float(graph.nodes[node]["gen_weight"])
            except (KeyError, TypeError, ValueError):
                return False
            if not np.isfinite(gen_weight):
                return False
            if gen_weight <= 0:
                continue

            level_edges = []
            for _u, target, data in graph.out_edges(node, data=True):
                try:
                    transition_weight = float(data[_TRANSITION_NAME])
                except (KeyError, TypeError, ValueError):
                    return False
                if not np.isfinite(transition_weight) or transition_weight < 0:
                    return False
                if not data.get("static", False) and transition_weight > 0 and data.get(_EDGE_STOCHASTIC_ID_NAME) == sto_gen_id:
                    level_edges.append((target, data))
            if level_edges:
                eligible.append((node, level_edges))

        if not eligible:
            return (
                component_id,
                None,
                sto_gen_id,
            ) in zero_termination_states

        hierarchy_by_node = {}
        for node, _edges in eligible:
            try:
                hierarchy = graph.nodes[node]["gen_hierarchy"]
                if not isinstance(
                    hierarchy,
                    (int, float, np.integer, np.floating),
                ):
                    raise TypeError
                hierarchy = float(hierarchy)
                if not np.isfinite(hierarchy):
                    raise ValueError
            except (KeyError, TypeError, ValueError):
                return False
            hierarchy_by_node[node] = hierarchy
        max_hierarchy = max(hierarchy_by_node.values())
        eligible = [(node, edges) for node, edges in eligible if hierarchy_by_node[node] == max_hierarchy]

        for node, edges in eligible:
            try:
                if graph.nodes[node]["stochastic_id_tree"][0] != sto_gen_id:
                    return False
            except (KeyError, IndexError, TypeError):
                return False

            source_expansion_is_dead = (
                component_id,
                node,
            ) in self._provably_dead_construction_states
            source_termination_is_dead = (
                component_id,
                node,
                sto_gen_id,
            ) in zero_termination_states

            route_has_non_dead_target = False
            for target, data in edges:
                try:
                    effective_weight = float(data[_TRANSITION_NAME] * graph.nodes[target]["unit_molar_amounts"][sto_gen_id])
                    target_sto_gen_id = graph.nodes[target]["stochastic_id_tree"][0]
                except (KeyError, IndexError, TypeError, ValueError):
                    return False
                if not np.isfinite(effective_weight) or effective_weight < 0:
                    return False
                if effective_weight <= 0:
                    continue
                if target_sto_gen_id == sto_gen_id and (source_expansion_is_dead or source_termination_is_dead):
                    continue
                target_is_dead = self._attached_target_is_provably_dead(target, source=node)
                if target_is_dead is None:
                    return False
                if not target_is_dead:
                    route_has_non_dead_target = True

            if route_has_non_dead_target:
                return False

        return True

    def _all_reachable_sources_are_provably_dead(self, source_nodes, weights):
        """Combine only source candidates that automatic selection can reach."""
        if len(source_nodes) != len(weights):
            return False

        reachable_sources = []
        for source, weight in zip(source_nodes, weights, strict=True):
            try:
                probability = float(weight)
            except (TypeError, ValueError):
                return False
            if not np.isfinite(probability) or probability < 0:
                return False
            if probability > 0:
                reachable_sources.append(source)

        return bool(reachable_sources) and all(self._source_is_provably_dead(source) for source in reachable_sources)

    @staticmethod
    def _create_init_weights(graph):
        # TODO: check mixtures.
        from collections import defaultdict

        starting_node_idx = []
        starting_node_weight = []
        stochastic_id_trees = []
        molar_weights = []
        init_weights = []
        for node_idx, data in graph.nodes(data=True):
            if data["init_weight"] > 0:
                stochastic_id_tree = [stochastic_id for stochastic_id in data["stochastic_id_tree"] if stochastic_id >= 0]
                stochastic_id_trees += [stochastic_id_tree]
                molar_weight = [data["unit_molar_amounts"][id] for id in stochastic_id_tree]
                molar_weights += [molar_weight]
                init_weights += [data["init_weight"]]
                starting_node_idx += [node_idx]

        group_level_weights = defaultdict(lambda: defaultdict(float))
        for i, node_idx in enumerate(starting_node_idx):
            id_tree = stochastic_id_trees[i]
            weights = molar_weights[i]
            rev_ids = list(reversed(id_tree))
            rev_weights = list(reversed(weights))
            for k, group_id in enumerate(rev_ids):
                child_key = rev_ids[k + 1] if k < len(rev_ids) - 1 else node_idx
                group_level_weights[group_id][child_key] += rev_weights[k]

        for i, node_idx in enumerate(starting_node_idx):
            rev_ids = list(reversed(stochastic_id_trees[i]))
            init_weight = init_weights[i]
            prob = init_weight
            for k, group_id in enumerate(rev_ids):
                child_key = rev_ids[k + 1] if k < len(rev_ids) - 1 else node_idx
                level_total = sum(group_level_weights[group_id].values())
                # A |0| molar amount on every alternative of a group makes
                # routes through it unreachable, not a division error.
                if level_total > 0:
                    prob *= group_level_weights[group_id][child_key] / level_total
                else:
                    prob = 0.0
            starting_node_weight += [prob]

        starting_node_weight = np.asarray(starting_node_weight)
        total_weight = np.sum(starting_node_weight)
        if not total_weight > 0:
            # No initiation route carries probability mass; automatic source
            # selection then reports NoValidGenerationSource at draw time.
            return [], np.asarray([])
        starting_node_weight /= total_weight

        return starting_node_idx, starting_node_weight

    @staticmethod
    # TODO: consider nested stochastic object in the selection of starting nodes from repeat units
    def _create_repeat_units_as_source(generative_graph):
        # TODO fix this function, sometimes it brings errors.
        starting_node_idx = []
        starting_node_weight = []
        graph_transitions = []
        for u, v, data in generative_graph.edges(data=True):
            if data[_TRANSITION_NAME] > 0:
                graph_transitions.append((u, v))

        if not graph_transitions:
            for node_idx, data in generative_graph.nodes(data=True):
                if (data["init_weight"] == -1) and (data["gen_weight"] > 0):  # and (stochastic_tree_depth[node_idx]) == max_depth:
                    starting_node_idx.append(node_idx)
                    starting_node_weight.append(data["gen_weight"])
        else:
            list_of_repeat_units = []
            for u, _ in graph_transitions:
                visited = set([u])
                queue = deque([u])

                while queue:
                    node = queue.popleft()

                    # Outgoing edges
                    for _, nbr, _key, data in generative_graph.out_edges(node, keys=True, data=True):
                        if data.get(_TRANSITION_NAME, 0) > 0:
                            continue  # stop traversal in this direction
                        if nbr not in visited:
                            visited.add(nbr)
                            queue.append(nbr)

                    # Incoming edges
                    for nbr, _, _key, data in generative_graph.in_edges(node, keys=True, data=True):
                        if data.get(_TRANSITION_NAME, 0) > 0:
                            continue  # stop traversal in this direction
                        if nbr not in visited:
                            visited.add(nbr)
                            queue.append(nbr)
                list_of_repeat_units.append(visited)
            repeat_units_to_remove = []
            for repeat_unit in list_of_repeat_units:
                for node_idx in repeat_unit:
                    for _u, v in graph_transitions:
                        if node_idx == v:
                            if repeat_unit not in repeat_units_to_remove:
                                repeat_units_to_remove.append(repeat_unit)
                                continue
            for repeat_unit in repeat_units_to_remove:
                if repeat_unit in list_of_repeat_units:
                    list_of_repeat_units.remove(repeat_unit)

            for node_idx, data in generative_graph.nodes(data=True):
                if (any(node_idx in repeat_unit for repeat_unit in list_of_repeat_units)) or not list_of_repeat_units:
                    if (data["init_weight"] == -1) and (data["gen_weight"] > 0):
                        starting_node_idx.append(node_idx)
                        starting_node_weight.append(data["gen_weight"])

        if starting_node_idx:
            starting_node_weight = np.asarray(starting_node_weight)
            starting_node_weight /= np.sum(starting_node_weight)

        return starting_node_idx, starting_node_weight

    @staticmethod
    def _create_static_graph(generative_graph):
        static_graph = generative_graph.copy()
        edges_to_delete = set()
        for u, v, k, d in static_graph.edges(keys=True, data=True):
            if not d["static"]:
                edges_to_delete.add((u, v, k))

        static_graph.remove_edges_from(edges_to_delete)
        return static_graph

    @property
    def generative_graph(self):
        return self._generative_graph.copy()

    def get_distributions(self):
        """Molecular-weight distributions the sampler draws from, keyed by stochastic object
        id as in the ensemble output; count laws carry their bound repeat-unit and end-group
        masses, so they can be evaluated and drawn like the continuous laws."""
        # The graph carries a fixed number of distribution slots; unused ones are None.
        return {sto_gen_id: distribution for sto_gen_id, distribution in enumerate(self._distributions) if distribution is not None}

    def _get_random_start_node(self, rng, use_repeat_units_as_source=False):
        if use_repeat_units_as_source:
            candidates = self._repeat_unit_starting_node_idx
            probabilities = self._repeat_unit_starting_node_weight
        else:
            candidates = self._starting_node_idx
            probabilities = self._starting_node_weight
        if not candidates:
            raise NoValidGenerationSource(use_repeat_units_as_source)
        return rng.choice(candidates, p=probabilities)

    @staticmethod
    def get_dot_string(atom_graph, bond_type_colors=None, prefix="") -> str:
        if bond_type_colors is None:
            bond_type_colors = {1: "black", 2: "red", 3: "green", 4: "blue"}
        dot_str = "graph{\n"
        for node, data in atom_graph.nodes(data=True):
            label = atom_name_mapping[data["atomic_num"]]
            color = "#" + atom_color_mapping[data["atomic_num"]]

            extra_attr = f'style="filled", fillcolor="{color}", '
            if _determine_darkness_from_hex(color):
                extra_attr += "fontcolor=white, "
            dot_str += f'"{prefix}{node}" [{extra_attr} label="{label}"];\n'

        for u, v, d in atom_graph.edges(data=True):
            bond_type = d["bond_type"]
            color = bond_type_colors[bond_type]
            style = "solid"
            if d["aromatic"]:
                style = "dashed"
            dot_str += f'"{prefix}{u}" -- "{prefix}{v}" [color="{color}", style="{style}"];\n'
        dot_str += "}\n"
        return dot_str

    def sample_mol_graph(
        self,
        source: Optional[str] = None,
        use_repeat_units_as_source=False,
        rng=None,
        termination_flag: Optional[int] = None,
        tolerate_incomplete_stochastic_generation_with_no_more_than_X_open_bonds=0,
        molecule_info=False,
    ):
        # TODO: consider using repeat units as source not an option.
        if rng is None:
            rng = get_global_rng()

        automatic_source = source is None
        source_is_conditional = False
        zero_support_is_unavoidable = False
        if automatic_source:
            zero_support_is_unavoidable = self._automatic_zero_support_is_unavoidable[bool(use_repeat_units_as_source)]
            source_is_conditional = self._automatic_source_is_conditional[bool(use_repeat_units_as_source)]
            source = self._get_random_start_node(rng, use_repeat_units_as_source)

        # The generative_graph property copies the whole template graph on every access:
        # take one copy per sample instead of one per use.
        generative_graph = self.generative_graph

        if source not in generative_graph.nodes():
            raise InvalidGenerationSource(source, generative_graph.nodes(), generative_graph)

        if not automatic_source:
            zero_support_is_unavoidable = self._source_is_provably_dead(source)

        if (source not in self._starting_node_idx) and not use_repeat_units_as_source:
            warnings.warn(
                UnvalidatedGenerationSource(source, self._starting_node_idx, generative_graph),
                stacklevel=2,
            )

        stochastic_object_tracker = _StochasticObjectTracker(
            dict(enumerate(self._distributions)),
            rng,
            path_is_conditional=source_is_conditional,
            zero_support_is_unavoidable=zero_support_is_unavoidable,
            counted_units=self._counted_units,
        )

        source_stochastic_id_tree = generative_graph.nodes[source]["stochastic_id_tree"]
        source_sto_gen_id = source_stochastic_id_tree[0]
        source_parents_sto_gen_id = source_stochastic_id_tree[1:]
        sto_atom_id, _parent_list = stochastic_object_tracker.register_parent_atom_instances(source_sto_gen_id, source_stochastic_id_tree[1], source_parents_sto_gen_id)

        partial_atom_graph = _PartialAtomGraph(generative_graph, self._static_graph, source, stochastic_object_tracker, sto_atom_id, rng, collect_info=molecule_info)
        # A chain that starts at a repeat unit holds that unit already.
        stochastic_object_tracker.count_placed_unit(source, sto_atom_id, starts_chain=True)
        del stochastic_object_tracker

        if molecule_info:
            # Use a stable snapshot (deepcopy) as the units key. After the Phase 0
            # in-place merge change, partial_atom_graph.atom_graph is mutated as the
            # chain grows, so storing the live graph as a dict key would let it
            # accumulate all subsequently-added atoms and incorrectly match every
            # later unit by origin_idx in add_new_unit_and_bond.
            unit_to_add = deepcopy(partial_atom_graph.atom_graph)

            if unit_to_add.number_of_nodes() > 0:
                partial_atom_graph.units[unit_to_add] = 1
                partial_atom_graph.add_unit_to_sequence(unit_to_add)

        if source_sto_gen_id == -1:
            # Source is not a stochastic object. Terminate it immediately so the while
            # loop doesn't try to grow it via transition_graph (which would incorrectly
            # sweep sibling -1 bonds from other atoms into the first arm's stochastic
            # bucket). Its -1 transition bonds stay in _open_half_bond_map and are fired
            # independently, one per call, by trigger_global_transitions in the while
            # condition.
            partial_atom_graph.stochastic_tracker.terminate(sto_atom_id)
        else:
            partial_atom_graph.transition_graph(sto_atom_id, source_sto_gen_id, rng)

        # Pending-termination bookkeeping (P1-02 rework). An instance whose
        # PROJECTED final mass crosses its target stops growing at its own
        # level ("pending") but is only terminated once no live descendant
        # remains, so nested objects always finish their own declared
        # distributions instead of being truncated mid-growth. The projection
        #     proj(X) = actual(X) + sum(expected remaining mass of X's live
        #               descendant subtrees) + X's net termination-cap mass
        # is invariant while a descendant remains live (its credit to X
        # cancels against its shrinking remainder). Finalization exposes the
        # descendant's realized rounding residual and can therefore cross X;
        # the owner checkpoint spans that complete unit/subtree and remains the
        # correct under boundary. Rounding between `checkpoints[X]` and the
        # current state keeps E[final] on target.
        #
        # A checkpoint is a RAW deepcopy of the whole assembly taken right
        # before an OWNER-level growth step. Its epoch advances only when that
        # same owner adds a unit or continuation: descendant mutations leave
        # the ancestor epoch unchanged. It is usable only for the immediately
        # following owner-level step: an older owner state can be arbitrarily
        # far below target, so a checkpoint never survives a second owner step.
        checkpoints = {}
        owner_epochs = {}
        forced_overshoot_no_boundary = set()
        mutations = 0

        def _commit_mutation():
            # Committed growth makes the state path-dependent (the drawn MW
            # and earlier draws shaped it), so a later dead end must reject
            # only this chain; pairing the mark with the count here keeps a
            # future growth site from silently skipping it.
            nonlocal mutations
            partial_atom_graph.stochastic_tracker.mark_path_conditional()
            mutations += 1

        pending_termination = set()
        max_step_gain = {}
        gain_floor = {}
        last_checked_proj = {}
        avg_termination_cache = {}

        def _projected_molw(tracker, sto_atom_id):
            """Tracked mass of sto_atom_id EXCLUDING its own termination caps
            (callers add the fresh/cached cap estimate). Consulted for a
            termination decision only while the instance has no live
            descendant, so everything its units deliver through forced exits
            (literal tails, per-unit ports, joined sibling objects) is already
            realized in ``actual`` and no live descendant exists whose drawn
            target could be credited. A terminated descendant's realized mass
            stands as-is: freezing its ``expected - actual`` residual into the
            ancestor (a previous "settled credit" design) made every level
            inherit its children's structural overshoot and biased 3-level
            ensembles +7 %."""
            return tracker._sto_atom_id_actual_molw[sto_atom_id]

        def _capture_checkpoint(checkpoint_owner):
            """Capture both molecular topology and loop-control state.

            Restoring only the graph leaves pending ids and adaptive caches on
            the discarded timeline; newly-created ids can then be referenced
            after rollback and a finalized child can be lost altogether. Other
            checkpoints are immutable historical states, so shallow references
            preserve compatible ancestor boundaries without recursively
            copying whole molecular graphs. Sibling/descendant checkpoints are
            deliberately excluded: restoring this owner can remove its newly
            spawned subtree, while unrelated checkpoint histories would retain
            stale full-graph copies.
            """
            compatible_ancestors = set(
                partial_atom_graph.stochastic_tracker.parent_map.get(
                    checkpoint_owner,
                    [],
                )
            )
            return {
                "graph": copy.deepcopy(partial_atom_graph),
                "max_step_gain": dict(max_step_gain),
                "gain_floor": dict(gain_floor),
                "last_checked_proj": dict(last_checked_proj),
                "avg_termination_cache": dict(avg_termination_cache),
                "owner_epochs": dict(owner_epochs),
                "forced_overshoot_no_boundary": set(forced_overshoot_no_boundary),
                "checkpoints": {owner: checkpoint for owner, checkpoint in checkpoints.items() if owner in compatible_ancestors},
                "owner": checkpoint_owner,
                "epoch": owner_epochs.get(checkpoint_owner, 0),
            }

        def _advance_owner_epoch(sto_atom_id):
            """Record one successful composition step at exactly this level.

            A checkpoint survives arbitrary descendant mutations, but never a
            second owner-level step. Dropping it here is the stale-snapshot
            guard that prevents multi-unit rollback.
            """
            owner_epochs[sto_atom_id] = owner_epochs.get(sto_atom_id, 0) + 1
            checkpoint = checkpoints.get(sto_atom_id)
            if checkpoint is not None and checkpoint["epoch"] != owner_epochs[sto_atom_id] - 1:
                checkpoints.pop(sto_atom_id, None)

        def _finalize_pending(sto_atom_id):
            """Fire the parked instance's declared end groups and its forced
            exits (the enclosing unit's literal text after the object), then
            hand its remaining continuation sites to the nearest live ancestor as
            ordinary growth options (the multifunctional initiation principle
            generalized to every level of the nested tree): the ancestor's
            next step is one weighted draw over chain continuation and
            unfired entry ports alike, instead of a deterministic
            continuation fire. If that ancestor is itself parked, the
            junction must NOT continue: cap it with the ancestor's end groups
            instead (graft-through chains otherwise grow a decided level
            forever, one nested instance per continued unit); an ancestor is
            only decided once its subtree is quiet, so this is a safety net
            today. With no live
            ancestor at all the continuation is inter-object/root and the
            caller fires it directly."""
            tracker = partial_atom_graph.stochastic_tracker
            partial_atom_graph.terminate_graph(sto_atom_id, rng)
            pending_termination.discard(sto_atom_id)
            # Literal chemistry of the enclosing unit is delivered now, before the
            # instance's remaining sites are capped or promoted (see fire_forced_exits).
            partial_atom_graph.fire_forced_exits(sto_atom_id, rng)
            nearest_live_ancestor = None
            for ancestor in reversed(tracker.parent_map.get(sto_atom_id, [])):
                if not tracker.is_terminated(ancestor):
                    nearest_live_ancestor = ancestor
                    break
            if nearest_live_ancestor is not None and nearest_live_ancestor in pending_termination:
                partial_atom_graph.cap_junction_bonds(sto_atom_id, nearest_live_ancestor, rng)
                return None
            if nearest_live_ancestor is None:
                return sto_atom_id, None, tracker._stochastic_atom_id_to_gen_id[sto_atom_id]
            partial_atom_graph.promote_level_transitions(
                sto_atom_id,
                nearest_live_ancestor,
                tracker._stochastic_atom_id_to_gen_id[nearest_live_ancestor],
            )
            return None

        while True:
            tracker = partial_atom_graph.stochastic_tracker
            unterminated_sto_atom_ids = tracker.get_unterminated_sto_atom_ids()
            if not unterminated_sto_atom_ids:
                if not partial_atom_graph.trigger_global_transitions(rng):
                    break
                # A -1 arm starts a fresh, independent owner timeline.
                checkpoints.clear()
                _commit_mutation()
                continue

            parent_map = tracker.parent_map

            # Finalize parked instances whose subtree finished, deepest first
            # (a child's caps credit its ancestors before those are decided).
            finalized = None
            for sto_atom_id in sorted(pending_termination, key=lambda i: len(parent_map.get(i, [])), reverse=True):
                if any(sto_atom_id in parent_map.get(d, []) for d in unterminated_sto_atom_ids):
                    continue
                finalized = sto_atom_id
                break
            if finalized is not None:
                if _DECISION_TRACE is not None:
                    _DECISION_TRACE.append(
                        {
                            "kind": "finalize",
                            "id": finalized,
                            "gen": tracker._stochastic_atom_id_to_gen_id[finalized],
                            "expected": tracker._sto_atom_id_expected_molw[finalized],
                            "actual": tracker._sto_atom_id_actual_molw[finalized],
                        }
                    )
                # Finish the child's own level. A live-ancestor continuation
                # is promoted into that ancestor's pool inside
                # _finalize_pending and fires later as an ordinary owner-level
                # propagation draw; only the inter-object/root case (no live
                # ancestor) still fires a transition directly here.
                continuation = _finalize_pending(finalized)
                checkpoints.pop(finalized, None)
                if continuation is not None:
                    origin_sto_atom_id, _continuation_level, continuation_gen_id = continuation
                    # No live owner can cross; this is an inter-object/root
                    # continuation, not an owner-level epoch.
                    _new_sto_atom_id, transition_success = partial_atom_graph.transition_graph(
                        origin_sto_atom_id,
                        continuation_gen_id,
                        rng,
                    )
                    if transition_success:
                        _commit_mutation()
                continue

            growable = [i for i in unterminated_sto_atom_ids if i not in pending_termination]
            if not growable:
                # The finalize block above always consumes a parked instance
                # without live descendants (the deepest one has none), so this
                # state cannot occur; a silent pass here would spin forever.
                raise RuntimeError("Every live instance is parked and none can be finalized. This is a bug, please report on github.")

            # Active is the deepest live non-parked instance (every
            # descendant lists all of its ancestors, so one pass suffices).
            active_sto_atom_id = growable[0]
            for sto_atom_id in growable:
                if sto_atom_id in parent_map:
                    for ancestor in parent_map[sto_atom_id]:
                        if active_sto_atom_id == ancestor:
                            active_sto_atom_id = sto_atom_id

            if len(partial_atom_graph.get_open_half_bonds(active_sto_atom_id)[1]) == 0:
                # A live instance with no open half-bonds can never grow, transition,
                # or terminate: retire it so the remaining instances and -1 arms
                # continue instead of truncating the whole molecule. Only a
                # CHAIN-LEVEL (parentless) instance dying below its target makes the
                # chain non-representative — that warning drives create_ensemble's
                # discard. A nested arm (parented instance) that structurally
                # dead-ends below its own drawn target retires silently: the chain
                # completes on target regardless, and warning here made
                # create_ensemble discard every chain of such architectures.
                if (
                    not partial_atom_graph.stochastic_tracker.parent_map.get(active_sto_atom_id)
                    and partial_atom_graph.stochastic_tracker._sto_atom_id_expected_molw[active_sto_atom_id] > 0
                    and partial_atom_graph.stochastic_tracker.below_target(active_sto_atom_id)
                ):
                    warnings.warn(PossibleNonRepresentativePolymerChain(), stacklevel=1)
                if _DECISION_TRACE is not None:
                    _DECISION_TRACE.append(
                        {
                            "kind": "retire",
                            "id": active_sto_atom_id,
                            "gen": tracker._stochastic_atom_id_to_gen_id[active_sto_atom_id],
                            "expected": tracker._sto_atom_id_expected_molw[active_sto_atom_id],
                            "actual": tracker._sto_atom_id_actual_molw[active_sto_atom_id],
                        }
                    )
                partial_atom_graph.stochastic_tracker.terminate(active_sto_atom_id)
                checkpoints.pop(active_sto_atom_id, None)
                continue

            # Track per-instance PROJECTED mass gains for every growable
            # instance: descendant growth leaves the projection invariant, so
            # recorded gains reflect X-level composition steps (new units, new
            # arms) — exactly what a crossing and the lookahead must bound.
            # An instance's FIRST observed projection doubles as its lookahead
            # gain floor: it is one unit's worth of content at that level
            # (including freshly spawned arm expectations), i.e. the scale of
            # a step the loop has not had the chance to observe yet. Observed
            # gains alone miss two real cases: an instance that idles behind a
            # growing sibling records only zero gains, and a backbone whose
            # only in-loop "gains" are arm rounding residuals never sees the
            # unit-with-arms jump that actually crosses it.
            proj_now = {}
            for sto_atom_id in growable:
                projected = _projected_molw(tracker, sto_atom_id)
                proj_now[sto_atom_id] = projected
                if any(sto_atom_id in parent_map.get(d, []) for d in unterminated_sto_atom_ids):
                    # A step is measured only once its subtree is quiet, so a
                    # recorded gain is the whole unit an instance added, blocks
                    # and forced tails included, not the pieces as they land.
                    continue
                if sto_atom_id in last_checked_proj:
                    step_gain = projected - last_checked_proj[sto_atom_id]
                    max_step_gain[sto_atom_id] = max(step_gain, max_step_gain.get(sto_atom_id, 0.0))
                else:
                    gain_floor[sto_atom_id] = projected
                last_checked_proj[sto_atom_id] = projected

            # An instance decides its termination only while it has no live
            # descendant: everything its last unit commits to through forced
            # exits (literal tails, per-unit ports, joined sibling objects) has
            # then been realized, so the decision compares two realized states
            # instead of a projection that would need an estimate of what the
            # subtree still owes. An instance cannot grow while a descendant
            # is live, so nothing its decision could affect happens meanwhile.
            # The price is bounded waste: a rollback discards the subtree the
            # undone unit spawned after it has grown (at most one subtree per
            # instance, since a rolled-back instance is parked), where an
            # early projection would have discarded an unborn one. Deciding
            # earlier would need exactly the estimate this rule removes.
            # Deepest first among the candidates. The termination-MW estimate
            # is only recomputed once an instance is plausibly near its target
            # (its previous estimate serves as the margin; the active instance
            # keeps the exact per-iteration check).
            crossing_sto_atom_id = None
            crossing_projected = None
            crossing_candidates = sorted(
                [i for i in growable if not any(i in parent_map.get(d, []) for d in unterminated_sto_atom_ids)],
                key=lambda i: len(parent_map.get(i, [])),
                reverse=True,
            )
            for sto_atom_id in crossing_candidates:
                expected_i = tracker._sto_atom_id_expected_molw[sto_atom_id]
                if expected_i < 0:
                    continue
                # An instance that stops on a count holds the repeat units it drew, whatever those units weigh:
                # the mass the count stands for is not looked at. An instance without a count target, a Poisson
                # block grown from a nested object included, crosses on its mass below.
                reached_count = tracker.reached_count(sto_atom_id)
                if reached_count is False:
                    continue
                cached_margin = avg_termination_cache.get(sto_atom_id)
                if reached_count is None and sto_atom_id != active_sto_atom_id and cached_margin is not None and proj_now[sto_atom_id] + cached_margin < expected_i:
                    continue
                avg_termination_weight = partial_atom_graph.get_average_termination_mw(sto_atom_id, self._static_graph, rng)
                avg_termination_cache[sto_atom_id] = avg_termination_weight
                if reached_count or proj_now[sto_atom_id] + avg_termination_weight >= expected_i:
                    crossing_sto_atom_id = sto_atom_id
                    crossing_projected = proj_now[sto_atom_id] + avg_termination_weight
                    break

            if crossing_sto_atom_id is not None:
                # Choose the timeline (overshoot = current state, undershoot =
                # its immediately preceding owner-level boundary), then PARK
                # the instance. Its own level stops growing; live descendants
                # keep growing to
                # their own targets, and _finalize_pending fires its caps once
                # the subtree is done. termination_flag: 0 -> always overshoot,
                # 1 -> always undershoot, None -> stochastic rounding (unbiased
                # projected mean matching the target).
                expected_molw = tracker._sto_atom_id_expected_molw[crossing_sto_atom_id]
                caps_molw = avg_termination_cache[crossing_sto_atom_id]
                snapshot_valid = False
                projected_under = None
                checkpoint = checkpoints.get(crossing_sto_atom_id)
                if checkpoint is not None and checkpoint["epoch"] + 1 == owner_epochs.get(crossing_sto_atom_id, 0):
                    snapshot_graph = checkpoint["graph"]
                    snapshot_tracker = snapshot_graph.stochastic_tracker
                    if crossing_sto_atom_id in snapshot_tracker._sto_atom_id_actual_molw and not snapshot_tracker.is_terminated(crossing_sto_atom_id):
                        under_caps_molw = snapshot_graph.get_average_termination_mw(crossing_sto_atom_id, self._static_graph, rng)
                        projected_under = _projected_molw(snapshot_tracker, crossing_sto_atom_id) + under_caps_molw
                        snapshot_valid = projected_under < expected_molw
                if termination_flag == 0 or tracker.reached_count(crossing_sto_atom_id):
                    # A reached count is exact: there is no boundary to round to.
                    adopt_overshoot = True
                elif not snapshot_valid:
                    owner_epoch = owner_epochs.get(crossing_sto_atom_id, 0)
                    if termination_flag == 1 and (owner_epoch == 0 or projected_under is not None):
                        # The first state (or the immediately preceding owner
                        # boundary) is already at/over target: no undershoot
                        # timeline exists for this instance. A nested residual
                        # can still be absorbed by an ancestor, and even a
                        # parked root can later move below target when a child
                        # adopts its own undershoot. Defer the warning until the
                        # final parentless mass proves the requested undershoot
                        # was actually impossible.
                        if not tracker.parent_map.get(crossing_sto_atom_id):
                            forced_overshoot_no_boundary.add(crossing_sto_atom_id)
                    elif owner_epoch > 0 and projected_under is None:
                        # At least one owner step occurred, so absence of its
                        # exact predecessor is a genuine lookahead miss.
                        warnings.warn(UndershootSnapshotMissed(), stacklevel=1)
                    adopt_overshoot = True
                elif termination_flag == 1:
                    adopt_overshoot = False
                else:
                    span = crossing_projected - projected_under
                    if span <= 0:
                        # The undone step was descendant-level (projection
                        # invariant) or otherwise massless: no real boundary.
                        adopt_overshoot = True
                    else:
                        p_over = max(0.0, min(1.0, (expected_molw - projected_under) / span))
                        adopt_overshoot = rng.random() < p_over
                if _DECISION_TRACE is not None:
                    _DECISION_TRACE.append(
                        {
                            "kind": "crossing",
                            "id": crossing_sto_atom_id,
                            "gen": tracker._stochastic_atom_id_to_gen_id[crossing_sto_atom_id],
                            "expected": expected_molw,
                            "caps": caps_molw,
                            "proj_over": crossing_projected,
                            "proj_under": projected_under,
                            "snapshot_valid": snapshot_valid,
                            "adopt_overshoot": adopt_overshoot,
                            "flag": termination_flag,
                        }
                    )
                if not adopt_overshoot:
                    partial_atom_graph = checkpoint["graph"]
                    # Deepcopy clones the tracker's generator.  Keep consuming
                    # the caller's already-advanced stream; rewinding it would
                    # replay the rejected over-step and can loop forever.
                    partial_atom_graph.stochastic_tracker._rng = rng
                    partial_atom_graph.stochastic_tracker.mark_path_conditional()
                    max_step_gain = dict(checkpoint["max_step_gain"])
                    gain_floor = dict(checkpoint["gain_floor"])
                    last_checked_proj = dict(checkpoint["last_checked_proj"])
                    avg_termination_cache = dict(checkpoint["avg_termination_cache"])
                    owner_epochs = dict(checkpoint["owner_epochs"])
                    forced_overshoot_no_boundary = set(checkpoint["forced_overshoot_no_boundary"])
                    restored_tracker = partial_atom_graph.stochastic_tracker
                    restored_live = set(restored_tracker.get_unterminated_sto_atom_ids())
                    checkpoints = {owner: prior for owner, prior in checkpoint["checkpoints"].items() if (owner in restored_live and prior["epoch"] + 1 == owner_epochs.get(owner, 0))}
                else:
                    checkpoints.pop(crossing_sto_atom_id, None)
                # Parking changes control state only, not the mass epoch. An
                # unconsumed promoted continuation site in the parked
                # instance's pool needs no redirect: owner-level terminators
                # riding it fire in the instance's own terminate pass at
                # finalization, a retained -1 or live-other-level transition
                # edge keeps the bond alive past that pass for its own
                # level's turn, and a channel carrying neither is retired
                # unfired — the weighted competition's zero-growth outcome.
                pending_termination.add(crossing_sto_atom_id)

            else:
                # Lazy snapshot: only deepcopy when the NEXT step could cross
                # the active owner's threshold and an undershoot boundary is
                # actually needed (never for termination_flag == 0).
                # Adaptive: before any observed step for an instance we always
                # snapshot; afterwards a margin on its largest observed
                # projected gain is kept. A residual miss is surfaced by
                # UndershootSnapshotMissed. Owner epochs, rather than global
                # mutation age, keep the checkpoint through descendant work but
                # invalidate it immediately after a second owner-level step.
                need_snapshot = False
                if termination_flag != 0:
                    expected_i = tracker._sto_atom_id_expected_molw[active_sto_atom_id]
                    observed_gain = max_step_gain.get(active_sto_atom_id)
                    lookahead_gain = max(
                        observed_gain or 0.0,
                        gain_floor.get(active_sto_atom_id, 0.0),
                    )
                    need_snapshot = (
                        expected_i >= 0
                        and tracker.target_units(active_sto_atom_id) is None
                        and (
                            observed_gain is None
                            or lookahead_gain <= 0.0
                            or proj_now[active_sto_atom_id] + _LOOKAHEAD_MARGIN * lookahead_gain >= expected_i - avg_termination_cache.get(active_sto_atom_id, 0.0)
                        )
                    )
                if need_snapshot:
                    checkpoints[active_sto_atom_id] = _capture_checkpoint(active_sto_atom_id)
                if _DECISION_TRACE is not None:
                    _DECISION_TRACE.append(
                        {
                            "kind": "grow",
                            "active": active_sto_atom_id,
                            "mutations": mutations,
                            "need_snapshot": need_snapshot,
                            "proj": dict(proj_now),
                            "gains": {k: max_step_gain.get(k) for k in growable},
                        }
                    )
                try:
                    partial_atom_graph.propagate_graph(active_sto_atom_id, rng, True)
                    _advance_owner_epoch(active_sto_atom_id)
                    _commit_mutation()
                except IncompleteStochasticGeneration:
                    active_sto_gen_id = partial_atom_graph.stochastic_tracker._stochastic_atom_id_to_gen_id[active_sto_atom_id]
                    sto_atom_id, transition_success = partial_atom_graph.transition_graph(active_sto_atom_id, active_sto_gen_id, rng)
                    if transition_success:
                        _advance_owner_epoch(active_sto_atom_id)
                        _commit_mutation()
                    else:
                        # TODO: raise an error if this goes for too long in create_ensemble (indication of ill-defined string)
                        expected_mol_weights = partial_atom_graph.stochastic_tracker.sto_atom_id_expected_molw
                        highest_order_sto_id = max(expected_mol_weights, key=expected_mol_weights.get)
                        if partial_atom_graph.stochastic_tracker.below_target(highest_order_sto_id):
                            warnings.warn(PossibleNonRepresentativePolymerChain(), stacklevel=1)
                        # Truncated chain: no growth or transition is possible
                        # any more. Terminate every live instance, deepest
                        # first, so each fires its declared end groups and the
                        # return shape matches a completed chain (a dead-ended
                        # instance's forced exits stay unfired), then stop and
                        # fall through to the normal finalization so the caller
                        # gets a phantom-free graph (the raw early return used
                        # to leak placeholder atoms and break create_ensemble's
                        # tuple unpack).
                        cleanup_tracker = partial_atom_graph.stochastic_tracker
                        for live in sorted(cleanup_tracker.get_unterminated_sto_atom_ids(), key=lambda i: len(cleanup_tracker.parent_map.get(i, [])), reverse=True):
                            partial_atom_graph.terminate_graph(live, rng)
                        break

        # TODO: replace this legacy clique closure in a focused follow-up. It
        # selects explicitly marked placeholders below but attempts to traverse
        # them via the absent ``num`` attribute. Correct junction attributes
        # currently depend on merge() inserting the junction edge last;
        # reordering edges can select a static placeholder edge's attributes.
        # Remove that ordering dependency in the bond-semantics follow-up.
        def find_non_phantom_endpoints(G, phantom_node):

            visited = set()
            non_phantom_endpoints = []
            queue = [phantom_node]

            while queue:
                current = queue.pop(0)
                if current in visited:
                    continue
                visited.add(current)

                for neighbor in G.neighbors(current):
                    if neighbor in visited:
                        continue
                    attr = G[phantom_node][neighbor]
                    if G.nodes[neighbor].get("num") == 0:
                        # Continue traversing through zero nodes
                        queue.append(neighbor)
                    else:
                        # Found a non-zero endpoint
                        non_phantom_endpoints.append(neighbor)

            return non_phantom_endpoints, attr

        phantom_nodes = [node for node, data in partial_atom_graph.atom_graph.nodes(data=True) if _is_connector_placeholder(data)]
        processed = set()

        for phantom_node in phantom_nodes:
            if phantom_node in processed:
                continue

            # Find all non-zero endpoints from this zero node
            endpoints, attr = find_non_phantom_endpoints(partial_atom_graph.atom_graph, phantom_node)

            # Mark all zero nodes in this chain as processed
            visited = set()
            queue = [phantom_node]
            while queue:
                current = queue.pop(0)
                if current in visited:
                    continue
                visited.add(current)
                processed.add(current)

                for neighbor in partial_atom_graph.atom_graph.neighbors(current):
                    if neighbor not in visited and partial_atom_graph.atom_graph.nodes[neighbor].get("num") == 0:
                        queue.append(neighbor)

            # Connect all non-zero endpoints to each other
            for i, ep1 in enumerate(endpoints):
                for ep2 in endpoints[i + 1 :]:
                    partial_atom_graph.atom_graph.add_edge(ep1, ep2, **attr)

        # The name of every node placed, taken while the placeholders are still there.
        name_of = {node: (data[_UNIT_INDEX_NAME], data[_UNIT_ATOM_NAME]) for node, data in partial_atom_graph.atom_graph.nodes(data=True)}

        # In a neighbor list a placeholder gives way to the atom its connector reached, or to an open position.
        phantom_partner = {node: partial_atom_graph.atom_graph.nodes[node].get(_REALIZED_PARTNER_NAME) for node in phantom_nodes}
        for _node, data in partial_atom_graph.atom_graph.nodes(data=True):
            if _CHIRAL_NEIGHBORS_NAME in data:
                data[_CHIRAL_NEIGHBORS_NAME] = [phantom_partner.get(neighbor, neighbor) for neighbor in data[_CHIRAL_NEIGHBORS_NAME]]
                del data[_CHIRAL_SLOT_NAME]
        for phantom_node, partner in phantom_partner.items():
            if partner is None:
                _leave_mark_to_atom(partial_atom_graph.atom_graph, phantom_node)

        # Remove all zero nodes
        partial_atom_graph.atom_graph.remove_nodes_from(phantom_nodes)
        _move_marks_of_open_connectors(partial_atom_graph.atom_graph)
        for _node, data in partial_atom_graph.atom_graph.nodes(data=True):
            data.pop(_CONNECTOR_MARK_NAME, None)

        # Reconcile hydrogen credits with the FINAL realized connectivity:
        # phantom collapse can close cliques with extra bonds, and any bond
        # created outside merge() would otherwise leave stale credits. After
        # this pass the tracked mass equals the returned molecule's mass by
        # construction.
        final_graph = partial_atom_graph.atom_graph
        for _node, data, edges in ((n, d, final_graph.edges(n, data=True)) for n, d in final_graph.nodes(data=True)):
            occupied = 0
            has_aromatic = False
            for _u, _v, edge_data in edges:
                occupied += edge_data.get(_BOND_TYPE_NAME, 1)
                if edge_data.get(_AROMATIC_NAME):
                    has_aromatic = True
            if has_aromatic:
                occupied += 1
            new_h = _infer_hydrogen_count(
                data["atomic_num"],
                data["charge"],
                occupied,
                data.get("num_explicit_h", -1),
                data.get(_AROMATIC_NAME, False),
            )
            delta = new_h - data["credited_h"]
            if delta:
                data["credited_h"] = new_h
                data["occupied_valence"] = occupied
                partial_atom_graph.stochastic_tracker.credit_hydrogen_delta(data["owner_sto_atom_id"], delta)

        # Sequence fragments are independent snapshots made before the whole
        # molecule's phantom collapse. Normalize them once here, before any of
        # create_ensemble's mol-graph/RDKit/SMILES conversion paths. Sequence
        # stubs retain the far-side atom's origin_idx and are not placeholders.
        if partial_atom_graph.sequence:
            labels = derive_unit_labels(self._generative_graph)
            origin_bond_id = {str(node): bond_id for node, bond_id in labels.bond_id.items()}
            self._contract_sequence_phantoms(partial_atom_graph.sequence, origin_bond_id)

        # The returned graphs name atoms by (unit_index, unit_atom), two attributes that travel with the node, so a
        # caller may relabel the nodes. A sequence stub carries no unit_index: it is named by its connection index.
        returned_graphs = [partial_atom_graph.atom_graph, *partial_atom_graph.units, *(unit for sequence in partial_atom_graph.sequence for unit in sequence)]
        for returned_graph in returned_graphs:
            stub_name = {node: (_CONNECTION_NAME, data["connection"]) for node, data in returned_graph.nodes(data=True) if _UNIT_INDEX_NAME not in data and "connection" in data}
            for _node, data in returned_graph.nodes(data=True):
                if _CHIRAL_NEIGHBORS_NAME in data:
                    data[_CHIRAL_NEIGHBORS_NAME] = [name_of.get(neighbor, stub_name.get(neighbor, neighbor)) for neighbor in data[_CHIRAL_NEIGHBORS_NAME]]
            for _u, _v, data in returned_graph.edges(data=True):
                if _CIS_TRANS_FROM_NAME in data:
                    named = data[_CIS_TRANS_FROM_NAME]
                    data[_CIS_TRANS_FROM_NAME] = name_of.get(named, stub_name.get(named, named))

        # The stereo bookkeeping stays in the sampler, as on the chain: a returned fragment names its neighbors and
        # nothing else. A unit copy keeps chiral_slot, from which its unit P-SMILES reads the place of a new star.
        for unit in (unit for sequence in partial_atom_graph.sequence for unit in sequence):
            for _node, data in unit.nodes(data=True):
                data.pop(_CONNECTOR_MARK_NAME, None)
                data.pop(_CHIRAL_SLOT_NAME, None)
                data.pop(_REALIZED_PARTNER_NAME, None)
        for unit in partial_atom_graph.units:
            for _node, data in unit.nodes(data=True):
                data.pop(_REALIZED_PARTNER_NAME, None)

        # Only report an unavailable explicit undershoot when it survives all
        # descendant rounding and final hydrogen reconciliation. Nested
        # first-step overshoots are structural quantization that a live
        # ancestor can compensate; warning at the provisional crossing made
        # correctly undershooting final chains look like failures.
        final_tracker = partial_atom_graph.stochastic_tracker
        if termination_flag == 1:
            for sto_atom_id in sorted(forced_overshoot_no_boundary):
                if (
                    sto_atom_id in final_tracker._sto_atom_id_actual_molw
                    and not final_tracker.parent_map.get(sto_atom_id)
                    and final_tracker._sto_atom_id_actual_molw[sto_atom_id] > final_tracker._sto_atom_id_expected_molw[sto_atom_id] + 1e-9
                ):
                    warnings.warn(ForcedOvershootNoBoundary(), stacklevel=1)

        if not molecule_info:
            return partial_atom_graph.atom_graph
        actual_mol_weights = {}
        for instance_id in partial_atom_graph.stochastic_tracker.sto_atom_id_actual_molw:
            stochastic_id = partial_atom_graph.stochastic_tracker._stochastic_atom_id_to_gen_id[instance_id]
            try:
                actual_mol_weights[stochastic_id] += [partial_atom_graph.stochastic_tracker.sto_atom_id_actual_molw[instance_id]]
            except KeyError:
                actual_mol_weights[stochastic_id] = [partial_atom_graph.stochastic_tracker.sto_atom_id_actual_molw[instance_id]]
        distributions = {}
        for stochastic_id, distribution in partial_atom_graph.stochastic_tracker._sto_gen_id_distribution.items():
            try:
                distributions[stochastic_id] = distribution.generate_string(True)
            except AttributeError:
                break
        return (partial_atom_graph.atom_graph, partial_atom_graph.units, partial_atom_graph.bonds_idx, partial_atom_graph.sequence, actual_mol_weights, distributions)

    @staticmethod
    def _contract_sequence_phantoms(sequences, origin_bond_id):
        """Omit inactive split sites and collapse sites represented by mapped stubs.

        Identified internal placeholders without a template bond id cannot bond
        and are omitted, just as in unit pSMILES, leaving room for implicit H.
        A mapped sequence connection stub hanging from a placeholder is
        reattached directly to that placeholder's real anchor, with the realized
        junction edge attributes preserved, and the placeholder is dropped so the
        site is not counted twice. An active placeholder with no such stub is the
        only remaining marker of its split site, so it stays as an unmapped dummy:
        removing it would render an interior fragment as a complete small
        molecule with phantom hydrogens (a divalent carbanion as methanide).
        The dummy's bond takes the cis/trans mark written at its connector. The
        mark of a connector that shows no bond in the fragment moves to the
        other substituent of the double bond, as at an open chain end.
        """
        for sequence in sequences:
            for unit_graph in sequence:
                phantom_nodes = {node for node, data in unit_graph.nodes(data=True) if _is_connector_placeholder(data) and "connection" not in data}
                inactive_nodes = {node for node in phantom_nodes if origin_bond_id.get(unit_graph.nodes[node]["origin_idx"]) is None}
                for node in inactive_nodes:
                    _leave_mark_to_atom(unit_graph, node)
                unit_graph.remove_nodes_from(inactive_nodes)
                phantom_nodes.difference_update(inactive_nodes)
                for component in list(nx.connected_components(unit_graph.subgraph(phantom_nodes))):
                    real_anchors = set()
                    connection_edges = []
                    for phantom_node in component:
                        for neighbor in list(unit_graph.neighbors(phantom_node)):
                            if neighbor in component:
                                continue
                            neighbor_data = unit_graph.nodes[neighbor]
                            if "connection" in neighbor_data:
                                connection_edges.append((neighbor, deepcopy(unit_graph[phantom_node][neighbor])))
                            elif _is_connector_placeholder(neighbor_data):
                                raise RuntimeError("A sequence phantom has an unsupported boundary node. Please report this bug.")
                            else:
                                real_anchors.add(neighbor)

                    if len(real_anchors) != 1:
                        raise RuntimeError(f"A sequence phantom component must have exactly one real anchor, found {len(real_anchors)}. Please report this bug.")
                    real_anchor = next(iter(real_anchors))
                    for connection_node, edge_data in connection_edges:
                        if unit_graph.has_edge(real_anchor, connection_node):
                            raise RuntimeError("A sequence connection is already attached to its phantom's real anchor. Please report this bug.")
                        unit_graph.add_edge(real_anchor, connection_node, **edge_data)
                    # A stub that hung on a single placeholder takes that placeholder's place among the anchor's neighbors.
                    if _CHIRAL_NEIGHBORS_NAME in unit_graph.nodes[real_anchor] and len(connection_edges) == 1 and len(component) == 1:
                        phantom = next(iter(component))
                        unit_graph.nodes[real_anchor][_CHIRAL_NEIGHBORS_NAME] = [
                            connection_edges[0][0] if neighbor == phantom else neighbor for neighbor in unit_graph.nodes[real_anchor][_CHIRAL_NEIGHBORS_NAME]
                        ]
                    if connection_edges:
                        unit_graph.remove_nodes_from(component)
                    else:
                        for phantom_node in component:
                            if unit_graph.nodes[phantom_node].get(_CONNECTOR_MARK_NAME):
                                unit_graph.edges[real_anchor, phantom_node].update({_CIS_TRANS_MARK_NAME: unit_graph.nodes[phantom_node][_CONNECTOR_MARK_NAME], _CIS_TRANS_FROM_NAME: real_anchor})
                _move_marks_of_open_connectors(unit_graph)

    @staticmethod
    def _unit_graph_with_stars(unit_graph, origin_bond_id, origin_bond_order, origin_rank=None):
        """
        Copy of `unit_graph` with one mapped star for every template bond id.
        A split-atom phantom already is the connection star, while a real
        connection atom receives a new star. Either star bonds at its site's
        junction order in `origin_bond_order`, never aromatically: like a
        sequence stub, a star is a non-ring dummy. Its bond carries the
        cis/trans mark the unit wrote at that site. Bond ids deliberately remain
        on placeholder nodes in the generative graph and its JSON export.
        Internal placeholders without a bond id cannot bond and are omitted; the
        mark written at such a site goes to the other substituent. A
        phantom already stands in its atom's neighbor list. A new star takes the
        place of the inter-unit bond it stands in for, so a chiral connection atom
        keeps its configuration (position 0 when no map is given).
        """
        origin_rank = origin_rank or {}
        star_graph = unit_graph.copy()
        for node, data in unit_graph.nodes(data=True):
            bond_id = origin_bond_id.get(data["origin_idx"])
            if bond_id is not None:
                star_bond = {_BOND_TYPE_NAME: origin_bond_order[data["origin_idx"]], _AROMATIC_NAME: False}
                # Use the converter's offset from connection indices to maps.
                if _is_connector_placeholder(data):
                    star_graph.nodes[node]["connection"] = bond_id - _ATOM_MAP_OFFSET
                    star_node = node
                    (anchor,) = unit_graph.neighbors(node)
                else:
                    anchor = node
                    star_node = ("star", node)
                    star_graph.add_node(star_node, **{"atomic_num": 0, _AROMATIC_NAME: False, "charge": 0, "connection": bond_id - _ATOM_MAP_OFFSET})
                    index = data.get(_CHIRAL_SLOT_NAME, {}).get(origin_rank.get(data["origin_idx"], 0))
                    if index is not None:
                        # The star is named by its connection index, like a sequence stub, so the graph can be relabeled.
                        neighbors = list(data[_CHIRAL_NEIGHBORS_NAME])
                        neighbors[index] = (_CONNECTION_NAME, bond_id - _ATOM_MAP_OFFSET)
                        star_graph.nodes[node][_CHIRAL_NEIGHBORS_NAME] = neighbors
                if data.get(_CONNECTOR_MARK_NAME):
                    anchor_data = unit_graph.nodes[anchor]
                    star_bond[_CIS_TRANS_MARK_NAME] = data[_CONNECTOR_MARK_NAME]
                    star_bond[_CIS_TRANS_FROM_NAME] = (anchor_data[_UNIT_INDEX_NAME], anchor_data[_UNIT_ATOM_NAME])
                # A split atom's static edge to its phantom stands for the junction; add_edge updates it.
                star_graph.add_edge(anchor, star_node, **star_bond)
            elif _is_connector_placeholder(data):
                _leave_mark_to_atom(star_graph, node)
                star_graph.remove_node(node)
        _move_marks_of_open_connectors(star_graph, name=lambda node: (star_graph.nodes[node][_UNIT_INDEX_NAME], star_graph.nodes[node][_UNIT_ATOM_NAME]))
        return star_graph

    @staticmethod
    def _validate_unit_psmiles_mol(unit_id, star_mol, expected_maps, expected_real_atom_count, expected_hydrogen_counts):
        """Check star IDs and degrees, the real-atom count, and the unit's sorted (element, hydrogen count) pairs against the template."""
        dummy_atoms = [atom for atom in star_mol.GetAtoms() if atom.GetAtomicNum() == 0]
        actual_maps = sorted(atom.GetAtomMapNum() for atom in dummy_atoms)
        invalid_dummy_degrees = tuple((atom.GetIdx(), atom.GetAtomMapNum(), atom.GetDegree()) for atom in dummy_atoms if atom.GetDegree() != 1)
        actual_real_atom_count = sum(atom.GetAtomicNum() > 0 for atom in star_mol.GetAtoms())
        # Hydrogen counts see star bond orders, which maps and atom counts do
        # not: a star bonded below its junction order leaves its atom
        # hydrogens that no chain has.
        actual_hydrogen_counts = sorted((atom.GetAtomicNum(), atom.GetTotalNumHs()) for atom in star_mol.GetAtoms() if atom.GetAtomicNum() > 0)
        expected_maps = sorted(expected_maps)
        expected_hydrogen_counts = sorted(tuple(pair) for pair in expected_hydrogen_counts)
        if actual_maps != expected_maps or invalid_dummy_degrees or actual_real_atom_count != expected_real_atom_count or actual_hydrogen_counts != expected_hydrogen_counts:
            raise InvalidUnitPSmiles(
                unit_id,
                expected_maps,
                actual_maps,
                invalid_dummy_degrees,
                expected_real_atom_count,
                actual_real_atom_count,
                expected_hydrogen_counts,
                actual_hydrogen_counts,
            )

    def create_ensemble(
        self,
        n_samples,
        output_format="mol_graph",
        ensemble_info=False,
        max_number_of_discarded_chains: int = 100,
        termination_flag: Optional[int] = None,
        json_file: Optional[str] = None,
        json_max_chains: Optional[int] = None,
        parallel: bool = False,
        n_workers: Optional[int] = None,
        seed: Optional[int] = None,
    ):
        """Sample an ensemble while rejecting explicitly chain-local failures.

        ``max_number_of_discarded_chains`` limits consecutive rejected paths
        (per chain in parallel mode). If the limit is reached before any
        success, the first ``DeadSamplingPath`` is re-raised (warning-only
        truncations return ``None``); after one or more successes, the
        accepted shorter ensemble is preserved.  Fatal input/model errors are
        never retried, in either mode.

        With ``ensemble_info=True`` the full :class:`EnsembleData` is returned
        (``None`` on failure); otherwise just the list of molecules.

        ``json_file`` writes the originating G2RINS string, the generative graph (with
        derived unit/bond annotations) and the ensemble data to that path as
        JSON. The file's chains follow ``output_format`` -- SMILES strings, or
        node-link graph dicts for ``"mol_graph"`` (a few hundred times larger
        per chain, so for any sizeable ensemble picking the format is picking
        the file size) -- as recorded in ``format.chain_format``; sequences
        are written as SMILES
        regardless. With the default ``output_format="mol_graph"`` the file
        therefore holds node-link chains; pass ``"smiles"`` for the compact
        chains of earlier versions. ``json_max_chains`` caps only the number
        of chains stored in the file (default ``None`` = all); statistics
        always cover every sampled chain.

        The file's ``ensemble`` section mirrors :class:`EnsembleData`:
        ``units`` in the same order, each ``subgraph`` as networkx node-link
        data (``nx.node_link_graph(data, edges="edges")`` restores it,
        multigraph keys included); node-link chains whose nodes carry the
        atom attributes ``atomic_num``, ``is_connector_placeholder``,
        ``aromatic``, ``charge``, ``num_explicit_h``, ``chiral``,
        ``isotope``, ``origin_idx`` (the template's own key of the node the
        atom came from, whereas the in-memory chain graphs carry it as the
        sampler's string form), ``unit_index`` and ``unit_atom`` (the unit the
        atom was placed with and its position in that unit; the pair is the
        name of the atom) and ``chiral_neighbors`` (for a chiral atom its
        neighbors in writing order: the name of an atom as a two-element list,
        null for a position no bond took, ``"implicit"`` for a bracket hydrogen
        or lone pair; null for every other atom; see
        :func:`mol_graph_to_rdkit_mol`), and whose
        bonds carry ``bond_type``, ``aromatic``, ``cis_trans_mark`` and
        ``cis_trans_from`` (the name of the atom the mark is read from, null
        on a bond without a mark), without the sampler's in-memory
        bookkeeping;
        ``bonds`` with ``nodes`` holding the graph section's ``id`` values,
        whatever type the template used;
        ``mol_weights`` and ``distributions`` keyed by the stochastic id as a
        JSON string. The graph section and the unit subgraphs are exports of
        the creator's private copy of the template (``atomic_num`` as ``int``,
        the placeholder flag on every node, derived export fields dropped), so
        they can differ from :func:`generative_graph_json_data` on the input
        graph for legacy or NumPy-typed graphs. The whole payload is
        normalized like the graph section; non-finite values raise
        ``ValueError`` before the file is opened, and the bytes do not depend
        on the interpreter's hash seed.

        ``parallel=False`` (the default) samples everything in this process.
        ``parallel=True`` samples chains in ``n_workers`` subprocesses:
        ``None`` picks ``max(1, cpu_count - 2)`` capped by ``n_samples``, and
        ``n_workers=1`` is a deliberate escape hatch that runs the serial path
        with no multiprocessing overhead. Passing ``n_workers`` without
        ``parallel=True`` raises ``ValueError``. Workers are fresh interpreter
        processes; the pool skips re-importing the calling script, so
        unguarded scripts are safe on spawn platforms (Windows/macOS).
        Starting the pool costs a few seconds, so parallel pays off once the
        ensemble needs more than a few seconds of serial work; on
        power-limited laptop CPUs (hybrid P/E cores, shared thermal budget)
        the useful worker count is often below the default — tune with
        ``n_workers``.

        ``seed=None`` keeps the historical randomness (serial: the
        library-global RNG; parallel: fresh entropy). An integer seed derives
        one independent stream per chain index from ``SeedSequence(seed)``, in
        both modes: the same seed reproduces the same ensemble across modes
        and worker counts — given the same parsed graph object. A fresh parse
        relabels the graph nodes and reproduces statistics, not bytes. On
        budget exhaustion the modes keep different survivors (serial stops at
        the failure and keeps the prefix, parallel keeps every succeeding
        chain), so the cross-mode equality applies to failure-free runs.
        """

        supported_formats = {"smiles", "mol_graph"}
        molecule_format = output_format.lower()
        if molecule_format not in supported_formats:
            raise ValueError(f"Unsupported format: '{output_format}'. " f"Please choose from {list(supported_formats)}.")

        if n_workers is not None and not parallel:
            raise ValueError("n_workers only applies to parallel=True; the default mode is serial.")
        if parallel and n_workers is not None and n_workers < 1:
            raise ValueError(f"n_workers must be a positive integer, got {n_workers}.")
        if parallel and n_workers is None:
            n_workers = max(1, min((os.cpu_count() or 1) - 2, n_samples))

        # The JSON dump needs unit/sequence info even when the caller did not
        # ask for the returned ensemble information.
        collect_info = ensemble_info or json_file is not None
        if collect_info:
            # Unit labels and subgraphs read only the immutable template, so a
            # template attribute that cannot be copied fails before sampling.
            labels = derive_unit_labels(self._generative_graph)
            unit_subgraphs = _unit_subgraphs(self._generative_graph, labels.unit_nodes)

        total_discards = 0
        discard_reasons = Counter()
        first_discard_cause = None

        if parallel and n_workers > 1:
            # One independent stream per CHAIN INDEX (not per worker): the
            # ensemble is fixed by the seed alone, independent of n_workers,
            # chunking, and the process start method. seed=None draws a fresh
            # entropy root.
            chain_jobs = list(enumerate(np.random.SeedSequence(seed).spawn(n_samples)))
            chunk_size = max(1, n_samples // n_workers)
            chunks = [chain_jobs[i : i + chunk_size] for i in range(0, n_samples, chunk_size)]
            with _no_main_reimport(), concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as executor:
                futures = [executor.submit(_sample_chain_batch, self, chunk, molecule_format, collect_info, max_number_of_discarded_chains, termination_flag) for chunk in chunks]
                # Collected in submission order: records come back sorted by
                # chain index, and a fatal worker error re-raises here exactly
                # like on the serial path.
                chain_results = [chain_result for future in futures for chain_result in future.result()]

            records = []
            for chain_result in chain_results:
                for message, category, filename, lineno in chain_result["warnings"]:
                    warnings.warn_explicit(message, category, filename, lineno)
                total_discards += chain_result["discards"]
                discard_reasons.update(dict(chain_result["reasons"]))
                if chain_result["record"] is not None:
                    records.append(chain_result["record"])
                elif first_discard_cause is None and chain_result["first_cause"] is not None:
                    first_discard_cause = chain_result["first_cause"]

            if len(records) < n_samples:
                # Some chain exhausted its per-chain discard budget; the
                # ensemble-level verdict mirrors the serial rules (preserve
                # partial successes, re-raise the first cause on total loss).
                warnings.warn(TooManyDiscardedChains(max_number_of_discarded_chains), stacklevel=1)
                if not records:
                    warnings.warn(
                        DiscardedSamplingPaths(total_discards, tuple(discard_reasons.items())),
                        stacklevel=2,
                    )
                    if first_discard_cause is not None:
                        raise first_discard_cause
                    return None
        else:
            # Serial path (also parallel=True with n_workers=1: the documented
            # no-multiprocessing escape hatch). Without a seed the chains draw
            # from the library-global RNG as always; with one they use the
            # same per-chain streams as the parallel path, so equal seeds give
            # equal ensembles across modes and worker counts.
            chain_rngs = None
            if seed is not None:
                chain_rngs = [np.random.default_rng(seed_sequence) for seed_sequence in np.random.SeedSequence(seed).spawn(n_samples)]

            records = []
            consecutive_discards = 0
            while len(records) < n_samples:
                rng = chain_rngs[len(records)] if chain_rngs is not None else None
                sample, attempt_reasons, discard_cause, deferred_warnings = _attempt_chain(self, collect_info, termination_flag, rng)
                for caught in deferred_warnings:
                    warnings.warn_explicit(caught.message, caught.category, caught.filename, caught.lineno)
                if sample is None:
                    consecutive_discards += 1
                    total_discards += 1
                    discard_reasons.update(attempt_reasons)
                    if first_discard_cause is None and discard_cause is not None:
                        first_discard_cause = _detach_tracebacks(discard_cause)
                    if consecutive_discards >= max_number_of_discarded_chains:
                        warnings.warn(TooManyDiscardedChains(max_number_of_discarded_chains), stacklevel=1)
                        if not records:
                            # The reason breakdown must reach the caller even when
                            # no chain succeeded; the loop's tail summary is only
                            # reached through success or the partial-preserve break.
                            warnings.warn(
                                DiscardedSamplingPaths(total_discards, tuple(discard_reasons.items())),
                                stacklevel=2,
                            )
                            if first_discard_cause is not None:
                                raise first_discard_cause
                            return None
                        # Preserve already accepted chains. The warning makes the
                        # short result explicit instead of silently replacing it
                        # with None when a later chain exhausts its retry budget.
                        break
                    continue
                consecutive_discards = 0
                first_discard_cause = None
                records.append(_convert_chain(sample, molecule_format, collect_info))

        if total_discards:
            warnings.warn(
                DiscardedSamplingPaths(total_discards, tuple(discard_reasons.items())),
                stacklevel=2,
            )

        list_of_molecules = [record["molecule"] for record in records]

        if not collect_info:
            return list_of_molecules

        bond_counts = {}
        units = {}
        origin_idx_to_unit = {}
        mol_weight_lists = {}
        ensemble_distributions = {}
        list_of_sequences = []
        for record in records:
            # Units from the same template unit share their origin_idx set,
            # so a frozenset of it keys the per-unit tally directly.
            for unit, count in record["molecule_units"].items():
                origin_key = frozenset(data["origin_idx"] for _node, data in unit.nodes(data=True))
                if origin_key in origin_idx_to_unit:
                    units[origin_idx_to_unit[origin_key]] += count
                else:
                    origin_idx_to_unit[origin_key] = unit
                    units[unit] = count

            for bond, count in record["bonds"].items():
                bond_counts[bond] = bond_counts.get(bond, 0) + count

            for stochastic_id, mol_weight_list in record["mol_weights"].items():
                for mol_weight in mol_weight_list:
                    try:
                        mol_weight_lists[stochastic_id] += [mol_weight]
                    except KeyError:
                        mol_weight_lists[stochastic_id] = [mol_weight]

            for stochastic_id, distribution in record["distributions"].items():
                if stochastic_id not in ensemble_distributions:
                    ensemble_distributions[stochastic_id] = distribution

            list_of_sequences.append(record["sequences"])

        # Ensemble aggregates are template-level and format-independent: units
        # and bonds are keyed by the derived labels (which also keeps
        # chemically identical units -- e.g. two Br terminators -- apart) and
        # carry the generative-graph node ids alongside; only chains/sequences
        # follow output_format.
        origin_unit_id = {str(node): unit_id for node, unit_id in labels.unit_id.items()}
        origin_bond_id = {str(node): bond_id for node, bond_id in labels.bond_id.items()}
        origin_endpoint = {origin: f"{origin_unit_id[origin]}.{bond_id}" for origin, bond_id in origin_bond_id.items()}
        origin_rank = {}  # neighbor rank, at the connection atom, of its inter-unit bond
        for u, v, d in self._generative_graph.edges(data=True):
            if not d[_STATIC_NAME]:
                u_rank, v_rank = d.get(_CHIRAL_NEIGHBOR_RANK_NAME, [0, 0])
                origin_rank.setdefault(str(u), u_rank)
                origin_rank.setdefault(str(v), v_rank)
        origin_node = {str(node): node for node in self._generative_graph.nodes}
        # A unit's stars bond at the junction orders its sites realize in chains.
        connection_bond_orders = _connection_bond_orders(self._generative_graph)
        origin_bond_order = {str(node): order for node, order in connection_bond_orders.items()}

        # The public unit representation is validated against the immutable
        # template rather than the sampled unit snapshot it renders. Besides
        # renderer defects, this catches snapshots that lost a real atom or
        # connection site at a merge watermark. This template-only contract
        # could move to a pre-flight check in a future change.
        template_nodes = self._generative_graph.nodes
        template_unit_bond_ids = {unit_id: [labels.bond_id[node] for node in nodes if node in labels.bond_id] for unit_id, nodes in labels.unit_nodes.items()}
        template_unit_real_atom_counts = {unit_id: sum(not _is_connector_placeholder(template_nodes[node]) for node in nodes) for unit_id, nodes in labels.unit_nodes.items()}
        template_unit_hydrogen_counts = _unit_hydrogen_counts(self._generative_graph, labels.unit_nodes, connection_bond_orders)

        unit_g2rins = _verified_unit_texts(self._generative_graph, labels)

        canonical_units = {}
        for unit_graph, count in units.items():
            unit_id = origin_unit_id[next(iter(unit_graph.nodes(data=True)))[1]["origin_idx"]]
            unit_text = unit_g2rins.get(unit_id, "")
            try:
                star_mol = mol_graph_to_rdkit_mol(self._unit_graph_with_stars(unit_graph, origin_bond_id, origin_bond_order, origin_rank), kekulize=False)
                if any(atom.GetIsAromatic() for atom in star_mol.GetAtoms()):
                    # Kekulize mutates bond orders. Preserve the aromatic molecule used for pSMILES export.
                    Chem.Kekulize(Chem.Mol(star_mol), clearAromaticFlags=True)
            except Chem.AtomValenceException as error:
                # A star at its junction order gives the atom every bond it has
                # in the chains, so this is the template's valence error, seen
                # on the unit that carries it.
                site_bond_orders = sorted((labels.bond_id[node], connection_bond_orders[node]) for node in labels.unit_nodes[unit_id] if node in labels.bond_id and node in connection_bond_orders)
                raise UnitJunctionValenceError(unit_id, unit_text, site_bond_orders, error) from error
            except (Chem.KekulizeException, Chem.AtomKekulizeException) as error:
                raise UnitKekulizationError(unit_id, unit_text, error) from error
            self._validate_unit_psmiles_mol(
                unit_id,
                star_mol,
                template_unit_bond_ids[unit_id],
                template_unit_real_atom_counts[unit_id],
                template_unit_hydrogen_counts[unit_id],
            )
            canonical_units[unit_id] = {
                "psmiles": rdkit_mol_to_smiles(star_mol),
                "g2rins": unit_text,
                "subgraph": unit_subgraphs[unit_id],
                "count": count,
            }
        canonical_units = dict(sorted(canonical_units.items(), key=lambda item: (item[0][0], int(item[0][1:]))))

        bond_records = _bond_records(bond_counts, origin_endpoint, origin_node)

        if json_file is not None:
            # The file's chains follow output_format (the caller's format
            # choice decides the file size); sequences are always SMILES.
            if molecule_format == "smiles":

                def _chain_json(molecule):
                    return molecule

                def _sequence_unit_smiles(unit):
                    return unit

            else:

                def _chain_json(molecule):
                    # The file carries the atom and bond attributes plus the
                    # template provenance as the template's own node key (the
                    # sampler tracks it as a string); bookkeeping stays in memory.
                    data = nx.node_link_data(molecule, edges="edges")

                    # The file writes unit_index and unit_atom on every atom, and a name as the list [unit_index, unit_atom].
                    def _file_name(name):
                        return list(name) if isinstance(name, tuple) else name

                    data["nodes"] = [
                        {
                            key: origin_node[node[key]] if key == "origin_idx" else node[key]
                            for key in ("id", *_PartialAtomGraph._ATOM_ATTRS, "origin_idx", _UNIT_INDEX_NAME, _UNIT_ATOM_NAME)
                            if key in node
                        }
                        | {_CHIRAL_NEIGHBORS_NAME: None if node.get(_CHIRAL_NEIGHBORS_NAME) is None else [_file_name(name) for name in node[_CHIRAL_NEIGHBORS_NAME]]}
                        for node in data["nodes"]
                    ]
                    data["edges"] = [
                        {key: edge[key] for key in ("source", "target", *_PartialAtomGraph._BOND_ATTRS) if key in edge} | {_CIS_TRANS_FROM_NAME: _file_name(edge.get(_CIS_TRANS_FROM_NAME))}
                        for edge in data["edges"]
                    ]
                    return data

                def _sequence_unit_smiles(unit):
                    return mol_graph_to_smiles(unit, kekulize=False)

            saved_chains = list_of_molecules if json_max_chains is None else list_of_molecules[:json_max_chains]
            # Every part of the file is normalized before it is opened: the
            # source string here, the graph section by its exporter, and the
            # ensemble section piece by piece below.
            json_data = {"string": _json_safe(self._generative_graph.graph.get("g2rins_string", ""), "$['string']")}
            json_data.update(generative_graph_json_data(self._generative_graph))
            json_data["format"]["chain_format"] = molecule_format
            # The ensemble section (unit subgraphs, node-link chains, weights) is
            # normalized like the graph section before the file is opened, one
            # piece at a time so that only one normalized copy of each
            # node-link chain is ever held.
            ensemble_path = "$['ensemble']"
            json_data["ensemble"] = {
                "units": _json_safe({unit_id: {**info, "subgraph": nx.node_link_data(info["subgraph"], edges="edges")} for unit_id, info in canonical_units.items()}, f"{ensemble_path}['units']"),
                "chains": [_json_safe(_chain_json(molecule), f"{ensemble_path}['chains'][{index}]") for index, molecule in enumerate(saved_chains)],
                "bonds": _json_safe(bond_records, f"{ensemble_path}['bonds']"),
                "mol_weights": _json_safe(mol_weight_lists, f"{ensemble_path}['mol_weights']"),
                "distributions": _json_safe(ensemble_distributions, f"{ensemble_path}['distributions']"),
                "sequences": _json_safe(
                    [[[_sequence_unit_smiles(unit) for unit in sequence] for sequence in chain_sequences] for chain_sequences in list_of_sequences], f"{ensemble_path}['sequences']"
                ),
            }
            with open(json_file, "w") as file_handle:
                json.dump(json_data, file_handle, indent=2)

        if ensemble_info:
            return EnsembleData(
                chains=list_of_molecules,
                units=canonical_units,
                bonds=bond_records,
                sequences=list_of_sequences,
                mol_weights=mol_weight_lists,
                distributions=ensemble_distributions,
            )
        return list_of_molecules
