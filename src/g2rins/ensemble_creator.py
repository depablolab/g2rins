# (C) 2025 Gervasio Zaldivar, Yuan Tian
# SPDX-License-Identifier: GPL-3.0-only

import concurrent.futures
import copy
import functools
import json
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
from .distribution import StochasticDistribution
from .exception import (
    AllZeroSamplingWeights,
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
    ):
        self._rng = rng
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

        if sto_gen_id >= 0:
            if parent_expected_molw is not None:
                try:
                    new_molw = self._sto_gen_id_distribution[sto_gen_id].draw_mw(self._rng, lower=1.0, upper=parent_expected_molw)
                except EmptyTruncatedDistributionSupport as error:
                    if self._zero_support_is_unavoidable:
                        # Mirror normalized_probabilities: on a provably
                        # all-dead template the empty support is a model
                        # error, not per-chain budget luck.
                        raise AllZeroSamplingWeights("nested molecular-weight draw (empty truncated support)") from error
                    raise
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
                        parent_expected_molw = self._sto_atom_id_expected_molw.get(parent_list[len(parent_list) - 1])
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
                parent_expected_molw = self._sto_atom_id_expected_molw.get(parent_list[len(parent_list) - 1])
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
                parent_expected_molw = tracker._sto_atom_id_expected_molw.get(chain[-1]) if chain else None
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
        self._statically_empty_nested_mw_sto_gen_ids = self._find_statically_empty_nested_mw_sto_gen_ids()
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

        self._starting_node_idx, self._starting_node_weight = self._create_init_weights(self.generative_graph)

        self._repeat_unit_starting_node_idx, self._repeat_unit_starting_node_weight = self._create_repeat_units_as_source(self.generative_graph)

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
        upper bound.  When the child support starts strictly above that static
        ceiling, every instantiation raises EmptyTruncatedDistributionSupport
        regardless of the drawn parent target.  Anything ambiguous (unknown
        bounds, infinite parent support, malformed trees) stays out of the
        set, keeping the failure chain-local.
        """
        try:
            first_node = next(iter(self._generative_graph.nodes))
            serial_vectors = tuple(self._generative_graph.nodes[first_node]["molecular_weight_distribution"])
        except (StopIteration, KeyError, TypeError):
            return frozenset()

        bounds = {}
        for sto_gen_id, serial_vector in enumerate(serial_vectors):
            try:
                distribution = StochasticDistribution.from_serial_vector(list(serial_vector))
                frozen = distribution._distribution
                parameters = getattr(frozen, "kwds", {})
                scale = parameters.get("scale")
                if scale is not None and float(scale) == 0.0:
                    point = float(parameters.get("loc", 0.0))
                    if np.isfinite(point):
                        bounds[sto_gen_id] = (point, point)
                    continue
                support_lower, support_upper = frozen.support()
                bounds[sto_gen_id] = (
                    float(support_lower),
                    float(support_upper),
                )
            except (
                AttributeError,
                IndexError,
                TypeError,
                ValueError,
                OverflowError,
                RuntimeError,
            ):
                continue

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
            child_lower = max(child_bounds[0], 1.0)
            parent_upper = parent_bounds[1]
            if np.isfinite(child_lower) and np.isfinite(parent_upper) and child_lower > parent_upper:
                empty_ids.add(child)

        return frozenset(empty_ids)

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

    def _attached_target_is_provably_dead(self, target):
        """Known zero-support failure after attaching ``target``, or None."""
        try:
            component_id = self._node_to_static_component[target]
            sto_gen_id = self._generative_graph.nodes[target]["stochastic_id_tree"][0]
        except (KeyError, IndexError, TypeError):
            return None
        if not isinstance(sto_gen_id, (int, np.integer)) or sto_gen_id < 0:
            return None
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
                target_is_dead = self._attached_target_is_provably_dead(target)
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
        )

        source_stochastic_id_tree = generative_graph.nodes[source]["stochastic_id_tree"]
        source_sto_gen_id = source_stochastic_id_tree[0]
        source_parents_sto_gen_id = source_stochastic_id_tree[1:]
        sto_atom_id, _parent_list = stochastic_object_tracker.register_parent_atom_instances(source_sto_gen_id, source_stochastic_id_tree[1], source_parents_sto_gen_id)

        partial_atom_graph = _PartialAtomGraph(generative_graph, self._static_graph, source, stochastic_object_tracker, sto_atom_id, rng, collect_info=molecule_info)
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
                    and partial_atom_graph.stochastic_tracker._sto_atom_id_actual_molw[active_sto_atom_id] < partial_atom_graph.stochastic_tracker._sto_atom_id_expected_molw[active_sto_atom_id]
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
                cached_margin = avg_termination_cache.get(sto_atom_id)
                if sto_atom_id != active_sto_atom_id and cached_margin is not None and proj_now[sto_atom_id] + cached_margin < expected_i:
                    continue
                avg_termination_weight = partial_atom_graph.get_average_termination_mw(sto_atom_id, self._static_graph, rng)
                avg_termination_cache[sto_atom_id] = avg_termination_weight
                if proj_now[sto_atom_id] + avg_termination_weight >= expected_i:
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
                if termination_flag == 0:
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
                    need_snapshot = expected_i >= 0 and (
                        observed_gain is None
                        or lookahead_gain <= 0.0
                        or proj_now[active_sto_atom_id] + _LOOKAHEAD_MARGIN * lookahead_gain >= expected_i - avg_termination_cache.get(active_sto_atom_id, 0.0)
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
                        actual_mol_weights = partial_atom_graph.stochastic_tracker.sto_atom_id_actual_molw
                        highest_order_sto_id = max(expected_mol_weights, key=expected_mol_weights.get)
                        highest_expected_mol_weight = expected_mol_weights[highest_order_sto_id]
                        highest_actual_mol_weight = actual_mol_weights[highest_order_sto_id]
                        if highest_actual_mol_weight < highest_expected_mol_weight:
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
