# (C) 2025 Gervasio Zaldivar, Yuan Tian
# SPDX-License-Identifier: GPL-3.0-only


class G2RINSError(Exception):
    """
    Generic Exception raised by G2RINS.
    """

    pass


class G2RINSWarning(Warning):
    """
    Generic Warning raised by G2RINS.
    """

    def __init__(self, token):
        self.token = token


class ParsingError(G2RINSError):
    """
    Parsing the Grammar went in an unanticipated manner.
    Please report bug with input string.
    """

    def __init__(self, token):
        super().__init__(token)
        self.token = token

    def __str__(self):
        return f"Unanticipated error while parsing. Please report and provide the input string. Token: {self.token}"


class ParsingWarning(G2RINSWarning):
    """
    Parsing the your string doesn't invalidate the grammar, but there is something to consider to fix.
    """

    pass


class MissingAtomSymbol(ParsingError):
    """An atom node was constructed without an atom symbol child."""

    def __init__(self, class_name):
        self.class_name = str(class_name)
        self.token = self.class_name
        # One base initialization: args mirror __init__ so pickling round-trips.
        Exception.__init__(self, self.class_name)

    def __str__(self):
        return f"Missing atom symbol in {self.class_name}. Please report and provide the input string."


class TooManyTokens(ParsingError):
    def __init__(self, class_name, existing_token, new_token):
        self.class_name = class_name
        self.existing_token = existing_token
        self.new_token = new_token
        self.token = new_token
        # One base initialization: args mirror __init__ so pickling round-trips.
        Exception.__init__(self, class_name, existing_token, new_token)

    def __str__(self):
        string = f"Parsing Error {self.class_name} only expected one token, but got more. "
        string += f"The existing token is {self.existing_token} which conflicts with the new "
        string += f"token {self.new_token}. Most likely an implementation error, please report."
        return string


class UnknownDistribution(G2RINSError):
    def __init__(self, distribution_text: str):
        super().__init__()
        self.distribution_text = distribution_text

    def __str__(self):
        string = f"G2RINS a distribution with the following text {self.distribution_text} is unknown."
        string += " Typo or not implemented distribution."
        return string


class UnsupportedBigSMILES(G2RINSError):
    def __init__(self, token_type: str, other):
        self.token_type = token_type
        self.other = other

    def __str__(self):
        string = f"The provided token {self.token_type} is supported in BigSMILES but not in G2RINS. "
        string += f"This token was requested by the following parsed text {self.other}."
        return string


class GenerationError(G2RINSError):
    pass


class UnsupportedBondDescriptor(G2RINSError):
    """A descriptor embedded between atoms cannot identify a single bond site."""

    def __init__(self, descriptor, unit_text, neighbor_count):
        self.descriptor = str(descriptor)
        self.unit_text = str(unit_text)
        self.neighbor_count = int(neighbor_count)
        super().__init__(self.descriptor, self.unit_text, self.neighbor_count)

    def __str__(self):
        return (
            f"Bond descriptor {self.descriptor!r} in unit {self.unit_text!r} has {self.neighbor_count} atom neighbors. "
            "A descriptor must attach to a single atom in its unit; ring-closure digits on a descriptor also count as neighbors. "
            "Place it at a unit end or in a branch on the intended connection atom."
        )


class UnsupportedChiralConnectorPosition(G2RINSError):
    """Two or more bond connectors stand at one written position of a chiral atom."""

    def __init__(self, atom_text, connectors, unit_text, merged_connector):
        self.atom_text = str(atom_text)
        self.connectors = tuple(str(connector) for connector in connectors)
        self.unit_text = str(unit_text)
        self.merged_connector = str(merged_connector)
        super().__init__(self.atom_text, self.connectors, self.unit_text, self.merged_connector)

    def __str__(self):
        return (
            f"Chiral atom {self.atom_text!r} in {self.unit_text!r} has the bond connectors {', '.join(self.connectors)} at one written position. "
            "Each of them is a bonding site of its own, and a chiral atom takes one neighbor at each written position, so its configuration cannot be read. "
            f"For one site that bonds to either partner, write a single connector that lists the symbols, {self.merged_connector!r}; "
            "otherwise give each connector its own position, or remove the chirality mark."
        )


class UnsupportedChiralLonePairPosition(G2RINSError):
    """A tetrahedral centre with a lone pair is written before all of its neighbors."""

    def __init__(self, atom_text, unit_text):
        self.atom_text = str(atom_text)
        self.unit_text = str(unit_text)
        super().__init__(self.atom_text, self.unit_text)

    def __str__(self):
        return (
            f"Chiral atom {self.atom_text!r} in {self.unit_text!r} has three written neighbors, no hydrogen in its brackets and nothing written before it. "
            "Where its lone pair stands in that spelling is not read consistently, so its configuration cannot be kept. "
            "Write the atom after one of its neighbors (for example C[S@](=O)c1ccccc1 instead of [S@](C)(=O)c1ccccc1)."
        )


class UnsupportedWildcardGeneration(GenerationError):
    """User wildcard atoms can be represented but not sampled as molecules."""

    def __init__(self, node_id, unit_id=None, unit_text=None):
        self.node_id = node_id
        self.unit_id = unit_id
        self.unit_text = unit_text
        super().__init__(self.node_id, self.unit_id, self.unit_text)

    def __str__(self):
        return (
            "Ensemble generation does not support user-specified wildcard atoms ('*' or '[*]'). "
            "Replace them with explicit atoms or end groups (for example, '[<][H]' for a hydrogen terminator). "
            "Parsing and graph export remain supported. "
            f"node_id={self.node_id!r}, unit_id={self.unit_id!r}, unit_text={self.unit_text!r}."
        )


class UnitJunctionValenceError(GenerationError):
    """RDKit reported an atom valence error while rendering a unit's pSMILES.

    ``site_bond_orders`` holds one ``(bond_id, bond order)`` pair per
    connection site of the unit, and ``detail`` is RDKit's message, whose atom
    index counts the atoms of the rendered unit.
    """

    def __init__(self, unit_id, unit_text, site_bond_orders, detail):
        self.unit_id = unit_id
        self.unit_text = str(unit_text)
        self.site_bond_orders = tuple((int(bond_id), int(order)) for bond_id, order in site_bond_orders)
        self.detail = str(detail)
        super().__init__(self.unit_id, self.unit_text, self.site_bond_orders, self.detail)

    def __str__(self):
        sites = ", ".join(f"site {bond_id} at bond order {order}" for bond_id, order in self.site_bond_orders)
        return (
            f"Unit {self.unit_id} ({self.unit_text!r}) has an atom with more bonds than its valence allows "
            f"when its connection sites bond as they do in the chains: {sites}. RDKit reports: {self.detail} "
            "Check the bond symbols written on this unit's bond connectors and on the bond connectors they bond to."
        )


class UnitKekulizationError(GenerationError):
    """RDKit could not assign bond orders to the aromatic system in a unit pSMILES."""

    def __init__(self, unit_id, unit_text, detail):
        self.unit_id = unit_id
        self.unit_text = str(unit_text)
        self.detail = str(detail)
        super().__init__(self.unit_id, self.unit_text, self.detail)

    def __str__(self):
        return f"RDKit could not kekulize unit {self.unit_id} ({self.unit_text!r}). {self.detail}"


class InvalidUnitPSmiles(GenerationError):
    """The generated unit pSMILES violates its template-derived contract.

    Unit validation reports hydrogen counts as sorted ``(atomic_num, hydrogen count)``
    pairs for the unit's real atoms. Both hydrogen-count diagnostics default to empty tuples.
    """

    def __init__(
        self,
        unit_id,
        expected_maps,
        actual_maps,
        invalid_dummy_degrees,
        expected_real_atom_count,
        actual_real_atom_count,
        expected_hydrogen_counts=(),
        actual_hydrogen_counts=(),
    ):
        self.unit_id = unit_id
        self.expected_maps = tuple(expected_maps)
        self.actual_maps = tuple(actual_maps)
        self.invalid_dummy_degrees = tuple(invalid_dummy_degrees)
        self.expected_real_atom_count = int(expected_real_atom_count)
        self.actual_real_atom_count = int(actual_real_atom_count)
        self.expected_hydrogen_counts = tuple((int(atomic_num), int(hydrogens)) for atomic_num, hydrogens in expected_hydrogen_counts)
        self.actual_hydrogen_counts = tuple((int(atomic_num), int(hydrogens)) for atomic_num, hydrogens in actual_hydrogen_counts)
        super().__init__(
            self.unit_id,
            self.expected_maps,
            self.actual_maps,
            self.invalid_dummy_degrees,
            self.expected_real_atom_count,
            self.actual_real_atom_count,
            self.expected_hydrogen_counts,
            self.actual_hydrogen_counts,
        )

    def __str__(self):
        return (
            "Invalid unit pSMILES generated; this is an implementation error. "
            f"unit_id={self.unit_id!r}, expected_maps={self.expected_maps!r}, actual_maps={self.actual_maps!r}, "
            f"invalid_dummy_degrees={self.invalid_dummy_degrees!r}, "
            f"expected_real_atom_count={self.expected_real_atom_count!r}, actual_real_atom_count={self.actual_real_atom_count!r}, "
            f"expected_hydrogen_counts={self.expected_hydrogen_counts!r}, actual_hydrogen_counts={self.actual_hydrogen_counts!r}. "
            "Please report it."
        )


class DoubleBondSymbolDefinition(GenerationError):
    def __init__(self, partial_graph, symbol, bond_attributes, ring_bond_symbols=None):
        self.partial_graph = partial_graph
        self.symbol = symbol
        self.bond_attributes = bond_attributes
        self.ring_bond_symbols = ring_bond_symbols

    def __str__(self):
        if self.ring_bond_symbols is not None:
            ring_bond_idx, opening_symbol, closing_symbol = self.ring_bond_symbols
            return f"The two digits of ring closure {ring_bond_idx} write bond symbols that do not describe the same bond: {opening_symbol} on the first digit and {closing_symbol} on the second. Write the symbol on one digit only or the same symbol on both; the cis/trans symbols / and \\ are read along the string, so on the two digits one must be / and the other \\."
        return f"{self.partial_graph}, {self.symbol}, {self.bond_attributes}"


class UndefinedDistribution(GenerationError):
    def __init__(self, stochastic_obj):
        self.stochastic_obj = stochastic_obj

    def __str__(self):
        return f"The stochastic distribution of the stochastic object {self.stochastic_obj} is not defined. The creation of the generative graph requires that the distribution is defined for each stochastic object."


class ConcatenatedBondConnectors(ParsingError):
    def __init__(self, obj, stochastic_obj):
        self.obj = obj
        self.stochastic_obj = stochastic_obj

    def __str__(self):
        return f"The object {self.obj} in stochastic object {self.stochastic_obj} has concatenated bond connectors which is forbidden by G-G2rins grammar."


class IncorrectNumberOfBondConnectors(ParsingError):
    def __init__(self, obj, expected_number_of_bond_connectors):
        self.obj = obj
        self.expected_number_of_bond_connectors = expected_number_of_bond_connectors

    def __str__(self):
        return (
            f"Incorrect Number of BondConnectors we expected {self.expected_number_of_bond_connectors} but the object {str(self.obj)} of type {type(self.obj)} has {len(self.obj.bond_connectors)}."
        )


class SmilesHasNonZeroBondConnectors(IncorrectNumberOfBondConnectors):
    def __init__(self, obj):
        super().__init__(obj, 0)

    def __str__(self):
        return f"Outside of Stochastic Objects we expect {self.expected_number_of_bond_connectors} bond connectors, but the object {self.obj} of type {type(self.obj)} has the following bond connectors {[str(bc) for bc in self.obj.bond_connectors]}."


class UnmatchedCounterion(ParsingWarning):
    def __init__(self, counterion):
        super().__init__(counterion)

    def __str__(self) -> str:
        return f"The counterion {str(self.token)} found no opposite-charge site in its repeat unit; it is attached to the first atom of the unit instead."


class CounterionChargeImbalance(ParsingWarning):
    def __init__(self, residue, total_charge):
        super().__init__(residue)
        self.total_charge = total_charge

    def __str__(self) -> str:
        return f"The repeat unit {str(self.token)} together with its counterions has a non-zero net charge of {self.total_charge:+d}."


class MonomerHasTwoOrMoreBondConnectors(IncorrectNumberOfBondConnectors):
    def __init__(self, monomer_obj, stochastic_obj):
        super().__init__(monomer_obj, 2)

        self.stochastic_obj = stochastic_obj

    def __str__(self) -> str:
        return f"Monomer repeat units must have at least {self.expected_number_of_bond_connectors} bond connectors. But this object {str(self.obj)} has {len(self.obj.bond_connectors)} bond connectors inside this stochastic object {str(self.stochastic_obj)}."


class EndGroupHasBondConnectors(IncorrectNumberOfBondConnectors):
    def __init__(self, end_obj, stochastic_obj):
        super().__init__(end_obj, 1)

        self.stochastic_obj = stochastic_obj

    def __str__(self) -> str:
        return f"End groups must have at least {self.expected_number_of_bond_connectors} bond connector. But this object {str(self.obj)} has {len(self.obj.bond_connectors)} bond connectors inside this stochastic object {str(self.stochastic_obj)}."


class NoExplicitInitiation(ParsingWarning):
    def __init__(self, stochastic_object):
        super().__init__(stochastic_object)

    def __str__(self) -> str:
        string = f"No explicit initiator defined. The stochastic object {str(self.token)} has an empty left terminal bond connector '[]' and an empty list of initiators."
        # string += "Repeat units will be used as initiators."
        return string


class NoExplicitTermination(ParsingWarning):
    def __init__(self, stochastic_object):
        super().__init__(stochastic_object)

    def __str__(self) -> str:
        string = f"No explicit terminator defined. The stochastic object {str(self.token)} has an empty right terminal bond connector '[]' and an empty list of terminators. "
        string += "In this case, please consider adding hydrogen groups in the list of terminators, with bond connector symbols that match the G2RINS string: '{[] ... ; [$/</>][H] []}'"
        return string


class EmptyBondConnectorInTerminalBondConnectorList(ParsingError):
    def __init__(self, terminal_bond_connectors, stochastic_object):
        self.terminal_bond_connectors = terminal_bond_connectors
        self.stochastic_object = stochastic_object

    def __str__(self) -> str:
        return f"The terminal bond connector list {self.terminal_bond_connectors} of the stochastic object:\n{self.stochastic_object}\nhas empty bonds.\nEmpty bonds in lists of terminal bond connectors with length > 1 are not allowed."


class IncorrectNumberOfBondProbabilities(ParsingError):
    def __init__(self, token, bond_connector, expected_length):
        super().__init__(token)
        self.bond_connector = bond_connector
        self.expected_length = expected_length
        if self.bond_connector.bond_probabilities is not None:
            raise RuntimeError(f"Implementation error, please report on GitHub https://github.com/depablolab/g2rins/issues . {str(self.bond_connector)} {str(self.token)} ")

    def __str__(self):
        return f"The bond connector '{str(self.bond_connector)}' from the stochastic object '{str(self.token)}' specifies {len(self.bond_connector.bond_probabilities)} bond probabilities, but the stochastic object has {self.expected_length} bond connectors. Adjust the bond probabilities to match the bond connectors."


class NoInitiationForStochasticObject(ParsingWarning):
    def __init__(self, stochastic_obj, partial_graph):
        super().__init__(stochastic_obj)
        self.partial_graph = partial_graph

    def __str__(self):
        return f"The stochastic object {str(self.token)} cannot generate entry points to start initiations. Check if the left terminal bond connector is meant to be empty or if you have correct end groups that can act as initiators."


class NoTerminationForStochasticObject(ParsingWarning):
    def __init__(self, stochastic_obj, partial_graph):
        super().__init__(stochastic_obj)
        self.partial_graph = partial_graph

    def __str__(self):
        return f"The stochastic object {str(self.token)} lacks explicit termination."  # TODO: implement automatic hydrogenation of repeat unit with no explicit termination


# No NoLeftTransitions/NoRightTransitions warnings exist: a declared terminal
# symbol always creates the corresponding half-bond (unconditional appends in
# StochasticObject._generate_partial_graph), so those states are unreachable;
# a declared entry/exit that generation cannot use is reported by
# StochasticMissingPath instead.


class StochasticMissingPath(ParsingWarning):
    def __init__(self, stochastic_obj, source_bc_pos):
        super().__init__(stochastic_obj)
        self.source_bc_pos = source_bc_pos

    def __str__(self):
        return f"The stochastic object {str(self.token)} defines that it can be entered via the bond connector in position {str(self.source_bc_pos)} as defined by the left terminal connector. However, when entered there there is no path to reach any of the exit bond connectors as defined by the right terminal bond connector."


class IncompatibleBondTypeBondConnector(ParsingError):
    def __init__(self, bond_type_lhs, bond_type_rhs, written_path):
        self.bond_type_lhs = bond_type_lhs
        self.bond_type_rhs = bond_type_rhs
        self.written_path = written_path
        self.token = None
        # One base initialization: args mirror __init__ so pickling round-trips.
        Exception.__init__(self, bond_type_lhs, bond_type_rhs, written_path)

    def __str__(self):
        return f"Two bond connectors that bond to each other join bonds of different order, so the bond between their atoms is undefined. Written from one atom to the other, through the bond connectors: {self.written_path}, where a bond written without a symbol is single. The two bonds leading to connecting bond connectors and any symbol written between the bond connectors must have the same order (the cis/trans symbols / and \\ are single bonds): '[<]=CC[>]' joins a double bond with an implicit single bond, '[<]=CC=[>]' is consistent."


class UnvalidatedGenerationSource(G2RINSWarning):
    def __init__(self, source, known_source_ids, graph):
        self.source = source
        self.known_source_ids = known_source_ids
        self.graph = graph

    def __str__(self):
        return f"Attempt to create an atom graph from a generative graph with source node_idx {self.source} but this is not one of the known starting points ({self.known_source_ids}) of the generative graph."


class InvalidGenerationSource(G2RINSError):
    def __init__(self, source, nodes, graph):
        self.source = source
        self.nodes = nodes
        self.graph = graph
        super().__init__(source)

    def __str__(self):
        return f"Attempt to create an atom graph from source node_idx {self.source!r}, " f"which is not one of the {len(self.nodes)} node idx of the generative graph."


class NoValidGenerationSource(G2RINSError):
    """Automatic source selection has no candidates in the requested mode."""

    def __init__(self, use_repeat_units_as_source=False):
        self.use_repeat_units_as_source = bool(use_repeat_units_as_source)
        super().__init__(self.use_repeat_units_as_source)

    def __str__(self):
        mode = "repeat-unit" if self.use_repeat_units_as_source else "default"
        return f"No valid automatic generation source is available in {mode} source mode. " "Supply an explicit valid source or revise the G2RINS initiation paths."


class PossibleNonRepresentativePolymerChain(G2RINSWarning):
    _MESSAGE = (
        "The created atom graph might not be representative. This can happen when the process of creation "
        "leads to unintended behaviors. For instance, a prepolymer represented by an inner stochastic "
        "object reached itself the target MW of a larger polymer represented by a higher-order stochastic "
        "object. This can lead to the interruption of the chain creation in complex structures. Please, "
        "check the G2RINS string and evaluate if the chain should be discarded."
    )

    def __init__(self, token=None):
        self.token = token
        super().__init__(token)
        Warning.__init__(self, self._MESSAGE)

    def __str__(self):
        if self.token is None:
            return self._MESSAGE
        return f"{self._MESSAGE} Token: {self.token}"


class UndershootSnapshotMissed(G2RINSWarning):
    _MESSAGE = (
        "A molecular weight crossing was reached before an undershoot snapshot was taken, so this "
        "chain falls back to the overshoot state, which can bias it above its target molecular "
        "weight. This should be rare: a single growth step added more than the adaptive lookahead "
        "(a fixed multiple of the largest mass gain previously seen for the stochastic object, "
        "e.g. a nested stochastic object grew unusually large in one step). If ensembles look "
        "biased, please report the string."
    )

    def __init__(self, token=None):
        self.token = token
        super().__init__(token)
        Warning.__init__(self, self._MESSAGE)

    def __str__(self):
        if self.token is None:
            return self._MESSAGE
        return f"{self._MESSAGE} Token: {self.token}"


class CountLawUnresolved(G2RINSWarning):
    """A count law (poisson, flory_schulz) could not be converted to molecular
    weights because no repeat unit of its stochastic object can ever be placed;
    its counts are read in g/mol and the sampler reports the dead decision itself."""

    _MESSAGE = "No repeat unit of this stochastic object can be placed, so the mean repeat-unit mass " "behind its count law is undefined and the drawn counts are read in g/mol."

    def __init__(self, token=None):
        self.token = token
        super().__init__(token)
        Warning.__init__(self, self._MESSAGE)

    def __str__(self):
        if self.token is None:
            return self._MESSAGE
        return f"{self._MESSAGE} Token: {self.token}"


class CountLawBelowEndGroups(G2RINSWarning):
    """A count law (poisson) asks for no more mass than the end groups of its
    stochastic object carry; it is read with zero repeat units and the sampler
    builds the shortest chains it can."""

    def __init__(self, end_group_mass, token=None):
        self.token = token
        self.end_group_mass = end_group_mass
        super().__init__(token)
        Warning.__init__(self, end_group_mass, token)

    def __str__(self):
        message = (
            f"This count law asks for no more mass than the end groups of its stochastic object carry ({self.end_group_mass:.1f} g/mol), "
            "so it is read with zero repeat units and the sampler builds the shortest chains it can."
        )
        if self.token is None:
            return message
        return f"{message} Token: {self.token}"


class CountLawFitNotConverged(G2RINSWarning):
    """The end-group mass estimated for a stochastic object of a string with a
    count law (poisson, flory_schulz) did not settle; the last estimate is used,
    so the masses bound to the count laws that depend on it are approximate."""

    def __init__(self, end_group_mass, next_end_group_mass, token=None):
        self.token = token
        self.end_group_mass = end_group_mass
        self.next_end_group_mass = next_end_group_mass
        super().__init__(token)
        Warning.__init__(self, end_group_mass, next_end_group_mass, token)

    def __str__(self):
        message = (
            f"The end-group mass of this stochastic object did not converge (last estimates {self.end_group_mass:.3f} and "
            f"{self.next_end_group_mass:.3f} g/mol); {self.end_group_mass:.3f} g/mol is used and the bound count-law masses are approximate."
        )
        if self.token is None:
            return message
        return f"{message} Token: {self.token}"


class ForcedOvershootNoBoundary(G2RINSWarning):
    """A final explicit undershoot remained impossible because no valid
    owner-level boundary existed below the target.

    This is distinct from :class:`UndershootSnapshotMissed`: the adaptive
    lookahead did not lose a usable state. The object either crossed on its
    first owner-level step or its immediately preceding complete boundary was
    already at/over target, so the only chemically complete final result is the
    overshoot topology.
    """

    _MESSAGE = (
        "An undershoot was requested, but this stochastic object crossed its target before "
        "a chemically complete owner-level undershoot boundary existed. The chain therefore "
        "uses the unavoidable overshoot state."
    )

    def __init__(self, token=None):
        self.token = token
        super().__init__(token)
        Warning.__init__(self, self._MESSAGE)

    def __str__(self):
        if self.token is None:
            return self._MESSAGE
        return f"{self._MESSAGE} Token: {self.token}"


class DeadSamplingPath(G2RINSError):
    """The current stochastic chain reached a local sampling dead end.

    Unlike a fatal model error, another chain can take a different earlier
    stochastic path and avoid this state.  ``create_ensemble`` may therefore
    reject this chain explicitly and retry.  Direct sampling receives this
    wrapper; the precise underlying sampling error is retained in
    ``__cause__`` (except when re-raised from a ``parallel=True`` run: the
    cause chain does not survive pickling across the process boundary).

    ``*details`` keeps subclasses reconstructible from ``Exception.args`` for
    process workers and pickle round-trips.
    """

    def __init__(self, context, *details):
        self.context = context
        super().__init__(context, *details)

    def __str__(self):
        return (
            f"The current chain reached the dead sampling path '{self.context}'. "
            "Another chain may avoid this path, but rejecting it conditions the "
            "returned ensemble on successful generation."
        )


class EmptyTruncatedDistributionSupport(DeadSamplingPath):
    """A truncated molecular-weight draw was requested over an interval that
    carries no probability mass (e.g. a nested stochastic object whose
    distribution lies entirely above the remaining parent budget).

    Chain-local: whether a chain reaches such a draw depends on the parent
    target it happened to draw, so create_ensemble treats this as a counted
    discard rather than aborting the run.
    """

    def __init__(self, context, lower, upper):
        self.lower = lower
        self.upper = upper
        super().__init__(context, lower, upper)

    def __str__(self):
        return (
            f"The truncated sampling interval [{self.lower:g}, {self.upper:g}] of '{self.context}' "
            "contains no probability mass; the requested bounds exclude the distribution's support "
            "(e.g. a nested target distribution lying above the remaining parent budget)."
        )


class AllZeroSamplingWeights(G2RINSError):
    """Every candidate of a sampling decision carries zero weight.

    The generation weights are products of the declared bond weights and molar
    amounts.  At a route shared by every allowed source this is a fatal model
    error (for example, a |0| molar amount on every alternative).  If the
    decision was reached only through one stochastic route, the sampler may
    wrap it in ``DeadSamplingPath`` so an ensemble can reject that chain and
    try a viable route.
    """

    def __init__(self, context):
        self.context = context
        super().__init__(context)

    def __str__(self):
        return (
            f"Every candidate of the '{self.context}' decision has zero sampling weight "
            "(bond weight x molar amount). Check the G2RINS string for zero molar "
            "amounts (e.g. '|0|') or zero bond weights that leave no valid alternative."
        )


class DiscardedSamplingPaths(G2RINSWarning):
    """Summary of chain-local paths rejected while building an ensemble."""

    def __init__(self, discarded_count, reasons):
        self.discarded_count = int(discarded_count)
        self.reasons = tuple(sorted((str(reason), int(count)) for reason, count in reasons))
        Warning.__init__(self, self.discarded_count, self.reasons)

    def __str__(self):
        reason_text = ", ".join(f"{reason}: {count}" for reason, count in self.reasons)
        return (
            f"Discarded {self.discarded_count} chain-local sampling path(s) "
            f"while generating the ensemble ({reason_text}). The returned "
            "ensemble is conditioned on avoiding these unsuccessful paths."
        )


class TruncatedNestedDistribution(G2RINSWarning):
    """The distribution of a nested stochastic object overlaps that of its parent.

    ``inner`` and ``outer`` are the two distributions as written, ``inner_id``
    and ``outer_id`` the stochastic object ids that key
    ``EnsembleCreator.get_distributions()`` and the ensemble output, and
    ``overlapped_mass`` the share of independent draws from the two declared
    distributions in which the nested draw exceeds the parent's.
    """

    def __init__(self, inner, outer, overlapped_mass, inner_id, outer_id):
        self.inner = inner
        self.outer = outer
        self.overlapped_mass = overlapped_mass
        self.inner_id = inner_id
        self.outer_id = outer_id
        Warning.__init__(self, inner, outer, overlapped_mass, inner_id, outer_id)

    def __str__(self):
        return (
            f"Stochastic object {self.inner_id} with the distribution {self.inner} is nested in stochastic object {self.outer_id} with the distribution {self.outer}. "
            f"In independent draws from the declared distributions, the nested target exceeds the parent target about {self.overlapped_mass:.0%} of the time. "
            "Applying the parent limit can truncate the nested distribution or leave no valid nested target."
        )


class TooManyStochasticObjects(G2RINSError):
    """The string declares more stochastic objects than the graph schema holds.

    Per-node vectors (molecular_weight_distribution, unit_molar_amounts,
    stochastic_id_tree) have one slot per stochastic object id up to a fixed
    depth, so ids beyond it cannot be represented.
    """

    def __init__(self, count, limit):
        self.count = count
        self.limit = limit
        super().__init__(count)

    def __str__(self):
        return (
            f"The G2RINS string declares {self.count} stochastic objects, but the "
            f"generating-graph schema supports at most {self.limit} (fixed-size per-node "
            "vectors, see _STOCHASTIC_TREE_DEPTH). Split the string or increase the limit."
        )


class IncompatibleGenerativeGraphSchema(G2RINSError):
    """A generative graph lacks valid attributes the sampler requires.

    Sampling silently generates truncated, end-group-less molecules when edges
    lack the per-edge 'stochastic_id', so an explicit check rejects graphs
    built against an older schema. Zero-number nodes also require explicit
    placeholder identification to distinguish them from user wildcard atoms.
    """

    def __init__(self, missing_attribute, location="edges", node_id=None, reason="missing", detail=None):
        self.missing_attribute = missing_attribute
        self.location = location
        self.node_id = node_id
        self.reason = reason
        self.detail = detail
        super().__init__(self.missing_attribute, self.location, self.node_id, self.reason, self.detail)

    def __str__(self):
        message = f"The '{self.missing_attribute}' attribute is {self.reason} on {self.location} in the provided generative_graph"
        if self.node_id is not None:
            label = "edge" if self.location == "edges" else "node_id"
            message += f" ({label}={self.node_id!r})"
        message += ". "
        if self.detail:
            message += self.detail + " "
        if self.reason == "invalid":
            return message + "Correct this attribute in the graph or its producer."
        return message + (
            "Supply the required attribute in the graph producer. If this is an older parsed graph, "
            "rebuild it from the original G2RINS string with "
            "get_graph_creator().get_generative_graph(include_bond_connectors=False)."
        )


class TooManyDiscardedChains(G2RINSWarning):

    def __init__(self, max_number_of_discarded_chains, token=None):
        self.token = token
        self.max_number_of_discarded_chains = max_number_of_discarded_chains
        super().__init__(token)
        Warning.__init__(self)

    def __str__(self):
        if self.token is None:
            return f"The number of discarded non-representative chains exceeded max_number_of_discarded_chains = {self.max_number_of_discarded_chains}. This might be due to problems in the G2RINS string or an implementation issue. Please revise the string. If correct, consider increasing max_number_of_discarded_chains. If the issue persists, please report the problem."

        return f"The number of discarded non-representative chains exceeded max_number_of_discarded_chains = {self.max_number_of_discarded_chains}. This might be due to problems in the G2RINS string or an implementation issue. Please revise the string. If correct, consider increasing max_number_of_discarded_chains. If the issue persists, please report the problem. Token: {self.token}"


class IncompleteStochasticGeneration(G2RINSError):
    def __init__(self, partial_atom_graph):
        self._partial_atom_graph = partial_atom_graph
        self.atom_graph = partial_atom_graph.atom_graph

    @property
    def num_open_bonds(self):
        num_bonds = 0
        for sto_atom_id in self._partial_atom_graph._open_half_bond_map:
            for _bond in self._partial_atom_graph._open_half_bond_map[sto_atom_id]:
                num_bonds += 1
        return num_bonds

    def __str__(self):
        num_bonds = self.num_open_bonds
        if num_bonds == 0:
            return f"Incomplete Stochastic Generation: since there are {num_bonds} open bonds this may be intended. You can catch this exception and use the `atom_graph` property as a result."
        return f"Incomplete Stochastic Generation: {num_bonds} are still unaccounted for this is likely an imprecise G2RINS string or a bug."


class InvalidChiralityOrder(ParsingError):
    def __str__(self):
        return f"The chirality specification {self.token} has an order outside the range of its class (TH and AL 1-2, SP 1-3, TB 1-20, OH 1-30)."


class InconsistentChiralityClass(ParsingError):
    def __init__(self, token, atom_text, degree, unit_text=""):
        Exception.__init__(self, token, atom_text, degree, unit_text)
        self.token = token
        self.atom_text = atom_text
        self.degree = degree
        self.unit_text = unit_text

    def __str__(self):
        location = f" in unit {self.unit_text!r}" if self.unit_text else ""
        token = str(self.token)
        if token not in ("@", "@@") and not token.startswith("@TH"):
            # Another class: the number of neighbors is not what is wrong.
            return (
                f"Cannot generate {self.token} on {self.atom_text}{location}: polymer atom stereochemistry supports tetrahedral @, @@, @TH1 and @TH2 only. "
                "Remove the mark to generate the atom without a specified geometry; versions 1.0.1 and 1.1.0 ignored the mark and gave those molecules."
            )
        return (
            f"Cannot generate {self.token} on {self.atom_text}{location} with written degree {self.degree}. "
            "Tetrahedral @, @@, @TH1 and @TH2 need four ligand positions, including any bracket hydrogen or lone pair."
        )


class ChiralityNotApplied(G2RINSWarning):
    def __str__(self):
        return f"Chirality class {self.token} is carried in the graph but not applied to the RDKit molecule; those centers are left unspecified."


class ChiralNeighborOrderMissing(ChiralityNotApplied):
    """Chiral atoms of a mol graph that carry a chirality code but no chiral_neighbors; the token is their number."""

    def __str__(self):
        return (
            f"{self.token} chiral atom(s) carry a chirality code but no chiral_neighbors, so those centers are left unspecified in the RDKit molecule. "
            "Bond ranks (chiral_neighbor_rank) are not read in its place: a graph does not record which end of a bond a rank belongs to, so the order "
            "would follow the order of the graph's nodes. Sample the molecule again, or give every chiral atom its chiral_neighbors."
        )


class CisTransReferenceMissing(G2RINSWarning):
    """Bonds of a mol graph that carry a cis/trans mark but no cis_trans_from; the token is their number."""

    def __str__(self):
        return (
            f"{self.token} bond(s) carry a cis/trans mark but no cis_trans_from, the atom the mark is read from, so those marks are not set in the "
            "RDKit molecule. Read in the order the graph lists a bond, a mark would follow the order of the graph's nodes. Sample the molecule again, "
            "or name the atom in cis_trans_from."
        )


class UnknownIsotopeMass(G2RINSWarning):
    def __init__(self, atomic_num, isotope):
        super().__init__((atomic_num, isotope))
        self.atomic_num = atomic_num
        self.isotope = isotope

    def __str__(self):
        return f"No tabulated mass for isotope {self.isotope} of element {self.atomic_num}; its mass number is used as the mass."
