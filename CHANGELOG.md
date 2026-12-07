# Changelog

Notable, user-visible changes to G²RINS. The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions correspond to the repository's `v*` git tags. Major versions are reserved for changes to the generation algorithm or to the scope of the representation, so a minor version may carry incompatible changes; each release lists them under _Breaking changes_ with their migration path, and patch versions contain fixes only (policy in `CONTRIBUTING.md`).

## [Unreleased]

### Added

- Stereochemistry and isotopes written in a G²RINS string survive into the generative graph, the sampled molecular graphs, the RDKit molecules and the per-unit P-SMILES: tetrahedral chirality (`@`, `@@`, `@TH1`, `@TH2`), square-planar centers (`@SP1`-`@SP3`), double-bond geometry (`/`, `\`) and isotopes (`[13C]`). Allene, trigonal-bipyramidal and octahedral marks are carried in the graphs and reported with a `ChiralityNotApplied` warning at RDKit conversion. Both graphs gained the node attributes `chiral` (0 none, 1 `@TH1`, 2 `@TH2`, 3 `@AL1`, 4 `@AL2`, 5-7 `@SP1`-`@SP3`, 8-27 `@TB1`-`@TB20`, 28-57 `@OH1`-`@OH30`; a bare `@`/`@@` is resolved by the atom's written degree) and `isotope` (mass number, 0 when unspecified), and the edge attributes `cis_trans_mark` (0 none, 1 `/`, 2 `\`, read from u to v) and `chiral_neighbor_rank` (position of the bond among the written neighbors of each end). Isotopic masses enter the molecular-weight accounting. On a bond that joins two units, `cis_trans_mark` is the mark written in the source unit and the new edge attribute `cis_trans_flip` records that the target unit wrote the opposite mark on its side; that unit is then placed with all its marks inverted, so the geometry written in both units is kept: `[<]/C=C\[>]` and `[$]\C=C/[$]` give all-cis chains, `[$]/C=C/[$]` an all-trans chain.
- A chirality order outside its class (`@OH45`) raises `InvalidChiralityOrder`; a class that contradicts the atom's written degree (`@TB1` on a four-coordinate atom) raises `InconsistentChiralityClass`.

### Changed

- Bonds of different order leading to bond connectors that bond to each other (`[<]=CC[>]`) raise `IncompatibleBondTypeBondConnector` instead of warning and silently dropping the pairing. The cis/trans symbols `/` and `\` count as single bonds, and bond symbols are no longer compared along paths through atoms, which removed spurious warnings.

### Fixed

- A repeat unit whose two junction bonds carry different cis/trans symbols (`[<]/C=C\[>]`) was rejected as a bond-type mismatch and produced a single repeat unit, and `[$]`-paired alkenes could come out with mixed or inverted geometry; every unit now keeps its written geometry at every junction.
- A bond symbol written on a ring-closure digit (`C1CCCCC=1`, `C/1CCCCC/C=C1`) was dropped; the bond order and the cis/trans mark now reach the graph, and contradicting symbols on the two digits of one ring closure raise `DoubleBondSymbolDefinition`; the directional symbols are read along the string, so on the two digits they agree when opposite (`C/1CCCCC\1`).



Development-tree changes, not a release announcement or a v1.0.0 API guarantee.
See [migration and safety details](docs/migration.md) and the
[feature support matrix](docs/index.md#feature-support-matrix).

### Breaking changes

- **2026-10-30 — convergence checkpoints fail closed on model identity.**
	New full/statistics checkpoints include `g2rins-model-fingerprint/v1` for
	chemistry, distribution/weight/hierarchy data and operational graph order,
	plus a separate origin-ID digest. All are checked before RNG restoration,
	workers or sampling. Persist/restore the original creator; fresh source parsing
	does not preserve origin-indexed metadata. Checkpoints without a supported
	fingerprint cannot resume; restart instead. Non-checkpoint sampling is unchanged.
	See [identity and migration contract](docs/checkpoint-model-fingerprint.md).
- **2026-10-30 — direct mass MWD replaces experimental NB.** `mwd(Mw,Mn)`
	now draws Gamma/Schulz–Zimm number-weighted target masses directly, without
	recipe calibration or conversion to a polymerization count. Equal moments
	give a point mass. The standard graph sampler is used; target moments need
	not equal actual final molecular moments. The NB compilers/count assembly,
	`ShiftedNegativeBinomial`, long DSL alias and `nb_realization` selector have
	been removed. Old NB v3/14-wide graph artifacts and checkpoints fail closed;
	reviewed source must be rebuilt and sampling restarted. Gamma uses v4/16-wide
	vectors with the retired NB positions reserved. Unversioned `mwd` source text
	cannot reveal its old meaning; review it explicitly before reuse. Existing
	ordinary distributions and nested mass-stop semantics remain unchanged.
	See [MWD contract and migration](docs/mwd.md). The NB entries and receipts
	below record the superseded development implementation, not current support.
- **Graph JSON v2 requires explicit zero-node identity.** Export and ensemble construction reject `atomic_num=0` nodes lacking boolean `is_connector_placeholder`: `True` means internal placeholder, `False` user wildcard. Graphs without zero-number nodes may omit it. Changing `format.version` alone is insufficient. Prefer rebuilding from source strings. Use `mark_legacy_connector_placeholders` only with known provenance: pendant user wildcards have the same one-static-neighbor shape as placeholders. Its count-only warning does not verify identities; audit changed flags. Without that provenance, recover identities from the producer first. See [full migration conditions](docs/migration.md#generative-graph-json-format-v2).
- **Ensemble output v2** shares `format.version=2`: unit `frequency` becomes `count`, bond `between` becomes `labels`, units add NetworkX `subgraph`, and bonds add aligned connection-atom `nodes`. Unit records are not directly JSON-serializable; template attributes must be deep-copyable. Default `mol_graph` JSON now stores node-link chains, not SMILES; request `smiles` for compact strings. Equality is structural. See [output migration](docs/migration.md#ensemble-output-format-v2).
- **User wildcards cannot generate ensembles.** `*`/`[*]` still parse/export but raise `UnsupportedWildcardGeneration` at creator construction. Use explicit atoms/end groups. Atomic-number/placeholder validation and unsupported multi-neighbor descriptors now fail early; see [validation and diagnostics](docs/migration.md#wildcards-and-construction-validation).

### Building-block population statistics

- Independent, keyword-only `building_block_statistics=True` supports fixed-size/convergence and serial/parallel runs, including companion single/catalog APIs and CLIs. Fixed-size needs `ensemble_info=True` or `json_file`; convergence works with `metadata=False` and no retained payload. Checkpoint/resume, including callbacks, is unsupported.
- Detached `building-block-statistics/v1` results count all accepted samples: exact type/motif occurrences, once-per-chain presence, and directed site endpoints. Root-incident covalent multistars distinguish parallel arms, repeated same-type neighbors, self-links, and isolates; association is excluded. Probabilities condition on occupied source-site endpoints, not eligible sites or input weights. Workers supply raw counters to the ordered parent, never averaged probabilities or representative weights. See [schema and semantics](README.md#building-block-population-statistics).
- Building-block rows also report the pooled mean size and count of connected same-`unit_id` covalent regions (association excluded); `site_neighbor_probabilities` aggregates directed endpoints by source unit/site and target unit. These describe the accepted generated ensemble.
- Counting reuses occurrence connectivity without solely-for-counts graphs/SMILES/canonicalization. It neither enables topology/motif retention nor replaces instance graphs or implements exact whole-topology counts. The [serial measurements](benchmarks/BUILDING_BLOCK_STATISTICS_2026-10-19.md) are for the earlier source snapshot; the [parallel receipt](benchmarks/BUILDING_BLOCK_PARALLEL_2026-10-19.md) is validation, not speedup evidence. See [benchmark selector/methods](benchmarks/README.md#building-block-statistics-toggle).

### Added

- Experimental `mwd(Mw,Mn)` with recipe-bound affine calibration and explicit
	`nb_realization="physical_compound"` count-led assembly. Physical C1/C2 linear
	and B1/B2 closed-moment branching include composition/random-cap variance;
	one whole-molecule `N=1+K` means one seed plus `K` real additions, not a count
	per arm, followed by actual caps. Default `target_mass` stays affine/two-port
	linear; the C2 32-state limit is not a branching-frontier bound. B1/B2
	first-two-moment closure is not a full i.i.d. molecular-mass law.
- **2026-10-29 current extension — B3:** if the exact B1/B2 closure theorem
	does not apply, `correlated_frontier` evaluates deterministic fixed-`N`
	frontier moments and finite computed count-mixture levels with analytic
	polynomial Chernoff tail remainder bounds, **not formal floating-point
	interval arithmetic**. Invalid chemistry/numerical errors do not select this
	fallback. Moment-solver limits are 16 classes, 20,000 states, 5,000,000
	transitions and 4096 computed count levels; sampled NB count support remains
	**untruncated**. Inverse fitting is bounded/local, not global uniqueness.
	With unbounded random child rewards, conditional RMS/Minkowski envelopes
	bound first/second mass moments, **not mass support**. Chernoff count-tail
	guards are unchanged; numerical certification is float-inflated, not intervals.
- **2026-10-29 expanded extension — generalized independent nested macros:**
	pure child-as-entire-parent-repeat, anchored backbone insertions, heterogeneous
	parent/child repeats, sibling and recursive backbone/pendant combinations,
	and B1/B2/B3 roots with per-selected-unit rewards are implemented. Private
	**real representative chemistry scaffolds**, never mean-mass atoms, are fully
	substituted by independently count-drawn actual children per selected actual
	parent repeat; no private scaffold/cap origins escape final graphs. Calibration
	retains frontier/composition covariance and full child variance, with a count
	law per level including rewards, not a discarded plain-parent fit first.
	Each level requires `physical_compound` `mwd` for the entire isolated final
	child. Ten declarations total include siblings. Oriented f2 child entry/exit
	sets must each remain one endpoint in every reachable child state, with
	identity-independent external source/target laws. Declared shared-carbon split
	sites contract to real atoms on the general macro path; bare nonnested
	same-atom multiports remain unsupported. Arbitrary multiboundary/random-affinity/
	coupled interfaces are not supported: this is not unconstrained backbone
	chemistry. Failures do not redraw counts or rewind RNG; legacy mass-stop
	nested RNG-order parity is not promised.
- **2026-10-29 current extension — NB convergence checkpoints:** seeded
	`checkpoint` / `checkpoint_callback` support both full and statistics policies.
	Source-ordered model fingerprints fail closed before RNG construction,
	callbacks or sampling, binding chemistry, laws, actual compiled arrays/adapters,
	nested local source order and assembly; nonsemantic diagnostics/caches are
	excluded. General macros bind the temporary-cap namespace and actual local
	scaffold/source/replacement state; only original top origins in retained public
	data are rebased. This is **not graph-isomorphism canonicalization**: changed
	operational order or fresh-recompile floating summation/parameter last bits
	can require rejection; fail-closed behavior is intentional.
	Source-free JSON/pickle is supported subject to that check. Legacy non-NB
	checkpoint compatibility is unchanged; ordinary noncheckpoint sampling never
	fingerprints. The **historical** 2226-pass/3-skipped full run, two subsequent
	3000-molecule population tests and [October 29 runtime receipts](benchmarks/NB_EXTENSIONS_2026-10-29.md)
	cover the earlier bounded pendant/B3 source, **not the generalized macro source**.
	**Verified validation evidence:** the [macro receipt](benchmarks/NB_MACROS_2026-10-29.md)
	records 300/300 valid connected RDKit-parsed SMILES from the three exact,
	unchanged public blocks with unpatched counts, and 360/360 fixed-count
	molecules passing independent chemistry/owner/metadata checks in the post-test
	[final runtime capture](benchmarks/NB_MACROS_FINAL_2026-10-29.json).
	The [permanent validation record](benchmarks/NB_MACROS_VALIDATION_2026-10-29.json)
	confirms **2747 passed, 3 skipped, 62 warnings in 1123.59 s**, all 2750 collected
	cases with zero failures/errors and unchanged timed package identity. Final
	documented receipt reconciliation is complete in the
	[expanded acceptance snapshot](docs/negative-binomial-implementation-status.md#current-expanded-macro-snapshot--validation-evidence).
	All 30 fresh legacy parity pairs pass; small/large fail the proposed 1%
	pipeline gate, nested passes only for its fixture. No full enabled-law or
	release acceptance; noise does not waive failed gates.
	Functionality-one repeats, external starters, inter-unit cycles/fusion,
	association, isotope masses and stereo-coupled junctions remain outside the
	supported NB chemistry; inter-unit junctions require covalent single bonds.
	Internal monomer rings are not blanket excluded. See
	[current scope and real macro examples](docs/negative-binomial-implementation-status.md).
	This is not full-plan completion or release/performance acceptance.
- Optional `notebook` extra for guide plotting/display dependencies. Repository-local guide helpers use public `sequence_unit_ids` for unit identities; DOT rendering still requires the Graphviz executable separately.
- Experimental serial convergence `retain_bond_sequences=True`, requiring `metadata=True`, with compact instance topology, branches/paths renderers, aligned retained indices/weights, and all/cover/reservoir/topology-only selection. Mandatory retention budgets were removed; local occurrence references preserve stable type labels and branching. Companion APIs/CLIs provide chain-index joins and independent topology compression. See [topology contracts](docs/topology.md).
- Independent experimental `retain_motif_membership=True` in serial fixed-size/convergence runs: retained-chain membership and complete-chain masses plus exact all-accepted path-motif occurrence/presence totals, also in fixed-size JSON-only exports. These are not chemical motifs or motif masses. Parallel/checkpoint modes remain unsupported; see [requirements](docs/topology.md#independent-structural-motif-analytics).
- **Topology limitations remain:** no fixed-size topology export, exact all-accepted topology counting (`count_bond_sequences=True`), parallel execution, checkpoint/resume, or chemical/stereo-valid motif rendering. Unsupported enabled modes raise, not silently fall back. Coverage weights are not exact topology counts.
- Automatic repeat-unit initiation when no initiator is declared anywhere, with flow-aware source selection, connector/nesting-weighted probabilities, and one `RepeatUnitInitiation` warning at creator construction. Zero-weight candidates still fail. **`sample_mol_graph` and `NoValidGenerationSource` still accept `use_repeat_units_as_source`; explicit repeat mode remains separate and no positional arguments shifted.** See [source selection](docs/migration.md#automatic-initiation-and-explicit-source-modes).
- Positional terminal connector-list pairing with equal-length/single-terminal checks and `MismatchedBondConnectorLists`; explicit legacy placeholder migration; `UnitLabels.unit_nodes`; static unit subgraphs and aligned bond node IDs; output-format-aware, detached, normalized, hash-seed-independent JSON. See [migration details](docs/migration.md).
- Termination diagnostics: `ShadowedTerminationDeclaration`, `InheritedTermination`, `ForeignControlledTermination`, and `MissingTermination`; canonical local capping stays silent.
- Contribution/citation guidance, issue forms, PR template, and future-`v*` release automation to build/verify/attach wheel and sdist and generate notes. Development documentation now separates the short README, reference/schema pages, and migration guide.

#### Benchmark evidence, not release acceptance

Paired topology toggles and expanded graph/SMILES/JSON workloads are documented
in [benchmark methods](benchmarks/README.md#bond-sequence-current-tree-toggle),
the [October 17 report](benchmarks/BOND_SEQUENCE_TOGGLE_2026-10-17.md), and the
[October 19 report](benchmarks/BOND_SEQUENCE_PRODUCTION_2026-10-19.md).
The latter preserves the stats-only parity false positives and corrected
rechecks: large-linear stats overhead **+7.98% fails the 5% diagnostic**.
The original pre-feature gates and historical-disabled regression remain
**unverified** without an auditable baseline. Current-tree toggles are not
universal runtime guarantees; frozen reports retain their original scope/settings.

**Historical B1/B2 snapshot (2026-10-29, before B3/C3/checkpoints and the cap
fix):** the recorded production suite passed **1948 tests, 3 skipped, 38 warnings
in 609.66 s**. A subsequently added, unpatched 3000-chain variable-functionality
($f\in\{2,3,4\}$) H/F-cap population test passed separately in **8.37 s**, using independent
fourth-order MGF/count six-standard-error bounds and actual RDKit masses.
It is **not included** in the 1948-pass full-suite total; at that snapshot,
production code had not changed since that full run. Subsequent feature work
has changed it; these are not current full-suite results. See the
[validation record](docs/negative-binomial-implementation-status.md#acceptance-status).

The [October 29 branching diagnostics](benchmarks/README.md#branching-b1b2-october-29)
measure fixed-count native assembly with only count/mass draws patched, not
full enabled-feature overhead. The fresh archived-pre-feature legacy rerun has
exact graph/count/vector-width/export parity, but small/nested end-to-end
changes fail the proposed 1% gate on a shared host. Older October 28 receipts
predate both naming and branching; they remain historical evidence, not current
performance acceptance. These B1/B2 receipts also predate B3, C3, recursive
pendants, NB checkpoints and the integer-origin cap fix. The separate
[October 29 NB_EXTENSIONS receipts](benchmarks/NB_EXTENSIONS_2026-10-29.md)
exist for that **earlier bounded pendant/B3 source**, including its failed
legacy performance gates. They do **not** time the new generalized macro,
heterogeneous-repeat or B3-with-rewards source. The new
[macro runtime/public-example receipt](benchmarks/NB_MACROS_2026-10-29.md) does:
its [final legacy pairs](benchmarks/NB_MACROS_LEGACY_2026-10-29.json) all pass
parity, but median paired pipeline changes **+1.1619496% / +1.2824360% /
−0.1078471%** for small/large/nested fail the proposed 1% gate for small and
large; nested passes for this fixture only. Fixed-count diagnostics do not
establish a full enabled-law budget. The first expanded full run had **2745
passed, 2 failed, 3 skipped, 62 warnings in 1138.37 s**; targeted repairs passed
**5 tests in 3.68 s**, without relaxing production tolerances. The final full
rerun verified **2747 passed, 3 skipped, 62 warnings in 1123.59 s**: all 2750
collected cases, zero failures/errors, including 519 cases across the six new
macro/checkpoint/solver/nesting/boundary/reward files. The
[permanent validation record](benchmarks/NB_MACROS_VALIDATION_2026-10-29.json)
binds that result to the unchanged timed package. The post-test
[final runtime raw data](benchmarks/NB_MACROS_FINAL_2026-10-29.json) is authoritative;
the corrected descriptive formula label and final tables are in the macro receipt.
Saved-source integrity and final documented receipt reconciliation are complete;
frozen source files lacking terminal newlines were reported, not normalized.
The earlier 145-test and 438-test selections remain historical. No sampling
timing table is copied here; historical audits and plans retain their scope.

### Changed

- **Convergence representative cover defaults to typed-medoid selection.** With `representative_distance`, keyword-only `representative_selection="typed-medoid"` also compares log counts per building-block type, assigns each accepted chain to the nearest cluster whose members all lie within the threshold (complete linkage), and retains each cluster's medoid. Medoids are converted in a seeded replay of their batches, so SMILES/graph work is spent only on representatives; unseeded runs generate a seed, reported with the selection in `convergence_settings`. Retained chains and `representative_counts` can differ from earlier runs; pass `representative_selection="first-match"` for the historical first-fit cover. Feature state for every accepted chain is kept in memory and in checkpoints, so assignment cost grows with sample count. Older cover checkpoints resume only with `"first-match"`.
- The preferred recipe-calibrated distribution spelling is `mwd(Mw,Mn)`;
	`shifted_negative_binomial(Mw,Mn)` remains an accepted alias without warnings.
	Rendered model/distribution strings and metadata now use `mwd(...)`, also when
	reading the older spelling or numeric vectors. Argument order (`Mw`, then
	`Mn`), the `ShiftedNegativeBinomial` Python class and numeric graph
	serialization layouts/schema identifiers are unchanged. The naming-only
	change did not alter calibration or sampling; the separate B1/B2 extension
	above adds an opt-in grouped frontier selector and sparse per-step journals.
	Branch selection preserves the weighted-port probability law but consumes RNG
	differently from the legacy live-weight list. The recorded full suite covers
	the earlier B1/B2 linear/legacy snapshot, not seeded nested RNG-order parity
	for the new independent-pendant implementation.
- Readability cleanup extracts private retry/warning, accepted-record assembly, convergence payload/checkpoint packaging, metadata-equality, JSON-projection, and SMILES recovery helpers, with immutable internal conversion settings. Export/checkpoint/assembly regressions have focused modules; benchmark RSS measurement is shared. Sampling parameters, RNG/retry policies, ensemble JSON layouts, and checkpoint class locations are preserved. See the [cleanup audit](docs/cleanup-review.md) for the remaining orchestration boundary.
- Runtime review adds conservative, order-preserving unit-prototype copying with deep-copy fallback for extension metadata; paired local measurements and scope are in the [runtime report](benchmarks/GRAPH_COPY_2026-10-26.md). Grammar resource loading supports Python 3.10's single-child Traversable interface, and benchmark peak-RSS measurement works without Unix `resource` on Windows. The Python minimum and core dependencies are unchanged.
- Initiation warnings now describe automatic fallback; objects without an initiator get only `NoExplicitInitiation`. Nested completion and remaining entry sites compete in one weighted draw. Nearest termination declarations win at graph construction, unreachable cap edges are removed, and the descriptor-owning object's target includes cap mass. Nested initiators inherit enclosing terminators. See [growth/termination semantics](docs/migration.md#connector-lists-nested-growth-and-termination).
- Private graph copies normalize placeholder flags and remove stale derived labels; extra graph information drops `0: "None"`. Structural ensemble equality covers graphs, supported NumPy/container types, and safe unequal outcomes for cyclic/ambiguous metadata; see [precise output contracts](docs/migration.md#ensemble-output-format-v2).
- PR CI uses Linux Python 3.10/3.14 (3.14 replaces 3.13; RDKit ≥ 2026.3 provides wheels). The full Linux/Windows/macOS matrix runs on integration pushes/monthly schedules and manual dispatch. CI, Trunk, and release-build workflows include `next`, the release-candidate line. Official Actions majors/permissions were updated; packaging/install workflows fetch full history/tags, and simplified `setuptools-scm` configuration preserves `g2rins.__version__`. See [contribution workflow](CONTRIBUTING.md).

### Removed

- `create_ensemble` output format `mol`. Use `mol_graph` plus `g2rins.mol_graph_to_rdkit_mol`, or parse SMILES. Sequence fragment conversion needs `kekulize=False`; see [conversion guidance](docs/migration.md#chain-formats-and-json-normalization). Source-mode arguments were **not** removed.

### Fixed

- Default grammar loading supports non-filesystem package resources. Guide setup again resets the drawing RNG on reruns; example helpers reject nonpositive chunk requests and handle empty plotting/graft/nitrogen data safely.
- Connector `generable` attributes now return booleans, consistently with atoms and the base-class contract. Access `connector.generable` as a property, not as a method.
- Ordinary terminal H caps normalize to `hydrogen_termination="implicit/v1"` for topology/path/branch and motif output without changing sampling, SMILES, masses, legacy sequences, or raw unit/contact counts. Isotopic/charged H, H initiators/repeats, isolated H/H-H, and other explicit exceptions remain. Historical records are not rewritten and offline renderers operate as-is; see [hydrogen policy](docs/topology.md#hydrogen-termination-policy).
- Fixed-size motif analytics now count before conversion, preserving membership, totals, mass alignment, empty/single-unit cases, and JSON-only output. Disabled feature work/buffers remain off; see [consumer migration](docs/migration.md#topology-and-motif-consumers).
- Nested entry lists wire every entry; repeat-source nested growth starts immediately with its own instance/draw; nested repeat instances grow after transitions; custody transfer preserves termination modes/end groups. See [initiation](docs/migration.md#automatic-initiation-and-explicit-source-modes) and [nested growth](docs/migration.md#connector-lists-nested-growth-and-termination).
- Split-site unit/sequence fragments avoid duplicate/inactive stars, preserve active junction order, validate pSMILES via `InvalidUnitPSmiles`, and use neutral non-aromatic connection stubs. Completed chains/template bonds are unchanged; isolated fragment masses need not sum to chain mass. See [fragment contracts](docs/migration.md#unit-psmiles-and-sequence-fragments).
- Early atomic-number/placeholder and multi-neighbor descriptor diagnostics; safe NumPy JSON normalization, collision/non-finite rejection, detached payloads; verified optional `unit_node_ids` provenance; aromatic Se/As mapping; wildcard serialization; pickle/deepcopy context for `ParsingError`/`TooManyTokens`; `MissingAtomSymbol` at construction. See [migration details and remaining sampling limitations](docs/migration.md).
- CI installs `[test]` so pytest is available (#1); removed a machine-local Trunk plugin artifact from version control.

## [1.1.0] - 2026-10-05

### Breaking changes

**Generative-graph JSON format v2 requires `transition_role` on every edge.** Every edge carries the integer `transition_role` (the `TransitionRole` encoding: 0 not a transition, 1 stochastic, 2 forced entry, 3 forced exit, 4 global). Graph export and ensemble construction raise `IncompatibleGenerativeGraphSchema` when an edge lacks the field or carries an invalid value; ensemble construction also refuses a value that contradicts the edge's transition weight or stochastic id. This applies to every generative graph saved before the field existed, with or without zero-number nodes: graphs exported by v1.0.0, and version-2 files written by pre-release builds (`format.version` does not tell them apart). `mark_legacy_connector_placeholders` does not add the field, and no migration helper exists, because whether a transition leaving a nested stochastic object is a forced exit (3) or a stochastic one (1) cannot be recovered from the graph. Rebuild from the G2RINS string that every export stores in the graph attribute `g2rins_string`: `G2rins.make(graph.graph["g2rins_string"]).get_graph_creator().get_generative_graph()`. A graph producer, such as a generative model, must emit the field on every edge.

**Ensemble output format v2.** `EnsembleData.units` records are `{"psmiles", "g2rins", "subgraph", "count"}` (`frequency` renamed to `count`) and `EnsembleData.bonds` records are `{"labels", "nodes", "count"}` (`between` renamed to `labels`); the `ensemble` section of JSON files uses the same keys and shares `format.version` 2 with the generative-graph JSON format above. `subgraph` holds a networkx graph, so a unit record is no longer JSON-serializable as is (use `json_file`, or `nx.node_link_data(record["subgraph"], edges="edges")` before `json.dump`), and every template node and edge attribute must be deep-copyable when ensemble information is requested (checked before sampling starts). The `mol` output format of `create_ensemble` is removed. JSON files written with the default `output_format="mol_graph"` now store node-link chain graphs instead of SMILES strings; pass `output_format="smiles"` to keep the compact chains of version 1. `EnsembleData` equality is structural.

### Added

- `mark_legacy_connector_placeholders(graph)` provides explicit migration for legacy datasets with known placeholder semantics; see [Breaking changes](#breaking-changes) for its assumptions and limitations. It marks unmarked zero-number nodes whose static degree is not one (a terminal `[<]*`, a backbone `C*C`) as user wildcards. Migration and ensemble validation count incoming and outgoing static neighbors, including when a reverse non-static edge exists. Export and generation require explicit identity on zero-number nodes.
- `UnitLabels.unit_nodes` exposes the per-unit node partition behind `unit_id` and `bond_id`, so consumers no longer rebuild it by scanning every node.
- `TransitionRole`, the integer encoding of the `transition_role` edge field (0 not a transition, 1 stochastic, 2 forced entry, 3 forced exit, 4 global), exported from `g2rins`.
- `CONTRIBUTING.md`, `CITATION.cff`, this changelog, issue forms, and a pull request template.
- GitHub Release automation for future `v*` tags: build, verify, attach wheel/sdist, and generate release notes.
- Unit records in the ensemble output carry the unit's static subgraph of the generative graph (`subgraph`: original node ids, static edges only, nodes in derivation order and edges in template order, `unit_id` stamped on the copy's nodes, no graph-level attributes; node-link encoded in JSON files).
- Bond records carry the generative-graph node ids of the two connection atoms (`nodes`, positionally aligned with `labels`; labels survive a fresh parse, node ids are only valid for the graph they came from).
- Ensemble JSON files follow the requested `output_format` for their stored chains — SMILES strings or node-link graph dicts — and record the choice in `format.chain_format`; chain nodes carry the atom attributes and their template provenance (`origin_idx`, as the template's own node key), chain bonds the bond type and aromaticity, and no sampler bookkeeping. Sequences are written as SMILES regardless. The whole `ensemble` section is normalized like the graph section (NumPy values become JSON values, non-finite values raise `ValueError` before the file is opened), and the file bytes do not depend on the interpreter's hash seed.

### Changed

- User-written wildcard atoms (`*` and `[*]`) remain supported for parsing and generative-graph export, but now raise `UnsupportedWildcardGeneration` when an ensemble creator is built. They are no longer silently removed from generated chains or reported as internal rendering failures. Diagnostics include the node ID, derived unit ID, and verified source unit text when available, and survive pickling and deep copying; the node diagnostic remains available if unit-label derivation fails. Use explicit atoms and end groups, such as `[<][H]` for a hydrogen terminator.
- The extra graph information returned by `get_generative_graph(return_extra_graph_info=True)` no longer includes the unused `0: "None"` entry. Zero denotes a wildcard or a flagged connector placeholder; negative entries still label non-atom graph objects.
- Pull requests now run a faster Linux-only Python 3.10/3.14 test matrix, while the full Linux/Windows/macOS compatibility matrix runs after merges to `main` and on the monthly schedule. Python 3.14 replaces 3.13 as the highest version tested in CI (RDKit ≥ 2026.3 publishes Python 3.14 wheels).
- The CI, trunk and release-build workflows also run for pushes and pull requests to the `next` branch, the release-candidate line that collects reviewed changes ahead of the next release.
- The full Linux/Windows/macOS compatibility matrix can be run on demand, through a manual workflow dispatch, on any branch that carries the trigger, so a release candidate is checked on all three platforms before it lands.
- Updated official GitHub Actions to current stable majors and tightened workflow permissions.
- Packaging and installation workflows fetch full Git history and tags so `setuptools-scm` can derive versions reliably.
- Simplified the `setuptools-scm` configuration in `pyproject.toml` while preserving `g2rins.__version__`.
- When a nested stochastic object finishes, its continuation competes in one weighted draw with all of the owning level's growth options — remaining entry sites and other frontier bonds alike — instead of firing unconditionally. A continuation the owner never draws before reaching its target is capped by the owner's declared end groups, or retired unfired when its channel declares none; architectures whose owning level has several simultaneous growth options therefore sample different sequences than before. At each step of the owning level the site to grow is drawn among all of its open sites in proportion to their bond-descriptor weights, normalized over the sites open at that moment; a promoted continuation enters that draw with the weight of the site it sits on, and molar amounts act only on the choice of the incoming unit. An owner with a single growth option still draws it deterministically.
- A stochastic object decides its termination only while none of its nested instances is still growing, so the mass its units deliver through forced exits (literal tails, per-unit ports, joined sibling objects) is realized before the decision instead of estimated: the decision compares the state before the last unit with the realized state after it, and the realized mass stays on target. The deciding step is the whole unit including what it commits to, so the molecular-weight lattice of such chains is correspondingly coarser, and with `termination_flag` 0 or 1 such a chain overshoots or undershoots its target by up to one whole unit, forced tails and joined blocks included.
- Plain SMILES written directly after a nested stochastic object inside a unit (an exit through the object's terminal bond connector with no bond connector of any enclosing object on the path), and a second nested object joined directly to the first, are delivered on every realized instance of the object: such a forced exit (`transition_role` 3) fires when the object's instance finalizes, before the owner's end groups or continuation are decided, whether or not the owner has parked. Previously the exit competed with the owner's growth options and an owner that parked first retired it (a two-block series never grew its second block at all). An object whose repeat unit leaves several exit-side sites open delivers one copy of the exit per open site, and an end group declared for the exit descriptor never fires, because the exit is owed on every open exit-side site. Plain SMILES after an object whose repeat unit ends with a nested object leaves both objects at once: that exit is owed by the outer object and fires once per realized instance of it, when it finalizes, instead of competing at the enclosing level.
- The ensemble output format — the `ensemble` section of JSON files and `EnsembleData` — is version 2, sharing the `format.version` field with the generative-graph JSON format v2 above: the unit record key `frequency` is renamed to `count`, the bond record key `between` is renamed to `labels`, and unit records list `psmiles`, `g2rins`, `subgraph`, `count` in that order.
- The ensemble creator's private copy of the generative graph carries `is_connector_placeholder` on every node, filling `False` where a legacy graph omits it on a real atom, and drops the derived `unit_id`/`bond_id` node attributes that a graph loaded back from a JSON export carries, so unit subgraphs always expose the flag and carry the current `unit_id` only.
- `EnsembleData` equality compares graph-valued members (unit subgraphs, and molecule-graph chains or sequences) by structure instead of object identity, so two ensembles with the same content compare equal. Structural equality is defined for `None`, booleans, integers, floats (NaN unequal unless the same object), strings and bytes; NumPy scalars and arrays of numeric, boolean, string, object and structured dtypes (structured data only against structured data of the same dtype) and masked arrays (by mask and unmasked values); dicts; lists, tuples and deques (element-wise); and networkx graphs. A collection never equals a scalar, and metadata that refers back to itself compares unequal. Any other object compares best effort, by identity or its own `==`, and a comparison that raises or is ambiguous means unequal.

### Fixed

- Split atoms with several connection sites now render one dummy per active site in ensemble unit pSMILES and sequence fragments, eliminating duplicate dummy atoms. Split placeholders become mapped pSMILES stars; recorded sequence stubs attach directly to the real atom and preserve the realized junction bond order. Active split sites without a recorded stub retain their unmapped `*`, including in carbanion fragments. Partnerless split sites, identified as internal placeholders without a template bond ID, are omitted from both representations so they do not consume implicit-hydrogen valence. The generative graph, JSON graph export, and DOT view retain these inactive sites without bond IDs. Completed chains and template bond records are unchanged. Sequence fragments are still hydrogen-capped in isolation, so their masses need not sum to the chain mass.
- Unit pSMILES is validated against template map numbers, connection-star degrees, and real-atom counts before export. Inconsistent output raises `InvalidUnitPSmiles` with normalized diagnostics that survive pickling and deep copying.
- Sequence connection stubs and their attachment bonds are non-aromatic, and stubs are neutral even when their far-side atom is charged. This prevents aromatic inter-unit bonds from producing non-ring aromatic dummy atoms that fail fragment sanitization with `AtomKekulizeException`. Stubs carry `is_connector_placeholder=False` and retain origin and connection provenance without copying sampling bookkeeping.
- Descriptors with multiple atom neighbors now raise the user-facing `UnsupportedBondDescriptor` when descriptors are removed for generation, JSON export, or the default DOT rendering. This includes descriptors embedded between atoms and placements where ring closures or branches attach additional atom neighbors; these previously produced incorrect graphs. The raw parsed graph with `include_bond_connectors=True` remains available for inspection.
- Ensemble creators validate atomic numbers and placeholder structure at construction: atomic numbers must be non-negative integers, excluding booleans, and each connector placeholder must have exactly one static neighbor that is a real atom. Schema errors distinguish missing attributes from invalid values and identify the affected node. NumPy integer atomic numbers and boolean placeholder flags are normalized in the creator's own graph copy without changing the caller's input. This sampling support is limited to those fields: NumPy charge and aromatic values still fail during sampling, as in v1.0.0.
- JSON export normalizes supported NumPy integer, real floating-point, boolean, and string scalars throughout the payload, including nested arrays in node, edge, and graph metadata. This includes charge and aromatic values that are not normalized for sampling. Export validates placeholder identity without imposing generation's atomic-number restrictions; raw descriptor graphs retain negative atomic numbers and export unavailable descriptor charges as `null`. Unsupported types, other non-finite values, and dictionary keys that would collide in JSON raise errors identifying their location. All exported containers are detached from the input, so editing a payload no longer changes its source graph.
- Parsed graphs preserve optional unit membership in the graph-level `unit_node_ids` mapping. Wildcard diagnostics and ensemble metadata use it to verify source unit text after units are removed or labels are reassigned, including when JSON nodes are reordered. Unit text is omitted when membership differs or a saved record is missing or malformed. Legacy graphs without the mapping retain their `unit_g2rins` texts when every saved unit ID is still derived; a present but empty or malformed map does not activate this fallback. Generation remains supported without parser provenance.
- Aromatic selenium and arsenic symbols now map to atomic numbers 34 and 33 instead of negative graph-object IDs, through the aromatic aliases of `atom_name_num`.
- `ParsingError` and `TooManyTokens` preserve their context when pickled or deep-copied. Atoms without a symbol are rejected during construction with `MissingAtomSymbol`, a `ParsingError` subclass.
- Bare wildcard atoms (`*`) retain their symbol when a parsed G2RINS string is serialized or exported, instead of incorrectly becoming `None`.
- CI explicitly installs the `[test]` extra so pytest is available in test jobs (#1).
- Removed a machine-local `.trunk/plugins/trunk` artifact from version control.
- Nested stochastic objects used as repeat units could not grow their own instances after a transition fired; chains fell short of the outer target and were discarded.
- Open sites handed to another level's custody lost their termination modes, silently dropping declared end groups from finished molecules.
- The transition sweep no longer transfers mode-less copies of bonds it does not convert; such copies could mask a bucket's real growth bonds and end the chain before its terminators fired.
- Open sites converted after a root-level continuation could be filed under the already-terminated source instance, silently dropping the arms and end groups they carried. When no live instance of the fired level exists at all, the sampler now raises instead of filing them under another level's bucket.
- Average termination-mass estimates now price end groups held in terminated descendants' custody, matching what termination actually attaches; heavy declared end groups no longer systematically overshoot the target mass.
- A nested stochastic object whose repeat unit is itself a nested object is built wherever its enclosing unit enters it directly or a sibling object is joined to it. The direct entry lands two levels down and was never fired, so the object was silently missing; the join was read as the first object's own propagation, so every growth step of that object could jump into the inner object instead.
- Molar amounts and bond-connector weights decide the unit an object adds at every nesting level. When the object is entered, joined or grows and one of its repeat units is itself a nested object, the object's repeat units compete by weight times molar amount at that object's level first, and the chosen nested object's units then compete the same way inside it, down to the unit that is added. A forced entry or join used to weigh every candidate by the molar amount inside its own object only, so a nested repeat unit declared with molar amount 0 still started objects, and growth into a nested repeat unit ignored the molar amounts inside it.

## [1.0.0] - 2026-08-08

Initial public release.

[Unreleased]: https://github.com/depablolab/g2rins/compare/v1.1.0...HEAD
[1.1.0]: https://github.com/depablolab/g2rins/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/depablolab/g2rins/tree/v1.0.0
