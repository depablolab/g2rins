# (C) 2025 Gervasio Zaldivar, Yuan Tian
# SPDX-License-Identifier: GPL-3.0-only

"""Regression tests for the stochastic-generation fixes (commit 7295cec).

Every string here reproduced a concrete sampler bug before that commit. Each
case asserts the failure mode stays gone: generation completes, no phantom
(atomic_num 0) nodes leak into the returned graph, the molecule sanitizes in
RDKit (over-bonded atoms raise AtomValenceException there), and the total
molecular weight stays inside a generous band around the target — catching
both runaway/over-counted growth and collapsed/truncated chains.
"""

import re
import warnings

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import Descriptors

import g2rins
import g2rins.util
from g2rins.exception import (
    AllZeroSamplingWeights,
    CountLawBelowEndGroups,
    CountLawFitNotConverged,
    DiscardedSamplingPaths,
    PossibleNonRepresentativePolymerChain,
)

SEEDS = (0, 1, 2)


def _reset_rngs(seed):
    """Reset the two RNG streams the sampler consumes: numpy's legacy global
    (truncated/nested draws) and the library global Generator (top-level
    draws; plain get_global_rng(seed) does not reset an existing generator)."""
    np.random.seed(seed)
    g2rins.util._GLOBAL_RNG = np.random.default_rng(seed)


# (id, G2RINS, target MW of the outermost stochastic object,
#  accepted MW band as (lower, upper) ratios of the target)
REGRESSION_CASES = [
    pytest.param(
        # Cross-bucket termination sweep + re-added consumed bonds merged a
        # second terminator onto capped junction atoms: every molecule failed
        # RDKit sanitization with AtomValenceException (trivalent O).
        "{[] [<]NN{[>] [<]CCO[>]; ; [<]F [<]}|poisson(100)|[>], [<1]{[>] [<]CCO[>]; ; [<]F [<]}|poisson(100)|[>]; C(O[>1])C(O[>1])CO[>1]; [<][H] []}|poisson(2000)|",
        2000.0,
        (0.4, 2.0),
        id="multiarm-nested-with-terminators",
    ),
    pytest.param(
        # Two different nested stochastic objects per monomer share one parent
        # instance; the termination cascade re-terminated it and crashed with
        # an uncaught RuntimeError in 39/50 seeds.
        "{[] [<]CC({[<] [<]NN[>];; [>]}|poisson(80)|[H])C({[<] [<]C(C)O[>];; [>]}|poisson(80)|[H])C[>]; [<][H]; [>][H] []}|poisson(400)|",
        400.0,
        (0.4, 2.0),
        id="two-nested-sos-per-monomer",
    ),
    pytest.param(
        # Same multi-arm topology without inner terminators; guards the
        # transition bucket rewrite (dropped arms / one-arm growth).
        "{[] [<]NN{[>] [<]CCO[>];; [<]}|poisson(100)|[>], [<1]{[>] [<]CCO[>];; [<]}|poisson(100)|[>]; C(O[>1])C(O[>1])CO[>1]; [<][H] []}|poisson(2000)|",
        2000.0,
        (0.4, 2.0),
        id="multiarm-nested-no-terminators",
    ),
    pytest.param(
        # Grandparent MW accounting: single-level parent_map entries starved
        # ancestor tallies, producing molecules at ~3x the outer target. The
        # outer poisson draws a small repeat-unit count, so single chains
        # scatter widely around 800.
        "{[] [<]CC({[<] [<]NN({[<] [<]C(C)O[>];; [>]}|poisson(80)|[H])[>];; [>]}|poisson(200)|[H])CC[>]; [<][H]; []}|poisson(800)|",
        800.0,
        (0.3, 2.0),
        id="three-level-nested-mw",
    ),
    pytest.param(
        # Plain linear chain: guards that the fixes leave simple generation
        # untouched.
        "C{[>][<]CC(C)[>];;[<]}|poisson(900)|[H]",
        900.0,
        (0.4, 2.0),
        id="linear-poisson",
    ),
    pytest.param(
        # [$]-connector repeat unit with genuine self-loop stochastic edges.
        "N#CC(C)(C){[$][$]CC(C(=O)OC)[$];;[$]}|poisson(1000)|[H]",
        1000.0,
        (0.4, 2.0),
        id="dollar-connector",
    ),
    pytest.param(
        # Real workload: PEG/PPO random copolymer. The log-normal tail is
        # fat, so the band is wider than for the poisson cases.
        "{[] [<|.8|]CCO[>|.8|], [<|.2|]CC(C)O[>|.2|]; [>][H] ; [<]Br []}|log_normal(1400, 1.15)|",
        1400.0,
        (0.3, 3.0),
        id="peg-ppo-lognormal",
    ),
    pytest.param(
        # Real workload: grafted gauss-in-gauss bottlebrush.
        "{[] [<1]CC(C(=O)O)[>1]; {[] [<0]C(C)(C(=O)OCCOC(=O)C(C)(C)[>1])C[>0]; [H][>0]; [<0]Br [<1]}|gauss(4000.0, 500.0)|[>1]; [<1]Br []}|gauss(8000.0, 1000.0)|",
        8000.0,
        (0.3, 2.5),
        id="grafted-gauss-in-gauss",
    ),
]


@pytest.mark.parametrize(("smi", "target_mw", "band"), REGRESSION_CASES)
def test_generation_regression(smi, target_mw, band):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ensemble_creator = g2rins.G2rins.make(smi).get_graph_creator().get_ensemble_creator()

    lower, upper = band
    for seed in SEEDS:
        _reset_rngs(seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mol_graph = ensemble_creator.sample_mol_graph()

        phantom_nodes = [n for n, data in mol_graph.nodes(data=True) if data.get("atomic_num") == 0]
        assert not phantom_nodes, f"seed {seed}: phantom placeholder atoms left in the sampled graph"

        mol = g2rins.mol_graph_to_rdkit_mol(mol_graph)
        Chem.SanitizeMol(mol)

        mol_weight = Descriptors.MolWt(mol)
        assert lower * target_mw <= mol_weight <= upper * target_mw, f"seed {seed}: MW {mol_weight:.0f} outside [{lower:g}, {upper:g}] x target {target_mw:g}"


# Monofunctional inner stochastic object (right terminal "[]"): the generating
# graph splits in two, chains seed inside the graft and dead-end below the
# outer target, so every sample is a truncated chain.
TRUNCATING_SMI = (
    "{[] [<|9.0|]CC(C)O[>|9.0|], [<|6.0|]CC(CC)O[>|6.0|]; {[] [<|7.0|]CCO[>|7.0|], [<|4.0|]CC(CC)O[>|4.0|]; CCCCO[>]; [<] []}|gauss(680.0, 215.0)|[>]; [<][H] []}|gauss(1649.0, 521.5)|"
)


def test_truncated_chain_contract():
    """Truncated chains must be finalized like completed ones: warned about,
    phantom-free, returned in the documented shape, and discarded explicitly
    by create_ensemble (which used to rely on an accidental unpack error and
    crashed on 6-atom truncated chains)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ensemble_creator = g2rins.G2rins.make(TRUNCATING_SMI).get_graph_creator().get_ensemble_creator()

    _reset_rngs(0)
    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always")
        result = ensemble_creator.sample_mol_graph(molecule_info=True)
    assert any(issubclass(w.category, PossibleNonRepresentativePolymerChain) for w in caught_warnings)
    assert isinstance(result, tuple) and len(result) == 6
    mol_graph = result[0]
    assert all(data.get("atomic_num") != 0 for _, data in mol_graph.nodes(data=True))
    Chem.SanitizeMol(g2rins.mol_graph_to_rdkit_mol(mol_graph))

    _reset_rngs(1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ensemble = ensemble_creator.create_ensemble(n_samples=1, output_format="mol_graph", max_number_of_discarded_chains=3)
    assert ensemble is None


def test_truncated_chain_keeps_its_declared_end_groups():
    """A chain that dead-ends below its target still receives the end groups
    its open sites declare: the cleanup terminates every live instance,
    deepest first, instead of only the parked ones. An instance decides its
    termination only while its subtree is quiet, so nothing is parked when a
    dead end strikes, and every truncated chain used to finalize bare. The
    second repeat unit here can only be capped (its descriptor has no
    propagation partner), so every chain truncates once it is drawn."""
    smi = "{[] [<]CC[>], [<]CC(C)[>2]|0.05|; C[>]; [<][H], [<2]Cl []}|poisson(2000)|"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ensemble_creator = g2rins.G2rins.make(smi).get_graph_creator().get_ensemble_creator()
    for seed in range(4):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            mol_graph = ensemble_creator.sample_mol_graph(rng=np.random.default_rng(seed))
        assert any(issubclass(w.category, PossibleNonRepresentativePolymerChain) for w in caught), f"seed {seed}: the chain did not truncate"
        chlorines = sum(1 for _node, data in mol_graph.nodes(data=True) if data.get("atomic_num") == 17)
        assert chlorines == 1, f"seed {seed}: truncated chain finalized with {chlorines} Cl cap(s)"


def test_unit_id_deterministic():
    """unit_id numbering must not depend on the (random UUID) node ids: parsing
    the same string repeatedly must label the same atoms with the same units
    (numbering used to swap R0/R1 between parses)."""
    smi = "{[]CC([>])(C[<])C(=O)OCC(O)CSc1c(F)cccc1F, CC([>])(C[<])C(=O)OCC(O)CSC(F)(F)F; [>][H]; [<][H] []}|gauss(1500, 50)|"
    signatures = []
    for _parse in range(4):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            generative_graph = g2rins.G2rins.make(smi).get_graph_creator().get_generative_graph(include_bond_connectors=False)
        unit_labels = g2rins.derive_unit_labels(generative_graph).unit_id
        per_unit = {}
        for node, data in generative_graph.nodes(data=True):
            per_unit.setdefault(unit_labels[node], []).append(data["atomic_num"])
        signatures.append(tuple(sorted((unit_id, tuple(sorted(nums))) for unit_id, nums in per_unit.items())))
    assert all(signature == signatures[0] for signature in signatures)


def test_undershoot_snapshot_contract():
    """termination_flag=1 chains are guaranteed undershoot exactly when no
    UndershootSnapshotMissed warning fires; for a plain linear chain the
    adaptive lookahead must never miss. The law is a mass law: an object
    that stops on a count takes no snapshot."""
    from g2rins.exception import UndershootSnapshotMissed

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ensemble_creator = g2rins.G2rins.make(_mass_law("C{[>][<]CC(C)[>];;[<]}|poisson(900)|[H]")).get_graph_creator().get_ensemble_creator()
    for seed in SEEDS:
        _reset_rngs(seed)
        with warnings.catch_warnings(record=True) as caught_warnings:
            warnings.simplefilter("always")
            ensemble_creator.sample_mol_graph(termination_flag=1)
        assert not any(issubclass(w.category, UndershootSnapshotMissed) for w in caught_warnings)


# ---------------------------------------------------------------------------
# Worked examples: architecture + molecular-weight-distribution checks.
#
# These parse a range of real polymer architectures (random copolymer, a
# three-level nested graft, a hyperbranched amine, a three-arm star) and assert
# that the sampled ensemble reproduces the distribution named in the string.
# They cover the nested-MW-accounting fix (the graft would otherwise sample far
# above target) and the SchulzZimm dispersity fix (a shape-parameter off-by-one
# that made every Schulz-Zimm polymer too narrow).
# ---------------------------------------------------------------------------

# Count laws (poisson, flory_schulz) draw repeat-unit counts; they are bound to
# this repeat-unit mass here so their draws read as masses.
COUNT_LAW_REPEAT_UNIT_MASS = 44.053

# (id, distribution string, target Mn, target dispersity, Mn rel-tol, D abs-tol)
DISTRIBUTION_MOMENT_CASES = [
    pytest.param("log_normal(1400.0, 1.15)", 1400.0, 1.15, 0.04, 0.04, id="log_normal"),
    pytest.param("schulz_zimm(1800.0, 1200.0)", 1200.0, 1.50, 0.05, 0.04, id="schulz_zimm-D1.5"),
    pytest.param("schulz_zimm(2400.0, 1200.0)", 1200.0, 2.00, 0.05, 0.05, id="schulz_zimm-D2.0"),
    pytest.param("poisson(2000.0)", 2000.0, 1.0 + COUNT_LAW_REPEAT_UNIT_MASS / 2000.0, 0.02, 0.005, id="poisson"),
    pytest.param("flory_schulz(0.05)", COUNT_LAW_REPEAT_UNIT_MASS / 0.05, 2.0 - 0.05, 0.03, 0.04, id="flory_schulz"),
]


@pytest.mark.parametrize(("dist_string", "target_mn", "target_d", "mn_rtol", "d_atol"), DISTRIBUTION_MOMENT_CASES)
def test_distribution_moments(dist_string, target_mn, target_d, mn_rtol, d_atol):
    """The raw draws of each distribution must reproduce the number-average and
    dispersity named in the string. This guards the distribution math directly
    (independent of any topology) — notably the Schulz-Zimm shape parameter,
    which if wrong keeps Mn correct but collapses the dispersity toward
    (z+2)/(z+1) instead of the requested (z+1)/z, and the count laws, whose
    counts must give poisson the dispersity 1 + M_unit (Mn - M_end)/Mn^2, here
    1 + M_unit/Mn because no end-group mass is bound, and flory_schulz the
    number-fraction dispersity 2 - a."""
    distribution = g2rins.StochasticDistribution.make(dist_string)
    if isinstance(distribution, g2rins.CountLaw):
        distribution.bind_repeat_unit_mass(COUNT_LAW_REPEAT_UNIT_MASS)
    samples = np.array([distribution.draw_mw(np.random.default_rng(i)) for i in range(20000)])
    mn = samples.mean()
    mw = (samples * samples).sum() / samples.sum()
    dispersity = mw / mn
    assert abs(mn - target_mn) / target_mn < mn_rtol, f"Mn {mn:.0f} vs target {target_mn:.0f}"
    assert abs(dispersity - target_d) < d_atol, f"D {dispersity:.3f} vs target {target_d:.2f}"


# (id, G2RINS, target Mn, Mn rel-tol, n_samples, min dispersity or None)
EXAMPLE_ENSEMBLE_CASES = [
    pytest.param(
        # Methanol-initiated PEG/PPO random copolymer.
        "{[] [<|0.8|]CCO[>|0.8|], [<|0.2|]CC(C)O[>|0.2|]; CO[>]; [<][H] []}|log_normal(1400.0, 1.15)|",
        1400.0,
        0.12,
        250,
        None,
        id="peg-ppo-copolymer",
    ),
    pytest.param(
        # Three-level nested graft (tBMA backbone / HEMA-PEG side chains),
        # Br-terminated. Before the nested-MW-accounting fix this sampled ~3x
        # the outer target; the whole molecule must land near 10000, not 30000.
        "{[] [<]CC([>])C(=O)OC(C)(C)C; {[] [<]CC([>])(C)C(=O)OCCO; {[] [<]CCO[>]; CO[>];  [<]}|poisson(3000.0)|CCOC(=O)C(C)(C)[>];  [<]}|poisson(6000.0)|[>]; [<]Br []}|poisson(10000.0)|",
        10000.0,
        0.10,
        25,
        None,
        id="nested-graft",
    ),
    pytest.param(
        # Hyperbranched poly(ethyleneimine): the AB2 monomer [<]CCN([>])[>]
        # branches at every nitrogen.
        "{[] [<]CCN([>])[>]; [<][H]; O[>], [<][H] []}|poisson(2000.0)|",
        2000.0,
        0.10,
        10,
        None,
        id="hyperbranched",
    ),
    pytest.param(
        # Glycerol-cored three-arm star PLGA (lactic/glycolic random copolymer).
        # The whole star shares one Schulz-Zimm budget, so its dispersity tracks
        # the distribution (~1.5); the min-D guard catches a Schulz-Zimm
        # regression (which would pull it toward 1.33).
        "{[] [<]C(C)C(=O)O[>], [<]CC(=O)O[>]; [>]OCC(O[>])CO[>]; [<][H] []}|schulz_zimm(1800.0, 1200.0)|",
        1200.0,
        0.12,
        400,
        1.40,
        id="star-plga",
    ),
]


@pytest.mark.parametrize(("smi", "target_mn", "mn_rtol", "n_samples", "min_dispersity"), EXAMPLE_ENSEMBLE_CASES)
def test_example_ensemble(smi, target_mn, mn_rtol, n_samples, min_dispersity):
    """Each architecture generates a full ensemble whose number-average lands
    near the string's target, and (where requested) whose dispersity clears a
    lower bound. Sampling is seeded for reproducibility."""
    _reset_rngs(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ensemble_creator = g2rins.G2rins.make(smi).get_graph_creator().get_ensemble_creator()
        molecules = ensemble_creator.create_ensemble(n_samples=n_samples, output_format="mol_graph")
    assert molecules is not None and len(molecules) == n_samples
    weights = np.array([Descriptors.MolWt(g2rins.mol_graph_to_rdkit_mol(m)) for m in molecules])
    mn = weights.mean()
    assert abs(mn - target_mn) / target_mn < mn_rtol, f"Mn {mn:.0f} vs target {target_mn:.0f}"
    if min_dispersity is not None:
        dispersity = (weights * weights).sum() / weights.sum() / mn
        assert dispersity > min_dispersity, f"D {dispersity:.3f} below {min_dispersity}"


def test_cascade_terminated_parent_gets_declared_cap():
    """A parent stochastic object that terminates through the cascade (the
    normal path for graft backbones, whose MW crossing is detected while a
    nested side chain is active) must still fire its declared terminator:
    every grafting-through bottlebrush chain carries exactly one backbone Br
    cap. Before the cascade fix this was 0 Br on every chain (the cascade was
    bookkeeping-only and the chain ended in an implicit H)."""
    smi = "{[] [<]CC([>])C(=O)O{[>] [<]CCO[>]; ; [<]C []}|poisson(400)|; COC(=O)C(C)[>]; [<]Br []}|poisson(9000)|"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ensemble_creator = g2rins.G2rins.make(smi).get_graph_creator().get_ensemble_creator()
    for seed in SEEDS:
        _reset_rngs(seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mol_graph = ensemble_creator.sample_mol_graph()
        mol = g2rins.mol_graph_to_rdkit_mol(mol_graph)
        Chem.SanitizeMol(mol)
        bromine_count = sum(1 for atom in mol.GetAtoms() if atom.GetSymbol() == "Br")
        assert bromine_count == 1, f"seed {seed}: expected 1 backbone Br cap, found {bromine_count}"


@pytest.mark.parametrize(
    ("smi", "label"),
    [
        ("{[] [<]CC([>])c1cc[nH]c1; [<][H]; [>][H] []}|poisson(1500)|", "pyrrole"),
        ("{[] [<]CC([>])Cc1c[nH]c2ccccc12; [<][H]; [>][H] []}|poisson(2000)|", "indole"),
        ("{[] [<]CC([>])c1c[nH]cn1; [<][H]; [>][H] []}|poisson(1500)|", "imidazole"),
    ],
)
def test_nh_heteroaromatic_kekulizes(smi, label):
    """Pyrrole-type aromatic nitrogen ([nH]) must keep its explicit hydrogen
    through graph construction so the ring kekulizes; without it the mol graph
    reads a pyridine-type N and the sampled molecule raises KekulizeException."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ensemble_creator = g2rins.G2rins.make(smi).get_graph_creator().get_ensemble_creator()
    for seed in SEEDS:
        _reset_rngs(seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mol_graph = ensemble_creator.sample_mol_graph()
        mol = g2rins.mol_graph_to_rdkit_mol(mol_graph)  # kekulizes internally
        Chem.SanitizeMol(mol)
        # every repeat unit contributes one aromatic N that carries its H
        nh_nitrogens = sum(1 for atom in mol.GetAtoms() if atom.GetSymbol() == "N" and atom.GetTotalNumHs() > 0)
        assert nh_nitrogens > 0, f"{label} seed {seed}: aromatic N-H hydrogen was lost"


@pytest.mark.parametrize(
    ("smi", "label"),
    [
        ("{[] [<][CH]([>])[>]; [<][H]; [>][H] []}|poisson(400)|", "CH-hyperbranch"),
        ("{[] [<][NH]([>])[>]; [<][H]; [>][H] []}|poisson(600)|", "NH-AB2"),
        ("{[] [<]C[NH2][>]; [<][H]; [>][H] []}|poisson(400)|", "NH2-backbone"),
    ],
)
def test_nonaromatic_bracket_h_infers_hydrogens(smi, label):
    """A NON-aromatic bracket atom that writes an H token (e.g. [CH], [NH],
    [NH2]) must keep valence-based implicit-H completion, because the written
    count is only valid for one coordination and the sampler realizes a
    different one at branch points, termini and unfired bond connectors.
    Forcing the written count made under-coordinated atoms silent radicals and
    over-coordinated atoms crash; only aromatic N-H is exempt (handled by
    test_nh_heteroaromatic_kekulizes)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ensemble_creator = g2rins.G2rins.make(smi).get_graph_creator().get_ensemble_creator()
    for seed in SEEDS:
        _reset_rngs(seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mol_graph = ensemble_creator.sample_mol_graph()
        mol = g2rins.mol_graph_to_rdkit_mol(mol_graph)  # must not raise AtomValenceException
        Chem.SanitizeMol(mol)
        assert Descriptors.NumRadicalElectrons(mol) == 0, f"{label} seed {seed}: forced H count left radicals"


def test_bare_bracket_atom_keeps_inferred_hydrogens():
    """A bracket atom that writes NO hydrogen token (e.g. the carbanion [C-])
    must keep RDKit's valence-based implicit-H completion, not be force-locked to
    zero H. This guards the scope of the num_explicit_h fix: only atoms that
    actually write an H token get SetNoImplicit; over-broadening it silently
    changed the formula/mass of such polymers."""
    smi = "{[] [$][C-][$]; [$][H]; [$][H] []}|poisson(400)|"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ensemble_creator = g2rins.G2rins.make(smi).get_graph_creator().get_ensemble_creator()
    _reset_rngs(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mol_graph = ensemble_creator.sample_mol_graph()
    mol = g2rins.mol_graph_to_rdkit_mol(mol_graph)
    Chem.SanitizeMol(mol)
    # the internal carbanion carbons have 2 backbone bonds; with charge -1 (valence
    # 3) each carries one inferred H, so the chain is not a bare-carbon skeleton.
    carbanions_with_h = sum(1 for atom in mol.GetAtoms() if atom.GetSymbol() == "C" and atom.GetFormalCharge() == -1 and atom.GetTotalNumHs() > 0)
    assert carbanions_with_h > 0, "bare bracket [C-] was force-locked to zero H"


def test_nh_polymer_tracked_mw_matches_rdkit():
    """The sampler's termination MW accounting must agree with the RDKit molecule
    for [nH] units: add_molw now reads num_explicit_h, so a pyrrole chain's
    tracked weight equals its RDKit MolWt instead of undercounting the N-H."""
    smi = "{[] [<]CC([>])c1cc[nH]c1; [<][H]; [>][H] []}|poisson(1500)|"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ensemble_creator = g2rins.G2rins.make(smi).get_graph_creator().get_ensemble_creator()
    _reset_rngs(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mol_graph, _units, _bonds, _seq, tracked, _dist = ensemble_creator.sample_mol_graph(molecule_info=True)
    rdkit_mw = Descriptors.MolWt(g2rins.mol_graph_to_rdkit_mol(mol_graph))
    tracked_mw = sum(sum(v) for v in tracked.values())
    assert abs(rdkit_mw - tracked_mw) < 1.0, f"tracked {tracked_mw:.1f} vs RDKit {rdkit_mw:.1f}"


def test_create_ensemble_aromatic_core_unit():
    """create_ensemble must not crash on a polymer whose repeat/core unit
    carries an aromatic heterocycle. A unit is a static-connected fragment, so
    a ring atom bearing an inter-unit bond has a dangling valence and cannot be
    kekulized in isolation; the fragment conversion must handle that (and must
    not run at all unless ensemble information is requested)."""
    # 4-arm star: pentaerythritol-tetratriazole core + four polystyrene arms.
    star = (
        "C(COC(=O)CCc1nnn(c1){[>] [<]C(c1ccccc1)C[>]; ; [<]C(=O)OCC []}|gauss(1400,240)|)"
        "(COC(=O)CCc1nnn(c1){[>] [<]C(c1ccccc1)C[>]; ; [<]C(=O)OCC []}|gauss(1400,240)|)"
        "(COC(=O)CCc1nnn(c1){[>] [<]C(c1ccccc1)C[>]; ; [<]C(=O)OCC []}|gauss(1400,240)|)"
        "(COC(=O)CCc1nnn(c1){[>] [<]C(c1ccccc1)C[>]; ; [<]C(=O)OCC []}|gauss(1400,240)|)"
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ensemble_creator = g2rins.G2rins.make(star).get_graph_creator().get_ensemble_creator()
        for output_format in ("mol_graph", "smiles"):
            for with_info in (False, True):
                _reset_rngs(0)
                result = ensemble_creator.create_ensemble(n_samples=2, output_format=output_format, ensemble_info=with_info)
                molecules = result.chains if with_info else result
                assert molecules is not None and len(molecules) == 2
                if with_info:
                    # units are returned and the aromatic triazole survives the
                    # kekulize-free fragment conversion.
                    assert len(result.units) > 0
        # The rdkit "mol" output format is gone; convert chains yourself via
        # g2rins.mol_graph_to_rdkit_mol or Chem.MolFromSmiles.
        with pytest.raises(ValueError, match="Unsupported format"):
            ensemble_creator.create_ensemble(n_samples=1, output_format="mol")


def test_star_initiator_has_three_arms():
    """The glycerol core of the star must expose three arm-attachment atoms in
    the generative graph — each of the three [>] oxygens propagates into the
    stochastic object (to either comonomer, since the arm is a random
    copolymer)."""
    smi = "{[] [<]C(C)C(=O)O[>], [<]CC(=O)O[>]; [>]OCC(O[>])CO[>]; [<][H] []}|schulz_zimm(1800.0, 1200.0)|"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        generative_graph = g2rins.G2rins.make(smi).get_graph_creator().get_generative_graph(include_bond_connectors=False)
    unit_labels = g2rins.derive_unit_labels(generative_graph).unit_id
    initiator_nodes = {n for n in generative_graph.nodes() if unit_labels[n].startswith("I")}
    arm_source_atoms = {u for u, _v, data in generative_graph.out_edges(initiator_nodes, data=True) if data.get("transition_weight", 0) > 0}
    assert len(arm_source_atoms) == 3, f"expected 3 arms, found {len(arm_source_atoms)}"


# ---------------------------------------------------------------------------
# Regression tests for the 2026-07 dev-clean code-review fixes.
# ---------------------------------------------------------------------------


def test_zero_molar_amount_raises_clear_error():
    """An all-zero sampling decision (every alternative declared '|0|') is
    fixed by the string, so it must raise AllZeroSamplingWeights. It used to
    surface as a NaN-probability ValueError from rng.choice, which
    create_ensemble masked as max_number_of_discarded_chains 'discarded
    chains' before returning None."""
    from g2rins.exception import AllZeroSamplingWeights

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ensemble_creator = g2rins.G2rins.make("C{[>][<]CC[>]|0|;;[<]}|poisson(900)|[H]").get_graph_creator().get_ensemble_creator()
    for call in (lambda: ensemble_creator.sample_mol_graph(), lambda: ensemble_creator.create_ensemble(n_samples=2, max_number_of_discarded_chains=4)):
        _reset_rngs(0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with pytest.raises(AllZeroSamplingWeights):
                call()


def test_conditional_zero_molar_path_is_a_counted_discard():
    """An optional nested path with no valid unit must reject only that chain.

    Returning the requested ensemble conditions it on avoiding the dead path,
    so the rejection must also be surfaced in a summary warning.
    """
    smi = "{[] [<]CC[>], " "[<|0.05|]CC({[<] [<]NN[>]|0|;; [>]}|poisson(80)|[H])" "[>|0.05|]; [<][H]; [>][H] []}|poisson(600)|"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ensemble_creator = g2rins.G2rins.make(smi).get_graph_creator().get_ensemble_creator()

    _reset_rngs(0)
    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always")
        molecules = ensemble_creator.create_ensemble(
            n_samples=1,
            output_format="mol_graph",
            max_number_of_discarded_chains=10,
        )

    assert molecules is not None and len(molecules) == 1
    summaries = [warning.message for warning in caught_warnings if isinstance(warning.message, DiscardedSamplingPaths)]
    assert summaries and summaries[0].discarded_count > 0
    assert any("DeadSamplingPath" in reason for reason, _count in summaries[0].reasons)


def test_undershoot_rollback_preserves_conditional_provenance(monkeypatch):
    """Adopting an undershoot checkpoint must not make provenance regress.

    The checkpoint is captured before the crossing growth step marks the path
    conditional.  Once that step is rejected, a later chain-local dead end
    must still be wrapped as DeadSamplingPath rather than aborting the whole
    ensemble as a fatal AllZeroSamplingWeights error.
    """
    from g2rins.ensemble_creator import _PartialAtomGraph
    from g2rins.exception import AllZeroSamplingWeights, DeadSamplingPath

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ensemble_creator = g2rins.G2rins.make("C{[>][<]CC[>];;[<]}|uniform(40,40)|[H]").get_graph_creator().get_ensemble_creator()

    source = next(node for node, data in ensemble_creator.generative_graph.nodes(data=True) if data["stochastic_id_tree"][0] == 0 and data["gen_weight"] > 0)
    original_terminate = _PartialAtomGraph.terminate_graph

    def inject_post_rollback_dead_end(self, sto_atom_id, rng):
        gen_id = self.stochastic_tracker._stochastic_atom_id_to_gen_id[sto_atom_id]
        if gen_id == 0:
            self.stochastic_tracker.normalized_probabilities(
                [0.0],
                "post-rollback termination",
            )
        return original_terminate(self, sto_atom_id, rng)

    monkeypatch.setattr(
        _PartialAtomGraph,
        "terminate_graph",
        inject_post_rollback_dead_end,
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(DeadSamplingPath) as caught:
            ensemble_creator.sample_mol_graph(
                source=source,
                use_repeat_units_as_source=True,
                rng=np.random.default_rng(0),
                termination_flag=1,
            )

    assert isinstance(caught.value.__cause__, AllZeroSamplingWeights)


def test_unavoidable_all_zero_route_fails_fast_through_tracker(monkeypatch):
    """A real unavoidable all-zero route must fail on its first attempt.

    This deliberately exercises tracker normalization.  The older stub test
    injected AllZeroSamplingWeights above the tracker and therefore could not
    detect its conversion into a retryable DeadSamplingPath.
    """
    from g2rins.exception import AllZeroSamplingWeights

    # Both genuine 50/50 initiators necessarily reach the sole repeat unit,
    # whose declared molar amount is zero.  The initial source branch therefore
    # cannot make the later structural error avoidable.
    smi = "{[] [<]CC[>]|0|; C[>], N[>]; [<][H] []}|poisson(100)|"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ensemble_creator = g2rins.G2rins.make(smi).get_graph_creator().get_ensemble_creator()

    original_sample = ensemble_creator.sample_mol_graph
    calls = 0

    def counted_sample(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original_sample(*args, **kwargs)

    monkeypatch.setattr(ensemble_creator, "sample_mol_graph", counted_sample)
    _reset_rngs(0)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(
            AllZeroSamplingWeights,
            match="transition target selection",
        ):
            ensemble_creator.create_ensemble(
                n_samples=1,
                max_number_of_discarded_chains=3,
            )

    assert calls == 1


def test_unavoidable_nested_all_zero_after_branch_fails_fast(monkeypatch):
    """Branches do not make a dead end retryable when every route is dead.

    Each positive outer repeat-unit choice below necessarily instantiates a
    nested stochastic object whose only entry has zero molar amount.  Retrying
    the outer choice can therefore never produce a molecule.
    """
    from g2rins.exception import AllZeroSamplingWeights

    smi = "{[] [<]CC({[<] [<]NN[>]|0|;; [>]}|poisson(80)|[H])[>], " "[<]OO({[<] [<]SS[>]|0|;; [>]}|poisson(80)|[H])[>]; " "[<][H]; [>][H] []}|poisson(600)|"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ensemble_creator = g2rins.G2rins.make(smi).get_graph_creator().get_ensemble_creator()

    original_sample = ensemble_creator.sample_mol_graph
    calls = 0

    def counted_sample(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original_sample(*args, **kwargs)

    monkeypatch.setattr(ensemble_creator, "sample_mol_graph", counted_sample)
    _reset_rngs(0)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(
            AllZeroSamplingWeights,
            match="nested special-target selection",
        ):
            ensemble_creator.create_ensemble(
                n_samples=1,
                max_number_of_discarded_chains=3,
            )

    assert calls == 1


def test_unavoidable_zero_terminator_after_growth_fails_fast(monkeypatch):
    """Ordinary growth cannot make a structurally zero terminator retryable."""
    from g2rins.exception import AllZeroSamplingWeights

    smi = "C{[>][<]CC[>];;[<][H]|0| []}|uniform(80,80)|"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ensemble_creator = g2rins.G2rins.make(smi).get_graph_creator().get_ensemble_creator()

    original_sample = ensemble_creator.sample_mol_graph
    calls = 0

    def counted_sample(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original_sample(*args, **kwargs)

    monkeypatch.setattr(ensemble_creator, "sample_mol_graph", counted_sample)
    _reset_rngs(0)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(
            AllZeroSamplingWeights,
            match="termination MW estimate",
        ):
            ensemble_creator.create_ensemble(
                n_samples=1,
                max_number_of_discarded_chains=3,
            )

    assert calls == 1


@pytest.mark.parametrize("distribution", ("poisson(1)", "uniform(0,0)"))
def test_zero_target_does_not_bypass_unavoidable_zero_terminator(
    distribution,
):
    """A real zero target still requires the architecture's declared caps."""
    from g2rins.exception import AllZeroSamplingWeights

    smi = "C{[>1][<1]CC[>2];;[<2][H]|0| []}|" f"{distribution}|"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ensemble_creator = g2rins.G2rins.make(smi).get_graph_creator().get_ensemble_creator()

    assert ensemble_creator._automatic_zero_support_is_unavoidable[False]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(AllZeroSamplingWeights, match="termination MW estimate"):
            ensemble_creator.sample_mol_graph(rng=np.random.default_rng(0))


def test_exact_zero_target_terminates_at_first_molecular_boundary(monkeypatch):
    """A genuine zero target is distinct from the negative no-target sentinel.

    This architecture has no structural dead end, so skipping its target check
    grows ``CC`` units forever. Forbid any sampling-loop growth so a sentinel
    regression fails immediately instead of hanging the test process.
    """
    from g2rins.ensemble_creator import _PartialAtomGraph

    smi = "{[] [<]CC[>]; [<][H]; [>][H] []}|uniform(0,0)|"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ensemble_creator = g2rins.G2rins.make(smi).get_graph_creator().get_ensemble_creator()

    def unexpected_growth(*_args, **_kwargs):
        raise AssertionError("an exact-zero target reached repeat-unit growth")

    monkeypatch.setattr(_PartialAtomGraph, "propagate_graph", unexpected_growth)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        molecule = ensemble_creator.sample_mol_graph(rng=np.random.default_rng(0))

    assert sorted(data.get("atomic_num") for _, data in molecule.nodes(data=True)) == [1, 1, 6, 6]
    assert molecule.number_of_edges() == 3


def test_unavoidable_zero_terminator_from_repeat_source_fails_fast():
    """A repeat unit used as the source exposes its caps before any growth."""
    from g2rins.exception import AllZeroSamplingWeights

    smi = "{[] [<]CC[>];;[<][H]|0| []}|uniform(80,80)|"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ensemble_creator = g2rins.G2rins.make(smi).get_graph_creator().get_ensemble_creator()

    assert ensemble_creator._automatic_zero_support_is_unavoidable[True]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(
            AllZeroSamplingWeights,
            match="termination MW estimate",
        ):
            ensemble_creator.sample_mol_graph(
                use_repeat_units_as_source=True,
                rng=np.random.default_rng(0),
            )


def test_unavoidable_empty_nested_mw_support_fails_fast(monkeypatch):
    """A nested MW support above every parent budget must not burn retries.

    The truncated draw upper bound never exceeds the parent distribution's
    support ceiling, so uniform(500,600) under uniform(100,200) is empty on
    every chain and the first attempt must fail fatally with the precise
    empty-support error preserved as the cause.
    """
    from g2rins.exception import (
        AllZeroSamplingWeights,
        EmptyTruncatedDistributionSupport,
    )

    smi = "{[] [<]CC({[<] [<]NN[>];; [>]}|uniform(500,600)|[H])CC[>]; " "[<][H]; [>][H] []}|uniform(100,200)|"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ensemble_creator = g2rins.G2rins.make(smi).get_graph_creator().get_ensemble_creator()

    assert ensemble_creator._statically_empty_nested_mw_sto_gen_ids == frozenset({1})
    assert ensemble_creator._automatic_zero_support_is_unavoidable[False]

    original_sample = ensemble_creator.sample_mol_graph
    calls = 0

    def counted_sample(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original_sample(*args, **kwargs)

    monkeypatch.setattr(ensemble_creator, "sample_mol_graph", counted_sample)
    _reset_rngs(0)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(AllZeroSamplingWeights) as caught:
            ensemble_creator.create_ensemble(
                n_samples=1,
                max_number_of_discarded_chains=5,
            )

    assert calls == 1
    assert isinstance(caught.value.__cause__, EmptyTruncatedDistributionSupport)


def test_overlapping_nested_mw_support_stays_retryable():
    """A budget-dependent empty support remains a chain-local rejection."""
    from g2rins.exception import EmptyTruncatedDistributionSupport

    smi = "{[] [<]CC({[<] [<]NN[>];; [>]}|uniform(150,600)|[H])CC[>]; " "[<][H]; [>][H] []}|uniform(100,200)|"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ensemble_creator = g2rins.G2rins.make(smi).get_graph_creator().get_ensemble_creator()

    assert not ensemble_creator._statically_empty_nested_mw_sto_gen_ids
    assert not ensemble_creator._automatic_zero_support_is_unavoidable[False]

    # Whether a chain dies depends on the drawn parent budget (about half of
    # all seeds), so demonstrate both outcomes across seeds instead of one.
    successes = 0
    rejections = 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for seed in range(64):
            if successes and rejections:
                break
            try:
                molecule = ensemble_creator.sample_mol_graph(rng=np.random.default_rng(seed))
            except EmptyTruncatedDistributionSupport:
                rejections += 1
            else:
                assert molecule.number_of_nodes() > 0
                successes += 1
    assert successes and rejections


def test_zero_molar_initiation_raises_domain_error():
    """Zero molar mass on every initiation route must not divide by zero.

    Building the atom graph used to raise a raw ZeroDivisionError from
    _create_init_weights; the routes are simply unreachable, and automatic
    sampling reports the missing source as a domain error.
    """
    from g2rins.exception import NoValidGenerationSource

    smi = "{[][<1]CC([>1])c1ccccc1, [<2]CC([>2])C(=O)OC; " "CC(C)[>1]|0|, CC(C)[>2]|0|; " "[<1][Br], [<2][Br][]}|schulz_zimm(700, 600)|"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ensemble_creator = g2rins.G2rins.make(smi).get_graph_creator().get_ensemble_creator()

    assert ensemble_creator._starting_node_idx == []
    with pytest.raises(NoValidGenerationSource):
        ensemble_creator.sample_mol_graph(rng=np.random.default_rng(0))


def test_zero_terminator_source_with_productive_alternative_is_retryable(
    monkeypatch,
):
    """A dead cap route remains local when another initiator can complete."""
    from g2rins.exception import AllZeroSamplingWeights, DeadSamplingPath

    smi = "{[] [<1]CC[>1], [<2]NN[>2]; C[>1], O[>2]; " "[<1][H]|0|, [<2][H] []}|uniform(80,80)|"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ensemble_creator = g2rins.G2rins.make(smi).get_graph_creator().get_ensemble_creator()

    graph = ensemble_creator.generative_graph
    unit_labels = g2rins.derive_unit_labels(graph).unit_id
    sources_by_unit = {unit_labels[source]: source for source in ensemble_creator._starting_node_idx}
    assert not ensemble_creator._automatic_zero_support_is_unavoidable[False]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        monkeypatch.setattr(
            ensemble_creator,
            "_get_random_start_node",
            lambda _rng, _repeat=False: sources_by_unit["I0"],
        )
        with pytest.raises(DeadSamplingPath) as caught:
            ensemble_creator.sample_mol_graph(rng=np.random.default_rng(0))

        monkeypatch.setattr(
            ensemble_creator,
            "_get_random_start_node",
            lambda _rng, _repeat=False: sources_by_unit["I1"],
        )
        molecule = ensemble_creator.sample_mol_graph(rng=np.random.default_rng(0))

    assert isinstance(caught.value.__cause__, AllZeroSamplingWeights)
    assert molecule.number_of_nodes() > 0


def test_zero_target_global_arm_does_not_skip_dead_sibling():
    """Finishing a zero-target arm cannot hide another declared dead arm."""
    smi = "C(O{[>1][<1]CC[>2];;[<2][H]|0| []}|uniform(80,80)|)" "(N{[>3][<3]NN[>4];;[<4][H] []}|uniform(0,0)|)"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ensemble_creator = g2rins.G2rins.make(smi).get_graph_creator().get_ensemble_creator()

    assert not ensemble_creator._automatic_zero_support_is_unavoidable[False]

    from g2rins.exception import AllZeroSamplingWeights, DeadSamplingPath

    # The arm order is stochastic, but both declared arms must be processed.
    # The unusable cap therefore rejects every order instead of returning a
    # molecule with that arm silently omitted.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for seed in range(64):
            with pytest.raises(DeadSamplingPath) as caught:
                ensemble_creator.sample_mol_graph(rng=np.random.default_rng(seed))
            assert isinstance(caught.value.__cause__, AllZeroSamplingWeights)


def test_zero_probability_productive_source_does_not_mask_fatal_routes(monkeypatch):
    """An unreachable source cannot make the reachable dead routes retryable."""
    from g2rins.exception import AllZeroSamplingWeights

    smi = "{[] [<1]CC[>1]|0|, [<2]NN[>2]; " "C[>1], N[>1], O[>2]|0|; " "[<1][H], [<2][H] []}|poisson(100)|"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ensemble_creator = g2rins.G2rins.make(smi).get_graph_creator().get_ensemble_creator()

    assert np.count_nonzero(ensemble_creator._starting_node_weight > 0) == 2
    assert np.count_nonzero(ensemble_creator._starting_node_weight == 0) == 1

    original_sample = ensemble_creator.sample_mol_graph
    calls = 0

    def counted_sample(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original_sample(*args, **kwargs)

    monkeypatch.setattr(ensemble_creator, "sample_mol_graph", counted_sample)
    _reset_rngs(0)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(AllZeroSamplingWeights):
            ensemble_creator.create_ensemble(
                n_samples=1,
                max_number_of_discarded_chains=3,
            )

    assert calls == 1


def test_dead_construction_proof_respects_consumed_and_dropped_half_bonds():
    """Only retained, unconsumed special half-bonds recurse into children."""
    import networkx as nx

    from g2rins.ensemble_creator import EnsembleCreator
    from g2rins.generative_graph import (
        _EDGE_STOCHASTIC_ID_NAME,
        _TRANSITION_NAME,
    )

    graph = nx.MultiDiGraph()
    graph.add_node(
        "outer_entry",
        stochastic_id_tree=[0],
        unit_molar_amounts=[1.0, 1.0, 1.0],
        gen_weight=1.0,
    )
    graph.add_node(
        "outer_other",
        stochastic_id_tree=[0],
        unit_molar_amounts=[1.0, 1.0, 1.0],
        gen_weight=1.0,
    )
    graph.add_node(
        "child_entry",
        stochastic_id_tree=[1, 0],
        unit_molar_amounts=[1.0, 1.0, 1.0],
        gen_weight=1.0,
    )
    graph.add_node(
        "dead_leaf",
        stochastic_id_tree=[2, 1, 0],
        unit_molar_amounts=[1.0, 1.0, 0.0],
        gen_weight=1.0,
    )
    graph.add_edge(
        "outer_entry",
        "child_entry",
        static=False,
        **{
            _TRANSITION_NAME: 1.0,
            _EDGE_STOCHASTIC_ID_NAME: 1,
        },
    )
    graph.add_edge(
        "child_entry",
        "dead_leaf",
        static=False,
        **{
            _TRANSITION_NAME: 1.0,
            _EDGE_STOCHASTIC_ID_NAME: 2,
        },
    )

    probe = EnsembleCreator.__new__(EnsembleCreator)
    probe._generative_graph = graph
    probe._static_components = (
        frozenset(("outer_entry", "outer_other")),
        frozenset(("child_entry",)),
        frozenset(("dead_leaf",)),
    )
    probe._node_to_static_component = {node: component_id for component_id, component in enumerate(probe._static_components) for node in component}
    probe._statically_empty_nested_mw_sto_gen_ids = frozenset()

    dead_states, immediate_components = probe._find_provably_dead_construction_states()
    assert 1 in immediate_components
    assert (0, "outer_entry") not in dead_states
    assert (0, "outer_other") in dead_states

    # Positive nested support is normalized, but gen_weight=0 drops the
    # half-bond before nested_transition can follow its dead child.
    graph.nodes["outer_entry"]["gen_weight"] = 0.0
    dead_states, immediate_components = probe._find_provably_dead_construction_states()
    assert 0 not in immediate_components
    assert (0, "outer_other") not in dead_states

    # Empty support fails during construction, before either drop or pop.
    graph.nodes["child_entry"]["unit_molar_amounts"][1] = 0.0
    dead_states, immediate_components = probe._find_provably_dead_construction_states()
    assert 0 in immediate_components
    assert (0, "outer_entry") in dead_states
    assert (0, "outer_other") in dead_states


def test_source_dead_proof_keeps_cross_owner_and_malformed_routes_unknown():
    """Dynamic bucket transfers and malformed hierarchy never prove fatal."""
    import networkx as nx

    from g2rins.ensemble_creator import EnsembleCreator
    from g2rins.generative_graph import (
        _EDGE_STOCHASTIC_ID_NAME,
        _TRANSITION_NAME,
    )

    graph = nx.MultiDiGraph()
    graph.add_node(
        "source",
        stochastic_id_tree=[0],
        unit_molar_amounts=[1.0, 1.0],
        gen_weight=1.0,
        gen_hierarchy=0,
    )
    graph.add_node(
        "target",
        stochastic_id_tree=[1, 0],
        unit_molar_amounts=[1.0, 1.0],
        gen_weight=1.0,
        gen_hierarchy=0,
    )
    graph.add_edge(
        "source",
        "target",
        static=False,
        **{
            _TRANSITION_NAME: 1.0,
            _EDGE_STOCHASTIC_ID_NAME: 0,
        },
    )

    probe = EnsembleCreator.__new__(EnsembleCreator)
    probe._generative_graph = graph
    probe._static_proof_supported = True
    probe._static_components = (
        frozenset(("source",)),
        frozenset(("target",)),
    )
    probe._node_to_static_component = {"source": 0, "target": 1}
    probe._provably_dead_construction_states = frozenset(((0, "source"),))
    probe._provably_immediate_zero_components = frozenset()
    probe._source_provably_dead_cache = {}

    assert not probe._source_is_provably_dead("source")

    # The same-owner route would retain/follow the source expansion, so the
    # identical state proof is usable there.
    graph.nodes["target"]["stochastic_id_tree"] = [0]
    probe._source_provably_dead_cache.clear()
    assert probe._source_is_provably_dead("source")

    graph.nodes["source"]["gen_hierarchy"] = np.nan
    probe._source_provably_dead_cache.clear()
    assert not probe._source_is_provably_dead("source")


def test_asymmetric_static_graph_disables_fatal_template_proof():
    """Undirected component reasoning is used only for symmetric templates."""
    from g2rins.ensemble_creator import EnsembleCreator

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        generative_graph = g2rins.G2rins.make("C{[>][<]CC[>]|0|;;[<]}|poisson(100)|[H]").get_graph_creator().get_generative_graph(include_bond_connectors=False)

    reverse_removed = False
    for u, v, _key, data in list(generative_graph.edges(keys=True, data=True)):
        if u == v or not data.get("static") or not generative_graph.has_edge(v, u):
            continue
        for reverse_key, reverse_data in list(generative_graph.get_edge_data(v, u).items()):
            if reverse_data.get("static"):
                generative_graph.remove_edge(v, u, reverse_key)
                reverse_removed = True
        if reverse_removed:
            break

    assert reverse_removed, "fixture must contain a bidirectional static edge"
    ensemble_creator = EnsembleCreator(generative_graph)
    assert not ensemble_creator._static_proof_supported
    assert not ensemble_creator._automatic_zero_support_is_unavoidable[False]


def test_source_branch_with_productive_alternative_remains_retryable(monkeypatch):
    """A dead initiator is chain-local when another initiator is productive."""
    from g2rins.exception import AllZeroSamplingWeights, DeadSamplingPath

    smi = "{[] [<1]CC[>1]|0|, [<2]NN[>2]; " "C[>1], O[>2]; [<1][H], [<2][H] []}|poisson(100)|"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ensemble_creator = g2rins.G2rins.make(smi).get_graph_creator().get_ensemble_creator()

    graph = ensemble_creator.generative_graph
    unit_labels = g2rins.derive_unit_labels(graph).unit_id
    sources_by_unit = {unit_labels[source]: source for source in ensemble_creator._starting_node_idx}

    # Force each automatic-source outcome so the provenance assertion does not
    # depend on NumPy's seed-to-choice mapping or template node order.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        monkeypatch.setattr(
            ensemble_creator,
            "_get_random_start_node",
            lambda _rng, _repeat=False: sources_by_unit["I0"],
        )
        with pytest.raises(DeadSamplingPath) as caught:
            ensemble_creator.sample_mol_graph(rng=np.random.default_rng(0))

        monkeypatch.setattr(
            ensemble_creator,
            "_get_random_start_node",
            lambda _rng, _repeat=False: sources_by_unit["I1"],
        )
        molecule = ensemble_creator.sample_mol_graph(rng=np.random.default_rng(0))

    assert isinstance(caught.value.__cause__, AllZeroSamplingWeights)
    assert molecule.number_of_nodes() > 0


def test_explicit_dead_source_is_fatal_when_automatic_mode_can_retry():
    """An explicit source fixes the route, so its structural error is fatal."""
    from g2rins.exception import AllZeroSamplingWeights

    smi = "{[] [<1]CC[>1]|0|, [<2]NN[>2]; " "C[>1], O[>2]; [<1][H], [<2][H] []}|poisson(100)|"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ensemble_creator = g2rins.G2rins.make(smi).get_graph_creator().get_ensemble_creator()

    graph = ensemble_creator.generative_graph
    unit_labels = g2rins.derive_unit_labels(graph).unit_id
    dead_source = next(source for source in ensemble_creator._starting_node_idx if unit_labels[source] == "I0")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(AllZeroSamplingWeights):
            ensemble_creator.sample_mol_graph(
                source=dead_source,
                rng=np.random.default_rng(0),
            )


def test_termination_mw_estimate_preserves_live_provenance_and_rng(monkeypatch):
    """Termination lookahead is observational and must leave live state alone."""
    from g2rins.ensemble_creator import _PartialAtomGraph

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ensemble_creator = g2rins.G2rins.make("{[] [<]CC[>]; [<][H]; [>][H], [>]N []}|uniform(200, 200)|").get_graph_creator().get_ensemble_creator()

    original_estimate = _PartialAtomGraph.get_average_termination_mw
    observations = []

    def observe_estimate(self, sto_atom_id, static_graph, rng):
        before = (
            self.stochastic_tracker.path_is_conditional,
            repr(rng.bit_generator.state),
        )
        result = original_estimate(self, sto_atom_id, static_graph, rng)
        after = (
            self.stochastic_tracker.path_is_conditional,
            repr(rng.bit_generator.state),
        )
        observations.append((before, after))
        return result

    monkeypatch.setattr(
        _PartialAtomGraph,
        "get_average_termination_mw",
        observe_estimate,
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ensemble_creator.sample_mol_graph(
            rng=np.random.default_rng(0),
            termination_flag=0,
        )

    assert observations
    assert all(before_rng == after_rng for (_before_flag, before_rng), (_after_flag, after_rng) in observations), "termination-MW estimation advanced the live RNG"
    assert all(before_flag == after_flag for (before_flag, _before_rng), (after_flag, _after_rng) in observations), "termination-MW estimation changed live path provenance"


@pytest.mark.parametrize(
    ("smi", "use_repeat_units_as_source"),
    (
        pytest.param(
            ("{[>|1 1 0 0|] [<|0 0 0 0|]CC[<|0 0 0 0|], " "[>|1 1 0 0|]OO[>|1 1 0 0|];; [<]}|uniform(300, 400)|"),
            False,
            id="default-source-mode",
        ),
        pytest.param(
            "C{[>][<]CC[>];;[<]}|uniform(40,40)|[H]",
            True,
            id="repeat-unit-source-mode",
        ),
    ),
)
def test_empty_automatic_source_raises_domain_error(
    smi,
    use_repeat_units_as_source,
):
    """Both automatic-source modes must reject an empty candidate set cleanly."""
    from g2rins.exception import NoValidGenerationSource

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ensemble_creator = g2rins.G2rins.make(smi).get_graph_creator().get_ensemble_creator()
        with pytest.raises(NoValidGenerationSource) as caught:
            ensemble_creator.sample_mol_graph(
                use_repeat_units_as_source=use_repeat_units_as_source,
                rng=np.random.default_rng(0),
            )
    assert caught.value.use_repeat_units_as_source is use_repeat_units_as_source


def test_create_ensemble_propagates_unexpected_value_error(monkeypatch):
    """Programming/input ValueErrors are not retryable sampling outcomes."""
    from g2rins.ensemble_creator import EnsembleCreator

    ensemble_creator = EnsembleCreator.__new__(EnsembleCreator)
    expected_error = ValueError("sentinel implementation failure")
    calls = 0

    def fail(**_kwargs):
        nonlocal calls
        calls += 1
        raise expected_error

    monkeypatch.setattr(ensemble_creator, "sample_mol_graph", fail)

    with pytest.raises(ValueError) as caught:
        ensemble_creator.create_ensemble(n_samples=1, max_number_of_discarded_chains=3)

    assert caught.value is expected_error
    assert calls == 1


def test_create_ensemble_does_not_retry_fatal_sampling_weights(monkeypatch):
    """A statically invalid all-zero configuration remains fail-fast."""
    from g2rins.ensemble_creator import EnsembleCreator
    from g2rins.exception import AllZeroSamplingWeights

    ensemble_creator = EnsembleCreator.__new__(EnsembleCreator)
    expected_error = AllZeroSamplingWeights("root target selection")
    calls = 0

    def fail(**_kwargs):
        nonlocal calls
        calls += 1
        raise expected_error

    monkeypatch.setattr(ensemble_creator, "sample_mol_graph", fail)

    with pytest.raises(AllZeroSamplingWeights) as caught:
        ensemble_creator.create_ensemble(n_samples=1, max_number_of_discarded_chains=3)

    assert caught.value is expected_error
    assert calls == 1


def test_create_ensemble_retries_chain_local_error_with_diagnostic(monkeypatch):
    """A chain-local retry preserves successes and is reported once."""
    from g2rins.ensemble_creator import EnsembleCreator
    from g2rins.exception import EmptyTruncatedDistributionSupport

    ensemble_creator = EnsembleCreator.__new__(EnsembleCreator)
    dead_path = EmptyTruncatedDistributionSupport("nested", 1.0, 2.0)
    first_molecule = object()
    second_molecule = object()
    # Plain-mode create_ensemble samples without molecule_info: the fake
    # mirrors the bare-molecule return shape.
    outcomes = iter((first_molecule, dead_path, second_molecule))
    calls = 0

    def sample(**_kwargs):
        nonlocal calls
        calls += 1
        outcome = next(outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(ensemble_creator, "sample_mol_graph", sample)

    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always")
        molecules = ensemble_creator.create_ensemble(n_samples=2)

    assert molecules == [first_molecule, second_molecule]
    assert calls == 3
    summaries = [warning.message for warning in caught_warnings if isinstance(warning.message, DiscardedSamplingPaths)]
    assert len(summaries) == 1
    assert summaries[0].discarded_count == 1
    assert summaries[0].reasons == (("EmptyTruncatedDistributionSupport", 1),)


def test_create_ensemble_discard_cap_reraises_original_cause(monkeypatch):
    """With no successful chain, exhausting retries preserves the first cause."""
    from g2rins.ensemble_creator import EnsembleCreator
    from g2rins.exception import EmptyTruncatedDistributionSupport

    ensemble_creator = EnsembleCreator.__new__(EnsembleCreator)
    first_error = EmptyTruncatedDistributionSupport("nested", 1.0, 2.0)
    second_error = EmptyTruncatedDistributionSupport("nested", 3.0, 4.0)
    errors = iter((first_error, second_error))
    calls = 0

    def fail(**_kwargs):
        nonlocal calls
        calls += 1
        raise next(errors)

    monkeypatch.setattr(ensemble_creator, "sample_mol_graph", fail)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(EmptyTruncatedDistributionSupport) as caught:
            ensemble_creator.create_ensemble(
                n_samples=1,
                max_number_of_discarded_chains=2,
            )

    assert caught.value is first_error
    assert calls == 2


def test_create_ensemble_discard_cap_preserves_completed_chains(monkeypatch):
    """A later failed chain must not erase earlier accepted molecules."""
    from g2rins.ensemble_creator import EnsembleCreator
    from g2rins.exception import EmptyTruncatedDistributionSupport

    ensemble_creator = EnsembleCreator.__new__(EnsembleCreator)
    molecule = object()
    outcomes = iter(
        (
            molecule,
            EmptyTruncatedDistributionSupport("nested", 1.0, 2.0),
            EmptyTruncatedDistributionSupport("nested", 3.0, 4.0),
        )
    )
    calls = 0

    def sample(**_kwargs):
        nonlocal calls
        calls += 1
        outcome = next(outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(ensemble_creator, "sample_mol_graph", sample)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        molecules = ensemble_creator.create_ensemble(
            n_samples=2,
            max_number_of_discarded_chains=2,
        )

    assert molecules == [molecule]
    assert calls == 3


def test_create_ensemble_restores_process_warning_filters(monkeypatch):
    """Ensemble-local warning capture must not mutate process-wide filters.

    The capture only runs inside the sampling loop, so the check must drive
    at least one chain through it (n_samples=0 would never enter the loop).
    """
    from g2rins.ensemble_creator import EnsembleCreator

    ensemble_creator = EnsembleCreator.__new__(EnsembleCreator)
    molecule = object()

    def sample(**_kwargs):
        warnings.warn("chain-local detail", UserWarning, stacklevel=1)
        return molecule

    monkeypatch.setattr(ensemble_creator, "sample_mol_graph", sample)
    filters_before = list(warnings.filters)

    assert ensemble_creator.create_ensemble(n_samples=1) == [molecule]
    assert warnings.filters == filters_before


def test_create_ensemble_total_failure_emits_discard_summary(monkeypatch):
    """The reason breakdown must reach the caller when no chain succeeded."""
    from g2rins.ensemble_creator import EnsembleCreator
    from g2rins.exception import EmptyTruncatedDistributionSupport

    ensemble_creator = EnsembleCreator.__new__(EnsembleCreator)

    def fail(**_kwargs):
        raise EmptyTruncatedDistributionSupport("nested", 1.0, 2.0)

    monkeypatch.setattr(ensemble_creator, "sample_mol_graph", fail)

    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always")
        with pytest.raises(EmptyTruncatedDistributionSupport):
            ensemble_creator.create_ensemble(
                n_samples=1,
                max_number_of_discarded_chains=3,
            )

    summaries = [warning.message for warning in caught_warnings if isinstance(warning.message, DiscardedSamplingPaths)]
    assert len(summaries) == 1
    assert summaries[0].discarded_count == 3
    assert summaries[0].reasons == (("EmptyTruncatedDistributionSupport", 3),)


def test_special_target_molar_ratio_honored():
    """Forced-nested (special-target) arm entry units must be drawn by their
    declared molar amounts. The draw used to read the parent-SO slot of
    unit_molar_amounts — identical for every candidate, so it cancelled and a
    declared 90/10 ratio sampled 50/50."""
    smi = "{[] [<]CC({[<] [<]NN[>]|9.0|, [<]C(C)O[>]|1.0|;; [>]}|poisson(80)|[H])CC[>]; [<][H]; [>][H] []}|poisson(400)|"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ensemble_creator = g2rins.G2rins.make(smi).get_graph_creator().get_ensemble_creator()
    n_count = o_count = 0
    for seed in range(6):
        _reset_rngs(seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mol_graph = ensemble_creator.sample_mol_graph()
        for _node, data in mol_graph.nodes(data=True):
            if data["atomic_num"] == 7:
                n_count += 1
            elif data["atomic_num"] == 8:
                o_count += 1
    fraction = n_count / (n_count + o_count)
    assert fraction > 0.7, f"NN-arm fraction {fraction:.2f} ignores the declared 9:1 molar ratio"


def test_arm_dead_end_warns_only_at_chain_level():
    """A nested arm that structurally dead-ends below its own drawn target
    retires silently; only a chain-level (parentless) instance below target
    emits the discardable PossibleNonRepresentativePolymerChain. On this
    string the backbone truncates (exactly one warning per sample); the dead
    arm used to add a second warning, which made create_ensemble discard
    whole on-target chains of arm-dead-ending architectures."""
    smi = "{[] [<]CC([<])C(=O)O{[>] [<]CC([<])C(=O)O{[>][<]CCO[>];;[<]C[]}|poisson(300)|;;[<]C[]}|poisson(1200)|; COC(=O)C(C)[>]; [<]Br[]}|poisson(9000)|"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ensemble_creator = g2rins.G2rins.make(smi).get_graph_creator().get_ensemble_creator()
    for seed in SEEDS:
        _reset_rngs(seed)
        with warnings.catch_warnings(record=True) as caught_warnings:
            warnings.simplefilter("always")
            ensemble_creator.sample_mol_graph()
        count = sum(1 for w in caught_warnings if issubclass(w.category, PossibleNonRepresentativePolymerChain))
        assert count == 1, f"seed {seed}: {count} non-representative warnings (arm retirement must not warn)"


def test_directional_dead_end_warns_at_parse():
    """Direction-dependent dead ends (asymmetric zero bond-probability
    vectors that make every exit unreachable along generation direction) must
    warn StochasticMissingPath at parse time. The reachability check briefly
    ran on a fully undirected view, which hid them until create_ensemble
    failed at runtime with no diagnostic; valid strings whose route only
    walks a static bond backwards must stay warning-free."""
    from g2rins.exception import StochasticMissingPath

    dead_end = "{[>|1 1 0 0|] [<|0 0 0 0|]CC[<|0 0 0 0|], [>|1 1 0 0|]OO[>|1 1 0 0|];; [<]}|uniform(300, 400)|"
    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always")
        g2rins.G2rins.make(dead_end).get_graph_creator()
    assert any(issubclass(w.category, StochasticMissingPath) for w in caught_warnings)

    valid = "{[] [<|0.8|]CCO[>|0.8|], [<|0.2|]CC(C)O[>|0.2|]; CO[>]; [<][H] []}|log_normal(1400.0, 1.15)|"
    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always")
        g2rins.G2rins.make(valid).get_graph_creator()
    assert not any(issubclass(w.category, StochasticMissingPath) for w in caught_warnings)


def test_too_many_stochastic_objects_raises(monkeypatch):
    """Stochastic-object ids index fixed-size per-node vectors, so a string
    with more stochastic objects than the vectors have slots cannot be
    represented: it must raise TooManyStochasticObjects at graph construction
    instead of the bare IndexError it used to hit; a string that fills every
    slot still builds. The limit is lowered here to keep the strings short."""
    from g2rins.exception import TooManyStochasticObjects

    monkeypatch.setattr("g2rins.generative_graph._STOCHASTIC_TREE_DEPTH", 3)
    block = "{[<] [<]CC[>];; [>]}|uniform(100, 200)|"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        generative_graph = g2rins.G2rins.make("CCO" + block * 3 + "CCN").get_graph_creator().get_generative_graph(include_bond_connectors=False)
        with pytest.raises(TooManyStochasticObjects):
            g2rins.G2rins.make("CCO" + block * 4 + "CCN").get_graph_creator().get_generative_graph(include_bond_connectors=False)
    for _node, data in generative_graph.nodes(data=True):
        assert len(data["molecular_weight_distribution"]) == len(data["unit_molar_amounts"]) == len(data["stochastic_id_tree"]) == 3


def test_more_than_ten_stochastic_objects_build_and_sample():
    """Ten stochastic objects per string used to be the limit, for nesting
    levels as much as for the object count. Twelve nested objects must list
    their eleven ancestors in order, and each of twelve objects written in
    separate branches of one molecule must realize its own distribution."""
    nested = "CC"
    for level in range(11):
        nested = "{[>] [<]" + nested + "[>];; [<]}|gauss(" + f"{100.0 * 2**level}, 1.0" + ")|"
    nested = "{[] [<]" + nested + "[>]; C[>]; [<][H] []}|gauss(204800.0, 1.0)|"
    side_by_side = "C" + "C({[>] [<]CCO[>]; ; [<][H] []}|gauss(300, 30)|)" * 12 + "C"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        nested_graph = g2rins.G2rins.make(nested).get_graph_creator().get_generative_graph(include_bond_connectors=False)
        ensemble = g2rins.G2rins.make(side_by_side).get_graph_creator().get_ensemble_creator().create_ensemble(2, output_format="smiles", ensemble_info=True, seed=0)

    innermost_tree = max((data["stochastic_id_tree"] for _node, data in nested_graph.nodes(data=True)), key=lambda tree: sum(level >= 0 for level in tree))
    assert innermost_tree[:13] == [11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0, -2]

    object_mol_weights = {stochastic_id: mol_weights for stochastic_id, mol_weights in ensemble.mol_weights.items() if stochastic_id >= 0}
    assert sorted(object_mol_weights) == list(range(12))
    for mol_weights in object_mol_weights.values():
        assert len(mol_weights) == 2
        assert all(100.0 < mol_weight < 500.0 for mol_weight in mol_weights)


def test_sampling_does_not_deserialize_distributions(monkeypatch):
    """The ensemble creator deserializes every stochastic object's distribution
    once. Sampling used to deserialize them again for every chain and for every
    terminator candidate of every termination-mass estimate, which made that
    the dominant sampling cost."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ensemble_creator = g2rins.G2rins.make("{[] [<]CCO[>]; CO[>]; [<][H] []}|gauss(600, 50)|").get_graph_creator().get_ensemble_creator()

    def deserialized_again(_vector):
        raise AssertionError("a distribution was deserialized while sampling")

    monkeypatch.setattr(g2rins.StochasticDistribution, "from_serial_vector", deserialized_again)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        chains = ensemble_creator.create_ensemble(3, output_format="smiles", seed=0)
    assert len(chains) == 3


def test_checkpoint_shares_read_only_template_data():
    """A checkpoint copies the growing molecule and its tracker, but neither
    the distribution table nor the template's molar-amount vectors: sampling
    only reads them, and copying them at every checkpoint made its cost grow
    with the number of stochastic-object slots."""
    import copy

    from g2rins.ensemble_creator import _PartialAtomGraph, _StochasticObjectTracker

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ensemble_creator = g2rins.G2rins.make("C{[>][<]CC(C)[>];;[<]}|poisson(900)|[H]").get_graph_creator().get_ensemble_creator()
    generative_graph = ensemble_creator.generative_graph
    rng = np.random.default_rng(0)
    tracker = _StochasticObjectTracker(dict(enumerate(ensemble_creator._distributions)), rng)
    source = ensemble_creator._starting_node_idx[0]
    tree = generative_graph.nodes[source]["stochastic_id_tree"]
    sto_atom_id, _parents = tracker.register_parent_atom_instances(tree[0], tree[1], tree[1:])
    partial = _PartialAtomGraph(generative_graph, ensemble_creator._static_graph, source, tracker, sto_atom_id, rng)

    checkpoint = copy.deepcopy(partial)

    assert checkpoint.atom_graph is not partial.atom_graph
    assert checkpoint.stochastic_tracker is not tracker
    assert checkpoint.stochastic_tracker._sto_atom_id_actual_molw is not tracker._sto_atom_id_actual_molw
    assert checkpoint.stochastic_tracker._sto_gen_id_distribution is tracker._sto_gen_id_distribution
    half_bonds = [half_bond for bucket in checkpoint._open_half_bond_map.values() for half_bond in bucket]
    assert half_bonds
    for half_bond in half_bonds:
        assert half_bond.molar_amounts is generative_graph.nodes[half_bond.node_idx]["unit_molar_amounts"]
        for mode, targets in half_bond._mode_target_map.items():
            for target, molar_amounts in zip(targets, half_bond._mode_target_molar_amounts_map[mode], strict=True):
                assert molar_amounts is generative_graph.nodes[target]["unit_molar_amounts"]


def test_first_check_crossing_does_not_warn_undershoot():
    """A target MW at or below one repeat unit crosses on the instance's
    first check, where no undershoot snapshot can exist and overshoot is
    unavoidable (main behaved identically, silently). The
    UndershootSnapshotMissed warning is reserved for genuine adaptive-
    lookahead misses; it used to fire here on ~4/10 seeds blaming a growth
    step that never happened."""
    from g2rins.exception import UndershootSnapshotMissed

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ensemble_creator = g2rins.G2rins.make("C{[>][<]CC[>];;[<]}|gauss(30.0, 5.0)|[H]").get_graph_creator().get_ensemble_creator()
    for seed in range(10):
        _reset_rngs(seed)
        with warnings.catch_warnings(record=True) as caught_warnings:
            warnings.simplefilter("always")
            ensemble_creator.sample_mol_graph()
        assert not any(issubclass(w.category, UndershootSnapshotMissed) for w in caught_warnings), f"seed {seed}"


def test_connection_dummies_carry_no_hydrogen():
    """Connection placeholder atoms (atomic_num 0) copy every attribute of
    their real neighbor; the neighbor's written aromatic H count must not
    render as a phantom locked hydrogen ([*H:n]) on the stub in the per-unit
    sequence output."""
    smi = "{[] [<]c1ccc[bH-]1[>]; [<][H]; [>][H] []}|poisson(400)|"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ensemble_creator = g2rins.G2rins.make(smi).get_graph_creator().get_ensemble_creator()
        _reset_rngs(0)
        result = ensemble_creator.create_ensemble(n_samples=1, output_format="smiles", ensemble_info=True)
    unit_smiles = [s for chain in result.sequences for unit in chain for s in unit]
    assert unit_smiles and not any("*H" in s for s in unit_smiles), f"phantom H on connection dummy: {unit_smiles}"


def test_legacy_edge_schema_rejected():
    """Sampling filters every non-static decision by the per-edge
    'stochastic_id'; a graph built against the older schema (per-edge
    'hierarchy') used to generate silently truncated, end-group-less
    molecules. EnsembleCreator must reject it loudly instead."""
    from g2rins.ensemble_creator import EnsembleCreator
    from g2rins.exception import IncompatibleGenerativeGraphSchema

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        generative_graph = g2rins.G2rins.make("C{[>][<]CC(C)[>];;[<]}|poisson(900)|[H]").get_graph_creator().get_generative_graph(include_bond_connectors=False)
    for _u, _v, data in generative_graph.edges(data=True):
        if "stochastic_id" in data:
            data["hierarchy"] = data.pop("stochastic_id")
    with pytest.raises(IncompatibleGenerativeGraphSchema):
        EnsembleCreator(generative_graph)


@pytest.mark.parametrize(
    ("atomic_num", "charge", "bonds", "expected_h"),
    [
        (15, +1, 0, 4),  # P+ fills to PH4+ — the old single-default-valence math gave 6
        (15, +1, 3, 1),  # R3PH+ phosphonium
        (15, 0, 0, 3),  # PH3, not PH5 (chem_resource stores P as 5)
        (15, 0, 3, 0),  # R3P phosphine, no phantom H
        (16, 0, 3, 1),  # S climbs to its tetravalent tier
        (16, 0, 2, 0),  # thioether
        (7, +1, 0, 4),  # NH4+
        (8, -1, 1, 0),  # alkoxide
        (5, -1, 1, 3),  # borohydride-like B-
        (6, +1, 1, 2),  # carbocation
        (26, 0, 0, 0),  # metals get no implicit H
    ],
)
def test_hydrogen_inference_matches_chemistry(atomic_num, charge, bonds, expected_h):
    """MW tracking must count the hydrogens RDKit will realize. These are
    literature-known counts (PH4+, phosphine, sulfonium, ammonium, ...);
    the old arithmetic over chem_resource.default_valence overcounted
    multivalent elements (P+ tracked 6 H instead of 4), overstating tracked
    MW and terminating phosphorus-containing chains early."""
    from g2rins.ensemble_creator import _infer_hydrogen_count

    assert _infer_hydrogen_count(atomic_num, charge, bonds) == expected_h


@pytest.mark.parametrize(
    ("atomic_num", "expected_h"),
    [
        (6, 1),  # benzene carbon keeps its ring hydrogen
        (7, 0),  # pyridine nitrogen
        (8, 0),  # furan oxygen
        (16, 0),  # thiophene sulfur — NOT the tetravalent tier of non-aromatic S(3)
        (34, 0),  # selenophene selenium
    ],
)
def test_aromatic_hydrogen_inference(atomic_num, expected_h):
    """Aromatic atoms never climb past their default valence: at ring valence 3
    (two ring bonds plus the aromatic increment) thiophene S binds no hydrogen,
    while delegating to RDKit without the aromatic flag let multivalent
    heteroatoms climb tiers and credited every thiophene ring a phantom H."""
    from g2rins.ensemble_creator import _infer_hydrogen_count

    assert _infer_hydrogen_count(atomic_num, 0, 3, aromatic=True) == expected_h


def test_polythiophene_tracked_mw_matches_rdkit():
    """End-to-end guard for aromatic multivalent heteroatoms: a polythiophene's
    tracked weight must equal its RDKit MolWt (aromatic S used to be credited
    one phantom hydrogen per ring)."""
    smi = "{[] [<]c1ccc([>])s1; [<][H]; [>][H] []}|poisson(420)|"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ensemble_creator = g2rins.G2rins.make(smi).get_graph_creator().get_ensemble_creator()
    _reset_rngs(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mol_graph, _units, _bonds, _seq, tracked, _dist = ensemble_creator.sample_mol_graph(molecule_info=True)
    mol = g2rins.mol_graph_to_rdkit_mol(mol_graph)
    Chem.SanitizeMol(mol)
    rdkit_mw = Descriptors.MolWt(mol)
    tracked_mw = sum(sum(v) for v in tracked.values())
    assert abs(rdkit_mw - tracked_mw) < 1.0, f"tracked {tracked_mw:.1f} vs RDKit {rdkit_mw:.1f}"


def test_phosphonium_tracked_mw_matches_rdkit():
    """End-to-end guard for multivalent-element MW tracking: a phosphonium
    polymer's tracked weight must equal its RDKit MolWt (P+ used to be
    credited two phantom hydrogens per cation)."""
    smi = "{[] [<]CC([>])C[P+](C)(C)C, [<]CC[>]; [>][H]; [<][H] []}|uniform(600, 900)|"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ensemble_creator = g2rins.G2rins.make(smi).get_graph_creator().get_ensemble_creator()
    _reset_rngs(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mol_graph, _units, _bonds, _seq, tracked, _dist = ensemble_creator.sample_mol_graph(molecule_info=True)
    mol = g2rins.mol_graph_to_rdkit_mol(mol_graph)
    Chem.SanitizeMol(mol)
    rdkit_mw = Descriptors.MolWt(mol)
    tracked_mw = sum(sum(v) for v in tracked.values())
    assert abs(rdkit_mw - tracked_mw) < 1.0, f"tracked {tracked_mw:.1f} vs RDKit {rdkit_mw:.1f}"


def _mass_law(text):
    """The text with every poisson(Mn) as the mass law gauss(Mn, sqrt(Mn)): the same mean, and the spread
    poisson(Mn) had when it was a draw in g/mol. An object with a mass law stops on its mass and may
    round down to the unit before, one with a count law stops on the count it drew."""
    return re.sub(r"poisson\((\d+)(\.0)?\)", lambda law: f"gauss({law[1]}{law[2] or ''}, {round(float(law[1]) ** 0.5)}{law[2] or ''})", text)


# The forced-exit tests hold for an owner that stops on its count and for one that stops on its mass.
_BOTH_STOPS = pytest.mark.parametrize("law", [pytest.param(str, id="count-stop"), pytest.param(_mass_law, id="mass-stop")])


def test_nested_side_chain_so_gets_one_instance_per_junction():
    """A nested stochastic object with its own MW distribution used as a
    repeat unit (graft side chains entered through backbone ports) grows one
    instance with one independent draw per junction. The transition sweep
    used to file the converted sibling ports under the LANDING instance
    instead of the fired-level instance: every graft pooled into that single
    poisson(200) draw, side chains never propagated past the junction unit,
    the unfired ports were destroyed with the instance's terminate-time wipe,
    and the outer target became unreachable — every chain was discarded as
    non-representative. The laws are mass laws: a count law may draw a side
    chain of one unit, which is the bare junction."""
    smi = _mass_law("{[] [<1]{[>1] [<1]CCCO[>2], [<2]CCO[>2]; ; [<2]}|poisson(200)|[>2]; {[] [<][Si](C)([>1])O[>]; O[>]; [<][H] [<1]}|poisson(1000)|[>1]; [<2][H] []}|poisson(2000)|")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ensemble_creator = g2rins.G2rins.make(smi).get_graph_creator().get_ensemble_creator()
    for seed in SEEDS:
        _reset_rngs(seed)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            mol_graph, _units, _bonds, _seq, tracked, dist = ensemble_creator.sample_mol_graph(molecule_info=True)
        bad = [w.category.__name__ for w in caught if issubclass(w.category, (PossibleNonRepresentativePolymerChain, DiscardedSamplingPaths))]
        assert not bad, f"seed {seed}: graft chain flagged non-representative: {bad}"
        mol = g2rins.mol_graph_to_rdkit_mol(mol_graph)
        Chem.SanitizeMol(mol)
        side_id = next(i for i, d in dist.items() if d == _mass_law("|poisson(200.0)|"))
        side_masses = tracked[side_id]
        assert len(side_masses) >= 2, f"seed {seed}: grafts pooled into {len(side_masses)} side-chain instance(s): {side_masses}"
        # The crossing rounding is all-or-nothing: a kept side chain always
        # carries the junction plus repeat units. A bare ~59 Da junction means
        # the ports were captured into a nested instance again.
        assert min(side_masses) > 90.0, f"seed {seed}: bare junction graft survived: {side_masses}"


def test_multifunctional_ports_compete_with_chain_continuation():
    """A multifunctional initiator's [>1] ports enter a nested arm SO while
    the chain also continues through units embedding another nested SO. Port
    initiation and chain continuation must COMPETE in the owner's weighted
    draw (the multifunctional initiation principle generalized to nested
    levels): every port grows its own arm with its own MW draw. The deferred
    continuation used to fire directly from the finished child's bucket,
    bypassing the owner's pool entirely, so exactly one arm ever grew and the
    remaining ports were silently wiped at the outer termination."""
    smi = "{[] [<]NNNN{[>] [<]CCO[>];; [<]}|poisson(100)|[>], " "[<1]{[>] [<]CCO[>];; [<]}|poisson(100)|[>]; " "C(O[>1])C(O[>1])CO[>1]; [<][H] []}|poisson(2000)|"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ensemble_creator = g2rins.G2rins.make(smi).get_graph_creator().get_ensemble_creator()
    for seed in SEEDS:
        _reset_rngs(seed)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            mol_graph, _units, _bonds, _seq, tracked, dist = ensemble_creator.sample_mol_graph(molecule_info=True)
        bad = [w.category.__name__ for w in caught if issubclass(w.category, (PossibleNonRepresentativePolymerChain, DiscardedSamplingPaths))]
        assert not bad, f"seed {seed}: chain flagged non-representative: {bad}"
        mol = g2rins.mol_graph_to_rdkit_mol(mol_graph)
        Chem.SanitizeMol(mol)
        # Construction order is parse-stable: gen 1 is the SO embedded in the
        # chain unit, gen 2 the arm SO entered through the [>1] ports.
        assert dist[2] == "|poisson(100.0)|"
        arm_masses = tracked[2]
        # Not == 3: a port losing every owner-level draw before the outer
        # target crosses is a legal outcome of the weighted competition, so
        # exactly-three pins the RNG stream rather than the fix. The broken
        # hand-off deterministically grew exactly one arm, so >= 2 trips on it.
        assert len(arm_masses) >= 2, f"seed {seed}: ports never competed with the continuation, got {arm_masses}"
        assert min(arm_masses) > 40.0, f"seed {seed}: empty arm: {arm_masses}"
        assert len(tracked[1]) >= 2, f"seed {seed}: chain continuation lost every draw: {tracked[1]}"


def test_literal_tail_after_nested_object_is_delivered_on_every_instance():
    """A unit that writes plain SMILES directly after a nested stochastic
    object (an exit through the object's terminal bond connector with no bond
    connector of the enclosing level on the path) delivers that tail on EVERY
    realized instance of the object: it is literal chemistry of the unit, not a
    stochastic choice. The exit carries transition_role FORCED_EXIT and fires
    at the object's finalization, before the owner's cap or promotion, whether
    or not the owner has parked. A hydrogen tail hides the loss (RDKit restores
    it as an implicit H), hence the heavy tail here."""
    smi = "{[] [<]CC({[<] [<]NN[>];; [>]}|poisson(80)|Br)C[>]; C[>]; [<][H] []}|poisson(2000)|"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ensemble_creator = g2rins.G2rins.make(smi).get_graph_creator().get_ensemble_creator()
    for seed in range(12):
        _reset_rngs(seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mol_graph, _units, _bonds, _seq, tracked, dist = ensemble_creator.sample_mol_graph(molecule_info=True)
        nested_gen = next(i for i, d in dist.items() if d == "|poisson(80.0)|")
        tails = sum(1 for _node, data in mol_graph.nodes(data=True) if data.get("atomic_num") == 35)
        assert tails == len(tracked[nested_gen]), f"seed {seed}: {len(tracked[nested_gen])} nested instances but {tails} tail(s) delivered"


def test_converted_sites_never_file_under_a_terminated_owner():
    """The transition sweep's owner resolution must file converted sites
    under a LIVE instance of the fired level. The root/inter-object
    continuation path fires transition_graph on a source terminate_graph has
    already finalized; filing the bucket's remaining converted sites back
    under that terminated instance strands them — no growth, rescue, or cap
    pass ever reads a terminated parentless bucket again — silently dropping
    the arms and end groups they carried. The home must be the PRE-EXISTING
    live instance of the fired level, not a freshly registered one with its
    own mass draw (that would start a second timeline of the same level)."""
    from g2rins.ensemble_creator import _PartialAtomGraph, _StochasticObjectTracker
    from g2rins.generative_graph import (
        _EDGE_STOCHASTIC_ID_NAME,
        _PROPAGATION_NAME,
        _TRANSITION_NAME,
    )

    smi = "{[] [<]NNNN{[>] [<]CCO[>];; [<]}|poisson(100)|[>], " "[<1]{[>] [<]CCO[>];; [<]}|poisson(100)|[>]; " "C(O[>1])C(O[>1])CO[>1]; [<][H] []}|poisson(2000)|"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ensemble_creator = g2rins.G2rins.make(smi).get_graph_creator().get_ensemble_creator()
    generative_graph = ensemble_creator.generative_graph
    rng = np.random.default_rng(0)
    tracker = _StochasticObjectTracker(dict(enumerate(ensemble_creator._distributions)), rng)
    source = ensemble_creator._starting_node_idx[0]
    tree = generative_graph.nodes[source]["stochastic_id_tree"]
    sto_atom_id, _parents = tracker.register_parent_atom_instances(tree[0], tree[1], tree[1:])
    partial = _PartialAtomGraph(generative_graph, ensemble_creator._static_graph, source, tracker, sto_atom_id, rng)
    fired_gen = tree[0]
    entry_ports = [
        half_bond for half_bond in partial._open_half_bond_map[sto_atom_id] if any(attr.get(_EDGE_STOCHASTIC_ID_NAME) == fired_gen for attr in half_bond._mode_attr_map.get(_TRANSITION_NAME, []))
    ]
    assert len(entry_ports) >= 2, "the initiator must expose multiple fired-level entry ports"
    # The live instance of the fired level that must take custody.
    live_sibling, _sibling_parents = tracker.register_parent_atom_instances(tree[0], tree[1], tree[1:], reuse_existing=False)
    assert live_sibling != sto_atom_id and not tracker.is_terminated(live_sibling)

    # Reproduce the continuation flow's order: the source is finalized first,
    # then one of its remaining fired-level sites fires from its bucket.
    tracker.terminate(sto_atom_id)
    _new_id, success = partial.transition_graph(sto_atom_id, fired_gen, rng)
    assert success

    converted_homes = {
        bucket_id
        for bucket_id, bonds in partial._open_half_bond_map.items()
        for half_bond in bonds
        if any(attr.get(_EDGE_STOCHASTIC_ID_NAME) == fired_gen for attr in half_bond._mode_attr_map.get(_PROPAGATION_NAME, []))
    }
    assert converted_homes, "the sweep converted no sibling sites"
    stranded = sorted(bucket_id for bucket_id in converted_homes if tracker.is_terminated(bucket_id))
    assert not stranded, f"converted sites filed under terminated instance(s) {stranded}"
    assert converted_homes == {live_sibling}, f"converted sites filed under {sorted(converted_homes)}, not the pre-existing live instance {live_sibling}"
    assert tracker._stochastic_atom_id_to_gen_id[live_sibling] == fired_gen
    assert tracker._stochastic_gen_id_to_atom_id[fired_gen] == {sto_atom_id, live_sibling}, "the fire registered a fresh instance of the fired level"


def test_transition_from_a_finished_level_without_a_live_instance_raises():
    """A same-level transition fired from a finished instance whose target is
    NOT under the fired level (a sibling nested object) leaves no live
    instance of that level to take custody of the bucket's remaining sites.
    No valid string reaches this today; the sweep must fail loudly instead of
    filing the sites under the landing instance's level, where propagation
    would fire them as that level's own growth."""
    from g2rins.ensemble_creator import _PartialAtomGraph, _StochasticObjectTracker

    smi = "{[] [<]CC({[<] [<]NN[>];; [>]}|poisson(80)|{[<] [<]CO[>];; [>]}|poisson(80)|Br)C[>]; C[>]; [<][H] []}|poisson(2000)|"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ensemble_creator = g2rins.G2rins.make(smi).get_graph_creator().get_ensemble_creator()
    generative_graph = ensemble_creator.generative_graph
    rng = np.random.default_rng(0)
    tracker = _StochasticObjectTracker(dict(enumerate(ensemble_creator._distributions)), rng)
    # A unit of the first nested object; its exit site carries the join to
    # the second object. The parser stamps that join with the shared parent
    # and marks it a forced exit, which is never drawn; recreate the hand-off
    # this guard protects against with a plain stochastic transition stamped
    # at the first object's own level, where no live instance can take
    # custody once that object has finished.
    source = next(node for node, data in generative_graph.nodes(data=True) if data["atomic_num"] == 7)
    tree = generative_graph.nodes[source]["stochastic_id_tree"]
    join = next(
        (u, v, key)
        for u, v, key, data in generative_graph.edges(keys=True, data=True)
        if data["transition_role"] == int(g2rins.TransitionRole.FORCED_EXIT) and generative_graph.nodes[v]["stochastic_id_tree"][0] == 2
    )
    generative_graph.edges[join]["stochastic_id"] = tree[0]
    generative_graph.edges[join]["transition_role"] = int(g2rins.TransitionRole.STOCHASTIC)
    sto_atom_id, _parents = tracker.register_parent_atom_instances(tree[0], tree[1], tree[1:])
    partial = _PartialAtomGraph(generative_graph, ensemble_creator._static_graph, source, tracker, sto_atom_id, rng)
    tracker.terminate(sto_atom_id)
    with pytest.raises(RuntimeError, match="no live instance of that level"):
        partial.transition_graph(sto_atom_id, tree[0], rng)


def test_site_draw_frequencies_follow_bond_descriptor_weights():
    """The site to grow at an owner's step is drawn among its open sites in
    proportion to their bond-descriptor weights, normalized over the sites open
    at that moment (molar amounts act only on the incoming unit). A branching
    unit with a heavy and a light site is entered from a single-port initiator,
    so the state after the first unit is deterministic; from that state the
    heavy site must be chosen with frequency 3/4."""
    import copy

    from g2rins.ensemble_creator import _PartialAtomGraph, _StochasticObjectTracker

    smi = "{[] [<]CC([>|3.0|])C[>|1.0|]; C[>]; [<][H] []}|poisson(2000)|"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ensemble_creator = g2rins.G2rins.make(smi).get_graph_creator().get_ensemble_creator()
    generative_graph = ensemble_creator.generative_graph
    rng = np.random.default_rng(0)
    tracker = _StochasticObjectTracker(dict(enumerate(ensemble_creator._distributions)), rng)
    source = ensemble_creator._starting_node_idx[0]
    tree = generative_graph.nodes[source]["stochastic_id_tree"]
    sto_atom_id, _parents = tracker.register_parent_atom_instances(tree[0], tree[1], tree[1:])
    partial = _PartialAtomGraph(generative_graph, ensemble_creator._static_graph, source, tracker, sto_atom_id, rng)
    _new_id, success = partial.transition_graph(sto_atom_id, tree[0], rng)
    assert success
    open_sites = {(half_bond.atom_idx, float(half_bond.weight)) for half_bond in partial._open_half_bond_map[sto_atom_id]}
    assert sorted(weight for _atom, weight in open_sites) == [1.0, 3.0], f"unexpected basis of open sites: {open_sites}"

    draws = 400
    heavy = 0
    for seed in range(draws):
        trial = copy.deepcopy(partial)
        trial.propagate_graph(sto_atom_id, np.random.default_rng(seed), True)
        remaining = {(half_bond.atom_idx, float(half_bond.weight)) for half_bond in trial._open_half_bond_map[sto_atom_id]}
        (chosen,) = open_sites - remaining
        heavy += chosen[1] == 3.0
    frequency = heavy / draws
    # Binomial 3-sigma band around 3/4 at 400 draws is about +-0.065.
    assert abs(frequency - 0.75) < 0.07, f"heavy site chosen with frequency {frequency:.3f}, expected 0.75"


def test_promoted_site_keeps_its_descriptor_weight_and_owner_tag():
    """A finished nested instance's owner-level exit is promoted into the
    owner's pool as an ordinary propagation site: it keeps the descriptor
    weight of the inner atom it sits on (that is the weight it competes
    with), carries the owner's native parent tag so the prefer_parent tier
    ranks it like the owner's own sites, and its owner-level transition edges
    become propagation edges while the finished level's own propagation modes
    are dropped."""
    from g2rins.ensemble_creator import _PartialAtomGraph, _StochasticObjectTracker
    from g2rins.generative_graph import (
        _EDGE_STOCHASTIC_ID_NAME,
        _PROPAGATION_NAME,
        _TRANSITION_NAME,
    )

    smi = "{[] [<]NNNN{[>] [<]CCO[>];; [<]}|poisson(100)|[>], [<1]{[>] [<]CCO[>|2.0|];; [<]}|poisson(100)|[>]; C(O[>1])C(O[>1])CO[>1]; [<][H] []}|poisson(2000)|"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ensemble_creator = g2rins.G2rins.make(smi).get_graph_creator().get_ensemble_creator()
    generative_graph = ensemble_creator.generative_graph
    rng = np.random.default_rng(0)
    tracker = _StochasticObjectTracker(dict(enumerate(ensemble_creator._distributions)), rng)
    source = ensemble_creator._starting_node_idx[0]
    tree = generative_graph.nodes[source]["stochastic_id_tree"]
    owner_id, _parents = tracker.register_parent_atom_instances(tree[0], tree[1], tree[1:])
    partial = _PartialAtomGraph(generative_graph, ensemble_creator._static_graph, source, tracker, owner_id, rng)
    owner_gen = tree[0]
    # The initial fire enters one arm and registers its instance under the owner.
    arm_id, success = partial.transition_graph(owner_id, owner_gen, rng)
    assert success and arm_id != owner_id
    exits = [half_bond for half_bond in partial._open_half_bond_map[arm_id] if any(attr.get(_EDGE_STOCHASTIC_ID_NAME) == owner_gen for attr in half_bond._mode_attr_map.get(_TRANSITION_NAME, []))]
    assert len(exits) == 1, "the arm's frontier must carry exactly one owner-level exit"
    exit_weight = float(exits[0].weight)
    assert exit_weight == 2.0, "the exit sits on the inner atom carrying [>|2.0|]"
    owner_pool_before = list(partial._open_half_bond_map[owner_id])

    tracker.terminate(arm_id)
    assert partial.promote_level_transitions(arm_id, owner_id, owner_gen) == 1
    promoted = [half_bond for half_bond in partial._open_half_bond_map[owner_id] if half_bond not in owner_pool_before]
    assert len(promoted) == 1
    (site,) = promoted
    assert float(site.weight) == exit_weight
    assert site.parent == owner_pool_before[0].parent, "a promoted site must rank like the owner's own sites"
    assert site.has_mode_bonds(_PROPAGATION_NAME) and not site.has_mode_bonds(_TRANSITION_NAME)
    assert all(attr.get(_EDGE_STOCHASTIC_ID_NAME) == owner_gen for attr in site._mode_attr_map[_PROPAGATION_NAME]), "the finished level's own propagation modes are dropped"
    assert exits[0] not in partial._open_half_bond_map[arm_id]


def test_migrated_heavy_caps_are_priced_into_the_crossing():
    """Declared end groups whose custody ends in terminated descendants'
    buckets (side-chain ends of a nested stochastic object used as a repeat
    unit) must be PRICED by the owner's average-cap estimate as well as
    delivered by its terminate pass. The estimate used to scan only the
    owner's own bucket while termination fired the composed custody set, so
    heavy caps attached after the parking decision arrived unpriced: with Br
    in place of [H] on this string the realized outer mass overshot its
    target by ~20% systematically (with ~1 Da hydrogen caps the same bias is
    invisible). Only an object with a mass law stops on that estimate."""
    smi = _mass_law("{[] [<1]{[>1] [<1]CCCO[>2], [<2]CCO[>2]; ; [<2]}|poisson(200)|[>2]; {[] [<][Si](C)([>1])O[>]; O[>]; [<][H] [<1]}|poisson(1000)|[>1]; [<2]Br []}|poisson(2000)|")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ensemble_creator = g2rins.G2rins.make(smi).get_graph_creator().get_ensemble_creator()
    masses = []
    for seed in range(12):
        _reset_rngs(seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mol_graph, _units, _bonds, _seq, tracked, dist = ensemble_creator.sample_mol_graph(molecule_info=True)
        assert any(data.get("atomic_num") == 35 for _node, data in mol_graph.nodes(data=True)), f"seed {seed}: no Br cap delivered"
        outer_id = next(i for i, d in dist.items() if d == _mass_law("|poisson(2000.0)|"))
        masses.append(sum(tracked[outer_id]))
    mean_mass = sum(masses) / len(masses)
    assert mean_mass < 2000.0 * 1.12, f"unpriced caps: mean outer mass {mean_mass:.0f} systematically overshoots the 2000 Da target"
    assert mean_mass > 2000.0 * 0.85, f"mean outer mass {mean_mass:.0f} fell far below target"


def test_transition_bond_selection_is_level_aware():
    """The dead-end verdict of transition bond selection must be
    deterministic: _pop_random_bond filters candidates by the requested
    stochastic level BEFORE hierarchy selection and the weighted draw, so
    None means no bond in the bucket serves that level, and a served level is
    always found. It used to draw one bond from the max-hierarchy tier of ALL
    bonds and only then check the level — a single mismatched pick reported a
    false dead end (while a compatible bond sat in the bucket) that the
    sampler's truncation path treats as terminal for the whole molecule."""
    from g2rins.ensemble_creator import _PartialAtomGraph, _StochasticObjectTracker
    from g2rins.generative_graph import _EDGE_STOCHASTIC_ID_NAME, _TRANSITION_NAME

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ensemble_creator = g2rins.G2rins.make("C{[>][<]CC(C)[>];;[<]}|poisson(900)|[H]").get_graph_creator().get_ensemble_creator()
    generative_graph = ensemble_creator.generative_graph
    rng = np.random.default_rng(0)
    tracker = _StochasticObjectTracker(dict(enumerate(ensemble_creator._distributions)), rng)
    source = ensemble_creator._starting_node_idx[0]
    tree = generative_graph.nodes[source]["stochastic_id_tree"]
    sto_atom_id, _parents = tracker.register_parent_atom_instances(tree[0], tree[1], tree[1:])
    partial = _PartialAtomGraph(generative_graph, ensemble_creator._static_graph, source, tracker, sto_atom_id, rng)
    bucket = partial._open_half_bond_map[sto_atom_id]
    assert bucket

    # A level nothing serves: deterministic None, bucket untouched, no draw.
    before = list(bucket)
    bond, non_used = partial._pop_random_bond(bucket, sto_atom_id, 999, rng)
    assert bond is None and non_used == [] and bucket == before

    # A level that IS served must always be found.
    served_levels = {attr.get(_EDGE_STOCHASTIC_ID_NAME) for half_bond in bucket for attr in half_bond._mode_attr_map.get(_TRANSITION_NAME, [])}
    assert served_levels, "test string must expose at least one transition level"
    level = next(iter(served_levels))
    bond, _non_used = partial._pop_random_bond(bucket, sto_atom_id, level, rng)
    assert bond is not None
    assert any(attr.get(_EDGE_STOCHASTIC_ID_NAME) == level for attr in bond._mode_attr_map[_TRANSITION_NAME])


def test_charged_atom_tracked_mw_matches_rdkit():
    """Charged bracket atoms bind more/fewer hydrogens than the neutral
    default valence implies ([NH3+] realizes three, not one). The tracker's
    charge-aware inference must agree with the RDKit molecule; the charge-
    blind formula undercounted ~2 Da per cation, so charged chains overshot
    their target MW before should_terminate fired. Also guards the ancestor
    credit, which used an unclamped hydrogen term that subtracted phantom
    mass from parents of over-coordinated atoms."""
    smi = "{[] [<]CC([>])C[NH3+], [<]CC[>]; [>][H]; [<][H] []}|uniform(600, 900)|"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ensemble_creator = g2rins.G2rins.make(smi).get_graph_creator().get_ensemble_creator()
    _reset_rngs(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mol_graph, _units, _bonds, _seq, tracked, _dist = ensemble_creator.sample_mol_graph(molecule_info=True)
    mol = g2rins.mol_graph_to_rdkit_mol(mol_graph)
    Chem.SanitizeMol(mol)
    rdkit_mw = Descriptors.MolWt(mol)
    tracked_mw = sum(sum(v) for v in tracked.values())
    assert abs(rdkit_mw - tracked_mw) < 1.0, f"tracked {tracked_mw:.1f} vs RDKit {rdkit_mw:.1f}"


def test_counterion_tracked_mw_matches_rdkit():
    """Counterions ride along on association edges (bond_type 0): they add no
    valence (no phantom hydrogens on the ion or its site) but their mass
    belongs to the chain, so the tracked MW must still match RDKit."""
    smi = "{[] [<]CC([>])C[NH3+].[Cl-], [<]CC[>]; [>][H]; [<][H] []}|uniform(600, 900)|"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ensemble_creator = g2rins.G2rins.make(smi).get_graph_creator().get_ensemble_creator()
    _reset_rngs(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mol_graph, _units, _bonds, _seq, tracked, _dist = ensemble_creator.sample_mol_graph(molecule_info=True)
    mol = g2rins.mol_graph_to_rdkit_mol(mol_graph)
    Chem.SanitizeMol(mol)
    rdkit_mw = Descriptors.MolWt(mol)
    tracked_mw = sum(sum(v) for v in tracked.values())
    assert abs(rdkit_mw - tracked_mw) < 1.0, f"tracked {tracked_mw:.1f} vs RDKit {rdkit_mw:.1f}"


def test_hyperbranched_molecule_branches():
    """A sampled hyperbranched chain must contain many tri-substituted
    nitrogens (branch points), confirming the AB2 monomer branches."""
    smi = "{[] [<]CCN([>])[>]; [<][H]; O[>], [<][H] []}|poisson(2000.0)|"
    _reset_rngs(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mol_graph = g2rins.G2rins.make(smi).get_graph_creator().get_ensemble_creator().sample_mol_graph()
    mol = g2rins.mol_graph_to_rdkit_mol(mol_graph)
    Chem.SanitizeMol(mol)
    branch_points = sum(1 for atom in mol.GetAtoms() if atom.GetSymbol() == "N" and sum(1 for nb in atom.GetNeighbors() if nb.GetSymbol() == "C") >= 3)
    assert branch_points > 3, f"expected a branched network, found {branch_points} branch points"


# Stochastic object nested as a repeat unit inside another nested repeat unit
# (three levels). The outer level's continuation junction physically ends up
# in a terminated grandchild's bucket, which the single-bucket hand-off never
# reached: ~92% of chains starved below the outer target and were discarded
# as non-representative (and implicitly created intermediate instances lacked
# parent_map chains, mis-routing the continuation level).
TRIPLE_NESTED_SMI = "{[] [<]{[>] [<]CC[>], [<]{[>] [<]NN[>];; [<]}|poisson(100)|[>];; [<]}|poisson(300)|[>], [<]OO[>]; Cl[>]; [<][H] []}|poisson(1000)|"


def test_triple_nested_repeat_unit_does_not_starve():
    """Triple-nested SO-as-repeat-unit chains complete without discards, land
    on the outer target, and carry the outer declared Cl cap exactly once —
    even when the capped junction lives in a terminated grandchild's bucket
    rather than the finished child's own bucket."""
    # Every level holds the repeat units drawn for it, and those units weigh 32 to several
    # hundred g/mol, so single chains scatter widely (dispersity 1.3): 100 chains put the
    # mean within 60 g/mol of the target.
    n_samples = 100
    _reset_rngs(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ensemble_creator = g2rins.G2rins.make(TRIPLE_NESTED_SMI).get_graph_creator().get_ensemble_creator()
    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always")
        molecules = ensemble_creator.create_ensemble(
            n_samples=n_samples,
            output_format="mol_graph",
            max_number_of_discarded_chains=40,
        )
    assert molecules is not None and len(molecules) == n_samples
    discards = [w for w in caught_warnings if issubclass(w.category, DiscardedSamplingPaths)]
    assert not discards, f"starvation discards returned: {[str(w.message) for w in discards]}"
    rdkit_molecules = [g2rins.mol_graph_to_rdkit_mol(graph) for graph in molecules]
    weights = np.array([Descriptors.MolWt(m) for m in rdkit_molecules])
    mn = weights.mean()
    assert 800 <= mn <= 1200, f"Mn {mn:.0f} off the 1000 outer target"
    for i, mol in enumerate(rdkit_molecules):
        chlorine_count = sum(1 for atom in mol.GetAtoms() if atom.GetSymbol() == "Cl")
        assert chlorine_count == 1, f"chain {i}: expected exactly 1 outer Cl cap, found {chlorine_count}"


def test_so_repeat_unit_keeps_outer_end_groups():
    """SO-as-repeat-unit strings keep the OUTER declared end group: the Cl cap
    rides a junction bond parked in the inner instance's bucket, which a
    single-bucket termination scan silently dropped on ~90% of chains. Pinned
    with visible-atom caps because [H] caps hide the loss behind implicit
    hydrogens."""
    smi = "{[] [<]CC[>], [<]{[>] [<]NN([>1])N[>];; [<1]Br [<]}|poisson(400)|[>]; O[>]; [<]Cl []}|gauss(2000,300)|"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ensemble_creator = g2rins.G2rins.make(smi).get_graph_creator().get_ensemble_creator()
    for seed in SEEDS:
        _reset_rngs(seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mol_graph = ensemble_creator.sample_mol_graph()
        mol = g2rins.mol_graph_to_rdkit_mol(mol_graph)
        Chem.SanitizeMol(mol)
        chlorine_count = sum(1 for atom in mol.GetAtoms() if atom.GetSymbol() == "Cl")
        bromine_count = sum(1 for atom in mol.GetAtoms() if atom.GetSymbol() == "Br")
        assert chlorine_count == 1, f"seed {seed}: expected exactly 1 outer Cl cap, found {chlorine_count}"
        assert bromine_count >= 1, f"seed {seed}: expected global-level Br caps, found none"


def test_multifunctional_initiator_grown_arms_get_caps():
    """Both grown arms of a difunctional initiator end in the declared [H]
    cap, counted as explicit H NODES in the mol graph (SMILES and MolWt are
    blind to a lost cap: it is one implicit hydrogen), even when an arm's
    terminal bond sits parked in a terminated nested instance's bucket at
    root termination, and even when it reaches the root through a
    transition-conversion hand-off — that path used to rebuild the converted
    copy without its termination modes, shedding the cap permanently. Chains
    whose initiator port never grew are skipped: initiator ports carry no
    termination edges, which is the one remaining gap."""
    smi = "{[] [<]PP[>], [<]{[>] [<]{[>] [<]CC[>], [<]{[>] [<]NN[>];; [<]}|poisson(100)|[>];; [<]}|poisson(300)|[>], [<]OO[>]; ;[<]}|poisson(1000)|[>]; O([>])[>]; [<][H] []}|poisson(4000)|"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ensemble_creator = g2rins.G2rins.make(smi).get_graph_creator().get_ensemble_creator()
    unit_labels = g2rins.derive_unit_labels(ensemble_creator._generative_graph).unit_id
    central = [n for n, d in ensemble_creator._generative_graph.nodes(data=True) if d.get("atomic_num") == 8 and unit_labels[n] == "I0"]
    assert len(central) == 1, f"expected one difunctional initiator oxygen, found {len(central)}"
    central_origin = str(central[0])
    for seed in range(16):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mol_graph = ensemble_creator.sample_mol_graph(rng=np.random.default_rng(seed))
        central_nodes = [n for n, d in mol_graph.nodes(data=True) if str(d.get("origin_idx")) == central_origin]
        assert len(central_nodes) == 1
        if mol_graph.degree(central_nodes[0]) < 2:
            continue
        h_caps = sum(1 for _node, data in mol_graph.nodes(data=True) if data.get("atomic_num") == 1)
        assert h_caps == 2, f"seed {seed}: both arms grew but only {h_caps} [H] cap(s) landed"


def test_side_port_caps_via_terminal_bond_connector_lists():
    """Terminal bond connector lists ([<]|[<1] inside, [>]|[>1] outside)
    expose an inner unit's side port to the outer level, where the
    outer-declared [<1]F caps it as a post-polymerization modification:
    every NN unit must carry exactly one F, on top of the ordinary Cl/Br
    chain ends, and the F mass rides on top of the level targets. The caps
    travel on bonds whose only mode is outer-level termination — the
    termination sweep used to destroy those silently when the inner block
    finalized (0 caps ever delivered at 399c8d2)."""
    smi = "{[] [<]CC[>], [<]{[>] [<]NN([>1])[>];; [<]|[<1]}|poisson(100)|[>]|[>1]; [>]Cl; [<]Br, [<1]F []}|poisson(400)|"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ensemble_creator = g2rins.G2rins.make(smi).get_graph_creator().get_ensemble_creator()
    with_side_ports = 0
    for seed in range(8):
        _reset_rngs(seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mol_graph = ensemble_creator.sample_mol_graph()
        mol = g2rins.mol_graph_to_rdkit_mol(mol_graph)
        Chem.SanitizeMol(mol)
        counts = {symbol: sum(1 for atom in mol.GetAtoms() if atom.GetSymbol() == symbol) for symbol in ("N", "F", "Cl", "Br")}
        # The outer count law draws a handful of repeat units, each a plain CC or the nested
        # block: a short chain can hold no nested block and then has no side port to cap.
        with_side_ports += counts["N"] > 0
        assert counts["N"] % 2 == 0, f"seed {seed}: expected whole NN units, found {counts['N']} nitrogens"
        assert counts["F"] == counts["N"] // 2, f"seed {seed}: {counts['N'] // 2} NN side ports but {counts['F']} F cap(s)"
        assert counts["Cl"] == 1, f"seed {seed}: expected exactly 1 outer Cl cap, found {counts['Cl']}"
        assert counts["Br"] == 1, f"seed {seed}: expected exactly 1 outer Br cap, found {counts['Br']}"
    assert with_side_ports >= 5, f"only {with_side_ports} of 8 chains held a nested block"


def test_negative_target_draw_still_terminates():
    """A high-dispersity gauss target can draw negative; storing that draw like
    the negative no-target sentinel disables crossing checks and grows forever.
    The draw must be re-conditioned on a positive target and remain bounded."""
    smi = "{[] [<]CC[>]; C[>]; [<][H] []}|gauss(50, 500)|"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ensemble_creator = g2rins.G2rins.make(smi).get_graph_creator().get_ensemble_creator()
        for seed in range(20):
            mol_graph = ensemble_creator.sample_mol_graph(rng=np.random.default_rng(seed))
            assert mol_graph.number_of_nodes() < 10_000, f"seed {seed}: runaway chain"


def test_create_ensemble_json_file(tmp_path):
    """The json_file export must be strict JSON (no NaN/numpy leakage) with the
    documented layout: {string, format, graph, ensemble}, derived unit/bond
    labels injected into the graph nodes, canonical unit entries with numbered
    P-SMILES stars and static unit subgraphs, undirected bond records pairing
    endpoint labels with generative-graph node ids, chains capped by
    json_max_chains while statistics keep every sampled chain."""
    import json

    smi = "{[] [<]CC([>])c1ccccc1; CO[>]; [<][H] []}|gauss(1000, 45)|"
    path = tmp_path / "ensemble.json"
    _reset_rngs(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ensemble_creator = g2rins.G2rins.make(smi).get_graph_creator().get_ensemble_creator()
        chains = ensemble_creator.create_ensemble(3, output_format="smiles", json_file=str(path), json_max_chains=2)

    # json_file alone keeps the plain return shape.
    assert isinstance(chains, list) and len(chains) == 3

    def _reject_constant(name):
        raise AssertionError(f"non-strict JSON constant {name} in export")

    data = json.loads(path.read_text(), parse_constant=_reject_constant)

    assert list(data) == ["string", "format", "graph", "ensemble"]
    # The string is the regenerated canonical text, not the verbatim input.
    assert data["string"].startswith("{[] [<]CC([>])c1ccccc1;")
    assert data["format"]["version"] == 2
    assert data["format"]["derived_node_fields"] == ["unit_id", "bond_id"]
    assert data["format"]["chain_format"] == "smiles"

    labels = g2rins.derive_unit_labels(ensemble_creator._generative_graph)
    for node_dict in data["graph"]["nodes"]:
        assert node_dict["unit_id"] == labels.unit_id[node_dict["id"]]
        assert node_dict.get("bond_id") == labels.bond_id.get(node_dict["id"])

    ensemble = data["ensemble"]
    assert list(ensemble) == ["units", "chains", "bonds", "mol_weights", "distributions", "sequences"]

    assert len(ensemble["chains"]) == 2, "json_max_chains caps the stored chains"
    assert ensemble["chains"] == chains[:2]
    # Statistics always cover ALL sampled chains (one gauss instance per chain).
    assert all(len(mw_list) == 3 for mw_list in ensemble["mol_weights"].values())
    assert len(ensemble["sequences"]) == 3

    assert set(ensemble["units"]) == {"I0", "R0", "T0"}
    for unit_id, info in ensemble["units"].items():
        assert list(info) == ["psmiles", "g2rins", "subgraph", "count"]
        assert "[*:1]" in info["psmiles"]
        assert info["g2rins"] and info["count"] > 0
        # The subgraph is the unit's static piece of the generative graph:
        # the same node ids, static edges only, unit_id (only) on its nodes.
        subgraph_ids = {node_dict["id"] for node_dict in info["subgraph"]["nodes"]}
        assert subgraph_ids == {node for node, uid in labels.unit_id.items() if uid == unit_id}
        assert all(node_dict["unit_id"] == unit_id and "bond_id" not in node_dict for node_dict in info["subgraph"]["nodes"])
        # Exactly the template's static edges among the unit's nodes, with
        # their keys and data, and the template's node data plus unit_id.
        template = ensemble_creator._generative_graph
        expected_edges = {(u, v, key): data for u, v, key, data in template.edges(keys=True, data=True) if u in subgraph_ids and v in subgraph_ids and data["static"]}
        stored_edges = {(edge["source"], edge["target"], edge["key"]): edge for edge in info["subgraph"]["edges"]}
        assert set(stored_edges) == set(expected_edges)
        assert expected_edges or len(subgraph_ids) == 1
        for edge_key, expected in expected_edges.items():
            assert {name: value for name, value in stored_edges[edge_key].items() if name not in ("source", "target", "key")} == expected
        for node_dict in info["subgraph"]["nodes"]:
            assert {name: value for name, value in node_dict.items() if name != "id"} == {**template.nodes[node_dict["id"]], "unit_id": unit_id}
    assert "[*:2]" in ensemble["units"]["R0"]["psmiles"], "repeat unit carries two numbered stars"

    for record in ensemble["bonds"]:
        assert list(record) == ["labels", "nodes", "count"] and record["count"] > 0
        for endpoint, node_id in zip(record["labels"], record["nodes"], strict=True):
            unit_id, bond_id = endpoint.rsplit(".", 1)
            assert unit_id in ensemble["units"] and int(bond_id) >= 1
            # nodes are aligned with labels: both name the same connection atom.
            assert labels.unit_id[node_id] == unit_id
            assert labels.bond_id[node_id] == int(bond_id)
    linkages = {tuple(record["labels"]) for record in ensemble["bonds"]}
    assert ("I0.1", "R0.1") in linkages and ("R0.2", "T0.1") in linkages


def test_create_ensemble_json_file_mol_graph_chains(tmp_path):
    """With output_format="mol_graph" the file's chains follow the caller's
    format as node-link graph dicts (picking the format is picking the file
    size); sequences are written as SMILES regardless."""
    import json

    import networkx as nx

    smi = "{[] [<]CC([>])c1ccccc1; CO[>]; [<][H] []}|gauss(1000, 45)|"
    path = tmp_path / "ensemble_graphs.json"
    _reset_rngs(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ensemble_creator = g2rins.G2rins.make(smi).get_graph_creator().get_ensemble_creator()
        chains = ensemble_creator.create_ensemble(2, output_format="mol_graph", json_file=str(path))

    data = json.loads(path.read_text())
    assert data["format"]["chain_format"] == "mol_graph"
    stored_chains = data["ensemble"]["chains"]
    assert len(stored_chains) == 2
    # The file also writes the two halves of an atom's name.
    node_keys = ["id", "atomic_num", "is_connector_placeholder", "aromatic", "charge", "num_explicit_h", "chiral", "isotope", "origin_idx", "unit_index", "unit_atom", "chiral_neighbors"]
    edge_keys = ["source", "target", "bond_type", "aromatic", "cis_trans_mark", "cis_trans_from"]
    for chain_data, chain_graph in zip(stored_chains, chains, strict=True):
        # The file carries the atom and bond attributes plus the template
        # provenance, in a fixed key order, and no sampler bookkeeping.
        assert all(list(node) == node_keys for node in chain_data["nodes"])
        assert all(list(edge) == edge_keys for edge in chain_data["edges"])
        restored = nx.node_link_graph(chain_data, edges="edges")
        assert set(restored.nodes) == set(chain_graph.nodes)
        assert {frozenset(edge) for edge in restored.edges} == {frozenset(edge) for edge in chain_graph.edges}
        for node, attributes in restored.nodes(data=True):
            # The two stereo references are written for every atom and bond, null where there is none.
            assert attributes == {key: chain_graph.nodes[node].get(key) for key in node_keys[1:]}
        for u, v, attributes in restored.edges(data=True):
            assert attributes == {key: chain_graph.edges[u, v].get(key) for key in edge_keys[2:]}
    for chain_sequences in data["ensemble"]["sequences"]:
        for sequence in chain_sequences:
            assert sequence and all(isinstance(unit, str) for unit in sequence)


def test_json_file_records_the_distributions_the_chains_were_drawn_from(tmp_path):
    """The ensemble creator reads the distributions when it is built. The graph it saves must carry
    those same distributions, also when the caller's graph is edited in place afterwards."""
    import json

    smi = "{[] [<]CCO[>]; CO[>]; [<][H] []}|gauss(600, 50)|"
    generative_graph = g2rins.G2rins.make(smi).get_graph_creator().get_generative_graph()
    ensemble_creator = g2rins.EnsembleCreator(generative_graph)
    vector = generative_graph.nodes[next(iter(generative_graph.nodes))]["molecular_weight_distribution"][0]
    vector[vector.index(600.0)] = 3000.0

    path = tmp_path / "ensemble.json"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ensemble_creator.create_ensemble(8, output_format="smiles", seed=3, json_file=str(path))
    data = json.loads(path.read_text())

    assert data["ensemble"]["distributions"] == {"0": "|gauss(600.0, 50.0)|"}
    for node_dict in data["graph"]["nodes"]:
        saved = g2rins.StochasticDistribution.from_serial_vector(list(node_dict["molecular_weight_distribution"][0]))
        assert saved.generate_string(True) == "|gauss(600.0, 50.0)|"


def test_missing_distribution_attribute_is_named():
    smi = "{[] [<]CCO[>]; CO[>]; [<][H] []}|gauss(600, 50)|"
    generative_graph = g2rins.G2rins.make(smi).get_graph_creator().get_generative_graph()
    for _node, data in generative_graph.nodes(data=True):
        del data["molecular_weight_distribution"]
    with pytest.raises(KeyError, match="molecular_weight_distribution"):
        g2rins.EnsembleCreator(generative_graph)


def test_generative_graph_and_ensemble_share_node_ids():
    """Node ids are UUIDs minted per GraphCreator, so a generative graph and an
    ensemble only correspond when both come from ONE held creator (or when the
    ensemble creator is built directly from the graph in hand)."""
    g2rins_object = g2rins.G2rins.make("{[] [<]CC([>])c1ccccc1; [>][H]; [<][H] []}|gauss(1000, 45)|")

    graph_creator = g2rins_object.get_graph_creator()
    generative_graph = graph_creator.get_generative_graph()
    ensemble_creator = graph_creator.get_ensemble_creator()

    molecule = ensemble_creator.sample_mol_graph(rng=np.random.default_rng(0))
    origins = {str(data["origin_idx"]) for _node, data in molecule.nodes(data=True) if "origin_idx" in data}

    assert origins, "sampled atoms must carry origin_idx back to the generative graph"
    assert origins <= {str(node) for node in generative_graph.nodes}
    assert origins <= {str(node) for node in ensemble_creator.generative_graph.nodes}

    # By-construction path: an EnsembleCreator built from the graph in hand shares its ids.
    direct = g2rins.EnsembleCreator(generative_graph)
    direct_molecule = direct.sample_mol_graph(rng=np.random.default_rng(0))
    direct_origins = {str(data["origin_idx"]) for _node, data in direct_molecule.nodes(data=True) if "origin_idx" in data}
    assert direct_origins <= {str(node) for node in generative_graph.nodes}


# --- forced exits: literal text after a nested object is delivered on every instance ---------------

_FORCED_EXIT_DELIVERY_CASES = [
    pytest.param("{[] [<]CC({[<] [<]NN[>];; [>]}|poisson(80)|Br)C[>]; C[>]; [<][H] []}|poisson(2000)|", "|poisson(80.0)|", 35, id="one-block-per-unit"),
    pytest.param("{[] [<]CC({[<] [<]NN[>];; [>]}|poisson(80)|Br)C({[<] [<]NN[>];; [>]}|poisson(80)|Br)C[>]; C[>]; [<][H] []}|poisson(2000)|", "|poisson(80.0)|", 35, id="two-blocks-per-unit"),
    pytest.param("{[] [<]CC({[<] [<]NN[>];; [>]}|poisson(80)|CCS[>1])C[>]; C[>]; [<][H], [<1][H] []}|poisson(2000)|", "|poisson(80.0)|", 16, id="tail-with-port"),
]


def _count_atoms(mol_graph, atomic_num):
    return sum(1 for _node, data in mol_graph.nodes(data=True) if data.get("atomic_num") == atomic_num)


@_BOTH_STOPS
@pytest.mark.parametrize(("text", "distribution", "tail_atomic_num"), _FORCED_EXIT_DELIVERY_CASES)
def test_forced_exits_deliver_one_tail_per_realized_instance(text, distribution, tail_atomic_num, law):
    """The literal fragment after a nested object (a terminator, or the atoms
    before a port) is delivered exactly once per realized instance, parked
    owners included: it fires at the instance's finalization, not by draw."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ensemble_creator = g2rins.G2rins.make(law(text)).get_graph_creator().get_ensemble_creator()
    for seed in range(12):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mol_graph, _units, _bonds, _sequences, tracked, dist = ensemble_creator.sample_mol_graph(molecule_info=True, rng=np.random.default_rng(seed))
        instances = sum(len(tracked[gen_id]) for gen_id, text_of in dist.items() if text_of == law(distribution))
        assert instances > 0, f"seed {seed}: no nested instance realized"
        assert _count_atoms(mol_graph, tail_atomic_num) == instances, f"seed {seed}: {instances} instances but {_count_atoms(mol_graph, tail_atomic_num)} tail(s)"


@pytest.mark.parametrize("termination_flag", [0, 1])
def test_forced_exits_are_delivered_under_every_termination_flag(termination_flag):
    """A forced exit fires at finalization whatever rounding the owner is told to adopt.
    Only an owner that stops on its mass rounds."""
    text = _mass_law("{[] [<]CC({[<] [<]NN[>];; [>]}|poisson(80)|Br)C[>]; C[>]; [<][H] []}|poisson(2000)|")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ensemble_creator = g2rins.G2rins.make(text).get_graph_creator().get_ensemble_creator()
    for seed in range(4):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mol_graph, _units, _bonds, _sequences, tracked, dist = ensemble_creator.sample_mol_graph(molecule_info=True, rng=np.random.default_rng(seed), termination_flag=termination_flag)
        instances = sum(len(tracked[gen_id]) for gen_id, text_of in dist.items() if text_of == _mass_law("|poisson(80.0)|"))
        assert instances > 0 and _count_atoms(mol_graph, 35) == instances, f"seed {seed}: {instances} instances but {_count_atoms(mol_graph, 35)} tail(s)"


def test_series_join_grows_the_second_block_on_every_first_block():
    """Two nested objects in series inside one unit: the join is a forced exit
    of the first, so the second is registered and grown at every first-block
    finalization, and its own tail follows it. Before, the join was stamped
    at the first block's own level and never fired."""
    from g2rins import ensemble_creator as ensemble_module

    text = "{[] [<]CC({[<] [<]NN[>];; [>]}|poisson(80)|{[<] [<]CO[>];; [>]}|poisson(80)|Br)C[>]; C[>]; [<][H] []}|poisson(2000)|"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ensemble_creator = g2rins.G2rins.make(text).get_graph_creator().get_ensemble_creator()
    for seed in range(12):
        ensemble_module._DECISION_TRACE = []
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                mol_graph, _units, _bonds, _sequences, tracked, dist = ensemble_creator.sample_mol_graph(molecule_info=True, rng=np.random.default_rng(seed))
            trace = ensemble_module._DECISION_TRACE
        finally:
            ensemble_module._DECISION_TRACE = None
        first, second = sorted(gen_id for gen_id, text_of in dist.items() if text_of == "|poisson(80.0)|")
        assert len(tracked[first]) > 0
        assert len(tracked[second]) == len(tracked[first]), f"seed {seed}: {len(tracked[first])} first blocks, {len(tracked[second])} second blocks"
        assert _count_atoms(mol_graph, 35) == len(tracked[second])
        # one forced fire per first block (the join) and per second block (the
        # tail); an owner that rolls back to its undershoot state discards a
        # grown unit together with the fires that unit recorded, so the trace
        # can hold more fires than the molecule realized, never fewer
        assert sum(1 for record in trace if record["kind"] == "forced_exit") >= len(tracked[first]) + len(tracked[second])


def test_forced_exits_fire_at_every_nesting_depth():
    text = "{[] [<]CC({[<] [<]NN({[<] [<]OO[>];; [>]}|poisson(40)|Cl)[>];; [>]}|poisson(80)|Br)C[>]; C[>]; [<][H] []}|poisson(2000)|"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ensemble_creator = g2rins.G2rins.make(text).get_graph_creator().get_ensemble_creator()
    for seed in range(8):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mol_graph, _units, _bonds, _sequences, tracked, dist = ensemble_creator.sample_mol_graph(molecule_info=True, rng=np.random.default_rng(seed))
        outer = next(gen_id for gen_id, text_of in dist.items() if text_of == "|poisson(80.0)|")
        inner = next(gen_id for gen_id, text_of in dist.items() if text_of == "|poisson(40.0)|")
        assert _count_atoms(mol_graph, 35) == len(tracked[outer]), f"seed {seed}"
        assert _count_atoms(mol_graph, 17) == len(tracked[inner]), f"seed {seed}"


def test_forced_exit_is_never_drawn_and_fires_at_finalization():
    """A forced exit is not an owner-level draw and not a cap candidate; it
    fires from the finalized instance's bucket into the owner instance."""
    from g2rins.ensemble_creator import _PartialAtomGraph, _StochasticObjectTracker

    text = "{[] [<]CC({[<] [<]NN[>];; [>]}|poisson(80)|Br)C[>]; C[>]; [<][H] []}|poisson(2000)|"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ensemble_creator = g2rins.G2rins.make(text).get_graph_creator().get_ensemble_creator()
    generative_graph = ensemble_creator.generative_graph
    rng = np.random.default_rng(0)
    tracker = _StochasticObjectTracker(dict(enumerate(ensemble_creator._distributions)), rng)
    source = next(node for node, data in generative_graph.nodes(data=True) if data["atomic_num"] == 7)
    tree = generative_graph.nodes[source]["stochastic_id_tree"]
    sto_atom_id, parents = tracker.register_parent_atom_instances(tree[0], tree[1], tree[1:])
    partial = _PartialAtomGraph(generative_graph, ensemble_creator._static_graph, source, tracker, sto_atom_id, rng)
    bucket = partial._open_half_bond_map[sto_atom_id]
    forced = [half_bond for half_bond in bucket if any(attr.get("transition_role") == int(g2rins.TransitionRole.FORCED_EXIT) for attr in half_bond._mode_attr_map.get("transition_weight", []))]
    assert len(forced) == 1
    owner_gen_id = tree[1]
    chosen, _unused = partial._pop_random_bond(list(bucket), sto_atom_id, owner_gen_id, rng)
    assert chosen is None
    assert partial._transition_blocks_termination(forced[0], tree[0])
    assert partial._transition_blocks_termination(forced[0], owner_gen_id)

    tracker.terminate(sto_atom_id)
    assert partial.fire_forced_exits(sto_atom_id, rng) == 1
    assert forced[0] not in partial._open_half_bond_map[sto_atom_id]
    assert _count_atoms(partial.atom_graph, 35) == 1
    owner = parents[-1]
    assert not tracker.is_terminated(owner)
    assert partial.fire_forced_exits(sto_atom_id, rng) == 0


# --- forced exits: the receiving level decides only once its subtree is quiet ---------------------

_FORCED_EXIT_MASS_CASES = [
    pytest.param("{[] [<]CC({[<] [<]NN[>];; [>]}|poisson(80)|Br)C({[<] [<]NN[>];; [>]}|poisson(80)|Br)C[>]; C[>]; [<][H] []}|poisson(2000)|", 2000.0, id="two-blocks-per-unit"),
    pytest.param("{[] [<]CC({[<] [<]NN[>];; [>]}|poisson(80)|{[<] [<]CO[>];; [>]}|poisson(80)|Br)C[>]; C[>]; [<][H] []}|poisson(2000)|", 2000.0, id="series-blocks"),
    pytest.param("{[] [<]CC({[<] [<]NN[>];; [>]}|poisson(80)|CCS[>1])C[>]; C[>]; [<][H], [<1][H] []}|poisson(2000)|", 2000.0, id="tail-with-port"),
    pytest.param("{[] [<]CC({[<] [>]CC([>1])[<];; [<][H] [<1]}|poisson(200)|Br)C[>]; C[>]; [<][H] []}|poisson(2000)|", 2000.0, id="one-tail-per-inner-unit"),
    pytest.param(
        "{[] [<]CC({[<] [<]NN[>];; [>]}|poisson(60)|{[<] [<]OO[>];; [>]}|poisson(60)|{[<] [<]SS[>], [<]CC[>], [<]OC[>];; [>]}|poisson(400)|Br)C[>]; C[>]; [<][H] []}|poisson(2000)|",
        2000.0,
        id="joined-copolymer-block",
    ),
    pytest.param("{[] [<]CC({[<] [<]NN[>];; [>]}|poisson(80)|CC{[<] [<]OO[>];; [>]}|poisson(80)|Br)C[>]; C[>]; [<][H] []}|poisson(2000)|", 2000.0, id="nested-object-in-tail"),
    pytest.param(
        "{[] [<]CC({[<] [<]NN[>];; [>]}|poisson(500)|{[<] [<]OO[>];; [>]}|poisson(500)|{[<] [<]SS[>];; [>]}|poisson(500)|Br)C[>]; C[>]; [<][H] []}|poisson(4000)|",
        4000.0,
        id="three-blocks-in-series",
    ),
    pytest.param(
        "{[] [<]CC({[<] [<]NN[>];; [>]}|poisson(80)|{[>] [<]{[>] [<]OO[>];; [<]}|poisson(60)|[>];; [<]}|poisson(300)|Br)C[>]; C[>]; [<][H] []}|poisson(1000)|",
        1000.0,
        id="join-into-a-block-of-blocks",
    ),
]


@_BOTH_STOPS
@pytest.mark.parametrize(("text", "target"), _FORCED_EXIT_MASS_CASES)
def test_forced_exit_mass_keeps_the_owner_on_target(text, target, law):
    """An owner decides its termination only once its subtree is quiet, so
    whatever its unit delivers through forced exits (a tail, one port per
    inner unit, a joined block and its own tail) is realized before the
    decision: the mean realized mass stays within a few percent of the target
    without any estimate of what the subtree still owes, and every decision
    finds its undershoot boundary. Deciding early on a projection biased these
    strings by +4 % to +14 % (tails unpriced or under-priced) and by -42 % (a
    joined copolymer block priced once per repeat unit). Chains whose deciding
    step is a large fraction of the target sit on a coarse mass lattice (about
    1600 or 2400 Da for the one-tail-per-inner-unit string), so the band is
    the wider of 4 % and 3.5 standard errors of the sample mean. An owner with
    a count law keeps its mean mass through the bound repeat-unit mass, which
    holds everything a unit delivers through forced exits."""
    from g2rins.exception import UndershootSnapshotMissed

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ensemble_creator = g2rins.G2rins.make(law(text)).get_graph_creator().get_ensemble_creator()
    masses = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for seed in range(40):
            mol_graph = ensemble_creator.sample_mol_graph(rng=np.random.default_rng(seed))
            masses.append(Descriptors.MolWt(g2rins.mol_graph_to_rdkit_mol(mol_graph)))
    assert not any(issubclass(w.category, UndershootSnapshotMissed) for w in caught), "a termination decision found no undershoot boundary"
    mean = sum(masses) / len(masses)
    standard_error = np.std(masses, ddof=1) / np.sqrt(len(masses))
    assert abs(mean - target) < max(0.04 * target, 3.5 * standard_error), f"mean realized mass {mean:.1f} (standard error {standard_error:.1f}) for a {target:.0f} target"


@_BOTH_STOPS
def test_owner_decides_only_once_its_subtree_is_quiet(law):
    """The root's termination decision is evaluated only while no nested
    instance is live: every nested instance that grew before a root crossing
    record was finalized before it. Deciding while a child is still growing
    would need an estimate of what the child owes the root."""
    from g2rins import ensemble_creator as ensemble_module

    text = law("{[] [<]CC({[<] [<]NN[>];; [>]}|poisson(400)|[H])C[>]; C[>]; [<][H] []}|poisson(2000)|")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ensemble_creator = g2rins.G2rins.make(text).get_graph_creator().get_ensemble_creator()
    for seed in range(3):
        ensemble_module._DECISION_TRACE = []
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ensemble_creator.sample_mol_graph(rng=np.random.default_rng(seed))
            trace = ensemble_module._DECISION_TRACE
        finally:
            ensemble_module._DECISION_TRACE = None
        root_crossings = [k for k, record in enumerate(trace) if record["kind"] == "crossing" and record["gen"] == 0]
        assert root_crossings, f"seed {seed}: the root never decided"
        for k in root_crossings:
            root = trace[k]["id"]
            grown = {record["active"] for record in trace[:k] if record["kind"] == "grow" and record["active"] != root}
            finalized = {record["id"] for record in trace[:k] if record["kind"] == "finalize"}
            assert grown, f"seed {seed}: no nested instance grew before the root decided"
            assert grown <= finalized, f"seed {seed}: the root decided while {sorted(grown - finalized)} were still live"


def test_forced_join_draws_its_first_unit_by_molar_amount():
    """A join into a copolymer block draws the block's first unit like every
    other transition target, by transition weight times the unit's molar
    amount: a unit declared with amount 0 is never entered (it used to be
    drawn by transition weight alone, so the forbidden unit started half of
    the joined blocks)."""
    text = "{[] [<]CC({[<] [<]NN[>];; [>]}|poisson(80)|{[<] [<]CO[>]|0|, [<]CS[>]|1|;; [>]}|poisson(80)|Br)C[>]; C[>]; [<][H] []}|poisson(2000)|"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ensemble_creator = g2rins.G2rins.make(text).get_graph_creator().get_ensemble_creator()
    for seed in range(6):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mol_graph, _units, _bonds, _sequences, tracked, dist = ensemble_creator.sample_mol_graph(molecule_info=True, rng=np.random.default_rng(seed))
        first, second = sorted(gen_id for gen_id, text_of in dist.items() if text_of == "|poisson(80.0)|")
        assert len(tracked[second]) == len(tracked[first]) > 0, f"seed {seed}: joins not delivered"
        assert _count_atoms(mol_graph, 8) == 0, f"seed {seed}: a unit with molar amount 0 was entered"
        assert _count_atoms(mol_graph, 16) >= len(tracked[second]), f"seed {seed}: joined blocks without their allowed unit"


_BLOCK_OF_BLOCKS_JOIN = "{[] [<]CC({[<] [<]NN[>];; [>]}|poisson(80)|{[>] [<]{[>] [<]OO[>];; [<]}|poisson(60)|[>];; [<]}|poisson(300)|Br)C[>]; C[>]; [<][H] []}|poisson(1000)|"
_BLOCK_OF_BLOCKS_ENTRY = "{[] [<]CC({[>] [<]{[>] [<]OO[>];; [<]}|poisson(60)|[>];; [<]}|poisson(300)|Br)C[>]; C[>]; [<][H] []}|poisson(1000)|"


def _pendant_carriers(ensemble_creator):
    """Template ids of the root-level atoms whose forced entry starts a pendant."""
    graph = ensemble_creator.generative_graph
    return {str(u) for u, _v, data in graph.edges(data=True) if data["transition_role"] == int(g2rins.TransitionRole.FORCED_ENTRY) and graph.nodes[u]["stochastic_id_tree"][0] == 0}


@pytest.mark.parametrize("text", [pytest.param(_BLOCK_OF_BLOCKS_JOIN, id="join"), pytest.param(_BLOCK_OF_BLOCKS_ENTRY, id="entry")])
def test_blocks_of_blocks_are_built_on_every_pendant(text):
    """A pendant block whose repeat unit is itself a nested block is built on every backbone
    unit, holding at least one inner block. Entered from the backbone's own text, the entry
    lands two levels down and was never fired, so the pendant was silently missing; joined
    to a first block, the join was read as that block's own propagation, so every step of it
    could jump into the inner block."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ensemble_creator = g2rins.G2rins.make(text).get_graph_creator().get_ensemble_creator()
    carriers = _pendant_carriers(ensemble_creator)
    for seed in range(12):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mol_graph, _units, _bonds, _sequences, tracked, dist = ensemble_creator.sample_mol_graph(molecule_info=True, rng=np.random.default_rng(seed))
        instances = {text_of: len(tracked.get(gen_id, [])) for gen_id, text_of in dist.items()}
        pendants = sum(1 for _node, data in mol_graph.nodes(data=True) if str(data.get("origin_idx")) in carriers)
        outer = instances["|poisson(300.0)|"]
        assert outer == pendants > 0, f"seed {seed}: {pendants} pendant-carrying units but {outer} outer blocks"
        assert instances["|poisson(60.0)|"] >= outer, f"seed {seed}: an outer block without an inner block"
        if "|poisson(80.0)|" in instances:
            assert instances["|poisson(80.0)|"] == outer, f"seed {seed}: {instances['|poisson(80.0)|']} first blocks but {outer} joined blocks"


_BLOCK_OF_BLOCKS_THREE_LEVELS = "{[] [<]CC({[>] [<]{[>] [<]{[>] [<]OO[>];; [<]}|poisson(40)|[>];; [<]}|poisson(120)|[>];; [<]}|poisson(300)|Br)C[>]; C[>]; [<][H] []}|poisson(1000)|"


@pytest.mark.parametrize(
    ("text", "inner"),
    [
        pytest.param(_BLOCK_OF_BLOCKS_JOIN, "|poisson(60.0)|", id="join"),
        pytest.param(_BLOCK_OF_BLOCKS_ENTRY, "|poisson(60.0)|", id="entry"),
        pytest.param(_BLOCK_OF_BLOCKS_THREE_LEVELS, "|poisson(120.0)|", id="three-levels"),
    ],
)
def test_tail_after_a_block_of_blocks_fires_when_the_outer_block_finalizes(text, inner):
    """The literal text after a block whose repeat unit ends with a nested block leaves both
    blocks at once: a forced exit owed by the outer block, delivered exactly once per outer
    block, after its last inner block. It was a stochastic transition of the enclosing level,
    lost whenever that level stopped first; firing it when an inner block finalizes would have
    consumed the site the outer block continues from, one inner block per outer block."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ensemble_creator = g2rins.G2rins.make(text).get_graph_creator().get_ensemble_creator()
    outer_total = inner_total = 0
    for seed in range(12):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mol_graph, _units, _bonds, _sequences, tracked, dist = ensemble_creator.sample_mol_graph(molecule_info=True, rng=np.random.default_rng(seed))
        instances = {text_of: len(tracked.get(gen_id, [])) for gen_id, text_of in dist.items()}
        outer = instances["|poisson(300.0)|"]
        assert outer > 0 and _count_atoms(mol_graph, 35) == outer, f"seed {seed}: {outer} outer blocks but {_count_atoms(mol_graph, 35)} tail(s)"
        outer_total += outer
        inner_total += instances[inner]
    assert inner_total >= 2 * outer_total, f"{inner_total} inner blocks in {outer_total} outer blocks"


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("{[] [<]CC({[>] [<]{[>] [<]OO[>];; [<]}|poisson(60)|[>]|0|, [<]NN[>]|1|;; [<]}|poisson(300)|Br)C[>]; C[>]; [<][H] []}|poisson(1000)|", id="entry"),
        pytest.param(
            "{[] [<]CC({[<] [<]SS[>];; [>]}|poisson(80)|{[>] [<]{[>] [<]OO[>];; [<]}|poisson(60)|[>]|0|, [<]NN[>]|1|;; [<]}|poisson(300)|Br)C[>]; C[>]; [<][H] []}|poisson(1000)|", id="join"
        ),
    ],
)
def test_nested_repeat_unit_with_molar_amount_zero_never_grows(text):
    """A nested repeat unit declared with molar amount 0 never grows, whether its object is
    entered from the enclosing unit's text, joined from a sibling object or grows its next
    unit: the object's repeat units compete by weight times molar amount before the nested
    unit's own units do. A forced entry or join used to weigh each candidate by the molar
    amount inside its own object only, so the nested unit started almost half the objects."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ensemble_creator = g2rins.G2rins.make(text).get_graph_creator().get_ensemble_creator()
    for seed in range(12):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mol_graph = ensemble_creator.sample_mol_graph(rng=np.random.default_rng(seed))
        assert _count_atoms(mol_graph, 7) > 0, f"seed {seed}: no outer object grew"
        assert _count_atoms(mol_graph, 8) == 0, f"seed {seed}: the nested repeat unit with molar amount 0 grew"


_LEVEL_DRAW_CASES = [
    pytest.param(
        "{[] [<]CC({[>] [<]{[>] [<]OO[>]|2|, [<]PP[>]|1.5|;; [<]}|poisson(60)|[>]|0.5|, [<]NN[>]|1|;; [<]}|poisson(300)|Br)C[>]; C[>]; [<][H] []}|poisson(1000)|",
        {7: 1 / 1.5, 8: 0.5 / 1.5 * 2 / 3.5, 15: 0.5 / 1.5 * 1.5 / 3.5},
        id="molar-amounts",
    ),
    pytest.param(
        "{[] [<]CC({[>] [<|0.2|]{[>] [<|3|]OO[>]|2|, [<|1|]PP[>]|1.5|;; [<]}|poisson(60)|[>]|0.5|, [<|0.8|]NN[>]|1|;; [<]}|poisson(300)|Br)C[>]; C[>]; [<][H] []}|poisson(1000)|",
        {7: 0.8 / 0.9, 8: 0.1 / 0.9 * 6 / 7.5, 15: 0.1 / 0.9 * 1.5 / 7.5},
        id="single-number-weights",
    ),
    pytest.param(
        "{[] [<]CC({[>|0.2 0 0.8 0|] [<]{[>|3 0 1 0|] [<]OO[>]|2|, [<]PP[>]|1.5|;; [<]}|poisson(60)|[>]|0.5|, [<]NN[>]|1|;; [<]}|poisson(300)|Br)C[>]; C[>]; [<][H] []}|poisson(1000)|",
        {7: 0.8 / 0.9, 8: 0.1 / 0.9 * 6 / 7.5, 15: 0.1 / 0.9 * 1.5 / 7.5},
        id="weight-lists",
    ),
]


@pytest.mark.parametrize(("text", "expected"), _LEVEL_DRAW_CASES)
def test_forced_entry_draws_its_first_unit_level_by_level(text, expected):
    """The first unit of an entered object is drawn level by level: the object's repeat units
    compete by bond weight times molar amount (NN against the nested repeat unit), and the
    chosen nested repeat unit's units compete the same way inside it (OO against PP). Bond
    weights count whether written on the units' bond descriptors or as lists on the terminals."""
    from g2rins.ensemble_creator import _level_target_weights

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        graph = g2rins.G2rins.make(text).get_graph_creator().get_generative_graph()
    carrier = next(u for u, _v, data in graph.edges(data=True) if data["transition_role"] == int(g2rins.TransitionRole.FORCED_ENTRY) and graph.nodes[u]["stochastic_id_tree"][0] == 0)
    entries = [(v, data) for _u, v, data in graph.out_edges(carrier, data=True) if data["transition_role"] == int(g2rins.TransitionRole.FORCED_ENTRY)]
    entered = next(graph.nodes[v]["stochastic_id_tree"][0] for v, _data in entries if graph.nodes[v]["atomic_num"] == 7)
    weights = _level_target_weights(
        graph, [v for v, _data in entries], [data["transition_weight"] for _v, data in entries], [graph.nodes[v]["unit_molar_amounts"] for v, _data in entries], entered
    )
    drawn = {graph.nodes[v]["atomic_num"]: weight / weights.sum() for (v, _data), weight in zip(entries, weights, strict=True)}
    assert drawn == pytest.approx(expected)


def test_ensemble_json_normalizes_numpy_values_in_the_ensemble_section(tmp_path):
    """The ensemble section of the JSON file (unit subgraphs, node-link chains,
    weights) is normalized like the graph section: NumPy values become JSON
    values, and the graph in memory keeps its NumPy values."""
    import json

    smi = "{[] [<]CC([>])c1ccccc1; CO[>]; [<][H] []}|gauss(1000, 45)|"
    generative_graph = g2rins.G2rins.make(smi).get_graph_creator().get_generative_graph()
    node = next(node for node, data in generative_graph.nodes(data=True) if data["atomic_num"] == 6)
    generative_graph.nodes[node]["metadata"] = {"score": np.float32(0.25), "counts": np.array([1, 2], dtype=np.int16), "flag": np.bool_(True)}
    path = tmp_path / "ensemble.json"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g2rins.EnsembleCreator(generative_graph).create_ensemble(2, output_format="mol_graph", json_file=str(path), seed=0)

    data = json.loads(path.read_text())
    stored = [node_data for unit in data["ensemble"]["units"].values() for node_data in unit["subgraph"]["nodes"] if "metadata" in node_data]
    assert len(stored) == 1
    assert stored[0]["metadata"] == {"score": 0.25, "counts": [1, 2], "flag": True}
    assert [type(value) for value in stored[0]["metadata"].values()] == [float, list, bool]
    assert isinstance(generative_graph.nodes[node]["metadata"]["score"], np.float32)
    assert isinstance(generative_graph.nodes[node]["metadata"]["counts"], np.ndarray)


def test_ensemble_json_refuses_non_finite_values_in_the_ensemble_section(tmp_path, monkeypatch):
    """A non-finite value that reaches the file only through the ensemble
    section (here a unit subgraph) is refused before the file is opened. The
    graph section is replaced by a clean export so it cannot reject first."""
    import copy

    import g2rins.ensemble_creator as ensemble_creator_module

    smi = "{[] [<]CC([>])c1ccccc1; CO[>]; [<][H] []}|gauss(1000, 45)|"
    generative_graph = g2rins.G2rins.make(smi).get_graph_creator().get_generative_graph()
    clean_export = g2rins.generative_graph_json_data(generative_graph)
    generative_graph.nodes[next(iter(generative_graph))]["metadata"] = {"score": float("nan")}
    monkeypatch.setattr(ensemble_creator_module, "generative_graph_json_data", lambda graph: copy.deepcopy(clean_export))
    path = tmp_path / "ensemble.json"
    with pytest.raises(ValueError, match=r"Non-finite JSON value at \$\['ensemble'\]"):
        g2rins.EnsembleCreator(generative_graph).create_ensemble(1, output_format="smiles", json_file=str(path), seed=0)
    assert not path.exists()


def test_ensemble_json_normalizes_the_source_string_before_writing(tmp_path):
    """The top-level source string is normalized like every other part of the
    file: NumPy-backed provenance is written as a plain string, and provenance
    that cannot be serialized is refused before the file is opened, so an
    existing output file is left untouched."""
    import json

    smi = "{[] [<]CC([>])c1ccccc1; CO[>]; [<][H] []}|gauss(1000, 45)|"
    generative_graph = g2rins.G2rins.make(smi).get_graph_creator().get_generative_graph()
    text = generative_graph.graph["g2rins_string"]
    generative_graph.graph["g2rins_string"] = np.array(text)
    path = tmp_path / "ensemble.json"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g2rins.EnsembleCreator(generative_graph).create_ensemble(1, output_format="smiles", json_file=str(path), seed=0)
    stored = json.loads(path.read_text())["string"]
    assert stored == text and type(stored) is str

    previous = path.read_bytes()
    generative_graph.graph["g2rins_string"] = 1 + 2j
    with pytest.raises(TypeError, match=r"Unsupported JSON value at \$\['string'\]"):
        g2rins.EnsembleCreator(generative_graph).create_ensemble(1, output_format="smiles", json_file=str(path), seed=0)
    assert path.read_bytes() == previous


def test_exported_chain_provenance_uses_template_node_keys(tmp_path):
    """Chain atoms in the file name their template node by the template's own
    key, whatever its type, so a consumer can look the node up in the graph
    section, the unit subgraphs and the bond records, which all use that key.
    The in-memory chain graphs keep the sampler's string form."""
    import json

    import networkx as nx

    text = "{[] [<]CCO[>]; CO[>]; [<][H] []}|poisson(200)|"
    generative_graph = g2rins.G2rins.make(text).get_graph_creator().get_generative_graph()
    labels = g2rins.derive_unit_labels(generative_graph)
    initiator_site = next(node for node, unit_id in labels.unit_id.items() if unit_id == "I0" and node in labels.bond_id)
    generative_graph = nx.relabel_nodes(generative_graph, {initiator_site: 42})
    generative_graph.graph.pop("unit_node_ids", None)
    generative_graph.graph.pop("unit_g2rins", None)
    path = tmp_path / "ensemble.json"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        chains = g2rins.EnsembleCreator(generative_graph).create_ensemble(2, output_format="mol_graph", ensemble_info=True, json_file=str(path), seed=0).chains
    data = json.loads(path.read_text())
    origins = [node["origin_idx"] for chain in data["ensemble"]["chains"] for node in chain["nodes"]]
    assert all(origin in generative_graph for origin in origins)
    assert 42 in origins
    assert {node["id"] for node in data["graph"]["nodes"]} >= set(origins)
    assert all(isinstance(data["origin_idx"], str) for chain in chains for _node, data in chain.nodes(data=True))


def test_ensemble_from_reloaded_graph_carries_no_stale_derived_fields():
    """A template loaded back from an export carries the injected unit_id and
    bond_id as node attributes. The creator drops them, so unit subgraphs
    carry the current unit_id only and bond records follow the current
    derivation, even when the reloaded node order renumbers the labels; a
    reload in the exported order reproduces the original ensemble."""
    import json

    import networkx as nx

    text = "{[] [<]CCN([>])[>]; [<][H]; O[>], [<][H] []}|poisson(200)|"
    generative_graph = g2rins.G2rins.make(text).get_graph_creator().get_generative_graph()
    payload = json.loads(json.dumps(g2rins.generative_graph_json_data(generative_graph)))
    restored = nx.node_link_graph(payload["graph"], edges="edges")
    payload["graph"]["nodes"].reverse()
    reordered = nx.node_link_graph(payload["graph"], edges="edges")
    assert all("unit_id" in data for _node, data in restored.nodes(data=True))
    reordered_labels = g2rins.derive_unit_labels(reordered)
    # The reversed order renumbers connection sites, so stale bond ids conflict.
    assert any(data["bond_id"] != reordered_labels.bond_id.get(node) for node, data in reordered.nodes(data=True) if "bond_id" in data)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        expected = g2rins.EnsembleCreator(generative_graph).create_ensemble(2, output_format="smiles", ensemble_info=True, seed=0)
        actual = g2rins.EnsembleCreator(restored).create_ensemble(2, output_format="smiles", ensemble_info=True, seed=0)
        actual_reordered = g2rins.EnsembleCreator(reordered).create_ensemble(2, output_format="smiles", ensemble_info=True, seed=0)
    for result, graph in ((actual, restored), (actual_reordered, reordered)):
        labels = g2rins.derive_unit_labels(graph)
        for unit_id, info in result.units.items():
            for node, data in info["subgraph"].nodes(data=True):
                assert "bond_id" not in data
                assert data["unit_id"] == unit_id == labels.unit_id[node]
        for record in result.bonds:
            for label, node in zip(record["labels"], record["nodes"], strict=True):
                assert label == f"{labels.unit_id[node]}.{labels.bond_id[node]}"
        # The caller's graph keeps its attributes; only the creator's copy drops them.
        assert all("unit_id" in data for _node, data in graph.nodes(data=True))
    assert actual == expected


def test_unit_subgraphs_do_not_copy_graph_level_metadata():
    """Unit subgraphs copy node and edge data only: graph-level metadata of
    the template is neither copied nor required to be copyable."""
    import threading

    text = "{[] [<]CCO[>]; CO[>]; [<][H] []}|poisson(200)|"
    generative_graph = g2rins.G2rins.make(text).get_graph_creator().get_generative_graph()
    generative_graph.graph["lock"] = threading.Lock()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = g2rins.EnsembleCreator(generative_graph).create_ensemble(1, output_format="smiles", ensemble_info=True, seed=0)
    assert result.units
    assert all(info["subgraph"].graph == {} for info in result.units.values())


def test_ensemble_export_is_independent_of_the_hash_seed(tmp_path):
    """Unit subgraph node order, chain attribute order and the JSON bytes do
    not depend on PYTHONHASHSEED: the same serialized template and sampling
    seed give identical files in fresh interpreters with different hash
    seeds. The nested template has units small enough that a subgraph view
    of the template would have iterated their membership set, which is the
    regression this guards."""
    import json
    import os
    import subprocess
    import sys

    text = "{[] [<]CC([>])C(=O)O{[>] [<]CCO[>]; ; [<]C []}|poisson(300)|; COC(=O)C(C)[>]; [<]Br []}|poisson(800)|"
    generative_graph = g2rins.G2rins.make(text).get_graph_creator().get_generative_graph()
    template_path = tmp_path / "template.json"
    template_path.write_text(json.dumps(g2rins.generative_graph_json_data(generative_graph)))
    script = tmp_path / "export.py"
    script.write_text(
        "import json, sys, warnings\n"
        "import networkx as nx\n"
        "import g2rins\n"
        "warnings.simplefilter('ignore')\n"
        "graph = nx.node_link_graph(json.load(open(sys.argv[1]))['graph'], edges='edges')\n"
        "g2rins.EnsembleCreator(graph).create_ensemble(2, output_format='mol_graph', json_file=sys.argv[2], seed=0)\n"
    )
    package_root = os.path.dirname(os.path.dirname(os.path.abspath(g2rins.__file__)))
    python_path = os.pathsep.join(entry for entry in (package_root, os.environ.get("PYTHONPATH")) if entry)
    outputs = []
    for hash_seed in ("0", "1", "2"):
        out = tmp_path / f"ensemble_{hash_seed}.json"
        env = {**os.environ, "PYTHONHASHSEED": hash_seed, "PYTHONPATH": python_path}
        completed = subprocess.run([sys.executable, str(script), str(template_path), str(out)], env=env, capture_output=True, text=True)
        assert completed.returncode == 0, completed.stderr
        outputs.append(out.read_bytes())
    assert len(set(outputs)) == 1
    units = json.loads(outputs[0])["ensemble"]["units"]
    assert {"I0", "R0", "R1"} <= set(units) and all(unit["subgraph"]["nodes"] for unit in units.values())


def test_bond_record_nodes_are_template_node_keys():
    """``nodes`` holds the template's own node keys, whatever their type, and
    each one corresponds to the label at the same position."""
    import networkx as nx

    text = "{[] [<]CCO[>]; CO[>]; [<][H] []}|poisson(200)|"
    generative_graph = g2rins.G2rins.make(text).get_graph_creator().get_generative_graph()
    labels = g2rins.derive_unit_labels(generative_graph)
    initiator_site = next(node for node, unit_id in labels.unit_id.items() if unit_id == "I0" and node in labels.bond_id)
    generative_graph = nx.relabel_nodes(generative_graph, {initiator_site: 42})
    generative_graph.graph.pop("unit_node_ids", None)
    generative_graph.graph.pop("unit_g2rins", None)
    labels = g2rins.derive_unit_labels(generative_graph)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = g2rins.EnsembleCreator(generative_graph).create_ensemble(1, output_format="smiles", ensemble_info=True, seed=0)
    assert result.bonds
    for record in result.bonds:
        for label, node in zip(record["labels"], record["nodes"], strict=True):
            assert node in generative_graph
            assert label == f"{labels.unit_id[node]}.{labels.bond_id[node]}"
    assert any(42 in record["nodes"] for record in result.bonds)
    assert 42 in result.units["I0"]["subgraph"]


def test_ensemble_equality_is_array_aware():
    import copy

    from g2rins.ensemble_creator import EnsembleData

    text = "{[] [<]CCO[>]; CO[>]; [<][H] []}|poisson(200)|"
    generative_graph = g2rins.G2rins.make(text).get_graph_creator().get_generative_graph()
    node = next(iter(generative_graph))
    generative_graph.nodes[node]["metadata"] = {"vector": np.array([1, 2])}
    creator = g2rins.EnsembleCreator(generative_graph)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = creator.create_ensemble(1, output_format="smiles", ensemble_info=True, seed=0)
        again = creator.create_ensemble(1, output_format="smiles", ensemble_info=True, seed=0)
    assert result == copy.deepcopy(result)
    assert result == again
    changed = copy.deepcopy(result)
    unit_id = next(unit_id for unit_id, info in changed.units.items() if node in info["subgraph"])
    changed.units[unit_id]["subgraph"].nodes[node]["metadata"]["vector"] = np.array([1, 3])
    assert result != changed

    # Arrays inside ordinary containers, not only inside graphs.
    def data(units):
        return EnsembleData(chains=[], units=units, bonds=[], sequences=[], mol_weights={}, distributions={})

    assert data({"R0": {"vector": np.array([1, 2])}}) == data({"R0": {"vector": np.array([1, 2])}})
    assert data({"R0": {"vector": np.array([1, 2])}}) != data({"R0": {"vector": [1, 2]}})
    assert data({"R0": {"vector": [1, 2]}}) == data({"R0": {"vector": (1, 2)}})


def test_unit_subgraphs_are_detached_from_the_template():
    """Mutating a returned subgraph's node or edge data in place leaves the
    creator's template, and therefore the next ensemble, unchanged."""
    text = "{[] [<]CCO[>]; CO[>]; [<][H] []}|poisson(200)|"
    generative_graph = g2rins.G2rins.make(text).get_graph_creator().get_generative_graph()
    node = next(node for node, data in generative_graph.nodes(data=True) if data["atomic_num"] == 6)
    generative_graph.nodes[node]["metadata"] = {"vector": [1, 2]}
    edge = next(edge for edge in generative_graph.edges(keys=True, data=True) if edge[3]["static"])
    edge[3]["tags"] = ["a"]
    creator = g2rins.EnsembleCreator(generative_graph)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = creator.create_ensemble(1, output_format="smiles", ensemble_info=True, seed=0)
        unit_id = next(unit_id for unit_id, info in result.units.items() if node in info["subgraph"])
        result.units[unit_id]["subgraph"].nodes[node]["metadata"]["vector"][0] = 99
        edge_unit = next(info for info in result.units.values() if info["subgraph"].has_edge(edge[0], edge[1], edge[2]))
        edge_unit["subgraph"].edges[edge[0], edge[1], edge[2]]["tags"].append("b")
        again = creator.create_ensemble(1, output_format="smiles", ensemble_info=True, seed=0)
    assert creator._generative_graph.nodes[node]["metadata"] == {"vector": [1, 2]}
    assert creator._generative_graph.edges[edge[0], edge[1], edge[2]]["tags"] == ["a"]
    assert again.units[unit_id]["subgraph"].nodes[node]["metadata"] == {"vector": [1, 2]}
    assert result != again


def test_unit_subgraphs_name_an_attribute_that_cannot_be_copied():
    """A template node attribute that cannot be deep-copied fails ensemble
    information with the node and attribute named, not a bare pickling error."""
    import threading

    text = "{[] [<]CCO[>]; CO[>]; [<][H] []}|poisson(200)|"
    generative_graph = g2rins.G2rins.make(text).get_graph_creator().get_generative_graph()
    node = next(iter(generative_graph))
    generative_graph.nodes[node]["handle"] = threading.Lock()
    creator = g2rins.EnsembleCreator(generative_graph)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert creator.create_ensemble(1, output_format="smiles", seed=0)
        with pytest.raises(TypeError, match=rf"node {node!r} attribute 'handle'"):
            creator.create_ensemble(1, output_format="smiles", ensemble_info=True, seed=0)


def test_ensemble_equality_is_reflexive_and_boolean():
    """``result == result`` holds whatever the metadata (NaN included, as for
    Python containers), and a NumPy scalar never broadcasts against a
    container: mismatched metadata compares unequal in both operand orders."""
    text = "{[] [<]CCO[>]; CO[>]; [<][H] []}|poisson(200)|"
    template = g2rins.G2rins.make(text).get_graph_creator().get_generative_graph()
    node = next(iter(template))

    def ensemble(metadata):
        graph = template.copy()
        graph.nodes[node]["metadata"] = metadata
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return g2rins.EnsembleCreator(graph).create_ensemble(1, output_format="smiles", ensemble_info=True, seed=0)

    with_nan = ensemble({"score": float("nan")})
    assert with_nan == with_nan
    scalar, one, two = ensemble(np.float64(2.0)), ensemble([2.0]), ensemble([2.0, 2.0])
    for left, right in ((scalar, one), (one, scalar), (scalar, two), (two, scalar)):
        assert (left == right) is False
        assert (left != right) is True
    assert scalar == ensemble(np.float64(2.0))


def test_ensemble_equality_handles_object_and_structured_numpy_metadata():
    """Metadata that generation and the JSON export accept must compare
    without raising: object arrays compare element-wise (their elements may
    hold arrays), and structured NumPy data compares only with structured
    data of the same dtype, so a record never meets a plain float inside a
    NumPy comparison."""
    import copy

    text = "{[] [<]CCO[>]; CO[>]; [<][H] []}|poisson(200)|"
    template = g2rins.G2rins.make(text).get_graph_creator().get_generative_graph()
    node = next(iter(template))

    def ensemble(metadata):
        graph = template.copy()
        graph.nodes[node]["metadata"] = metadata
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return g2rins.EnsembleCreator(graph).create_ensemble(1, output_format="smiles", ensemble_info=True, seed=0)

    objects = np.empty(1, dtype=object)
    objects[0] = {"vector": np.array([1, 2])}
    other_objects = np.empty(1, dtype=object)
    other_objects[0] = {"vector": np.array([1, 3])}
    result = ensemble(objects)
    assert result == copy.deepcopy(result)
    assert result == ensemble(copy.deepcopy(objects))
    assert result != ensemble(other_objects)

    record = np.array([(4, 0.5)], dtype=[("count", "i4"), ("weight", "f4")])[0]
    same_record = np.array([(4, 0.5)], dtype=[("count", "i4"), ("weight", "f4")])[0]
    structured, plain = ensemble(record), ensemble(2.0)
    assert (structured == plain) is False
    assert (plain == structured) is False
    assert structured == ensemble(same_record)

    # Structured data equals structured data of the same dtype only: neither
    # an object array holding the same tuple nor a record with other field
    # names is the same value, in either operand order.
    tuple_array = np.empty(1, dtype=object)
    tuple_array[0] = (4, 0.5)
    records = ensemble(np.array([(4, 0.5)], dtype=[("count", "i4"), ("weight", "f4")]))
    renamed = ensemble(np.array([(4, 0.5)], dtype=[("n", "i4"), ("w", "f4")]))
    tuples = ensemble(tuple_array)
    for left, right in ((records, tuples), (tuples, records), (renamed, tuples), (tuples, renamed), (records, renamed), (renamed, records)):
        assert (left == right) is False
    assert records == ensemble(np.array([(4, 0.5)], dtype=[("count", "i4"), ("weight", "f4")]))

    # An object whose own == is ambiguous (a dataclass holding an array)
    # compares unequal, in both orders, instead of raising: it equals itself
    # only. A NumPy scalar next to any collection is unequal instead of
    # broadcasting into a wrong True.
    import dataclasses
    from collections import deque

    @dataclasses.dataclass
    class Payload:
        vector: np.ndarray

    payload = ensemble(Payload(np.array([1.0, 2.0])))
    assert payload == payload
    assert (payload == copy.deepcopy(payload)) is False
    assert (copy.deepcopy(payload) == payload) is False
    assert (payload == ensemble(Payload(np.array([1.0, 2.0])))) is False
    scalar_one, queue = ensemble(np.float64(1.0)), ensemble(deque([1.0]))
    assert (scalar_one == queue) is False
    assert (queue == scalar_one) is False
    assert queue == ensemble(deque([1.0]))

    # Masked arrays compare by mask and unmasked values, as the JSON file
    # shows them (masked entries are written as null): values hidden under
    # matching masks do not matter, an unmasked array counts as unmasked
    # everywhere, and structured masks apply field by field.
    masked = ensemble(np.ma.array([1.0, 2.0], mask=[False, True]))
    assert masked == copy.deepcopy(masked)
    assert masked == ensemble(np.ma.array([1.0, 2.0], mask=[False, True]))
    assert masked == ensemble(np.ma.array([1.0, 9.0], mask=[False, True]))
    for other in (np.ma.array([1.0, 2.0], mask=[True, False]), np.ma.array([5.0, 2.0], mask=[False, True]), np.array([1.0, 2.0])):
        assert (masked == ensemble(other)) is False
        assert (ensemble(other) == masked) is False
    assert ensemble(np.ma.array([1.0, 2.0], mask=[False, False])) == ensemble(np.array([1.0, 2.0]))
    assert ensemble(np.ma.array([1.0, 2.0], mask=[True, True])) == ensemble(np.ma.array([3.0, 4.0], mask=[True, True]))
    assert (ensemble(np.ma.array([1.0, 2.0], mask=[True, True])) == ensemble(np.array([1.0, 2.0]))) is False
    assert ensemble(np.ma.array(2.0, mask=True)) == ensemble(np.ma.array(3.0, mask=True))
    assert (ensemble(np.ma.array(2.0, mask=True)) == ensemble(np.float64(2.0))) is False
    objects = np.ma.array([{"vector": np.array([1, 2])}, None], mask=[False, True], dtype=object)
    assert ensemble(objects) == ensemble(copy.deepcopy(objects))
    assert (ensemble(objects) == ensemble(np.ma.array([{"vector": np.array([1, 3])}, None], mask=[False, True], dtype=object))) is False
    record_dtype = [("count", "i4"), ("weight", "f4")]
    masked_record = ensemble(np.ma.array([(4, 0.5)], mask=[(False, True)], dtype=record_dtype))
    assert masked_record == ensemble(np.ma.array([(4, 9.0)], mask=[(False, True)], dtype=record_dtype))
    assert (masked_record == ensemble(np.ma.array([(5, 0.5)], mask=[(False, True)], dtype=record_dtype))) is False
    assert (masked_record == ensemble(np.ma.array([(4, 0.5)], mask=[(True, False)], dtype=record_dtype))) is False

    # Structured data whose field holds Python objects (kind "V", not "O")
    # compares field by field, for arrays and for their record scalars.
    def object_records(vector):
        records = np.empty(1, dtype=[("metadata", object)])
        records["metadata"][0] = {"vector": np.array(vector)}
        return records

    with_objects = ensemble(object_records([1, 2]))
    assert with_objects == copy.deepcopy(with_objects)
    assert with_objects == ensemble(object_records([1, 2]))
    assert with_objects != ensemble(object_records([1, 3]))
    record_with_objects = ensemble(object_records([1, 2])[0])
    assert record_with_objects == copy.deepcopy(record_with_objects)
    assert record_with_objects != ensemble(object_records([1, 3])[0])

    # A NumPy scalar without a Python equivalent (longdouble) against a plain
    # value settles directly instead of converting back and forth.
    long_double, none, big_int = ensemble(np.longdouble(2)), ensemble(None), ensemble(2**100)
    for left, right in ((long_double, none), (none, long_double), (long_double, big_int), (big_int, long_double)):
        assert (left == right) is False
    assert long_double == ensemble(np.longdouble(2))
    assert long_double == ensemble(2.0)


def test_ensemble_equality_boundary_for_cyclic_shared_and_unconvertible_metadata():
    """The structural-equality domain is closed: metadata that refers back to
    itself compares unequal instead of recursing, a structure that merely
    shares references compares normally, and an object whose array conversion
    fails compares unequal instead of raising, in both operand orders."""
    import copy

    class Unconvertible:
        def __array__(self, dtype=None, copy=None):
            raise ValueError("cannot be converted")

    text = "{[] [<]CCO[>]; CO[>]; [<][H] []}|poisson(200)|"
    template = g2rins.G2rins.make(text).get_graph_creator().get_generative_graph()
    node = next(iter(template))

    def ensemble(metadata):
        graph = template.copy()
        graph.nodes[node]["metadata"] = metadata
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return g2rins.EnsembleCreator(graph).create_ensemble(1, output_format="smiles", ensemble_info=True, seed=0)

    def cyclic():
        value = {"x": 1}
        value["self"] = value
        return value

    cycle = ensemble(cyclic())
    assert cycle == cycle
    assert (cycle == copy.deepcopy(cycle)) is False
    assert (cycle == ensemble(cyclic())) is False
    assert (ensemble(cyclic()) == cycle) is False

    shared = np.array([1, 2])
    references = {"a": shared, "b": shared, "c": [shared, {"d": shared}]}
    with_shared = ensemble(references)
    assert with_shared == copy.deepcopy(with_shared)
    assert with_shared == ensemble(copy.deepcopy(references))
    assert with_shared == ensemble({"a": np.array([1, 2]), "b": np.array([1, 2]), "c": [np.array([1, 2]), {"d": np.array([1, 2])}]})
    assert (with_shared == ensemble({"a": shared, "b": shared, "c": [shared, {"d": np.array([1, 3])}]})) is False

    unconvertible = ensemble(Unconvertible())
    assert unconvertible == unconvertible
    for other in (np.array([1.0]), np.float64(1.0), np.ma.array([1.0], mask=[False]), Unconvertible()):
        assert (unconvertible == ensemble(other)) is False
        assert (ensemble(other) == unconvertible) is False


@pytest.mark.parametrize("kind, depth", [("list", 400), ("dict", 400), ("tuple", 250), ("deque", 400)])
def test_ensemble_equality_survives_deeply_nested_metadata(kind, depth):
    """Deeply nested dicts and sequences that generation can deep-copy still
    compare at the default recursion limit, including on Python 3.10 where
    recursive all() calls also consume recursion depth. Tuples use a lower
    depth because their deep copy adds a list-comprehension frame on Python
    3.10."""
    import copy
    import sys
    from collections import deque

    wrap = {
        "list": lambda value: [value],
        "dict": lambda value: {"child": value},
        "tuple": lambda value: (value,),
        "deque": lambda value: deque([value]),
    }[kind]
    text = "{[] [<]CCO[>]; CO[>]; [<][H] []}|poisson(200)|"
    template = g2rins.G2rins.make(text).get_graph_creator().get_generative_graph()
    node = next(iter(template))

    def ensemble(metadata):
        graph = template.copy()
        graph.nodes[node]["metadata"] = metadata
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return g2rins.EnsembleCreator(graph).create_ensemble(1, output_format="smiles", ensemble_info=True, seed=0)

    def nested(innermost):
        value = innermost
        for _ in range(depth):
            value = wrap(value)
        return value

    def cyclic():
        # Start with a mutable container so deepcopy can memoize the cycle
        # before traversing even a chain of immutable tuples.
        value = []
        value.append(nested(value))
        return value

    def compared(left, right):
        # A sentinel makes overflow fail both the is True and is False checks
        # without pytest's expensive recursion scan over deep frame locals.
        try:
            return left == right
        except RecursionError:
            return RecursionError

    limit = sys.getrecursionlimit()
    sys.setrecursionlimit(1000)  # a larger ambient limit would hide the regression
    try:
        deep = ensemble(nested([1.0]))
        twin = copy.deepcopy(deep)
        assert compared(deep, twin) is True
        assert compared(twin, deep) is True
        assert compared(deep, ensemble(nested([1.0]))) is True
        assert compared(deep, ensemble(nested([2.0]))) is False
        assert compared(ensemble(nested([2.0])), deep) is False

        cycle = ensemble(cyclic())
        assert compared(cycle, cycle) is True
        assert compared(cycle, copy.deepcopy(cycle)) is False
        assert compared(copy.deepcopy(cycle), cycle) is False
        assert compared(cycle, ensemble(cyclic())) is False
    finally:
        sys.setrecursionlimit(limit)


def test_ensemble_equality_never_raises_across_metadata_types():
    """Every ordered pair of supported metadata values compares to a Python
    bool, symmetrically; a value equals its deep copy (a NaN array aside: a
    NaN float deep-copies to the same object), and a plainly different value
    of the same kind is unequal. The space of user metadata is open-ended;
    this pins the kinds generation and export accept."""
    import copy
    import dataclasses
    import itertools
    from collections import deque

    import networkx as nx

    from g2rins.ensemble_creator import EnsembleData

    @dataclasses.dataclass
    class Payload:
        vector: np.ndarray

    class Ambiguous:
        def __init__(self, vector):
            self.vector = vector

        def __eq__(self, other):
            if not isinstance(other, Ambiguous):
                return NotImplemented
            return bool(self.vector == other.vector)

    class Unconvertible:
        def __array__(self, dtype=None, copy=None):
            raise ValueError("cannot be converted")

    def cyclic(vector):
        value = {"vector": np.array(vector)}
        value["self"] = value
        return value

    def shared(vector):
        array = np.array(vector)
        return {"a": array, "b": [array, array]}

    def object_array(*elements):
        array = np.empty(len(elements), dtype=object)
        for index, element in enumerate(elements):
            array[index] = element
        return array

    def object_records(vector):
        records = np.empty(1, dtype=[("metadata", object)])
        records["metadata"][0] = {"vector": np.array(vector)}
        return records

    def nested_records(vector):
        records = np.empty(1, dtype=[("inner", [("tag", "U2"), ("payload", object)]), ("weight", "f4")])
        records["inner"]["tag"][0] = "ab"
        records["inner"]["payload"][0] = [np.array(vector), {"k": np.array(vector)}]
        records["weight"][0] = 0.5
        return records

    def values(vector):
        return {
            "none": None,
            "bool": True,
            "int": 2,
            "float": 2.0,
            "big_int": 2**100,
            "str": "a",
            "np_int": np.int64(vector[1]),
            "np_float32": np.float32(vector[1]),
            "np_float64": np.float64(vector[1]),
            "np_longdouble": np.longdouble(vector[1]),
            "np_bool": np.bool_(True),
            "np_str": np.str_("a"),
            "array_int": np.array(vector),
            "array_float": np.array(vector, dtype=float),
            "array_longdouble": np.array(vector, dtype=np.longdouble),
            "array_0d": np.array(float(vector[1])),
            "object_dicts": object_array({"vector": np.array(vector)}),
            "object_mixed": object_array(None, np.longdouble(vector[1]), np.array(vector), "a"),
            "record_numeric": np.array([(4, vector[1] / 2)], dtype=[("count", "i4"), ("weight", "f4")]),
            "record_numeric_scalar": np.array([(4, vector[1] / 2)], dtype=[("count", "i4"), ("weight", "f4")])[0],
            "record_objects": object_records(vector),
            "record_objects_scalar": object_records(vector)[0],
            "record_nested": nested_records(vector),
            "record_nested_scalar": nested_records(vector)[0],
            "list": [1, np.array(vector)],
            "tuple": (1, np.array(vector)),
            "dict": {"a": np.longdouble(vector[1]), "b": None},
            "set": {1, vector[1]},
            "nan": float("nan"),
            "array_nan": np.array([np.nan]),
            "graph": nx.MultiDiGraph([(1, vector[1])]),
            "deque": deque([1, np.array(vector)]),
            "frozenset": frozenset({1, vector[1]}),
            "dataclass_array": Payload(np.array(vector)),
            "ambiguous_object": Ambiguous(np.array(vector)),
            "masked": np.ma.array(vector, mask=[False, True]),
            "masked_all_visible": np.ma.array(vector, mask=[False, False]),
            "masked_record": np.ma.array([(4, vector[1] / 2)], mask=[(False, True)], dtype=[("count", "i4"), ("weight", "f4")]),
            "cyclic": cyclic(vector),
            "shared_references": shared(vector),
            "unconvertible": Unconvertible(),
        }

    def data(value):
        return EnsembleData(chains=[], units={"R0": {"metadata": value}}, bonds=[], sequences=[], mol_weights={}, distributions={})

    same, other = values([1, 2]), values([1, 3])
    results = {}
    for (left_name, left), (right_name, right) in itertools.product(same.items(), repeat=2):
        result = data(left) == data(right)
        assert isinstance(result, bool), (left_name, right_name)
        results[(left_name, right_name)] = result
    for (left_name, right_name), result in results.items():
        assert result == results[(right_name, left_name)], (left_name, right_name)
    # Objects whose own comparison is ambiguous equal themselves only; a
    # masked value that hides the differing element makes the variants equal.
    unequal_to_copy = ("array_nan", "dataclass_array", "ambiguous_object", "cyclic", "unconvertible")
    equal_to_other = ("none", "bool", "int", "float", "big_int", "str", "np_bool", "np_str", "masked", "masked_record")
    for name, value in same.items():
        assert data(value) == data(value)
        assert (data(value) == data(copy.deepcopy(value))) is (name not in unequal_to_copy)
        assert (data(value) == data(other[name])) is (name in equal_to_other)


# ---------------------------------------------------------------------------
# Count laws: the masses the ensemble creator binds to poisson / flory_schulz.
# ---------------------------------------------------------------------------

# (id, G2RINS, {sto_gen_id: (repeat-unit mass, end-group mass)}, unit-mass tol, end-mass tol)
COUNT_LAW_BINDING_CASES = [
    pytest.param(
        # Linear chain, CH3O initiator and H cap: unit 44.05, ends CH3O + H.
        "{[] [<]CCO[>]; CO[>]; [<][H] []}|poisson(2000.0)|",
        {0: (44.053, 32.042)},
        0.05,
        0.05,
        id="linear",
    ),
    pytest.param(
        # Styrene-d8 from sec-butyllithium: the unit C8D8 weighs 112.20 with the isotopes as written, not 104.15.
        "{[] [<]C([2H])([2H])C([2H])(c1c([2H])c([2H])c([2H])c([2H])c1[2H])[>]; CCC(C)[>]; [<][H] []}|poisson(5000)|",
        {0: (112.201, 58.124)},
        0.05,
        0.05,
        id="styrene-d8",
    ),
    pytest.param(
        # Alternative initiators: a chain starts at one of them, with the
        # sampler's start weights (here the molar amounts), so the end mass is
        # their mean mass (0.8 CH3O + 0.2 C2H5O) plus the caps of one initiator.
        "{[] [<]CCO[>]; CO[>]|0.8|, CCO[>]|0.2|; [<]Br []}|poisson(2000.0)|",
        {0: (44.053, 113.74)},
        0.05,
        0.1,
        id="alternative-initiators",
    ),
    pytest.param(
        # The sampler draws its start among the initiating ports, so a
        # three-port initiator next to a one-port one starts 3/4 of the chains:
        # end = 1/4 (CH3O + Br) + 3/4 (C3H5O3 + 3 Br).
        "{[] [<]CCO[>]; CO[>], C(O[>])(CO[>])(CO[>]); [<]Br []}|poisson(2000.0)|",
        {0: (44.053, 274.32)},
        0.05,
        0.1,
        id="alternative-initiators-ports",
    ),
    pytest.param(
        # Weighted connectors and an ionic unit: the expected composition
        # (0.9/0.1) weights the unit mass; the three-port initiator exposes
        # three ports that end in H caps.
        "{[] [<]CC[N+][>]|0.9|.[Cl-], [<]C(=O)CCCCCC(O[>])CC|0.1|; C(O[>])(CO[>])(CO[>]); [<][H] []}|poisson(2000)|",
        {0: (87.20, 92.09)},
        0.3,
        0.1,
        id="ionic-three-arm",
    ),
    pytest.param(
        # AB2 branching: every placed unit leaves one more open port, so each
        # unit brings an H cap of its own (42.06 + 1.01); exactly one entry-side
        # port stays open and gets the NH2 cap (H initiator 1.01 + NH2 16.02).
        "{[] [<]CCN([>])[>]; [<][H]; [>]N, [<][H] []}|poisson(1900)|",
        {0: (43.07, 17.03)},
        0.05,
        0.1,
        id="hyperbranched",
    ),
    pytest.param(
        # Nested initiator with two exposed ports: the outer Mn counts the
        # inner block (its own Mn) plus two H caps; the inner block counts its
        # O initiator and no caps (both ends exit into the outer object).
        "{[] [<]CCO[>]; {[] [<]CC(C)O[>]; O([>])[>]; [<]}|poisson(440)|[>]; [<][H] []}|poisson(2200)|",
        {1: (58.08, 16.00), 0: (44.053, 442.02)},
        0.05,
        0.1,
        id="nested-initiator",
    ),
    pytest.param(
        # Nested initiator exposing one port per inner repeat unit: every
        # exposed port ends in a Br cap whether or not a chain grew from it,
        # so the outer end mass is the inner mean 4000 plus ~19.2 Br.
        "{[] [<1]CC(C(=O)O)[>1]; {[] [<0]C(C)(C(=O)OCCOC(=O)C(C)(C)[>1])C[>0]; COC(=O)C(C)[>0]; [<0]Br [<1]}|gauss(4000.0, 500.0)|[>1]; [<1]Br []}|poisson(8000.0)|",
        {0: (72.063, 5537.3)},
        0.05,
        2.0,
        id="nested-initiator-exposed-ports",
    ),
    pytest.param(
        # A nested object without exits hanging off a repeat unit rides with
        # that unit: 71.06 + its mean 400.
        "{[] [<]CC([>])C(=O)O{[>] [<]CCO[>]; ; [<]C []}|gauss(400,100)|; COC(=O)C(C)[>]; [<]Br []}|poisson(9000)|",
        {0: (471.06, 167.00)},
        0.1,
        0.1,
        id="nested-side-arm",
    ),
    pytest.param(
        # Nested objects as alternating repeat units count one unit each at the
        # mean mass of the blocks built: a nested target is drawn above 1 g/mol,
        # which lifts gauss(2200, 1000) to 2236.06 and gauss(1300, 600) to 1323.33,
        # so a unit adds 1779.69 on average. The end groups are the initiator and
        # the H cap, 108.140. The chain starts with the heavier block: an odd
        # count holds half a block difference more than an even one, which is
        # the sequence offset, (2236.06 - 1323.33) / 4 over the counts the law
        # draws. The two were bound as one end-group mass of 336.33.
        "{[] [<]{[>] [<]C(=O)CCCCCO[>];; [<]}|gauss(2200.0, 1000.0)|[>1], [<1]{[>] [<]C(=O)C(C)O[>];; [<]}|gauss(1300.0, 600.0)|[>]; c1ccccc1CO[>]; [<,<1][H] []}|poisson(20000.0)|",
        {0: (1779.69, 108.14, 228.19)},
        0.1,
        0.1,
        id="nested-repeat-units",
    ),
    pytest.param(
        # Two arms growing different units: the sampler draws the growing port
        # with the bond-connector weights, so nine of ten placed units are the
        # lighter one (0.9 x 28.05 + 0.1 x 84.16; unweighted it would be 56.11).
        "{[] [<1]CC[>1|9|], [<2]CCCCCC[>2|1|]; O([>1|9|])[>2|1|]; [<1][H], [<2][H] []}|poisson(2000.0)|",
        {0: (33.665, 18.01)},
        0.05,
        0.05,
        id="weighted-arms",
    ),
    pytest.param(
        # Weighted ports on branching units: each placed unit opens a weight-9
        # and a weight-1 port, the slower ports pile up at the open front (3/4
        # of it) and 3/4 of the units grow from the weight-9 ports, so a unit
        # adds 0.75 x 42.06 + 0.25 x 98.17 and the cap of the port it leaves
        # open, 0.25 x 1.01 (H) + 0.75 x 79.90 (Br).
        "{[] [<1]CCN([>1|9|])[>2|1|], [<2]CCCCCCN([>1|9|])[>2|1|]; C[>1|9|]; [<1][H], [<2]Br []}|poisson(3000)|",
        {0: (116.268, 32.69)},
        0.05,
        0.1,
        id="weighted-branching",
    ),
    pytest.param(
        # A port with weight 0 never opens: it neither grows nor gets an end
        # group, so that arm stops after its first unit and only the other arm
        # grows (unit 84.16); the end mass swaps one heavier unit for the
        # lighter one: O 16.00 + Br 79.90 + 28.05 - 84.16.
        "{[] [<1]CC[>1|0|], [<2]CCCCCC[>2]; O([>1])[>2]; [<1]Br, [<2]Br []}|poisson(2000.0)|",
        {0: (84.162, 39.80)},
        0.05,
        0.1,
        id="unopened-port",
    ),
    pytest.param(
        # An initiator port that matches only a terminator grows nothing and
        # is capped on every chain, so the end mass counts its Br next to the
        # CH2 initiator and the H cap of the growing end, exactly as when the
        # Br is written inside the initiator (BrC[>1]).
        "{[] [<1]CC[>1]; C([>1])[>2]; [<1][H], [<2]Br []}|flory_schulz(0.1)|",
        {0: (28.054, 94.939)},
        0.05,
        0.05,
        id="initiator-capped-port",
    ),
    pytest.param(
        # Nested initiator whose own initiator has two ports that grow nothing
        # inside it and leave through its terminal bond connector: the inner
        # object exposes both, so the outer end mass is the inner mean 440 plus
        # two Br caps; the inner end is CH plus the H cap of its growing end.
        "{[] [<]CCO[>]; {[] [<1]CC[>1]; C([>1])([>3])[>3]; [<1][H] [<3]}|poisson(440)|[>]; [<]Br []}|poisson(2200)|",
        {1: (28.054, 14.027), 0: (44.053, 599.81)},
        0.05,
        0.1,
        id="nested-initiator-leaving-ports",
    ),
    pytest.param(
        # A nested object that can follow itself as a repeat unit is placed as
        # often as the plain unit next to it (equal molar amounts), so the unit
        # mass is the mean of 28.05 and the nested mean 150; the end mass is
        # the Cl initiator plus the H cap.
        "{[] [<]CC[>], [<]{[>] [<]NN[>];; [<]}|gauss(150, 20)|[>]; Cl[>]; [<][H] []}|poisson(3000)|",
        {0: (89.027, 36.458)},
        0.05,
        0.05,
        id="nested-repeat-unit-follows-itself",
    ),
    pytest.param(
        # Nested objects three levels deep: growth enters the middle object
        # through its plain unit or through the object nested in it, and both
        # entries place it, so every level alternates its plain unit with its
        # nested object one to one. A nested instance draws at least one repeat
        # unit (its target lies above 1 g/mol), so a poisson object of mean
        # count c is built with c / (1 - exp(-c)) units on average: 103.71 for
        # poisson(100) on the 30.03 unit and 303.19 for poisson(300). Hence
        # 65.88 = (28.05 + 103.71) / 2 and 167.60 = (32.00 + 303.19) / 2, with
        # the Cl initiator and the H cap as the outer end mass.
        TRIPLE_NESTED_SMI,
        {2: (30.03, 0.0), 1: (65.883, 0.0), 0: (167.595, 36.458)},
        0.05,
        0.05,
        id="nested-repeat-units-three-levels",
    ),
    pytest.param(
        # An object whose only repeat unit is a nested object and whose end
        # atoms are written outside it holds no atoms of its own; it is bound
        # all the same, to the nested mean 100 per unit and no end-group mass.
        "C{[>] [<]{[>] [<]CC[>];; [<]}|gauss(100, 10)|[>]; ; [<]}|poisson(1000)|C",
        {0: (100.0, 0.0)},
        0.05,
        0.05,
        id="object-without-own-atoms",
    ),
    pytest.param(
        # A nested repeat unit without atoms of its own: its count law is bound
        # to the mean 100 of the object nested in it, and its parent counts it
        # as one unit next to the plain unit, at the mass of the instances
        # built: a nested instance draws at least one of its three units on
        # average, 300 / (1 - exp(-3)) = 315.72. Hence
        # 171.89 = (28.05 + 315.72) / 2, with the Cl initiator and the H cap as
        # the outer end mass.
        "{[] [<]CC[>], [<]{[>] [<]{[>] [<]NN[>];; [<]}|gauss(100, 10)|[>];; [<]}|poisson(300)|[>]; Cl[>]; [<][H] []}|poisson(3000)|",
        {1: (100.0, 0.0), 0: (171.886, 36.458)},
        0.05,
        0.05,
        id="nested-object-without-own-atoms",
    ),
]


@pytest.mark.parametrize(("smi", "expected", "unit_tol", "end_tol"), COUNT_LAW_BINDING_CASES)
def test_count_law_bindings(smi, expected, unit_tol, end_tol):
    """The ensemble creator binds every count law to its object's mean
    repeat-unit mass, end-group mass and sequence offset, all read off the
    generative graph. The offset is exactly zero unless a case gives one."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ensemble_creator = g2rins.G2rins.make(smi).get_graph_creator().get_ensemble_creator()
    bindings = ensemble_creator._count_law_bindings
    offsets = ensemble_creator._count_law_offsets
    assert set(bindings) == set(offsets) == set(expected)
    for sto_gen_id, (repeat_unit_mass, end_group_mass, *sequence_offset) in expected.items():
        bound_unit, bound_end = bindings[sto_gen_id]
        assert bound_unit == pytest.approx(repeat_unit_mass, abs=unit_tol), f"object {sto_gen_id}: unit mass {bound_unit:.2f}"
        assert bound_end == pytest.approx(end_group_mass, abs=end_tol), f"object {sto_gen_id}: end mass {bound_end:.2f}"
        if sequence_offset:
            assert offsets[sto_gen_id] == pytest.approx(sequence_offset[0], abs=end_tol), f"object {sto_gen_id}: sequence offset {offsets[sto_gen_id]:.2f}"
        else:
            assert offsets[sto_gen_id] == 0.0, f"object {sto_gen_id}: sequence offset {offsets[sto_gen_id]:.3g}"


def test_count_law_bound_masses_are_the_same_in_every_build():
    """Every build draws new node ids. Bound masses that follow them differ in
    their last digit, which is enough for a seeded ensemble to differ from one
    session to the next."""
    smi = "{[] [<]CC([>])Cc1c[nH]c2ccccc12; [<][H]; [>][H] []}|poisson(2000)|"
    bound = {tuple(g2rins.G2rins.make(smi).get_graph_creator().get_ensemble_creator()._count_law_bindings[0]) for _ in range(10)}
    assert len(bound) == 1


def test_poisson_below_end_groups_warns_and_builds_the_shortest_chains():
    """A poisson(Mn) below the end-group mass of its stochastic object is
    read with zero repeat units: it warns, draws the end-group mass and the
    sampler builds the shortest chain it can (one repeat unit)."""
    smi = "{[] [<]CCO[>]; CO[>]; [<]Br []}|poisson(100.0)|"
    _reset_rngs(0)
    with pytest.warns(CountLawBelowEndGroups):
        ensemble_creator = g2rins.G2rins.make(smi).get_graph_creator().get_ensemble_creator()
    law = ensemble_creator.get_distributions()[0]
    assert law.mean_count() == 0.0
    assert law.mean_mw() == pytest.approx(110.938, abs=0.01)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        molecules = [g2rins.mol_graph_to_rdkit_mol(graph) for graph in ensemble_creator.create_ensemble(n_samples=5, output_format="mol_graph")]
    assert [Descriptors.MolWt(m) for m in molecules] == pytest.approx([154.991] * 5, abs=0.01)


def test_get_distributions_are_the_sampled_laws():
    """The ensemble creator hands out the laws it samples from, keyed like the
    ensemble output, with count laws bound so they evaluate and draw as masses."""
    smi = "{[] [<]CCO[>]; {[] [<]CC(C)O[>]; O([>])[>]; [<]}|gauss(440.0, 50.0)|[>]; [<][H] []}|poisson(2200.0)|"
    _reset_rngs(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ensemble_creator = g2rins.G2rins.make(smi).get_graph_creator().get_ensemble_creator()
        distributions = ensemble_creator.get_distributions()
        data = ensemble_creator.create_ensemble(n_samples=2, output_format="smiles", ensemble_info=True)
    assert set(distributions) == set(data.distributions) == {0, 1}
    for stochastic_id, text in data.distributions.items():
        assert distributions[stochastic_id].generate_string(True) == text
    poisson = distributions[0]
    assert isinstance(poisson, g2rins.CountLaw)
    assert poisson.mean_mw() == pytest.approx(2200.0)
    assert poisson.prob_mw(2200.0) > 0
    assert distributions[1].mean_mw() == pytest.approx(440.0)


def test_poisson_ensemble_dispersity():
    """A poisson(Mn) ensemble must show the Poisson count dispersity
    1 + M_unit (Mn - M_end)/Mn^2 (the count used to be read as g/mol, which made
    the ensemble essentially monodisperse)."""
    smi = "{[] [<]CCO[>]; CO[>]; [<][H] []}|poisson(2000.0)|"
    _reset_rngs(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        molecules = g2rins.G2rins.make(smi).get_graph_creator().get_ensemble_creator().create_ensemble(n_samples=150, output_format="mol_graph")
        molecules = [g2rins.mol_graph_to_rdkit_mol(graph) for graph in molecules]
    weights = np.array([Descriptors.MolWt(m) for m in molecules])
    mn = weights.mean()
    dispersity = (weights * weights).sum() / weights.sum() / mn
    assert abs(mn - 2000.0) / 2000.0 < 0.05, f"Mn {mn:.0f}"
    exact_d = 1.0 + 44.053 * (2000.0 - 32.042) / 2000.0**2  # end groups CH3O + H
    assert abs(dispersity - exact_d) < 0.008, f"D {dispersity:.4f} vs {exact_d:.4f}"


def test_weighted_ports_ensemble_carries_the_law_mean_count():
    """Unequal bond-connector weights on two arms decide which arm grows, so
    they weight the mean repeat-unit mass: the chains must carry the law's mean
    number of repeat units (read with unweighted frequencies the law expected
    35 repeat units where the sampler placed 59)."""
    smi = "{[] [<1]CC[>1|9|], [<2]CCCCCC[>2|1|]; O([>1|9|])[>2|1|]; [<1][H], [<2][H] []}|poisson(2000.0)|"
    n_samples = 150
    _reset_rngs(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ensemble_creator = g2rins.G2rins.make(smi).get_graph_creator().get_ensemble_creator()
        data = ensemble_creator.create_ensemble(n_samples=n_samples, output_format="smiles", ensemble_info=True)
    repeat_units = sum(info["count"] for unit_id, info in data.units.items() if unit_id.startswith("R")) / n_samples
    mean_count = ensemble_creator.get_distributions()[0].mean_count()
    assert repeat_units == pytest.approx(mean_count, rel=0.05), f"{repeat_units:.1f} repeat units per chain vs the law's {mean_count:.1f}"


def test_flory_schulz_ensemble_number_fraction():
    """flory_schulz(a) grows geometric repeat-unit counts: Mn = M_end + M_unit/a
    and a dispersity near 2 - a. Every chain holds exactly the count drawn, so the
    sample has the spread of a geometric law itself: over 1000 chains its dispersity
    is 1.89 with a standard deviation of 0.06 (the long chains decide it)."""
    smi = "{[] [<]CCO[>]; CO[>]; [<][H] []}|flory_schulz(0.05)|"
    _reset_rngs(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        molecules = g2rins.G2rins.make(smi).get_graph_creator().get_ensemble_creator().create_ensemble(n_samples=1000, output_format="mol_graph")
        molecules = [g2rins.mol_graph_to_rdkit_mol(graph) for graph in molecules]
    weights = np.array([Descriptors.MolWt(m) for m in molecules])
    mn = weights.mean()
    dispersity = (weights * weights).sum() / weights.sum() / mn
    target_mn = 32.042 + 44.053 / 0.05
    assert abs(mn - target_mn) / target_mn < 0.15, f"Mn {mn:.0f} vs {target_mn:.0f}"
    assert 1.65 < dispersity < 2.15, f"D {dispersity:.3f}"
    # Number fraction a (1 - a)^(N - 1): one chain in twenty holds a single repeat unit.
    single = np.mean(np.isclose(weights, 32.042 + 44.053, atol=0.01))
    assert 0.03 < single < 0.075, f"share of one-unit chains {single:.3f}"


def _quiet_creator(smi):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return g2rins.G2rins.make(smi).get_graph_creator().get_ensemble_creator()


def _placed_repeat_units(ensemble_creator, units):
    """Repeat units among the units of one chain, from the unit counts molecule_info returns."""
    labels = g2rins.derive_unit_labels(ensemble_creator._generative_graph).unit_id
    return sum(count for unit, count in units.items() if labels[next(iter(unit.nodes(data=True)))[1]["origin_idx"]].startswith("R"))


def _sanitized_molecule(mol_graph):
    molecule = g2rins.mol_graph_to_rdkit_mol(mol_graph)
    Chem.SanitizeMol(molecule)
    return molecule


@pytest.fixture
def count_law_draws(monkeypatch):
    """(stochastic object, repeat-unit count) of every count-law draw, in the order the sampler made them."""
    draws = []
    tracker_class = g2rins.ensemble_creator._StochasticObjectTracker
    original = tracker_class._draw_count_target

    def recording(tracker, sto_atom_id, sto_gen_id, lower=None, upper=None):
        mass = original(tracker, sto_atom_id, sto_gen_id, lower=lower, upper=upper)
        draws.append((sto_gen_id, tracker.target_units(sto_atom_id)))
        return mass

    monkeypatch.setattr(tracker_class, "_draw_count_target", recording)
    return draws


def _outer_draw(draws):
    """Repeat units drawn for the outermost object of the chain just sampled; a zero draw is built with one."""
    return max(next(units for sto_gen_id, units in draws if sto_gen_id == 0), 1)


# The polymers of the count-law tests below, each with a target in its usual range.
# Poly(PEG methyl ether methacrylate) by ATRP from ethyl 2-bromoisobutyrate: every backbone unit carries a
# methoxy-PEG side chain (about nine ethylene oxide units at 400 g/mol). Filled with the side-chain law and the backbone law.
PEG_METHACRYLATE_BRUSH = "{[] [<]CC(C)(C(=O)O{[>] [<]CCO[>];; [<]}|%s|C)[>]; CCOC(=O)C(C)(C)[>]; [<]Br []}|%s|"
# Multiblock of poly(caprolactone) and poly(lactide) blocks that alternate from a benzyl alcohol start, hydroxyl end.
# Filled with the Mn of the caprolactone blocks, the Mn of the lactide blocks and the law of the chain.
CAPROLACTONE_LACTIDE_MULTIBLOCK = "{[] [<]{[>] [<]C(=O)CCCCCO[>];; [<]}|poisson(%s)|[>1], [<1]{[>] [<]C(=O)C(C)O[>];; [<]}|poisson(%s)|[>]; c1ccccc1CO[>]; [<,<1][H] []}|%s|"
# Ethylene-propylene copolymer with hydrogen ends, written without an initiator. Filled with the two molar amounts and the law.
ETHYLENE_PROPYLENE = "{[] [<]CC[>]%s, [<]CC(C)[>]%s; ; [<][H] []}|%s|"
# Polystyrene grown by ATRP from a methoxy-PEG 750 2-bromoisobutyrate macroinitiator.
PEG_MACROINITIATOR_POLYSTYRENE = "{[] [<]CC(c1ccccc1)[>]; {[] [<]CCO[>]; CO[>]; [<]}|poisson(750)|C(=O)C(C)(C)[>]; [<]Br []}|poisson(2500)|"
# PEO-b-PHEMA-b-PtBA by three consecutive polymerization steps (Jin et al., Soft Matter 2011, 7, 11194): every law is that of the chain grown so far.
ABC_TRIBLOCK = "{[] [<]CC([>])C(=O)OC(C)(C)C; {[] [<]CC([>])(C)C(=O)OCCO; {[] [<]CCO[>]; CO[>]; [<]}|poisson(3000)|CCOC(=O)C(C)(C)[>]; [<]}|poisson(6000)|[>]; [<]Br []}|poisson(10000)|"
# PEO-PPO-PEO triblocks: poly(ethylene oxide) grown from both ends of a poly(propylene oxide) block of about 7 units (the
# paper's model triblock, 440 and 2200 g/mol) and of about 70 units (Pluronic P123, 4080 and 5800 g/mol).
# Filled with the Mn of the central block and the Mn of the whole chain.
PLURONIC = "{[] [<]CCO[>]; {[] [<]CC(C)O[>]; O([>])[>]; [<]}|poisson(%s)|[>]; [<][H] []}|poisson(%s)|"
# PMMA grown by free-radical polymerization from a methoxy-PEG 2000 macro-azo initiator (4-cyanopentanoate link), about 50 units.
PEG_AZO_MACROINITIATOR_PMMA = "{[] [<]CC(C)(C(=O)OC)[>]; {[] [<]CCO[>]; CO[>]; [<]}|poisson(2000)|C(=O)CCC(C)(C#N)[>]; [<][H] []}|flory_schulz(0.02)|"
# Poly(PEG methyl ether methacrylate) grown by ATRP from a methoxy-PEG 2000 2-bromoisobutyrate macroinitiator: about 20 backbone
# units, each with a methoxy-PEG side chain of about nine ethylene oxide units.
PEG_MACROINITIATOR_PEG_METHACRYLATE_BRUSH = "{[] [<]CC(C)(C(=O)O{[>] [<]CCO[>];; [<]}|poisson(400)|C)[>]; {[] [<]CCO[>]; CO[>]; [<]}|poisson(2000)|C(=O)C(C)(C)[>]; [<]Br []}|poisson(12000)|"
# PMMA grown by ATRP in one pot from ethyl 2-bromoisobutyrate and from a methoxy-PEG 5000 2-bromoisobutyrate macroinitiator, about 74 units.
PMMA_FROM_TWO_INITIATORS = "{[] [<]CC(C)(C(=O)OC)[>]; CCOC(=O)C(C)(C)[>], {[] [<]CCO[>]; CO[>]; [<]}|poisson(5000)|C(=O)C(C)(C)[>]; [<]Br []}|poisson(10000)|"
# PMMA grown by ATRP in one pot from a methoxy-PEG 750 and a methoxy-PEG 5000 2-bromoisobutyrate macroinitiator, about 70 units.
PMMA_FROM_A_SHORT_AND_A_LONG_PEG_MACROINITIATOR = (
    "{[] [<]CC(C)(C(=O)OC)[>]; {[] [<]CCO[>]; CO[>]; [<]}|poisson(750)|C(=O)C(C)(C)[>], {[] [<]CCO[>]; CO[>]; [<]}|poisson(5000)|C(=O)C(C)(C)[>]; [<]Br []}|poisson(10000)|"
)
# mPEG 2000 in a poly(propylene oxide) diblock that is given 2300 g/mol, too close to the block: 11% of the block's draws exceed the diblock's.
OVERLAPPING_PEG_PPO_DIBLOCK = "{[] [<]CC(C)O[>]; {[] [<]CCO[>]; CO[>]; [<]}|gauss(2000.0, 200.0)|[>]; [<][H] []}|poisson(2300.0)|"
# Poly(dimethylsiloxane) from the anionic ring-opening of D3: n-butyl start, trimethylsilyl end.
PDMS = "CCCC{[>] [<][Si](C)(C)O[>];;[<]}|poisson(2000)|[Si](C)(C)C"


@pytest.mark.parametrize(
    "smi",
    [
        pytest.param("{[] [<]CC(c1ccccc1)[>], [<]CC(C)(C(=O)OCCCCCCCCCCCCCCCCCC)[>]; CCOC(=O)C(C)(C)[>]; [<]Br []}|poisson(5000)|", id="atrp"),
        pytest.param("{[] [<]CC(c1ccccc1)[>], [<]CC(C)(C(=O)OCCCCCCCCCCCCCCCCCC)[>]; N#CC(C)(C)[>]; [<][H] []}|flory_schulz(0.02)|", id="free-radical"),
    ],
)
def test_count_law_chain_holds_the_repeat_units_it_drew(count_law_draws, smi):
    """A count law stops on the repeat units it drew, whatever they weigh. In a copolymer of
    styrene (104 g/mol) and stearyl methacrylate (339 g/mol), by ATRP to 5 kg/mol or by free
    radical polymerization to 11 kg/mol, a draw of N units used to be read as the mass of N
    average units: a chain rich in styrene kept growing and one rich in the methacrylate
    stopped early. Of 100 chains, 18 (ATRP) and 20 (free radical) held the count drawn."""
    ensemble_creator = _quiet_creator(smi)
    for seed in range(40):
        count_law_draws.clear()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sample = ensemble_creator.sample_mol_graph(rng=np.random.default_rng(seed), molecule_info=True)
        assert _placed_repeat_units(ensemble_creator, sample[1]) == _outer_draw(count_law_draws), f"seed {seed}"


def test_count_law_counts_a_unit_with_its_nested_object_once(count_law_draws):
    """A declared repeat unit that carries a nested object is one repeat unit of the count, not
    one per piece (its atoms, the nested object, the atoms after it). The backbone of a PEG
    methacrylate brush holds the methacrylate units drawn, and the bound repeat-unit mass is
    that of the whole unit: the 100.117 g/mol of its own atoms and the mean side chain (the
    400 g/mol of its law, over the draws of at least one ethylene oxide unit). Counted piece
    by piece, the law of a 10 kg/mol brush reported 58.4 repeat units per chain where the
    sampler placed 20.2, and no chain of 40 held the count drawn for it."""
    ensemble_creator = _quiet_creator(PEG_METHACRYLATE_BRUSH % ("poisson(400)", "poisson(10000)"))
    unit_mass, end_mass = ensemble_creator._count_law_bindings[0]
    side_chain = 400.0 / (1.0 - np.exp(-400.0 / 44.053))
    assert unit_mass == pytest.approx(100.117 + side_chain, abs=0.01)
    assert end_mass == pytest.approx(115.152 + 79.904, abs=0.01)  # ethyl isobutyrate start and Br
    ester = Chem.MolFromSmarts("[CX3](=O)[OX2]")
    for seed in range(15):
        count_law_draws.clear()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            molecule = _sanitized_molecule(ensemble_creator.sample_mol_graph(rng=np.random.default_rng(seed)))
        backbone_units = len(molecule.GetSubstructMatches(ester)) - 1  # the initiator holds one ester
        assert backbone_units == _outer_draw(count_law_draws), f"seed {seed}"


def test_last_repeat_unit_keeps_the_atoms_after_its_nested_object():
    """A repeat unit that carries a nested object is finished after its level reaches the
    count: the atoms that follow the nested object are placed, also on the last unit. Every
    side chain of a PEG methacrylate brush ends in its methyl group; on the last backbone
    unit it used to be replaced by the level's end group, and 21 of 40 chains had one side
    chain that ended in a hydroxyl."""
    ensemble_creator = _quiet_creator(PEG_METHACRYLATE_BRUSH % ("poisson(400)", "poisson(10000)"))
    ester = Chem.MolFromSmarts("[CX3](=O)[OX2]")
    methyl_ether = Chem.MolFromSmarts("[CH3][OX2][CH2]")
    for seed in range(15):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            molecule = _sanitized_molecule(ensemble_creator.sample_mol_graph(rng=np.random.default_rng(seed)))
        side_chains = len(molecule.GetSubstructMatches(ester)) - 1  # the initiator holds one ester
        assert len(molecule.GetSubstructMatches(methyl_ether)) == side_chains > 0, f"seed {seed}"
        assert sum(1 for atom in molecule.GetAtoms() if atom.GetSymbol() == "Br") == 1


def test_linker_of_a_macroinitiator_is_no_repeat_unit():
    """The atoms between a nested initiator and the first repeat unit belong to the chain
    start. Polystyrene grown by ATRP from a methoxy-PEG 750 2-bromoisobutyrate macroinitiator
    binds the mass of one styrene per repeat unit, and its end-group mass is that of the PEG
    block, the isobutyrate linker (70.091 g/mol) and Br. Counted as the first repeat unit, the
    linker left the end groups one styrene short of their mass (795.843 g/mol). The chains
    themselves grow to the mass of the drawn count (see
    test_poisson_object_grown_from_a_nested_object_reaches_the_mass_of_its_count)."""
    ensemble_creator = _quiet_creator(PEG_MACROINITIATOR_POLYSTYRENE)
    unit_mass, end_mass = ensemble_creator._count_law_bindings[0]
    assert unit_mass == pytest.approx(104.152, abs=0.005)
    assert end_mass == pytest.approx(750.0 + 70.091 + 79.904, abs=0.01)
    assert ensemble_creator.get_distributions()[0].mean_mw() == pytest.approx(2500.0)


def test_count_law_unit_placed_in_three_pieces_binds_its_own_mass(count_law_draws):
    """A repeat unit with a nested object in its backbone reaches the chain in three pieces: its
    first atoms, the nested object and the atoms after it. In a methanol-quenched poly(ether
    urethane) of PTMO 1000 and MDI, one repeat unit is the ether oxygen, the PTMO block and
    the urethane piece, 1268.273 g/mol, and the end groups are H and OCH3. Whole generations
    averaged one by one weighed the three pieces unevenly: the unit was bound as 1253.348
    g/mol and the difference went into the end-group mass."""
    smi = "{[] [<]O{[>] [<]CCCCO[>];; [<]}|poisson(1000)|C(=O)Nc1ccc(Cc2ccc(NC(=O)[>])cc2)cc1; [H][>]; [<]OC []}|flory_schulz(0.05)|"
    ensemble_creator = _quiet_creator(smi)
    unit_mass, end_mass = ensemble_creator._count_law_bindings[0]
    block = 1000.0 / (1.0 - np.exp(-1000.0 / 72.107))
    assert unit_mass == pytest.approx(15.999 + block + 252.273, abs=0.01)
    assert end_mass == pytest.approx(1.008 + 31.034, abs=0.01)
    urethane = Chem.MolFromSmarts("[OX2][CX3](=O)[NX3;H1]c")
    for seed in range(3):
        count_law_draws.clear()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            molecule = _sanitized_molecule(ensemble_creator.sample_mol_graph(rng=np.random.default_rng(seed)))
        assert len(molecule.GetSubstructMatches(urethane)) == 2 * _outer_draw(count_law_draws), f"seed {seed}"
        assert len(molecule.GetSubstructMatches(Chem.MolFromSmarts("[CH3][OX2][CX3](=O)[NX3]"))) == 1


@pytest.mark.parametrize(
    ("smi", "own_atoms", "blocks", "end_groups", "marker", "per_unit", "on_ends"),
    [
        pytest.param(
            # PEG-block-PPG methacrylate by ATRP: in every unit the PEG block is joined to a PPG block, which a methyl group ends.
            "{[] [<]CC(C)(C(=O)O{[>] [<]CCO[>];; [<]}|poisson(400)|{[>] [<]CC(C)O[>];; [<]}|poisson(400)|C)[>]; CCOC(=O)C(C)(C)[>]; [<]Br []}|poisson(10000)|",
            100.117,
            ((400.0, 44.053), (400.0, 58.080)),
            115.152 + 79.904,
            "[CX3](=O)[OX2]",
            1,
            1,
            id="joined-blocks",
        ),
        pytest.param(
            # Poly(ether urethane) of PTMO 1000 and MDI with methyl ends, the repeat unit written from its PTMO block.
            "{[] [<]{[>] [<]CCCCO[>];; [<]}|poisson(1000)|C(=O)Nc1ccc(Cc2ccc(NC(=O)O[>])cc2)cc1; CO[>]; [<]C []}|flory_schulz(0.1)|",
            268.272,
            ((1000.0, 72.107),),
            31.034 + 15.035,
            "[OX2][CX3](=O)[NX3;H1]c",
            2,
            0,
            id="unit-begins-with-its-block",
        ),
        pytest.param(
            # Multiblock of poly(ethylene oxide) and poly(propylene oxide) blocks with nothing between them.
            "{[] [<]{[>] [<]CCO[>];; [<]}|poisson(1000)|{[>] [<]CC(C)O[>];; [<]}|poisson(1000)|[>]; CO[>]; [<][H] []}|poisson(12000)|",
            0.0,
            ((1000.0, 44.053), (1000.0, 58.080)),
            31.034 + 1.008,
            "[CH2][CH2][OX2][CH2][CH]([CH3])[OX2]",
            1,
            0,
            id="unit-of-two-blocks",
        ),
    ],
)
def test_count_law_counts_a_unit_in_pieces_once(count_law_draws, smi, own_atoms, blocks, end_groups, marker, per_unit, on_ends):
    """A repeat unit with nested objects reaches the chain in pieces, and only the piece that
    growth enters is a unit of the count. The others are placed by forced transitions, into a
    nested object and out of it, and ride with that unit: a block joined to another one, and the
    atoms after a block the unit begins with. Counted piece by piece, the law of the PEG-block-PPG
    methacrylate reported 30.5 repeat units per chain where the sampler placed 10.4."""
    ensemble_creator = _quiet_creator(smi)
    unit_mass, end_mass = ensemble_creator._count_law_bindings[0]
    assert unit_mass == pytest.approx(own_atoms + sum(_built_block_mass(mn, unit) for mn, unit in blocks), abs=0.01)
    assert end_mass == pytest.approx(end_groups, abs=0.01)
    assert ensemble_creator._count_law_offsets[0] == 0.0
    pattern = Chem.MolFromSmarts(marker)
    for seed in range(8):
        count_law_draws.clear()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            molecule = _sanitized_molecule(ensemble_creator.sample_mol_graph(rng=np.random.default_rng(seed)))
        assert len(molecule.GetSubstructMatches(pattern, maxMatches=10000)) - on_ends == per_unit * _outer_draw(count_law_draws), f"seed {seed}"


def test_joined_blocks_hold_their_own_drawn_count(monkeypatch):
    """PEG-block-PPG methacrylate by ATRP: the PPG block opens at a forced transition out of the
    PEG block. Its first unit counts like every other, and under a backbone that stops on a count
    neither block is drawn under a mass limit. The units are read off the finished chain, because
    the tracker's own count is what a missing count would leave short."""
    draws = {}
    tracker_class = g2rins.ensemble_creator._StochasticObjectTracker
    original = tracker_class._draw_count_target

    def recording(tracker, sto_atom_id, sto_gen_id, lower=None, upper=None):
        mass = original(tracker, sto_atom_id, sto_gen_id, lower=lower, upper=upper)
        if sto_gen_id > 0:
            draws[sto_atom_id] = (max(tracker.target_units(sto_atom_id), 1), upper)
        return mass

    monkeypatch.setattr(tracker_class, "_draw_count_target", recording)
    ensemble_creator = _quiet_creator("{[] [<]CC(C)(C(=O)O{[>] [<]CCO[>];; [<]}|poisson(400)|{[>] [<]CC(C)O[>];; [<]}|poisson(400)|C)[>]; CCOC(=O)C(C)(C)[>]; [<]Br []}|poisson(10000)|")
    for seed in range(8):
        draws.clear()
        mol_graph = ensemble_creator.sample_mol_graph(rng=np.random.default_rng(seed))
        owners = [owner for owner, _unit in {(data["owner_sto_atom_id"], data["unit_index"]) for _node, data in mol_graph.nodes(data=True)}]
        assert draws and {limit for _units, limit in draws.values()} == {np.inf}, f"seed {seed}"
        assert {block: owners.count(block) for block in draws} == {block: units for block, (units, _limit) in draws.items()}, f"seed {seed}"


def test_count_law_zero_draw_builds_one_repeat_unit(count_law_draws):
    """The minimum-chain exception: the first repeat unit is placed before a chain can stop,
    so a draw of zero repeat units builds the shortest chain. PEG 200 holds 4.13 repeat units
    on average; 1.6 % of its chains draw none and come out as ethylene glycol, so the Mn of
    the ensemble lies 0.7 g/mol above the law's mean (that share of one repeat unit)."""
    ensemble_creator = _quiet_creator("{[] [<]CCO[>]; O[>]; [<][H] []}|poisson(200)|")
    assert ensemble_creator.get_distributions()[0].mean_count() == pytest.approx((200 - 18.015) / 44.053)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        molecules = [g2rins.mol_graph_to_rdkit_mol(graph) for graph in ensemble_creator.create_ensemble(n_samples=1, output_format="mol_graph", seed=22)]
    assert count_law_draws[0] == (0, 0.0)
    assert Chem.MolToSmiles(Chem.RemoveHs(molecules[0])) == "OCCO"
    assert Descriptors.MolWt(molecules[0]) == pytest.approx(62.068, abs=0.01)


def test_count_law_binding_combines_start_paths_by_their_probability():
    """A chain stays on the path it starts on, so the mass a repeat unit adds is that of each
    path weighted by its start probability. A blend written as one object: a
    methoxide-initiated polyether of 2 kg/mol in which one chain in a hundred grows glycidol
    into hyperbranched polyglycerol (74.079 g/mol per unit, each of which opens a second port)
    and the others ethylene oxide into methoxy-PEG. Pooling the open ports let the branching
    path outweigh its 1 % of the chains: the law reported 27.0 repeat units per chain where
    150 chains held 44.8."""
    smi = "{[] [<1]CCO[>1], [<2]CC(CO[>2])O[>2]; CO[>1]|0.99|, CO[>2]|0.01|; [<1][H], [<2][H] []}|poisson(2000)|"
    n_samples = 150
    ensemble_creator = _quiet_creator(smi)
    unit_mass, end_mass = ensemble_creator._count_law_bindings[0]
    assert unit_mass == pytest.approx(0.99 * 44.053 + 0.01 * 74.079, abs=0.005)
    assert end_mass == pytest.approx(32.042, abs=0.005)  # CH3O and H on either path
    mean_count = ensemble_creator.get_distributions()[0].mean_count()
    assert mean_count == pytest.approx((2000.0 - 32.042) / 44.353, abs=0.01)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        data = ensemble_creator.create_ensemble(n_samples=n_samples, output_format="smiles", ensemble_info=True, seed=0)
    repeat_units = sum(info["count"] for unit_id, info in data.units.items() if unit_id.startswith("R")) / n_samples
    assert repeat_units == pytest.approx(mean_count, rel=0.05), f"{repeat_units:.1f} repeat units per chain vs the law's {mean_count:.1f}"


@pytest.mark.parametrize("stop_probability", [0.01, 0.008])
def test_count_law_end_mass_is_the_mean_over_the_drawn_counts(count_law_draws, stop_probability):
    """The fixed part of the chain mass is averaged over the counts the law draws, and its fit
    settles. A nylon-6,6 chain that starts at an amine end holds an odd number of residues
    when it ends on a diamine (two H ends, 2.016 g/mol, and one diamine more than diacids,
    which adds half their mass difference to count times the mean residue) and an even number
    when it ends on a diacid (H and OH, 18.015 g/mol). The end-group mass is the mean of the
    two ends and the sequence offset the mean of the residue term. Read at the mean count
    alone, one fixed mass was bound, that of an even count at flory_schulz(0.01), 18.015
    g/mol, and that of an odd one at flory_schulz(0.008), 3.048."""
    smi = "{[] [<1]NCCCCCCN[>2], [<2]C(=O)CCCCC(=O)[>1]; [H][>1]; [<1]O, [<2][H] []}|flory_schulz(%s)|" % stop_probability
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ensemble_creator = g2rins.G2rins.make(smi).get_graph_creator().get_ensemble_creator()
    assert not [warning for warning in caught if issubclass(warning.category, CountLawFitNotConverged)]
    unit_mass, end_mass = ensemble_creator._count_law_bindings[0]
    diamine, diacid = 114.192, 112.128  # NH(CH2)6NH and CO(CH2)4CO
    odd = 1.0 / (2.0 - stop_probability)  # share of chains with an odd number of residues
    assert unit_mass == pytest.approx(0.5 * (diamine + diacid), abs=0.005)
    # Beyond the first 64 counts the law is read over a window of 64 counts around its mean, which is good to 0.04 g/mol here.
    assert end_mass == pytest.approx(odd * 2 * 1.008 + (1.0 - odd) * (1.008 + 17.007), abs=0.05)
    assert ensemble_creator._count_law_offsets[0] == pytest.approx(odd * 0.5 * (diamine - diacid), abs=0.005)
    amide = Chem.MolFromSmarts("[CX3](=O)[NX3;H1]")
    amine_end = Chem.MolFromSmarts("[CH2][NX3;H2]")
    acid_end = Chem.MolFromSmarts("[CX3](=O)[OX2;H1]")
    for seed in range(4):
        count_law_draws.clear()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            molecule = _sanitized_molecule(ensemble_creator.sample_mol_graph(rng=np.random.default_rng(seed)))
        residues = _outer_draw(count_law_draws)
        assert len(molecule.GetSubstructMatches(amide)) == residues - 1, f"seed {seed}"
        assert len(molecule.GetSubstructMatches(acid_end)) == (1 if residues % 2 == 0 else 0)
        assert len(molecule.GetSubstructMatches(amine_end)) == (1 if residues % 2 == 0 else 2)


@pytest.mark.parametrize("mn", [500.0, 900.0, 2150.0])
def test_poisson_end_groups_do_not_depend_on_its_mean(mn):
    """The end groups of a methoxy-PEG tosylate weigh 186.225 g/mol whatever Mn asks for: the
    tosylates of mPEG 350, mPEG 750 and mPEG 2000 bind the same masses, and a chain is the
    methyl ether of a PEG whose other end is the sulfonate ester."""
    smi = "{[] [<]CCO[>]; CO[>]; [<]S(=O)(=O)c1ccc(C)cc1 []}|poisson(%s)|" % mn
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ensemble_creator = g2rins.G2rins.make(smi).get_graph_creator().get_ensemble_creator()
    assert not [warning for warning in caught if issubclass(warning.category, (CountLawBelowEndGroups, CountLawFitNotConverged))]
    assert ensemble_creator._count_law_bindings[0] == (pytest.approx(44.053, abs=0.005), pytest.approx(186.225, abs=0.01))
    assert ensemble_creator.get_distributions()[0].mean_count() == pytest.approx((mn - 186.225) / 44.053, abs=0.001)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        molecule = _sanitized_molecule(ensemble_creator.sample_mol_graph(rng=np.random.default_rng(0)))
    assert len(molecule.GetSubstructMatches(Chem.MolFromSmarts("[CH3][OX2][CH2]"))) == 1
    assert len(molecule.GetSubstructMatches(Chem.MolFromSmarts("[CH2][OX2][SX4](=O)(=O)c1ccc([CH3])cc1"))) == 1


SCALED_MOLAR_AMOUNT_CASES = [
    # No initiator: the chain starts at a repeat unit. The 6.224 g/mol are the hydrogens of both ends (2.016) and
    # 4.208 because the sampler starts such a chain at either repeat unit alike, so half the chains start at
    # propylene, which holds a fifth of the units.
    pytest.param(ETHYLENE_PROPYLENE % ("%s", "%s", "flory_schulz(0.006)"), (30.859, 6.224), id="no-initiator"),
    pytest.param("C{[>] [<]CC[>]%s, [<]CC(C)[>]%s; ; [<][H] []}|flory_schulz(0.006)|", (30.859, 1.008), id="entered-from-a-methyl"),
    # Styrene / methyl methacrylate grown from a methoxy-PEG 2000 macroinitiator.
    pytest.param(
        "{[] [<]CC(c1ccccc1)[>]%s, [<]CC(C)(C(=O)OC)[>]%s; {[] [<]CCO[>]; CO[>]; [<]}|poisson(2000)|C(=O)C(C)(C)[>]; [<]Br []}|poisson(12000)|",
        (0.8 * 104.152 + 0.2 * 100.117, 2000.0 + 70.091 + 79.904),
        id="macroinitiator",
    ),
    pytest.param(
        "{[] [<]CC(c1ccccc1)[>]%s, [<]CC(C)(C(=O)OCCCCCCCCCCCCCCCCCC)[>]%s; CCOC(=O)C(C)(C)[>]; [<]Br []}|poisson(5000)|",
        (0.8 * 104.152 + 0.2 * 338.576, 115.152 + 79.904),
        id="atrp",
    ),
]


@pytest.mark.parametrize(("template", "expected"), SCALED_MOLAR_AMOUNT_CASES)
def test_count_law_bindings_ignore_the_scale_of_molar_amounts(template, expected):
    """Molar amounts are ratios: 4:1, 0.8:0.2 and 2:0.5 bind the same masses. A chain that
    nothing starts used to count one capped end per unit of molar amount: the hydrogen ends
    of an ethylene-propylene copolymer written without an initiator were bound as 5.040,
    1.008 and 2.520 g/mol for the three spellings. Chains with a start never depended on it."""
    bindings = [_quiet_creator(template % spelling)._count_law_bindings for spelling in (("|4|", "|1|"), ("|0.8|", "|0.2|"), ("|2|", "|0.5|"))]
    assert bindings[0][0] == pytest.approx(expected, abs=0.01)
    for other in bindings[1:]:
        assert set(other) == set(bindings[0])
        for sto_gen_id, masses in bindings[0].items():
            assert other[sto_gen_id] == pytest.approx(masses, rel=1e-9)


def test_scaled_molar_amounts_give_the_same_seeded_chains():
    """The two spellings of one composition return the same seeded chains, each a saturated
    hydrocarbon. A string without an initiator is sampled from its repeat units on request
    only (use_repeat_units_as_source). Of 40 seeded chains of this ethylene-propylene
    copolymer, 37 were the same."""
    chains = []
    for spelling in (("|4|", "|1|"), ("|0.8|", "|0.2|")):
        ensemble_creator = _quiet_creator(ETHYLENE_PROPYLENE % (*spelling, "flory_schulz(0.006)"))
        sampled = []
        for seed in range(12):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                mol_graph = ensemble_creator.sample_mol_graph(rng=np.random.default_rng(seed), use_repeat_units_as_source=True)
            sampled.append(g2rins.mol_graph_to_smiles(mol_graph))
        chains.append(sampled)
    assert chains[0] == chains[1]
    for chain in chains[0]:
        symbols = [atom.GetSymbol() for atom in Chem.AddHs(Chem.MolFromSmiles(chain)).GetAtoms()]
        assert set(symbols) == {"C", "H"}
        assert symbols.count("H") == 2 * symbols.count("C") + 2


# RAFT multiblock (2-cyano-2-propyl dithiobenzoate) of two alternating blocks at 16 kg/mol. Filled with the
# repeat unit and the Mn of the first block and of the second.
RAFT_MULTIBLOCK = "{[] [<]{[>] [<]%s[>];; [<]}|poisson(%s)|[>1], [<1]{[>] [<]%s[>];; [<]}|poisson(%s)|[>]; N#CC(C)(C)[>]; [<,<1]SC(=S)c1ccccc1 []}|poisson(16000)|"
POLYSTYRENE_BLOCK = ("CC(c1ccccc1)", "3000")
PEG_METHACRYLATE_BRUSH_BLOCK = ("CC(C)(C(=O)O{[>] [<]CCO[>];; [<]}|poisson(400)|C)", "5000")


def _built_block_mass(mn, unit_mass):
    """Mean mass of a nested poisson(mn) block without end groups: it is drawn above the 1 g/mol floor, so none is empty."""
    return mn / (1.0 - np.exp(-mn / unit_mass))


def _object_with_unit_mass(ensemble_creator, unit_mass):
    return next(sto_gen_id for sto_gen_id, (bound_unit, _end) in ensemble_creator._count_law_bindings.items() if abs(bound_unit - unit_mass) < 0.01)


@pytest.mark.parametrize("first", ["polystyrene", "brush"])
def test_alternating_blocks_bind_their_end_groups_and_a_sequence_offset(count_law_draws, first):
    """Units that alternate make the repeat units of a chain weigh more or less than count times
    their mean mass: a chain with an odd count holds one more of its first unit. That is the
    sequence offset of a count law. It is bound next to the end-group mass, which stays the mass
    of the end groups. A RAFT multiblock of 3000 g/mol polystyrene blocks and 5000 g/mol PEG
    methacrylate brush blocks at 16 kg/mol carries 221.336 g/mol of end groups (2-cyano-2-propyl
    and dithiobenzoate) whichever block comes first; the offset is -517 g/mol with the
    polystyrene block first and +522 g/mol with the brush block first. The two used to be one
    end-group mass, floored at zero: with the polystyrene block first the law read 4.00 blocks
    per chain where 4.07 meet the target, 300 g/mol of Mn short."""
    blocks = (POLYSTYRENE_BLOCK, PEG_METHACRYLATE_BRUSH_BLOCK) if first == "polystyrene" else (PEG_METHACRYLATE_BRUSH_BLOCK, POLYSTYRENE_BLOCK)
    ensemble_creator = _quiet_creator(RAFT_MULTIBLOCK % (*blocks[0], *blocks[1]))
    styrene, brush_unit = 104.152, 100.117 + _built_block_mass(400.0, 44.053)
    block_mass = {POLYSTYRENE_BLOCK: _built_block_mass(3000.0, styrene), PEG_METHACRYLATE_BRUSH_BLOCK: _built_block_mass(5000.0, brush_unit)}
    first_mass, second_mass = block_mass[blocks[0]], block_mass[blocks[1]]
    unit = 0.5 * (first_mass + second_mass)
    end = 68.099 + 153.237  # 2-cyano-2-propyl and dithiobenzoate
    # An odd count holds half a block difference more than count times the mean block; a zero draw is built as one block.
    offset = 0.0
    for _ in range(100):
        mean_count = (16000.0 - end - offset) / unit
        offset = (0.5 * (1.0 - np.exp(-2.0 * mean_count)) + np.exp(-mean_count)) * 0.5 * (first_mass - second_mass)
    assert (offset < 0) == (first == "polystyrene")
    assert ensemble_creator._count_law_bindings[0] == (pytest.approx(unit, abs=0.01), pytest.approx(end, abs=0.01))
    assert ensemble_creator._count_law_offsets[0] == pytest.approx(offset, abs=0.05)
    law = ensemble_creator.get_distributions()[0]
    assert law.mean_count() == pytest.approx(mean_count, abs=1e-3)
    assert law.mean_mw() == pytest.approx(16000.0 + max(-offset, 0.0) * np.exp(-mean_count), abs=0.05)
    assert law.mw_of_count(0) == pytest.approx(max(end + offset, end))  # no count is reported lighter than the end groups

    # Mn by hand over the counts the law draws: the end groups and the blocks each count is built with. It is the
    # requested target plus one mean block times the share of zero draws built with one block.
    counts = np.arange(0, 80)
    built = np.maximum(counts, 1)
    chain_masses = end + np.ceil(built / 2) * first_mass + np.floor(built / 2) * second_mass
    weights = law._distribution.pmf(counts)
    assert float(weights @ chain_masses) == pytest.approx(16000.0 + weights[0] * unit, abs=1.0)

    # The chains: blocks in the declared order, one start and one end group, and a mass that follows the law.
    first_id = _object_with_unit_mass(ensemble_creator, styrene if first == "polystyrene" else brush_unit)
    second_id = _object_with_unit_mass(ensemble_creator, brush_unit if first == "polystyrene" else styrene)
    nitrile = Chem.MolFromSmarts("[CX2]#[NX1]")
    dithioester = Chem.MolFromSmarts("[CX3](=[SX1])[SX2]")
    deviations = []
    for seed in range(20):
        count_law_draws.clear()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sample = ensemble_creator.sample_mol_graph(rng=np.random.default_rng(seed), molecule_info=True)
        drawn = int(_outer_draw(count_law_draws))
        tracked = sample[4]
        assert len(tracked.get(first_id, [])) == (drawn + 1) // 2, f"seed {seed}"
        assert len(tracked.get(second_id, [])) == drawn // 2, f"seed {seed}"
        molecule = _sanitized_molecule(sample[0])
        assert len(molecule.GetSubstructMatches(nitrile)) == 1
        assert len(molecule.GetSubstructMatches(dithioester)) == 1
        chain_mass = Descriptors.MolWt(molecule)
        assert chain_mass == pytest.approx(end + sum(tracked.get(first_id, [])) + sum(tracked.get(second_id, [])), abs=0.05)
        deviations.append(chain_mass - law.mw_of_count(drawn))
    assert abs(np.mean(deviations)) < 4 * np.std(deviations, ddof=1) / np.sqrt(len(deviations)), f"{np.mean(deviations):.0f} g/mol off the law"


def test_poisson_at_or_below_its_end_groups_draws_no_block_under_a_negative_offset(count_law_draws):
    """A poisson(Mn) at or below the end-group mass of its object is zero repeat units, also
    where a negative sequence offset puts the line of its masses below the target. A user
    mistake: the RAFT multiblock of 3000 g/mol polystyrene and 5000 g/mol PEG methacrylate
    brush blocks with its 16 kg/mol target typed in kg/mol, poisson(16), far below its
    221.336 g/mol of end groups. A chain of one polystyrene block is 1000 g/mol lighter than
    the mean block, so the sequence offset is about -1000 g/mol and the line of the masses
    starts below zero. Read from that line, the law warned that it draws no block and held
    0.19 blocks per chain, 1.7 % of the chains with two blocks or more. Every chain is now
    the shortest one, a single polystyrene block."""
    smi = RAFT_MULTIBLOCK.replace("poisson(16000)", "poisson(16)") % (*POLYSTYRENE_BLOCK, *PEG_METHACRYLATE_BRUSH_BLOCK)
    with pytest.warns(CountLawBelowEndGroups):
        ensemble_creator = g2rins.G2rins.make(smi).get_graph_creator().get_ensemble_creator()
    end = 68.099 + 153.237  # 2-cyano-2-propyl and dithiobenzoate
    law = ensemble_creator.get_distributions()[0]
    assert ensemble_creator._count_law_bindings[0][1] == pytest.approx(end, abs=0.01)
    assert ensemble_creator._count_law_offsets[0] < -900.0
    assert law.mean_count() == 0.0
    assert law.mean_mw() == pytest.approx(end, abs=0.01)
    polystyrene_id = _object_with_unit_mass(ensemble_creator, 104.152)
    brush_id = _object_with_unit_mass(ensemble_creator, 100.117 + _built_block_mass(400.0, 44.053))
    for seed in range(4):
        count_law_draws.clear()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sample = ensemble_creator.sample_mol_graph(rng=np.random.default_rng(seed), molecule_info=True)
        assert next(units for sto_gen_id, units in count_law_draws if sto_gen_id == 0) == 0, f"seed {seed}"
        assert len(sample[4].get(polystyrene_id, [])) == 1 and not sample[4].get(brush_id), f"seed {seed}"


def test_multiblock_end_groups_are_its_initiator_and_cap(count_law_draws):
    """The end-group mass of a caprolactone / lactide multiblock grown from benzyl alcohol is that
    of its ends, C7H7O and H: 108.140 g/mol. Its chains start with the 2000 g/mol caprolactone
    block, so one with an odd number of blocks holds 250 g/mol more than count times the mean
    block of 1750 g/mol; under flory_schulz(0.25) four chains in seven are odd, a sequence
    offset of +142.857 g/mol. The two were bound together as an end-group mass of 250.997."""
    ensemble_creator = _quiet_creator(CAPROLACTONE_LACTIDE_MULTIBLOCK % ("2000", "1500", "flory_schulz(0.25)"))
    assert ensemble_creator._count_law_bindings[0] == (pytest.approx(1750.0, abs=0.01), pytest.approx(107.132 + 1.008, abs=0.005))
    assert ensemble_creator._count_law_offsets[0] == pytest.approx(250.0 / (2.0 - 0.25), abs=0.01)
    caprolactone_id = _object_with_unit_mass(ensemble_creator, 114.144)
    lactide_id = _object_with_unit_mass(ensemble_creator, 72.063)
    benzyl_ester = Chem.MolFromSmarts("c1ccccc1[CH2][OX2][CX3](=O)")
    hydroxyl = Chem.MolFromSmarts("[OX2;H1][CX4]")
    for seed in range(8):
        count_law_draws.clear()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sample = ensemble_creator.sample_mol_graph(rng=np.random.default_rng(seed), molecule_info=True)
        drawn = int(_outer_draw(count_law_draws))
        assert len(sample[4].get(caprolactone_id, [])) == (drawn + 1) // 2, f"seed {seed}"
        assert len(sample[4].get(lactide_id, [])) == drawn // 2, f"seed {seed}"
        molecule = _sanitized_molecule(sample[0])
        assert len(molecule.GetSubstructMatches(benzyl_ester)) == 1
        assert len(molecule.GetSubstructMatches(hydroxyl)) == 1


def test_impossible_nested_count_budget_fails_at_the_first_attempt():
    """A nested count law only offers the masses of whole repeat units. Under a parent with a
    mass law, whose target is the budget of its nested objects, a lightest mass above every
    target the parent can draw makes each chain impossible: the ensemble fails at the first
    attempt instead of spending its hundred retries. Here the 20 to 30 kg/mol fraction of a
    caprolactone-lactide multiblock is typed in kg/mol, below the 114 g/mol of one
    caprolactone unit; typed in g/mol the same string builds."""
    impossible = _quiet_creator(CAPROLACTONE_LACTIDE_MULTIBLOCK % ("2000", "1500", "uniform(20, 30)"))
    with pytest.raises(AllZeroSamplingWeights):
        impossible.sample_mol_graph(rng=np.random.default_rng(0))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(AllZeroSamplingWeights):
            impossible.create_ensemble(n_samples=5, output_format="smiles", seed=3)
    assert not [warning for warning in caught if issubclass(warning.category, DiscardedSamplingPaths)]

    fraction = _quiet_creator(CAPROLACTONE_LACTIDE_MULTIBLOCK % ("2000", "1500", "uniform(20000, 30000)"))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        molecules = [g2rins.mol_graph_to_rdkit_mol(graph) for graph in fraction.create_ensemble(n_samples=4, output_format="mol_graph", seed=3)]
    assert not [warning for warning in caught if issubclass(warning.category, DiscardedSamplingPaths)]
    assert len(molecules) == 4
    assert all(18000.0 < Descriptors.MolWt(molecule) < 32000.0 for molecule in molecules)


def test_nested_budget_within_roundoff_of_a_block_mass_is_retried_not_fatal():
    """Constructed, not a polymer, and so an exception to the rule that test inputs are real
    polymers (the third such case): no chain target is given to 1e-13 g/mol. The static check
    of nested budgets and the bounded draw must read a budget alike. The draw takes a lattice
    mass within floating-point roundoff as that mass (2e-13 g/mol at the 114.144 g/mol of one
    caprolactone unit, some fourteen float spacings). The static check compared the two floats,
    so a caprolactone-lactide multiblock whose targets all lie from forty spacings to one
    spacing below that mass was called impossible on every chain. The chains whose target
    fell within the roundoff were built all the same (seed 1), and any other raised the fatal
    AllZeroSamplingWeights (seed 0) where only that chain had failed. Both now read the count
    bounds of the block: the string is not dead, a target out of reach fails its own chain,
    which an ensemble retries, and one within roundoff builds benzyl 6-hydroxyhexanoate. A
    range that ends beyond the roundoff stays impossible at the first attempt."""
    reference = _quiet_creator(CAPROLACTONE_LACTIDE_MULTIBLOCK % ("2000", "1500", "uniform(20000, 30000)"))
    caprolactone_id = _object_with_unit_mass(reference, 114.144)
    first_mass = float(reference.get_distributions()[caprolactone_id].first_mw_at_or_above(1.0))
    assert first_mass == pytest.approx(114.144)

    def spacings_below(steps):
        mass = first_mass
        for _ in range(steps):
            mass = float(np.nextafter(mass, 0.0))
        return mass

    def multiblock(lower, upper):
        return _quiet_creator(CAPROLACTONE_LACTIDE_MULTIBLOCK % ("2000", "1500", f"uniform({lower!r}, {upper!r})"))

    creator = multiblock(spacings_below(40), spacings_below(1))
    assert creator.get_distributions()[0].support_mw() == (spacings_below(40), spacings_below(1))
    assert creator._statically_empty_nested_mw_sto_gen_ids == frozenset()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(g2rins.exception.EmptyTruncatedDistributionSupport):
            creator.sample_mol_graph(rng=np.random.default_rng(0))
        sample = creator.sample_mol_graph(rng=np.random.default_rng(1), molecule_info=True)
    molecule = _sanitized_molecule(sample[0])
    assert Descriptors.MolWt(molecule) == pytest.approx(222.284, abs=0.005)
    assert Chem.MolToSmiles(Chem.RemoveHs(molecule)) == Chem.CanonSmiles("OCCCCCC(=O)OCc1ccccc1")

    out_of_reach = multiblock(spacings_below(80), spacings_below(40))
    assert out_of_reach._statically_empty_nested_mw_sto_gen_ids == {caprolactone_id}
    with pytest.raises(AllZeroSamplingWeights):
        out_of_reach.sample_mol_graph(rng=np.random.default_rng(1))


@pytest.mark.parametrize(
    "smi",
    [
        pytest.param(CAPROLACTONE_LACTIDE_MULTIBLOCK % ("0", "1500", "uniform(8000, 12000)"), id="count-law-child-under-a-mass-law"),
        pytest.param(CAPROLACTONE_LACTIDE_MULTIBLOCK % ("0", "1500", "poisson(10000)"), id="count-law-child-under-a-count-law"),
        pytest.param(PEG_METHACRYLATE_BRUSH % ("uniform(0.3, 0.5)", "poisson(10000)"), id="mass-law-child-under-a-count-law"),
    ],
)
def test_mandatory_nested_child_below_floor_fails_once(smi, monkeypatch):
    """In a string with a count law, a nested law that every chain needs and that has no mass at
    or above the 1 g/mol floor of a nested target fails at the first attempt, whatever its
    parent. Two user mistakes: a caprolactone-lactide multiblock of 10 kg/mol whose
    caprolactone block target was left at poisson(0) (the block has no end groups of its own,
    so its one mass is 0 g/mol), and a PEG methacrylate brush of 10 kg/mol whose side-chain
    mass was typed in kg/mol, uniform(0.3, 0.5) for 300 to 500 g/mol. Without any count law in
    the string the second mistake keeps its old error, see
    test_mass_law_child_below_the_floor_fails_chain_by_chain_without_a_count_law."""
    creator = _quiet_creator(smi)
    sample = creator.sample_mol_graph
    attempts = 0

    def counted_sample(*args, **kwargs):
        nonlocal attempts
        attempts += 1
        return sample(*args, **kwargs)

    monkeypatch.setattr(creator, "sample_mol_graph", counted_sample)
    with pytest.raises(AllZeroSamplingWeights):
        creator.create_ensemble(n_samples=1, output_format="smiles", seed=2, max_number_of_discarded_chains=3)
    assert attempts == 1


# Polyether chains that take one of two growth paths: ethylene oxide grows a linear chain and
# glycidol a hyperbranched polyglycerol, each unit of which opens a second port and so ends one
# more H. The chain keeps to the monomer a port starts with. Filled with the shares of the two
# first units and the law of the chain.
ETHYLENE_OXIDE_UNIT, GLYCIDOL_UNIT = 44.053, 74.079  # C2H4O; C3H6O2 with the H of the port it adds
POLYETHER_PATHS = "[<1]CCO[>1], [<2]CC(CO[>2])O[>2]"
GROWTH_PATH_CASES = [
    pytest.param(
        # Methoxide adds ethylene oxide or glycidol first.
        "{[] [<0]CCO[>1]|%s|, [<0]CC(CO[>2])O[>2]|%s|, " + POLYETHER_PATHS + "; CO[>0]; [<0][H], [<1][H], [<2][H] []}|%s|",
        lambda linear: linear * ETHYLENE_OXIDE_UNIT + (1 - linear) * GLYCIDOL_UNIT,
        lambda linear: 32.042,  # CH3O and H on either path
        2000.0,
        1,
        id="first-unit",
    ),
    pytest.param(
        # Every chain adds one ethylene oxide; the unit after it is ethylene oxide or glycidol.
        "{[] [<0]CCO[>3], [<3]CCO[>1]|%s|, [<3]CC(CO[>2])O[>2]|%s|, " + POLYETHER_PATHS + "; CO[>0]; [<0][H], [<1][H], [<2][H], [<3][H] []}|%s|",
        lambda linear: linear * ETHYLENE_OXIDE_UNIT + (1 - linear) * GLYCIDOL_UNIT,
        # One unit of a chain on the glycidol path is the ethylene oxide it began with.
        lambda linear: 32.042 + (1 - linear) * (ETHYLENE_OXIDE_UNIT - GLYCIDOL_UNIT),
        2000.0,
        1,
        id="second-unit",
    ),
    pytest.param(
        # Ethylene glycol grows from both ends, and each end starts with either monomer. A chain
        # with one glycidol arm grows on that arm in the long run, so only chains with two
        # ethylene oxide arms add ethylene oxide.
        "{[] [<0]CCO[>1]|%s|, [<0]CC(CO[>2])O[>2]|%s|, " + POLYETHER_PATHS + "; O([>0])CCO[>0]; [<0][H], [<1][H], [<2][H] []}|%s|",
        lambda linear: linear**2 * ETHYLENE_OXIDE_UNIT + (1 - linear**2) * GLYCIDOL_UNIT,
        None,
        2000.0,
        2,
        id="two-port-start",
    ),
    pytest.param(
        # A methoxy-PEG 750 macroinitiator is extended with ethylene oxide or with glycidol
        # (a linear-hyperbranched block copolymer).
        "{[] [<0]CCO[>1]|%s|, [<0]CC(CO[>2])O[>2]|%s|, " + POLYETHER_PATHS + "; {[] [<]CCO[>]; CO[>]; [<]}|poisson(750)|[>0]; [<0][H], [<1][H], [<2][H] []}|%s|",
        lambda linear: linear * ETHYLENE_OXIDE_UNIT + (1 - linear) * GLYCIDOL_UNIT,
        None,
        3000.0,
        1,
        id="macroinitiator",
    ),
]


def _atom_counts(molecule):
    """Atoms of a molecule by element, its implicit hydrogens included, and its hydroxyl groups."""
    counts = {}
    hydroxyls = 0
    for atom in molecule.GetAtoms():
        counts[atom.GetSymbol()] = counts.get(atom.GetSymbol(), 0) + 1
        counts["H"] = counts.get("H", 0) + atom.GetTotalNumHs()
        hydroxyls += atom.GetSymbol() == "O" and atom.GetTotalNumHs(includeNeighbors=True) == 1
    return counts, hydroxyls


@pytest.mark.parametrize(("linear", "branched"), [("0.99", "0.01"), ("0.5", "0.5")])
@pytest.mark.parametrize(("template", "unit_by_hand", "fixed_by_hand", "target", "linear_hydroxyls"), GROWTH_PATH_CASES)
def test_count_law_binding_weights_growth_paths_by_their_probability(template, unit_by_hand, fixed_by_hand, target, linear_hydroxyls, linear, branched):
    """A port of a chain start can end on one of several growth paths, and a chain is on one of
    them per port. The masses bound to the law are those of each path weighted by the
    probability of reaching it, when each port of the start reaches its alternatives through a
    single-file prefix and the start has no more than 64 combinations of paths: at the first
    repeat unit, after a unit every chain begins with, from each of two ports, or behind a
    nested initiator. The mean over the paths is no chain: the branching path set the long-run
    frequencies whatever its share, so with one port in a hundred on the glycidol path a
    2 kg/mol polyether bound 74.079 g/mol per unit, read 27.0 units per chain and came out at
    1.2 kg/mol."""
    share = float(linear)
    creator = _quiet_creator(template % (linear, branched, f"poisson({target:g})"))
    unit, end = creator._count_law_bindings[0]
    fixed = end + creator._count_law_offsets[0]
    law = creator.get_distributions()[0]
    assert unit == pytest.approx(unit_by_hand(share), abs=0.005)
    assert law.mean_count() == pytest.approx((target - fixed) / unit)
    if fixed_by_hand is not None:
        assert fixed == pytest.approx(fixed_by_hand(share), abs=0.005)
        # The same masses whatever the law: a most probable distribution of 50 units on average.
        flory = _quiet_creator(template % (linear, branched, "flory_schulz(0.02)")).get_distributions()[0]
        assert flory.mean_mw() == pytest.approx(fixed_by_hand(share) + 50 * unit_by_hand(share), abs=0.05)
    if linear != "0.99":
        return
    n_samples = 300
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        molecules = [g2rins.mol_graph_to_rdkit_mol(graph) for graph in creator.create_ensemble(n_samples=n_samples, output_format="mol_graph", seed=0)]
    mn = np.mean([Descriptors.MolWt(molecule) for molecule in molecules])
    assert mn == pytest.approx(target, rel=0.04), f"Mn {mn:.0f} for a target of {target:g}"
    branched_chains = 0
    for molecule in molecules:
        counts, hydroxyls = _atom_counts(molecule)
        # A saturated polyether, linear or branched: CnH2n+2Om, with one hydroxyl per chain end.
        assert set(counts) == {"C", "H", "O"} and counts["H"] == 2 * counts["C"] + 2
        assert hydroxyls >= linear_hydroxyls
        branched_chains += hydroxyls > linear_hydroxyls
    assert branched_chains <= 0.06 * n_samples, f"{branched_chains} of {n_samples} chains on the glycidol path"


@pytest.mark.parametrize(
    "smi",
    [
        pytest.param("{[] [<0]CCO[>1]|0.95|, [<0]CC[>4]|0.05|, [<1]CCO[>1]; CO[>0]; [<0][H], [<1][H], [<4][H] []}|%s|", id="at-the-first-unit"),
        pytest.param("{[] [<0]CCO[>1], [<5]OC[>4], [<1]CCO[>1]; CO[>0]|0.95|, C[>5]|0.05|; [<0][H], [<1][H], [<4][H], [<5][H] []}|%s|", id="at-the-start"),
    ],
)
def test_count_law_binding_leaves_out_a_growth_path_that_dies(smi):
    """A path that dies out holds no chain of the counts beyond its last unit: the sampler
    rejects those chains, so the masses bound to the law are those of the paths that grow.
    A methoxide-initiated PEG of 2 kg/mol in which one methoxide in twenty is alkylated before
    it adds a monomer, written as a first unit without a growing port (ethyl methyl ether) or
    as a second chain start (dimethyl ether). The lost molecule is in no ensemble. Counted
    into the repeat-unit mass, it bound 43.3 and 43.4 g/mol per unit and no end groups, and
    the PEG chains came out 3.6 % and 3.0 % heavy."""
    creator = _quiet_creator(smi % "poisson(2000)")
    unit, end = creator._count_law_bindings[0]
    assert unit == pytest.approx(ETHYLENE_OXIDE_UNIT, abs=0.005)
    assert end == pytest.approx(32.042, abs=0.005)  # CH3O and H
    assert creator._count_law_offsets[0] == pytest.approx(0.0, abs=0.005)
    assert creator.get_distributions()[0].mean_count() == pytest.approx((2000 - 32.042) / ETHYLENE_OXIDE_UNIT, abs=0.01)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        molecules = [g2rins.mol_graph_to_rdkit_mol(graph) for graph in creator.create_ensemble(n_samples=300, output_format="mol_graph", seed=0)]
    mn = np.mean([Descriptors.MolWt(molecule) for molecule in molecules])
    assert mn == pytest.approx(2000.0, rel=0.04), f"Mn {mn:.0f} for a target of 2000"
    for molecule in molecules:
        counts, hydroxyls = _atom_counts(molecule)
        # Methoxy-PEG, CH3O(C2H4O)nH: C2n+1 H4n+4 On+1 with at least one ethylene oxide.
        units = counts["O"] - 1
        assert units >= 1 and counts == {"C": 2 * units + 1, "H": 4 * units + 4, "O": units + 1} and hydroxyls == 1


def test_parent_binds_the_mass_of_a_log_normal_side_chain_above_the_floor():
    """A nested mass law enters its parent at the mean of the targets drawn for it, which lie
    above 1 g/mol. A PEG methacrylate brush of 20 kg/mol whose side chains follow
    log_normal(400, 1.2): nothing of that law lies below the floor, so a repeat unit weighs the
    methacrylate with its methyl end, 100.117 g/mol, and 400 g/mol of side chain.

    The second law is constructed, not a polymer, and so an exception to the rule that test
    inputs are real polymers: no side chain has a dispersity of 100. It is what puts mass below
    the floor (14 % of the draws of log_normal(100, 100) lie below 1 g/mol), so the mean above
    the floor, 116.426 g/mol, differs from the law's mean of 100 g/mol, and a parent that
    bound the plain mean would fail here. With the real law the two means are both 400."""
    creator = _quiet_creator(PEG_METHACRYLATE_BRUSH % ("log_normal(400,1.2)", "poisson(20000)"))
    assert creator.get_distributions()[1].mean_mw_above(1.0) == pytest.approx(400.0)
    assert creator._count_law_bindings[0][0] == pytest.approx(100.117 + 400.0, abs=0.005)
    constructed = _quiet_creator(PEG_METHACRYLATE_BRUSH % ("log_normal(100,100)", "poisson(20000)"))
    side_chain = constructed.get_distributions()[1]
    assert side_chain.mean_mw() == pytest.approx(100.0)
    assert side_chain.mean_mw_above(1.0) == pytest.approx(116.4262032808)
    assert constructed._count_law_bindings[0][0] == pytest.approx(100.117 + 116.426, abs=0.005)


def test_optional_nested_child_below_floor_keeps_viable_chains():
    """A nested count law without a mass at or above the 1 g/mol floor that only some chains
    need leaves the other chains to be built. A user mistake: methyl methacrylate chains and
    PEG methacrylate brush chains of 8 to 12 kg/mol from the same ATRP initiator, written as
    two chain starts, with the side-chain target of the brush left at poisson(0). A chain that
    starts as a brush fails at its first side chain; a PMMA chain is sampled."""
    creator = _quiet_creator(
        "{[] [<1]CC(C)(C(=O)OC)[>1], [<2]CC(C)(C(=O)O{[>] [<]CCO[>];; [<]}|poisson(0)|C)[>2]; CCOC(=O)C(C)(C)[>1], CCOC(=O)C(C)(C)[>2]; [<1]Br, [<2]Br []}|uniform(8000, 12000)|"
    )
    assert creator._statically_empty_nested_mw_sto_gen_ids == {1}
    outcomes = set()
    for seed in range(16):
        try:
            creator.sample_mol_graph(rng=np.random.default_rng(seed))
        except g2rins.exception.EmptyTruncatedDistributionSupport:
            outcomes.add("empty")
        else:
            outcomes.add("sampled")
        if len(outcomes) == 2:
            break
    assert outcomes == {"empty", "sampled"}


def test_mass_law_child_below_the_floor_fails_chain_by_chain_without_a_count_law(monkeypatch):
    """A string without any count law keeps the error it always had. A user mistake: a PEG
    methacrylate brush of 8 to 12 kg/mol whose side-chain mass was typed in kg/mol,
    uniform(0.3, 0.5) for 300 to 500 g/mol. No side-chain target lies at or above the 1 g/mol
    floor, so every chain fails at its first side chain and the ensemble raises
    EmptyTruncatedDistributionSupport once its retries are spent. The static check of nested
    targets reads the floor only in a string with a count law; read here too, it made this
    string raise AllZeroSamplingWeights at the first attempt instead."""
    creator = _quiet_creator(PEG_METHACRYLATE_BRUSH % ("uniform(0.3, 0.5)", "uniform(8000, 12000)"))
    assert creator._statically_empty_nested_mw_sto_gen_ids == frozenset()
    sample = creator.sample_mol_graph
    attempts = 0

    def counted_sample(*args, **kwargs):
        nonlocal attempts
        attempts += 1
        return sample(*args, **kwargs)

    monkeypatch.setattr(creator, "sample_mol_graph", counted_sample)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(g2rins.exception.EmptyTruncatedDistributionSupport):
            creator.create_ensemble(n_samples=1, output_format="smiles", seed=2, max_number_of_discarded_chains=3)
    assert attempts > 1


def test_count_law_targets_typed_in_kg_per_mol_build_the_shortest_chains():
    """Count laws that ask for less than one repeat unit are built with one: a parent sees the
    mass of the chains its nested objects build, so its own target leaves room for them. A
    caprolactone-lactide multiblock with every target typed in kg/mol (2, 1.5 and 20 for
    2000, 1500 and 20000 g/mol) warns that the chain target lies below the end groups and
    returns its shortest chain, benzyl 6-hydroxyhexanoate. Read at their means, the 114 g/mol
    caprolactone unit never fitted under the parent's 107.132 g/mol and the ensemble failed."""
    smi = CAPROLACTONE_LACTIDE_MULTIBLOCK % ("2", "1.5", "poisson(20)")
    with pytest.warns(CountLawBelowEndGroups):
        ensemble_creator = g2rins.G2rins.make(smi).get_graph_creator().get_ensemble_creator()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        molecules = [g2rins.mol_graph_to_rdkit_mol(graph) for graph in ensemble_creator.create_ensemble(n_samples=20, output_format="mol_graph", seed=8)]
    assert not [warning for warning in caught if issubclass(warning.category, DiscardedSamplingPaths)]
    assert len(molecules) == 20
    assert {Chem.MolToSmiles(Chem.RemoveHs(molecule)) for molecule in molecules} == {Chem.CanonSmiles("OCCCCCC(=O)OCc1ccccc1")}
    assert Descriptors.MolWt(molecules[0]) == pytest.approx(222.284, abs=0.01)


def test_nested_objects_of_a_zero_count_parent_follow_their_own_law():
    """A parent read with zero repeat units still builds one, and a parent that stops on a
    count sets no mass budget: the nested objects of that one unit are drawn from their own
    law. A PEG methacrylate brush whose backbone target is typed in kg/mol (10 for 10000
    g/mol) returns one methacrylate unit between the initiator and Br, with a whole side
    chain of about nine ethylene oxide units and its methyl end. Cut at the parent's mass, 18
    of 20 side chains held two ethylene oxide units and ended in a hydroxyl."""
    smi = PEG_METHACRYLATE_BRUSH % ("poisson(400)", "poisson(10)")
    with pytest.warns(CountLawBelowEndGroups):
        ensemble_creator = g2rins.G2rins.make(smi).get_graph_creator().get_ensemble_creator()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        molecules = [g2rins.mol_graph_to_rdkit_mol(graph) for graph in ensemble_creator.create_ensemble(n_samples=20, output_format="mol_graph", seed=8)]
    assert not [warning for warning in caught if issubclass(warning.category, DiscardedSamplingPaths)]
    ester = Chem.MolFromSmarts("[CX3](=O)[OX2]")
    methyl_ether = Chem.MolFromSmarts("[CH3][OX2][CH2]")
    ethylene_oxide_units = []
    for molecule in molecules:
        assert len(molecule.GetSubstructMatches(ester)) == 2  # the initiator and one methacrylate unit
        assert len(molecule.GetSubstructMatches(methyl_ether)) == 1
        assert sum(1 for atom in molecule.GetAtoms() if atom.GetSymbol() == "Br") == 1
        ethylene_oxide_units.append((Descriptors.MolWt(molecule) - 115.152 - 79.904 - 100.117) / 44.053)
    assert ethylene_oxide_units == pytest.approx(np.round(ethylene_oxide_units), abs=0.01)
    assert 7.0 < np.mean(ethylene_oxide_units) < 11.0, f"{np.mean(ethylene_oxide_units):.1f} ethylene oxide units per side chain"


def _tracked_instances(monkeypatch):
    """Trackers of the chains sampled while the returned list is alive: the tracker that
    terminates last is the one that finished the chain (a rollback swaps a copy in)."""
    trackers = []
    tracker_class = g2rins.ensemble_creator._StochasticObjectTracker
    original = tracker_class.terminate

    def recording(tracker, *args, **kwargs):
        trackers.append(tracker)
        return original(tracker, *args, **kwargs)

    monkeypatch.setattr(tracker_class, "terminate", recording)
    return trackers


COUNT_KEPT_CASES = [
    # The object is entered from the atoms before it: its first unit is placed by the global transition.
    pytest.param(PDMS, id="pdms-entered-from-outside"),
    # Polystyrene from sec-butyllithium, with the hydrogen end declared inside the object.
    pytest.param("CCC(C){[>] [<]CC(c1ccccc1)[>]; ; [<][H] []}|poisson(5000)|", id="polystyrene-entered-from-outside-capped"),
    pytest.param("CCC(C){[>][<]CC(c1ccccc1)[>];;[<]}|poisson(5000)|{[>][<]CC(C)(C(=O)OC)[>];;[<]}|poisson(5000)|[H]", id="polystyrene-block-pmma"),
    # Four-arm star PEG from pentaerythritol, and hyperbranched polyethylenimine from ammonia: several ports grow at once.
    pytest.param("{[] [<]CCO[>]; C(CO[>])(CO[>])(CO[>])CO[>]; [<][H] []}|poisson(2000)|", id="four-arm-star-peg"),
    pytest.param("{[] [<]CCN([>])[>]; N[>]; [<][H] []}|poisson(1500)|", id="hyperbranched-polyethylenimine"),
    # A nested object inside the repeat unit, and one that starts the chain (the polystyrene grown from it has no count to hold).
    pytest.param(PEG_METHACRYLATE_BRUSH % ("poisson(400)", "poisson(10000)"), id="peg-methacrylate-brush"),
    pytest.param(PEG_MACROINITIATOR_POLYSTYRENE, id="peg-macroinitiator"),
    # Nested objects as the repeat units, alternating from one start.
    pytest.param(CAPROLACTONE_LACTIDE_MULTIBLOCK % ("2000", "1500", "poisson(8000)"), id="multiblock"),
    # The same from the two hydroxyls of butanediol. The sampler builds a nested block that both arms
    # reach as one instance growing on both, so the Mn of its law is that of the two halves together
    # (2000 and 1500 g/mol per arm here); growth that reaches the live instance again is no further
    # repeat unit of the parent.
    pytest.param(CAPROLACTONE_LACTIDE_MULTIBLOCK.replace("c1ccccc1CO[>]", "O([>])CCCCO[>]") % ("4000", "3000", "poisson(16000)"), id="multiblock-from-butanediol"),
    # Blocks in random order: a nested object that follows itself starts a new instance, whose first unit counts.
    pytest.param(
        "{[] [<]{[>] [<]C(=O)CCCCCO[>];; [<]}|poisson(2000)|[>], [<]{[>] [<]C(=O)C(C)O[>];; [<]}|poisson(1500)|[>]; c1ccccc1CO[>]; [<][H] []}|poisson(8000)|",
        id="multiblock-in-random-order",
    ),
    # Three levels: RAFT multiblock (2-cyano-2-propyl dithiobenzoate) of PEG methacrylate brush blocks and polystyrene blocks.
    pytest.param(
        "{[] [<]{[>] [<]CC(C)(C(=O)O{[>] [<]CCO[>];; [<]}|poisson(400)|C)[>];; [<]}|poisson(5000)|[>1], [<1]{[>] [<]CC(c1ccccc1)[>];; [<]}|poisson(3000)|[>];"
        " N#CC(C)(C)[>]; [<,<1]SC(=S)c1ccccc1 []}|poisson(16000)|",
        id="brush-multiblock-three-levels",
    ),
]


@pytest.mark.parametrize("smi", COUNT_KEPT_CASES)
def test_every_count_law_instance_holds_its_drawn_count(monkeypatch, smi):
    """Every instance of a count-law object, nested ones included, ends with the repeat units
    drawn for it (one for a zero draw), however the object is entered."""
    ensemble_creator = _quiet_creator(smi)
    trackers = _tracked_instances(monkeypatch)
    checked = 0
    for seed in range(12):
        trackers.clear()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mol_graph = ensemble_creator.sample_mol_graph(rng=np.random.default_rng(seed))
        _sanitized_molecule(mol_graph)
        tracker = trackers[-1]
        for instance in tracker._stochastic_atom_id_to_gen_id:
            target = tracker.target_units(instance)
            if target is not None:
                checked += 1
                assert tracker.placed_units(instance) == max(target, 1), f"seed {seed}, instance {instance}"
    assert checked >= 12


def test_object_entered_from_outside_builds_the_drawn_units(count_law_draws):
    """Counted from the molecule itself: a PDMS of 2 kg/mol holds the dimethylsiloxane units
    drawn for it between its butyl start and its trimethylsilyl end (the first of them is
    placed by the transition from the atoms before the object)."""
    ensemble_creator = _quiet_creator(PDMS)
    for seed in range(25):
        count_law_draws.clear()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mol_graph = ensemble_creator.sample_mol_graph(rng=np.random.default_rng(seed))
        silicon = sum(1 for _node, data in mol_graph.nodes(data=True) if data.get("atomic_num") == 14)
        assert silicon - 1 == _outer_draw(count_law_draws), f"seed {seed}"  # the end group holds one silicon


# String, the Poisson objects whose chains all start from a nested object, and the chains to sample.
GROWN_FROM_A_NESTED_OBJECT_CASES = [
    pytest.param(ABC_TRIBLOCK, {0, 1}, 8, id="abc-triblock"),
    pytest.param(PLURONIC % ("440", "2200"), {0}, 25, id="peo-ppo-peo-model-triblock"),
    pytest.param(PEG_MACROINITIATOR_POLYSTYRENE, {0}, 25, id="peg-macroinitiator"),
    # A user mistake, kept for the limit it shows: the nested target is cut at the target of its parent.
    pytest.param(OVERLAPPING_PEG_PPO_DIBLOCK, {0}, 40, id="overlapping-peg-ppo-diblock"),
]


@pytest.mark.parametrize(("smi", "grown_from_nested", "chains"), GROWN_FROM_A_NESTED_OBJECT_CASES)
def test_poisson_object_grown_from_a_nested_object_reaches_the_mass_of_its_count(monkeypatch, smi, grown_from_nested, chains):
    """The law of a Poisson object whose chains all start from a nested object, and whose repeat
    units hold no nested object, is that of everything grown up to its level. Its nested
    initiator differs in mass from chain to chain, so the chain is grown to the molecular
    weight of the count drawn for it, as under a mass law: it ends within
    one repeat unit of that target (or with the single unit a chain holds at least), and the
    target limits the one of the nested object. Stopped on the count of its own units instead,
    the whole chain added the spread of its blocks: the PEO-b-PHEMA-b-PtBA triblock had a
    dispersity of 1.010 where poisson(10000) gives 1.005, and the lengths of its PEO and PHEMA
    blocks lost their correlation (0.00 for -0.51). Every other count-law object in the string
    still holds the count drawn for it."""
    ensemble_creator = _quiet_creator(smi)
    assert set(ensemble_creator._count_law_bindings) - ensemble_creator._counted_units.count_stopped == grown_from_nested
    trackers = _tracked_instances(monkeypatch)
    for seed in range(chains):
        trackers.clear()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mol_graph = ensemble_creator.sample_mol_graph(rng=np.random.default_rng(seed))
        molecule = _sanitized_molecule(mol_graph)
        tracker = trackers[-1]
        target_mass, built_mass = tracker.sto_atom_id_expected_molw, tracker.sto_atom_id_actual_molw
        for instance, sto_gen_id in tracker._stochastic_atom_id_to_gen_id.items():
            parents = tracker.parent_map.get(instance, [])
            if parents and tracker._stochastic_atom_id_to_gen_id[parents[-1]] in grown_from_nested:
                assert target_mass[instance] <= target_mass[parents[-1]], f"seed {seed}, instance {instance}"
            if sto_gen_id in grown_from_nested:
                assert tracker.target_units(instance) is None
                unit_mass = ensemble_creator._count_law_bindings[sto_gen_id][0]
                assert abs(built_mass[instance] - target_mass[instance]) < unit_mass or tracker.placed_units(instance) <= 1, f"seed {seed}, instance {instance}"
                if not parents:
                    assert built_mass[instance] == pytest.approx(Descriptors.MolWt(molecule), abs=0.01)
            elif tracker.target_units(instance) is not None:
                assert tracker.placed_units(instance) == max(tracker.target_units(instance), 1), f"seed {seed}, instance {instance}"


def test_poisson_blocks_grown_from_a_nested_block_follow_the_law_of_the_whole_chain():
    """Pluronic P123, poly(ethylene oxide) grown from both ends of a poly(propylene oxide) block
    of 4080 g/mol to 5800 g/mol in all: poisson(5800) is the law of the whole chain, with the
    spread of its 39 ethylene oxide units (275 g/mol), whatever the central block weighs, so a
    chain with a heavy central block holds fewer ethylene oxide units. With the ethylene oxide
    units counted on their own, the whole chain also carried the spread of the central block
    (483 g/mol): 556 g/mol in all, and no correlation between the two."""
    ensemble_creator = _quiet_creator(PLURONIC % ("4080", "5800"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ensemble = ensemble_creator.create_ensemble(n_samples=50, output_format="smiles", ensemble_info=True, seed=3)
    whole = np.asarray(ensemble.mol_weights[0], dtype=float)
    central = np.asarray(ensemble.mol_weights[1], dtype=float)
    assert len(whole) == len(central) == 50
    law = ensemble_creator.get_distributions()[0]
    law_spread = np.sqrt(law.mean_count()) * 44.053
    assert law_spread == pytest.approx(275.0, abs=1.0)
    assert abs(whole.mean() - 5800.0) < 4 * law_spread / np.sqrt(len(whole)), f"Mn {whole.mean():.0f} g/mol"
    assert 0.7 * law_spread < whole.std(ddof=1) < 1.4 * law_spread, f"spread {whole.std(ddof=1):.0f} g/mol"
    # The tracked masses are those of the molecules returned.
    assert [Descriptors.MolWt(Chem.MolFromSmiles(chain)) for chain in ensemble.chains] == pytest.approx(whole, abs=0.05)
    assert np.corrcoef(central, whole - central)[0, 1] < -0.6


def test_flory_schulz_object_grown_from_a_nested_object_holds_its_drawn_count(count_law_draws):
    """A flory_schulz law is one of the object's own repeat units, so the object stops on its
    count also where its chains start from a nested object. PMMA grown from a methoxy-PEG 2000
    macro-azo initiator holds the methyl methacrylate units drawn for it, in one block. Grown
    to the mass of the count instead, a chain whose target the PEG block had already met got a
    second PMMA block or none: 11 second blocks and 7 chains without a methacrylate unit in
    600 chains."""
    ensemble_creator = _quiet_creator(PEG_AZO_MACROINITIATOR_PMMA)
    assert ensemble_creator._counted_units.count_stopped == set(ensemble_creator._count_law_bindings) == {0, 1}
    methacrylate = Chem.MolFromSmarts("[$([CX4][CH3])]C(=O)O[CH3]")  # one per unit, the hydrogen-capped last one included
    for seed in range(40):
        count_law_draws.clear()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            molecule = _sanitized_molecule(ensemble_creator.sample_mol_graph(rng=np.random.default_rng(seed)))
        assert [sto_gen_id for sto_gen_id, _units in count_law_draws].count(0) == 1, f"seed {seed}"
        assert len(molecule.GetSubstructMatches(methacrylate)) == _outer_draw(count_law_draws), f"seed {seed}"


def test_brush_grown_from_a_nested_object_keeps_the_methyl_end_of_every_side_chain(count_law_draws):
    """A Poisson object whose repeat units carry a nested object stops on its count also where its
    chains start from a nested object: a mass target would cut the targets of the nested objects.
    In a poly(PEG methyl ether methacrylate) brush grown from a methoxy-PEG 2000 macroinitiator
    the backbone holds the methacrylate units drawn for it and every side chain ends in its
    methyl group."""
    ensemble_creator = _quiet_creator(PEG_MACROINITIATOR_PEG_METHACRYLATE_BRUSH)
    assert ensemble_creator._counted_units.count_stopped == set(ensemble_creator._count_law_bindings) == {0, 1, 2}
    ester = Chem.MolFromSmarts("[CX3](=O)[OX2]")
    methyl_ether = Chem.MolFromSmarts("[CH3][OX2][CH2]")
    for seed in range(12):
        count_law_draws.clear()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            molecule = _sanitized_molecule(ensemble_creator.sample_mol_graph(rng=np.random.default_rng(seed)))
        side_chains = len(molecule.GetSubstructMatches(ester)) - 1  # the linker of the macroinitiator holds one ester
        assert side_chains == _outer_draw(count_law_draws), f"seed {seed}"
        assert len(molecule.GetSubstructMatches(methyl_ether)) == side_chains + 1, f"seed {seed}"  # the PEG block starts with one more
        assert sum(1 for atom in molecule.GetAtoms() if atom.GetSymbol() == "Br") == 1, f"seed {seed}"


def test_chains_from_a_small_and_a_nested_initiator_hold_the_drawn_count_alike(count_law_draws):
    """An object that starts from a small initiator in some chains and from a nested object in
    the others stops on its count in both. PMMA grown in one pot from ethyl 2-bromoisobutyrate
    and from a methoxy-PEG 5000 macroinitiator, poisson(10000): every chain holds the methyl
    methacrylate units drawn for it, about 74, whichever initiator it started from. Grown to
    the mass of the count instead, the chains of the two kinds differed by the PEG block: 99.6
    units from the small initiator and 49.3 from the macroinitiator in 200 chains."""
    ensemble_creator = _quiet_creator(PMMA_FROM_TWO_INITIATORS)
    assert ensemble_creator._counted_units.count_stopped == set(ensemble_creator._count_law_bindings) == {0, 1}
    methacrylate = Chem.MolFromSmarts("[$([CX4][CH3])]C(=O)O[CH3]")
    ethylene_oxide = Chem.MolFromSmarts("[CH2][OX2][CH2]")
    units = {True: [], False: []}  # with and without the PEG block
    for seed in range(30):
        count_law_draws.clear()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            molecule = _sanitized_molecule(ensemble_creator.sample_mol_graph(rng=np.random.default_rng(seed)))
        placed = len(molecule.GetSubstructMatches(methacrylate))
        assert placed == _outer_draw(count_law_draws), f"seed {seed}"
        units[molecule.HasSubstructMatch(ethylene_oxide)].append(placed)
    assert min(len(units[True]), len(units[False])) >= 8
    assert abs(np.mean(units[True]) - np.mean(units[False])) < 10, f"{np.mean(units[True]):.1f} and {np.mean(units[False]):.1f} units"


def test_chains_from_two_nested_initiators_hold_the_drawn_count_alike(count_law_draws):
    """An object whose chains start from two different nested objects stops on its count, as one
    that also starts from a small initiator does. PMMA grown in one pot from a methoxy-PEG 750
    and a methoxy-PEG 5000 macroinitiator, poisson(10000): every chain holds the methyl
    methacrylate units drawn for it, about 70, on either macroinitiator. Grown to the mass of the
    count instead, the chains on the heavier macroinitiator held fewer units: 91.8 on the PEG 750
    and 49.8 on the PEG 5000 in 120 chains."""
    ensemble_creator = _quiet_creator(PMMA_FROM_A_SHORT_AND_A_LONG_PEG_MACROINITIATOR)
    assert ensemble_creator._counted_units.count_stopped == set(ensemble_creator._count_law_bindings) == {0, 1, 2}
    methacrylate = Chem.MolFromSmarts("[$([CX4][CH3])]C(=O)O[CH3]")
    ether = Chem.MolFromSmarts("[CH2][OX2][CH2]")
    units = {True: [], False: []}  # on the PEG 5000 and on the PEG 750 macroinitiator
    for seed in range(30):
        count_law_draws.clear()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            molecule = _sanitized_molecule(ensemble_creator.sample_mol_graph(rng=np.random.default_rng(seed)))
        placed = len(molecule.GetSubstructMatches(methacrylate))
        assert placed == _outer_draw(count_law_draws), f"seed {seed}"
        units[len(molecule.GetSubstructMatches(ether)) > 50].append(placed)  # about 15 and 110 ether links
    assert min(len(units[True]), len(units[False])) >= 8
    assert abs(np.mean(units[True]) - np.mean(units[False])) < 10, f"{np.mean(units[True]):.1f} and {np.mean(units[False]):.1f} units"


def test_count_law_parent_sets_no_mass_budget_for_nested_units():
    """A parent that stops on a count does not cut the targets of its nested objects at the
    mass that count stands for. In a caprolactone-lactide multiblock of two blocks per chain
    on average, half the chains hold a single caprolactone block, which still follows its own
    poisson(2000). Cut at the parent's one-block mass, the caprolactone blocks of 300 chains
    averaged 1804 g/mol, nine standard errors below their law."""
    ensemble_creator = _quiet_creator(CAPROLACTONE_LACTIDE_MULTIBLOCK % ("2000", "1500", "flory_schulz(0.5)"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ensemble = ensemble_creator.create_ensemble(n_samples=200, output_format="smiles", ensemble_info=True, seed=1)
    law = ensemble_creator.get_distributions()
    for sto_gen_id in (0, 1, 2):
        masses = np.asarray(ensemble.mol_weights[sto_gen_id], dtype=float)
        assert abs(masses.mean() - law[sto_gen_id].mean_mw()) < 4 * masses.std(ddof=1) / np.sqrt(len(masses)), f"object {sto_gen_id}: {masses.mean():.0f} g/mol"


def test_count_law_estimate_survives_a_law_without_a_mean():
    """A mass law with its bounds in the wrong order (uniform(600, 300) for the side chains of
    a PEG methacrylate brush) has no mean: the estimate must not wait for a repeat-unit count
    it can never reach. The sampler is the one that reports the law."""
    ensemble_creator = _quiet_creator(PEG_METHACRYLATE_BRUSH % ("uniform(600, 300)", "poisson(10000)"))
    assert 0 in ensemble_creator._count_law_bindings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(RuntimeError, match="NaN distribution support"):
            ensemble_creator.sample_mol_graph(rng=np.random.default_rng(0))


def test_open_port_without_an_end_group_takes_its_hydrogens():
    """An open port no level caps ends with the hydrogens of its atom, which belong to the mass
    a repeat unit adds. Hyperbranched polyethylenimine grown from ammonia and written without
    end groups: every aziridine unit adds its C2H5N, 43.069 g/mol, and the chain start is
    ammonia, 17.031 g/mol (42.061 and 16.023 without those hydrogens)."""
    ensemble_creator = _quiet_creator("{[] [<]CCN([>])[>]; N[>]; []}|poisson(1500)|")
    assert ensemble_creator._count_law_bindings[0] == (pytest.approx(43.069, abs=0.01), pytest.approx(17.031, abs=0.01))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        molecules = [g2rins.mol_graph_to_rdkit_mol(graph) for graph in ensemble_creator.create_ensemble(n_samples=5, output_format="mol_graph", seed=0)]
    aziridine_units = [(Descriptors.MolWt(molecule) - 17.031) / 43.069 for molecule in molecules]
    assert aziridine_units == pytest.approx(np.round(aziridine_units), abs=0.01)
    assert all({atom.GetSymbol() for atom in molecule.GetAtoms()} <= {"C", "H", "N"} for molecule in molecules)
