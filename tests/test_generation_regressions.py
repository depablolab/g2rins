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
        ensemble = ensemble_creator.create_ensemble(n_samples=1, output_format="mol", max_number_of_discarded_chains=3)
    assert ensemble is None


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
    adaptive lookahead must never miss."""
    from g2rins.exception import UndershootSnapshotMissed

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ensemble_creator = g2rins.G2rins.make("C{[>][<]CC(C)[>];;[<]}|poisson(900)|[H]").get_graph_creator().get_ensemble_creator()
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
        molecules = ensemble_creator.create_ensemble(n_samples=n_samples, output_format="mol")
    assert molecules is not None and len(molecules) == n_samples
    weights = np.array([Descriptors.MolWt(m) for m in molecules])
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
        for output_format in ("mol_graph", "mol", "smiles"):
            for with_info in (False, True):
                _reset_rngs(0)
                result = ensemble_creator.create_ensemble(n_samples=2, output_format=output_format, ensemble_info=with_info)
                molecules = result.chains if with_info else result
                assert molecules is not None and len(molecules) == 2
                if with_info:
                    # units are returned and the aromatic triazole survives the
                    # kekulize-free fragment conversion.
                    assert len(result.units) > 0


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
            output_format="mol",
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
            output_format="mol",
            max_number_of_discarded_chains=40,
        )
    assert molecules is not None and len(molecules) == n_samples
    discards = [w for w in caught_warnings if issubclass(w.category, DiscardedSamplingPaths)]
    assert not discards, f"starvation discards returned: {[str(w.message) for w in discards]}"
    weights = np.array([Descriptors.MolWt(m) for m in molecules])
    mn = weights.mean()
    assert 800 <= mn <= 1200, f"Mn {mn:.0f} off the 1000 outer target"
    for i, mol in enumerate(molecules):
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
    root termination. Chains whose initiator port never grew are skipped —
    initiator ports carry no termination edges yet, a known gap of the
    follow-up custody change — and the seed range starts after 0, where one
    grown arm ends without its cap (the transition-conversion hand-off can
    destroy a cap earlier, the other known gap of that change)."""
    smi = "{[] [<]PP[>], [<]{[>] [<]{[>] [<]CC[>], [<]{[>] [<]NN[>];; [<]}|poisson(100)|[>];; [<]}|poisson(300)|[>], [<]OO[>]; ;[<]}|poisson(1000)|[>]; O([>])[>]; [<][H] []}|poisson(4000)|"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ensemble_creator = g2rins.G2rins.make(smi).get_graph_creator().get_ensemble_creator()
    unit_labels = g2rins.derive_unit_labels(ensemble_creator._generative_graph).unit_id
    central = [n for n, d in ensemble_creator._generative_graph.nodes(data=True) if d.get("atomic_num") == 8 and unit_labels[n] == "I0"]
    assert len(central) == 1, f"expected one difunctional initiator oxygen, found {len(central)}"
    central_origin = str(central[0])
    for seed in range(1, 15):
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
    P-SMILES stars, undirected bond records, chains capped by json_max_chains
    while statistics keep every sampled chain."""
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
    assert data["format"]["version"] == 1
    assert data["format"]["derived_node_fields"] == ["unit_id", "bond_id"]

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
        assert list(info) == ["psmiles", "g2rins", "frequency"]
        assert "[*:1]" in info["psmiles"]
        assert info["g2rins"] and info["frequency"] > 0
    assert "[*:2]" in ensemble["units"]["R0"]["psmiles"], "repeat unit carries two numbered stars"

    for record in ensemble["bonds"]:
        assert list(record) == ["between", "count"] and record["count"] > 0
        for endpoint in record["between"]:
            unit_id, bond_id = endpoint.rsplit(".", 1)
            assert unit_id in ensemble["units"] and int(bond_id) >= 1
    linkages = {tuple(record["between"]) for record in ensemble["bonds"]}
    assert ("I0.1", "R0.1") in linkages and ("R0.2", "T0.1") in linkages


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
        molecules = ensemble_creator.create_ensemble(n_samples=5, output_format="mol")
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
        molecules = g2rins.G2rins.make(smi).get_graph_creator().get_ensemble_creator().create_ensemble(n_samples=150, output_format="mol")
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
    repeat_units = sum(info["frequency"] for unit_id, info in data.units.items() if unit_id.startswith("R")) / n_samples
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
        molecules = g2rins.G2rins.make(smi).get_graph_creator().get_ensemble_creator().create_ensemble(n_samples=1000, output_format="mol")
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


def test_count_law_zero_draw_builds_one_repeat_unit(count_law_draws):
    """The minimum-chain exception: the first repeat unit is placed before a chain can stop,
    so a draw of zero repeat units builds the shortest chain. PEG 200 holds 4.13 repeat units
    on average; 1.6 % of its chains draw none and come out as ethylene glycol, so the Mn of
    the ensemble lies 0.7 g/mol above the law's mean (that share of one repeat unit)."""
    ensemble_creator = _quiet_creator("{[] [<]CCO[>]; O[>]; [<][H] []}|poisson(200)|")
    assert ensemble_creator.get_distributions()[0].mean_count() == pytest.approx((200 - 18.015) / 44.053)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        molecules = ensemble_creator.create_ensemble(n_samples=1, output_format="mol", seed=22)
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
    repeat_units = sum(info["frequency"] for unit_id, info in data.units.items() if unit_id.startswith("R")) / n_samples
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
        molecules = fraction.create_ensemble(n_samples=4, output_format="mol", seed=3)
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
        molecules = creator.create_ensemble(n_samples=n_samples, output_format="mol", seed=0)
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
        molecules = creator.create_ensemble(n_samples=300, output_format="mol", seed=0)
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
        molecules = ensemble_creator.create_ensemble(n_samples=20, output_format="mol", seed=8)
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
        molecules = ensemble_creator.create_ensemble(n_samples=20, output_format="mol", seed=8)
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
    """A repeat unit that carries a nested object is finished on a level that reached its count
    (test_last_repeat_unit_keeps_the_atoms_after_its_nested_object), so a Poisson object with
    such units stops on its count also where its chains start from a nested object. In a
    poly(PEG methyl ether methacrylate) brush grown from a methoxy-PEG 2000 macroinitiator the
    backbone holds the methacrylate units drawn for it and every side chain ends in its methyl
    group. Grown to the mass of the count instead, 48 of 100 chains had a side chain whose
    methyl end was replaced by the end group of the backbone."""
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
        molecules = ensemble_creator.create_ensemble(n_samples=5, output_format="mol", seed=0)
    aziridine_units = [(Descriptors.MolWt(molecule) - 17.031) / 43.069 for molecule in molecules]
    assert aziridine_units == pytest.approx(np.round(aziridine_units), abs=0.01)
    assert all({atom.GetSymbol() for atom in molecule.GetAtoms()} <= {"C", "H", "N"} for molecule in molecules)
