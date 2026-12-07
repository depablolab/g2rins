import time
from itertools import groupby

import numpy as np
from matplotlib import pyplot as plt

from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D
from rdkit.Chem import rdMolDescriptors as rdDescriptors

from IPython.display import SVG

pydot = None
try:
    import pydot
except ImportError:
    print("You don't have the optional `pydot` dependency installed. As a result, the graphs cannot be displayed.")

import g2rins
from g2rins import StochasticDistribution

# Consistent random numbers also across calls
rng = np.random.default_rng(42)


def reset_example_rng(seed=42):
    rng.bit_generator.state = np.random.default_rng(seed).bit_generator.state


def render_svg(svg):
    """Render SVG images in the Notebook."""
    try:
        svg_string = svg.decode("utf-8")
    except AttributeError:
        svg_string = svg
    svg_string = svg_string.replace("svg:", "")
    return SVG(svg_string)


def mol_to_svg(mol, mol_size=(450, 150), kekulize=False):
    """Generate an SVG stick representation of a molecule."""
    mc = Chem.Mol(mol.ToBinary())
    if kekulize:
        try:
            Chem.Kekulize(mc)
        except Exception:
            mc = Chem.Mol(mol.ToBinary())
    rdDepictor.Compute2DCoords(mc)
    drawer = rdMolDraw2D.MolDraw2DSVG(mol_size[0], mol_size[1])
    drawer.DrawMolecule(mc)
    drawer.FinishDrawing()
    return drawer.GetDrawingText()


def draw_molecule(g2rins_string, mol_size=(450, 150)):
    """Sample a single molecule from a G2RINS string and draw its chemical structure."""
    g2rins_object = g2rins.G2rins.make(g2rins_string)
    ensemble_creator = g2rins_object.get_graph_creator().get_ensemble_creator()
    mol_graph = ensemble_creator.sample_mol_graph(rng=rng)
    mol = g2rins.mol_graph_to_rdkit_mol(mol_graph)
    print("MW =", rdDescriptors.CalcExactMolWt(mol))
    return render_svg(mol_to_svg(mol, mol_size))


def update_progress(chains_done, n_chains, start_time):
    """Print a progress-bar line (one per chunk; in-place clearing is unreliable in some frontends, e.g. PyCharm)."""
    bar_length = 30
    fraction = chains_done / n_chains
    block = int(round(bar_length * fraction))
    elapsed = time.perf_counter() - start_time
    eta = f"{elapsed * (1 - fraction) / fraction:.1f}s" if chains_done else "--"
    print(f"[{'#' * block}{'-' * (bar_length - block)}] {chains_done}/{n_chains} chains ({fraction:.0%}) - elapsed {elapsed:.1f}s, ETA {eta}", flush=True)


def create_ensemble_and_plot_mw(g2rins_string, n_chains=100, bins=25, chunk_size=None):
    """Generate an ensemble in chunks of chunk_size chains (default ~10% of n_chains,
    i.e. ten progress updates) and plot, for every stochastic object in the string,
    the generated molecular weight distribution against its target distribution.

    Returns the generated molecules as SMILES strings.
    """
    if n_chains <= 0 or (chunk_size is not None and chunk_size <= 0):
        raise ValueError("n_chains and chunk_size must be positive")
    if chunk_size is None:
        chunk_size = max(1, round(n_chains / 10))
    g2rins_object = g2rins.G2rins.make(g2rins_string)
    ensemble_creator = g2rins_object.get_graph_creator().get_ensemble_creator()

    molecules = []
    mol_weight_lists = {}
    distributions = {}
    start_time = time.perf_counter()
    chains_done = 0
    update_progress(chains_done, n_chains, start_time)
    while chains_done < n_chains:
        chunk = min(chunk_size, n_chains - chains_done)
        # create_ensemble draws fresh entropy: repeated runs differ slightly.
        chunk_data = ensemble_creator.create_ensemble(chunk, output_format="smiles", ensemble_info=True)
        chains_done += chunk
        if chunk_data is not None:
            molecules += chunk_data.chains
            for stochastic_id, weights in chunk_data.mol_weights.items():
                mol_weight_lists.setdefault(stochastic_id, []).extend(weights)
            for stochastic_id, distribution_text in chunk_data.distributions.items():
                distributions.setdefault(stochastic_id, distribution_text)
        update_progress(chains_done, n_chains, start_time)
    print(f"Generated {len(molecules)} chains in {time.perf_counter() - start_time:.1f}s")
    if not molecules:
        print("No chains could be generated for this string.")
        return None

    # Mass streams without a target distribution (static SMILES groups such as linking
    # groups, reported with stochastic id -1) are single fixed masses - skip them silently.
    if any(distributions.get(key) for key in mol_weight_lists):
        for stochastic_id in [key for key in sorted(mol_weight_lists) if not distributions.get(key)]:
            del mol_weight_lists[stochastic_id]

    mol_weight_lists = {key: weights for key, weights in mol_weight_lists.items() if len(weights)}
    if not mol_weight_lists:
        print("No molecular-weight data to plot.")
        return molecules
    fig, axes = plt.subplots(1, len(mol_weight_lists), figsize=(6.0 * len(mol_weight_lists), 4.0), squeeze=False)
    for ax, (stochastic_id, weights) in zip(axes[0], sorted(mol_weight_lists.items())):
        weights = np.asarray(weights)
        mn = weights.mean()
        mw = (weights**2).sum() / weights.sum()
        distribution_text = distributions.get(stochastic_id, "")
        print(f"Stochastic object {stochastic_id} - target {distribution_text or 'n/a'}: {len(weights)} instances, Mn = {mn:.0f} g/mol, Mw = {mw:.0f} g/mol, PDI = {mw / mn:.3f}")

        _counts, bin_edges, _patches = ax.hist(weights, bins=bins, color="tab:blue", alpha=0.6, label="Generated")

        if distribution_text:
            distribution = StochasticDistribution.make(distribution_text.strip("|"))
            x = np.linspace(0.8 * weights.min(), 1.2 * weights.max(), 400)
            # Scale the target density to expected counts: number of chains x p(MW) x bin width
            bin_width = bin_edges[1] - bin_edges[0]
            ax.plot(x, [distribution.prob_mw(float(value)) * len(weights) * bin_width for value in x], color="tab:orange", lw=2, label=f"Target {distribution_text}")

        ax.set_title(f"Stochastic object {stochastic_id}")
        ax.set_xlabel("Molecular weight (g/mol)")
        ax.set_ylabel("Number of chains")
        ax.grid(alpha=0.3, linestyle="--")
        ax.legend(loc="best")
    plt.tight_layout()
    plt.show()

    return molecules


def report_block_statistics(g2rins_string, n_chains=50, title=None):
    """Generate an ensemble and report the statistics of the blocks along the chains. A block
    is a run of consecutive identical repeat units; the repeat units of a stochastic object
    that is itself a repeat unit of an enclosing one (a block with its own molecular weight
    draw) form one block per instance of that object, whatever the sequence of its units,
    labeled by its repeat units joined with -r-. Initiator and terminator end groups are
    excluded from the report; a linker is a block of its own."""
    g2rins_object = g2rins.G2rins.make(g2rins_string)
    graph_creator = g2rins_object.get_graph_creator()
    ensemble_creator = graph_creator.get_ensemble_creator()
    generative_graph = graph_creator.get_generative_graph()
    # Derived unit label of every generative-graph node: I0, I1, ... = initiators, R0, ... =
    # repeat units, L0, ... = linkers, T0, ... = terminators; the first letter is the unit role.
    unit_id_of_node = {str(node): unit_id for node, unit_id in g2rins.derive_unit_labels(generative_graph).unit_id.items()}
    # Nearest stochastic object of every node whose object is nested in another one (the second
    # entry of the id tree is the parent): its repeat units are grouped per object instance.
    nested_object_of_node = {str(node): data["stochastic_id_tree"][0] for node, data in generative_graph.nodes(data=True) if data["stochastic_id_tree"][1] >= 0}
    sequences = ensemble_creator.create_ensemble(n_chains, output_format="mol_graph", ensemble_info=True).sequences

    def first_atom(unit):
        # Connection-marker nodes (atomic_num == 0) carry a neighboring unit's origin - skip them.
        return next(data for _node, data in unit.nodes(data=True) if data["atomic_num"] > 0)

    def unit_id_of(unit):
        return unit_id_of_node[first_atom(unit)["origin_idx"]]

    def block_key_of(unit):
        # A repeat unit of a nested stochastic object belongs to the block of that object's
        # instance (owner_sto_atom_id numbers the instances along the chain); any other unit
        # forms blocks with consecutive units of the same kind.
        data = first_atom(unit)
        unit_id = unit_id_of_node[data["origin_idx"]]
        if unit_id[0] == "R" and data["origin_idx"] in nested_object_of_node:
            return ("object", nested_object_of_node[data["origin_idx"]], data["owner_sto_atom_id"])
        return ("unit", unit_id, None)

    def unit_smiles(unit):
        real_atoms = [node for node, data in unit.nodes(data=True) if data["atomic_num"] > 0]
        return Chem.MolToSmiles(g2rins.mol_graph_to_rdkit_mol(unit.subgraph(real_atoms).copy(), kekulize=False))

    block_lengths = {}
    smiles_of_unit_id = {}
    unit_ids_of_object = {}
    for chain_sequences in sequences:
        for sequence in chain_sequences:
            for (kind, key, _instance), block in groupby(sequence, key=block_key_of):
                if kind == "unit" and key[0] in "IT":
                    continue
                block = list(block)
                for unit in block:
                    unit_id = unit_id_of(unit)
                    if unit_id not in smiles_of_unit_id:
                        smiles_of_unit_id[unit_id] = unit_smiles(unit)
                    if kind == "object":
                        unit_ids_of_object.setdefault(key, set()).add(unit_id)
                block_lengths.setdefault((kind, key), []).append(len(block))

    def label_of(kind, key):
        if kind == "unit":
            return smiles_of_unit_id[key]
        # The repeat units of the nested object in the order they are written in the string
        return "-r-".join(smiles_of_unit_id[unit_id] for unit_id in sorted(unit_ids_of_object[key], key=lambda unit_id: int(unit_id[1:])))

    print(title if title else g2rins_string)
    for (kind, key), lengths in sorted(block_lengths.items(), key=lambda item: -sum(item[1])):
        lengths = np.asarray(lengths)
        print(f"  {label_of(kind, key):>10}: {lengths.sum():>5} units in {len(lengths):>5} blocks - mean block length {lengths.mean():.2f}, max {lengths.max()}")


def report_graft_statistics(g2rins_string, n_chains=100, bins=25):
    """Generate an ensemble of a graft polymer and report the side-chain degrees of
    polymerization and the grafting density per chain. Generation starts from the
    backbone initiator in all three grafting strategies ("from", "onto", "through"),
    so the first repeat unit after the initiator identifies the backbone unit type and
    every contiguous run of the other repeat-unit types is one side chain."""
    g2rins_object = g2rins.G2rins.make(g2rins_string)
    graph_creator = g2rins_object.get_graph_creator()
    ensemble_creator = graph_creator.get_ensemble_creator()
    sequences = ensemble_creator.create_ensemble(n_chains, output_format="mol_graph", ensemble_info=True).sequence_unit_ids

    backbone_dps = []
    side_chain_dps = []
    grafting_densities = []
    for chain_sequences in sequences:
        # chain_sequences[0] is the backbone initiator, so the first repeat unit of the
        # next sequence belongs to the backbone.
        backbone_unit = next((unit_id for sequence in chain_sequences[1:] for unit_id in sequence if unit_id.startswith("R")), None)
        if backbone_unit is None:
            continue
        backbone_dp = 0
        chain_side_dps = []
        for sequence in chain_sequences:
            for unit_id, block in groupby(sequence):
                block_length = len(list(block))
                if unit_id == backbone_unit:
                    backbone_dp += block_length
                elif unit_id[0] == "R":
                    chain_side_dps.append(block_length)
        if backbone_dp == 0:
            continue
        backbone_dps.append(backbone_dp)
        side_chain_dps.extend(chain_side_dps)
        grafting_densities.append(len(chain_side_dps) / backbone_dp)

    if not backbone_dps:
        print("No backbone repeat units were generated.")
        return
    if not side_chain_dps:
        print("No grown side chains were generated.")
        return
    backbone_dps = np.asarray(backbone_dps)
    side_chain_dps = np.asarray(side_chain_dps)
    grafting_densities = np.asarray(grafting_densities)
    print(f"Backbone DP: mean {backbone_dps.mean():.1f} - grown side chains per chain: mean {side_chain_dps.size / backbone_dps.size:.1f}")
    print(f"Side chain DP: mean {side_chain_dps.mean():.2f}, max {side_chain_dps.max()}")
    print(f"Grafting density per chain (grown side chains / backbone units): mean {grafting_densities.mean():.3f}")

    fig, (ax_dp, ax_gd) = plt.subplots(1, 2, figsize=(12.0, 4.0))
    ax_dp.hist(side_chain_dps, bins=np.arange(0.5, side_chain_dps.max() + 1.5), density=True, color="tab:blue", alpha=0.6)
    ax_dp.set_xlabel("Side chain DP")
    ax_dp.set_ylabel("p(DP)")
    ax_dp.set_title("Side chain degree of polymerization")
    ax_dp.grid(alpha=0.3, linestyle="--")
    ax_gd.hist(grafting_densities, bins=bins, density=True, color="tab:orange", alpha=0.6)
    ax_gd.set_xlabel("Grown side chains per backbone unit")
    ax_gd.set_ylabel("p(density)")
    ax_gd.set_title("Grafting density per chain")
    ax_gd.grid(alpha=0.3, linestyle="--")
    plt.tight_layout()
    plt.show()


def report_amine_branching(g2rins_string, n_chains=50):
    """Generate an ensemble and classify every nitrogen atom as a primary, secondary or
    tertiary amine - the chain ends, linear segments and branch points of amine-based
    hyperbranched polymers - and report the resulting degree of branching."""
    g2rins_object = g2rins.G2rins.make(g2rins_string)
    ensemble_creator = g2rins_object.get_graph_creator().get_ensemble_creator()
    chains = ensemble_creator.create_ensemble(n_chains, output_format="smiles")
    if not chains:
        print("No chains were generated.")
        return
    counts = {"primary": 0, "secondary": 0, "tertiary": 0}
    for smiles in chains:
        for atom in Chem.MolFromSmiles(smiles).GetAtoms():
            if atom.GetSymbol() == "N":
                hydrogens = atom.GetTotalNumHs()
                counts["primary" if hydrogens >= 2 else "secondary" if hydrogens == 1 else "tertiary"] += 1
    total = sum(counts.values())
    if not total:
        print("No nitrogen atoms were found.")
        return
    print(f"{total} nitrogen atoms in {len(chains)} chains ({total / len(chains):.1f} per chain):")
    for kind, count in counts.items():
        print(f"  {kind:>9}: {count:>6} ({count / total:.1%})")
    degree_of_branching = (counts["primary"] + counts["tertiary"]) / total
    print(f"Degree of branching (terminal + dendritic)/(all N): {degree_of_branching:.2f} (0 = linear, 1 = dendrimer)")


def draw_generative_graph(g2rins_string, color_by="atom", dot_file=None):
    """Draw the generative graph via the built-in DOT export.

    color_by="atom" colors nodes by chemical element, color_by="unit" by unit role
    (initiator / repeat unit / linker / terminator). If dot_file is given, the DOT
    string is also written to that file.
    """
    g2rins_object = g2rins.G2rins.make(g2rins_string)
    graph_creator = g2rins_object.get_graph_creator()
    graph_dot = graph_creator.get_dot_string(color_by=color_by)
    if dot_file is not None:
        with open(dot_file, "w") as file_handle:
            file_handle.write(graph_dot)
    if pydot:
        pydot_graph = pydot.graph_from_dot_data(graph_dot)[0]
        return render_svg(pydot_graph.create_svg())
    return ""