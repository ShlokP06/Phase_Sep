import json
import numpy as np
import torch
from pathlib import Path


def parse_af3_cif(cif_path):
    """Parse AF3 mmCIF, return CA coords, sequence, chain_id."""
    from biotite.structure.io.pdbx import PDBxFile, get_structure
    import biotite.structure as struc

    pdbx = PDBxFile.read(str(cif_path))
    struct = get_structure(pdbx, model=1)
    struct = struct[struct.hetero == False]

    ca = struct[struct.atom_name == "CA"]
    # pick first chain
    chain_id = ca.chain_id[0] if len(ca) > 0 else "A"
    ca = ca[ca.chain_id == chain_id]

    ca_coords = ca.coord  # (N, 3)

    # build sequence from residue names
    from biotite.sequence import ProteinSequence
    res_names = ca.res_name
    sequence = "".join(
        ProteinSequence.convert_letter_3to1(r) for r in res_names
    )

    return {"ca_coords": ca_coords, "sequence": sequence, "chain_id": chain_id}


def compute_distance_matrix(ca_coords):
    """Return (N,N) Cα–Cα Euclidean distance matrix."""
    diff = ca_coords[:, None, :] - ca_coords[None, :, :]  # (N,N,3)
    return np.sqrt((diff ** 2).sum(axis=-1))


def compute_contact_map(distance_matrix, threshold=8.0):
    """Return binary (N,N) contact map at given Å threshold."""
    return (distance_matrix < threshold).astype(np.float32)


def load_af3_confidence(json_path):
    """Parse AF3 confidences JSON, return plddt (N,) and pae (N,N)."""
    with open(json_path) as f:
        data = json.load(f)

    plddt = np.array(data["atom_plddts"] if "atom_plddts" in data else data["plddt"],
                     dtype=np.float32)
    pae = np.array(data["pae"], dtype=np.float32)

    return {"plddt": plddt, "pae": pae}


def extract_af3_features(cif_path, json_path, save_path=None):
    """Extract all AF3 features and optionally save as .pt tensor dict."""
    parsed = parse_af3_cif(cif_path)
    ca_coords = parsed["ca_coords"]

    dist_matrix = compute_distance_matrix(ca_coords)
    contact_map = compute_contact_map(dist_matrix)
    confidence = load_af3_confidence(json_path)

    features = {
        "ca_coords": torch.tensor(ca_coords, dtype=torch.float32),
        "distance_matrix": torch.tensor(dist_matrix, dtype=torch.float32),
        "contact_map": torch.tensor(contact_map, dtype=torch.float32),
        "plddt": torch.tensor(confidence["plddt"], dtype=torch.float32),
        "pae": torch.tensor(confidence["pae"], dtype=torch.float32),
        "sequence": parsed["sequence"],
        "chain_id": parsed["chain_id"],
    }

    if save_path is not None:
        torch.save(features, save_path)

    return features
