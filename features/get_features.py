"""Generate UniZyme features from PDB structures.

The current UniZyme dataloader expects four feature groups for every protein id:

- seq/<protein_id>.pkl
- coord/<protein_id>.pt
- ProtTrans/<protein_id>.pt
- DSSP/<protein_id>.pt

Input PDB files are expected under ``--input_pdb_dir`` and are not modified.
The script skips feature files that already exist unless ``--overwrite`` is set.
"""

from __future__ import annotations

import argparse
import pickle as pkl
import subprocess
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import torch
from Bio.Align import PairwiseAligner
from Bio.PDB import PDBParser
from tqdm import tqdm


THREE_TO_ONE = {
    "ALA": "A",
    "CYS": "C",
    "ASP": "D",
    "GLU": "E",
    "PHE": "F",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LYS": "K",
    "LEU": "L",
    "MET": "M",
    "ASN": "N",
    "PRO": "P",
    "GLN": "Q",
    "ARG": "R",
    "SER": "S",
    "THR": "T",
    "VAL": "V",
    "TRP": "W",
    "TYR": "Y",
}
BACKBONE_ATOMS = ("N", "CA", "C", "O")
SEQUENCE_ALIGNER = PairwiseAligner()
SEQUENCE_ALIGNER.mode = "global"
SEQUENCE_ALIGNER.match_score = 1.0
SEQUENCE_ALIGNER.mismatch_score = 0.0
SEQUENCE_ALIGNER.open_gap_score = 0.0
SEQUENCE_ALIGNER.extend_gap_score = 0.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate UniZyme structural features.")
    parser.add_argument(
        "--input_pdb_dir",
        type=Path,
        required=True,
        help="Directory containing input .pdb files.",
    )
    parser.add_argument(
        "--output_feature_dir",
        type=Path,
        required=True,
        help="Directory where seq/ coord/ ProtTrans/ DSSP/ will be written.",
    )
    parser.add_argument(
        "--gpu",
        type=str,
        default=None,
        help="CUDA device id, for example 0 or 4. Uses CPU when omitted.",
    )
    parser.add_argument(
        "--steps",
        nargs="+",
        default=["seq_coord", "prottrans", "dssp"],
        choices=["seq_coord", "prottrans", "dssp"],
        help="Pipeline stages to run.",
    )
    parser.add_argument(
        "--prottrans_model_name_or_path",
        type=str,
        default="tools/Prot-T5-XL-U50",
        help="Hugging Face model id or local path for ProtTrans.",
    )
    parser.add_argument(
        "--dssp_binary",
        type=str,
        default="tools/mkdssp",
        help="Path to the DSSP executable.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Recompute outputs even when target files already exist.",
    )
    return parser.parse_args()


def list_pdb_files(pdb_dir: Path) -> List[Path]:
    pdb_files = sorted(pdb_dir.glob("*.pdb"))
    if not pdb_files:
        raise FileNotFoundError(f"No .pdb files found in {pdb_dir}")
    return pdb_files


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_device(gpu: str | None) -> torch.device:
    if gpu is None:
        return torch.device("cpu")
    if not torch.cuda.is_available():
        print("CUDA is not available; falling back to CPU.", file=sys.stderr)
        return torch.device("cpu")
    return torch.device(f"cuda:{gpu}")


def get_clean_residues(
    residues: Iterable,
    ensure_ca_exists: bool = False,
) -> List:
    clean_residues = []
    for residue in residues:
        hetero_flag, _, _ = residue.full_id[-1]
        if hetero_flag != " ":
            continue
        if residue.resname not in THREE_TO_ONE:
            continue
        if ensure_ca_exists and "CA" not in residue:
            continue
        clean_residues.append(residue)
    return clean_residues


def parse_dssp_file(dssp_path: Path) -> Tuple[Dict[str, str], Dict[str, List[np.ndarray]]]:
    aa_type = "ACDEFGHIKLMNPQRSTVWY"
    ss_type = "HBEGITSC"
    rasa_std = [
        115,
        135,
        150,
        190,
        210,
        75,
        195,
        175,
        200,
        170,
        185,
        160,
        145,
        180,
        225,
        115,
        140,
        155,
        255,
        230,
    ]

    lines = dssp_path.read_text().splitlines()
    header_index = None
    for line_index, line in enumerate(lines):
        if line.lstrip().startswith("#"):
            header_index = line_index
            break
    if header_index is None:
        raise ValueError(f"Invalid DSSP file without header marker: {dssp_path}")

    sequences: Dict[str, str] = {}
    dssp_features: Dict[str, List[np.ndarray]] = {}
    for line in lines[header_index + 1 :]:
        if len(line) < 39:
            continue
        chain_id = line[11]
        amino_acid = line[13]
        if amino_acid in {"!", "*"} or amino_acid not in aa_type:
            continue

        if chain_id not in sequences:
            sequences[chain_id] = ""
            dssp_features[chain_id] = []
        sequences[chain_id] += amino_acid

        secondary_structure = line[16] if line[16] != " " else "C"
        ss_vector = np.zeros(8, dtype=np.float32)
        ss_vector[ss_type.find(secondary_structure)] = 1.0

        accessible_surface_area = float(line[34:38].strip())
        relative_accessibility = min(
            1.0,
            accessible_surface_area / rasa_std[aa_type.find(amino_acid)],
        )
        dssp_features[chain_id].append(
            np.concatenate((np.array([relative_accessibility], dtype=np.float32), ss_vector))
        )

    return sequences, dssp_features


def align_dssp_to_reference(
    dssp_sequence: str,
    dssp_features: Sequence[np.ndarray],
    reference_sequence: str,
) -> List[np.ndarray]:
    alignments = SEQUENCE_ALIGNER.align(reference_sequence, dssp_sequence)
    if not alignments:
        raise ValueError("Failed to align DSSP sequence to the reference sequence.")

    alignment = alignments[0]
    missing_feature = np.zeros(9, dtype=np.float32)
    matched_features = [missing_feature.copy() for _ in reference_sequence]

    for reference_block, dssp_block in zip(alignment.aligned[0], alignment.aligned[1]):
        reference_start, reference_end = reference_block
        dssp_start, dssp_end = dssp_block
        block_length = min(reference_end - reference_start, dssp_end - dssp_start)
        for offset in range(block_length):
            matched_features[reference_start + offset] = np.asarray(
                dssp_features[dssp_start + offset],
                dtype=np.float32,
            )
    return matched_features


def extract_seq_and_coord_features(
    pdb_dir: Path,
    output_feature_dir: Path,
    overwrite: bool = False,
) -> Tuple[Path, Path]:
    seq_dir = ensure_dir(output_feature_dir / "seq")
    coord_dir = ensure_dir(output_feature_dir / "coord")
    parser = PDBParser(QUIET=True)

    for pdb_path in tqdm(list_pdb_files(pdb_dir), desc="seq+coord"):
        protein_id = pdb_path.stem
        seq_path = seq_dir / f"{protein_id}.pkl"
        coord_path = coord_dir / f"{protein_id}.pt"
        if not overwrite and seq_path.exists() and coord_path.exists():
            continue

        structure = parser.get_structure(protein_id, str(pdb_path))
        model = structure[0]
        sequences = {}
        residue_ids = {}
        coordinates = {}

        for chain in model.get_chains():
            chain_id = chain.get_id()
            residues = get_clean_residues(chain.get_residues(), ensure_ca_exists=True)
            residues = [
                residue
                for residue in residues
                if all(atom_name in residue for atom_name in BACKBONE_ATOMS)
            ]
            if not residues:
                continue

            chain_sequence = "".join(THREE_TO_ONE[residue.resname] for residue in residues)
            sequences[chain_id] = chain_sequence
            residue_ids[chain_id] = [residue.id[1] for residue in residues]

            chain_coord = []
            for residue in residues:
                residue_coord = [residue[atom_name].get_coord() for atom_name in BACKBONE_ATOMS]
                side_chain_atoms = [
                    atom.get_coord()
                    for atom in residue
                    if atom.name not in BACKBONE_ATOMS
                ]
                if not side_chain_atoms:
                    side_chain_atoms = [residue["CA"].get_coord()]
                residue_coord.append(np.array(side_chain_atoms).mean(axis=0))
                chain_coord.append(residue_coord)

            coordinates[chain_id] = torch.tensor(
                np.asarray(chain_coord, dtype=np.float32),
                dtype=torch.float32,
            )
            assert len(sequences[chain_id]) == coordinates[chain_id].shape[0]

        if not sequences:
            raise ValueError(f"No valid protein chains were extracted from {pdb_path}")

        with seq_path.open("wb") as handle:
            pkl.dump((sequences, residue_ids), handle)
        torch.save(coordinates, coord_path)

    return seq_dir, coord_dir


def extract_prottrans_features(
    seq_dir: Path,
    output_feature_dir: Path,
    model_name_or_path: str,
    device: torch.device,
    overwrite: bool = False,
) -> Path:
    try:
        from transformers import T5EncoderModel, T5Tokenizer
    except ImportError as exc:
        raise ImportError(
            "ProtTrans extraction requires transformers and sentencepiece."
        ) from exc

    prottrans_dir = ensure_dir(output_feature_dir / "ProtTrans")

    print(f"Loading ProtTrans model from: {model_name_or_path}")
    tokenizer = T5Tokenizer.from_pretrained(model_name_or_path, do_lower_case=False)
    model = T5EncoderModel.from_pretrained(model_name_or_path)
    model = model.to(device).eval()

    for seq_path in tqdm(sorted(seq_dir.glob("*.pkl")), desc="ProtTrans"):
        protein_id = seq_path.stem
        output_path = prottrans_dir / f"{protein_id}.pt"
        if not overwrite and output_path.exists():
            continue

        with seq_path.open("rb") as handle:
            sequences, _ = pkl.load(handle)

        protein_embeddings = {}
        for chain_id, sequence in sequences.items():
            tokenized = tokenizer.batch_encode_plus(
                [" ".join(list(sequence))],
                add_special_tokens=True,
                padding=True,
            )
            input_ids = torch.tensor(tokenized["input_ids"], device=device)
            attention_mask = torch.tensor(tokenized["attention_mask"], device=device)

            with torch.no_grad():
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            embedding = outputs.last_hidden_state.cpu()

            sequence_length = int(attention_mask[0].sum().item())
            chain_embedding = embedding[0][: sequence_length - 1].cpu()
            assert len(sequence) == chain_embedding.shape[0]
            protein_embeddings[chain_id] = chain_embedding

        torch.save(protein_embeddings, output_path)

    return prottrans_dir


def extract_dssp_features(
    pdb_dir: Path,
    seq_dir: Path,
    output_feature_dir: Path,
    dssp_binary: str,
    overwrite: bool = False,
) -> Path:
    dssp_dir = ensure_dir(output_feature_dir / "DSSP")
    failed_ids = []

    for pdb_path in tqdm(list_pdb_files(pdb_dir), desc="DSSP"):
        protein_id = pdb_path.stem
        dssp_text_path = dssp_dir / f"{protein_id}.dssp"
        dssp_tensor_path = dssp_dir / f"{protein_id}.pt"
        if not overwrite and dssp_tensor_path.exists():
            continue

        seq_path = seq_dir / f"{protein_id}.pkl"
        if not seq_path.exists():
            raise FileNotFoundError(
                f"Missing sequence file for {protein_id}. Run seq_coord first."
            )

        command = [dssp_binary, "-i", str(pdb_path), "-o", str(dssp_text_path)]
        completed = subprocess.run(command, capture_output=True, text=True)
        if completed.returncode != 0:
            failed_ids.append(protein_id)
            print(
                f"Failed to run DSSP for {protein_id}: {completed.stderr.strip()}",
                file=sys.stderr,
            )
            continue

        with seq_path.open("rb") as handle:
            sequences, _ = pkl.load(handle)

        try:
            dssp_sequences, dssp_feature_lists = parse_dssp_file(dssp_text_path)
            full_reference = "".join(sequences[chain_id] for chain_id in sequences)
            full_dssp_sequence = "".join(dssp_sequences.get(chain_id, "") for chain_id in sequences)
            full_dssp_features: List[np.ndarray] = []
            for chain_id in sequences:
                full_dssp_features.extend(dssp_feature_lists.get(chain_id, []))

            if full_dssp_sequence != full_reference:
                full_dssp_features = align_dssp_to_reference(
                    full_dssp_sequence,
                    full_dssp_features,
                    full_reference,
                )

            dssp_tensors = {}
            start_index = 0
            for chain_id, sequence in sequences.items():
                end_index = start_index + len(sequence)
                dssp_tensors[chain_id] = torch.tensor(
                    np.asarray(full_dssp_features[start_index:end_index], dtype=np.float32),
                    dtype=torch.float32,
                )
                start_index = end_index

            torch.save(dssp_tensors, dssp_tensor_path)
        except Exception as exc:  # pragma: no cover - kept broad for batch processing
            failed_ids.append(protein_id)
            print(f"Failed to process DSSP for {protein_id}: {exc}", file=sys.stderr)

    if failed_ids:
        failed_path = output_feature_dir / "failed_dssp_pdb.txt"
        failed_path.write_text("\n".join(failed_ids) + "\n")
        print(f"Wrote failed DSSP ids to {failed_path}", file=sys.stderr)

    return dssp_dir


def main() -> None:
    args = parse_args()
    input_pdb_dir = args.input_pdb_dir.resolve()
    output_feature_dir = args.output_feature_dir.resolve()
    device = get_device(args.gpu)

    if not input_pdb_dir.exists():
        raise FileNotFoundError(f"Input PDB directory does not exist: {input_pdb_dir}")

    ensure_dir(output_feature_dir)
    print(f"Input PDB directory: {input_pdb_dir}")
    print(f"Output feature directory: {output_feature_dir}")
    print(f"Device: {device}")
    print(f"Steps: {args.steps}")

    seq_dir = output_feature_dir / "seq"
    if "seq_coord" in args.steps:
        print("Extracting sequence and coordinate features...")
        seq_dir, _ = extract_seq_and_coord_features(
            input_pdb_dir,
            output_feature_dir,
            overwrite=args.overwrite,
        )
    elif not seq_dir.exists():
        raise FileNotFoundError(
            "seq/ features are required by downstream steps. "
            "Run with --steps seq_coord ... first."
        )

    if "prottrans" in args.steps:
        print("Extracting ProtTrans features...")
        extract_prottrans_features(
            seq_dir=seq_dir,
            output_feature_dir=output_feature_dir,
            model_name_or_path=args.prottrans_model_name_or_path,
            device=device,
            overwrite=args.overwrite,
        )

    if "dssp" in args.steps:
        print("Extracting DSSP features...")
        extract_dssp_features(
            pdb_dir=input_pdb_dir,
            seq_dir=seq_dir,
            output_feature_dir=output_feature_dir,
            dssp_binary=args.dssp_binary,
            overwrite=args.overwrite,
        )

    print("Feature extraction finished.")


if __name__ == "__main__":
    main()
