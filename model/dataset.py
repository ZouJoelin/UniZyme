import numpy as np
import pickle as pkl

import torch
import torch.utils.data as data
import torch.nn.functional as F
import torch_geometric
from torchdrug import data as torchdrug_data

import utils


class ProteinGraphDataset(data.Dataset):
    def __init__(self, data, feature_dir, pretraining: bool = False):
        super(ProteinGraphDataset, self).__init__()
        self.data = data
        self.feature_dir = feature_dir
        self.tasks = list(utils.get_tasks(pretraining))


    def __len__(self):
        return len(self.data)
    

    def __getitem__(self, idx):
        row = self.data.iloc[idx]

        labels = {}
        masks = {}
        for task in self.tasks:
            label_col = f'label_{task}'
            val = row[label_col] if label_col in row.index else np.nan
            if task == 'activeSite':
                if isinstance(val, str) and val != '':
                    labels[task] = val
                    masks[task] = True
                else:
                    labels[task] = ''
                    masks[task] = False
            else:
                if np.isnan(val):
                    labels[task] = np.nan
                    masks[task] = False
                else:
                    labels[task] = val
                    masks[task] = True

        uniprot_id = str(row["uniprot_id"])
        protein = self.get_protein(uniprot_id)

        if 'activeSite' in self.tasks:
            if masks['activeSite']:
                protein.label_activeSite = torch.tensor(
                    [int(char) for char in str(labels['activeSite'])],
                    dtype=torch.float32,
                )
            else:
                protein.label_activeSite = torch.zeros_like(
                    protein.residue_id,
                    dtype=torch.float32,
                )

        item = {
            'uniprot_id': uniprot_id,
            'protein': protein,
            'labels': labels,
            'masks': masks
        }
        return item


    def get_protein(self, name):
        with torch.no_grad():
            with open(f"{self.feature_dir}/seq/{name}.pkl", 'rb') as seq_file:
                seq, residue_id = pkl.load(seq_file)
            residue_type = {chain: torch.tensor([torchdrug_data.Protein.residue_symbol2id.get(res, 0) for res in seq[chain]]) for chain in seq.keys()}
            coord = torch.load(f"{self.feature_dir}/coord/{name}.pt")  # ["N", "CA", "C", "O"]
            PLM = torch.load(f"{self.feature_dir}/ProtTrans/{name}.pt")
            DSSP = torch.load(f"{self.feature_dir}/DSSP/{name}.pt")

        assert len(seq.keys()) == 1, "Only single chain protein is supported in this dataset class."
        chain = list(seq.keys())[0]
        assert len(seq[chain]) == len(residue_id[chain])
        assert len(seq[chain]) == residue_type[chain].shape[0]
        assert len(seq[chain]) == coord[chain].shape[0]
        assert len(seq[chain]) == PLM[chain].shape[0]
        assert len(seq[chain]) == DSSP[chain].shape[0]

        residue_id = torch.tensor(residue_id[chain])
        residue_type = residue_type[chain]
        residue_onehot = F.one_hot(residue_type, num_classes=len(torchdrug_data.Protein.residue_symbol2id)+1)
        coord = coord[chain]  # [L, 5, 3]
        PLM = PLM[chain]  # [L, 1024]
        DSSP = DSSP[chain]  # [L, 9]

        complex = torch_geometric.data.Data(
            name=name,
            residue_id=residue_id,  # [L,]
            residue_type=residue_type,  # [L,]
            pos=coord,  # [L, 5, 3]
            residue_onehot=residue_onehot,  # [L, 21]
            node_feature_PLM=PLM,  # [L, 1024]
            node_feature_DSSP=DSSP,  # [L, 9]
        )
        return complex

def get_dataset(data, feature_dir, pretraining: bool = False):
    return ProteinGraphDataset(data, feature_dir, pretraining=pretraining)
