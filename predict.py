import os
os.environ.setdefault("MPLCONFIGDIR", os.path.join("/tmp", "geozyme-matplotlib"))

import argparse
from tqdm import tqdm

import numpy as np
import pandas as pd
import torch
from torch_geometric.loader import DataLoader
from torchdrug import utils as torchdrug_utils

import utils
from model import get_dataset, get_model



parser = argparse.ArgumentParser()
parser.add_argument('--fasta_filepath', type=str, default=None, help="FASTA file to predict; defaults to the bundled demo FASTA")
parser.add_argument("--pretraining", action='store_true', default=False, help="use the fixed pretraining task preset and only allow predicting pHenv / Togt")
parser.add_argument("--feature_dir", type=str, default="./features/")
parser.add_argument("--checkpoint_filepath", type=str, default=None, help="checkpoint path; defaults to the bundled preset checkpoint for the selected mode")

parser.add_argument("--tasks", type=str, nargs='+', required=True, help="prediction tasks; main mode allows pHopt/Topt/Tm/sol, pretraining mode allows pHenv/Togt")
parser.add_argument("--output_filename", type=str, default="predict.csv")

parser.add_argument("--gpu", type=int, default=None)
parser.add_argument("--num_workers", type=int, default=4)
utils.add_boolean_arg(parser, "pin_memory", True, "copy tensors into CUDA pinned memory before returning them.")




def predict_dataset(model: torch.nn.Module, dataloader, device, tasks):
    model.eval()

    uniprot_id_list = []
    pred_list_per_task = {task: [] for task in tasks}

    with torch.no_grad():
        for batch in tqdm(dataloader, total=len(dataloader)):
            if device.type == "cuda":
                batch = torchdrug_utils.cuda(batch, device)

            outputs = model(batch)
            uniprot_id_list.extend(batch["uniprot_id"])

            for task in tasks:
                pred_list_per_task[task].append(outputs[task].detach().cpu())

    result = {"uniprot_id": uniprot_id_list}
    for task in tasks:
        result[f"prediction_{task}"] = (
            torch.cat(pred_list_per_task[task], dim=0)
            .detach()
            .cpu()
            .numpy()
            .astype(float)
            .reshape(-1)
        )

    return pd.DataFrame(result)


def ensure_task_columns(dataframe, tasks):
    dataframe = dataframe.copy()
    for task in tasks:
        label_col = f"label_{task}"
        if label_col not in dataframe.columns:
            dataframe[label_col] = "" if task == "activeSite" else np.nan
    return dataframe


if __name__ == "__main__":
    args = parser.parse_args()
    mode_name = utils.get_mode_name(args.pretraining)
    full_tasks = list(utils.get_tasks(args.pretraining))
    allowed_prediction_tasks = ("pHenv", "Togt") if args.pretraining else ("pHopt", "Topt", "Tm", "sol")
    hyperparams_filepath = utils.get_default_hyperparams_filepath(args.pretraining)
    checkpoint_filepath = args.checkpoint_filepath or utils.get_default_checkpoint_filepath(args.pretraining)
    fasta_filepath = args.fasta_filepath or utils.get_default_fasta_filepath()

    tasks = []
    for task in args.tasks:
        if task not in allowed_prediction_tasks:
            parser.error(
                f"task '{task}' is not allowed when --pretraining={args.pretraining}; "
                f"allowed tasks: {list(allowed_prediction_tasks)}"
            )
        if task not in tasks:
            tasks.append(task)


    # load hyperparameters
    print("[Hyperparams]")
    assert os.path.isfile(hyperparams_filepath), f"Model hyperparams file '{hyperparams_filepath}' not found"
    hyperparams = utils.Params(hyperparams_filepath)
    print(f"{str(hyperparams.dict)}\n")


    utils.seed_everything(hyperparams.run.seed)


    print("[Device]")
    if torch.cuda.is_available() and args.gpu is not None:
        gpu_ids = list(range(torch.cuda.device_count()))
        print(f"- Available GPUs: {gpu_ids}")
        device = torch.device("cuda", gpu_ids[args.gpu])
    else:
        device = torch.device("cpu")
    print(f"- Using device: {device}\n")

    print("[Mode]")
    print(f"- Mode: {mode_name}")
    print(f"- Predicting on tasks: {tasks}\n")

    print(f"==================== Predicting @{utils.get_current_time()} ====================")

    print("[Dataset]")
    def fasta_to_dataframe(fasta_filepath):
        data = []
        with open(fasta_filepath, "r") as f:
            uniprot_id = None
            sequence = []
            for line in f:
                line = line.strip()
                if line.startswith(">"):
                    if uniprot_id is not None:
                        data.append({"uniprot_id": uniprot_id, "sequence": "".join(sequence)})
                    uniprot_id = line[1:].split()[0]
                    sequence = []
                else:
                    sequence.append(line)
            if uniprot_id is not None:
                data.append({"uniprot_id": uniprot_id, "sequence": "".join(sequence)})
        return pd.DataFrame(data)
    

    assert os.path.isfile(fasta_filepath), f"FASTA file '{fasta_filepath}' not found"
    data = fasta_to_dataframe(fasta_filepath)
    
    data["uniprot_id"] = data["uniprot_id"].astype(str)
    data = ensure_task_columns(data, full_tasks)
    dataset = get_dataset(data, args.feature_dir, pretraining=args.pretraining)
    dataloader = DataLoader(
        dataset,
        batch_size=hyperparams.dataset.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory,
    )
    print(f"- Loaded dataset from '{fasta_filepath}'")
    print(f"- Dataset: {len(dataset)}; Dataloader: {len(dataloader)}\n")


    print("[Model]")
    assert os.path.isfile(checkpoint_filepath), f"Model checkpoint file '{checkpoint_filepath}' not found"
    checkpoint = torch.load(checkpoint_filepath, map_location=device)
    model = get_model(hyperparams.model, pretraining=args.pretraining).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=False)
    model.eval()
    print(f"- Loaded model from '{checkpoint_filepath}'")


    result = predict_dataset(model, dataloader, device, tasks)
    result = pd.merge(data, result, on=["uniprot_id"], how="left")
    result = result[["uniprot_id", "sequence"] + [f"prediction_{task}" for task in tasks]]

    output_filepath = args.output_filename
    utils.ensure_parent_dir(output_filepath)
    result.to_csv(output_filepath, index=False)
    print(f"Saved result to '{output_filepath}'\n")
    print(f"\n==================== Finish Predicting @{utils.get_current_time()} ====================\n")
