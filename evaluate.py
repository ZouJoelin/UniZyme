import os

import argparse
from tqdm import tqdm
from tabulate import tabulate

import numpy as np
import pandas as pd
import torch
from model.metrics import Metrics_annotation, Metrics_classification, Metrics_regression
from torch_geometric.loader import DataLoader
from torchdrug import utils as torchdrug_utils

import utils
from model import get_dataset, get_model

task_type = utils.TASK_TYPE



parser = argparse.ArgumentParser()

parser.add_argument("--pretraining", action='store_true', default=False, help="use the fixed pretraining task preset: pHenv + Togt + activeSite")
parser.add_argument("--feature_dir", type=str, default="./features/")
parser.add_argument("--checkpoint_filepath", type=str, default=None, help="checkpoint path; defaults to the bundled preset checkpoint for the selected mode")
parser.add_argument("--output_filename", type=str, default="test.csv")

parser.add_argument("--gpu", type=int, default=None)
parser.add_argument("--num_workers", type=int, default=4, help="to turn on CPU's multi-process to load data, set the argument num_workers to a positive integer.")
utils.add_boolean_arg(parser, "pin_memory", True, "copy tensors into CUDA pinned memory before returning them.")





def evaluate(model: torch.nn.Module, dataloader, device, tasks=None):
    model.eval()
    tasks = list(tasks or [])

    uniprot_id_list = []
    target_list_per_task = {task: [] for task in tasks}
    mask_list_per_task = {task: [] for task in tasks}
    pred_list_per_task = {task: [] for task in tasks}
    with torch.no_grad():
        for batch in tqdm(dataloader, total=len(dataloader)):
            if device.type == "cuda":
                batch = torchdrug_utils.cuda(batch, device)
            
            targets = batch['labels']  # {'pHopt': [B,], 'Tm': [B,], ..., 'activeSite': list<str>}
            masks = batch['masks']   # {'pHopt': [B,], 'Tm': [B,], ..., 'activeSite': [B,]}
            if 'activeSite' in tasks:
                targets['activeSite'] = batch['protein'].label_activeSite  # [B*L,]

            outputs = model(batch)  # {'pHopt': [B,1], 'Tm': [B,1], ..., 'activeSite': [B*L,1]}
            outputs = {task: outputs[task].reshape(targets[task].shape) for task in outputs}  # {'pHopt': [B,], 'Tm': [B,], ..., 'activeSite': [B*L,]}

            uniprot_id_list.extend(batch["uniprot_id"])
            for task in tasks:
                if task == 'activeSite':
                    target_all = batch['protein'].label_activeSite.detach().cpu()  # [B*L,]
                    pred_all = outputs['activeSite'].detach().cpu()  # [B*L,]
                    ptr = batch['protein'].ptr.detach().cpu()  # [B+1,]
                    for idx in range(len(batch['uniprot_id'])):
                        if masks['activeSite'][idx]:
                            start, end = ptr[idx].item(), ptr[idx+1].item()
                            t_seq = ','.join(target_all[start:end].int().numpy().astype(str))
                            p_seq = ','.join([f"{v:.3f}" for v in pred_all[start:end].numpy()])
                            target_list_per_task[task].append(t_seq)
                            pred_list_per_task[task].append(p_seq)
                        else:
                            target_list_per_task[task].append(np.nan)
                            pred_list_per_task[task].append(np.nan)
                else:
                    target_list_per_task[task].append(batch['labels'][task].detach().cpu())
                    mask_list_per_task[task].append(batch['masks'][task].detach().cpu())
                    pred_list_per_task[task].append(outputs[task].detach().cpu())

    result = {"uniprot_id": uniprot_id_list}
    for task in tasks:
        if task == 'activeSite':
            result[f'label_{task}'] = target_list_per_task[task]
            result[f'prediction_{task}'] = pred_list_per_task[task]
        else:
            t_target = torch.cat(target_list_per_task[task], dim=0).detach().cpu().numpy()
            t_mask = torch.cat(mask_list_per_task[task], dim=0).detach().cpu().numpy()
            t_pred = torch.cat(pred_list_per_task[task], dim=0).detach().cpu().numpy()

            t_target = t_target.astype(float)
            t_pred = t_pred.astype(float)
            t_target[~t_mask] = np.nan
            t_pred[~t_mask] = np.nan
            result[f'label_{task}'] = t_target
            result[f'prediction_{task}'] = t_pred
    result = pd.DataFrame(result)
    return result




if __name__ == "__main__":

    args = parser.parse_args()
    tasks = list(utils.get_tasks(args.pretraining))
    mode_name = utils.get_mode_name(args.pretraining)
    dataset_filepath = utils.get_default_dataset_filepath(args.pretraining)
    hyperparams_filepath = utils.get_default_hyperparams_filepath(args.pretraining)
    checkpoint_filepath = args.checkpoint_filepath or utils.get_default_checkpoint_filepath(args.pretraining)


    # load hyperparameters
    print(f"[Hyperparams]")
    assert os.path.isfile(hyperparams_filepath), f"Model hyperparams file '{hyperparams_filepath}' not found"
    hyperparams = utils.Params(hyperparams_filepath)
    print(f"{str(hyperparams.dict)}\n")


    # fix random seed
    utils.seed_everything(hyperparams.run.seed)

    # choose device
    print(f"[Device]")
    if torch.cuda.is_available() and args.gpu is not None:
        gpu_ids = list(range(torch.cuda.device_count()))
        print(f"- Available GPUs: {gpu_ids}")
        device = torch.device("cuda", gpu_ids[args.gpu])
    else:
        device = torch.device("cpu")
    print(f"- Using device: {device}\n")


    # Tasks
    print(f"[Mode]")
    print(f"- Mode: {mode_name}")
    print(f"- Testing on tasks: {tasks}\n")


    print(f"==================== Testing @{utils.get_current_time()} ====================")

    # load dataset
    print(f"[Dataset]")
    data = pd.read_csv(dataset_filepath)
    data['uniprot_id'] = data['uniprot_id'].astype(str)
    data = data[['uniprot_id', 'sequence'] + [f'label_{task}' for task in tasks] + ['split']]
    data = data.dropna(subset=[f'label_{task}' for task in tasks], how='all').reset_index(drop=True)

    data_test = data[data['split'] == 'test'].reset_index(drop=True)
    dataset = get_dataset(data_test, args.feature_dir, pretraining=args.pretraining)
    dataloader = DataLoader(dataset, batch_size=hyperparams.dataset.batch_size, shuffle=False, drop_last=False,
                            num_workers=args.num_workers, pin_memory=args.pin_memory)
    print(f"- Loaded dataset from '{dataset_filepath}'")
    print(f"- Dataset: {len(dataset)}; Dataloader: {len(dataloader)}\n")


    # load trained models
    print(f"[Model]")
    assert os.path.isfile(checkpoint_filepath), f"Model checkpoint file '{checkpoint_filepath}' not found"
    checkpoint = torch.load(checkpoint_filepath, map_location=device)
    model = get_model(hyperparams.model, pretraining=args.pretraining).to(device)
    model.load_state_dict(checkpoint['model_state_dict'], strict=False)
    model.eval()
    print(f"- Loaded model from '{checkpoint_filepath}'")


    # evaluate
    result = evaluate(model, dataloader, device, tasks)
    result.drop(columns=[f'label_{task}' for task in tasks], inplace=True)
    result = pd.merge(data_test, result[['uniprot_id'] + [f'prediction_{task}' for task in tasks]], on=["uniprot_id"], how="left")


    # save prediction
    output_filepath = args.output_filename
    utils.ensure_parent_dir(output_filepath)
    result.to_csv(output_filepath, index=False)
    print(f"Saved result to '{output_filepath}'\n")


    # calculate metrics
    print(f"\n[Metrics]")
    methods = ['prediction']

    # 多任务
    for task in tasks:
        print(f"- {task} Metrics:")
        if task_type[task] == 'regression':
            Metrics = Metrics_regression
            metrics_to_log = ['MSE', 'RMSE', 'PCC', 'SCC', 'R2']
            compare_metric = 'PCC'
        elif task_type[task] == 'classification':
            Metrics = Metrics_classification
            metrics_to_log = ['Accuracy', 'Precision', 'Recall', 'F1', 'AUROC', 'AUPR']
            compare_metric = 'Accuracy'
        elif task == 'activeSite':
            Metrics = Metrics_annotation
            metrics_to_log = ['Accuracy', 'Precision', 'Recall', 'F1', 'AUROC', 'AUPR']
            compare_metric = 'Accuracy'
        else:
            raise ValueError(f"Unknown task type for task {task}")

        metrics_task_table = []
        for method in methods:
            metrics = Metrics(
                result[f'label_{task}'], result[f'{method}_{task}'],
                method_name=method,
            )
            metrics_task_table.append({
                'Method': method,
                **{m: metrics[m] for m in metrics_to_log}
            })

        metrics_task_table = pd.DataFrame(metrics_task_table).sort_values(by=compare_metric, ascending=False)
        metrics_task_table = tabulate(metrics_task_table, headers="keys", tablefmt="github", floatfmt=".3f")
        print(f"{metrics_task_table}\n")


    print(f"\n==================== Finish Testing @{utils.get_current_time()} ====================\n")
