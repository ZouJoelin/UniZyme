import os
os.environ.setdefault("MPLCONFIGDIR", os.path.join("/tmp", "geozyme-matplotlib"))

import sys
import argparse
from tqdm import tqdm
import glob
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader
from torchdrug import utils as torchdrug_utils

from model import BalancedMultiTaskBatchSampler, get_dataset, get_model
from model.metrics import Metrics_regression, Metrics_classification, Metrics_annotation, metric2string, avg_metric_over_tasks
import utils
try:
    import wandb
except ImportError:
    wandb = None



task_type = utils.TASK_TYPE



parser = argparse.ArgumentParser()

parser.add_argument("--pretraining", action='store_true', default=False, help="use the fixed pretraining task preset: pHenv + Togt + activeSite")
parser.add_argument("--feature_dir", type=str, default="./features/")
parser.add_argument("--output_dir", type=str, default="./outputs/", help="root directory for saving outputs (checkpoints, logs, results), will create subdirectory for each run_id")
utils.add_boolean_arg(parser, "use_scaler", True, "use scaler to normalize the regression labels.")

parser.add_argument("--pretrained_checkpoint_filepath", type=str, default=None)
parser.add_argument("--unit_lr", type=float, default=1e-5, help="learning rate for the unit")
parser.add_argument("--head_lr", type=float, default=1e-4, help="learning rate for the heads")
parser.add_argument("--balanced_steps_per_epoch", type=int, default=None, help="number of balanced multi-task batches per epoch; default uses ceil(len(train)/batch_size)")
parser.add_argument("--disable_balanced_task_batch", action='store_true', default=False, help="disable task-balanced mixed-batch sampling and fall back to standard shuffled batching")

parser.add_argument("--gpu", type=int, default=None)
parser.add_argument("--num_workers", type=int, default=4, help="to turn on CPU's multi-process to load data, set the argument num_workers to a positive integer.")
utils.add_boolean_arg(parser, "pin_memory", True, "copy tensors into CUDA pinned memory before returning them.")

parser.add_argument("--use_wandb", action='store_true', default=False, help="if True, use wandb to log the experiment")
parser.add_argument("--debug", action='store_true', default=False, help="if True, run the script in debug mode")



class FocalLoss(torch.nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0, reduction='none'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        p = inputs
        ce_loss = F.binary_cross_entropy(p, targets, reduction='none')
        
        p_t = p * targets + (1 - p) * (1 - targets)
        loss = ce_loss * ((1 - p_t) ** self.gamma)

        if self.alpha >= 0:
            alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
            loss = alpha_t * loss

        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        return loss



def train(model: torch.nn.Module, dataloader, optimizer, scheduler, loss_fn_per_task, device, tasks=None, scalers=None):
    model.train()
    tasks = list(tasks or [])

    uniprot_id_list = []
    target_list_per_task = {task: [] for task in tasks}
    mask_list_per_task = {task: [] for task in tasks}
    pred_list_per_task = {task: [] for task in tasks}
    progress_bar = tqdm(dataloader, total=len(dataloader), position=0, leave=True)

    for batch in progress_bar:
        optimizer.zero_grad()

        if device.type == "cuda":
            batch = torchdrug_utils.cuda(batch, device)
        targets = batch['labels']
        masks = batch['masks']
        if 'activeSite' in tasks:
            targets['activeSite'] = batch['protein'].label_activeSite

        outputs = model(batch)
        outputs = {task: outputs[task].reshape(targets[task].shape) for task in outputs}

        total_loss = None
        active_task_num = 0
        batch_loss_log = {}

        for task in tasks:
            t_target = targets[task]
            t_mask = masks[task]
            if task == 'activeSite':
                t_mask = t_mask[batch['protein'].batch]
            t_pred = outputs[task]

            if t_mask.sum() == 0:
                continue

            valid_t = t_target[t_mask]
            valid_p = t_pred[t_mask]

            if scalers is not None and task in scalers:
                scaler = scalers[task]
                valid_t = scaler.normalize(valid_t)
                valid_p = scaler.normalize(valid_p)

            loss_fn = loss_fn_per_task[task]
            task_loss_pixel = loss_fn(valid_p, valid_t)

            task_loss = task_loss_pixel.mean()

            weighted_task_loss = model.get_task_loss(task, task_loss)
            total_loss = weighted_task_loss if total_loss is None else (total_loss + weighted_task_loss)
            active_task_num += 1
            batch_loss_log[task] = float(task_loss.detach().cpu())

        if total_loss is None:
            continue

        total_loss = total_loss / max(active_task_num, 1)
        total_loss.backward()
        optimizer.step()

        uniprot_id_list.extend(batch["uniprot_id"])
        for task in tasks:
            if task == 'activeSite':
                target_all = batch['protein'].label_activeSite.detach().cpu()
                pred_all = outputs['activeSite'].detach().cpu()
                ptr = batch['protein'].ptr.detach().cpu()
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

        if len(batch_loss_log) > 0:
            batch_loss_desc = ' '.join([f"{task}:{loss_value:.3f}" for task, loss_value in batch_loss_log.items()])
            progress_bar.set_description(f"[31mloss: {total_loss.item():.4f} | {batch_loss_desc}[0m")
        else:
            progress_bar.set_description(f"[31mloss: {total_loss.item():.4f}[0m")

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



def train_and_validate(model: torch.nn.Module, dataloader_train, dataloader_valid,
                       optimizer, scheduler, loss_fn_per_task,
                       device, hyperparams, log, output_root, output_checkpoint_dir, use_wandb,
                       tasks=None, scalers=None):
    tasks = list(tasks or [])
    epochs_num = hyperparams.run.epochs_num
    warm_up = hyperparams.run.warm_up
    patience = hyperparams.run.patience
    assert warm_up <= epochs_num, f"warm_up {warm_up} should be less than epochs_num {epochs_num}"

    metrics_template_reg = {
        "MSE": float('inf'),
        "RMSE": float('inf'),
        "PCC": float('-inf'),
        "SCC": float('-inf'),
        "R2": float('-inf'),
    }
    metrics_template_cls = {
        "Accuracy": 0.0,
        "Precision": 0.0,
        "Recall": 0.0,
        "F1": 0.0,
        "AUROC": 0.0,
        "AUPR": 0.0,
    }
    best_metrics_valid_per_task = {}
    Metrics_per_task = {}
    for task in tasks:
        if task_type[task] == 'regression':
            best_metrics_valid_per_task[task] = metrics_template_reg.copy()
            Metrics_per_task[task] = Metrics_regression
        elif task_type[task] == 'classification':
            best_metrics_valid_per_task[task] = metrics_template_cls.copy()
            Metrics_per_task[task] = Metrics_classification
        elif task == 'activeSite':
            best_metrics_valid_per_task[task] = metrics_template_cls.copy()
            Metrics_per_task[task] = Metrics_annotation
        else:
            raise ValueError(f"Unknown task type for task {task}")

    best_epoch_valid = 0
    epochs_not_improving_valid = 0
    improve_or_not_valid = ""


    for epoch in range(1, epochs_num+1):
        start = utils.get_current_timestamp()

        # train
        result_train = train(model, dataloader_train, optimizer, scheduler, loss_fn_per_task, device, tasks, scalers)
        metrics_train_per_task = {task: Metrics_per_task[task](result_train[f'label_{task}'], result_train[f'prediction_{task}']) for task in tasks}

        # valid
        result_valid = evaluate(model, dataloader_valid, device, tasks)
        metrics_valid_per_task = {task: Metrics_per_task[task](result_valid[f'label_{task}'], result_valid[f'prediction_{task}']) for task in tasks}
        avg_metric_valid = avg_metric_over_tasks(metrics_valid_per_task, task_type, over_metric_reg='R2')


        # save checkpoint
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict() if scheduler is not None else None,
        }

        # save best valid
        obj_max = 1 # 1: the larger the better; -1: the smaller the better

        if epoch >= warm_up:
            # best valid
            best_avg_metric_valid = avg_metric_over_tasks(best_metrics_valid_per_task, task_type, over_metric_reg='R2')
            if obj_max * avg_metric_valid > obj_max * best_avg_metric_valid:
                torch.save(checkpoint, f"{output_checkpoint_dir}/checkpoint.pth")
                delete_files = glob.glob(f"{output_root}/best_valid_epoch*.csv")
                for file in delete_files:
                    os.remove(file)
                result_valid.to_csv(f"{output_root}/best_valid_epoch{epoch}.csv", index=False)
                
                best_metrics_valid_per_task.update(metrics_valid_per_task)
                best_epoch_valid = epoch
                epochs_not_improving_valid = 0
                improve_or_not_valid = ""
            else:
                epochs_not_improving_valid += 1
                improve_or_not_valid = f"NIE +{epochs_not_improving_valid}"

        end = utils.get_current_timestamp()
        spent_time = utils.elapse_time(start, end)


        # record epoch progress
        utils.write_log(log, f"Epoch[{epoch}/{epochs_num}] spent_time: {spent_time} lr: {optimizer.param_groups[0]['lr']:.3e};")
        utils.write_log(log, f"- Train metrics: {'| '.join([f'{task}: {metric2string(metrics_train_per_task[task])}' for task in tasks])}")
        utils.write_log(log, f"- Valid metrics: {'| '.join([f'{task}: {metric2string(metrics_valid_per_task[task])}' for task in tasks])} {improve_or_not_valid}")

        if use_wandb:
            wandb_to_log = {}
            wandb_to_log['avg'] = {
                "valid": avg_metric_valid,
            }
            for task in tasks:
                if task_type[task] == 'regression':
                    metrics_to_log = ['R2']
                else:
                    metrics_to_log = ['F1']
                wandb_to_log[task] = {
                    "train": {m: metrics_train_per_task[task][m] for m in metrics_to_log},
                    "valid": {m: metrics_valid_per_task[task][m] for m in metrics_to_log},
                }
            wandb.log(wandb_to_log)

        if epochs_not_improving_valid >= patience:
            break




if __name__ == "__main__":
    
    args = parser.parse_args()
    tasks = list(utils.get_tasks(args.pretraining))
    mode_name = utils.get_mode_name(args.pretraining)
    dataset_filepath = utils.get_default_dataset_filepath(args.pretraining)
    hyperparams_filepath = utils.get_default_hyperparams_filepath(args.pretraining)

    if args.pretraining and args.pretrained_checkpoint_filepath is not None:
        raise ValueError("--pretrained_checkpoint_filepath is only supported for the main task preset")

    # create output directory
    run_id = time.strftime("%Y%m%d-%H%M%S")
    output_root = os.path.join(args.output_dir, run_id)
    os.makedirs(output_root, exist_ok=True)
    output_checkpoint_dir = os.path.join(output_root, "checkpoint")
    os.makedirs(output_checkpoint_dir, exist_ok=True)


    # set log file
    log_filepath = f"{output_root}/train.log"
    log = open(log_filepath, 'w', buffering=1)
    utils.write_log(log, f"\n[Command]\npython {' '.join(sys.argv)}\n")
    if args.use_wandb:
        if wandb is None:
            raise ImportError("wandb is not installed. Install it or disable --use_wandb.")
        wandb.login()


    # load hyperparameters
    utils.write_log(log, f"[Hyperparams]")
    assert os.path.exists(hyperparams_filepath), f"Hyperparams file {hyperparams_filepath} does not exist"
    hyperparams = utils.Params(hyperparams_filepath)
    if args.debug:
        args.num_workers = 0
        hyperparams.dataset.batch_size = 2
        hyperparams.run.epochs_num = 10
        hyperparams.run.warm_up = 3
        hyperparams.run.patience = 3
    else:
        hyperparams.save(f"{output_root}/hyperparams.json")
    utils.write_log(log, f"{str(hyperparams.dict)}\n")
    

    # fix random seed
    utils.seed_everything(hyperparams.run.seed)


    # choose device
    utils.write_log(log, f"[Device]")
    if torch.cuda.is_available() and args.gpu is not None:
        gpu_ids = list(range(torch.cuda.device_count()))
        utils.write_log(log, f"Available GPUs: {gpu_ids}")
        device = torch.device("cuda", gpu_ids[args.gpu])
    else:
        device = torch.device("cpu")
    utils.write_log(log, f"- Using device: {device}\n")

    # Tasks
    utils.write_log(log, f"[Mode]")
    utils.write_log(log, f"- Mode: {mode_name}")
    utils.write_log(log, f"- Training on tasks: {tasks}\n")



    utils.write_log(log, f"==================== Training  @{utils.get_current_time()} ====================")
    if args.use_wandb:
        name = f"{run_id}-{mode_name}"
        wandb.init(project="GeoZyme", group=run_id, name=name)
        wandb.config.update(hyperparams.dict)
        wandb.config.update({"mode": mode_name, "tasks": tasks})

    # load dataset
    utils.write_log(log, f"[Dataset]")
    data = pd.read_csv(dataset_filepath)
    data['uniprot_id'] = data['uniprot_id'].astype(str)
    data = data[['uniprot_id', 'sequence'] + [f'label_{task}' for task in tasks] + ['split']]
    utils.write_log(log, f"- Loaded dataset from '{dataset_filepath}'")

    data_train = data[data['split'] == 'train'].reset_index(drop=True)
    data_test = data[data['split'] == 'test'].reset_index(drop=True)
    if 'valid' in data['split'].values:
        data_valid = data[data['split'] == 'valid'].reset_index(drop=True)
    else:
        valid_ratio = hyperparams.dataset.valid_ratio
        all_train_indices = data_train.index.values
        valid_indices = set()
        for task in tasks:
            label_col = f'label_{task}'
            task_specific_indices = data_train[data_train[label_col].notna()].index.values
            if len(task_specific_indices) == 0:
                continue
            num_task_valid = int(len(task_specific_indices) * valid_ratio)
            num_task_valid = max(num_task_valid, 1) if len(task_specific_indices) > 0 else 0
            task_valid_choice = np.random.choice(task_specific_indices, num_task_valid, replace=False)
            valid_indices.update(task_valid_choice)
        valid_indices = np.array(list(valid_indices))
        train_indices = np.setdiff1d(all_train_indices, valid_indices)

        data_valid = data_train.loc[valid_indices].reset_index(drop=True)
        data_train = data_train.loc[train_indices].reset_index(drop=True)

        for task in tasks:
            val_count = data_valid[f'label_{task}'].notna().sum()
            train_count = data_train[f'label_{task}'].notna().sum()
            utils.write_log(log, f"  * Task {task}: Train={train_count}, Valid={val_count}")

    if args.debug:
        train_n = min(len(data_train), 30)
        valid_n = min(len(data_valid), 20)
        test_n = min(len(data_test), 20)
        if train_n > 0:
            data_train = data_train.sample(n=train_n, random_state=hyperparams.run.seed).reset_index(drop=True)
        if valid_n > 0:
            data_valid = data_valid.sample(n=valid_n, random_state=hyperparams.run.seed).reset_index(drop=True)
        if test_n > 0:
            data_test = data_test.sample(n=test_n, random_state=hyperparams.run.seed).reset_index(drop=True)

    utils.write_log(log, "- Label availability per split:")
    for split_name, split_df in [('train', data_train), ('valid', data_valid), ('test', data_test)]:
        counts = [f"{task}:{int(split_df[f'label_{task}'].notna().sum())}" for task in tasks]
        utils.write_log(log, f"  * {split_name}: {' | '.join(counts)}")

    dataset_train = get_dataset(data_train, args.feature_dir, pretraining=args.pretraining)

    use_balanced_task_batch = (not args.pretraining) and (not args.disable_balanced_task_batch)
    if use_balanced_task_batch:
        balanced_sampler = BalancedMultiTaskBatchSampler(
            data=data_train,
            tasks=tasks,
            batch_size=hyperparams.dataset.batch_size,
            steps_per_epoch=args.balanced_steps_per_epoch,
            seed=hyperparams.run.seed,
        )
        dataloader_train = DataLoader(
            dataset_train,
            batch_sampler=balanced_sampler,
            num_workers=args.num_workers,
            pin_memory=args.pin_memory
        )
        utils.write_log(log, f"- Using balanced multi-task mixed-batch sampler; steps_per_epoch={len(balanced_sampler)}")
    else:
        dataloader_train = DataLoader(dataset_train, batch_size=hyperparams.dataset.batch_size, shuffle=True, drop_last=False,
                                num_workers=args.num_workers, pin_memory=args.pin_memory)
        utils.write_log(log, f"- Using standard shuffled DataLoader")

    dataset_valid = get_dataset(data_valid, args.feature_dir, pretraining=args.pretraining)
    dataloader_valid = DataLoader(dataset_valid, batch_size=hyperparams.dataset.batch_size, shuffle=False, drop_last=False,
                            num_workers=args.num_workers, pin_memory=args.pin_memory)
    dataset_test = get_dataset(data_test, args.feature_dir, pretraining=args.pretraining)
    dataloader_test = DataLoader(dataset_test, batch_size=hyperparams.dataset.batch_size, shuffle=False, drop_last=False,
                           num_workers=args.num_workers, pin_memory=args.pin_memory)
    utils.write_log(log, f"- Dataset_train: {len(dataset_train)}; Dataloader_train: {len(dataloader_train)}")
    utils.write_log(log, f"- Dataset_valid: {len(dataset_valid)}; Dataloader_valid: {len(dataloader_valid)}")
    utils.write_log(log, f"- Dataset_test: {len(dataset_test)}; Dataloader_test: {len(dataloader_test)}\n")


    # build model
    utils.write_log(log, f"[Model]")
    model = get_model(hyperparams.model, pretraining=args.pretraining).to(device)
    if args.pretrained_checkpoint_filepath is not None:
        model_state_dict = torch.load(args.pretrained_checkpoint_filepath, map_location=device)['model_state_dict']

        filtered_state_dict = {}
        for k, v in model_state_dict.items():
            if k.startswith('graph_unit'):
                filtered_state_dict[k] = v
            elif k.startswith('log_vars.activeSite'):
                filtered_state_dict[k] = v
            elif k.startswith('log_vars.pHenv'):
                filtered_state_dict[k.replace('log_vars.pHenv', 'log_vars.pHopt')] = v
            elif k.startswith('log_vars.Togt'):
                filtered_state_dict[k.replace('log_vars.Togt', 'log_vars.Topt')] = v
                filtered_state_dict[k.replace('log_vars.Togt', 'log_vars.Tm')] = v
            elif k.startswith('heads.pHenv') and 'pHopt' in tasks:
                new_key = k.replace('heads.pHenv', 'heads.pHopt')
                filtered_state_dict[new_key] = v
            elif k.startswith('heads.Togt'):
                if 'Topt' in tasks:
                    new_key = k.replace('heads.Togt', 'heads.Topt')
                    filtered_state_dict[new_key] = v
                if 'Tm' in tasks:
                    new_key = k.replace('heads.Togt', 'heads.Tm')
                    filtered_state_dict[new_key] = v
            else:
                continue
        model.load_state_dict(filtered_state_dict, strict=False)
        utils.write_log(log, f"- Loaded pretrained model from {args.pretrained_checkpoint_filepath}")
    else:
        utils.write_log(log, f"- Training from scratch")


    # choose optimizer, scheduler, loss_fn
    if args.pretrained_checkpoint_filepath is not None:
        lr_configs = {
            'graph_unit': args.unit_lr,
            'heads': args.head_lr,
            'attention_heads': args.head_lr,
        }
        params_to_optimize = []
        allocated_params_ids = set()
        for prefix, lr in lr_configs.items():
            relevant_params = []
            for name, param in model.named_parameters():
                if name.startswith(prefix) and id(param) not in allocated_params_ids:
                    relevant_params.append(param)
                    allocated_params_ids.add(id(param))
            
            if relevant_params:
                params_to_optimize.append({'params': relevant_params, 'lr': lr})

        remaining_params = [p for p in model.parameters() if id(p) not in allocated_params_ids]
        if remaining_params:
            params_to_optimize.append({'params': remaining_params, 'lr': hyperparams.optimizer.lr})

        optimizer = torch.optim.Adam(
            params_to_optimize,
            betas=hyperparams.optimizer.beta,
            weight_decay=hyperparams.optimizer.weight_decay,
            eps=hyperparams.optimizer.eps
        )

    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=hyperparams.optimizer.lr, betas=hyperparams.optimizer.beta,
                                        weight_decay=hyperparams.optimizer.weight_decay, eps=hyperparams.optimizer.eps)
    scheduler = None

    loss_fn_per_task = {}
    for task in tasks:
        t_type = task_type[task]
        if t_type == 'regression':
            loss_fn_per_task[task] = torch.nn.SmoothL1Loss(reduction='none', beta=1.0)
            utils.write_log(log, f"- Task {task}: Using SmoothL1Loss")
        elif t_type == 'classification' or t_type == 'annotation':
            loss_fn_per_task[task] = FocalLoss(alpha=0.25, gamma=2.0, reduction='none')
            utils.write_log(log, f"- Task {task}: Using FocalLoss")
        else:
            raise ValueError(f"Unknown task type for {task}")


    utils.write_log(log, f"[Scalers]")
    if args.use_scaler:
        scalers = {}
        for task in tasks:
            if task_type[task] == 'regression':
                valid_vals = data_train[f'label_{task}'].dropna().values
                mean = float(np.mean(valid_vals))
                std = float(np.std(valid_vals))
                scalers[task] = utils.ZScoreScaler(mean, std)
                utils.write_log(log, f"- {task}: Mean={mean:.4f}, Std={std:.4f}")
    else:
        scalers = None
        utils.write_log(log, f"- No scaler used\n")
    # ==========================


    utils.write_log(log, f"[Training]")
    train_and_validate(model, dataloader_train, dataloader_valid, optimizer, scheduler, loss_fn_per_task,
              device, hyperparams, log, output_root, output_checkpoint_dir, args.use_wandb, tasks, scalers)

    utils.write_log(log, f"[Testing]")
    checkpoint_filepath = os.path.join(output_checkpoint_dir, "checkpoint.pth")
    assert os.path.isfile(checkpoint_filepath), f"Model checkpoint file '{checkpoint_filepath}' not found"
    checkpoint = torch.load(checkpoint_filepath, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'], strict=False)
    model.eval()
    utils.write_log(log, f"- Loaded model from '{checkpoint_filepath}'")

    result_test = evaluate(model, dataloader_test, device, tasks)
    result_test.drop(columns=[f'label_{task}' for task in tasks], inplace=True)
    result_test = pd.merge(
        data_test,
        result_test[['uniprot_id'] + [f'prediction_{task}' for task in tasks]],
        on=["uniprot_id"],
        how="left",
    )

    output_filepath = os.path.join(output_root, "test.csv")
    result_test.to_csv(output_filepath, index=False)
    utils.write_log(log, f"- Saved result to '{output_filepath}'\n")

    utils.write_log(log, f"[Metrics]")
    for task in tasks:
        if task_type[task] == 'regression':
            Metrics = Metrics_regression
            metrics_to_log = ['MSE', 'RMSE', 'PCC', 'SCC', 'R2']
        elif task_type[task] == 'classification':
            Metrics = Metrics_classification
            metrics_to_log = ['Accuracy', 'Precision', 'Recall', 'F1', 'AUROC', 'AUPR']
        elif task == 'activeSite':
            Metrics = Metrics_annotation
            metrics_to_log = ['Accuracy', 'Precision', 'Recall', 'F1', 'AUROC', 'AUPR']
        else:
            raise ValueError(f"Unknown task type for task {task}")

        metrics_test = Metrics(
            result_test[f'label_{task}'],
            result_test[f'prediction_{task}'],
            method_name='prediction',
        )
        metrics_test = {metric_name: metrics_test[metric_name] for metric_name in metrics_to_log}
        utils.write_log(log, f"- {task} Metrics: {metric2string(metrics_test)}")

    if args.use_wandb:
        wandb.finish()

    utils.write_log(log, f"==================== Finished Training @{utils.get_current_time()} ====================\n")


    log.close()
