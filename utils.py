import os
import json
import easydict
import random
import datetime

import numpy as np
import torch

from typing import Literal
from scipy.ndimage import gaussian_filter1d, convolve1d
from scipy.signal.windows import triang


MAIN_TASKS = ("pHopt", "Topt", "Tm", "sol", "activeSite")
PRETRAIN_TASKS = ("pHenv", "Togt", "activeSite")
TASK_TYPE = {
    "pHopt": "regression",
    "pHenv": "regression",
    "Topt": "regression",
    "Tm": "regression",
    "Togt": "regression",
    "sol": "classification",
    "activeSite": "annotation",
}
DEFAULT_DATASET_FILEPATH = {
    False: "./data/dataset_MultiTask_pHoptToptTmSol.csv",
    True: "./data/dataset_MultiTask_pHenvTogt.csv",
}
DEFAULT_HYPERPARAMS_FILEPATH = {
    False: "./config/hyperparams.json",
    True: "./config/hyperparams_pretraining.json",
}
DEFAULT_CHECKPOINT_FILEPATH = {
    False: "./checkpoints/checkpoint.pth",
    True: "./checkpoints/checkpoint_pretraining.pth",
}
DEFAULT_FASTA_FILEPATH = "./demo/input.fasta"


def get_tasks(pretraining: bool = False):
    return PRETRAIN_TASKS if pretraining else MAIN_TASKS


def get_mode_name(pretraining: bool = False):
    return "pretraining" if pretraining else "main"


def get_default_dataset_filepath(pretraining: bool = False):
    return DEFAULT_DATASET_FILEPATH[bool(pretraining)]


def get_default_hyperparams_filepath(pretraining: bool = False):
    return DEFAULT_HYPERPARAMS_FILEPATH[bool(pretraining)]


def get_default_checkpoint_filepath(pretraining: bool = False):
    return DEFAULT_CHECKPOINT_FILEPATH[bool(pretraining)]


def get_default_fasta_filepath():
    return DEFAULT_FASTA_FILEPATH


def get_label_columns(pretraining: bool = False):
    return [f"label_{task}" for task in get_tasks(pretraining)]


def add_boolean_arg(parser, name: str, default: bool, help_text: str):
    group = parser.add_mutually_exclusive_group()
    group.add_argument(f"--{name}", dest=name, action="store_true", help=help_text)
    group.add_argument(
        f"--no-{name.replace('_', '-')}",
        dest=name,
        action="store_false",
        help=f"disable {help_text.rstrip('.')}",
    )
    parser.set_defaults(**{name: default})


def ensure_parent_dir(filepath: str):
    parent_dir = os.path.dirname(filepath)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)



class Params():
    """Class that loads hyperparameters from a dict or a json file.

    Example:
    ```
    params = Params(json_path)
    print(params.learning_rate)
    params.learning_rate = 0.5  # change the value of learning_rate in params
    ```
    """

    def __init__(self, params):
        if isinstance(params, str):
            with open(params) as f:
                params = json.load(f)
                
        assert isinstance(params, dict)
        params = easydict.EasyDict(params)
        self.__dict__.update(params)

    def save(self, json_path):
        with open(json_path, 'w') as f:
            json.dump(self.__dict__, f, indent=4)

    def update(self, params: dict):
        self.__dict__.update(params)

    @property
    def dict(self):
        """Gives dict-like access to Params instance by `params.dict['learning_rate']"""
        return self.__dict__


def seed_everything(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def write_log(logFile, text: str, isPrint=True):
    if isPrint:
        print(text)
    logFile.write(text)
    logFile.write('\n')


def get_current_time():
    current_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")

    return current_time

def get_current_timestamp():
    current_timestamp = datetime.datetime.now()

    return current_timestamp

def elapse_time(start: datetime.datetime, end: datetime.datetime):
    elapse = round((end - start).total_seconds())
    elapse = datetime.timedelta(seconds=elapse)

    return elapse



class ZScoreScaler:
    def __init__(self, mean, std):
        self.mean = mean
        self.std = std if std != 0 else 1.0
    
    def normalize(self, x):
        return (x - self.mean) / self.std
    
    def denormalize(self, x):
        return x * self.std + self.mean


