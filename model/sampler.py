import math

import numpy as np
from torch.utils.data import Sampler


class BalancedMultiTaskBatchSampler(Sampler):
    """
    Build a mixed batch where each step draws a balanced quota from every task.
    """

    def __init__(self, data, tasks, batch_size, steps_per_epoch=None, seed=42):
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")

        self.tasks = list(tasks)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self._epoch = 0

        self.task_to_indices = {}
        for task in self.tasks:
            indices = data.index[data[f"label_{task}"].notna()].tolist()
            if len(indices) == 0:
                raise ValueError(
                    f"Task '{task}' has no labeled training samples, cannot build balanced sampler"
                )
            self.task_to_indices[task] = indices

        self.all_indices = list(range(len(data)))
        default_steps = math.ceil(len(self.all_indices) / max(self.batch_size, 1))
        self.steps_per_epoch = (
            int(steps_per_epoch) if steps_per_epoch is not None else default_steps
        )

    def __len__(self):
        return self.steps_per_epoch

    def _reshuffle(self, indices, rng):
        perm = rng.permutation(indices)
        return perm.tolist()

    def _next_index(self, task, pools, ptrs, rng):
        pool = pools[task]
        ptr = ptrs[task]
        if ptr >= len(pool):
            pool = self._reshuffle(self.task_to_indices[task], rng)
            pools[task] = pool
            ptr = 0
        idx = pool[ptr]
        ptrs[task] = ptr + 1
        return idx

    def _next_filler(self, pool_all, ptr_all, rng):
        if ptr_all >= len(pool_all):
            pool_all = self._reshuffle(self.all_indices, rng)
            ptr_all = 0
        idx = pool_all[ptr_all]
        ptr_all += 1
        return idx, pool_all, ptr_all

    def _step_quotas(self, step):
        num_tasks = len(self.tasks)
        quotas = {task: 0 for task in self.tasks}

        if self.batch_size >= num_tasks:
            base = self.batch_size // num_tasks
            remainder = self.batch_size % num_tasks
            for i, task in enumerate(self.tasks):
                quotas[task] = base + (1 if i < remainder else 0)
        else:
            start = (step * self.batch_size) % num_tasks
            for offset in range(self.batch_size):
                task = self.tasks[(start + offset) % num_tasks]
                quotas[task] += 1

        return quotas

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self._epoch)
        self._epoch += 1

        pools = {
            task: self._reshuffle(indices, rng)
            for task, indices in self.task_to_indices.items()
        }
        ptrs = {task: 0 for task in self.tasks}
        pool_all = self._reshuffle(self.all_indices, rng)
        ptr_all = 0

        for step in range(self.steps_per_epoch):
            quotas = self._step_quotas(step)
            sampled = []
            for task in self.tasks:
                for _ in range(quotas[task]):
                    sampled.append(self._next_index(task, pools, ptrs, rng))

            batch = []
            seen = set()
            for idx in sampled:
                if idx not in seen:
                    batch.append(idx)
                    seen.add(idx)

            while len(batch) < self.batch_size:
                idx, pool_all, ptr_all = self._next_filler(pool_all, ptr_all, rng)
                if idx in seen:
                    continue
                batch.append(idx)
                seen.add(idx)

            rng.shuffle(batch)
            yield batch
