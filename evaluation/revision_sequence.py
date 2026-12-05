"""Trace-level stratigraphic metrics for the reconstructed experiments."""

from functools import lru_cache

import numpy as np


def compress(trace):
    return tuple(trace[np.r_[True, trace[1:] != trace[:-1]]].tolist())


@lru_cache(maxsize=100_000)
def osa(first, second):
    if first == second:
        return 0
    rows, cols = len(first), len(second)
    two_back = None
    previous = list(range(cols + 1))
    for i in range(1, rows + 1):
        current = [i] + [0] * cols
        for j in range(1, cols + 1):
            current[j] = min(previous[j] + 1, current[j-1] + 1,
                             previous[j-1] + (first[i-1] != second[j-1]))
            if i > 1 and j > 1 and first[i-1] == second[j-2] and first[i-2] == second[j-1]:
                current[j] = min(current[j], two_back[j-2] + 1)
        two_back, previous = previous, current
    return previous[-1]


class SequenceScores:
    def __init__(self, allowed):
        self.allowed = allowed
        self.sas_sum = self.traces = self.valid = self.transitions = 0

    def update(self, prediction, target):
        for predicted_trace, target_trace in zip(prediction.T, target.T):
            pred, truth = compress(predicted_trace), compress(target_trace)
            pairs = set(zip(pred, pred[1:]))
            self.sas_sum += 1 - osa(truth, pred) / max(len(truth), len(pred))
            self.traces += 1
            self.valid += len(pairs & self.allowed)
            self.transitions += len(pairs)

    def merge(self, other):
        self.sas_sum += other.sas_sum
        self.traces += other.traces
        self.valid += other.valid
        self.transitions += other.transitions

    def metrics(self):
        return {'SAS': self.sas_sum / self.traces,
                'TVS': self.valid / self.transitions if self.transitions else float('nan'),
                'TVS_valid': self.valid, 'TVS_total': self.transitions}
