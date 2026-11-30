"""Locked evaluation metrics for LLM Continual Learning (OP, BWT, FWT, CCS)."""

from dataclasses import dataclass
from typing import Dict, List


@dataclass
class ContinualMetrics:
    op: float
    bwt: float
    fwt: float
    held_out_retention: float
    ccs: float

    def to_dict(self) -> Dict[str, float]:
        return {
            "OP": round(self.op, 4),
            "BWT": round(self.bwt, 4),
            "FWT": round(self.fwt, 4),
            "HeldOut_Retention": round(self.held_out_retention, 4),
            "CCS": round(self.ccs, 4),
        }


def compute_continual_metrics(
    acc_matrix: List[List[float]],
    zero_shot_acc: List[float],
    held_out_init: float,
    held_out_final: float,
) -> ContinualMetrics:
    """Compute locked continual learning metrics from a T x T accuracy matrix (0-100 scale).

    Args:
        acc_matrix: T x T list where acc_matrix[t][i] is accuracy on task i after training task t.
        zero_shot_acc: Length-T list of zero-shot accuracies a_{0, i} before continual training.
        held_out_init: Held-out general benchmark accuracy before task 0.
        held_out_final: Held-out general benchmark accuracy after final task T-1.
    """
    num_tasks = len(acc_matrix)
    if num_tasks < 2:
        raise ValueError("Continual learning evaluation requires at least 2 tasks.")

    op = sum(acc_matrix[num_tasks - 1][i] for i in range(num_tasks)) / num_tasks
    bwt = sum(acc_matrix[num_tasks - 1][i] - acc_matrix[i][i] for i in range(num_tasks - 1)) / (num_tasks - 1)
    fwt = sum(acc_matrix[i - 1][i] - zero_shot_acc[i] for i in range(1, num_tasks)) / (num_tasks - 1)

    if held_out_init <= 0:
        retention = 0.0
    else:
        retention = 100.0 * min(1.0, held_out_final / held_out_init)

    ccs = 0.5 * op + 0.3 * retention + 0.2 * max(0.0, 100.0 + bwt)
    return ContinualMetrics(
        op=op,
        bwt=bwt,
        fwt=fwt,
        held_out_retention=retention,
        ccs=ccs,
    )
