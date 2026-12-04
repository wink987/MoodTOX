import torch
import numpy as np
import dgl
from drugood.utils import smile2graph
from sklearn.metrics import roc_auc_score


def split_into_groups(g):
    unique_groups, unique_counts = torch.unique(
        g, sorted=False, return_counts=True
    )
    group_indices = [
        torch.nonzero(g == group, as_tuple=True)[0]
        for group in unique_groups
    ]
    return unique_groups, group_indices, unique_counts


def collect_batch_substrure_graphs(subs, return_mask=True):
    unique_substructures = set()
    for molecule_substructures in subs:
        unique_substructures.update(molecule_substructures)

    ordered_substructures = list(unique_substructures)
    batch = dgl.batch([smile2graph(smiles) for smiles in ordered_substructures])
    if not return_mask:
        return batch

    column_by_smiles = {
        smiles: column for column, smiles in enumerate(ordered_substructures)
    }
    mask = np.zeros((len(subs), len(ordered_substructures)), dtype=bool)
    for row, molecule_substructures in enumerate(subs):
        columns = [column_by_smiles[smiles] for smiles in molecule_substructures]
        mask[row, columns] = True
    return batch, mask


def evaluate(pred, gt, metric='auc'):
    names = [metric] if isinstance(metric, str) else metric
    unsupported = set(names) - {'auc', 'accuracy'}
    if unsupported:
        raise ValueError(f'Invalid Value {unsupported}')

    scores = {}
    for name in names:
        if name == 'auc':
            probability_sum = pred[:, 0] + pred[:, 1]
            assert torch.all(torch.abs(probability_sum - 1) < 1e-2), \
                "Input should be a binary distribution"
            scores[name] = roc_auc_score(gt, pred[:, 1])
        else:
            labels = pred.argmax(dim=-1)
            correct = torch.sum(labels.long() == gt.long())
            scores[name] = (correct / len(labels)).item()
    return scores
