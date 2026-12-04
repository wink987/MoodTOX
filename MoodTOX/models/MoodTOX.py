from math import sqrt

import torch
from torch import nn

from .utils import collect_batch_substrure_graphs

__all__ = ['MoodTOX', 'ConditionalGnn', 'DomainClassifier']


class SubstructureAttention(nn.Module):
    def __init__(self, molecule_dim, substructure_dim, projection_dim):
        super().__init__()
        self.model_dim = projection_dim
        self.WQ = nn.Linear(molecule_dim, projection_dim)
        self.WK = nn.Linear(substructure_dim, projection_dim)

    def forward(self, molecules, keys, values, mask=None):
        queries = self.WQ(molecules)
        projected_keys = self.WK(keys)
        logits = (queries @ projected_keys.T) / sqrt(self.model_dim)
        if mask is not None:
            logits = logits.masked_fill(mask, -(1 << 32))
        return logits.softmax(dim=-1) @ values


class MoodTOX(nn.Module):
    def __init__(self, base, sub, num_class, base_dim, sub_dim, dropout=0.5):
        super().__init__()
        self.base_model = base
        self.sub_model = sub
        self.base_dim = base_dim
        self.sub_dim = sub_dim
        self.aggr = SubstructureAttention(base_dim, sub_dim, max(base_dim, sub_dim))

        layers = [nn.Linear(sub_dim, sub_dim)]
        if 0 < dropout < 1:
            layers.append(nn.Dropout(dropout))
        layers.extend((nn.ReLU(), nn.Linear(sub_dim, num_class)))
        self.predictor = nn.Sequential(*layers)

    def substruct_feats(self, subs, device, return_mask=True):
        if not return_mask:
            graphs = collect_batch_substrure_graphs(subs, return_mask=False)
            return self.sub_model(graphs.to(device))

        graphs, membership = collect_batch_substrure_graphs(subs)
        return self.sub_model(graphs.to(device)), membership

    def forward(self, graphs, subs):
        molecule_embeddings = self.base_model(graphs)
        substructure_embeddings, membership = self.substruct_feats(subs, graphs.device)
        mask = ~torch.from_numpy(membership).to(graphs.device)
        pooled = self.aggr(
            molecule_embeddings, substructure_embeddings, substructure_embeddings, mask
        )
        return self.predictor(pooled)


class ConditionalGnn(nn.Module):
    def __init__(self, emb_dim, backend_dim, backend, num_domain, num_class):
        super().__init__()
        self.emb_dim = emb_dim
        self.class_emb = nn.Parameter(torch.zeros(num_domain, emb_dim))
        self.backend = backend
        self.predictor = nn.Linear(backend_dim + emb_dim, num_class)

    def forward(self, batched_data, domains):
        domain_embeddings = self.class_emb.index_select(0, domains)
        graph_embeddings = self.backend(batched_data)
        features = torch.cat((graph_embeddings, domain_embeddings), dim=1)
        return self.predictor(features)


class DomainClassifier(nn.Module):
    def __init__(self, backend_dim, backend, num_domain, num_task):
        super().__init__()
        self.backend = backend
        self.num_task = num_task
        self.predictor = nn.Linear(backend_dim + num_task, num_domain)

    def forward(self, batched_data):
        graph_embeddings = self.backend(batched_data['input'])
        labels = batched_data['gt_label']
        if labels.is_floating_point():
            labels = torch.nan_to_num(labels)
        label_features = labels.float().reshape(len(labels), self.num_task)
        return self.predictor(torch.cat((graph_embeddings, label_features), dim=-1))
