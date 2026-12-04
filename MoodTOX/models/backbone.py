from dgllife.model import AttentiveFPGNN as BackboneGNN
from dgllife.model import AttentiveFPReadout as BackboneReadout
from drugood.models import BACKBONES
from torch import nn


@BACKBONES.register_module()
class MoodTOXBackbone(nn.Module):
    def __init__(self, node_feat_size, edge_feat_size, num_layers,
                 num_timesteps, emb_dim, dropout):
        super().__init__()
        self.edge_feat_size = edge_feat_size
        self.gnn = BackboneGNN(
            node_feat_size=node_feat_size,
            edge_feat_size=edge_feat_size,
            num_layers=num_layers,
            graph_feat_size=emb_dim,
            dropout=dropout,
        )
        self.readout = BackboneReadout(
            feat_size=emb_dim, num_timesteps=num_timesteps, dropout=dropout
        )

    def forward(self, graph):
        node_feats = graph.ndata["x"]
        # DrugOOD stores an empty bond feature vector for graphs without bonds.
        edge_feats = graph.edata["x"].reshape(graph.num_edges(), self.edge_feat_size)
        node_embeddings = self.gnn(graph, node_feats, edge_feats)
        return self.readout(graph, node_embeddings)
