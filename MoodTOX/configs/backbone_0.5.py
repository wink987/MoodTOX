dropout = 0.5

model = {
    role: dict(
        type='MoodTOXBackbone',
        node_feat_size=39,
        edge_feat_size=10,
        num_layers=4,
        num_timesteps=2,
        emb_dim=128,
        dropout=dropout,
    )
    for role in ('main', 'sub', 'conditional', 'domain')
}
