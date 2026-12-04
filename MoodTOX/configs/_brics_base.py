dataset_type = 'LBAPDatasetWithSub'
train_pipeline = [
    dict(type='SmileToGraph', keys=['input']),
    dict(type='Collect', keys=['input', 'gt_label', 'group', 'subs']),
]
test_pipeline = [
    dict(type=step['type'], keys=step['keys'].copy()) for step in train_pipeline
]

data = dict(samples_per_gpu=128, workers_per_gpu=4)
for _split in ('train', 'ood_val', 'ood_test'):
    data[_split] = dict(
        split=_split,
        type=dataset_type,
        pipeline=train_pipeline if _split == 'train' else test_pipeline,
    )
del _split
data['num_class'] = 2
