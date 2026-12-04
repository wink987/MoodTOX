_base_ = './_brics_base.py'
ann_file = 'data/ic50/lbap_core_ic50_scaffold_brics.json'

data = {
    split: dict(ann_file=ann_file)
    for split in ('train', 'ood_val', 'ood_test')
}
