_base_ = './_brics_base.py'
ann_file = 'data/ec50/lbap_core_ec50_scaffold_brics.json'

data = {
    split: dict(ann_file=ann_file)
    for split in ('train', 'ood_val', 'ood_test')
}
data['real_train_dom'] = 850
