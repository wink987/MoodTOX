from drugood.datasets import DATASETS, DrugOODDataset

__all__ = ['LBAPDatasetWithSub', 'LBAPDatasetWithChem']


@DATASETS.register_module()
class LBAPDatasetWithSub(DrugOODDataset):
    include_smiles = False

    def prepare_data(self, idx):
        record = self.data_infos[idx]
        smiles = record['smiles']
        sample = {'input': smiles}
        if self.include_smiles:
            sample['smiles'] = smiles
        sample.update(
            gt_label=int(record[self.label_key]),
            group=record['domain_id'],
            subs=record['substructure'],
        )
        return self.pipeline(sample)


@DATASETS.register_module()
class LBAPDatasetWithChem(LBAPDatasetWithSub):
    include_smiles = True
