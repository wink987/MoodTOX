import argparse
import ast

import torch
from drugood.datasets import build_dataloader, build_dataset
from mmcv import Config
from torch_geometric.seed import seed_everything
from tqdm import tqdm

from models import MoodTOX, evaluate


def experiment_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--data_config', default='configs/data_assay_ec50.py')
    parser.add_argument('--model_config', default='configs/backbone_0.5.py')
    parser.add_argument('--device', type=int, default=-1, help='CUDA index, or -1 for CPU')
    parser.add_argument('--seed', type=int, default=2022)
    return parser


def prepare_experiment(args):
    print(args)
    seed_everything(args.seed)
    dataset_config = Config.fromfile(args.data_config)
    model_config = Config.fromfile(args.model_config)
    print(dataset_config.pretty_text)
    print(model_config.pretty_text)
    device = torch.device('cpu' if args.device < 0 else f'cuda:{args.device}')
    return dataset_config.data, model_config, device


def build_loaders(data_config, splits, seed):
    datasets = {
        split: build_dataset(data_config[split])
        for split in splits
    }
    return {
        split: build_dataloader(
            dataset, data_config.samples_per_gpu, data_config.workers_per_gpu,
            num_gpus=1, dist=False, round_up=True, seed=seed, shuffle=(split == 'train'),
        )
        for split, dataset in datasets.items()
    }


def build_predictor(cfg, base_backbone, sub_backbone, num_classes):
    return MoodTOX(
        base=base_backbone,
        sub=sub_backbone,
        num_class=num_classes,
        base_dim=cfg.model.main.emb_dim,
        sub_dim=cfg.model.sub.emb_dim,
        dropout=cfg.dropout,
    )


def parse_substructures(encoded_batch):
    return [
        set() if text.strip() == 'set()' else ast.literal_eval(text)
        for text in encoded_batch
    ]


@torch.no_grad()
def eval_one_epoch(model, loader, device, verbose=True):
    model.eval()
    probabilities = []
    labels = []
    batches = tqdm(loader) if verbose else loader
    for batch in batches:
        graphs = batch['input'].to(device)
        substructures = parse_substructures(batch['subs'])
        probabilities.append(model(graphs, substructures).softmax(dim=-1).cpu())
        labels.append(batch['gt_label'].cpu())
    return evaluate(torch.cat(probabilities), torch.cat(labels), metric=['auc', 'accuracy'])
