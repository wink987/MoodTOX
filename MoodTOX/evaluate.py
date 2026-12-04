import torch
from drugood.models import build_backbone

from experiment import (
    build_loaders,
    build_predictor,
    eval_one_epoch,
    experiment_parser,
    prepare_experiment,
)


def init_args():
    parser = experiment_parser('Evaluate a trained MoodTOX model on DrugOOD.')
    parser.add_argument('--model_path', required=True, help='MoodTOX checkpoint to evaluate')
    return parser.parse_args()


def build_models_from_cfg(cfg, device, num_class):
    base_backbone = build_backbone(cfg.model.main)
    sub_backbone = build_backbone(cfg.model.sub)
    return build_predictor(cfg, base_backbone, sub_backbone, num_class).to(device)


def main():
    args = init_args()
    data_config, model_config, device = prepare_experiment(args)
    loaders = build_loaders(data_config, ('ood_val', 'ood_test'), args.seed)

    model = build_models_from_cfg(model_config, device, data_config.num_class)
    checkpoint = torch.load(args.model_path, map_location=device)
    model.load_state_dict(checkpoint['main'])

    for split, label in (('ood_val', 'valid set'), ('ood_test', 'test set')):
        scores = eval_one_epoch(model, loaders[split], device)
        print(f'{label}:', scores)


if __name__ == '__main__':
    main()
