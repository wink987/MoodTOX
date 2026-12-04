from copy import deepcopy
import json
from pathlib import Path
from time import time

import numpy as np
import torch
from drugood.models import build_backbone
from torch.nn.functional import cross_entropy
from torch.optim import AdamW
from tqdm import tqdm

from experiment import (
    build_loaders,
    build_predictor,
    eval_one_epoch,
    experiment_parser,
    parse_substructures,
    prepare_experiment,
)
from models import ConditionalGnn, DeviationLoss, DomainClassifier, KLDist, MeanLoss, discrete_gaussian


def init_args():
    parser = experiment_parser('Train MoodTOX on DrugOOD.')
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--num_domain', type=int, default=20)
    parser.add_argument('--epoch_main', type=int, default=500)
    parser.add_argument('--epoch_ast', type=int, default=20)
    parser.add_argument('--lambda_loss', type=float, default=1)
    parser.add_argument('--dist', choices=('uniform', 'gaussian'), default='uniform')
    return parser.parse_args()


def make_log(args):
    directory = Path('log') / Path(args.data_config).stem / Path(args.model_config).stem
    directory.mkdir(parents=True, exist_ok=True)
    components = (
        f'lr_{args.lr}', f'domain_{args.num_domain}', f'seed_{args.seed}',
        f'ast_{args.epoch_ast}', f'main_{args.epoch_main}',
        f'lambda_{args.lambda_loss}', f'dist_{args.dist}', str(time()),
    )
    return str(directory), '-'.join(components) + '.json'


def write_log(path, report):
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(report, indent=4), encoding='utf-8')
    temporary.replace(path)


def build_models_from_cfg(cfg, device, num_domain, num_class):
    backbones = {
        role: build_backbone(cfg.model[role])
        for role in ('main', 'sub', 'conditional', 'domain')
    }
    predictor = build_predictor(cfg, backbones['main'], backbones['sub'], num_class).to(device)
    conditional_dim = cfg.model.conditional.emb_dim
    conditional = ConditionalGnn(
        emb_dim=conditional_dim, backend_dim=conditional_dim, backend=backbones['conditional'],
        num_domain=num_domain, num_class=num_class,
    ).to(device)
    domain = DomainClassifier(
        backend_dim=cfg.model.domain.emb_dim, backend=backbones['domain'],
        num_domain=num_domain, num_task=1,
    ).to(device)
    return predictor, conditional, domain


def get_prior(num_domain, dtype='uniform'):
    assert dtype in ('uniform', 'gaussian'), 'Invalid distribution type'
    if dtype == 'gaussian':
        return discrete_gaussian(num_domain)
    return torch.ones(num_domain) / num_domain


def move_training_batch(batch, device):
    return dict(batch, input=batch['input'].to(device), gt_label=batch['gt_label'].to(device))


def conditional_losses(conditional, graphs, labels):
    losses = []
    for index in range(conditional.class_emb.size(0)):
        domain_ids = torch.full_like(labels, index)
        predictions = conditional(graphs, domain_ids)
        losses.append(cross_entropy(predictions, labels, reduction='none'))
    return losses


def fit_environments(conditional, classifier, loader, optimizers, prior, epochs, device):
    history = []
    best_epoch, best_objective = None, None
    best_weights = {}

    for epoch in range(epochs):
        print(f'[INFO] Training environment models, epoch {epoch}')
        conditional.train()
        classifier.train()
        expected_values, objectives = [], []
        for batch in tqdm(loader):
            batch = move_training_batch(batch, device)
            labels = batch['gt_label'].long()
            posterior = classifier(batch).softmax(dim=-1)
            risks = torch.stack(conditional_losses(conditional, batch['input'], labels), dim=1)
            expected_loss = (posterior * risks).sum(dim=-1).mean()
            objective = expected_loss + KLDist(posterior, prior)

            objective.backward()
            for optimizer in optimizers:
                optimizer.step()
            for optimizer in reversed(optimizers):
                optimizer.zero_grad()

            expected_values.append(expected_loss.item())
            objectives.append(objective.item())

        expected_mean, mean_objective = np.mean(expected_values), np.mean(objectives)
        print(f'[INFO] Eq: {expected_mean}, ELBO: {mean_objective}')
        history.append((expected_mean, mean_objective))
        if best_epoch is None or mean_objective < best_objective:
            best_epoch, best_objective = epoch, mean_objective
            best_weights = {
                'con': deepcopy(conditional.state_dict()),
                'dom': deepcopy(classifier.state_dict()),
            }

    print(f'[INFO] Using environment models from epoch {best_epoch}')
    conditional.load_state_dict(best_weights['con'])
    classifier.load_state_dict(best_weights['dom'])
    conditional.eval()
    classifier.eval()
    return history, best_epoch, best_weights


def train_predictor_epoch(model, conditional, classifier, loader, optimizer,
                          mean_loss, deviation_loss, prior, loss_weight, device):
    model.train()
    for batch in tqdm(loader):
        substructures = parse_substructures(batch['subs'])
        batch = move_training_batch(batch, device)
        graphs = batch['input']
        labels = batch['gt_label'].long()

        with torch.no_grad():
            domain_risks = torch.stack(conditional_losses(conditional, graphs, labels), dim=0)
            expected_risk = prior @ domain_risks
            groups = classifier(batch).argmax(dim=-1)

        predictions = model(graphs, substructures)
        group_loss = mean_loss(predictions, labels, groups)
        sample_loss = cross_entropy(predictions, labels, reduction='none')
        assert sample_loss.shape == expected_risk.shape, 'Expected a conditional risk for each sample'
        objective = loss_weight * group_loss + deviation_loss(sample_loss, expected_risk)
        objective.backward()
        optimizer.step()
        optimizer.zero_grad()


def fit_predictor(model, conditional, classifier, loaders, optimizer,
                  prior, args, device, report, log_path, environment_weights):
    mean_loss = MeanLoss(torch.nn.CrossEntropyLoss())
    deviation_loss = DeviationLoss(activation='abs', reduction='mean')
    checkpoint_path = log_path.with_name(f'model-{time()}.pth')
    temporary_checkpoint = checkpoint_path.with_suffix('.pth.tmp')
    best_epoch = None
    validation_auc = []
    report['valid'] = {'auc': validation_auc}

    for epoch in range(args.epoch_main):
        print(f'[INFO] Training MoodTOX, epoch {epoch}')
        train_predictor_epoch(
            model, conditional, classifier, loaders['train'], optimizer,
            mean_loss, deviation_loss, prior, args.lambda_loss, device,
        )

        current_auc = eval_one_epoch(model, loaders['ood_val'], device)['auc']
        validation_auc.append(current_auc)
        print(f'[INFO] valid AUC: {current_auc}')
        if best_epoch is None or current_auc > validation_auc[best_epoch]:
            torch.save({'main': model.state_dict(), **environment_weights}, temporary_checkpoint)
            temporary_checkpoint.replace(checkpoint_path)
            best_epoch = epoch
        write_log(log_path, report)

    return checkpoint_path, best_epoch


def main():
    args = init_args()
    data_config, model_config, device = prepare_experiment(args)
    directory, log_name = make_log(args)
    log_path = Path(directory) / log_name
    loaders = build_loaders(data_config, ('train', 'ood_val'), args.seed)
    model, conditional, classifier = build_models_from_cfg(
        model_config, device, args.num_domain, data_config.num_class,
    )

    optimizer = AdamW(model.parameters(), lr=args.lr)
    domain_optimizer = AdamW(classifier.parameters(), lr=args.lr)
    conditional_optimizer = AdamW(conditional.parameters(), lr=args.lr)
    prior = get_prior(args.num_domain, args.dist).to(device)

    history, best_epoch, environment_weights = fit_environments(
        conditional, classifier, loaders['train'], (conditional_optimizer, domain_optimizer),
        prior, args.epoch_ast, device,
    )
    report = {'config': vars(args), 'loss': history}
    write_log(log_path, dict(report, best_ep=best_epoch))
    report['ast_best'] = best_epoch
    checkpoint_path, selected_epoch = fit_predictor(
        model, conditional, classifier, loaders, optimizer, prior, args,
        device, report, log_path, environment_weights,
    )

    report['best'] = {}
    if selected_epoch is not None:
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['main'])
        test_loader = build_loaders(data_config, ('ood_test',), args.seed)['ood_test']
        test_auc = eval_one_epoch(model, test_loader, device)['auc']
        selected_auc = report['valid']['auc'][selected_epoch]
        report['test'] = {'epoch': selected_epoch, 'auc': test_auc}
        report['best']['auc'] = [selected_epoch, selected_auc, test_auc]
        print(f'[INFO] test AUC (epoch {selected_epoch}): {test_auc}')
    print('[INFO] best results:', report['best'])
    write_log(log_path, report)


if __name__ == '__main__':
    main()
