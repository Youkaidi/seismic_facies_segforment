"""Train the four reconstruction variants on the F3 or Parihaka arrays."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ablation.model import UNet
from ablation.revision_losses import AdaptiveVerticalAffinity, vertical_transition_loss
from ablation.run_ablation import F3SectionDataset, MetricAccumulator, make_loader, resolve_device, set_random_seed, transition_counts, write_csv
from evaluation.revision_sequence import SequenceScores
from experiments.train_parihaka_mcnet import build_datasets, read_metadata


VARIANTS = {'baseline': (False, False), 'vtpm': (True, False),
            'avaf': (False, True), 'full': (True, True)}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True, choices=['f3', 'parihaka'])
    parser.add_argument('--data-root', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--variants', nargs='+', choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument('--device', default='auto')
    parser.add_argument('--epochs', type=int, default=60)
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--base-channels', type=int, default=32)
    parser.add_argument('--train-height', type=int, default=256)
    parser.add_argument('--train-width', type=int, default=192)
    parser.add_argument('--learning-rate', type=float, default=1e-4)
    parser.add_argument('--scale-lr', type=float, default=1e-3)
    parser.add_argument('--lambda-vtpm', type=float, default=0.1)
    parser.add_argument('--lambda-avaf', type=float, default=0.01)
    parser.add_argument('--margin', type=float, default=3.0)
    parser.add_argument('--epsilon', type=float, default=1e-6)
    parser.add_argument('--f3-buffer', type=int, default=10)
    parser.add_argument('--tvs-min-count', type=int, default=1)
    parser.add_argument('--smoke', action='store_true', help='Limit each split to two sections for a pipeline check.')
    args = parser.parse_args()
    if min(args.train_height, args.train_width) < 32 or args.epochs < 1 or args.batch_size < 1:
        parser.error('Use dimensions >= 32 and positive epochs and batch size.')
    if not 0 < args.epsilon < 0.5 or min(args.learning_rate, args.scale_lr, args.lambda_vtpm, args.lambda_avaf) <= 0:
        parser.error('Use positive learning rates and loss weights, and 0 < epsilon < 0.5.')
    if min(args.f3_buffer, args.margin) < 0 or args.tvs_min_count < 1:
        parser.error('Buffer and margin must be nonnegative.')
    return args


def get_datasets(args):
    if args.dataset == 'parihaka':
        metadata = read_metadata(args.data_root)
        expected = {'train': [2, 534], 'validation': [545, 622], 'test': [633, 782]}
        for name, bounds in expected.items():
            actual = metadata['splits'][name].get('crossline_range')
            actual_count = np.load(args.data_root / f'{name}_labels.npy', mmap_mode='r').shape[1]
            if actual != bounds or actual_count != bounds[1] - bounds[0] + 1:
                raise ValueError(f'Expected original Parihaka {name} crosslines {bounds}.')
        if (args.data_root / 'replacement_manifest.json').exists():
            raise ValueError('Use the original, unreplaced Parihaka splits.')
        args.preload_data = False
        args.max_train_sections = args.max_validation_sections = args.max_test_sections = 2 if args.smoke else None
        datasets = build_datasets(args, metadata)
        return datasets, {name: bounds[0] for name, bounds in expected.items()}

    size = (args.train_height, args.train_width)
    def load(prefix, orientation='inline', indices=None):
        return F3SectionDataset(args.data_root / f'{prefix}_seismic.npy',
                                args.data_root / f'{prefix}_labels.npy', orientation, indices, size)

    n = len(load('train'))
    start = n - max(1, round(n * 0.1))
    if start <= args.f3_buffer:
        raise ValueError('F3 training volume is too small for the chosen buffer.')
    return {'train': load('train', indices=range(start - args.f3_buffer)),
            'validation': load('train', indices=range(start, n)),
            'test1': load('test1'), 'test2': load('test2', 'crossline')}, {
                'train': 200, 'validation': 200, 'test1': 0, 'test2': 701}


@torch.no_grad()
def evaluate(model, dataset, device, output=None, sequence=None, native=True):
    model.eval()
    accumulator = MetricAccumulator(6)
    height, width = dataset.output_size
    for x, resized_labels, section_id in make_loader(dataset, 1, False, 0, 0, device):
        index = int(section_id.item())
        raw = dataset.labels[index].T if dataset.orientation == 'inline' else dataset.labels[:, index, :].T
        if not native:
            raw = resized_labels[0].numpy()
        logits = model(x.to(device))
        if raw.shape != (height, width):
            logits = F.interpolate(logits, size=raw.shape, mode='bilinear', align_corners=False)
        prediction = logits[0].argmax(dim=0).cpu().numpy()
        accumulator.update(prediction, raw.astype(np.int64))
        if sequence is not None:
            sequence.update(prediction, raw)
        if output is not None:
            np.save(output / f'{index:04d}.npy', prediction.astype(np.uint8))
    return accumulator


def train(args, variant, datasets, device, output, allowed):
    use_vtpm, use_avaf = VARIANTS[variant]
    set_random_seed(args.seed)
    model = UNet(base_channels=args.base_channels).to(device)
    affinity = AdaptiveVerticalAffinity(6, margin=args.margin, epsilon=args.epsilon).to(device) if use_avaf else None
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    scale_optimizer = torch.optim.Adam(affinity.parameters(), lr=args.scale_lr) if affinity is not None else None
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.2, patience=3)
    loader = make_loader(datasets['train'], args.batch_size, True, args.num_workers, args.seed, device)
    best_iou, history = -1.0, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        totals = np.zeros(4)
        for x, y, _ in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            ce = F.cross_entropy(logits, y)
            probabilities = logits.softmax(dim=1)
            vtpm = vertical_transition_loss(probabilities, y, args.epsilon) if use_vtpm else ce.new_zeros(())
            avaf = ce.new_zeros(())
            if affinity is not None:
                penalties = affinity.penalties(probabilities, y)
                avaf = affinity.weighted_loss(penalties, detach_weights=True)
            loss = ce + args.lambda_vtpm * vtpm + args.lambda_avaf * avaf
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if affinity is not None:
                scale_optimizer.zero_grad(set_to_none=True)
                (-args.lambda_avaf * affinity.weighted_loss(penalties.detach())).backward()
                scale_optimizer.step()
            totals += np.array([loss.item(), ce.item(), vtpm.item(), avaf.item()]) * len(x)
        total, ce, vtpm, avaf = totals / len(datasets['train'])
        miou = evaluate(model, datasets['validation'], device, native=not args.smoke).metrics()['mean_iou']
        history.append(dict(epoch=epoch, loss=total, ce=ce, vtpm=vtpm, avaf=avaf, validation_miou=miou))
        write_csv(str(output / 'history.csv'), history)
        scheduler.step(total)
        if miou > best_iou:
            best_iou = miou
            checkpoint = {'epoch': epoch, 'model': model.state_dict(), 'variant': variant}
            if affinity is not None:
                checkpoint['affinity'] = affinity.state_dict()
            torch.save(checkpoint, output / 'best.pt')
        print(f'{variant} epoch={epoch} loss={total:.6f} validation_mIoU={miou:.6f}', flush=True)

    checkpoint = torch.load(output / 'best.pt', map_location=device, weights_only=True)
    model.load_state_dict(checkpoint['model'])
    overall = MetricAccumulator(6)
    overall_sequence = SequenceScores(allowed)
    rows = []
    for name in ('test1', 'test2') if args.dataset == 'f3' else ('test',):
        predictions = output / name
        predictions.mkdir()
        sequence = SequenceScores(allowed)
        result = evaluate(model, datasets[name], device, predictions, sequence, native=not args.smoke)
        overall.merge(result)
        overall_sequence.merge(sequence)
        rows.append(dict(variant=variant, split=name, **result.metrics(), **sequence.metrics()))
    if args.dataset == 'f3':
        rows.append(dict(variant=variant, split='overall', **overall.metrics(), **overall_sequence.metrics()))
    write_csv(str(output / 'metrics.csv'), rows)


def main():
    args = parse_args()
    datasets, origins = get_datasets(args)
    if args.smoke:
        for dataset in datasets.values():
            dataset.indices = dataset.indices[:2]
    device = resolve_device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    training = datasets['train']
    counts = np.zeros((6, 6), dtype=np.int64)
    for index in training.indices:
        labels = training.labels[index].T if training.orientation == 'inline' else training.labels[:, index, :].T
        counts += transition_counts(labels.astype(np.int64), 6)
    allowed = (counts >= args.tvs_min_count) & ~np.eye(6, dtype=bool)
    transition_set = {tuple(pair) for pair in np.argwhere(allowed).tolist()}
    config = dict(vars(args), device_resolved=str(device), torch_version=str(torch.__version__),
                  tvs_allowed=sorted(transition_set), tvs_training_counts=counts.tolist(),
                  splits={name: {'orientation': ds.orientation, 'index_origin': origins[name], 'indices': ds.indices}
                          for name, ds in datasets.items()},
                  objectives={name: dict(use_vtpm=VARIANTS[name][0], use_avaf=VARIANTS[name][1])
                              for name in args.variants})
    (args.output_dir / 'configuration.json').write_text(json.dumps(config, default=str, indent=2), encoding='utf-8')
    for variant in dict.fromkeys(args.variants):
        output = args.output_dir / variant
        output.mkdir()
        train(args, variant, datasets, device, output, transition_set)


if __name__ == '__main__':
    main()
