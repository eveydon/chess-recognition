"""Train the policy CNN and report legal top-1, top-3 and top-5 accuracy."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from policy_network.policy_model import PolicyNetwork, MOVES, mask_illegal


def load_data(path, batch_size, shuffle=False):
    with np.load(path) as data:
        dataset = TensorDataset(*(torch.from_numpy(data[key]) for key in ('boards', 'targets', 'legal')))
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def run_epoch(model, loader, device, optimizer=None):
    model.train(optimizer is not None)
    loss_fn = nn.CrossEntropyLoss()
    count = total_loss = 0
    correct = {1: 0, 3: 0, 5: 0}
    with torch.set_grad_enabled(optimizer is not None):
        for boards, targets, legal in loader:
            boards, targets, legal = boards.to(device), targets.to(device), legal.to(device)
            logits = mask_illegal(model(boards), legal)
            loss = loss_fn(logits, targets)
            if optimizer is not None:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            count += len(targets)
            total_loss += loss.item() * len(targets)
            predictions = logits.topk(5, dim=1).indices
            for k in correct:
                correct[k] += (predictions[:, :k] == targets[:, None]).any(dim=1).sum().item()
    return {'loss': total_loss / count, **{f'top{k}': correct[k] / count for k in correct}}


def train(args):
    torch.manual_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')
    if json.loads((args.dataset / 'metadata.json').read_text())['moves'] != MOVES:
        raise ValueError('Dataset move vocabulary differs from model.')
    train_loader = load_data(args.dataset / 'train.npz', args.batch_size, True)
    val_loader = load_data(args.dataset / 'val.npz', args.batch_size)
    test_loader = load_data(args.dataset / 'test.npz', args.batch_size)
    model = PolicyNetwork().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    args.model.parent.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=True)
    best = -1
    with (args.output / 'training_log.csv').open('w', newline='') as f:
        writer = None
        for epoch in range(1, args.epochs + 1):
            train_stats = run_epoch(model, train_loader, device, optimizer)
            val_stats = run_epoch(model, val_loader, device)
            row = {'epoch': epoch, **{f'train_{k}': v for k, v in train_stats.items()},
                   **{f'val_{k}': v for k, v in val_stats.items()}}
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            print(f'Epoch {epoch}: {row}')
            if val_stats['top1'] > best:
                best = val_stats['top1']
                torch.save({'model_state': model.state_dict(), 'moves': MOVES}, args.model)
    checkpoint = torch.load(args.model, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint['model_state'])
    test_stats = run_epoch(model, test_loader, device)
    (args.output / 'test_metrics.json').write_text(json.dumps(test_stats, indent=2))
    print('Test:', test_stats)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=Path, default=Path('dataset/policy'))
    parser.add_argument('--model', type=Path, default=Path('policy_network/models/policy_network.pt'))
    parser.add_argument('--output', type=Path, default=Path('output/policy'))
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.lr) <= 0:
        parser.error('epochs, batch-size and lr must be positive')
    train(args)
