"""Generate E4 matched loss x strict feasible selector configs. Never starts training."""

import argparse
import hashlib
import math
from pathlib import Path

from omegaconf import OmegaConf


METHODS = {
    'hfedavg': (False, False, 'sample_average', 'direct'),
    'hfedavg_pl': (False, True, 'sample_average', 'direct'),
    'all_loss_average': (True, True, 'sample_average', 'direct'),
    'full': (True, True, 'mpq_graph', 'sample_quality'),
}
SELECTORS = {'random': 'random_budget', 'rs': 'resource_aware'}


def validate_base(base):
    if str(base.datasets.name).lower() not in {'cifar10', 'harbox'}:
        raise ValueError('E4 primary tasks are cifar10 and harbox')
    if not 0 < float(OmegaConf.select(base, 'datasets.val_ratio', default=0)) < 1:
        raise ValueError('The base must already have an independent validation split (0 < val_ratio < 1)')
    if not base.train.pseudo.use or float(base.train.pseudo.weight) <= 0 or float(base.train.final_weight) <= 0:
        raise ValueError('Use the common all-loss task base, not a supervised-only baseline config')
    if base.models.algorithm not in {'AEMA', 'FedAvg'}:
        raise ValueError('Unsupported teacher update algorithm')
    budget = float(base.network.round_comm_budget_mb)
    if not math.isfinite(budget) or budget <= 0:
        raise ValueError('E4 base budget must be positive and finite (decimal MB)')
    if int(base.network.client_view_count) != 3 or int(base.network.bytes_per_value) != 4:
        raise ValueError('Matched E4 message envelope requires three float32 views')
    if OmegaConf.select(base, 'network.client_feature_dim') is None:
        raise ValueError('Matched E4 requires the actual encoded feature dimension')


def build_variant(base, method, selector, seed, run_root, base_sha256=None, harbox_train_users=None):
    cfg = OmegaConf.create(OmegaConf.to_container(base, resolve=True))
    consistency, pseudo, mode, teacher = METHODS[method]
    variant = f'{method}_{selector}'
    cfg.models.graph.mode = mode
    cfg.models.graph.use = mode == 'mpq_graph'
    cfg.models.graph.teacher_weight_mode = teacher
    cfg.train.losses = {'supervised': True, 'consistency': consistency, 'pseudo': pseudo}
    cfg.train.pseudo.use = pseudo
    cfg.datasets.seed = int(seed)
    cfg.datasets.edge_num_workers = 0
    cfg.datasets.eval_num_workers = 0
    cfg.datasets.client_batch_workers = 4
    cfg.train.cpu_threads = 2
    cfg.train.ckpt_save_name = 'best.pth'
    cfg.topology.client_sample_mode = SELECTORS[selector]
    cfg.network.target_accuracy = 75.0
    cfg.network.budget = OmegaConf.merge(cfg.network.get('budget', {}), {
        'strict': True, 'include_model_sync': True, 'protocol': 'matched_tensor_payload_v1',
    })
    cfg.experiment = OmegaConf.merge(cfg.get('experiment', {}), {
        'family': 'e4', 'name': f'e4_{variant}_s{seed}', 'variant': variant,
        'e1_logging': True, 'paired_inputs': True, 'output_dir': str(run_root),
        'base_sha256': base_sha256,
        'comparison_scope': 'matched losses/selectors with common tensor message envelope; not native baseline efficiency',
    })
    if str(cfg.datasets.name).lower() == 'harbox':
        users = harbox_train_users if harbox_train_users is not None else OmegaConf.select(
            base, 'datasets.harbox_train_users', default=int(base.topology.num_clients))
        if int(users) < int(base.topology.num_clients):
            raise ValueError('HARBox training users must be at least num_clients for user partition')
        cfg.datasets.harbox_train_users = int(users)
    return cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', required=True, help='Common E1 resolved config or confirmed all-loss base.')
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--run-root', default='runs/e4')
    parser.add_argument('--seeds', nargs='+', type=int, default=[0], help='Other seeds are deliberately deferred.')
    parser.add_argument('--harbox-train-users', type=int, default=None)
    args = parser.parse_args()
    path = Path(args.base)
    if not path.is_file():
        parser.error(f'Base config not found: {path}; use the config_resolved.yaml from the completed E1 run.')
    base = OmegaConf.load(path)
    try:
        validate_base(base)
        signature = hashlib.sha256(path.read_bytes()).hexdigest()
        destination = Path(args.output_dir)
        tasks = [(destination/f'{method}_{selector}_s{seed}.yaml',
                  build_variant(base, method, selector, seed, args.run_root, signature, args.harbox_train_users))
                 for seed in dict.fromkeys(args.seeds) for method in METHODS for selector in SELECTORS]
    except (ValueError, TypeError) as error:
        parser.error(str(error))
    if any(path.exists() for path, _ in tasks):
        parser.error('Output YAML already exists; choose a new directory rather than overwriting old tasks')
    destination.mkdir(parents=True, exist_ok=True)
    for output, cfg in tasks:
        OmegaConf.save(cfg, output, resolve=True)
    print(f'Generated {len(tasks)} E4 configs. No training started. Protocol differs from legacy E1.')


if __name__ == '__main__':
    main()
