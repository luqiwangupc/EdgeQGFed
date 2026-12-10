"""Generate bounded E3 fixed-source label-corruption configs; no training."""

import argparse
import hashlib
from pathlib import Path
import sys

from omegaconf import OmegaConf

# Also works when invoked as `python tools/prepare_e3_configs.py` on the server.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.prepare_e4_configs import build_variant as build_e4, validate_base
from utils.e3_stress import validate_stress_config


METHODS = {
    'sample_average': ('sample_average', 'direct'),
    'mp_sample_quality': ('mp_graph', 'sample_quality'),
    'full_sample_quality': ('mpq_graph', 'sample_quality'),
    'quality_average': ('quality_average', 'direct'),
}


def build_variant(base, method, rate, seed, run_root, source='Edge0', mask_seed=0,
                  probe_samples=512, base_sha256=None):
    validate_base(base)
    selector = str(base.topology.client_sample_mode)
    if selector not in {'resource_aware', 'random_budget'}:
        raise ValueError('Use an E4 all-loss RS or random_budget YAML as the common E3 base')
    if not bool(OmegaConf.select(base, 'network.budget.strict', default=False)):
        raise ValueError('E3 base must already use the strict E4 message/selection protocol')
    if OmegaConf.select(base, 'train.losses') is None or not all(bool(base.train.losses[k]) for k in ('supervised', 'consistency', 'pseudo')):
        raise ValueError('E3 base must retain all three edge losses')
    cfg = build_e4(base, 'full', 'rs' if selector == 'resource_aware' else 'random',
                   seed, run_root, base_sha256)
    mode, teacher = METHODS[method]
    cfg.models.graph.mode = mode
    cfg.models.graph.use = mode.endswith('_graph')
    cfg.models.graph.teacher_weight_mode = teacher
    tag = f'p{int(round(rate*100)):02d}'
    cfg.stress = dict(enabled=True, source_edge=source, label_corruption_rate=float(rate),
                      mask_seed=int(mask_seed), probe_samples=int(probe_samples),
                      probe_every_steps=int(base.train.evaluate_step))
    cfg.experiment.family = 'e3'
    cfg.experiment.variant = f'{method}_{tag}'
    cfg.experiment.name = f'e3_{method}_{tag}_s{seed}'
    cfg.experiment.comparison_scope = 'fixed source label stress; one-step validation no-mix probe; not end-to-end local-only'
    validate_stress_config(cfg)
    return cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', required=True, help='Existing E4 all_loss_average/full RS YAML, same task protocol.')
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--run-root', default='runs/e3')
    parser.add_argument('--seeds', type=int, nargs='+', default=[0])
    parser.add_argument('--corruption-percent', type=int, nargs='+', default=[0, 20])
    parser.add_argument('--source-edge', default='Edge0')
    parser.add_argument('--mask-seed', type=int, default=0)
    parser.add_argument('--probe-samples', type=int, default=512)
    args = parser.parse_args()
    path = Path(args.base)
    if not path.is_file():
        parser.error(f'Base YAML not found: {path}. Generate E4 configs first; do not invent a new base.')
    try:
        percentages = list(dict.fromkeys(args.corruption_percent))
        if any(not 0 <= percent <= 100 for percent in percentages):
            raise ValueError('corruption-percent must be an integer in [0, 100]')
        base = OmegaConf.load(path)
        signature = hashlib.sha256(path.read_bytes()).hexdigest()
        directory = Path(args.output_dir)
        tasks = [(directory/f'{method}_p{percent:02d}_s{seed}.yaml',
                  build_variant(base, method, percent/100, seed, args.run_root,
                                args.source_edge, args.mask_seed, args.probe_samples, signature))
                 for seed in dict.fromkeys(args.seeds) for percent in percentages for method in METHODS]
        if any(output.exists() for output, _ in tasks):
            raise ValueError('Output YAML already exists; choose a new directory to preserve previous tasks')
    except (ValueError, TypeError) as error:
        parser.error(str(error))
    directory.mkdir(parents=True, exist_ok=True)
    for output, cfg in tasks:
        OmegaConf.save(cfg, output, resolve=True)
    print(f'Generated {len(tasks)} E3 configs. No training started. Clean p00 reuse requires protocol verification.')


if __name__ == '__main__':
    main()
