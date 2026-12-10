"""Generate matched E1 YAMLs only; never import or start training."""

import argparse
from pathlib import Path

from omegaconf import OmegaConf


VARIANTS = {
    'sample_average': ('sample_average', 'direct'),
    'model_sample': ('model_graph', 'sample'),
    'mp_sample': ('mp_graph', 'sample'),
    'full_sample': ('mpq_graph', 'sample'),
    'mp_sample_quality': ('mp_graph', 'sample_quality'),
    'full_sample_quality': ('mpq_graph', 'sample_quality'),
    'quality_average': ('quality_average', 'direct'),
}
CORE_VARIANTS = ('sample_average', 'mp_sample_quality', 'full_sample_quality', 'quality_average')


def build_variant(base, variant, seed, output_dir='runs/e1'):
    config = OmegaConf.create(OmegaConf.to_container(base, resolve=True))
    mode, teacher = VARIANTS[variant]
    config.models.graph.mode = mode
    config.models.graph.use = mode.endswith('_graph')
    config.models.graph.teacher_weight_mode = teacher
    config.datasets.seed = int(seed)
    # Pair augmentation in the parent process, independently of worker scheduling.
    config.datasets.edge_num_workers = 0
    config.experiment = OmegaConf.merge(config.get('experiment', {}), {
        'name': f'e1_{variant}_s{seed}', 'variant': variant, 'e1_logging': True,
        'output_dir': str(output_dir), 'paired_inputs': True,
    })
    # Remove any old same-name destination: training sets a fresh per-invocation directory.
    config.train.ckpt_save_name = 'best.pth'
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', required=True, help='One common task YAML for all variants.')
    parser.add_argument('--output-dir', required=True, help='New config directory; existing YAMLs are refused.')
    parser.add_argument('--run-root', default='runs/e1')
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    parser.add_argument('--all-variants', action='store_true', help='Generate all 7 Table XI rows (default: core 4).')
    args = parser.parse_args()
    base = OmegaConf.load(args.base)
    if float(OmegaConf.select(base, 'datasets.val_ratio', default=0.0)) <= 0:
        parser.error('E1 requires datasets.val_ratio > 0; do not select models on the official test set.')
    if not base.train.pseudo.use or float(base.train.pseudo.weight) <= 0 or float(base.train.final_weight) <= 0:
        parser.error('The E1 base must retain supervised/consistency/PL losses.')
    if base.models.algorithm not in {'AEMA', 'FedAvg'}:
        parser.error('Unsupported teacher update algorithm.')
    variants = tuple(VARIANTS) if args.all_variants else CORE_VARIANTS
    destination = Path(args.output_dir)
    tasks = [(destination / f'{variant}_s{seed}.yaml',
              build_variant(base, variant, seed, args.run_root))
             for seed in dict.fromkeys(args.seeds) for variant in variants]
    if any(path.exists() for path, _ in tasks):
        parser.error('An output YAML already exists; choose a new output directory.')
    destination.mkdir(parents=True, exist_ok=True)
    for path, config in tasks:
        OmegaConf.save(config, path, resolve=True)
    print(f'Generated {len(tasks)} configs from {args.base}; no training started.')
    print('Inherited base settings are not automatically the manuscript defaults. See E1_Implementation.md.')


if __name__ == '__main__':
    main()
