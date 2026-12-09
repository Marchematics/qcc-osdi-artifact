"""Compare stored aggregate points; no model execution or statistical estimation."""

PROFILES = [
    ('full', 'Full'),
    ('snapkv_n', 'SnapKV'),
    ('laqpp_n', 'LAQ++ (prob.)'),
    ('laqpp_orig', 'LAQ++ (logit)'),
    ('dge', 'Delayed eviction'),
    ('deferkv', 'DeferKV-style'),
    ('bpkv', 'Residual-KL'),
    ('qcc_v21_base', 'QCC: adaptive carry'),
    ('path1_carry_full_kv', 'QCC: uniform carry'),
    ('path2_compact_verify', 'QCC: verify'),
    ('path3_verified_replay', 'QCC: verify + search'),
    ('qcc_v21_replay', 'QCC: carry + search'),
]


def profile(arm):
    return arm if arm == 'full' else arm.rsplit('_', 1)[0]


def dominates(a, b):
    """Pointwise mean dominance: more quality, less memory and execution time."""
    av = (-a['mean_score'], a['mean_prompt_kv_mib'], a['mean_total_s'])
    bv = (-b['mean_score'], b['mean_prompt_kv_mib'], b['mean_total_s'])
    return all(x <= y for x, y in zip(av, bv)) and any(x < y for x, y in zip(av, bv))


def task_mean(arm):
    """Original target: equal weight for each task's stored mean."""
    scores = arm['per_task_mean']
    if not scores:
        raise ValueError('Missing task means')
    return sum(scores.values()) / len(scores)


def compare_suite(suite):
    arms = suite['arm_summary']
    target = .99 * task_mean(arms['full'])
    minimum = {}
    for stem, _ in PROFILES:
        eligible = [(k, v) for k, v in arms.items()
                    if profile(k) == stem and task_mean(v) >= target]
        minimum[stem] = min(eligible, key=lambda item: (
            item[1]['mean_prompt_kv_mib'], item[1]['mean_total_s'], -task_mean(item[1])
        ))[0] if eligible else None
    dominators = {k: [other for other, b in arms.items()
                      if other != k and dominates(b, a)] for k, a in arms.items()}
    return {'mean_quality_target': target,
            'budget_quality_metric': 'task macro mean',
            'pareto_quality_metric': 'stored per-question mean',
            'minimum_measured_budget_arm': minimum,
            'dominators': dominators,
            'mean_pareto_arms': [k for k, ds in dominators.items() if not ds],
            'point_count': len(arms),
            'interpretation': 'Stored means only; no claim of statistical dominance.'}


if __name__ == '__main__':
    import argparse
    import json
    from pathlib import Path
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('measurements',type=Path)
    args=parser.parse_args()
    data=json.loads(args.measurements.read_text())
    print(json.dumps({tag:compare_suite(suite) for tag,suite in data['quality'].items()},indent=2))
