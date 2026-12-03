"""Shared scene/target cases from language-guidance 7726f45; no simulator imports."""
import json
from pathlib import Path


def build_cases(split, scene_config):
    train_tasks = {p.split('/')[0] for p in split['train']}
    demos = {}
    for item in split['test']:
        task, demo = item.split('/')
        demos.setdefault(task, []).append(demo)
    cases = []
    for scene, objects in scene_config['SCENE_OBJECTS'].items():
        task = scene_config['SCENE_ID_TO_NAME'][scene]
        selected = sorted(set(demos.get(task, [])), key=lambda d: int(d.split('_')[1]))
        if len(selected) != 5 or len(objects) != 6:
            raise ValueError('Protocol requires five distinct test demos and six targets per scene')
        for demo in selected:
            for target in objects:
                target_task = scene_config['OBJECT_TASK_NAMES'][target]
                scene_seen, target_seen = task in train_tasks, target_task in train_tasks
                condition = ('id' if target_seen else 'object_ood') if scene_seen else (
                    'scene_ood' if target_seen else 'combined_ood')
                cases.append(dict(id=f'{int(scene):02d}/{demo}/{target.replace(" ", "_")}',
                                  scene_id=int(scene), task_name=task, initial_demo=demo,
                                  target_object=target, target_task=target_task,
                                  condition=condition, demonstrated_pair=scene_seen and task == target_task))
    if len(cases) != 300 or len({c['id'] for c in cases}) != 300:
        raise ValueError('Expected exactly 300 distinct rollout cases')
    return cases


def check_target_success(env, target_object):
    """Use the same native target-specific In predicate as evaluate_rollouts_lc."""
    domain = env.env
    goal = domain.parsed_problem['goal_state']
    if len(goal) != 1 or len(goal[0]) != 3 or goal[0][0].lower() != 'in':
        raise ValueError(f'Expected one native In goal, got {goal}')
    instance = target_object.replace(' ', '_') + '_1'
    predicate, _, basket = goal[0]
    for name in (instance, basket):
        if name not in domain.object_states_dict:
            raise ValueError(f'Goal object/region absent: {name}')
    try:
        domain.parsed_problem['goal_state'] = [(predicate, instance, basket)]
        return bool(domain._check_success())
    finally:
        domain.parsed_problem['goal_state'] = goal


def summarize(records, cases):
    def stats(rows, expected):
        wins = sum(r['success'] for r in rows)
        return dict(completed=len(rows), expected=expected, successes=wins,
                    success_rate=wins / len(rows) if rows else None,
                    complete=len(rows) == expected)
    groups = {}
    for condition in ('id', 'scene_ood', 'object_ood', 'combined_ood'):
        groups[condition] = stats([r for r in records if r['condition'] == condition],
                                 sum(c['condition'] == condition for c in cases))
    pairs = {}
    for case in cases:
        key = f"scene_{case['scene_id']:02d}/{case['target_object']}"
        if key not in pairs:
            pairs[key] = stats([r for r in records if r['scene_id'] == case['scene_id']
                                and r['target_object'] == case['target_object']], 5)
    # Familiar scene + familiar target can still be a novel combination.
    id_subsets = {}
    for name, demonstrated in [('demonstrated_pair', True), ('novel_pair', False)]:
        id_subsets[name] = stats([r for r in records if r['condition'] == 'id'
                                 and r['demonstrated_pair'] == demonstrated],
                                sum(c['condition'] == 'id' and c['demonstrated_pair'] == demonstrated for c in cases))
    return dict(overall=stats(records, len(cases)), groups=groups, id_subsets=id_subsets,
                scene_object_results=pairs,
                note='Partial rates cover completed episodes only; compare final matched cases across models.')


def write_json(path, data):
    """Publish a complete record; unfinished temporary files are ignored on resume."""
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.partial')
    temporary.write_text(json.dumps(data, indent=2) + '\n')
    temporary.replace(path)
    if json.loads(path.read_text()) != data:
        raise IOError(f'Failed to verify saved record: {path}')


def load_records(directory, cases):
    records = []
    for case in cases:
        path = Path(directory) / (case['id'] + '.json')
        if path.exists():
            row = json.loads(path.read_text())
            if any(row.get(k) != v for k, v in case.items()) or type(row.get('success')) is not bool:
                raise ValueError(f'Invalid saved rollout: {path}')
            records.append(row)
    return records
