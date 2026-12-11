import json
import time
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from scripts.libero.ood_rollout_protocol import build_cases, check_target_success, summarize, write_json, load_records
from scripts.libero.evaluate_sam_ood import rollout

ROOT = Path(__file__).resolve().parents[1]


def cases():
    split = json.loads((ROOT/'configs/ood_experiments/experiment_5.json').read_text())
    config = json.loads((ROOT/'configs/ood_experiments/scene_targets.json').read_text())
    return build_cases(split, config)


def test_all_300_cases_use_same_five_demos_for_each_scene_target():
    rows = cases()
    assert len({r['id'] for r in rows}) == 300
    assert len({(r['scene_id'], r['target_object']) for r in rows}) == 60
    for scene in range(1, 11):
        scene_rows = [r for r in rows if r['scene_id'] == scene]
        assert len(scene_rows) == 30
        demo_sets = {tuple(sorted(r['initial_demo'] for r in scene_rows if r['target_object'] == target))
                     for target in {r['target_object'] for r in scene_rows}}
        assert len(demo_sets) == 1 and len(next(iter(demo_sets))) == 5
    assert all(r['condition'] == 'combined_ood' for r in rows
               if r['scene_id'] == 9 and r['target_object'] in ['salad dressing', 'tomato sauce'])
    assert all(r['condition'] == 'object_ood' for r in rows
               if r['scene_id'] == 1 and r['target_object'] == 'salad dressing')
    assert all(r['condition'] == 'scene_ood' for r in rows
               if r['scene_id'] == 9 and r['target_object'] == 'milk')


def test_saved_episode_resume_and_partial_metrics(tmp_path):
    rows = cases()
    assert summarize([], rows)['overall']['success_rate'] is None
    first = dict(rows[0], success=True, steps=12)
    write_json(tmp_path / (first['id']+'.json'), first)
    unfinished = tmp_path / (rows[1]['id']+'.json.partial')
    unfinished.write_text('{')
    saved = load_records(tmp_path, rows)
    assert saved == [first]
    report = summarize(saved, rows)
    assert report['overall'] == dict(completed=1, expected=300, successes=1, success_rate=1., complete=False)
    assert report['id_subsets']['demonstrated_pair']['expected'] == 40
    first['target_task'] = 'wrong'
    write_json(tmp_path / (rows[0]['id']+'.json'), first)
    with pytest.raises(ValueError, match='Invalid saved'):
        load_records(tmp_path, rows)


def test_target_goal_is_restored_even_on_exception():
    original = [('in', 'ketchup_1', 'basket_1_contain_region')]
    domain = SimpleNamespace(parsed_problem={'goal_state': original},
                             object_states_dict={'milk_1': None, 'basket_1_contain_region': None})
    def check():
        assert domain.parsed_problem['goal_state'] == [('in', 'milk_1', 'basket_1_contain_region')]
        return True
    domain._check_success = check
    env = SimpleNamespace(env=domain)
    assert check_target_success(env, 'milk')
    assert domain.parsed_problem['goal_state'] is original
    def fail(): raise RuntimeError('simulation error')
    domain._check_success = fail
    with pytest.raises(RuntimeError): check_target_success(env, 'milk')
    assert domain.parsed_problem['goal_state'] is original
    with pytest.raises(ValueError, match='absent'): check_target_success(env, 'butter')


@pytest.mark.parametrize('render_size', [128, 512])
def test_rollout_uses_target_language_not_scene_and_abandoned_episode_not_failure(tmp_path, render_size):
    case = next(r for r in cases() if r['scene_id'] == 1 and r['target_object'] == 'salad dressing')
    with h5py.File(tmp_path / (case['task_name']+'_demo.hdf5'), 'w') as f:
        d = f.create_group('data/'+case['initial_demo'])
        d['states'] = np.zeros((1, 10))
        d['robot_states'] = np.full((1, 9), .1)
    raw = np.zeros((render_size,render_size,3), np.uint8); raw[:render_size//2] = 255
    class Env:
        def __init__(self):
            self.env = SimpleNamespace(parsed_problem={'goal_state': [('in','alphabet_soup_1','basket')]},
                object_states_dict={'salad_dressing_1':None,'basket':None}, _check_success=lambda: self.steps == 2)
            self.steps = 0
        def obs(self):
            return dict(agentview_image=raw, robot0_gripper_qpos=np.zeros(2),
                        robot0_eef_pos=np.zeros(3), robot0_eef_quat=np.zeros(4))
        def reset(self): self.steps = 0
        def get_sim_state(self): return np.zeros(10)
        def set_init_state(self, initial): return self.obs()
        def step(self, action):
            assert action == [1.] * 7  # Clip matches baseline.
            self.steps += 1
            return self.obs(), 0, False, {}
    calls = []
    class Runner:
        def act(self, image, state, task):
            assert task == case['target_task'] and task != case['task_name']
            assert image.shape == (128,128,3) and image[0].mean() == 255
            calls.append(state.copy())
            return np.full(7, 2.), {}
    video = tmp_path/'rollout.mp4'
    result = rollout(Env(), Runner(), case, tmp_path, 400, time.monotonic()+30, video)
    assert result['success'] and result['steps'] == 2
    import cv2
    capture = cv2.VideoCapture(str(video))
    try:
        ok, frame = capture.read()
        assert ok and frame.shape[:2] == (render_size, render_size)
        assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == 2
    finally:
        capture.release()
    np.testing.assert_allclose(calls[0], .1)
    np.testing.assert_allclose(calls[1], 0)
    assert rollout(Env(), Runner(), case, tmp_path, 400, time.monotonic()-1) is None
