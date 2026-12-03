"""Resumable SAM evaluation on the shared 60 scene/target pairs x five states."""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import h5py
import numpy as np
import torch
from scripts.libero.ood_rollout_protocol import build_cases, check_target_success, summarize, write_json, load_records
from src.perception.mask_cache import sha256
from src.policies.grounded_inference import GroundedPolicyRunner


def robot_state(obs):
    result = np.concatenate([np.asarray(obs[k]).reshape(-1) for k in
                             ('robot0_gripper_qpos', 'robot0_eef_pos', 'robot0_eef_quat')]).astype(np.float32)
    if result.shape != (9,) or not np.isfinite(result).all():
        raise ValueError('Expected finite 9D robot state')
    return result


def rollout(env, runner, case, dataset_dir, horizon, deadline, video_path=None):
    import cv2
    with h5py.File(Path(dataset_dir) / f"{case['task_name']}_demo.hdf5", 'r') as f:
        demo = f"data/{case['initial_demo']}"
        initial = np.array(f[demo + '/states'][0])
        reference = np.asarray(f[demo + '/robot_states'][0], dtype=np.float32)
    env.reset()
    if initial.shape != env.get_sim_state().shape:
        raise ValueError('Simulator state layout differs from dataset')
    obs = env.set_init_state(initial)
    state_error = float(np.max(np.abs(robot_state(obs) - reference)))
    if reference.shape != (9,) or not np.isfinite(reference).all():
        raise ValueError('Invalid stored initial robot state')
    if state_error > 1e-3:
        print(f'WARNING initial robot state mismatch: {state_error:.6g}; matches baseline first-state handling.', flush=True)
    # Check target mapping before any policy action, even for short smoke tests.
    if check_target_success(env, case['target_object']):
        raise ValueError('Target is already successful at initial state; inspect protocol')
    writer = None
    if video_path:
        video_path.parent.mkdir(parents=True, exist_ok=True)
        height, width = np.asarray(obs['agentview_image']).shape[:2]
        writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*'mp4v'), 20, (width, height))
        if not writer.isOpened():
            raise RuntimeError(f'Cannot write video: {video_path}')
    started = time.monotonic()
    success = False
    try:
        for step in range(horizon):
            if time.monotonic() >= deadline:
                return None  # Incomplete episode must never count as failure.
            raw = np.asarray(obs['agentview_image'])
            # Native 128 preserves the dataset's render resolution. The historical
            # 512-render protocol downsamples here; record that choice in the manifest.
            image = raw if raw.shape[:2] == (128, 128) else cv2.resize(
                raw, (128, 128), interpolation=cv2.INTER_AREA)
            state = reference.copy() if step == 0 else robot_state(obs)
            # Target task selects target instruction AND target DINO prompt, independent of scene.
            action, _ = runner.act(image, state, case['target_task'])
            if action.shape != (7,) or not np.isfinite(action).all():
                raise ValueError('Invalid policy action')
            if writer:
                writer.write(cv2.cvtColor(np.ascontiguousarray(np.rot90(raw, 2)), cv2.COLOR_RGB2BGR))
            obs, _, done, _ = env.step(np.clip(action, -1, 1).tolist())
            success = check_target_success(env, case['target_object'])
            if success or done:
                break
    finally:
        if writer:
            writer.release()
    return dict(case, success=bool(success), steps=step+1,
                initial_state_max_abs_error=state_error, elapsed_seconds=time.monotonic()-started,
                video=str(video_path) if video_path else None)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--splits', default='configs/ood_experiments/experiment_5.json')
    p.add_argument('--scene-config', default='configs/ood_experiments/scene_targets.json')
    p.add_argument('--dataset-dir', default='data/libero/libero_object')
    p.add_argument('--sam-checkpoint', default='checkpoints/sam/sam_vit_b_01ec64.pth')
    p.add_argument('--output-dir', required=True, help='Persistent Drive directory; same directory resumes')
    p.add_argument('--device', default='cuda')
    p.add_argument('--horizon', type=int, default=400)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--max-hours', type=float, default=3.)
    p.add_argument('--max-new-episodes', type=int)
    p.add_argument('--no-video', action='store_true')
    a = p.parse_args()
    if a.horizon < 1 or a.max_hours <= 0 or (a.max_new_episodes is not None and a.max_new_episodes < 1):
        p.error('Work limits must be positive')
    split = json.loads(Path(a.splits).read_text())
    scene_config = json.loads(Path(a.scene_config).read_text())
    checkpoint = torch.load(a.checkpoint, map_location='cpu', weights_only=True)
    if checkpoint['splits'] != split or checkpoint['config']['policy'] != 'masks':
        raise ValueError('Use the mask policy trained with this exact OOD split')
    train_tasks = {x.split('/')[0] for x in checkpoint['selected_training_demos']}
    if train_tasks != {x.split('/')[0] for x in split['train']}:
        raise ValueError('Checkpoint training tasks differ from split')
    cases = build_cases(split, scene_config)
    out = Path(a.output_dir); out.mkdir(parents=True, exist_ok=True)
    # Lazy imports keep protocol tests independent of the simulator installation.
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    suite = benchmark.get_benchmark_dict()['libero_object']()
    tasks = {suite.get_task(i).name: suite.get_task(i) for i in range(suite.n_tasks)}
    bddls = {t: Path(get_libero_path('bddl_files')) / tasks[t].problem_folder / tasks[t].bddl_file
             for t in dict.fromkeys(c['task_name'] for c in cases)}
    versions = {name: importlib.metadata.version(name) for name in
                ('torch', 'torchvision', 'numpy', 'robosuite', 'mujoco', 'opencv-python', 'transformers')}
    manifest = dict(protocol='language-guidance-7726f45-60-pairs-five-test-states-v1',
                    checkpoint_sha256=sha256(a.checkpoint), splits=split, scenes=scene_config,
                    sam_sha256=sha256(a.sam_checkpoint), horizon=a.horizon, seed=a.seed,
                    render_size=512, policy_size=128, first_state='stored_demo_robot_state',
                    versions=versions, device=a.device, no_video=a.no_video,
                    libero_revision=os.environ.get('LIBERO_REVISION', 'unrecorded'),
                    bddl_sha256={t: sha256(path) for t, path in sorted(bddls.items())},
                    dataset_sha256={t: sha256(Path(a.dataset_dir) / f'{t}_demo.hdf5') for t in sorted(bddls)},
                    implementation_sha256={str(path.relative_to(Path(__file__).resolve().parents[2])): sha256(path)
                        for path in [Path(__file__).resolve(), Path(__file__).with_name('ood_rollout_protocol.py').resolve(),
                                     Path(__file__).resolve().parents[2] / 'src/policies/grounded_inference.py']})
    manifest_path = out / 'manifest.json'
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != manifest:
            raise ValueError('Resume settings/source/checkpoint changed. Preserve this run and use a new output directory.')
    else:
        if list((out / 'episodes').rglob('*.json')):
            raise ValueError('Episode files exist without a manifest')
        write_json(manifest_path, manifest)
    records = load_records(out / 'episodes', cases)
    complete_ids = {r['id'] for r in records}
    write_json(out / 'summary.json', summarize(records, cases))
    print(f'Restored {len(records)}/300 completed rollouts.', flush=True)
    if len(records) == len(cases):
        return
    runner = GroundedPolicyRunner(a.checkpoint, a.device, a.sam_checkpoint)
    started = time.monotonic(); deadline = started + a.max_hours * 3600
    new = 0
    for task in bddls:
        pending = [c for c in cases if c['task_name'] == task and c['id'] not in complete_ids]
        if not pending:
            continue
        env = OffScreenRenderEnv(bddl_file_name=str(bddls[task]), camera_heights=512, camera_widths=512)
        env.seed(a.seed)
        try:
            for case in pending:
                if time.monotonic() >= deadline or (a.max_new_episodes and new >= a.max_new_episodes):
                    print('Session limit reached. Rerun with the same output directory to resume.', flush=True)
                    return
                print(f"Starting {case['id']} ({case['condition']})", flush=True)
                video = None if a.no_video else out / 'videos' / (case['id'] + '.mp4')
                result = rollout(env, runner, case, a.dataset_dir, a.horizon, deadline, video)
                if result is None:
                    print('Time limit during episode; unfinished episode will be retried.', flush=True)
                    return
                write_json(out / 'episodes' / (case['id'] + '.json'), result)
                records.append(result); new += 1
                write_json(out / 'summary.json', summarize(records, cases))
                rate = new / (time.monotonic() - started)
                print(f"SAVED {len(records)}/300; success={result['success']}; "
                      f"steps={result['steps']}; rough remaining {(300-len(records))/rate/3600:.1f} hours", flush=True)
        finally:
            env.close()
    print('All 300 rollouts complete.', flush=True)


if __name__ == '__main__':
    main()
