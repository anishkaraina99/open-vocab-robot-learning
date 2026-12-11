"""Inspect cached/live policy inputs and replay expert actions without retraining."""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import cv2
import h5py
import numpy as np
import torch
from scripts.libero.evaluate_sam_ood import robot_state
from scripts.libero.ood_rollout_protocol import check_target_success, write_json
from src.perception.mask_cache import sha256
from src.perception.sam import save_overlay
from src.policies.grounded_inference import GroundedPolicyRunner
from src.policies.libero_images import policy_image

TASK = 'pick_up_the_alphabet_soup_and_place_it_in_the_basket'


def audit_cache(cache):
    total = duplicate = missing_target = missing_basket = 0
    for group in cache['data'].values():
        complete = np.asarray(group['masks_complete'], bool)
        masks = np.asarray(group['masks'])[complete].astype(bool)
        target = masks[:, 0].any(axis=(1, 2))
        basket = masks[:, 1].any(axis=(1, 2))
        total += len(masks)
        duplicate += int((np.all(masks[:, 0] == masks[:, 1], axis=(1, 2)) & target).sum())
        missing_target += int((~target).sum())
        missing_basket += int((~basket).sum())
    return dict(completed_frames=total, identical_nonempty_masks=duplicate,
                identical_fraction=duplicate / total if total else None,
                missing_target=missing_target, missing_basket=missing_basket)


def mask_iou(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    intersection = (a & b).sum(axis=(-2, -1))
    union = (a | b).sum(axis=(-2, -1))
    return np.divide(intersection, union, out=np.ones(2, float), where=union != 0).tolist()


@torch.inference_mode()
def cached_action(runner, raw, state, masks):
    rgb = torch.from_numpy(policy_image(raw).copy()).permute(2, 0, 1).float()[None] / 255
    return runner.model(rgb.to(runner.device),
        torch.as_tensor(state, dtype=torch.float32, device=runner.device)[None],
        runner.embeddings[TASK][None].to(runner.device),
        torch.as_tensor(masks, dtype=torch.float32, device=runner.device)[None])[0].cpu().numpy()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--cache-dir', required=True)
    p.add_argument('--dataset-dir', default='data/libero/libero_object')
    p.add_argument('--sam-checkpoint', default='checkpoints/sam/sam_vit_b_01ec64.pth')
    p.add_argument('--output-dir', required=True)
    p.add_argument('--device', default='cuda')
    a = p.parse_args()
    out = Path(a.output_dir)
    if out.exists() and any(out.iterdir()):
        raise ValueError('Use a new diagnostic output directory; preserve earlier evidence')
    out.mkdir(parents=True, exist_ok=True)
    dataset = Path(a.dataset_dir) / f'{TASK}_demo.hdf5'
    cache = Path(a.cache_dir) / f'{TASK}.hdf5'
    runner = GroundedPolicyRunner(a.checkpoint, a.device, a.sam_checkpoint)
    report = dict(scope='Input and simulator diagnosis, not policy success-rate evaluation',
                  checkpoint_sha256=sha256(a.checkpoint), dataset_sha256=sha256(dataset),
                  torch_version=str(torch.__version__), device=a.device,
                  stored_frames=[], live_initial_inputs=[], expert_replay=None)
    def save():
        write_json(out / 'diagnostic.json', report)
    with h5py.File(dataset, 'r') as f, h5py.File(cache, 'r') as c:
        report['cache_audit'] = audit_cache(c)
        print('Soup cache audit:', report['cache_audit'], flush=True)
        save()
        d, g = f['data/demo_1'], c['data/demo_1']
        meta = json.loads(c.attrs['metadata'])
        meta['sam'] = json.loads(c.attrs['sam'])
        expected = runner.metadata[TASK]
        for key in ('detector', 'sam', 'image_transform', 'image_shape', 'prompts', 'channels'):
            if meta[key] != expected[key]:
                raise ValueError(f'Checkpoint/cache {key} mismatch')
        initial = np.array(d['states'][0])
        reference = np.array(d['robot_states'][0], dtype=np.float32)
        actions = np.array(d['actions'], dtype=np.float32)
        states = np.array(d['states'])
        stored_raw = np.array(d['obs/agentview_rgb'][0])
        indexes = sorted(set([0, len(actions)//3, 2*len(actions)//3, len(actions)-1]))
        for t in indexes:
            if not bool(g['masks_complete'][t]):
                raise ValueError(f'Cached frame {t} is incomplete')
            raw = np.array(d['obs/agentview_rgb'][t])
            state = np.array(d['robot_states'][t], dtype=np.float32)
            masks = np.array(g['masks'][t])
            cached = cached_action(runner, raw, state, masks)
            fresh, diag = runner.act(raw, state, TASK)
            save_overlay(policy_image(raw), masks, np.array(g['boxes'][t]), out/f'stored_{t}_cached.png')
            save_overlay(policy_image(raw), diag['masks'], diag['boxes'], out/f'stored_{t}_fresh.png')
            row = dict(frame=t, expert_action=actions[t].tolist(), cached_action=cached.tolist(),
                fresh_action=fresh.tolist(), cached_mse=float(np.mean((cached-actions[t])**2)),
                fresh_mse=float(np.mean((fresh-actions[t])**2)),
                cached_fresh_mask_iou=mask_iou(masks, diag['masks']),
                cached_boxes=np.array(g['boxes'][t]).tolist(), fresh_boxes=diag['boxes'].tolist(),
                fresh_scores=diag['dino_scores'].tolist(), mask_pixels=masks.sum(axis=(1,2)).tolist())
            report['stored_frames'].append(row); save()
            print(f"Stored frame {t}: cached MSE={row['cached_mse']:.6f}, fresh MSE={row['fresh_mse']:.6f}, mask IoU={row['cached_fresh_mask_iou']}", flush=True)

    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    suite = benchmark.get_benchmark_dict()['libero_object']()
    task = next(suite.get_task(i) for i in range(suite.n_tasks) if suite.get_task(i).name == TASK)
    bddl = Path(get_libero_path('bddl_files')) / task.problem_folder / task.bddl_file
    for size in (512, 128):
        env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=size, camera_widths=size)
        env.seed(0)
        try:
            env.reset()
            if env.get_sim_state().shape != initial.shape:
                raise ValueError('Simulator state shape mismatch')
            obs = env.set_init_state(initial)
            live_state = robot_state(obs)
            raw = np.asarray(obs['agentview_image'])
            if size != 128:
                raw = cv2.resize(raw, (128,128), interpolation=cv2.INTER_AREA)
            pred, diag = runner.act(raw, reference, TASK)
            # Isolate the first-state substitution from image/perception differences.
            pred_live_state = cached_action(runner, raw, live_state, diag['masks'])
            save_overlay(policy_image(raw), diag['masks'], diag['boxes'], out/f'live_{size}.png')
            row = dict(render_size=size, action_stored_state=pred.tolist(),
                action_live_state=pred_live_state.tolist(), expert_action=actions[0].tolist(),
                robot_state=live_state.tolist(), stored_robot_state=reference.tolist(),
                normalized_state_difference=((live_state-reference)/runner.model.state_std.cpu().numpy()).tolist(),
                image_mae_0_255=float(np.abs(raw.astype(float)-stored_raw).mean()),
                boxes=diag['boxes'].tolist(), dino_scores=diag['dino_scores'].tolist())
            report['live_initial_inputs'].append(row); save()
            print(f"Render {size}: image MAE={row['image_mae_0_255']:.3f}, action={pred.tolist()}", flush=True)
            if size == 128:
                # Replay recorded controls; never use future expert states to drive the policy.
                writer = cv2.VideoWriter(str(out/'expert_replay.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), 20, (128,128))
                if not writer.isOpened():
                    raise RuntimeError('Could not open expert replay video')
                success = False; trace = []; start = time.monotonic()
                try:
                    for t, action in enumerate(actions):
                        writer.write(cv2.cvtColor(policy_image(obs['agentview_image']), cv2.COLOR_RGB2BGR))
                        obs, _, done, _ = env.step(action.tolist())
                        success = check_target_success(env, 'alphabet soup')
                        trace.append(dict(step=t+1, success=success,
                            next_state_max_abs_error=float(np.max(np.abs(env.get_sim_state()-states[t+1]))) if t+1<len(states) else None))
                        if success or done: break
                finally:
                    writer.release()
                report['expert_replay'] = dict(success=success, steps=t+1, available_expert_steps=len(actions),
                    elapsed_seconds=time.monotonic()-start, trace=trace,
                    note='Recorded action replay checks simulator compatibility; this is NOT learned-policy success.')
                save(); print(f'Expert replay: success={success}, steps={t+1}/{len(actions)}', flush=True)
        finally:
            env.close()
    print(f'Diagnostic saved: {out}. Inspect overlays: green=target, blue=basket.', flush=True)


if __name__ == '__main__':
    main()
