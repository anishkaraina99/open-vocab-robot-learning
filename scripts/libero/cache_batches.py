"""Bounded perception work with verified, versioned backups on persistent storage.

Only read closed HDF5 files. Publish a manifest after copying and verifying a
snapshot; an interrupted upload without a manifest is never restored. Keep the
previous committed snapshot until the next one has been verified.
"""
import argparse
import json
import shutil
import sys
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import h5py
import numpy as np
from scripts.libero.cache_grounding import cache_task
from src.perception.mask_cache import file_identity, sha256
from src.perception.grounding_dino import GroundingDINO
from src.perception.sam import BoxPromptedSAM
from src.policies.libero_images import IMAGE_TRANSFORM


def progress(source, cache, names):
    done = total = 0
    with h5py.File(source, 'r') as src:
        for name in names:
            total += len(src[f'data/{name}/obs/agentview_rgb'])
    if Path(cache).exists():
        with h5py.File(cache, 'r') as f:
            for name in names:
                key = f'data/{name}'
                if key in f and 'masks_complete' in f[key]:
                    done += int(np.count_nonzero(f[key]['masks_complete'][:] &
                                                 f[key]['boxes_complete'][:]))
    return done, total


def publish(cache, directory, source_digest):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    token = f'{time.time_ns():020d}-{uuid.uuid4().hex}'
    target = directory / f'{token}.hdf5'
    digest = sha256(cache)
    shutil.copyfile(cache, target)
    if sha256(target) != digest:
        raise IOError('Backup verification failed; stop before processing more frames')
    manifest = {'cache': target.name, 'sha256': digest, 'source_sha256': source_digest}
    partial = directory / f'{token}.partial'
    partial.write_text(json.dumps(manifest))
    partial.replace(directory / f'{token}.json')
    # Verify the committed manifest too before removing older generations.
    if json.loads((directory / f'{token}.json').read_text()) != manifest:
        raise IOError('Backup manifest verification failed')
    committed = sorted(directory.glob('*.json'))
    for old in committed[:-2]:
        old.with_suffix('.hdf5').unlink(missing_ok=True)
        old.unlink()


def restore(directory, cache, source, source_digest):
    manifests = sorted(Path(directory).glob('*.json'))
    if not manifests:
        return False
    manifest = json.loads(manifests[-1].read_text())
    if manifest['source_sha256'] != source_digest:
        raise ValueError('Dataset content changed; use a separate backup directory')
    name = manifest['cache']
    if Path(name).name != name:
        raise ValueError('Invalid snapshot filename')
    snapshot = Path(directory) / name
    if sha256(snapshot) != manifest['sha256']:
        raise ValueError('Latest snapshot is damaged; preserve it and inspect the previous generation')
    cache = Path(cache)
    cache.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache.with_suffix('.restoring')
    shutil.copyfile(snapshot, temporary)
    if sha256(temporary) != manifest['sha256']:
        raise IOError('Local restore verification failed')
    # Redownloads change paths/mtimes. Rebind only after full content verification.
    with h5py.File(temporary, 'a') as f:
        metadata = json.loads(f.attrs['metadata'])
        metadata['source'] = file_identity(source)
        f.attrs['metadata'] = json.dumps(metadata, sort_keys=True)
    temporary.replace(cache)
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--backup-dir', required=True)
    p.add_argument('--cache-dir', default='data/libero/grounding_batched')
    p.add_argument('--dataset-dir', default='data/libero/libero_object')
    p.add_argument('--splits', default='configs/libero_dataset_splits.json')
    p.add_argument('--prompts', default='configs/libero_grounding_prompts.json')
    p.add_argument('--sam-checkpoint', default='checkpoints/sam/sam_vit_b_01ec64.pth')
    p.add_argument('--device', default='cuda')
    p.add_argument('--detector-config', help='Validated detector metadata JSON; omit for historical tiny DINO')
    p.add_argument('--batch-frames', type=int, default=100)
    p.add_argument('--max-batches', type=int, default=None, help='Optional limit on backup chunks')
    p.add_argument('--max-hours', type=float, default=3., help='Stop new inference after this session duration')
    p.add_argument('--inference-batch-size', type=int, default=2, help='Frames processed together on the GPU')
    p.add_argument('--restore-only', action='store_true')
    p.add_argument('--status-file', required=True)
    a = p.parse_args()
    if a.batch_frames < 1 or (a.max_batches is not None and a.max_batches < 1) or a.max_hours <= 0 or a.inference_batch_size < 1:
        p.error('All work and duration limits must be positive')
    detector_config = json.loads(Path(a.detector_config).read_text()) if a.detector_config else None
    session_started = time.monotonic()
    deadline = session_started + a.max_hours * 3600
    status = Path(a.status_file)
    status.unlink(missing_ok=True)  # Never leave a stale ready-to-train flag.
    splits = json.loads(Path(a.splits).read_text())
    prompts = json.loads(Path(a.prompts).read_text())
    tasks = {}
    for split in ('train', 'val', 'test'):
        for item in splits[split]:
            task, name = item.split('/')
            tasks.setdefault(task, set()).add(name)
    sam_info = {'model': 'vit_b', 'checkpoint_sha256': sha256(a.sam_checkpoint)}
    jobs = []
    for task, names in sorted(tasks.items()):
        source = Path(a.dataset_dir) / f'{task}_demo.hdf5'
        cache = Path(a.cache_dir) / f'{task}.hdf5'
        backup = Path(a.backup_dir) / task
        print(f'Checking dataset and restoring saved progress: {task}', flush=True)
        digest = sha256(source)
        restored = restore(backup, cache, source, digest)
        if cache.exists() and not restored:
            raise ValueError(f'Unbacked local cache at {cache}; preserve it and use a new cache directory')
        if restored:
            with h5py.File(cache, 'r') as f:
                meta = json.loads(f.attrs['metadata'])
                if (meta.get('image_transform') != IMAGE_TRANSFORM or
                        meta['prompts'] != prompts[task] or
                        json.loads(f.attrs['sam']) != sam_info or
                        (meta['detector'] != detector_config if detector_config else (
                            meta['detector'].get('model_id') != 'IDEA-Research/grounding-dino-tiny' or
                            meta['detector'].get('box_threshold') != .3 or
                            meta['detector'].get('text_threshold') != .25 or
                            meta['detector'].get('selector') is not None))):
                    raise ValueError('Perception configuration changed; use a separate backup directory')
        names = sorted(names)
        done, total = progress(source, cache, names)
        jobs.append((task, source, cache, backup, digest, names, done, total))
    completed = sum(j[6] for j in jobs)
    total = sum(j[7] for j in jobs)
    print(f'Restored {completed:,}/{total:,} frames ({100*completed/total:.1f}%).', flush=True)
    detector = sam = None
    batches = session_frames = 0
    started = time.monotonic()
    inference_batch_size = a.inference_batch_size
    stage_seconds = {'dino': 0., 'sam': 0., 'io': 0., 'backup': 0.}
    for task, source, cache, backup, digest, names, done, task_total in jobs:
        while (done < task_total and (a.max_batches is None or batches < a.max_batches)
               and not a.restore_only and time.monotonic() < deadline):
            if detector is None:
                print('Loading frozen DINO and SAM once for this session batch.', flush=True)
                if detector_config:
                    from src.perception.candidate_selection import detector_from_metadata
                    detector = detector_from_metadata(detector_config, a.device)
                else:
                    detector = GroundingDINO('IDEA-Research/grounding-dino-tiny', a.device, .3, .25)
                sam = BoxPromptedSAM(a.sam_checkpoint, 'vit_b', a.device)
            print(f'Backup chunk {batches+1}: {task}, {done}/{task_total} frames. '
                  f'Processing at most {a.batch_frames} new frames.', flush=True)
            timings = cache_task(source, cache, names, prompts[task], detector, sam, sam_info,
                                 max_new_frames=a.batch_frames, inference_batch_size=inference_batch_size,
                                 deadline=deadline)
            inference_batch_size = timings['inference_batch_size']
            for stage in ('dino', 'sam', 'io'):
                stage_seconds[stage] += timings[stage + '_seconds']
            new_done, _ = progress(source, cache, names)
            if new_done <= done and time.monotonic() >= deadline:
                # Model loading can consume the remaining time. Preserve even an
                # empty, valid cache so the next session can restore it safely.
                if cache.exists():
                    publish(cache, backup, digest)
                break
            if new_done <= done:
                raise RuntimeError('No progress; refusing to repeat this batch')
            print('Saving closed cache snapshot to Drive...', flush=True)
            backup_started = time.monotonic()
            publish(cache, backup, digest)
            stage_seconds['backup'] += time.monotonic() - backup_started
            gained = new_done - done
            completed += gained
            session_frames += gained
            done = new_done
            batches += 1
            elapsed = time.monotonic() - started
            rate = session_frames / elapsed
            print(f'BACKUP VERIFIED. Total {completed:,}/{total:,} ({100*completed/total:.1f}%). '
                  f'{rate:.2f} frames/s; estimated remaining {(total-completed)/rate/3600:.1f} hours '
                  '(includes model loading and backups; excludes initial restore; task speeds vary).', flush=True)
            print('Cumulative seconds: ' + ', '.join(f'{k}={v:.1f}' for k, v in stage_seconds.items()), flush=True)
    status.parent.mkdir(parents=True, exist_ok=True)
    status.write_text(json.dumps({'complete': completed == total, 'done': completed, 'total': total}))
    report = {'complete': completed == total, 'done': completed, 'total': total,
              'session_new_frames': session_frames, 'stage_seconds': stage_seconds,
              'elapsed_seconds': time.monotonic() - session_started,
              'inference_batch_size': inference_batch_size}
    reports = Path(a.backup_dir) / 'session_reports'
    reports.mkdir(parents=True, exist_ok=True)
    (reports / f'{time.time_ns()}.json').write_text(json.dumps(report, indent=2))
    print('ALL FRAMES READY FOR TRAINING.' if completed == total else
          ('SESSION TIME LIMIT REACHED. Saved progress is safe to resume.' if time.monotonic() >= deadline else
           'BATCH LIMIT REACHED. Saved progress is safe to resume. Rerun this cell to continue.'), flush=True)


if __name__ == '__main__':
    main()
