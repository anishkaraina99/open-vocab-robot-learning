"""Exercise interrupted sessions and portable backups without downloading models."""
import json
import shutil
import h5py
import numpy as np
import pytest
from scripts.libero.cache_grounding import cache_task
from scripts.libero.cache_batches import publish, restore, progress
from src.perception.mask_cache import sha256, file_identity


class Detector:
    metadata = {'model': 'fake'}
    def __call__(self, image, prompts):
        return np.array([[0, 0, 3, 3], [0, 0, 0, 0]], dtype='f4'), np.ones(2)


class SAM:
    def __call__(self, image, boxes):
        return np.ones((2, *image.shape[:2]), dtype='u1'), np.ones(2), np.ones(2)


def source_file(path):
    with h5py.File(path, 'w') as f:
        for i in range(2):
            f[f'data/demo_{i}/obs/agentview_rgb'] = np.zeros((3, 8, 8, 3), dtype='u1')
    return path


def generate(src, cache, limit):
    return cache_task(src, cache, ['demo_0', 'demo_1'], ['object', 'basket'],
                      Detector(), SAM(), {'model': 'fake'}, max_new_frames=limit)


def test_resume_new_session_without_recomputing(tmp_path):
    src = source_file(tmp_path / 'source.hdf5')
    cache = tmp_path / 'cache.hdf5'
    backup = tmp_path / 'drive'
    assert generate(src, cache, 2)['masks'] == 2
    publish(cache, backup, sha256(src))
    # Finish another frame locally, but lose it in a simulated runtime reset.
    assert generate(src, cache, 1)['masks'] == 1
    new_src = tmp_path / 'new_download.hdf5'
    shutil.copyfile(src, new_src)
    restored = tmp_path / 'new_runtime/cache.hdf5'
    assert restore(backup, restored, new_src, sha256(new_src))
    assert progress(new_src, restored, ['demo_0', 'demo_1']) == (2, 6)
    with h5py.File(restored) as f:
        assert json.loads(f.attrs['metadata'])['source'] == file_identity(new_src)
    assert generate(new_src, restored, 3)['masks'] == 3
    assert generate(new_src, restored, 3)['masks'] == 1
    assert generate(new_src, restored, 3)['masks'] == 0
    assert progress(new_src, restored, ['demo_0', 'demo_1']) == (6, 6)


def test_ignore_interrupted_upload_and_reject_changed_data(tmp_path):
    src = source_file(tmp_path / 'source.hdf5')
    cache, backup = tmp_path / 'cache.hdf5', tmp_path / 'drive'
    generate(src, cache, 2)
    publish(cache, backup, sha256(src))
    (backup / '99999999999999999999.hdf5').write_bytes(b'incomplete upload')
    (backup / '99999999999999999999.partial').write_text('{')
    assert restore(backup, tmp_path / 'restore.hdf5', src, sha256(src))
    with h5py.File(src, 'a') as f:
        f['data/demo_0/obs/agentview_rgb'][0] = 7
    with pytest.raises(ValueError, match='Dataset content changed'):
        restore(backup, tmp_path / 'restore.hdf5', src, sha256(src))


def test_backup_failure_keeps_previous_and_detects_corruption(tmp_path, monkeypatch):
    src = source_file(tmp_path / 'source.hdf5')
    cache, backup = tmp_path / 'cache.hdf5', tmp_path / 'drive'
    generate(src, cache, 2)
    digest = sha256(src)
    publish(cache, backup, digest)
    real_copy = shutil.copyfile
    def bad_copy(src, dst):
        dst.write_bytes(b'truncated')
    monkeypatch.setattr(shutil, 'copyfile', bad_copy)
    with pytest.raises(IOError, match='verification failed'):
        publish(cache, backup, digest)
    assert len(list(backup.glob('*.json'))) == 1
    monkeypatch.setattr(shutil, 'copyfile', real_copy)
    assert restore(backup, tmp_path / 'restored.hdf5', src, digest)
    manifest = json.loads(next(backup.glob('*.json')).read_text())
    (backup / manifest['cache']).write_bytes(b'corrupt')
    with pytest.raises(ValueError, match='damaged'):
        restore(backup, tmp_path / 'restored.hdf5', src, digest)


def test_bounded_runner_restores_and_finishes(tmp_path, monkeypatch):
    from scripts.libero import cache_batches as runner
    task = 'task'
    dataset = tmp_path / 'dataset'
    dataset.mkdir()
    source_file(dataset / 'task_demo.hdf5')
    splits = tmp_path / 'splits.json'
    splits.write_text(json.dumps({'train': ['task/demo_0'], 'val': ['task/demo_1'], 'test': ['task/demo_1']}))
    prompts = tmp_path / 'prompts.json'
    prompts.write_text(json.dumps({'task': ['object', 'basket']}))
    checkpoint = tmp_path / 'sam.pth'
    checkpoint.write_bytes(b'fake weights')
    detector = Detector()
    detector.metadata = {'model_id': 'IDEA-Research/grounding-dino-tiny', 'box_threshold': .3, 'text_threshold': .25}
    monkeypatch.setattr(runner, 'GroundingDINO', lambda *args: detector)
    monkeypatch.setattr(runner, 'BoxPromptedSAM', lambda *args: SAM())
    cache = tmp_path / 'cache'
    status = tmp_path / 'status.json'
    args = ['cache_batches', '--backup-dir', str(tmp_path / 'drive'), '--cache-dir', str(cache),
            '--dataset-dir', str(dataset), '--splits', str(splits), '--prompts', str(prompts),
            '--sam-checkpoint', str(checkpoint), '--status-file', str(status),
            '--batch-frames', '2', '--max-batches', '1']
    monkeypatch.setattr('sys.argv', args)
    runner.main()
    assert json.loads(status.read_text()) == {'complete': False, 'done': 2, 'total': 6}
    shutil.rmtree(cache)  # Lost local runtime storage.
    runner.main()
    assert json.loads(status.read_text())['done'] == 4
    runner.main()
    assert json.loads(status.read_text())['complete']
    assert len(list((tmp_path / 'drive/task').glob('*.json'))) == 2
    monkeypatch.setattr('sys.argv', args + ['--restore-only'])
    runner.main()
    assert json.loads(status.read_text())['complete']
    prompts.write_text(json.dumps({'task': ['wrong object', 'basket']}))
    with pytest.raises(ValueError, match='configuration changed'):
        runner.main()
    assert not status.exists()


def test_microbatch_order_resume_and_memory_fallback(tmp_path):
    import torch
    src = source_file(tmp_path / 'source.hdf5')
    cache = tmp_path / 'cache.hdf5'
    calls = []
    class BatchedDetector(Detector):
        def predict_batch(self, images, prompts):
            calls.append(len(images))
            if len(images) > 1:
                raise torch.cuda.OutOfMemoryError('simulated small GPU')
            return [self(image, prompts) for image in images]
    class BatchedSAM(SAM):
        def predict_batch(self, images, boxes):
            return [self(image, box) for image, box in zip(images, boxes)]
    result = cache_task(src, cache, ['demo_0', 'demo_1'], ['object','basket'],
                        BatchedDetector(), BatchedSAM(), {'model':'fake'},
                        max_new_frames=4, inference_batch_size=2)
    assert calls == [2, 1, 1, 1, 1]
    assert result['inference_batch_size'] == 1
    assert progress(src, cache, ['demo_0', 'demo_1']) == (4, 6)
    result = generate(src, cache, 10)
    assert result['masks'] == result['boxes'] == 2


def test_deadline_finishes_current_microbatch_and_can_resume(tmp_path, monkeypatch):
    from scripts.libero import cache_grounding as module
    src = source_file(tmp_path / 'source.hdf5')
    cache = tmp_path / 'cache.hdf5'
    now = [0.]
    monkeypatch.setattr(module.time, 'monotonic', lambda: now[0])
    class SlowSAM(SAM):
        def predict_batch(self, images, boxes):
            now[0] += 2
            return [self(image, box) for image, box in zip(images, boxes)]
    result = cache_task(src, cache, ['demo_0','demo_1'], ['object','basket'],
                        Detector(), SlowSAM(), {'model':'fake'},
                        max_new_frames=100, inference_batch_size=2, deadline=1.)
    assert result['masks'] == 2
    assert progress(src, cache, ['demo_0','demo_1']) == (2,6)
    assert generate(src, cache, 100)['masks'] == 4


def test_batch_frame_mapping_matches_serial(tmp_path):
    src = source_file(tmp_path / 'source.hdf5')
    with h5py.File(src, 'a') as f:
        for d in range(2):
            for i in range(3):
                f[f'data/demo_{d}/obs/agentview_rgb'][i] = d*3+i
    class VariableDetector(Detector):
        def __call__(self, image, prompts):
            value = int(image[0,0,0])
            return np.array([[0,0,value+1,2],[0,0,0,0]],dtype='f4'), np.array([value/10,0],dtype='f4')
        def predict_batch(self, images, prompts):
            return [self(image,prompts) for image in images]
    class VariableSAM(SAM):
        def __call__(self, image, boxes):
            masks = np.zeros((2,8,8),dtype='u1')
            masks[0,0,int(image[0,0,0])] = 1
            return masks, np.ones(2), np.array([True,False])
        def predict_batch(self, images, boxes):
            return [self(image,box) for image,box in zip(images,boxes)]
    for size in (1,2):
        cache_task(src,tmp_path/f'cache{size}.hdf5',['demo_0','demo_1'],['object','basket'],
                   VariableDetector(),VariableSAM(),{'model':'fake'},inference_batch_size=size)
    with h5py.File(tmp_path/'cache1.hdf5') as a, h5py.File(tmp_path/'cache2.hdf5') as b:
        for demo in ('demo_0','demo_1'):
            for key in ('boxes','masks','dino_scores','boxes_complete','masks_complete'):
                np.testing.assert_array_equal(a[f'data/{demo}/{key}'][:],b[f'data/{demo}/{key}'][:])


def test_timed_session_backs_up_partial_chunk_and_reuses_models(tmp_path, monkeypatch):
    from scripts.libero import cache_batches as runner
    dataset = tmp_path / 'dataset'; dataset.mkdir()
    source_file(dataset / 'task_demo.hdf5')
    splits = tmp_path / 'splits.json'
    splits.write_text(json.dumps({'train':['task/demo_0'], 'val':['task/demo_1'], 'test':[]}))
    prompts = tmp_path / 'prompts.json'; prompts.write_text(json.dumps({'task':['object','basket']}))
    checkpoint = tmp_path / 'sam.pth'; checkpoint.write_bytes(b'fake weights')
    now = [0.]
    loads = []
    monkeypatch.setattr(runner.time, 'monotonic', lambda: now[0])
    detector = Detector()
    detector.metadata = {'model_id':'IDEA-Research/grounding-dino-tiny','box_threshold':.3,'text_threshold':.25}
    class SlowSAM(SAM):
        def predict_batch(self, images, boxes):
            now[0] += 2
            return [self(image,box) for image,box in zip(images,boxes)]
    def make_dino(*args):
        loads.append('dino'); return detector
    monkeypatch.setattr(runner,'GroundingDINO',make_dino)
    monkeypatch.setattr(runner,'BoxPromptedSAM',lambda *args: SlowSAM())
    cache = tmp_path / 'cache'; backup = tmp_path / 'drive'; status = tmp_path / 'status.json'
    args = ['cache_batches','--backup-dir',str(backup),'--cache-dir',str(cache),
            '--dataset-dir',str(dataset),'--splits',str(splits),'--prompts',str(prompts),
            '--sam-checkpoint',str(checkpoint),'--status-file',str(status),
            '--batch-frames','3','--max-hours','0.001','--inference-batch-size','2']
    monkeypatch.setattr('sys.argv',args)
    runner.main()
    assert loads == ['dino']
    assert json.loads(status.read_text()) == {'complete':False,'done':3,'total':6}
    assert len(list((backup/'task').glob('*.json'))) == 1
    shutil.rmtree(cache)
    runner.main()
    assert json.loads(status.read_text())['complete']
    assert len(list((backup/'session_reports').glob('*.json'))) == 2


def test_custom_detector_metadata_survives_restore_and_rejects_selector_change(tmp_path,monkeypatch):
    from scripts.libero import cache_batches as runner
    from src.perception import candidate_selection
    dataset=tmp_path/'dataset';dataset.mkdir();source_file(dataset/'task_demo.hdf5')
    split=tmp_path/'split.json';split.write_text(json.dumps({'train':['task/demo_0'],'val':['task/demo_1'],'test':[]}))
    prompts=tmp_path/'prompts.json';prompts.write_text(json.dumps({'task':['object','basket']}))
    weights=tmp_path/'sam.pth';weights.write_bytes(b'weights')
    meta={'model_id':'candidate','revision':'rev','box_threshold':.3,'text_threshold':.25,
          'selection':'clip_contrast_crop_v1','selector':{'clip_revision':'clip1'}}
    config=tmp_path/'detector.json';config.write_text(json.dumps(meta))
    detector=Detector();detector.metadata=meta
    monkeypatch.setattr(candidate_selection,'detector_from_metadata',lambda metadata,device:detector)
    monkeypatch.setattr(runner,'BoxPromptedSAM',lambda *args:SAM())
    status=tmp_path/'status.json'
    args=['cache','--detector-config',str(config),'--dataset-dir',str(dataset),'--splits',str(split),
          '--prompts',str(prompts),'--sam-checkpoint',str(weights),'--cache-dir',str(tmp_path/'cache'),
          '--backup-dir',str(tmp_path/'drive'),'--status-file',str(status),'--device','cpu']
    monkeypatch.setattr('sys.argv',args);runner.main()
    assert json.loads(status.read_text())['complete']
    monkeypatch.setattr('sys.argv',args+['--restore-only']);runner.main()
    assert json.loads(status.read_text())['complete']
    config.write_text(json.dumps(dict(meta,selector={'clip_revision':'changed'})))
    with pytest.raises(ValueError,match='configuration changed'):runner.main()
    assert not status.exists()
