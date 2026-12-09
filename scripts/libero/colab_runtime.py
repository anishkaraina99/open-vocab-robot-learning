"""Shared Colab setup for the isolated training/simulator Python environment.

This module uses only the standard library; import it in the notebook kernel.
Model and simulator code run through the explicitly selected child interpreter.
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


def runtime_environment(root):
    env = os.environ.copy()
    env.update(HF_HOME=str(root / 'checkpoints/huggingface'),
               TORCH_HOME=str(root / 'checkpoints/torch'),
               PYTHONUNBUFFERED='1', MPLBACKEND='Agg')
    return env


def command_runner(root, env):
    """Stream child output and terminate an interrupted command before returning."""
    def run(*args):
        command = [str(arg) for arg in args]
        with subprocess.Popen(command, cwd=root, env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, bufsize=1) as process:
            try:
                for line in process.stdout:
                    print(line, end='', flush=True)
                code = process.wait()
            except KeyboardInterrupt:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                raise
        if code:
            raise subprocess.CalledProcessError(code, command)
    return run


def install_training(run, root):
    run(sys.executable, "-m", "pip", "install", "uv")
    if not (root / ".venv-gpu/bin/python").exists():
        run(sys.executable, "-m", "uv", "venv", "--python", "3.10", ".venv-gpu")
    python = root / ".venv-gpu/bin/python"
    run(python, "-c", "import sys; assert sys.version_info[:2] == (3, 10), 'Use a fresh Python 3.10 environment'")
    run(sys.executable, "-m", "uv", "pip", "install", "--python", python,
        "torch==2.2.2", "torchvision==0.17.2", "--index-url", "https://download.pytorch.org/whl/cu121")
    run(sys.executable, "-m", "uv", "pip", "install", "--python", python, "-r", "requirements-sam.txt")
    run(sys.executable, "-m", "uv", "pip", "check", "--python", python)
    run(python, "-c", "import torch, torchvision, numpy, transformers, h5py; from segment_anything import SamPredictor; "
        "assert torch.__version__.split('+')[0] == '2.2.2'; "
        "assert torchvision.__version__.split('+')[0] == '0.17.2'; "
        "assert numpy.__version__ == '1.26.4'; assert transformers.__version__ == '4.46.3'; "
        "assert h5py.__version__ == '3.14.0'; "
        "assert torch.cuda.is_available(), 'GPU not accessible'; "
        "print(torch.__version__, torch.cuda.get_device_name(0))")
    return python


def install_simulator(run, root, python, env, *, libero_dir=Path('/content/LIBERO-sam-rollouts')):
    run('apt-get', 'update', '-qq')
    run('apt-get', 'install', '-y', '-qq', 'libegl1', 'libgl1', 'libgles2')
    run(sys.executable, '-m', 'uv', 'pip', 'install', '--python', python,
        '-r', 'requirements.txt', '-r', 'requirements-sam.txt', 'robomimic==0.2.0')
    LIBERO_REVISION = '8f1084e3132a39270c3a13ebe37270a43ece2a01'
    libero_dir = Path(libero_dir)
    if not libero_dir.exists():
        run('git', 'clone', 'https://github.com/Lifelong-Robot-Learning/LIBERO.git', libero_dir)
    run('git', '-C', libero_dir, 'checkout', '--detach', LIBERO_REVISION)
    run(sys.executable, '-m', 'uv', 'pip', 'install', '--python', python, '--no-deps', '-e', libero_dir)
    run(sys.executable, '-m', 'uv', 'pip', 'check', '--python', python)
    # LIBERO's editable distribution can install without exposing its outer
    # namespace package. Explicitly expose the checkout to every run() subprocess.
    assert (libero_dir / 'libero/libero/benchmark').is_dir(), 'Unexpected LIBERO checkout layout'
    env['PYTHONPATH'] = os.pathsep.join(dict.fromkeys(
        [str(libero_dir)] + [p for p in env.get('PYTHONPATH', '').split(os.pathsep) if p]))
    # Do not inherit Colab's inline plotting backend in the isolated subprocess.
    env['MPLBACKEND'] = 'Agg'
    env['MUJOCO_GL'] = 'egl'
    env['PYOPENGL_PLATFORM'] = 'egl'
    env['LIBERO_REVISION'] = LIBERO_REVISION
    env['LIBERO_CONFIG_PATH'] = str(root / '.libero-config')
    config_dir = Path(env['LIBERO_CONFIG_PATH'])
    config_dir.mkdir(exist_ok=True)
    libero_root = libero_dir / 'libero/libero'
    paths = {'benchmark_root': str(libero_root), 'bddl_files': str(libero_root / 'bddl_files'),
             'init_states': str(libero_root / 'init_files'), 'assets': str(libero_root / 'assets'),
             'datasets': str(root / 'data/libero')}
    # JSON is valid YAML, which LIBERO reads here.
    (config_dir / 'config.yaml').write_text(json.dumps(paths))
    run(python, '-c', "from libero.libero import benchmark; from libero.libero.envs import OffScreenRenderEnv; "
        "print('LIBERO tasks:', benchmark.get_benchmark_dict()['libero_object']().n_tasks)")


def download_inputs(run, root, python):
    assert shutil.disk_usage(root).free > 20 * 1024**3, 'Free 20 GiB for dataset and restored caches.'
    run(python, 'scripts/libero/download_object.py')
    download_sam(run, root)


def download_sam(run, root):
    """Fetch only SAM weights for diagnostics using already saved audit images."""
    checkpoint = root / "checkpoints/sam/sam_vit_b_01ec64.pth"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    if not checkpoint.exists():
        partial = checkpoint.with_suffix(".partial")
        run("curl", "-fL", "--retry", "3", "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth", "-o", partial)
        partial.replace(checkpoint)
    h = hashlib.sha256()
    with checkpoint.open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    assert h.hexdigest() == "ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912"
