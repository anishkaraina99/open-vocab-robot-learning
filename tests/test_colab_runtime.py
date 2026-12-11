"""Notebook setup regressions; no GPU, downloads, or Colab account required."""
import ast
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
from types import ModuleType, SimpleNamespace

import pytest
from scripts.libero import colab_runtime

ROOT = Path(__file__).resolve().parents[1]


def archive_bytes(name, contents, kind=tarfile.REGTYPE):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode='w:gz') as archive:
        member = tarfile.TarInfo(name)
        member.type = kind
        member.size = len(contents) if kind == tarfile.REGTYPE else 0
        archive.addfile(member, io.BytesIO(contents))
    return buffer.getvalue()


def upload_cell(tmp_path, monkeypatch, filename, payload):
    google, colab = ModuleType('google'), ModuleType('google.colab')
    colab.files = SimpleNamespace(upload=lambda: {filename: payload})
    monkeypatch.setitem(sys.modules, 'google', google)
    monkeypatch.setitem(sys.modules, 'google.colab', colab)
    notebook = json.loads((ROOT / 'notebooks/audit_sam_perception_colab.ipynb').read_text())
    source = ''.join(notebook['cells'][3]['source'])
    source = source.replace("'/content'", repr(str(tmp_path)))
    source = source.replace("'/content/sam_project_source.tar.gz'", repr(str(tmp_path / 'sam_project_source.tar.gz')))
    namespace = dict(os=os, sys=sys, Path=Path, hashlib=hashlib, tarfile=tarfile)
    monkeypatch.chdir(tmp_path)
    exec(compile(source, '<notebook upload>', 'exec'), namespace)
    return namespace


def test_numbered_upload_uses_returned_bytes(tmp_path, monkeypatch):
    payload = archive_bytes('open-vocab-robot-learning/scripts/libero/colab_runtime.py',
                            Path(colab_runtime.__file__).read_bytes())
    namespace = upload_cell(tmp_path, monkeypatch, 'sam_project_source (1).tar.gz', payload)
    assert namespace['ARCHIVE'].read_bytes() == payload
    assert namespace['source_hash'] == hashlib.sha256(payload).hexdigest()
    assert namespace['ENV']['MPLBACKEND'] == 'Agg'
    assert callable(namespace['run'])


@pytest.mark.parametrize('name,kind', [('../escape', tarfile.REGTYPE),
                                     ('link', tarfile.SYMTYPE)])
def test_upload_rejects_unsafe_archive(tmp_path, monkeypatch, name, kind):
    payload = archive_bytes(name, b'bad', kind)
    with pytest.raises(ValueError, match='Unexpected archive'):
        upload_cell(tmp_path, monkeypatch, 'sam_project_source.tar.gz', payload)
    assert not (tmp_path.parent / 'escape').exists()


def test_upload_rejects_notebook_before_extraction(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match='not an .ipynb'):
        upload_cell(tmp_path, monkeypatch, 'audit.ipynb', b'{}')


def test_subprocess_uses_explicit_environment_and_propagates_failure(tmp_path, capsys):
    env = colab_runtime.runtime_environment(tmp_path)
    env['EXPERIMENT_TEST_VALUE'] = 'visible'
    run = colab_runtime.command_runner(tmp_path, env)
    run(sys.executable, '-c', 'import os; print(os.getcwd()); print(os.environ["EXPERIMENT_TEST_VALUE"])')
    output = capsys.readouterr().out
    assert str(tmp_path) in output and 'visible' in output
    with pytest.raises(subprocess.CalledProcessError) as error:
        run(sys.executable, '-c', 'raise SystemExit(7)')
    assert error.value.returncode == 7


def test_simulator_configures_child_environment_before_import(tmp_path):
    checkout = tmp_path / 'LIBERO'
    (checkout / 'libero/libero/benchmark').mkdir(parents=True)
    env = {'MPLBACKEND': 'module://matplotlib_inline.backend_inline',
           'PYTHONPATH': str(checkout) + os.pathsep + '/existing'}
    calls = []
    def run(*args):
        if args[0] == tmp_path / '.venv-gpu/bin/python':
            assert env['MPLBACKEND'] == 'Agg'
            assert env['MUJOCO_GL'] == env['PYOPENGL_PLATFORM'] == 'egl'
            assert env['PYTHONPATH'].split(os.pathsep) == [str(checkout), '/existing']
            paths = json.loads((tmp_path / '.libero-config/config.yaml').read_text())
            assert paths['assets'] == str(checkout / 'libero/libero/assets')
        calls.append(args)
    colab_runtime.install_simulator(run, tmp_path, tmp_path / '.venv-gpu/bin/python', env,
                                    libero_dir=checkout)
    assert calls[-1][0] == tmp_path / '.venv-gpu/bin/python'


def test_all_active_notebooks_are_clean_and_syntactically_valid():
    for path in (ROOT / 'notebooks').glob('*.ipynb'):
        notebook = json.loads(path.read_text())
        for cell in notebook['cells']:
            if cell['cell_type'] == 'code':
                ast.parse(''.join(cell['source']), filename=str(path))
                assert cell['execution_count'] is None and cell['outputs'] == []


def test_source_archive_is_reproducible_and_excludes_artifacts(tmp_path):
    from scripts.sam.package_source import build_archive
    root = tmp_path / 'checkout'; root.mkdir()
    for name in ('.gitignore', 'README.md', 'requirements.txt', 'requirements-sam.txt'):
        (root / name).write_text('source\n')
    (root / 'scripts').mkdir()
    (root / 'scripts/train.py').write_text('print("train")\n')
    (root / 'scripts/.private').mkdir()
    (root / 'scripts/.private/secret.py').write_text('private')
    (root / 'data').mkdir(); (root / 'data/model.pt').write_bytes(b'model')
    (root / 'scripts/link.py').symlink_to(root / 'data/model.pt')
    output = root / 'data/transfer/sam_project_source.tar.gz'
    assert build_archive(root, output) == 5
    first = output.read_bytes()
    os.utime(root / 'scripts/train.py', (123, 123))
    build_archive(root, output)
    assert output.read_bytes() == first
    with tarfile.open(output) as archive:
        names = archive.getnames()
    assert len(names) == 5
    assert 'open-vocab-robot-learning/scripts/train.py' in names
    (root / 'scripts/train.py').write_text('print("changed")\n')
    build_archive(root, output)
    assert output.read_bytes() != first
