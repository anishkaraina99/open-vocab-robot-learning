"""Package experiment source for transfer to a GPU runtime; exclude datasets and weights."""
import gzip
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE_DIRS = ('src', 'scripts', 'configs', 'tests', 'docs', 'notebooks')
SOURCE_SUFFIXES = {'.py', '.sh', '.json', '.md', '.txt', '.ipynb', '.yaml', '.yml'}


def build_archive(root, output):
    """Write a reproducible archive: unchanged source keeps the same resume hash."""
    output.parent.mkdir(parents=True, exist_ok=True)
    files = {root / name for name in ('.gitignore', 'README.md', 'requirements.txt', 'requirements-sam.txt')}
    for directory in SOURCE_DIRS:
        files.update(p for p in (root / directory).rglob('*')
                     if p.is_file() and not p.is_symlink()
                     and p.suffix in SOURCE_SUFFIXES
                     and not any(part.startswith('.') or part == '__pycache__'
                                 for part in p.relative_to(root).parts))
    temporary = output.with_suffix('.partial')
    with temporary.open('wb') as raw, gzip.GzipFile(filename='', fileobj=raw, mode='wb', mtime=0) as compressed:
        with tarfile.open(fileobj=compressed, mode='w') as archive:
            for path in sorted(files):
                info = tarfile.TarInfo(str(Path('open-vocab-robot-learning') / path.relative_to(root)))
                info.size = path.stat().st_size
                info.mode = 0o755 if path.suffix == '.sh' else 0o644
                with path.open('rb') as contents:
                    archive.addfile(info, contents)
    temporary.replace(output)
    return len(files)


def main():
    output = ROOT / 'data/transfer/sam_project_source.tar.gz'
    count = build_archive(ROOT, output)
    print(f'Packaged {count} source files: {output}')


if __name__ == '__main__':
    main()
