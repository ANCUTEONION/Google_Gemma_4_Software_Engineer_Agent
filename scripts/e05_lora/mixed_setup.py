"""Content-bound 0.18 agent input; accept Kaggle's automatically extracted ZIP."""
import hashlib
import json
from pathlib import Path
import zipfile

BASELINE_FILES = {
    'agent.yaml': '680799291cc7d156d06fb7bfb5577f683ccc0d555b00e8ddb662d577f9bfa5e4',
    'prompts/system.md': 'ee7425dc2fcdb5bfb15b08f1c4c780c6e89affd2aad5e7eac3a08b98b548b6fd',
    'configs/sampling.yaml': '571a934e89911734927533f1d36cbcc7b8d493592febe63b217e911cf7ed4926',
    'eval_config.yaml': '916cf6cb34a6cc3de39837fa72cac681599b9ac2a3ee0b893adadfd36474c531',
}
RESERVED_VALIDATION_REPOS = (
    'astanin/python-tabulate', 'destag/at-date', 'ivankorobkov/python-inject',
    'kit-iai/pywatts', 'lark-parser/lark', 'turbo87/utm',
)


def stage_baseline(source, destination):
    source, destination = Path(source), Path(destination)
    if (source.resolve() == destination.resolve() or source.is_symlink()
            or (source.is_dir() and source.resolve() in destination.resolve().parents)):
        raise ValueError('Refusing to overwrite or follow a baseline input link')
    if source.is_dir():
        contents = {}
        for name in BASELINE_FILES:
            path = source / name
            if any(p.is_symlink() for p in (path, *path.parents)) or not path.is_file():
                raise ValueError(f'Approved 0.18 baseline missing or linked: {name}; select its agent.yaml directory')
            contents[name] = path.read_bytes()
    elif source.is_file() and zipfile.is_zipfile(source):
        with zipfile.ZipFile(source) as archive:
            names = archive.namelist()
            if len(names) != 4 or set(names) != set(BASELINE_FILES) or archive.testzip():
                raise ValueError('Expected the original four-file 0.18 baseline ZIP')
            contents = {name: archive.read(name) for name in BASELINE_FILES}
    else:
        raise ValueError('Set BASELINE_SOURCE to the uploaded 0.18 ZIP or its extracted agent.yaml directory')
    actual = {name: hashlib.sha256(content).hexdigest() for name, content in contents.items()}
    if actual != BASELINE_FILES:
        changed = [name for name in actual if actual[name] != BASELINE_FILES[name]]
        raise ValueError(f'Input differs from approved 0.18 baseline: {changed}')
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(destination, 'w', zipfile.ZIP_DEFLATED) as archive:
        for name, content in contents.items():
            info = zipfile.ZipInfo(name, (2026, 7, 1, 0, 0, 0))
            archive.writestr(info, content, compress_type=zipfile.ZIP_DEFLATED)
    content_hash = hashlib.sha256(json.dumps(actual, sort_keys=True).encode()).hexdigest()
    return {'source': str(source), 'files': actual, 'content_sha256': content_hash,
            'zip_sha256': hashlib.sha256(destination.read_bytes()).hexdigest()}


def locate_resume(source):
    source = Path(source)
    if source.is_file() and source.name == 'resume_state.pt':
        return source
    matches = sorted(source.rglob('resume_state.pt')) if source.is_dir() else []
    if len(matches) != 1:
        raise ValueError('RESUME_FROM must identify exactly one resume_state.pt; select latest/ explicitly')
    return matches[0]
