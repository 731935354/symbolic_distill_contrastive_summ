"""Download public, revision-pinned assets; never fetch student training outputs."""
from __future__ import annotations
import argparse
import subprocess
from common import PACKAGE, MODELS, read_json, write_json, sha256

SOURCES = {
    'AlignScore': ('https://github.com/yuh-zha/AlignScore.git', 'a0936d5afee642a46b22f6c02a163478447aa493'),
    'UniEval': ('https://github.com/maszhongming/UniEval.git', 'd33e7b6cfebe97b2bafe435adbd818230d5a416a'),
}
ASSETS = {**MODELS, 'roberta': 'FacebookAI/roberta-base',
          'unieval': 'MingZhong/unieval-sum', 'alignscore': 'yzha/AlignScore'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets', nargs='+', choices=list(ASSETS), default=list(ASSETS))
    parser.add_argument('--source-only', action='store_true')
    args = parser.parse_args()
    lock_path = PACKAGE / 'assets.lock.json'
    lock = read_json(lock_path) if lock_path.exists() else {'sources': {}, 'models': {}}
    for name, (url, revision) in SOURCES.items():
        target = PACKAGE / 'external' / name
        if not target.exists():
            subprocess.run(['git', 'clone', url, str(target)], check=True)
        subprocess.run(['git', '-C', str(target), 'checkout', '--detach', revision], check=True)
        actual = subprocess.check_output(['git', '-C', str(target), 'rev-parse', 'HEAD'], text=True).strip()
        if actual != revision:
            raise RuntimeError(f'{name} revision mismatch')
        lock['sources'][name] = {'url': url, 'revision': revision}
    write_json(lock_path, lock)
    if args.source_only:
        return
    from huggingface_hub import HfApi, snapshot_download, hf_hub_download
    api = HfApi()
    for name in args.assets:
        repo = ASSETS[name]
        previous = lock['models'].get(name)
        revision = previous['revision'] if previous else api.model_info(repo).sha
        entry = {'repo_id': repo, 'revision': revision}
        if name == 'alignscore':
            path = hf_hub_download(repo, 'AlignScore-base.ckpt', revision=revision,
                                   local_dir=PACKAGE / 'assets' / name)
            entry['checkpoint_sha256'] = sha256(path)
        else:
            files = api.list_repo_files(repo, revision=revision)
            weight = 'model.safetensors' if 'model.safetensors' in files else 'pytorch_model.bin'
            if weight not in files:
                raise RuntimeError(f'{repo}: inspect sharded model before downloading')
            snapshot_download(repo, revision=revision, local_dir=PACKAGE / 'assets' / name,
                              allow_patterns=['*.json', '*.model', '*.txt', 'merges.txt', weight],
                              max_workers=4)
            entry['weight_file'] = weight
            entry['weight_sha256'] = sha256(PACKAGE / 'assets' / name / weight)
        lock['models'][name] = entry
        write_json(lock_path, lock)
        print(f'{name}: pinned and downloaded {repo}@{revision}', flush=True)


if __name__ == '__main__':
    main()
