"""Status-report regressions using temporary fixtures, never experiment outputs."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run as cli
from common import write_json, write_jsonl


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    package = tmp_path / 'work_packages' / 's341418'
    package.mkdir(parents=True)
    monkeypatch.setattr(cli, 'PACKAGE', package)
    monkeypatch.setattr(cli, 'REPOSITORY', tmp_path)
    monkeypatch.setattr(cli, 'run_dir', lambda size: package / 'runs' / size)
    return tmp_path, package


def test_current_schedule_and_owner_notes_survive_refresh(workspace):
    repository, package = workspace
    plan = repository / 'PROJECT_PLAN.md'
    plan.write_text('- **Individual packages due:** **22 December 2026**\n'
                    '- **Recovery window for required fixes:** **25–27 December 2026**\n'
                    '- **Final deadline for the complete project:** **30 December 2026**\n')
    before = 'Owner introduction\n'
    after = '\n\n## Owner notes\n- [ ] Personally review the results.\n'
    path = package / 'status.md'
    path.write_text(before + cli.STATUS_BEGIN + '\nOld snapshot\n' + cli.STATUS_END + after)
    cli.refresh_status()
    text = path.read_text()
    assert text.startswith(before + cli.STATUS_BEGIN)
    assert text.endswith(after)
    assert '**30 December 2026**' in text and 'Old snapshot' not in text
    plan.write_text(plan.read_text().replace('30 December 2026', '31 December 2026'))
    cli.refresh_status()
    text = path.read_text()
    assert '**31 December 2026**' in text and '**30 December 2026**' not in text
    assert text.endswith(after) and text.count(cli.STATUS_BEGIN) == 1


def test_latest_acceptance_is_not_hidden_by_status_or_older_success(workspace):
    _, package = workspace
    write_jsonl(package / 'logs' / 'commands.jsonl', [
        {'time': 'earlier', 'argv': ['check', '--stage', 'complete'], 'status': 'succeeded'},
        {'time': 'later', 'argv': ['check', '--stage', 'complete'], 'status': 'failed',
         'error': 'Missing checkpoint fixture'},
        {'time': 'latest', 'argv': ['status'], 'status': 'succeeded'},
    ])
    cli.refresh_status()
    text = (package / 'status.md').read_text()
    acceptance = text.split('## Latest recorded full acceptance check')[1].split('## Latest command')[0]
    assert '"status": "failed"' in acceptance and 'Missing checkpoint fixture' in acceptance
    assert '"time": "earlier"' not in acceptance
    assert '"argv": ["status"]' in text.split('## Latest command')[1]


def test_status_counts_expose_duplicate_pairs_and_missing_checkpoints(workspace):
    _, package = workspace
    directory = package / 'runs' / 'small'
    write_json(directory / 'config.json', {'status': 'trained',
               'selected_checkpoint': 'checkpoints/best',
               'checkpoint_weights_sha256': {'model.safetensors': 'fixture-only'}})
    write_json(directory / 'metrics.json', {'status': 'complete', 'n_test': 819})
    rows = [{'id': str(i)} for i in range(819)]
    write_jsonl(directory / 'predictions.jsonl', rows)
    write_jsonl(directory / 'per_example_scores.jsonl', rows)
    pairs = [{'dialogue_id': str(i // 3), 'pair_index': i % 3} for i in range(60)]
    pairs[-1] = pairs[-2]
    write_jsonl(directory / 'stress_scores.jsonl', pairs)
    cli.refresh_status()
    text = (package / 'status.md').read_text()
    assert 'trained; checkpoint missing locally' in text
    assert 'complete; 819 predictions / 819 scores' in text
    assert '60 rows / 59 unique pairs (expected 60)' in text
    write_jsonl(directory / 'per_example_scores.jsonl', rows[:-1])
    cli.refresh_status()
    assert 'incomplete; 819 predictions / 818 scores' in (package / 'status.md').read_text()


def test_unmarked_owner_notes_are_retained(workspace):
    _, package = workspace
    path = package / 'status.md'
    notes = '# Existing notes\nMy actual review and blockers.\n'
    path.write_text(notes)
    cli.refresh_status()
    cli.refresh_status()
    assert path.read_text().endswith(notes)
    assert path.read_text().count(cli.STATUS_BEGIN) == 1


def test_missing_plan_and_runs_do_not_claim_completion(workspace):
    _, package = workspace
    cli.refresh_status()
    text = (package / 'status.md').read_text()
    assert 'Schedule unavailable here' in text
    assert 'No full acceptance outcome recorded.' in text
    assert text.count('incomplete; 0 predictions / 0 scores') == 2
    assert '12 December' not in text and 'Eight-hour' not in text


@pytest.mark.parametrize('content', [
    cli.STATUS_BEGIN,
    cli.STATUS_END,
    cli.STATUS_END + cli.STATUS_BEGIN,
    cli.STATUS_BEGIN + cli.STATUS_BEGIN + cli.STATUS_END,
])
def test_malformed_markers_do_not_overwrite_notes(workspace, content):
    _, package = workspace
    path = package / 'status.md'
    path.write_text(content)
    with pytest.raises(ValueError, match='Malformed status markers'):
        cli.refresh_status()
    assert path.read_text() == content
