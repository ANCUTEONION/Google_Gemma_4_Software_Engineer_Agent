"""Package only the byte-verified 0.18 agent, without editing its instructions."""
from pathlib import Path

from mixed_setup import stage_baseline
from package_submission import build_submission as build_checked_submission


def build_submission(baseline_source, adapter_dir, out_zip, report_path=None):
    out_zip = Path(out_zip)
    staged = out_zip.parent / 'approved_018_baseline.zip'
    identity = stage_baseline(baseline_source, staged)
    report = build_checked_submission(staged, adapter_dir, out_zip, report_path,
                                     expected_baseline_sha256=identity['zip_sha256'])
    report['approved_baseline_content_sha256'] = identity['content_sha256']
    if report_path is not None:
        import json
        Path(report_path).write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return report
