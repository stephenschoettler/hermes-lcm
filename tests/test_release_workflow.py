import re
from datetime import date
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
RELEASE_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "release.yml"
CANDIDATE_VERSION = "1.0.0-rc.2"
RELEASE_VERSION = "1.0.0-rc.1"
RELEASE_NOTES = REPO_ROOT / ".github" / "release-notes" / f"v{RELEASE_VERSION}.md"
CANDIDATE_NOTES = REPO_ROOT / ".github" / "release-notes" / f"v{CANDIDATE_VERSION}.md"


def test_release_workflow_requires_curated_tag_specific_notes():
    workflow = RELEASE_WORKFLOW.read_text(encoding="utf-8")

    assert 'NOTES_FILE=".github/release-notes/${GITHUB_REF_NAME}.md"' in workflow
    assert 'body_path: .github/release-notes/${{ github.ref_name }}.md' in workflow
    assert "generate_release_notes: false" in workflow
    assert "git log --pretty" not in workflow


def test_release_workflow_marks_rc_tags_as_prereleases_not_latest():
    workflow = RELEASE_WORKFLOW.read_text(encoding="utf-8")

    assert "prerelease: ${{ contains(github.ref_name, '-') }}" in workflow
    assert "make_latest: ${{ contains(github.ref_name, '-') && 'false' || 'true' }}" in workflow
    assert "draft: false" in workflow


def test_release_candidate_identity_surfaces_are_synchronized():
    manifest = (REPO_ROOT / "plugin.yaml").read_text(encoding="utf-8")
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    operator_guide = (REPO_ROOT / "docs" / "operator-guide.md").read_text(
        encoding="utf-8"
    )
    changelog = (REPO_ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    bug_report = (
        REPO_ROOT / ".github" / "ISSUE_TEMPLATE" / "bug_report.yml"
    ).read_text(encoding="utf-8")

    assert f"version: {CANDIDATE_VERSION}" in manifest
    assert f"hermes-lcm v{CANDIDATE_VERSION} (15 tools)" in readme
    assert f"hermes-lcm v{CANDIDATE_VERSION} (15 tools)" in operator_guide
    assert f"`plugin_version: {CANDIDATE_VERSION}`" in operator_guide
    entry = re.search(
        rf"^## v{re.escape(CANDIDATE_VERSION)} - (\d{{4}}-\d{{2}}-\d{{2}})$",
        changelog,
        re.M,
    )
    assert entry is not None
    date.fromisoformat(entry[1])
    assert f"v{CANDIDATE_VERSION}, main, or commit SHA" in bug_report


def test_rc2_has_curated_notes_and_stock_host_scope():
    notes = CANDIDATE_NOTES.read_text(encoding="utf-8")

    assert notes.startswith(f"# hermes-lcm v{CANDIDATE_VERSION}\n")
    for heading in ("Highlights", "Changes", "Contributors"):
        assert f"\n## {heading}\n" in notes
    for reference in ("#728", "#729", "#730", "#734", "#735"):
        assert reference in notes
    assert "stock Hermes `v0.23.6`" in notes
    assert "stock Hermes `v1.0.0`" in notes
    assert "unmarked summaries" in notes


def test_upgrade_guide_requires_sqlite_safe_backup_semantics():
    operator_guide = " ".join(
        (REPO_ROOT / "docs" / "operator-guide.md")
        .read_text(encoding="utf-8")
        .split()
    )

    assert "the only supported online backup path" in operator_guide
    assert "stop Hermes and every other process that can write the database" in operator_guide
    assert "`lcm.db-wal` and `lcm.db-shm`" in operator_guide
    assert "one quiescent snapshot" in operator_guide


def test_upgrade_guide_covers_stable_and_prerelease_paths():
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    operator_guide = " ".join(
        (REPO_ROOT / "docs" / "operator-guide.md")
        .read_text(encoding="utf-8")
        .split()
    )

    assert "## Upgrade from v0.20.0 or v0.21.0-rc2 to v1.0.0-rc.1" in operator_guide
    assert (
        "A database created by either v0.20.0 or v0.21.0-rc2 opens in place"
        in operator_guide
    )
    assert (
        "For rollback to either v0.20.0 or v0.21.0-rc2, restore the pre-upgrade "
        "backup" in operator_guide
    )
    assert (
        "docs/operator-guide.md#upgrade-from-v0200-or-v0210-rc2-to-v100-rc1"
        in readme
    )


def test_preanswer_guide_discloses_inherited_embedding_provider_behavior():
    operator_guide = " ".join(
        (REPO_ROOT / "docs" / "operator-guide.md")
        .read_text(encoding="utf-8")
        .split()
    )

    assert "may call `lcm_recall`" in operator_guide
    assert "may send the current question to that provider" in operator_guide
    assert "Disabling the selective compiler does not prevent" in operator_guide
    assert "Pre-answer evidence alone remains provider-free." not in operator_guide


def test_release_candidate_notes_cover_only_the_merged_release_scope():
    notes = RELEASE_NOTES.read_text(encoding="utf-8")

    assert notes.startswith(f"# hermes-lcm v{RELEASE_VERSION}\n")
    assert "#526" in notes
    assert "#557" in notes
    assert "#570" in notes
    assert "c368323" in notes
    assert "## Highlights" in notes
    assert "## Changes" in notes
    assert "## Contributors" in notes
    assert "release candidate" in notes.lower()
    assert "disabled by default" in notes
    assert "rollback-journal" in notes
    assert len(notes.splitlines()) <= 60
