# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

"""Exercise the daily job without network access or a GitHub token."""

import json
import re
from datetime import datetime, timezone

import pytest

from tools import engine_release_discovery as watch

SINCE = datetime(2026, 12, 10, tzinfo=timezone.utc)
SOURCE = {"author": "Qwen", "known_types": ["qwen3"]}
SETTINGS = {"engines": {"vllm": "0.35.0"}, "families": {"Qwen": SOURCE}, "trackers": {}}


def checkpoint(name, kind="qwen4_moe", day=12):
    return {
        "id": f"Qwen/{name}", "sha": "a" * 40,
        "createdAt": f"2026-12-{day:02d}T00:00:00Z",
        "config": {"model_type": kind, "architectures": ["Qwen4MoeForConditionalGeneration"]},
        "pipeline_tag": "image-text-to-text",
    }


def test_first_architecture_across_pages(monkeypatch):
    pages = [
        [checkpoint("Qwen4-FP8", day=15), checkpoint("Qwen3-AWQ", "qwen3")],
        [checkpoint("Qwen4", day=1), checkpoint("Qwen3", "qwen3", 1)],
    ]
    monkeypatch.setattr(watch, "hub_pages", lambda *_: pages)
    result, = watch.models("Qwen", SOURCE)
    assert result.key == "model:qwen:qwen4_moe"
    assert "Qwen/Qwen4/blob/" + "a" * 40 in result.evidence
    assert "FP8" not in result.evidence


def test_filter_non_generation_models_and_untrusted_metadata(monkeypatch):
    row = checkpoint("Qwen4")
    rows = [
        dict(row, id="someone/Qwen4"), dict(row, id="Qwen/Qwen4](url)"),
        dict(row, sha="main"), dict(row, config=None), checkpoint("Qwen4", "x\n@all"),
        dict(row, pipeline_tag="image-generation"), checkpoint("unrelated"),
    ]
    monkeypatch.setattr(watch, "hub_pages", lambda *_: [rows])
    assert not list(watch.models("Qwen", SOURCE))


def test_stable_releases_and_evidence(monkeypatch):
    def api(path, *, pages=False):
        if "/git/trees/" in path:
            ref = path.split("/trees/")[1].split("?")[0]
            assert ref in {"v0.35.0", "v0.36.0"}
            return {"truncated": False, "tree": [
                dict(type="blob", path="vllm/v1/core/kv_cache_utils.py", sha=ref),
                dict(type="blob", path="vllm/v1/core/scheduler.py", sha="unchanged"),
                dict(type="blob", path="vllm/models/other/kv_cache.py", sha=ref),
                dict(type="blob", path="tests/model_runner.py", sha=ref)]}
        assert pages
        base = dict(draft=False, prerelease=False, published_at="2026-12-11T01:00:00Z")
        return [dict(base, tag_name="v0.36.0rc0", prerelease=True)] * 100 + [
            dict(base, tag_name=tag) for tag in
                ["v0.9.9", "v0.35.0", "v0.35.0.post1", "v0.36.0rc1", "v0.36.0"]] + [
            dict(base, tag_name="v0.37.0", draft=True),
            dict(base, tag_name="v0.38.0", prerelease=True),
            dict(base, tag_name="v0.39.0", published_at="2026-12-01T00:00:00Z")]

    monkeypatch.setattr(watch, "gh", api)
    post, stable = watch.releases("vllm", "0.35.0", SINCE)
    assert post.key.endswith("v0.35.0.post1")
    plan = watch.checklist(stable, SETTINGS)
    assert "kv_cache_utils.py" in plan and "native_block_pool.py" in plan
    assert "- [ ]" in plan and "scheduler.py" not in plan and "tests/" not in plan
    assert "other/kv_cache" not in plan
    assert not re.search(stable.match, "support vLLM v0.36.0rc1")


class Tracker:
    def __init__(self):
        self.issues = []
        self.comments = []
        self.writes = []
        self.interrupt = False

    def __call__(self, path, *, pages=False, method="GET", **data):
        if method == "GET":
            if path.endswith("/comments/11"):
                return self.comments[-1]
            assert pages
            return self.comments if "/comments?" in path else self.issues
        item = dict(data, user={"login": watch.BOT}, state="open")
        if path == watch.ISSUES:
            assert method == "POST"
            item["number"] = len(self.issues) + 1
            self.issues.append(item)
        elif method == "POST":
            if self.interrupt:
                raise TimeoutError
            item["id"] = 11
            self.comments.append(item)
        else:
            assert path == watch.ISSUES + "/comments/11" and method == "PATCH"
            self.comments[-1].update(data)
        self.writes.append((method, path))
        return item


@pytest.fixture
def tracker(monkeypatch):
    api = Tracker()
    monkeypatch.setattr(watch, "gh", api)
    monkeypatch.setattr(watch, "sources", lambda *_: {"vllm/model_executor/models/qwen4_moe.py": "a"})
    monkeypatch.setattr(watch, "hub_pages", lambda *_: [[checkpoint("Qwen4")]])
    change, = watch.models("Qwen", SOURCE)
    return api, change


def test_repeated_runs_and_interrupted_creation(tracker):
    api, change = tracker
    api.interrupt = True
    with pytest.raises(TimeoutError):
        watch.sync(SETTINGS, [change], True)
    api.interrupt = False
    watch.sync(SETTINGS, [change], True)
    watch.sync(SETTINGS, [change], True)
    assert len(api.writes) == 2
    assert len(api.issues) == len(api.comments) == 1
    assert "mermaid" in api.issues[0]["body"] and "- [ ]" not in api.issues[0]["body"]
    assert "QSA" in api.comments[0]["body"]
    assert "vllm/blob/main/vllm/model_executor/models/qwen4_moe.py" in api.comments[0]["body"]


def test_shared_issue_preserves_progress_and_other_comments(tracker):
    api, first = tracker
    second = watch.Change("model:qwen:qwen4_exp", "Qwen4 Exp", "New evidence", "qwen4_exp")
    api.issues.append(dict(number=629, user={"login": "owner"}, body="original",
                           title="Feature request: QSA", state="open"))
    manual = dict(id=3, user={"login": "owner"}, body=watch.PLAN)
    api.comments.append(manual)
    config = dict(SETTINGS, trackers={first.key: 629, second.key: 629})
    watch.sync(config, [first], True)
    api.comments[1]["body"] = api.comments[1]["body"].replace("[ ]", "[x]", 1)
    before = api.comments[1]["body"]
    watch.sync(config, [first, second], True)
    assert api.writes == [("POST", watch.ISSUES + "/629/comments"),
                          ("PATCH", watch.ISSUES + "/comments/11")]
    assert api.comments[1]["body"].startswith(before)
    assert api.comments[1]["body"].count("New evidence") == 1
    assert api.issues[0]["body"] == "original" and manual["body"] == watch.PLAN


def test_preview_closed_issue_and_pr(tracker, capsys):
    api, change = tracker
    watch.sync(SETTINGS, [change], False)
    assert change.title in capsys.readouterr().out and not api.writes
    api.issues.append(dict(number=1, user={"login": "owner"}, body="", state="closed",
                           title="Feature request: support Qwen4 MoE"))
    watch.sync(SETTINGS, [change], True)
    assert not api.writes
    api.issues[0]["pull_request"] = {}
    watch.sync(SETTINGS, [change], True)
    assert len(api.issues) == 2


@pytest.mark.parametrize("event, repo, publish", [
    ("workflow_dispatch", watch.REPO, False),
    ("schedule", "some/fork", False),
    ("schedule", watch.REPO, True),
])
def test_manual_runs_never_publish(monkeypatch, event, repo, publish):
    monkeypatch.setenv("GITHUB_EVENT_NAME", event)
    monkeypatch.setenv("GITHUB_REPOSITORY", repo)
    settings = json.loads(watch.CONFIG.read_text())
    seen = []
    monkeypatch.setattr(watch, "releases", lambda engine, *_: [engine])
    monkeypatch.setattr(watch, "models", lambda family, *_: [family])
    monkeypatch.setattr(watch, "sync", lambda config, changes, publish: seen.append((changes, publish)))
    watch.main()
    assert seen == [([*settings["engines"], *settings["families"]], publish)]


def test_ambiguous_title_only_blocks_that_architecture(tracker, monkeypatch):
    api, change = tracker
    for n in (1, 2):
        api.issues.append(dict(number=n, user={"login": "owner"}, body="", state="open",
                               title="Feature request: support Qwen4 MoE"))
    dense = checkpoint("Qwen4-Dense", "qwen4")
    sparse = checkpoint("Qwen4-MoE")
    monkeypatch.setattr(watch, "hub_pages", lambda *_: [[dense, sparse]])
    other, _ = watch.models("Qwen", SOURCE)
    with pytest.raises(ValueError, match="trackers"):
        watch.sync(SETTINGS, [change, other], True)
    assert [i["title"] for i in api.issues[2:]] == [other.title]
    api.issues[-1]["title"] = "Feature request: Qwen4 MoE"
    assert watch.target(change, {3: api.issues[-1]}, {}) is None


def test_one_unavailable_source_does_not_block_other_feeds(monkeypatch, tmp_path):
    def fetch(family, *_):
        if family == "GLM":
            raise TimeoutError
        yield family

    seen = []
    monkeypatch.setattr(watch, "releases", lambda *_: [])
    monkeypatch.setattr(watch, "models", fetch)
    path = tmp_path / "watch.json"
    families = {"Qwen": "Qwen", "GLM": "zai-org", "Gemma": "google"}
    path.write_text(json.dumps(dict(SETTINGS, families=families)))
    monkeypatch.setattr(watch, "CONFIG", path)
    monkeypatch.setattr(watch, "sync", lambda _, changes, publish: seen.extend(changes))
    with pytest.raises(RuntimeError, match="GLM"):
        watch.main()
    assert seen == ["Qwen", "Gemma"]
