# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

"""Exercise the daily job without network access or a GitHub token."""

import json
import re
from datetime import datetime, timezone
from pathlib import Path

import pytest

from tools import engine_release_discovery as watch, engine_release_draft as draft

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


def test_numeric_variants_stay_separate(monkeypatch):
    rows = [checkpoint("Qwen4", "qwen4"), checkpoint("Qwen4.5", "qwen4_5"),
            checkpoint("Qwen4-MoE", "qwen4_moe")]
    monkeypatch.setattr(watch, "hub_pages", lambda *_: [rows])
    base, newer, moe = watch.models("Qwen", SOURCE)
    for sep in ("-", ".", "_", " "):
        item = dict(number=1, title=f"Feature request: support Qwen4{sep}5",
                    user={"login": "owner"}, body="")
        assert watch.target(base, {1: item}, {}) is None
        assert watch.target(newer, {1: item}, {}) == 1
    for size in ("-32B", " 1.5B", "-35B-A3B", "-5.5B", " 5.5B", "_5.5B"):
        for suffix in ("", "-4bit", "-2507", "_4bit", "-FP8", " 4-bit"):
            for model, yes, no in (("Qwen4", base, newer), ("Qwen4.5", newer, base)):
                item["title"] = f"Feature request: support {model}{size}{suffix}"
                assert watch.target(yes, {1: item}, {}) == 1
                assert watch.target(no, {1: item}, {}) is None
    item["title"] = "Support Qwen4.35B.A3.5B.MoE"
    assert [c for c in (base, newer, moe) if watch.target(c, {1: item}, {})] == [moe]
    for suffix in (".32B", "-32B-2507", "_32B_4bit", "-5.5B-FP8", ".32B.2507"):
        for model, expected in (("Qwen4", base), ("Qwen4.5", newer), ("Qwen4-MoE", moe)):
            for end in (": inference", ", KV", " (vLLM)", "?", "."):
                item["title"] = f"Support {model}{suffix}{end}"
                hits = [c for c in (base, newer, moe) if watch.target(c, {1: item}, {})]
                assert hits == [expected]
    for sep in ("-", " ", "_"):
        for size in ("32B", "5.5B", "35B-A3B"):
            for quant in ("", "4bit", "4-bit", "4 bit", "4_bit", "FP8", "INT4", "2507"):
                for parts in (("Qwen4", size, quant, "MoE"), ("Qwen4", "MoE", size, quant)):
                    item["title"] = "Feature request: support " + sep.join(filter(None, parts))
                    assert watch.target(moe, {1: item}, {}) == 1
                    assert watch.target(base, {1: item}, {}) is None
                    assert watch.target(newer, {1: item}, {}) is None


def test_only_fresh_patch_release_is_offered_once(tracker, monkeypatch, tmp_path):
    api, _ = tracker
    output = tmp_path / "outputs"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    monkeypatch.setattr(watch, "engine_plan", lambda *_: ["Check bounds"])
    change = watch.Change("engine:vllm:v0.35.1", "vLLM patch", "v0.35.1", "v0.35.1")
    for publish in (False, True, True):
        watch.sync(SETTINGS, [change], publish)
    assert output.read_text() == "target=vllm:v0.35.1:1\n"
    assert len(api.writes) == 2


def test_only_small_complete_engine_diffs_reach_codex(monkeypatch):
    file = dict(filename="vllm/v1/core/block_pool.py", status="modified", changes=8, patch="-a\n+b")
    monkeypatch.setattr(draft, "gh", lambda *_: dict(status="ahead", files=[file]))
    assert draft.small_diff("vllm", "0.35.0", "v0.35.1") == {file["filename"]: file["patch"]}
    assert draft.small_diff("vllm", "0.35.0", "v0.36.0") is None
    for bad in (dict(changes=121), dict(filename="setup.py"), dict(patch=None), dict(status="renamed")):
        original = file.copy()
        file.update(bad)
        assert draft.small_diff("vllm", "0.35.0", "v0.35.1") is None
        file.update(original)


def test_draft_scope_and_cpu_verification(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    adapter = Path("kvcached/integration/vllm/adapter.py")
    test = Path("tests/test_vllm_adapter.py")
    manifest = Path("tests/manifests/cpu.txt")
    for path in (adapter, test, manifest):
        path.parent.mkdir(parents=True, exist_ok=True)
    adapter.write_text("def count(): return 1\n")
    test.write_text("import runpy\n\ndef test_count():\n    assert True\n")
    manifest.write_text(test.as_posix() + "\n")
    edit = dict(path=adapter.as_posix(), before="return 1", after="return 2")
    check = dict(path=test.as_posix(), before="assert True",
                 after='assert runpy.run_path("kvcached/integration/vllm/adapter.py")["count"]() == 2')
    for bad in ([edit], [check], [dict(edit, path=".github/workflows/run.yml"), check],
                [dict(edit, before="wrong"), check], [dict(edit, after="pass\n" * 81), check]):
        with pytest.raises(ValueError):
            draft.candidate("vllm", json.dumps(dict(edits=bad)))
    changes = draft.candidate("vllm", json.dumps(dict(edits=[edit, check])))
    assert "return 1" in adapter.read_text()
    with pytest.raises(ValueError, match="did not expose"):
        draft.verify({**changes, test.as_posix(): test.read_text() + "# unrelated\n"})
    assert "return 1" in adapter.read_text()
    draft.verify(changes)
    assert "return 2" in adapter.read_text()


def test_publisher_only_creates_fresh_draft_on_tested_base(monkeypatch):
    writes = []
    head = {"sha": "stale"}
    refs = [{"ref": "refs/heads/bot/compat-vllm-v0.35.10"}]

    def api(path, method="GET", **data):
        if method == "POST":
            writes.append((path, data))
            if path.endswith("/refs"):
                refs.append({"ref": data["ref"]})
            return {"sha": "new"}
        if "/git/ref/" in path:
            return {"object": head}
        if "/issues/" in path:
            return {"state": "open"}
        if "/git/commits/" in path:
            return {"tree": {"sha": "tree"}}
        if "/pulls?" in path:
            return []
        return refs

    monkeypatch.setenv("GITHUB_REF_NAME", "main")
    monkeypatch.setenv("GITHUB_SHA", "base")
    monkeypatch.setattr(draft, "gh", api)
    args = ("vllm", "v0.35.1", "123", {"kvcached/integration/vllm/patches.py": "pass\n"})
    with pytest.raises(ValueError, match="Base changed"):
        draft.publish(*args)
    assert not writes
    head["sha"] = "base"
    draft.publish(*args)
    draft.publish(*args)
    assert len(writes) == 4
    assert writes[-1][0].endswith("/pulls")
    assert writes[-1][1]["draft"] and writes[-1][1]["base"] == "main"
    assert "#123" in writes[-1][1]["body"]
