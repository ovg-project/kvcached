# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""Daily compatibility intake. Run with Python and gh to preview without publishing."""

from __future__ import annotations

import json
import os
import re
import subprocess
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlencode, urlsplit
from urllib.request import urlopen

REPO = "ovg-project/kvcached"
ENGINES = {"vllm": "vllm-project/vllm", "sglang": "sgl-project/sglang"}
NAMES = {"vllm": "vLLM", "sglang": "SGLang"}
VERSION = r"(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)(?:\.post(0|[1-9]\d*))?"
CONFIG = Path(__file__).resolve().parents[1] / ".github" / "compat-watch.json"
ISSUES = f"repos/{REPO}/issues"
BOT = "github-actions[bot]"
PLAN = "<!-- kvcached:implementation-plan -->"


def gh(path, *, pages=False, method="GET", **payload):
    args = ["gh", "api", path, "--method", method]
    if pages:
        args += ["--paginate", "--slurp"]
    if payload:
        args += ["--input", "-"]
    result = subprocess.run(args, input=json.dumps(payload) if payload else None,
                            encoding="utf-8", stdout=subprocess.PIPE, check=True, timeout=90)
    data = json.loads(result.stdout)
    return [item for page in data for item in page] if pages else data


def timestamp(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def version(tag):
    match = re.fullmatch(VERSION, tag.removeprefix("v"))
    if not match:
        raise ValueError(f"Expected a stable version: {tag}")
    return tuple(int(part) if part is not None else -1 for part in match.groups())


@dataclass(frozen=True)
class Change:
    key: str
    title: str
    evidence: str
    match: str


def releases(engine, floor, since):
    """Use published stable tags only. A post release follows its base version."""
    repo = ENGINES[engine]
    minimum = version(floor)
    rows = gh(f"repos/{repo}/releases?per_page=100", pages=True)
    for row in rows:
        tag = row["tag_name"]
        if (row["draft"] or row["prerelease"] or not re.fullmatch("v" + VERSION, tag)
                or version(tag) <= minimum or timestamp(row["published_at"]) < since):
            continue
        name = NAMES[engine]
        yield Change(f"engine:{engine}:{tag}", f"Feature request: support {name} {tag}",
                     f"[{name} {tag}](https://github.com/{repo}/releases/tag/{tag})",
                     rf"\b{engine}\b.{{0,20}}?(?<![\w.])v?{re.escape(tag[1:])}(?![\w.])")


def hub_pages(family, author):
    params = {"author": author, "search": family, "sort": "createdAt", "direction": -1,
              "limit": 100, "expand[]": ["config", "createdAt", "pipeline_tag", "sha"]}
    url = "https://huggingface.co/api/models?" + urlencode(params, doseq=True)
    while url:
        parts = urlsplit(url)
        if (parts.scheme, parts.netloc, parts.path) != ("https", "huggingface.co", "/api/models"):
            raise ValueError("Unexpected model index URL")
        with urlopen(url, timeout=25) as response:
            rows = json.load(response)
            link = re.search(r'<([^>]+)>;\s*rel="next"', response.headers.get("Link", ""))
        yield rows
        url = link[1] if link else ""


def models(family, source):
    """Public visibility can lag repository creation. Compare types, not timestamps."""
    author = source["author"]
    known = set(source["known_types"])
    first: dict[str, tuple[datetime, str, str, str]] = {}
    for rows in hub_pages(family, author):
        for row in rows:
            model = row["id"]
            if (not re.fullmatch(re.escape(author) + r"/[A-Za-z0-9_.-]+", model)
                    or not model.split("/")[1].lower().startswith(family.lower())
                    or row.get("pipeline_tag") not in {"text-generation", "image-text-to-text",
                                                        "any-to-any"}):
                continue
            cfg = row.get("config") or {}
            kind = cfg.get("model_type") or ""
            classes = cfg.get("architectures") or []
            if (not re.fullmatch(r"[a-z0-9_]+", kind) or kind in known or not classes
                    or not re.fullmatch(r"\w+For(?:CausalLM|ConditionalGeneration)", classes[0])
                    or not re.fullmatch("[0-9a-f]{40}", row.get("sha") or "")):
                continue
            date = timestamp(row["createdAt"])
            if kind not in first or (date, model) < first[kind][:2]:
                first[kind] = (date, model, row["sha"], classes[0])
    for kind, (_, model, sha, arch) in first.items():
        ref = f"https://huggingface.co/{model}/blob/{sha}/config.json"
        label = re.sub(r"(?<=[a-z])(?=\d)", "_", kind)
        pattern = r"(?<![a-z0-9])" + r"[ ._-]*".join(label.split("_")) + r"(?![a-z0-9_])"
        pattern += r"(?! *(?:moe|exp|vl|next|lite|dense|omni|assistant|unified)\b| +\d)"
        yield Change(f"model:{family.lower()}:{kind}",
                     f"Feature request: elastic KV support for {family} ({kind})",
                     f"[{model}]({ref}) declares `{arch}` (`{kind}`).", pattern)


# Each probe pairs an upstream change with a KVCached entry point to inspect.
PROBES = {
    "vllm": [
        (r"^vllm/v1/core/(kv_cache|block_pool)", "native_block_pool.py",
         "Match logical block IDs, physical page strides and prefix ownership."),
        (r"^vllm/v1/worker/(?:gpu/)?(?:gpu_)?model_runner\.py", "model_runner_v2.py",
         "Check runner allocation, view strides, scales and per-stage layer ownership."),
        (r"^vllm/v1/core/sched/.*scheduler", "patches.py",
         "Trace admission, rollback on a capacity miss and retry across ranks."),
    ],
    "sglang": [
        (r"/mem_cache/(memory_pool|allocator|radix_cache)", "patches.py",
         "Compare the native pool layout, free groups and prefix eviction with managed storage."),
        (r"/managers/(scheduler|schedule_batch)\.py", "scheduler/prefill_transaction.py",
         "Check batch selection and failure cleanup when one rank runs out of pages."),
        (r"/model_executor/model_runner", "patches.py",
         "Verify pool construction, model layer ranges and handoff to the allocator."),
    ],
}


def adapter(engine, path="patches.py"):
    return f"`kvcached/integration/{engine}/{path}`"


@lru_cache(maxsize=8)
def sources(engine, ref):
    """Compare file IDs, since the GitHub compare endpoint caps its file list."""
    root = "vllm/" if engine == "vllm" else "python/sglang/srt/"
    result = gh(f"repos/{ENGINES[engine]}/git/trees/{ref}?recursive=1")
    if result["truncated"]:
        raise ValueError(f"Incomplete source tree for {engine} {ref}")
    return {f["path"]: f["sha"] for f in result["tree"] if f["type"] == "blob"
            and f["path"].startswith(root) and re.fullmatch(r"[a-zA-Z0-9_./-]+\.py", f["path"])}


def engine_plan(engine, tag, floor):
    repo = ENGINES[engine]
    pair = f"v{floor.removeprefix('v')}...{tag}"
    old = sources(engine, f"v{floor.removeprefix('v')}")
    new = sources(engine, tag)
    files = sorted(f for f in old.keys() | new.keys() if old.get(f) != new.get(f))
    checks = [f"Review the [upstream diff](https://github.com/{repo}/compare/{pair}) "
              f"and the registration ranges in {adapter(engine, 'autopatch.py')}."]
    for pattern, target, task in PROBES[engine]:
        hit = next((f for f in files if re.search(pattern, f)), None)
        if hit:
            checks.append(f"`{hit}` → {adapter(engine, target)}. {task}")
    checks.append(f"Check the minimum supported {NAMES[engine]} version and {tag} "
                  "before widening the version range. Record the wheel and backend.")
    return checks


def model_plan(family, kind):
    checks = []
    for engine, repo in ENGINES.items():
        root = "vllm/model_executor/models/" if engine == "vllm" else "python/sglang/srt/models/"
        files = sources(engine, "main")
        query = f"https://github.com/{repo}/search?q={kind}&type=code"
        for path in (f"{root}{kind}.py", f"vllm/models/{kind}/__init__.py"):
            if path in files:
                query = f"https://github.com/{repo}/blob/main/{path}"
                break
        checks.append(f"Check [upstream {NAMES[engine]}]({query}) for native support and its first "
                      f"release. Trace the cache owner before changing {adapter(engine)}.")
    checks.append("Record native K/V, index and scale shapes, dtypes and strides. Compare the "
                  "first cross-page write against native storage before reusing an adapter.")
    if family == "qwen":
        checks.append("Identify full, sparse and linear layers. For QSA, check request-private "
                      "ring reuse and the lifetime of prefix-shared index rows separately.")
    elif family == "glm":
        checks.append("Check whether MLA and index-K use the same page IDs. If layers repeat, "
                      "trace which pass writes each cache and which pass reads it.")
    elif family == "gemma":
        checks.append("Check sliding-window and global attention separately. For shared layers, "
                      "verify that aliases survive prefix reuse without charging storage twice.")
    return checks


def checklist(change, settings):
    source, name, kind = change.key.split(":")
    if source == "engine":
        steps = engine_plan(name, kind, settings["engines"][name])
    else:
        steps = model_plan(name, kind)
    steps += [
        "Compare native and managed generation, cold and warm prefixes, cancellation "
        "and page reuse. Confirm the managed path ran on each expected rank.",
        "Exercise TP admission failure and uneven PP stages where supported. Record "
        "the tested versions, remaining gaps and linked PRs before marking support complete.",
    ]
    tasks = "\n".join("- [ ] " + step for step in steps)
    return (f"<!-- kvcached:event:{change.key} -->\n### {change.title.removeprefix('Feature request: ')}"
            f"\n\n{change.evidence}\n\n{tasks}")


def request_body(key, evidence):
    return (f"<!-- kvcached:request:{key} -->\n"
            f"## Request\n\n{evidence}\n\n"
            "A new target can change cache layout or page ownership. Check which adapters "
            "can be reused and agree on any missing hooks before implementation.\n\n"
            "```mermaid\nflowchart LR\n"
            '    A["Native cache layout"] --> B{"Existing adapter fits?"}\n'
            '    B -->|Yes| C["Verify managed allocation and reuse"]\n'
            '    B -->|No| D["Agree on the missing hook or layout"]\n'
            '    D --> C\n```\n\n'
            "Keep implementation progress in the checklist comment below.")


def architecture_title(title):
    """Keep architecture tokens in order, independent of checkpoint annotations."""
    title = re.sub(r"[_-]+", " ", title.lower())
    # Attached dots belong to versions (Qwen4.5.32B). A decimal parameter
    # count starts a separate field (Qwen4-5.5B). Keep punctuation as a boundary.
    title = re.sub(r"\b(?:a|(?<!\.))\d+\.\d+[bmt]\b", " ", title)
    title = re.sub(r"\b(?:a?\d+[bmt]|\d+\s*bits?|(?:bf|fp|int|w)\d+(?:a\d+)?"
                   r"|\d{4,8}|\d+k|awq|gptq|gguf|quantized|quantization)\b", " ", title)
    return re.sub(r"[ .]+", " ", title)


def target(change, issues, trackers):
    """Respect maintainer routing and previous decisions, including closed requests."""
    marker = f"<!-- kvcached:request:{change.key} -->"
    for item in issues.values():
        if item["user"]["login"] == BOT and (item["body"] or "").startswith(marker):
            return item["number"]
    if change.key in trackers:
        number = trackers[change.key]
        if number not in issues:
            raise ValueError(f"Missing issue #{number} for {change.key}")
        return number

    def matches_title(title):
        if change.key.startswith("model:"):
            title = architecture_title(title)
        return re.search(change.match, title, re.I)

    matches = [i["number"] for i in issues.values()
               if i["user"]["login"] != BOT
               and re.search(r"feature request|support|compatibility", i["title"], re.I)
               and matches_title(i["title"])]
    if len(matches) > 1:
        raise ValueError(f"Set trackers[{change.key}] to choose from {matches}")
    return matches[0] if matches else None


def sync(settings, changes, publish):
    if not changes:
        print("No new candidates from the available sources.")
        return
    issues = {i["number"]: i for i in gh(f"{ISSUES}?state=all&per_page=100", pages=True)
              if "pull_request" not in i}
    groups: dict[int | str, dict[str, Change]] = defaultdict(dict)
    errors = []
    draft = None
    for change in changes:
        try:
            number = target(change, issues, settings["trackers"])
        except ValueError as exc:
            errors.append(str(exc))
            continue
        if number is not None and issues[number]["state"] != "open":
            continue
        groups[number or change.key][change.key] = change

    for key, batch in groups.items():
        number = key if isinstance(key, int) else None
        comment = None
        if number:
            comments = gh(f"{ISSUES}/{number}/comments?per_page=100", pages=True)
            plans = [c for c in comments if c["user"]["login"] == BOT
                     and (c["body"] or "").startswith(PLAN)]
            if len(plans) > 1:
                raise ValueError(f"Multiple tracking comments on #{number}")
            comment = plans[0] if plans else None
        previous = comment["body"] if comment else PLAN + "\n## Implementation checklist"
        missing = [c for c in batch.values() if f"<!-- kvcached:event:{c.key} -->" not in previous]
        if not missing:
            continue
        additions = [checklist(c, settings) for c in missing]
        updated = "\n\n".join([previous, *additions])
        if len(updated) > 65000:
            raise ValueError(f"Tracking comment for {key} needs splitting")
        first = next(iter(batch.values()))
        body = request_body(first.key, first.evidence)
        if not publish:
            print(f"Update #{number}" if number else f"Create {first.title}\n{body}")
            print("\n\n".join(additions))
            continue
        if not number:
            number = gh(ISSUES, method="POST", title=first.title, body=body)["number"]
        if comment:
            path = f"{ISSUES}/comments/{comment['id']}"
            if gh(path)["body"] != previous:
                raise RuntimeError(f"Tracking comment changed on #{number}")
            gh(path, method="PATCH", body=updated)
        else:
            gh(f"{ISSUES}/{number}/comments", method="POST", body=updated)
        print(f"Tracked {len(additions)} change(s) on #{number}")
        for item in missing:
            if item.key.startswith("engine:") and draft is None:
                _, engine, tag = item.key.split(":")
                if version(tag)[:2] == version(settings["engines"][engine])[:2]:
                    draft = f"{engine}:{tag}:{number}"
    if draft and os.getenv("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
            print(f"target={draft}", file=output)
    if errors:
        raise ValueError("\n".join(errors))


def main():
    settings = json.loads(CONFIG.read_text(encoding="utf-8"))
    # Overlap daily runs to survive a missed schedule without a state branch.
    since = datetime.now(timezone.utc) - timedelta(days=7)
    changes: list[Change] = []
    failures = []
    feeds = [(engine, releases(engine, floor, since))
             for engine, floor in settings["engines"].items()]
    feeds.extend((family, models(family, source))
                 for family, source in settings["families"].items())
    for name, feed in feeds:
        try:
            batch = list(feed)
        except (OSError, subprocess.SubprocessError, ValueError, KeyError) as exc:
            failures.append(f"{name}: {exc}")
        else:
            changes.extend(batch)
    scheduled = (os.getenv("GITHUB_EVENT_NAME") == "schedule"
                 and os.getenv("GITHUB_REPOSITORY") == REPO)
    sync(settings, changes, publish=scheduled)
    if failures:
        raise RuntimeError("Scan failed for " + ", ".join(failures))


if __name__ == "__main__":
    main()
