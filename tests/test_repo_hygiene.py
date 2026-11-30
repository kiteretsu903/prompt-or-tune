import json
import re
from collections import Counter
from pathlib import Path
from urllib.parse import unquote

import pytest

ROOT = Path(__file__).resolve().parents[1]
MARKDOWN = sorted({
    *ROOT.glob("*.md"),
    *(ROOT / "docs").rglob("*.md"),
    *(ROOT / "wiki").rglob("*.md"),
    *(ROOT / "archive").rglob("*.md"),
})


def relative_markdown_targets(markdown):
    lines = []
    fence = None
    for line in markdown.splitlines(keepends=True):
        marker = re.match(r"^ {0,3}(`{3,}|~{3,})(.*)$", line)
        if fence is not None:
            if (marker and marker[1][0] == fence[0] and len(marker[1]) >= len(fence)
                    and not marker[2].strip()):
                fence = None
        elif marker:
            fence = marker[1]
        else:
            lines.append(line)
    text = re.sub(r"(`+)(?!`)(.*?)(?<!`)\1(?!`)", "", "".join(lines), flags=re.S)
    targets = []
    # Angle destinations permit spaces; bare destinations permit balanced parentheses.
    pattern = r"\[[^\]\n]*\]\(\s*(<[^>\n]*>|(?:\\.|[^\s()\\]|\([^()\n]*\))+)"
    for match in re.finditer(pattern, text):
        target = match[1].removeprefix("<").removesuffix(">")
        if target.lower().startswith(("http://", "https://", "mailto:", "file://", "#")):
            continue
        target = unquote(target.split("#", 1)[0])
        targets.append(re.sub(r"\\([!\"#$%&'()*+,\-./:;<=>?@\[\]^_`{|}~\\])", r"\1", target))
    return targets


def test_markdown_link_scanner_ignores_code_and_external_targets():
    markdown = '''[local](docs/plan.md#section)
`[inline](missing.md)` and ``[inline](other.md) ` nested``
```md
[fenced](missing.md)
```
~~~
[tilde](missing.md)
~~~
[web](https://example.com) [http](http://example.com)
[mail](mailto:me@example.com) [file](file:///Users/example/file.md) [anchor](#here)
[space](<docs/file name.md>) [encoded](docs/file%20name.md)
[title](docs/plan.md "A title") [paren](docs/plan(v2).md)
'''
    assert relative_markdown_targets(markdown) == [
        "docs/plan.md", "docs/file name.md", "docs/file name.md",
        "docs/plan.md", "docs/plan(v2).md",
    ]


@pytest.mark.parametrize("path", MARKDOWN, ids=lambda p: p.relative_to(ROOT).as_posix())
def test_markdown_has_no_personal_macos_paths(path):
    assert not re.search(r"/Users/[A-Za-z0-9._-]+/", path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("path", MARKDOWN, ids=lambda p: p.relative_to(ROOT).as_posix())
def test_relative_markdown_links_resolve(path):
    missing = [
        target for target in relative_markdown_targets(path.read_text(encoding="utf-8"))
        if not (path.parent / target).is_file()
    ]
    assert not missing, f"{path.relative_to(ROOT)}: missing targets {missing}"


def test_archival_snapshots_are_portable_json_with_frozen_ledger_counts():
    sft = sorted((ROOT / "results/sft_runs").glob("*.json"))
    assert len(sft) == 5
    manifest_path = ROOT / "results/ledger_manifest.json"
    for path in [manifest_path, ROOT / "results/latency_probes_summary.json", *sft]:
        content = path.read_text(encoding="utf-8")
        json.loads(content)
        assert "/Users/" not in content, path
        assert content.endswith("\n"), path
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    counts = Counter(entry["split"] for entry in manifest["ledgers"])
    assert manifest["schema_version"] == "bird-ledger-manifest-v1"
    assert manifest["total_ledgers"] == len(manifest["ledgers"])
    assert manifest["splits"] == dict(counts)
    for split, expected in {
        "sealed_test": 8, "sealed_minidev": 5, "local_dev": 16,
        "counterfactual_dev": 5, "latency_probes": 7,
    }.items():
        assert counts[split] == expected, split
    for entry in manifest["ledgers"]:
        assert re.fullmatch(r"[0-9a-f]{64}", entry["sha256"]), entry["relative_path"]
