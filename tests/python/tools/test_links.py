"""Local documentation checks run without network access."""

from scripts import check_links


def test_pages_and_citations(tmp_path, monkeypatch):
    data = tmp_path / "docs/benchmarks/run/runs.csv"
    data.parent.mkdir(parents=True)
    data.write_text("precision\n")
    guide = tmp_path / "docs/user guide.md"
    guide.write_text("# Results!\n# Results!\n")
    page = tmp_path / "README.md"
    monkeypatch.setattr(check_links, "tracked_files", lambda root: {data, page, guide})
    page.write_text(
        "[valid](docs/user%20guide.md#results-1)\n"
        "[missing](docs/no.md)\n"
        "[wrong](docs/user%20guide.md#result)\n"
        "`[ignored](missing)`\n"
        "~~~python\n[ignored](missing)\n~~~\n"
    )
    assert check_links.check(tmp_path) == [
        "README.md:2 missing target docs/no.md",
        "README.md:3 missing heading docs/user%20guide.md#result",
        "Uncited benchmark file docs/benchmarks/run/runs.csv",
    ]
    page.write_text("[data](docs/benchmarks/run/runs.csv)\n[section](docs/user%20guide.md#results)\n")
    assert not check_links.check(tmp_path)
    guide.unlink()
    assert check_links.check(tmp_path) == ["README.md:2 missing target docs/user%20guide.md#results"]
