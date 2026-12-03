"""Check frozen input hashes and the completeness of local source imports."""

from __future__ import annotations

import ast
import csv
import json
import re
from pathlib import Path

from lrh.analysis.human_audit import verify as verify_human_audit
from lrh.analysis.human_audit import verify_manuscript
from lrh.analysis.probe_mdl import calculate as verify_probe_mdl
from lrh.analysis.probe_mdl import table as probe_mdl_table
from lrh.analysis.retrieval_provenance import verify as verify_retrieval_provenance
from lrh.io import sha256

ROOT = Path(__file__).resolve().parents[1]


def verify_manifest(root: Path = ROOT) -> int:
    manifest = root / "data/MANIFEST.sha256"
    checked = 0
    listed = set()
    for line in manifest.read_text().splitlines():
        digest, name = line.split("  ", 1)
        path = (root / name).resolve()
        if not path.is_relative_to(root.resolve()) or not path.is_file():
            raise ValueError(f"Missing or invalid manifest path: {name}")
        if sha256(path) != digest:
            raise ValueError(f"Input hash mismatch: {name}")
        listed.add(name)
        checked += 1
    actual = {
        p.relative_to(root).as_posix()
        for p in (root / "data").rglob("*")
        if p.is_file() and p != manifest and "__pycache__" not in p.parts
    }
    if listed != actual:
        raise ValueError(f"Unlisted or stale data paths: {sorted(listed ^ actual)}")
    return checked


def verify_figure7_sources(root: Path = ROOT) -> int:
    record = json.loads((root / "data/numerical/figure7_model_sources.json").read_text())
    source_root = (root / "experiments/numerical").resolve()
    for name, entry in record["files"].items():
        path = (source_root / name).resolve()
        if not path.is_relative_to(source_root) or not path.is_file():
            raise ValueError(f"Missing or invalid Figure 7 source: {name}")
        expected = entry.get("reproduction_sha256", entry["sha256"])
        if sha256(path) != expected:
            raise ValueError(f"Figure 7 reproduction source hash mismatch: {name}")
    return len(record["files"])


def verify_model_imports(root: Path = ROOT) -> int:
    checked = 0
    for folder, package in (("numerical", "src"), ("properties", "introlm"),
                            ("individual_property_control", "introlm")):
        source = root / "experiments" / folder
        for path in sorted(source.rglob("*.py")):
            if any(p in path.relative_to(source).parts for p in (".venv", "__pycache__", "out", "data")):
                continue
            checked += 1
            project = next((p for p in path.parents
                            if p.is_relative_to(source) and (p / "pyproject.toml").is_file()), source)
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.ImportFrom):
                    if node.level:
                        base = path.parent
                        for _ in range(node.level - 1):
                            base = base.parent
                        names = [node.module] if node.module else []
                    else:
                        base = project / "src" if package == "introlm" else project
                        names = [node.module] if node.module else []
                        names = [n for n in names if n.split(".")[0] == package]
                elif isinstance(node, ast.Import):
                    base = project / "src" if package == "introlm" else project
                    names = [n.name for n in node.names if n.name.split(".")[0] == package]
                else:
                    continue
                for name in names:
                    target = base.joinpath(*name.split("."))
                    if not target.is_dir() and not target.with_suffix(".py").is_file():
                        raise ValueError(
                            f"Missing local import in {path.relative_to(root)}: {name}"
                        )
    return checked


def verify_paper_tables(root: Path = ROOT) -> int:
    with (root / "data/literature/evidence_ratings.csv").open(newline="") as handle:
        ratings = {(r["paper"], r["claim"]): r["rating"] for r in csv.DictReader(handle)}
    claims = ["D", "E", "R", "I", "SC", "N", "S_C", "S_M"]
    checked = 0
    seen = set()
    source = (root / "paper/paper.tex").read_text()
    tables = re.findall(r"\\begin\{tabularx\}(.*?)\\end\{tabularx\}", source, re.DOTALL)
    for line in [row for table in tables for row in re.split(r"\\\\", table)]:
        if r"\Ev" not in line or r"\citet{" not in line:
            continue
        study = re.search(r"\\citet\{([^}]+)\}", line).group(1)
        markers = re.findall(r"\\Ev(Support|Mixed|Against)\{(\d)\}|\\Ev(Untested)", line)
        if len(markers) != len(claims):
            raise ValueError(f"Unexpected evidence-table row: {study}")
        for claim, (kind, strength, untested) in zip(claims, markers, strict=True):
            observed = (
                "U" if untested else {"Support": "+", "Mixed": "~", "Against": "-"}[kind] + strength
            )
            if ratings[study, claim] != observed:
                raise ValueError(f"Manuscript and evidence ratings differ: {study}, {claim}")
            checked += 1
        seen.add(study)
    if len(seen) != 30 or checked != (20 + 30) * len(claims):
        raise ValueError("The manuscript must contain the complete and excerpted evidence tables")
    rationale_source = (root / "paper/appendices/evidence_rationales.tex").read_text()
    sections = re.split(r"(?m)^\\RatingStudy\{([^}]+)\}", rationale_source)
    rationale_cells = {}
    claim_names = {r"$S_{\mathrm C}$": "S_C", r"$S_{\mathrm M}$": "S_M"}
    row = re.compile(
        r"(?m)^  \\(Rated|Untested)\{(D|E|R|I|SC|N|\$S_\{\\mathrm [CM]\}\$)\}"
        r"(?:\{([+-]\d|\\pm \d)\})?"
    )
    for study, section in zip(sections[1::2], sections[2::2], strict=True):
        for kind, claim, grade in row.findall(section):
            key = study, claim_names.get(claim, claim)
            if key in rationale_cells:
                raise ValueError(f"Duplicate manuscript evidence rationale: {key}")
            rationale_cells[key] = "U" if kind == "Untested" else grade.replace(r"\pm ", "~")
    if rationale_cells != ratings:
        raise ValueError("Manuscript evidence rationales differ from the released ratings")
    return checked + len(rationale_cells)


def main() -> None:
    inputs = verify_manifest()
    retrieval = verify_retrieval_provenance(ROOT / "data/mentions")
    sources = verify_model_imports()
    figure7_sources = verify_figure7_sources()
    cells = verify_paper_tables()
    human_audit = verify_human_audit(ROOT / "data/literature")
    verify_manuscript((ROOT / "paper/paper.tex").read_text(), human_audit)
    _, _, mdl_summary = verify_probe_mdl(ROOT / "data/probe_mdl")
    if probe_mdl_table(mdl_summary) != (ROOT / "paper/figures/table_probe_mdl.tex").read_text():
        raise ValueError("The manuscript codelength table differs from the released observations")
    symlinks = [
        p.relative_to(ROOT).as_posix()
        for folder in ("src", "scripts", "data", "figures", "paper", "experiments")
        for p in (ROOT / folder).rglob("*")
        if p.is_symlink() and ".venv" not in p.parts
    ]
    if symlinks:
        raise ValueError(f"Repository content must use regular files: {symlinks}")
    print(
        f"Verified {inputs} frozen inputs, {sources} model-source files, "
        f"{figure7_sources} Figure 7 source hashes, and {cells} manuscript ratings."
    )
    print(
        f"Verified {retrieval['annual_observations']} frozen search observations and "
        f"{retrieval['screening']['title_groups']} candidate identities; "
        "historical search execution remains independently unverified."
    )


if __name__ == "__main__":
    main()
