"""CI architecture guardrails enforcing Alpha-Governor v11.0.0 redlines."""

from __future__ import annotations

import ast
import pathlib

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC_PKG = REPO_ROOT / "src" / "alpha_governor"

FORBIDDEN_DIRS = ("factors", "mining", "backtest")

GOVERNANCE_SUBDIRS = (
    "clustering",
    "governance",
    "execution",
    "audit",
)

FORBIDDEN_RECIPE_SYMBOLS = (
    "DEFAULT_POOL_SPECIALIST_WEIGHTS",
    "POOL_SPECIALIST_ALLOWLIST",
)

FORBIDDEN_FACTOR_SUBSTRINGS = (
    "margin",
    "mf_",
    "overnight",
    "ov_",
    "skew",
    "parkinson",
    "cluster_neut",
)


def _iter_py_files(root: pathlib.Path) -> list[pathlib.Path]:
    return sorted(p for p in root.rglob("*.py") if "__pycache__" not in p.parts)


def test_no_forbidden_package_directories() -> None:
    """v11.0.0 redline: zero factors/, mining/, or backtest/ dirs in src/alpha_governor."""
    present = [name for name in FORBIDDEN_DIRS if (SRC_PKG / name).exists()]
    assert not present, f"Forbidden directories present in {SRC_PKG}: {present}"


def test_no_factor_evaluation_imports_in_runtime() -> None:
    """v11.0.0 redline: zero runtime imports from factor_evaluation in src/alpha_governor."""
    offenders: list[str] = []
    for path in _iter_py_files(SRC_PKG):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        rel = path.relative_to(REPO_ROOT)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "factor_evaluation" or alias.name.startswith("factor_evaluation."):
                        offenders.append(f"{rel}:{node.lineno}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod == "factor_evaluation" or mod.startswith("factor_evaluation."):
                    offenders.append(f"{rel}:{node.lineno}: from {mod} import ...")
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "import_module"
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
                and (
                    node.args[0].value == "factor_evaluation"
                    or node.args[0].value.startswith("factor_evaluation.")
                )
            ):
                offenders.append(f"{rel}:{node.lineno}: import_module({node.args[0].value!r})")
    assert not offenders, "Runtime factor_evaluation imports found:\n" + "\n".join(offenders)


def test_no_hardcoded_pool_specialist_recipes() -> None:
    """v11.0.0 redline: zero hardcoded pool-specialist factor weight/allowlist dicts."""
    offenders: list[str] = []
    for subdir in GOVERNANCE_SUBDIRS:
        root = SRC_PKG / subdir
        if not root.exists():
            continue
        for path in _iter_py_files(root):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            rel = path.relative_to(REPO_ROOT)
            for node in ast.walk(tree):
                if isinstance(node, ast.Assign):
                    for target in node.targets:
                        if isinstance(target, ast.Name) and target.id in FORBIDDEN_RECIPE_SYMBOLS:
                            offenders.append(f"{rel}:{node.lineno}: {target.id}")
                elif isinstance(node, ast.AnnAssign):
                    if isinstance(node.target, ast.Name) and node.target.id in FORBIDDEN_RECIPE_SYMBOLS:
                        offenders.append(f"{rel}:{node.lineno}: {node.target.id}")
                elif isinstance(node, ast.Name) and node.id in FORBIDDEN_RECIPE_SYMBOLS:
                    offenders.append(f"{rel}:{node.lineno}: reference to {node.id}")
    assert not offenders, "Hardcoded pool-specialist recipes found:\n" + "\n".join(offenders)


def test_no_substring_factor_name_matching_in_governance() -> None:
    """v11.0.0 redline: zero substring matching on factor IDs inside governance logic."""
    offenders: list[str] = []
    for subdir in GOVERNANCE_SUBDIRS:
        root = SRC_PKG / subdir
        if not root.exists():
            continue
        for path in _iter_py_files(root):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            rel = path.relative_to(REPO_ROOT)
            for node in ast.walk(tree):
                if not isinstance(node, ast.Compare):
                    continue
                for op, comparator in zip(node.ops, node.comparators):
                    if not isinstance(op, (ast.In, ast.NotIn)):
                        continue
                    if (
                        isinstance(node.left, ast.Constant)
                        and isinstance(node.left.value, str)
                        and node.left.value.lower() in FORBIDDEN_FACTOR_SUBSTRINGS
                    ):
                        offenders.append(
                            f"{rel}:{node.lineno}: {node.left.value!r} in {ast.dump(comparator)}"
                        )
    assert not offenders, "Substring factor-name matching found in governance:\n" + "\n".join(offenders)


def test_pyproject_has_no_hard_factor_evaluation_dependency() -> None:
    """v11.0.0 redline: pyproject.toml runtime dependencies must stay lean."""
    import tomllib

    pyproject_text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    data = tomllib.loads(pyproject_text)
    deps = [d.lower().replace("_", "-") for d in data.get("project", {}).get("dependencies", [])]
    bad = [d for d in deps if "factor-evaluation" in d or "quant-core" in d or d.startswith("pytest")]
    assert not bad, f"Disallowed runtime dependencies in pyproject.toml: {bad}"


FORBIDDEN_EVAL_AND_EXPORT_SYMBOLS = (
    "audit_factor_admission",
    "audit_factor_batch",
    "audit_factor_stream",
    "export_admitted_factors_manifest",
)


def test_no_factor_evaluation_or_manifest_export_symbols_in_src() -> None:
    """Boundary redline: alpha-governor must not evaluate factors or export manifests."""
    offenders: list[str] = []
    for path in _iter_py_files(SRC_PKG):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        rel = path.relative_to(REPO_ROOT)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if node.name in FORBIDDEN_EVAL_AND_EXPORT_SYMBOLS:
                    offenders.append(f"{rel}:{node.lineno}: def {node.name}")
            elif isinstance(node, ast.Name) and node.id in FORBIDDEN_EVAL_AND_EXPORT_SYMBOLS:
                offenders.append(f"{rel}:{node.lineno}: ref {node.id}")
    assert not offenders, "Factor evaluation/manifest export symbols in alpha-governor:\n" + "\n".join(offenders)


def test_no_production_factor_manifests_in_configs() -> None:
    """Boundary redline: production factor manifests belong to factor-evaluation, not configs/."""
    configs_dir = REPO_ROOT / "configs"
    if not configs_dir.exists():
        return
    manifest_files = sorted(
        str(p.relative_to(REPO_ROOT))
        for p in configs_dir.rglob("*.json")
        if "manifest" in p.name.lower()
    )
    assert not manifest_files, f"Production manifest JSON files found in configs/: {manifest_files}"


def test_governance_weighting_ssot_exported() -> None:
    """Boundary redline: shrunk_ir_weights and cluster_capped_weights live in alpha-governor."""
    import alpha_governor as ag
    from alpha_governor import governance as ag_gov
    from alpha_governor.governance import weights as ag_weights

    for sym in ("shrunk_ir_weights", "cluster_capped_weights", "ClusterWeightResult"):
        assert sym in ag.__all__, f"{sym} missing from alpha_governor.__all__"
        assert sym in ag_gov.__all__, f"{sym} missing from alpha_governor.governance.__all__"
        assert sym in ag_weights.__all__, f"{sym} missing from alpha_governor.governance.weights.__all__"
        assert getattr(ag, sym) is getattr(ag_weights, sym)
