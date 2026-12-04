"""Reject polling helper completion and unconditional contact sweep loops."""
import re
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
errors = []
def check(path, source):
    source = re.sub(r"/\*.*?\*/|//[^\n]*", "", source, flags=re.S)
    if re.search(r"\bwaitUntilExit\b", source):
        errors.append(f"{path}: use event-driven completion")
    # Check bounded iterative contact work. The body must have a way to stop
    # before the budget. Numerical correctness and achieved work are checked
    # independently with the car and full-trajectory fixtures.
    for loop in re.finditer(r"\bfor\s*\(([^;]*);([^;]*);([^)]*)\)\s*\{", source):
        declaration, condition, _ = loop.groups()
        if not (re.search(r"\bsweep\b", declaration, re.I)
                or re.search(r"\biteration\b", declaration, re.I) and re.search(r"\b(?:solverIterations|contactIterations|toolContactIterations)\b", condition)):
            continue
        depth = 1
        end = loop.end()
        while depth and end < len(source):
            depth += (source[end] == "{") - (source[end] == "}")
            end += 1
        if not re.search(r"\b(?:break|return|converged|done|valid)\b", condition + source[loop.end():end]):
            errors.append(f"{path}: unconditional contact/solver sweeps")
for prefix in ("apps", "bindings", "src", "tools"):
    for p in (root / prefix).rglob("*"):
        if p.is_file() and p.suffix in {".swift", ".mm", ".m", ".cpp", ".hpp", ".metal", ".metalinc"}:
            check(p.relative_to(root), p.read_text())
if errors:
    sys.exit("\n".join(errors))
check("negative control", "process.waitUntilExit()")
check("negative control", "for (int sweep=0; sweep<240; ++sweep) { applyRow(); }")
assert len(errors) == 2
print("Helper completion and bounded solver-work source checks passed")
