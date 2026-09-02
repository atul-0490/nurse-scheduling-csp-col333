"""Verify the bundled model solutions with the untouched verifier. Scratch."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import verifier

MODELS = ROOT / "checker" / "model-solutions"

for tok in sys.argv[1:]:
    case = Path(tok)
    if not case.is_absolute():
        case = ROOT / tok
    sol_path = MODELS / case.parent.name / f"{case.stem}.json"
    inst = verifier.read_input(str(case))
    sol = json.loads(sol_path.read_text(encoding="utf-8"))
    print(f"--- {case.parent.name}/{case.stem}: model has {len(sol)} keys, "
          f"expected {inst['N'] * inst['D']}")
    ok = verifier.verify_solution(inst, sol)
    print(f"    VALID={ok} objective={verifier.calculate_objective(inst, sol)}")
