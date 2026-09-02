"""Report objective gaps against the bundled model solutions. Scratch tooling."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

for path in sys.argv[1:]:
    data = json.loads((ROOT / path).read_text(encoding="utf-8"))
    worse, better, tie, nomodel = [], [], 0, 0
    for k, d in sorted(data.items()):
        o, mo = d["obj"], d["model"]
        if mo is None or o is None:
            nomodel += 1
            continue
        if o > mo:
            worse.append((o - mo, k, o, mo, d["time"]))
        elif o < mo:
            better.append((mo - o, k, o, mo))
        else:
            tie += 1
    # A solution below the claimed floor would prove the bound unsound.
    bad = [(k, d["obj"], d["stats"].get("floor")) for k, d in data.items()
           if d["obj"] is not None and d["stats"].get("floor") is not None
           and d["obj"] < d["stats"]["floor"]]
    print(f"   FLOOR VIOLATIONS: {len(bad)} {bad[:5]}")
    worse.sort(reverse=True)
    print(f"== {path}: worse={len(worse)} tie={tie} better={len(better)} "
          f"nomodel={nomodel}")
    print(f"   total excess over model = {sum(w[0] for w in worse)}, "
          f"total saved = {sum(b[0] for b in better)}")
    for d, k, o, mo, t in worse[:20]:
        print(f"   WORSE {k:22s} ours={o:6d} model={mo:6d} (+{d}) t={t}s")
    for d, k, o, mo in better[:10]:
        print(f"   BETTER {k:22s} ours={o:6d} model={mo:6d} (-{d})")
