"""One-off: remove the reverted cross-day (relay) neighbourhood."""
p = "part_b.py"
src = open(p, encoding="utf-8").read()
start = src.index("    # -- relay: the one neighbourhood that spans two days")
end = src.index("    def local_improve(M, counts, loads, cost):")
src = src[:start] + src[end:]
knob = (
    "\n# How many nurses per side the cross-day neighbourhood considers"
    " for a day\n# pair.  Zero disables it.  See `relay_pass`.\n"
    'RELAY_POOL = int(os.environ.get("A1_RELAY_POOL", "10"))\n'
)
assert knob in src
src = src.replace(knob, "")
src = src.replace("import json\nimport os\nimport random",
                  "import json\nimport random")
open(p, "w", encoding="utf-8", newline="\n").write(src)
print("removed", end - start, "chars of relay code")
