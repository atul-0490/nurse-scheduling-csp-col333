"""Make a restart-budget-parametrised copy of the new part_a. Scratch tooling."""
import pathlib
import shutil

shutil.copy("part_a.py", "_v2_a.py")
p = pathlib.Path("_v2_a.py")
s = p.read_text(encoding="utf-8")
old = "    node_limit = max(500, 12 * pass_cost)"
assert old in s
s = s.replace(old,
              "    import os\n"
              "    node_limit = max(500, int(os.environ['PASSES']) * pass_cost)")
s = s.replace("        node_limit *= 3",
              "        node_limit *= int(os.environ.get('GR', '3'))")
p.write_text(s, encoding="utf-8")
print("patched")
