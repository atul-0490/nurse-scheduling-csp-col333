"""Make a restart-budget-parametrised copy of part_a. Scratch tooling."""
import pathlib
import shutil

shutil.copy("part_a.py", "_v1_a.py")
p = pathlib.Path("_v1_a.py")
s = p.read_text(encoding="utf-8")
s = s.replace(
    "    node_limit = 200000\n    attempt = 0",
    "    import os\n"
    "    node_limit = int(os.environ.get('NL', '200000'))\n"
    "    growth = int(os.environ.get('GR', '4'))\n"
    "    attempt = 0")
s = s.replace("        node_limit *= 4", "        node_limit *= growth")
p.write_text(s, encoding="utf-8")
print("patched")
