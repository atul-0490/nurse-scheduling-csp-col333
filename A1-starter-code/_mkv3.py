"""Variant of part_a with the O(1) capacity pre-check removed. Scratch."""
import pathlib
import shutil

shutil.copy("part_a.py", "_v3_a.py")
p = pathlib.Path("_v3_a.py")
s = p.read_text(encoding="utf-8")
old = "        if total_capacity - used_total < need_units:\n            return False\n"
assert old in s, "pre-check block not found"
s = s.replace(old, "")
p.write_text(s, encoding="utf-8")
print("patched: pre-check removed")
