# -*- coding: utf-8 -*-
"""Citation integrity check for both papers."""
import re

PAPER = r"G:\阿里云盘\GooseRAG\paper"
bib = open(PAPER + r"\refs.bib", encoding="utf-8").read()
keys = set(re.findall(r"@\w+\{([^,]+),", bib))

CITE = re.compile(r"\\cite\{([^}]*)\}")
for name in ["main.tex", "main_resource.tex"]:
    tex = open(PAPER + "\\" + name, encoding="utf-8").read()
    cites = set()
    for m in CITE.finditer(tex):
        for k in m.group(1).split(","):
            k = k.strip()
            if k:
                cites.add(k)
    missing = sorted(cites - keys)
    unused = sorted(keys - cites)
    print(f"{name}: bib={len(keys)} cited={len(cites)}")
    print(f"  undefined (cited but not in bib): {missing}")
    print(f"  unused (in bib, never cited): {unused}")
