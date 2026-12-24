import re

SQUARE = r"\[[ \t]*(?:[xX✓✔✗✘√❌][\ufe0e\ufe0f]?)?[ \t]*\]"
MARK = re.compile(rf"{SQUARE}|[☐□▢☑☒✓✔■✗✘√▫][\ufe0e\ufe0f]?")
CHECKED = re.compile(r"[xX✓✔✗✘√☑☒■❌]")
