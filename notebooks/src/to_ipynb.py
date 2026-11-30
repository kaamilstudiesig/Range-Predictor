"""Convert '# %%' percent-format scripts into .ipynb (no deps)."""
import json, re, sys, pathlib
for src in sys.argv[1:]:
    p = pathlib.Path(src); cells = []
    for block in re.split(r"^# %%", p.read_text(), flags=re.M)[1:]:
        head, _, body = block.partition("\n")
        if head.strip().startswith("[markdown]"):
            md = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in body.strip().splitlines())
            cells.append({"cell_type": "markdown", "metadata": {}, "source": md})
        else:
            code = (("#" + head + "\n") if head.strip() else "") + body.strip()
            cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": code})
    nb = {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"},
          "accelerator": "GPU"}, "nbformat": 4, "nbformat_minor": 5}
    out = p.parent.parent / (p.stem + ".ipynb"); out.write_text(json.dumps(nb, indent=1)); print("wrote", out)
