# Enables clearswi --qsm in a checkout of CompileMRI: python patch.py <CompileMRI>
import re, sys
root = sys.argv[1]
def edit(path, *subs):
    s = open(f"{root}/{path}", encoding="utf-8", newline="").read()
    for a, b in subs:
        s, n = re.subn(a, lambda m: b, s, flags=re.S)
        assert n == 1, (path, a, n)
    open(f"{root}/{path}", "w", encoding="utf-8", newline="").write(s)
edit("juliac/mritools.jl",
     (r"using MriResearchTools, ROMEO, CLEARSWI\r?\n", "using MriResearchTools, ROMEO, CLEARSWI, QuantitativeSusceptibilityMappingTGV\n"),
     (r"# TGV QSM does not compile.*?(?=# App/Project.toml is the single)", ""),
     (r"        # Said before anything runs.*?(?=        return clearswi_main)", ""))
edit("../mrt/ext/QSM_common.jl", (r"TEs \.\* 1e3, :average\)", "TEs .* 1e3, Val(:average))"))
edit("juliac/Project.toml",
     (r"\n\[deps\]\n", '\n[deps]\nQuantitativeSusceptibilityMappingTGV = "bd393529-335a-4aed-902f-5de61cc7ff49"\n'),
     (r"\n\[compat\]\n", '\n[sources]\nQuantitativeSusceptibilityMappingTGV = {path = "../../tgv"}\nMriResearchTools = {path = "../../mrt"}\n\n[compat]\n'))
