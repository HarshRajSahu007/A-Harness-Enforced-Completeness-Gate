"""Turn the Budget-Fit submission [11] into the E4B and 12B agents used in the paper.

    python make_submissions.py --budget-fit submission.zip --out submissions/ --seed 1234

Changes, and nothing else:
  * model -> gemma-4-e4b-it-qat-w4a16-ct / gemma-4-12b-it-qat-w4a16-ct
  * graph and embedding tools removed (they only cover the competition's repos)
  * a fixed sampling seed, the same for every arm
  * optional --temperature / --top-p, to match the sampling settings of [1]
Budgets (28 calls, 8 minutes, 240 s command timeout) stay as Budget-Fit set them.
"""
import argparse
import re
import shutil
import zipfile
from pathlib import Path

MODELS = {"e4b": "gemma-4-e4b-it-qat-w4a16-ct", "12b": "gemma-4-12b-it-qat-w4a16-ct"}
GRAPH_TOOLS = ("get_code_neighbors", "search_similar_code", "get_code_subgraph")


def patch_agent_yaml(text: str, model: str) -> str:
    text, n = re.subn(r"(?m)^(\s*model:\s*).*$", lambda m: m.group(1) + model, text)
    if n == 0:
        raise SystemExit("agent.yaml has no model: line")
    for tool in GRAPH_TOOLS:
        text = re.sub(rf"(?m)^\s*-\s*{tool}\s*\n", "", text)
    return text


def patch_sampling(text: str, seed: int, temperature=None, top_p=None) -> str:
    def setkey(t, key, val):
        if re.search(rf"(?m)^{key}:", t):
            return re.sub(rf"(?m)^{key}:.*$", f"{key}: {val}", t)
        return t.rstrip("\n") + f"\n{key}: {val}\n"
    text = setkey(text, "seed", seed)
    if temperature is not None:
        text = setkey(text, "temperature", temperature)
    if top_p is not None:
        text = setkey(text, "top_p", top_p)
    return text


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-fit", required=True, help="Budget-Fit submission.zip or its unpacked folder")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--temperature", type=float)
    ap.add_argument("--top-p", type=float)
    args = ap.parse_args(argv)
    src = Path(args.budget_fit)
    out = Path(args.out)
    tmp = out / "_budget_fit"
    if src.suffix == ".zip":
        shutil.rmtree(tmp, ignore_errors=True)
        with zipfile.ZipFile(src) as z:
            for member in z.namelist():  # refuse paths that leave the folder
                if member.startswith("/") or ".." in Path(member).parts:
                    raise SystemExit(f"unsafe path in zip: {member}")
            z.extractall(tmp)
        src = tmp
    for key, model in MODELS.items():
        dst = out / key
        shutil.rmtree(dst, ignore_errors=True)
        shutil.copytree(src, dst)
        agent = next(p for p in (dst / n for n in ("agent.yaml", "agent.yml", "root_agent.yaml")) if p.exists())
        agent.write_text(patch_agent_yaml(agent.read_text(encoding="utf-8"), model), encoding="utf-8")
        sampling = dst / "configs" / "sampling.yaml"
        if sampling.exists():
            sampling.write_text(patch_sampling(sampling.read_text(encoding="utf-8"), args.seed,
                                               args.temperature, args.top_p), encoding="utf-8")
        print(f"wrote {dst} ({model})")
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
