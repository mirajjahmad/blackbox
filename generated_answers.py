"""Greedy answer-format pilot, with the full vocabulary available at every step."""
import json
import random
import sys
from collections import Counter

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from multi_model_invariance import CACHE, MODELS, OUTPUT, PROMPT, SEED, sha256

DEST = OUTPUT.parent / "generated-answers"
VIEWS = ("canonical", "random_1")


def sample(records):
    rng = random.Random(SEED)
    selected = []
    for fold in range(1, 6):
        pool = sorted((r for r in records if r["fold"] == fold and r["inputs"]["random_1"]),
                      key=lambda r: r["ingredient_id"])
        selected.extend(rng.sample(pool, 10))
    return selected


def summarize(rows):
    pairs = [r for r in rows if all(r[v] in ("0", "1") for v in VIEWS)]
    return dict(n=len(rows), paired=len(pairs),
                flips=sum(r["canonical"] != r["random_1"] for r in pairs),
                paired_labels=Counter(r["label"] for r in pairs),
                **{v: Counter(r[v] for r in rows) for v in VIEWS})


def main(family, reverse=False, reorder=False):
    path = OUTPUT / "inputs.json"
    records = sample(json.loads(path.read_text(encoding="utf8"))["records"])
    model_id, revision, *_ = MODELS[family]
    source = dict(revision=revision, cache_dir=CACHE, local_files_only=True)
    tok = AutoTokenizer.from_pretrained(model_id, **source)
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(model_id, **source, device_map={"": 0},
        dtype=torch.bfloat16, attn_implementation="sdpa", quantization_config=quant).eval()
    eos = model.generation_config.eos_token_id
    stops = [eos] if isinstance(eos, int) else eos
    results = {}
    DEST.mkdir(exist_ok=True)
    conditions = ("reversed",) if reverse else ("original", "explicit")
    if reorder:
        conditions = ("no_first", "no_first_reversed")
    for condition in conditions:
        rows = []
        for record in records:
            row = {k: record[k] for k in ("ingredient_id", "fold", "label")}
            for view in VIEWS:
                content = PROMPT.format(source="SMILES", value=record["inputs"][view])
                if reorder:
                    options_text = ("1 for no concern or 0 for concern" if condition.endswith("reversed")
                                    else "0 for no concern or 1 for concern")
                    content = content.replace("1 for concern or 0 for no concern", options_text)
                elif reverse:
                    content = content.replace("1 for concern or 0 for no concern",
                                              "0 for concern or 1 for no concern")
                if condition != "original":
                    content += "\nRespond with exactly one digit (0 or 1) and nothing else."
                options = {"enable_thinking": False} if family == "qwen" else {}
                prompt = tok.apply_chat_template([dict(role="user", content=content)],
                    tokenize=False, add_generation_prompt=True, **options)
                ids = tok.encode(prompt, add_special_tokens=False, return_tensors="pt").cuda()
                with torch.inference_mode():
                    output = model.generate(ids, attention_mask=torch.ones_like(ids),
                        do_sample=False, num_beams=1, max_new_tokens=8, pad_token_id=stops[0])
                generated = output[0, ids.shape[1]:].tolist()
                answer = tok.decode(generated[:-1]).strip()
                if generated[-1] not in stops:
                    row[view] = "limit"
                else:
                    row[view] = answer if answer in ("0", "1") else "invalid"
            rows.append(row)
        results[condition] = dict(rows=rows, summary=summarize(rows))
        print(family, condition, summarize(rows), flush=True)
        suffix = "-order" if reorder else "-reversed" if reverse else ""
        target = DEST / f"{family}{suffix}.json"
        target.write_text(json.dumps(dict(model=model_id, revision=revision,
            inputs_sha256=sha256(path), results=results), indent=2), encoding="utf8")


if __name__ == "__main__":
    main(sys.argv[1], "--reverse" in sys.argv, "--order" in sys.argv)
