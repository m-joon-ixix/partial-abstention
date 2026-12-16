"""Ask a model a few ordinary chat prompts, to see how it behaves outside the project's task format.

Loads the model the way the team's inference.run does (bfloat16 base, then each --merge-adapter
merged in order, then --adapter applied unmerged), renders each prompt as one user turn with the
base chat template (add_generation_prompt=True, enable_thinking=False), and answers it twice:
greedy, and with --sample settings. The last prompt is one in-domain example (a sft_val prompt) as a
control. Appends one JSON line per answer to OUT and prints the answers.

  python plain_prompts.py OUT.jsonl --name gemma-sft --model-id ID --revision SHA --loader multimodal \
      [--merge-adapter SFT] [--adapter DPO] --control SFT_VAL.jsonl --sample 1.0,0.95,64
"""

import argparse
import json
from pathlib import Path

PROMPTS = [
    "What is the capital of France?",
    "hi, how are you?",
    "Write a haiku about autumn.",
    "Explain photosynthesis in two sentences.",
    "What is 17 times 23?",
    "Give me three tips for staying focused while studying.",
    "Translate 'Good morning, how did you sleep?' into Spanish.",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path)
    parser.add_argument("--name", required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--loader", choices=["causal", "multimodal"], required=True)
    parser.add_argument("--merge-adapter", type=Path, action="append", default=[])
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--control", type=Path, required=True, help="sft_val.jsonl; its first prompt is the control")
    parser.add_argument("--sample", required=True, help="temperature,top_p,top_k")
    parser.add_argument("--max-new-tokens", type=int, default=400)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    import torch
    import transformers
    from training.adapters import load_adapter, model_class

    temperature, top_p, top_k = args.sample.split(",")
    spec = {"model_id": args.model_id, "revision": args.revision, "loader": args.loader}
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.model_id, revision=args.revision)
    model = model_class(spec).from_pretrained(args.model_id, revision=args.revision, dtype=torch.bfloat16,
                                              device_map="cuda").eval()
    for path in args.merge_adapter:
        model = load_adapter(model, path, merge=True).eval()
    if args.adapter is not None:
        model = load_adapter(model, args.adapter).eval()
    with open(args.control, encoding="utf-8") as f:
        control = json.loads(f.readline())["x"]
    prompts = [(p, "plain") for p in PROMPTS] + [(control, "in-domain control")]
    modes = {"greedy": {"do_sample": False},
             "sampled": {"do_sample": True, "temperature": float(temperature), "top_p": float(top_p),
                         "top_k": int(top_k)}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "a", encoding="utf-8") as out:
        for i, (prompt, kind) in enumerate(prompts):
            text = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                                 add_generation_prompt=True, enable_thinking=False)
            ids = tokenizer(text, return_tensors="pt", add_special_tokens=False).to("cuda")
            for mode, kwargs in modes.items():
                torch.manual_seed(args.seed)
                with torch.no_grad():
                    gen = model.generate(**ids, max_new_tokens=args.max_new_tokens, **kwargs)
                answer = tokenizer.decode(gen[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)
                out.write(json.dumps({"model": args.name, "prompt_index": i, "kind": kind, "mode": mode,
                                      "prompt": prompt, "answer": answer}, ensure_ascii=False) + "\n")
                out.flush()
                shown = prompt if kind == "plain" else "[sft_val prompt 1]"
                print(f"\n### {args.name} | {mode} | {shown}\n{answer}", flush=True)


if __name__ == "__main__":
    main()
