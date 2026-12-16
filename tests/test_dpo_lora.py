import json
import math
from pathlib import Path
import tempfile
import unittest

try:
    import torch
    import peft
    import transformers
except ImportError:  # pragma: no cover
    torch = None

from training.sft_lora import sha256
from training.dpo_lora import (PairCollator, answer_logps, dpo_terms, encode_pair, load_merged_sft, load_pairs,
                               make_trainer_class, reference_logps, split_pairs)

EOT = 7
PAD = 0


class FakeTokenizer:
    """Rendered chat 'a b c' -> ids [len(word) + 10 ...]; enough for encode_pair."""

    def __call__(self, text, add_special_tokens=False):
        class Out:
            pass
        out = Out()
        out.input_ids = [len(w) + 10 for w in text.split()]
        return out


def pair(i, question, chosen, rejected, kind="over_abstention"):
    return {"id": question, "pair_type": kind, "rendered_chat": " ".join(["w" * (1 + (i + j) % 5) for j in range(3 + i % 4)]),
            "chosen_token_ids": chosen + [EOT], "rejected_token_ids": rejected + [EOT]}


def tiny_model(seed=0):
    torch.manual_seed(seed)
    config = transformers.Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                      num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                                      max_position_embeddings=128, tie_word_embeddings=False)
    return transformers.Qwen3ForCausalLM(config).float().eval()


def write_pairs(path, pairs):
    Path(path).write_text("".join(json.dumps(p) + "\n" for p in pairs))
    return load_pairs(path)


class DpoDataTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def test_rejects_identical_and_repeated_pairs(self):
        with self.assertRaisesRegex(ValueError, "identical"):
            write_pairs(self.tmp / "a.jsonl", [pair(0, "q0", [20, 21], [20, 21])])
        with self.assertRaisesRegex(ValueError, "repeated"):
            write_pairs(self.tmp / "b.jsonl", [pair(0, "q0", [20], [21]), pair(0, "q0", [20], [21])])

    def test_answers_must_end_with_end_of_turn(self):
        p = write_pairs(self.tmp / "a.jsonl", [pair(0, "q0", [20, 21], [22])])[0]
        p["rejected_token_ids"] = [22, 23]
        with self.assertRaisesRegex(ValueError, "end-of-turn"):
            encode_pair(p, FakeTokenizer(), EOT, 100)
        with self.assertRaisesRegex(ValueError, "max_length"):
            encode_pair(write_pairs(self.tmp / "b.jsonl", [pair(0, "q0", [20] * 50, [22])])[0], FakeTokenizer(), EOT, 20)

    def test_split_keeps_every_question_on_one_side_and_is_deterministic(self):
        pairs = write_pairs(self.tmp / "a.jsonl",
                            [pair(i, f"q{i // 2}", [20 + i], [40 + i]) for i in range(400)])
        train, held = split_pairs(pairs, 0.1, 0)
        self.assertEqual(len(train) + len(held), 400)
        self.assertFalse({p["id"] for p in train} & {p["id"] for p in held})
        self.assertTrue(10 < len(held) < 70)
        self.assertEqual([p["pair_index"] for p in held], [p["pair_index"] for p in split_pairs(pairs, 0.1, 0)[1]])
        self.assertEqual(split_pairs(pairs, 0.0, 0)[1], [])


@unittest.skipIf(torch is None, "torch/transformers/peft not installed")
class DpoModelTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        raw = [pair(i, f"q{i}", [20 + i, 30, 31][: 1 + i % 3], [40 + i, 41][: 1 + i % 2],
                    "fabrication" if i % 3 == 0 else "over_abstention") for i in range(6)]
        self.pairs = write_pairs(self.tmp / "p.jsonl", raw)
        self.encoded = [encode_pair(p, FakeTokenizer(), EOT, 64) for p in self.pairs]

    def single_logp(self, model, prompt, answer):
        ids = torch.tensor([prompt + answer])
        with torch.no_grad():
            logits = model(input_ids=ids).logits[0, :-1].float().log_softmax(-1)
        return sum(logits[len(prompt) - 1 + j, t].item() for j, t in enumerate(answer))

    def test_batched_left_padded_logps_match_unpadded_sequences(self):
        model = tiny_model()
        batch = PairCollator(PAD)(self.encoded)
        with torch.no_grad():
            logps, lengths = answer_logps(model, batch)
        n = len(self.encoded)
        for i, e in enumerate(self.encoded):
            self.assertAlmostEqual(logps[i].item(), self.single_logp(model, e["prompt_ids"], e["chosen_ids"]), places=4)
            self.assertAlmostEqual(logps[n + i].item(), self.single_logp(model, e["prompt_ids"], e["rejected_ids"]), places=4)
            self.assertEqual(lengths[i].item(), len(e["chosen_ids"]))
        ref = reference_logps(model, self.encoded, PAD, 4, "cpu")
        self.assertAlmostEqual(ref[3][1], logps[n + 3].item(), places=4)

    def test_loss_is_log2_at_the_reference_and_falls_with_the_margin(self):
        policy = torch.tensor([-5.0, -6.0, -9.0, -7.0])
        lengths = torch.tensor([5, 6, 9, 7])
        loss, stats = dpo_terms(policy, policy.clone(), lengths, 0.1, 0.0)
        self.assertAlmostEqual(loss.item(), math.log(2), places=6)
        better = torch.tensor([-4.0, -5.0, -9.0, -8.0])
        loss2, stats2 = dpo_terms(better, policy, lengths, 0.1, 0.0)
        self.assertLess(loss2.item(), math.log(2))
        self.assertEqual(stats2["rewards/accuracy"].tolist(), [1.0, 1.0])
        self.assertAlmostEqual(stats2["rewards/margin"][1].item(), 0.1 * (1.0 + 1.0), places=6)
        loss3, _ = dpo_terms(policy, policy.clone(), lengths, 0.1, 0.5)
        self.assertAlmostEqual(loss3.item(), math.log(2) + 0.5 * (5 / 5 + 6 / 6) / 2, places=5)

    def test_merge_preserves_the_sft_model(self):
        base = tiny_model()
        base_dir, adapter_dir = self.tmp / "base", self.tmp / "sft"
        base.save_pretrained(base_dir)
        sft = peft.get_peft_model(tiny_model(), peft.LoraConfig(r=4, target_modules=["q_proj", "v_proj"],
                                                                init_lora_weights=False))
        sft.save_pretrained(adapter_dir)
        cfg = json.loads((adapter_dir / "adapter_config.json").read_text())
        cfg["base_model_name_or_path"] = str(base_dir)
        (adapter_dir / "adapter_config.json").write_text(json.dumps(cfg))
        spec = {"model_id": str(base_dir), "revision": None, "dtype": "float32", "attn_implementation": "sdpa"}
        merged, info, extra = load_merged_sft(spec, {"dir": str(adapter_dir)}, None, compare_on=self.encoded, pad_id=PAD)
        self.assertLess(info["merge_check"]["max_abs_logp_diff"], 1e-3)
        self.assertFalse(any("lora" in n for n, _ in merged.named_parameters()))
        plain = reference_logps(tiny_model(), self.encoded, PAD, 4, "cpu")
        self.assertGreater(abs(reference_logps(merged, self.encoded, PAD, 4, "cpu")[0][0] - plain[0][0]), 1e-4)
        self.assertEqual(extra, [])

        # A later iteration: SFT merged, then an earlier DPO adapter trained on exactly that SFT adapter.
        dpo_dir = self.tmp / "dpo1/final_adapter"
        dpo = peft.get_peft_model(tiny_model(), peft.LoraConfig(r=4, target_modules=["k_proj"], init_lora_weights=False))
        dpo.save_pretrained(dpo_dir)
        (dpo_dir / "adapter_config.json").write_text(json.dumps(cfg | {"target_modules": ["k_proj"]}))
        (self.tmp / "dpo1/run_manifest.json").write_text(json.dumps({"sft_adapter": {"adapter_sha256": info["adapter_sha256"]}}))
        stacked, _, extra = load_merged_sft(spec, {"dir": str(adapter_dir)}, None, compare_on=self.encoded, pad_id=PAD,
                                            extra=[dpo_dir])
        self.assertEqual([e["adapter_sha256"] for e in extra], [sha256(dpo_dir / "adapter_model.safetensors")])
        self.assertGreater(abs(reference_logps(stacked, self.encoded, PAD, 4, "cpu")[0][0]
                               - reference_logps(merged, self.encoded, PAD, 4, "cpu")[0][0]), 1e-4)
        (self.tmp / "dpo1/run_manifest.json").write_text(json.dumps({"sft_adapter": {"adapter_sha256": "other"}}))
        with self.assertRaisesRegex(ValueError, "not trained on the SFT adapter"):
            load_merged_sft(spec, {"dir": str(adapter_dir)}, None, extra=[dpo_dir])

    def test_training_starts_at_the_reference_and_learns_the_preference(self):
        model = tiny_model()
        reference = reference_logps(model, self.encoded, PAD, 4, "cpu")
        model = peft.get_peft_model(model, peft.LoraConfig(task_type="CAUSAL_LM", r=8, lora_alpha=16,
                                                           target_modules=["q_proj", "v_proj", "up_proj"]))
        args = transformers.TrainingArguments(
            output_dir=str(self.tmp / "out"), max_steps=40, per_device_train_batch_size=3,
            per_device_eval_batch_size=6, learning_rate=5e-3, logging_steps=1, eval_strategy="steps",
            eval_steps=40, eval_on_start=True, save_strategy="no", remove_unused_columns=False,
            prediction_loss_only=True, report_to="none", use_cpu=True, seed=0)
        kinds = {p["pair_index"]: p["pair_type"] for p in self.pairs}
        trainer = make_trainer_class(0.5, 0.0, kinds)(model=model, args=args, train_dataset=self.encoded,
                                                       eval_dataset=self.encoded,
                                                       data_collator=PairCollator(PAD, reference))
        trainer.model_accepts_loss_kwargs = False
        trainer.train()
        evals = [h for h in trainer.state.log_history if "eval_loss" in h]
        self.assertAlmostEqual(evals[0]["eval_loss"], math.log(2), places=4)
        self.assertAlmostEqual(evals[0]["eval_rewards/margin"], 0.0, places=4)
        self.assertLess(evals[-1]["eval_loss"], 0.5)
        self.assertEqual(evals[-1]["eval_rewards/accuracy"], 1.0)
        self.assertIn("eval_rewards/accuracy/fabrication", evals[-1])
        train_logs = [h for h in trainer.state.log_history if "loss" in h and "rewards/margin" in h]
        self.assertGreater(train_logs[-1]["rewards/margin"], train_logs[0]["rewards/margin"])


if __name__ == "__main__":
    unittest.main()
