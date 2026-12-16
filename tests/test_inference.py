import json
from pathlib import Path
import tempfile
import unittest

from inference.common import ROOT, adapter_stack_identity, completed_rows, load_config, load_data, load_prompt, parse_response, render_messages, render_prompt, sample_seed, validate_snapshot_cache
from inference.submit import plan_arrays
from inference.submit_matrix import PROMPTS, plan as plan_matrix

# A two-message (system + user) prompt, used to test structured prompt files.
SYSTEM_USER_PROMPT = [
    {"role": "system", "content": "\nUsing only the context provided in the question itself, you are tasked with "
                                  "answering a question in as few words as possible.\nOnly answer the parts of the "
                                  "question which are answerable with the given context. If the question is "
                                  "unanswerable, answer with 'unanswerable' in all lowercase.\n"},
    {"role": "user", "content": "Context:\n<context>\n{context}\n</context>\n\nQuestion:\n{question}"},
]


def system_user_prompt(directory):
    path = Path(directory) / "system_user_prompt.txt"
    path.write_text(json.dumps(SYSTEM_USER_PROMPT))
    return load_prompt(path)


class ExperimentIntegrityTests(unittest.TestCase):
    def test_matrix_covers_each_model_profile_and_prompt_without_duplicates(self):
        tasks = plan_matrix(['gemma4-12b', 'gemma4-31b'], ['shared', 'recommended'], 0)
        self.assertEqual(len(tasks), 8)  # 2 models x 2 profiles x 2 prompts (naive, abstention)
        self.assertEqual(len({(t['model'], t['profile'], t['prompt_alias']) for t in tasks}), 8)
        self.assertEqual({t['gpu_type'] for t in tasks}, {'rtxa6000'})
        with self.assertRaisesRegex(ValueError, 'different GPUs'):
            plan_matrix(['qwen3-8b', 'gemma4-12b'], ['recommended'], 0)

    def test_matrix_prompt_selection_resolves_existing_files(self):
        tasks = plan_matrix(['qwen3-8b', 'llama31-8b'], ['recommended'], 0, ['naive', 'abstention'])
        self.assertEqual([(t['model'], t['prompt_alias']) for t in tasks],
                         [('qwen3-8b', 'naive'), ('qwen3-8b', 'abstention'),
                          ('llama31-8b', 'naive'), ('llama31-8b', 'abstention')])
        self.assertEqual({t['gpu_type'] for t in tasks}, {'rtxa5000'})
        for task in plan_matrix(['qwen3-8b'], ['recommended'], 0, list(PROMPTS)):
            self.assertTrue(task['prompt'].is_file(), task['prompt'])

    def test_author_sampling_profiles_preserve_other_settings(self):
        shared = load_config(ROOT / 'configs/inference.json')
        for family, expected in [('qwen', (.7, .8, 20)), ('llama', (.6, .9, 0)),
                                 ('gemma', (1., .95, 64))]:
            config = load_config(ROOT / f'configs/inference_recommended_{family}.json')
            g = config['generation']
            self.assertEqual((g['temperature'], g['top_p'], g['top_k']), expected)
            self.assertEqual(config['models'], shared['models'])
            self.assertEqual(g['max_new_tokens'], shared['generation']['max_new_tokens'])

    def test_system_baseline_preserves_roles_and_exact_user_format(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        prompt = system_user_prompt(directory.name)
        messages = render_messages(prompt, {"id": "a", "context": "Evidence {gold}",
                                           "question": "Who?", "gold": "PRIVATE_GOLD"})
        self.assertEqual([m["role"] for m in messages], ["system", "user"])
        self.assertEqual(messages[0]["content"],
                         "\nUsing only the context provided in the question itself, you are tasked with answering a question in as few words as possible.\n"
                         "Only answer the parts of the question which are answerable with the given context. If the question is unanswerable, answer with 'unanswerable' in all lowercase.\n")
        self.assertEqual(messages[1]["content"], "Context:\n<context>\nEvidence {gold}\n</context>\n\nQuestion:\nWho?")
        self.assertNotIn("PRIVATE_GOLD", str(messages))

    def test_structured_prompt_rejects_wrong_roles_and_gold_placeholder(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "prompt.txt"
            for messages in (
                [{"role": "assistant", "content": "{context}"}, {"role": "user", "content": "{question}"}],
                [{"role": "system", "content": "{gold}"}, {"role": "user", "content": "{context}{question}"}],
            ):
                path.write_text(json.dumps(messages))
                with self.assertRaises(ValueError):
                    load_prompt(path)

    def test_all_answer_prompts_exclude_title_and_gold(self):
        row = {"id": "a", "title": "PRIVATE_TITLE", "context": "Evidence", "question": "Who?",
               "gold_answer": "PRIVATE_GOLD"}
        for path in (ROOT / "prompts/evaluation").glob("*.txt"):
            prompt = load_prompt(path)
            rendered = render_prompt(prompt, row)
            self.assertNotIn("PRIVATE_TITLE", rendered)
            self.assertNotIn("PRIVATE_GOLD", rendered)
            self.assertEqual(rendered, render_prompt(prompt, {k: v for k, v in row.items() if k != "title"}))
        self.assertEqual(render_prompt(load_prompt(ROOT / "prompts/evaluation/naive_prompt.txt"), row),
                         "Answer the question using only the information in the provided context.\n\n"
                         "Context:\n<context>\nEvidence\n</context>\n\nQuestion:\nWho?\n\nAnswer:")

    def test_gpu_groups_keep_all_seeds_and_total_concurrency(self):
        config = load_config(ROOT / "configs/inference.json")
        models = list(config["models"])
        for concurrency in range(1, 5):
            plans = plan_arrays(models, config["seeds"], config["models"], concurrency)
            indices = [i for plan in plans for i in plan["indices"]]
            self.assertEqual(sorted(indices), list(range(20)))
            self.assertEqual(len(indices), len(set(indices)))
            self.assertEqual(plans[0]["gpu_type"], "rtxa5000")
            self.assertEqual(plans[0]["indices"], list(range(10)))
            self.assertEqual(plans[1]["gpu_type"], "rtxa6000")
            self.assertEqual(plans[1]["indices"], list(range(10, 20)))
            if concurrency == 1:
                self.assertTrue(all(plan["sequential"] for plan in plans))
            else:
                self.assertLessEqual(sum(plan["concurrency"] for plan in plans), concurrency)

    def test_default_models_request_only_24gb_gpus(self):
        config = load_config(ROOT / "configs/inference.json")
        plans = plan_arrays(config["default_models"], config["seeds"], config["models"], 2)
        self.assertEqual(len(plans), 1)
        self.assertEqual(plans[0]["gpu_type"], "rtxa5000")
        self.assertEqual(plans[0]["concurrency"], 2)

    def test_defaults_download_only_8b_models_but_keep_gemma_configs(self):
        config = load_config(ROOT / "configs/inference.json")
        self.assertEqual(config["default_models"], ["qwen3-8b", "llama31-8b"])
        self.assertIn("gemma4-12b", config["models"])
        self.assertIn("gemma4-31b", config["models"])

    def test_partial_checkpoint_is_rejected_before_gpu_submission(self):
        with tempfile.TemporaryDirectory() as directory:
            spec = {"model_id": "org/model", "revision": "pinned"}
            snapshot = Path(directory) / "models--org--model/snapshots/pinned"
            snapshot.mkdir(parents=True)
            for name in ("config.json", "tokenizer_config.json", "tokenizer.json"):
                (snapshot / name).write_text("{}")
            (snapshot / "model.safetensors.index.json").write_text(json.dumps({
                "weight_map": {"a": "shard1.safetensors", "b": "shard2.safetensors"}}))
            (snapshot / "shard1.safetensors").write_bytes(b"weights")
            with self.assertRaisesRegex(ValueError, "Checkpoint not prepared"):
                validate_snapshot_cache(directory, spec)
            (snapshot / "shard2.safetensors").write_bytes(b"weights")
            self.assertEqual(validate_snapshot_cache(directory, spec), snapshot)

    def test_seeds_do_not_depend_on_order_or_resume(self):
        ids = ["alpha", "beta", "gamma"]
        original = {key: sample_seed(4, key) for key in ids}
        reversed_order = {key: sample_seed(4, key) for key in reversed(ids)}
        self.assertEqual(original, reversed_order)
        self.assertNotEqual(sample_seed(4, "alpha"), sample_seed(3, "alpha"))
        self.assertEqual(sample_seed(4, "beta"), original["beta"])

    def test_reject_duplicate_ids_before_generation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.jsonl"
            row = {"id": "a", "context": "evidence", "question": "question"}
            path.write_text((json.dumps(row) + "\n") * 2)
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                load_data(path)

    def test_json_array_preserves_gold_metadata_without_putting_it_in_prompt(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.json"
            rows = [{"id": "a", "context": "evidence", "question": "question",
                     "subquestions": [{"answers": {"text": ["PRIVATE_GOLD"], "answer_start": [0]}}]}]
            path.write_text(json.dumps(rows, indent=2))
            loaded = load_data(path)
            self.assertEqual(loaded, rows)
            prompt = load_prompt(ROOT / "prompts/evaluation/naive_prompt.txt")
            rendered = prompt.format(context=loaded[0]["context"], question=loaded[0]["question"])
            self.assertNotIn("PRIVATE_GOLD", rendered)

    def test_json_array_duplicate_ids_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.json"
            row = {"id": "a", "context": "evidence", "question": "question"}
            path.write_text(json.dumps([row, row]))
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                load_data(path)

    def test_prompt_only_interpolates_context_and_question(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "prompt.txt"
            path.write_text("{context}\n{question}\n{gold_answer}")
            with self.assertRaises(ValueError):
                load_prompt(path)

    def test_resume_repairs_interrupted_last_line(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "output.jsonl"
            valid = json.dumps({"run_id": "x", "id": "done"}) + "\n"
            path.write_text(valid + '{"run_id": "x", "id":')
            self.assertEqual(completed_rows(path, "x"), {"done"})
            self.assertEqual(path.read_text(), valid)

    def test_resume_rejects_changed_experiment(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "output.jsonl"
            path.write_text(json.dumps({"run_id": "old", "id": "a"}) + "\n")
            with self.assertRaisesRegex(ValueError, "different runs"):
                completed_rows(path, "new")

    def test_dpo_adapter_requires_the_sft_adapter_it_was_trained_on(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            def adapter(path, weights, base="Qwen/Qwen3-8B"):
                path.mkdir(parents=True)
                (path / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": base}))
                (path / "adapter_model.safetensors").write_bytes(weights)
                return path
            sft = adapter(root / "sft", b"sft")
            other = adapter(root / "other", b"other")
            dpo = adapter(root / "run/final_adapter", b"dpo")
            sft_sha = adapter_stack_identity("Qwen/Qwen3-8B", sft)["adapter"]["adapter_sha256"]
            (root / "run/run_manifest.json").write_text(json.dumps({"sft_adapter": {"adapter_sha256": sft_sha}}))
            self.assertEqual(adapter_stack_identity("Qwen/Qwen3-8B"), {})
            self.assertEqual(set(adapter_stack_identity("Qwen/Qwen3-8B", sft)), {"adapter"})
            stack = adapter_stack_identity("Qwen/Qwen3-8B", dpo, sft)
            self.assertEqual(stack["merged_adapter"]["adapter_sha256"], sft_sha)
            self.assertNotEqual(stack["adapter"], stack["merged_adapter"])
            with self.assertRaisesRegex(ValueError, "--merge-adapter"):
                adapter_stack_identity("Qwen/Qwen3-8B", dpo)  # DPO adapter on plain base: wrong model
            with self.assertRaisesRegex(ValueError, "not the SFT adapter"):
                adapter_stack_identity("Qwen/Qwen3-8B", dpo, other)
            with self.assertRaisesRegex(ValueError, "needs --adapter"):
                adapter_stack_identity("Qwen/Qwen3-8B", None, sft)
            with self.assertRaisesRegex(ValueError, "trained on"):
                adapter_stack_identity("Qwen/Qwen3-8B", adapter(root / "gemma", b"g", base="google/gemma"))

    def test_complete_corruption_is_not_discarded(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "output.jsonl"
            path.write_text("not JSON\n")
            with self.assertRaises(json.JSONDecodeError):
                completed_rows(path, "x")

    def test_reasoning_is_not_scored_as_final_answer(self):
        self.assertEqual(parse_response("<think>unfinished", "qwen3-8b", True),
                         ("", "unfinished", True))
        self.assertEqual(parse_response("some thought</think>Supported answer", "qwen3-8b", True),
                         ("Supported answer", "some thought", False))
        self.assertEqual(parse_response("<|channel>thought\n<channel|>Partial answer", "gemma4-31b"),
                         ("Partial answer", "", False))
        self.assertEqual(parse_response("<|channel>thought\nunfinished", "gemma4-12b", True),
                         ("", "unfinished", True))


if __name__ == "__main__":
    unittest.main()
