"""Fast ontology/checker alignment suite.

The suite generates a fresh true corpus, then checks thousands of positive and
negative clauses against the same semantic checker used by the app. It is fast
enough for a pre-commit hook and runs without training a model.
"""

from __future__ import annotations

import argparse
import itertools
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import worldllm as w  # noqa: E402


class SemanticOntologyAlignment(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory(prefix="worldllm-tests-")
        cls.data = Path(cls.tmp.name) / "ontology_world_50.txt"
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "generate_ontology_50.py"),
                "--target-bytes",
                "60000",
                "--out",
                str(cls.data),
            ],
            check=True,
            cwd=ROOT,
            stdout=subprocess.DEVNULL,
        )
        cls.text = cls.data.read_text(encoding="utf-8")
        cls.context = w.build_semantic_context(cls.data)
        if cls.context is None or cls.context.ontology is None:
            raise RuntimeError("could not build semantic context in test setup")
        cls.ontology = cls.context.ontology
        cls.nodes = list(cls.ontology.nodes)
        cls.checked = 0

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    @classmethod
    def np_word(cls, name: str) -> str:
        article = "an" if name[:1] in "aeiou" else "a"
        if name in {"water", "air", "fire", "meat", "sun", "moon", "earth"}:
            return name
        return f"{article} {name}"

    def assert_true(self, sentence: str, msg: str = "") -> None:
        sentence = sentence.strip()
        if not sentence.endswith("."):
            sentence += "."
        ok, summary, clauses = w.evaluate_text(sentence, "", self.context)
        type(self).checked += 1
        self.assertTrue(ok, f"{msg or sentence!r} -> {summary}")

    def assert_not_true(self, sentence: str, msg: str = "") -> None:
        sentence = sentence.strip()
        if not sentence.endswith("."):
            sentence += "."
        ok, summary, clauses = w.evaluate_text(sentence, "", self.context)
        type(self).checked += 1
        self.assertFalse(ok, f"{msg or sentence!r} unexpectedly true: {summary}")

    def test_generated_corpus_is_true(self) -> None:
        self.assertNotIn(" it ", self.text)
        self.assertNotIn(" so ", self.text)
        for sentence in self.text.split(". "):
            if sentence.strip():
                self.assert_true(sentence, "generated corpus sentence")
        self.assertGreater(type(self).checked, 500)

    def test_all_isa_closure_is_true(self) -> None:
        for node in self.nodes:
            for ancestor in self.ontology.ancestors(node):
                self.assert_true(f"{self.np_word(node)} is {self.np_word(ancestor)}")

    def test_not_a_matrix(self) -> None:
        for a, b in itertools.combinations(self.nodes, 2):
            if self.ontology.is_ancestor(a, b) or self.ontology.is_ancestor(b, a):
                self.assert_not_true(f"{self.np_word(a)} is not {self.np_word(b)}")
            else:
                self.assert_true(f"{self.np_word(a)} is not {self.np_word(b)}")

    def test_capability_facts(self) -> None:
        for subject, verbs in self.context.can_verbs.items():
            for verb in sorted(verbs):
                self.assert_true(f"{self.np_word(subject)} can {verb}")
        for subject, verbs in self.context.cannot_verbs.items():
            for verb in sorted(verbs):
                self.assert_true(f"{self.np_word(subject)} can not {verb}")

    def test_possession_and_properties(self) -> None:
        for subject, obj in sorted(self.context.has_facts):
            self.assert_true(f"{self.np_word(subject)} has {self.np_word(obj)}")
        for subject, adjective in sorted(self.context.property_facts):
            self.assert_true(f"{self.np_word(subject)} is {adjective}")

    def test_pronoun_chain_between_true_premise_and_conclusion(self) -> None:
        for node in self.nodes:
            ancestors = self.ontology.ancestors(node)
            for parent, grandparent in zip(ancestors, ancestors[1:]):
                self.assert_true(
                    f"{self.np_word(node)} is {self.np_word(parent)} so it is {self.np_word(grandparent)}"
                )

    def test_unknown_premise_is_conditional_not_two_false_clauses(self) -> None:
        ok, summary, clauses = w.evaluate_text(
            "a whale is a mammal so it is an animal.", "", self.context
        )
        type(self).checked += 1
        if "whale" not in self.ontology.nodes:
            self.assertFalse(ok)
            statuses = [status for _clause, status, _rule in clauses]
            self.assertIn(None, statuses)
            self.assertIn(True, statuses)
            self.assertIn("unknown", summary)

    def test_clickable_prompts_only_use_real_concepts(self) -> None:
        prompts = w.build_prompt_examples(self.context, limit=30)
        self.assertGreaterEqual(len(prompts), 10)
        allowed = set(self.nodes)
        allowed.update(verb for verbs in self.context.can_verbs.values() for verb in verbs)
        allowed.update(verb for verbs in self.context.cannot_verbs.values() for verb in verbs)
        allowed.update(adjective for _subject, adjective in self.context.property_facts)
        allowed.update({"a", "an", "the", "is", "not", "can", "has", "every", "so", "it"})
        for prompt in prompts:
            self.assertNotIn("whale", prompt)
            self.assertNotIn("can", prompt.split())
            unknown = [word for word in prompt.split() if word not in allowed]
            self.assertFalse(unknown, f"prompt {prompt!r} uses unknown words {unknown}")
        self.assertTrue(all(" can" not in prompt for prompt in w.DEFAULT_PROMPTS))

    def test_random_sequences_are_graph_true(self) -> None:
        rows = w.build_random_sequences(
            self.context, count=1500, seed=4242, max_clauses=2, attempts=6000
        )
        self.assertGreaterEqual(len(rows), 1000)
        for row in rows:
            self.assertTrue(row["valid_target"])
            self.assert_true(row["target"], "random target")
            self.assertEqual(row["expected"], row["target"].split()[-1])
            self.assertNotIn(row["category"], {"property", "random_property"})

    def test_zz_auto_reload_argv_does_not_duplicate_run_value(self) -> None:
        old_argv = list(sys.argv)
        try:
            sys.argv = [
                "worldllm.py", "train", "--device", "auto",
                "--data", "ontology_world_50.txt", "--epochs=1000",
                "--resume", "--run", "002", "--require-gpu",
            ]
            args = argparse.Namespace(
                run="002", no_web=False, web_port=8765, web_host="0.0.0.0"
            )
            restart = w._auto_reload_argv(args, 8765)
        finally:
            sys.argv = old_argv
        self.assertEqual(restart.count("002"), 1)
        self.assertIn("--resume", restart)
        run_index = restart.index("--run")
        self.assertEqual(restart[run_index + 1], "002")
        self.assertNotIn("002", restart[:run_index])

    def test_zz_wrongness_sort_order(self) -> None:
        def item(prompt, correct_flags, probabilities):
            return {
                "prompt": prompt,
                "ok": False,
                "alternatives": [
                    {"token": str(i), "p": p, "correct": ok}
                    for i, (p, ok) in enumerate(zip(probabilities, correct_flags))
                ],
            }
        rows = [
            item("zeta", [True, True, False, False, False], [0.1, 0.1, 0.2, 0.2, 0.1]),
            item("alpha", [False, False, False, False, True], [0.1, 0.1, 0.1, 0.1, 0.1]),
            item("beta", [False, False, False, False, False], [0.1, 0.1, 0.1, 0.1, 0.1]),
            item("gamma", [False, False, False, False, False], [0.2, 0.2, 0.1, 0.1, 0.1]),
        ]
        ordered = sorted(rows, key=w._semantic_wrongness_key)
        self.assertEqual([row["prompt"] for row in ordered], ["gamma", "beta", "alpha", "zeta"])

    def test_zz_legacy_stray_run_id_is_tolerated_by_parser(self) -> None:
        parser = w.build_parser()
        args, unknown = parser.parse_known_args([
            "train", "--resume", "--run", "002", "002", "--steps", "1",
        ])
        self.assertEqual(args.run, "002")
        self.assertTrue(args.resume)
        self.assertEqual(unknown, ["002"])

    def test_zz_case_count(self) -> None:
        self.assertGreater(type(self).checked, 4000)


if __name__ == "__main__":
    unittest.main()
