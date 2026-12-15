"""Fast Prolog generation, validation, execution and integration tests."""

from __future__ import annotations

import json
import pathlib
import sys
import tempfile
import unittest
from dataclasses import asdict

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import prolog_world as p  # noqa: E402
import worldllm as w  # noqa: E402


SAMPLE_PROGRAM = """% Fakten: abstrakte Knoten und gerichtete Kanten
kante(a, b).
kante(b, c).
kante(b, d).
kante(d, e).

% Regeln: direkte oder transitive Erreichbarkeit
pfad(X, Y) :-
    kante(X, Y).

pfad(X, Z) :-
    kante(X, Y),
    pfad(Y, Z).
"""


class PrologWorldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory(prefix="worldllm-prolog-tests-")
        cls.folder = pathlib.Path(cls.tmp.name)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def test_sample_program_validates_and_executes(self) -> None:
        info = p.validate_program(SAMPLE_PROGRAM)
        self.assertTrue(info["ok"], info["errors"])
        self.assertTrue(info["consistent"])
        self.assertTrue(info["acyclic"])
        answer = p.answer_query(SAMPLE_PROGRAM, "pfad(a, e)")
        self.assertEqual(answer["answer"], "true.")
        self.assertTrue(answer["true"])
        self.assertEqual(p.answer_query(SAMPLE_PROGRAM, "pfad(e, a)")["answer"], "false.")
        bindings = p.answer_query(SAMPLE_PROGRAM, "pfad(a, X)")
        self.assertEqual(bindings["answer"], "X = b ; X = c ; X = d ; X = e.")
        self.assertEqual(
            [item["X"] for item in bindings["answers"]], ["b", "c", "d", "e"]
        )
        self.assertEqual(p.answer_query(SAMPLE_PROGRAM, "kante(b, d)")["answer"], "true.")

    def test_inconsistent_and_invalid_programs_rejected(self) -> None:
        cyclic = "kante(a, b).\nkante(b, a).\n" + p.RULES_TEXT
        info = p.validate_program(cyclic)
        self.assertFalse(info["ok"])
        self.assertFalse(info["acyclic"])
        self.assertTrue(any("cycle" in err for err in info["errors"]))
        self_loop = "kante(a, a).\n" + p.RULES_TEXT
        self.assertFalse(p.validate_program(self_loop)["ok"])
        undefined = "pfad(X, Y) :- kante(X, Z).\n"
        self.assertFalse(p.validate_program(undefined)["ok"])
        unsafe = "kante(a, b).\np(X) :- kante(a, b).\n"
        self.assertFalse(p.validate_program(unsafe)["ok"])
        self.assertFalse(p.validate_program("kante(a, b)")["ok"])
        conflicting = "kante(a, b).\nnot_kante(a, b).\n"
        self.assertFalse(p.validate_program(conflicting)["ok"])

    def test_generated_programs_are_unique_consistent_and_simple(self) -> None:
        programs = p.generate_programs(count=25, seed=123, depth=4)
        self.assertEqual(len(programs), 25)
        self.assertEqual(len({item["program"] for item in programs}), 25)
        for program in programs:
            self.assertTrue(program["consistency"]["ok"], program["consistency"]["errors"])
            self.assertTrue(program["consistency"]["acyclic"])
            self.assertEqual(program["depth"], 4)
            for edge in program["edges"]:
                for atom in edge:
                    self.assertRegex(atom, r"^[a-z]+$")
            query = f"pfad({program['path_start']}, {program['path_end']})"
            answer = p.answer_query(program["program"], query)
            self.assertEqual(answer["answer"], "true.")
        again = p.generate_programs(count=25, seed=123, depth=4)
        self.assertEqual([item["program"] for item in programs], [item["program"] for item in again])

    def test_depth_22_program_executes(self) -> None:
        program = p.generate_program(seed=42, depth=22)
        self.assertEqual(program["depth"], 22)
        self.assertTrue(program["consistency"]["ok"])
        answer = p.answer_query(
            program["program"],
            f"pfad({program['path_start']}, {program['path_end']})",
        )
        self.assertEqual(answer["answer"], "true.")
        self.assertFalse(answer["truncated"])

    def test_corpus_and_sidecar_roundtrip(self) -> None:
        corpus_path = self.folder / "corpus_test.pl"
        written = p.write_prolog_corpus(
            corpus_path, count=6, seed=77, max_depth=4, queries_per_program=3
        )
        self.assertTrue(corpus_path.exists())
        self.assertTrue(pathlib.Path(written["sidecar"]).exists())
        metadata = written["metadata"]
        self.assertTrue(metadata["consistent"])
        self.assertEqual(metadata["program_count"], 6)
        self.assertGreaterEqual(metadata["example_count"], 12)
        for example in metadata["examples"]:
            result = p.answer_query(example["query_result"] and next(
                prog["program"] for prog in metadata["programs"]
                if prog["id"] == example["program_id"]
            ), example["query"])
            self.assertEqual(result["answer"], example["expected"])
        context = p.load_prolog_context(corpus_path)
        self.assertIsNotNone(context)
        assert context is not None
        tests = context.quality_tests(4)
        self.assertEqual(len(tests), 4)
        for test in tests:
            self.assertIn("?-", test["prompt"])
            ok, rule, info = context.evaluate(test["prompt"], test["expected"])
            self.assertTrue(ok, rule)
            self.assertTrue(info["valid"])
            wrong_ok, wrong_rule, _ = context.evaluate(test["prompt"], "wrong.")
            self.assertFalse(wrong_ok)
            self.assertIn("expected", wrong_rule)
        fresh = context.random_tests(count=4, seed=9, max_depth=5)
        for row in fresh:
            answer = context.answer_prompt(row["prompt"])
            self.assertEqual(answer["answer"], row["expected"])
            self.assertTrue(answer["valid"])

    def test_model_answer_check_normalizes_and_requires_answer(self) -> None:
        self.assertTrue(p.check_answer("true.", "true.")[0])
        self.assertTrue(p.check_answer("true.", "  true . ")[0])
        self.assertFalse(p.check_answer("true.", "false.")[0])
        self.assertFalse(p.check_answer("true.", "")[0])
        self.assertFalse(p.check_answer("true.", "true")[0])

    def test_prolog_tokenizer_preserves_case_and_symbols(self) -> None:
        self.assertIn("prolog", w.TOKENIZER_MODES)
        text = "pfad(X, Y) :-\n    kante(X, Y).\n?- pfad(a, e).\n"
        tokenizer = w.WordTokenizer.from_text(text, mode="prolog")
        ids = tokenizer.encode(text)
        self.assertEqual(tokenizer.decode(ids), text)
        self.assertIn("X", tokenizer.vocab)
        self.assertIn(":-", tokenizer.vocab)
        self.assertIn("?-", tokenizer.vocab)
        self.assertIn("kante", tokenizer.vocab)

    def test_cli_flag_works_before_and_after_subcommand(self) -> None:
        parser = w.build_parser()
        for argv in (
            ["--prolog", "train", "--steps", "1"],
            ["train", "--prolog", "--steps", "1"],
            ["prolog", "--prolog", "--count", "1"],
        ):
            args, unknown = parser.parse_known_args(argv)
            self.assertEqual(unknown, [])
            self.assertTrue(args.prolog)
        args, _ = parser.parse_known_args(["train", "--steps", "1"])
        self.assertFalse(args.prolog)
        config = asdict(w.TrainConfig())
        self.assertIn("prolog", config)
        self.assertIn("prolog_depth", config)
        self.assertIn("prolog_programs", config)
        self.assertFalse(config["prolog"])

    def test_prolog_run_artifacts_and_config_dict(self) -> None:
        corpus_path = self.folder / "corpus_artifacts.pl"
        p.write_prolog_corpus(
            corpus_path, count=2, seed=5, max_depth=3, queries_per_program=2
        )
        context = p.load_prolog_context(corpus_path)
        self.assertIsNotNone(context)
        assert context is not None
        run_dir = self.folder / "run_prolog_test"
        run_dir.mkdir(parents=True, exist_ok=True)
        config_path = run_dir / "config.json"
        config_path.write_text(
            json.dumps({"run": "test", "data": str(corpus_path), "train": {"prolog": True}}),
            encoding="utf-8",
        )
        train_config = w.TrainConfig(prolog=True, prolog_depth=3, prolog_programs=2)
        bundle = w.ensure_prolog_run_artifacts(
            run_dir, train_config, context, None, corpus_path
        )
        self.assertIsNotNone(bundle)
        assert bundle is not None
        self.assertTrue(bundle["consistent"])
        self.assertTrue((run_dir / "prolog" / "program.pl").exists())
        self.assertTrue((run_dir / "prolog" / "dictionary.json").exists())
        saved = json.loads(config_path.read_text(encoding="utf-8"))
        self.assertTrue(saved["train"]["prolog"])
        self.assertEqual(saved["prolog"]["mode"], "prolog")
        self.assertIn("dictionary", saved["prolog"])
        self.assertIn("source_program", saved["prolog"])
        self.assertTrue(saved["prolog"]["source_answers"])

    def test_ontology_conversion_maps_concepts_to_simple_atoms(self) -> None:
        nodes = {
            "thing": {"parent": None},
            "animal": {"parent": "thing"},
            "mammal": {"parent": "animal"},
            "dog": {"parent": "mammal"},
        }
        program = p.program_from_ontology(nodes)
        self.assertTrue(program["consistency"]["ok"])
        self.assertEqual(program["dictionary"]["atoms"]["a"], "thing")
        self.assertEqual(program["dictionary"]["concepts"]["dog"], "d")
        self.assertIn("kante(d, c).", program["program"])
        answers = p.answer_program_queries(program)
        self.assertTrue(any(item["answer"] == "true." for item in answers))
        self.assertTrue(any(item["answer"] == "false." for item in answers))


if __name__ == "__main__":
    unittest.main()
