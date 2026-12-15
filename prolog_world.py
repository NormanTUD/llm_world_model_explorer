#!/usr/bin/env python3
"""
Small, dependency-free Prolog world for graph-true deductive reasoning.

The module generates valid, logically consistent Prolog programs with simple
atom names (a, b, c, ...), an executable subset of Prolog (facts, rules,
conjunction, recursion) and corpus/query helpers for next-token probing.

Generated programs are SWI-Prolog compatible.  The built-in engine is an
honest definite-clause interpreter for the generated fragment; it is not a
full Prolog implementation.
"""

from __future__ import annotations

import json
import pathlib
import random
import re
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

RULES_TEXT = """pfad(X, Y) :-
    kante(X, Y).

pfad(X, Z) :-
    kante(X, Y),
    pfad(Y, Z)."""

BUILTIN_PREDICATES = {"true": 0, "fail": 0, "false": 0}
IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
ATOM_TOKEN_RE = re.compile(r"^[a-z][A-Za-z0-9_]*$")


# ---------------------------------------------------------------------------
# terms, parser and formatter
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PrologVar:
    name: str


@dataclass(frozen=True)
class PrologAtom:
    value: str


@dataclass(frozen=True)
class PrologCompound:
    pred: str
    args: Tuple[Any, ...]

    @property
    def arity(self) -> int:
        return len(self.args)


@dataclass(frozen=True)
class PrologClause:
    head: Any
    body: Tuple[Any, ...]


class PrologSyntaxError(ValueError):
    pass


_TOKEN_RE = re.compile(
    r"""
    (?P<comment>%[^\n]*)
  | (?P<ws>\s+)
  | (?P<neck>:-)
  | (?P<query>\?-)
  | (?P<ident>[A-Za-z_][A-Za-z0-9_]*)
  | (?P<num>-?\d+)
  | (?P<punct>[(),.])
  | (?P<other>.)
    """,
    re.VERBOSE,
)


def _tokenize(text: str) -> List[Tuple[str, str]]:
    tokens: List[Tuple[str, str]] = []
    for match in _TOKEN_RE.finditer(str(text)):
        kind = match.lastgroup or "other"
        value = match.group(0)
        if kind in ("comment", "ws"):
            continue
        if kind == "other":
            raise PrologSyntaxError(f"unexpected character {value!r} at offset {match.start()}")
        tokens.append((kind, value))
    return tokens


class _Parser:
    def __init__(self, tokens: List[Tuple[str, str]]):
        self.tokens = tokens
        self.pos = 0
        self.anon_counter = 0

    def peek(self) -> Optional[Tuple[str, str]]:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def take(self) -> Tuple[str, str]:
        token = self.peek()
        if token is None:
            raise PrologSyntaxError("unexpected end of input")
        self.pos += 1
        return token

    def expect(self, kind: str, value: Optional[str] = None) -> Tuple[str, str]:
        token = self.take()
        if token[0] != kind or (value is not None and token[1] != value):
            wanted = value if value is not None else kind
            raise PrologSyntaxError(f"expected {wanted!r}, got {token[1]!r}")
        return token

    def parse_term(self) -> Any:
        kind, value = self.take()
        if kind == "ident":
            if value[0].isupper() or value[0] == "_":
                if value == "_":
                    self.anon_counter += 1
                    return PrologVar(f"_anon_{self.anon_counter}")
                return PrologVar(value)
            predicate = value
        elif kind == "num":
            return PrologAtom(value)
        else:
            raise PrologSyntaxError(f"expected term, got {value!r}")
        nxt = self.peek()
        if nxt is not None and nxt == ("punct", "("):
            self.take()
            args: List[Any] = []
            if self.peek() == ("punct", ")"):
                raise PrologSyntaxError(f"empty argument list for {predicate}")
            while True:
                args.append(self.parse_term())
                nxt = self.peek()
                if nxt == ("punct", ","):
                    self.take()
                    continue
                break
            self.expect("punct", ")")
            return PrologCompound(predicate, tuple(args))
        return PrologAtom(predicate)

    def parse_goals_until_dot(self) -> List[Any]:
        goals: List[Any] = []
        if self.peek() == ("punct", "."):
            return goals
        while True:
            goals.append(self.parse_term())
            nxt = self.peek()
            if nxt == ("punct", ","):
                self.take()
                if self.peek() == ("punct", "."):
                    raise PrologSyntaxError("trailing comma in goal list")
                continue
            break
        return goals


def parse_program(text: str) -> List[PrologClause]:
    tokens = _tokenize(text)
    parser = _Parser(tokens)
    clauses: List[PrologClause] = []
    while parser.peek() is not None:
        if parser.peek() == ("punct", "."):
            parser.take()
            continue
        head = parser.parse_term()
        if not isinstance(head, (PrologAtom, PrologCompound)):
            raise PrologSyntaxError("clause head must be an atom or predicate")
        body: List[Any] = []
        if parser.peek() and parser.peek()[0] == "neck":
            parser.take()
            body = parser.parse_goals_until_dot()
            if not body:
                raise PrologSyntaxError("rule body is empty")
        parser.expect("punct", ".")
        clauses.append(PrologClause(head, tuple(body)))
    return clauses


def parse_query(query: str) -> Tuple[List[Any], List[str]]:
    text = str(query).strip()
    if text.startswith("?-"):
        text = text[2:].strip()
    if not text:
        raise PrologSyntaxError("empty query")
    tokens = _tokenize(text)
    parser = _Parser(tokens)
    if parser.peek() == ("punct", "."):
        raise PrologSyntaxError("empty query")
    goals = parser.parse_goals_until_dot()
    if parser.peek() == ("punct", "."):
        parser.take()
    if parser.peek() is not None:
        raise PrologSyntaxError(f"unexpected token {parser.peek()[1]!r} after query")
    if not goals:
        raise PrologSyntaxError("empty query")
    variables: List[str] = []
    for term in goals:
        for name in term_variables(term):
            if name.startswith("_anon_"):
                continue
            if name not in variables:
                variables.append(name)
    return goals, variables


def term_variables(term: Any) -> List[str]:
    if isinstance(term, PrologVar):
        return [term.name]
    if isinstance(term, PrologCompound):
        out: List[str] = []
        for arg in term.args:
            for name in term_variables(arg):
                if name not in out:
                    out.append(name)
        return out
    return []


def term_to_text(term: Any) -> str:
    if isinstance(term, PrologVar):
        return term.name
    if isinstance(term, PrologAtom):
        return term.value
    if isinstance(term, PrologCompound):
        return f"{term.pred}({', '.join(term_to_text(arg) for arg in term.args)})"
    return str(term)


def term_predicate(term: Any) -> Optional[Tuple[str, int]]:
    if isinstance(term, PrologAtom):
        return term.value, 0
    if isinstance(term, PrologCompound):
        return term.pred, len(term.args)
    return None


# ---------------------------------------------------------------------------
# unification and resolution
# ---------------------------------------------------------------------------


def _deref(term: Any, subst: Dict[str, Any]) -> Any:
    seen = set()
    while isinstance(term, PrologVar) and term.name in subst and term.name not in seen:
        seen.add(term.name)
        term = subst[term.name]
    return term


def _occurs(name: str, term: Any, subst: Dict[str, Any]) -> bool:
    term = _deref(term, subst)
    if isinstance(term, PrologVar):
        return term.name == name
    if isinstance(term, PrologCompound):
        return any(_occurs(name, arg, subst) for arg in term.args)
    return False


def unify(left: Any, right: Any, subst: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    subst = dict(subst)
    left = _deref(left, subst)
    right = _deref(right, subst)
    if left == right:
        return subst
    if isinstance(left, PrologVar):
        if _occurs(left.name, right, subst):
            return None
        subst[left.name] = right
        return subst
    if isinstance(right, PrologVar):
        if _occurs(right.name, left, subst):
            return None
        subst[right.name] = left
        return subst
    if isinstance(left, PrologCompound) and isinstance(right, PrologCompound):
        if left.pred != right.pred or len(left.args) != len(right.args):
            return None
        current = subst
        for arg_left, arg_right in zip(left.args, right.args):
            current = unify(arg_left, arg_right, current)
            if current is None:
                return None
        return current
    return None


def _rename_clause(clause: PrologClause, suffix: str) -> PrologClause:
    def rename(term: Any) -> Any:
        if isinstance(term, PrologVar):
            return PrologVar(f"{term.name}__{suffix}")
        if isinstance(term, PrologCompound):
            return PrologCompound(term.pred, tuple(rename(arg) for arg in term.args))
        return term

    return PrologClause(rename(clause.head), tuple(rename(goal) for goal in clause.body))


class PrologEngine:
    """Top-down SLD resolution for definite clauses (facts, rules, conjunction)."""

    def __init__(self, program_text: str):
        self.program_text = str(program_text)
        self.clauses = parse_program(self.program_text)
        self.by_predicate: Dict[Tuple[str, int], List[PrologClause]] = {}
        for clause in self.clauses:
            key = term_predicate(clause.head)
            if key is None:
                raise PrologSyntaxError("invalid clause head")
            self.by_predicate.setdefault(key, []).append(clause)

    def solve(
        self,
        query: str,
        max_steps: int = 100000,
        max_depth: int = 400,
        max_solutions: int = 128,
    ) -> Dict[str, Any]:
        goals, query_vars = parse_query(query)
        solutions: List[Dict[str, str]] = []
        seen: set = set()
        state = {"steps": 0, "truncated": False, "depth_hit": False}
        clause_counter = {"n": 0}

        def record(subst: Dict[str, Any]) -> None:
            bindings: Dict[str, str] = {}
            for name in query_vars:
                value = _deref(PrologVar(name), subst)
                if isinstance(value, PrologVar):
                    continue
                bindings[name] = term_to_text(value)
            key = tuple((name, bindings[name]) for name in query_vars if name in bindings)
            if key not in seen:
                seen.add(key)
                solutions.append(bindings)

        def resolve(current_goals: Tuple[Any, ...], subst: Dict[str, Any], depth: int) -> None:
            if len(solutions) >= max_solutions:
                state["truncated"] = True
                return
            if state["steps"] >= max_steps or depth > max_depth:
                state["truncated"] = True
                if depth > max_depth:
                    state["depth_hit"] = True
                return
            if not current_goals:
                record(subst)
                return
            goal = _deref(current_goals[0], subst)
            if isinstance(goal, PrologVar):
                return
            key = term_predicate(goal)
            if key is None:
                return
            if key in (("true", 0), ("fail", 0), ("false", 0)):
                if key[0] == "true":
                    resolve(current_goals[1:], subst, depth + 1)
                return
            for clause in self.by_predicate.get(key, ()):  # type: ignore[arg-type]
                state["steps"] += 1
                if state["steps"] >= max_steps:
                    state["truncated"] = True
                    return
                clause_counter["n"] += 1
                renamed = _rename_clause(clause, str(clause_counter["n"]))
                merged = unify(renamed.head, goal, subst)
                if merged is None:
                    continue
                next_goals = tuple(renamed.body) + current_goals[1:]
                resolve(next_goals, merged, depth + 1)
                if len(solutions) >= max_solutions:
                    state["truncated"] = True
                    return

        resolve(tuple(goals), {}, 0)
        is_true = bool(solutions)
        if not query_vars:
            answer = "true." if is_true else "false."
        elif not solutions:
            answer = "false."
        else:
            formatted = []
            for bindings in solutions:
                parts = [f"{name} = {bindings[name]}" for name in query_vars if name in bindings]
                if parts:
                    formatted.append(", ".join(parts))
            answer = (" ; ".join(formatted) + ".") if formatted else "true."
        return {
            "query": str(query).strip(),
            "query_vars": query_vars,
            "true": is_true,
            "answers": solutions,
            "answer": answer,
            "steps": state["steps"],
            "truncated": bool(state["truncated"]),
            "depth_hit": bool(state["depth_hit"]),
            "engine": "builtin-prolog-subset",
        }


def answer_query(program_text: str, query: str, **kwargs: Any) -> Dict[str, Any]:
    try:
        engine = PrologEngine(program_text)
        result = engine.solve(query, **kwargs)
        result["valid"] = True
        result["error"] = None
        return result
    except Exception as exc:
        return {
            "query": str(query).strip(),
            "query_vars": [],
            "true": False,
            "answers": [],
            "answer": "error.",
            "valid": False,
            "error": str(exc),
            "steps": 0,
            "truncated": False,
            "engine": "builtin-prolog-subset",
        }


# ---------------------------------------------------------------------------
# validation / logical consistency
# ---------------------------------------------------------------------------


def validate_program(program_text: str) -> Dict[str, Any]:
    errors: List[str] = []
    warnings: List[str] = []
    facts: List[str] = []
    rules: List[str] = []
    predicates: Dict[Tuple[str, int], int] = {}
    try:
        clauses = parse_program(program_text)
    except Exception as exc:
        return {
            "ok": False,
            "consistent": False,
            "acyclic": False,
            "errors": [f"syntax error: {exc}"],
            "warnings": [],
            "facts": [],
            "rules": [],
            "predicates": {},
        }
    if not clauses:
        errors.append("program has no clauses")
    clause_keys: Dict[Tuple[Any, ...], int] = {}
    defined = {term_predicate(c.head) for c in clauses if term_predicate(c.head) is not None}
    edges: List[Tuple[str, str]] = []
    ground_facts: Dict[Tuple[str, Tuple[str, ...]], int] = {}
    for clause in clauses:
        head_key = term_predicate(clause.head)
        if head_key is None:
            errors.append(f"invalid head: {term_to_text(clause.head)}")
            continue
        if head_key in BUILTIN_PREDICATES:
            warnings.append(f"redefining built-in predicate {head_key[0]}/{head_key[1]}")
        predicates[head_key] = predicates.get(head_key, 0) + 1
        for goal in clause.body:
            goal_key = term_predicate(goal)
            if goal_key is None:
                errors.append(f"invalid goal in {term_to_text(clause.head)}")
                continue
            predicates[goal_key] = predicates.get(goal_key, 0) + 1
            if goal_key not in defined and goal_key not in BUILTIN_PREDICATES:
                errors.append(
                    f"undefined predicate {goal_key[0]}/{goal_key[1]} in rule for {term_to_text(clause.head)}"
                )
        key = (term_to_text(clause.head), tuple(term_to_text(goal) for goal in clause.body))
        clause_keys[key] = clause_keys.get(key, 0) + 1
        if clause_keys[key] == 2:
            warnings.append(f"duplicate clause: {term_to_text(clause.head)}")
        head_vars = set(term_variables(clause.head))
        body_vars = set()
        for goal in clause.body:
            body_vars.update(term_variables(goal))
        unsafe = head_vars - body_vars
        if clause.body and unsafe:
            errors.append(
                f"unsafe rule for {term_to_text(clause.head)}: head variables {sorted(unsafe)} not bound in body"
            )
        text_clause = term_to_text(clause.head)
        if clause.body:
            rules.append(text_clause + " :- " + ", ".join(term_to_text(g) for g in clause.body) + ".")
        else:
            facts.append(text_clause + ".")
            if head_vars:
                errors.append(f"non-ground fact: {text_clause}.")
            if isinstance(clause.head, PrologCompound) and all(
                isinstance(arg, PrologAtom) for arg in clause.head.args
            ):
                ground_facts[(clause.head.pred, tuple(a.value for a in clause.head.args))] = (
                    ground_facts.get((clause.head.pred, tuple(a.value for a in clause.head.args)), 0) + 1
                )
                if head_key == ("kante", 2):
                    u = clause.head.args[0].value
                    v = clause.head.args[1].value
                    if not (ATOM_TOKEN_RE.match(u) and ATOM_TOKEN_RE.match(v)):
                        errors.append(f"kante/2 arguments must be simple lowercase atoms: {text_clause}")
                    else:
                        edges.append((u, v))
    # arity consistency
    by_name: Dict[str, set] = {}
    for (name, arity) in predicates:
        by_name.setdefault(name, set()).add(arity)
    for name, arities in by_name.items():
        if len(arities) > 1:
            errors.append(f"predicate {name} used with inconsistent arities: {sorted(arities)}")
    # obvious contradictory positive/negative fact pairs
    for (pred, args), _count in ground_facts.items():
        for prefix in ("nicht_", "not_"):
            if pred.startswith(prefix):
                base = pred[len(prefix):]
                if (base, args) in ground_facts:
                    errors.append(f"contradictory facts: {pred}({', '.join(args)}) and {base}({', '.join(args)})")
    # cycle check for kante/2 (guarantees left-recursive pfad/2 terminates)
    acyclic = True
    if edges:
        adjacency: Dict[str, List[str]] = {}
        for u, v in edges:
            if u == v:
                errors.append(f"self-loop in kante/2: kante({u}, {v})")
                acyclic = False
            adjacency.setdefault(u, []).append(v)
        visiting: set = set()
        visited: set = set()

        def visit(node: str, path: List[str]) -> None:
            nonlocal acyclic
            if node in visiting:
                cycle = " -> ".join(path + [node])
                errors.append(f"cycle in kante/2: {cycle}")
                acyclic = False
                return
            if node in visited:
                return
            visiting.add(node)
            for nxt in adjacency.get(node, []):
                visit(nxt, path + [node])
            visiting.remove(node)
            visited.add(node)

        for node in list(adjacency):
            visit(node, [])
    consistent = not errors
    return {
        "ok": not errors,
        "consistent": consistent,
        "acyclic": acyclic,
        "errors": errors,
        "warnings": warnings,
        "facts": facts,
        "rules": rules,
        "predicates": {f"{name}/{arity}": count for (name, arity), count in sorted(predicates.items())},
        "edge_count": len(edges),
        "edges": edges,
        "clause_count": len(clauses),
    }


# ---------------------------------------------------------------------------
# program generation
# ---------------------------------------------------------------------------


def atom_names(count: int) -> List[str]:
    count = max(1, int(count))
    names: List[str] = []
    index = 0
    while len(names) < count:
        value = index
        letters = []
        while True:
            letters.append(chr(ord("a") + (value % 26)))
            value = value // 26 - 1
            if value < 0:
                break
        names.append("".join(reversed(letters)))
        index += 1
    return names


def render_program(
    edges: Sequence[Sequence[str]],
    title: Optional[str] = None,
) -> str:
    lines: List[str] = []
    if title:
        lines.append(f"% {title}")
    for edge in edges:
        lines.append(f"kante({edge[0]}, {edge[1]}).")
    if lines:
        lines.append("")
    lines.append(RULES_TEXT)
    return "\n".join(lines) + "\n"


def _dictionary_for(atom_to_concept: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    mapping = atom_to_concept or {}
    reverse = {concept: atom for atom, concept in mapping.items() if concept}
    return {
        "predicates": {"kante": 2, "pfad": 2},
        "rules": [
            "pfad(X, Y) :- kante(X, Y).",
            "pfad(X, Z) :- kante(X, Y), pfad(Y, Z).",
        ],
        "atoms": dict(mapping),
        "concepts": reverse,
    }


def generate_program(
    seed: int = 1337,
    depth: int = 4,
    nodes: Optional[int] = None,
    edges: Optional[int] = None,
    program_id: Optional[int] = None,
    include_header: bool = True,
) -> Dict[str, Any]:
    rng = random.Random(int(seed))
    depth = max(1, int(depth))
    if nodes is None:
        node_count = max(depth + 1, 6)
    else:
        node_count = max(2, int(nodes))
    depth = min(depth, node_count - 1)
    names = atom_names(node_count)
    order = list(names)
    rng.shuffle(order)
    path = order[: depth + 1]
    edge_set = {(path[i], path[i + 1]) for i in range(len(path) - 1)}
    positions = {name: index for index, name in enumerate(order)}
    forward_pairs = [
        (order[i], order[j])
        for i in range(node_count)
        for j in range(i + 1, node_count)
        if (order[i], order[j]) not in edge_set
    ]
    max_edges = node_count * (node_count - 1) // 2
    if edges is not None and int(edges) > 0:
        target_edges = max(len(edge_set), min(int(edges), max_edges))
    else:
        extra = rng.randint(0, max(1, min(5, node_count)))
        target_edges = min(max_edges, len(edge_set) + extra)
    extra_needed = max(0, target_edges - len(edge_set))
    if extra_needed and forward_pairs:
        rng.shuffle(forward_pairs)
        for pair in forward_pairs[:extra_needed]:
            edge_set.add(pair)
    edge_list = sorted(edge_set, key=lambda pair: (positions[pair[0]], positions[pair[1]], pair[0], pair[1]))
    title = f"program {program_id if program_id is not None else ''} seed {seed} depth {depth}".replace("  ", " ")
    program_text = render_program(edge_list, title=title if include_header else None)
    consistency = validate_program(program_text)
    dictionary = _dictionary_for({name: name for name in names})
    return {
        "id": program_id,
        "seed": int(seed),
        "depth": depth,
        "nodes": names,
        "order": order,
        "path": path,
        "path_start": path[0],
        "path_end": path[-1],
        "edges": [list(edge) for edge in edge_list],
        "facts": [f"kante({u}, {v})." for u, v in edge_list],
        "rules": [
            "pfad(X, Y) :- kante(X, Y).",
            "pfad(X, Z) :- kante(X, Y), pfad(Y, Z).",
        ],
        "program": program_text,
        "dictionary": dictionary,
        "consistency": consistency,
    }


def generate_programs(
    count: int = 5,
    seed: int = 1337,
    depth: int = 4,
    nodes: Optional[int] = None,
    edges: Optional[int] = None,
) -> List[Dict[str, Any]]:
    count = max(1, int(count))
    programs: List[Dict[str, Any]] = []
    seen: set = set()
    for index in range(count):
        attempt = 0
        program = None
        while attempt < 2000:
            attempt_seed = int(seed) + index * 104729 + attempt * 7919
            attempt_nodes = nodes
            if attempt >= 50 and nodes is None:
                attempt_nodes = max(depth + 1, 6) + 1 + (attempt // 50)
            candidate = generate_program(
                attempt_seed,
                depth=depth,
                nodes=attempt_nodes,
                edges=edges,
                program_id=index,
            )
            if candidate["program"] not in seen:
                program = candidate
                break
            attempt += 1
        if program is None:
            raise RuntimeError(
                f"could not generate {count} distinct Prolog programs with depth={depth}; "
                "increase --nodes or request fewer programs"
            )
        seen.add(program["program"])
        programs.append(program)
    return programs


def program_from_ontology(
    nodes: Dict[str, Dict[str, Any]],
    program_id: Optional[int] = 0,
) -> Dict[str, Any]:
    concept_names = [name for name in nodes if name]
    atoms = atom_names(len(concept_names) or 1)
    atom_to_concept = {atom: concept for atom, concept in zip(atoms, concept_names)}
    concept_to_atom = {concept: atom for atom, concept in atom_to_concept.items()}
    edges: List[Tuple[str, str]] = []
    for child in concept_names:
        parent = (nodes.get(child) or {}).get("parent")
        if parent and parent in concept_to_atom:
            edges.append((concept_to_atom[child], concept_to_atom[parent]))
    edges = sorted(set(edges))
    program_text = render_program(edges, title="ontology-derived Prolog program")
    consistency = validate_program(program_text)
    # pick a deepest node as a useful query subject
    depth_cache: Dict[str, int] = {}

    def node_depth(name: str) -> int:
        if name in depth_cache:
            return depth_cache[name]
        parent = (nodes.get(name) or {}).get("parent")
        if not parent or parent not in nodes:
            depth_cache[name] = 0
        else:
            depth_cache[name] = 1 + node_depth(parent)
        return depth_cache[name]

    deepest = max(concept_names, key=node_depth) if concept_names else None
    root = None
    if concept_names:
        roots = [name for name in concept_names if not (nodes.get(name) or {}).get("parent")]
        root = roots[0] if roots else None
    return {
        "id": program_id,
        "seed": None,
        "depth": node_depth(deepest) if deepest else 0,
        "nodes": atoms[: len(concept_names)],
        "edges": [list(edge) for edge in edges],
        "facts": [f"kante({u}, {v})." for u, v in edges],
        "rules": [
            "pfad(X, Y) :- kante(X, Y).",
            "pfad(X, Z) :- kante(X, Y), pfad(Y, Z).",
        ],
        "program": program_text,
        "dictionary": _dictionary_for(atom_to_concept),
        "atom_to_concept": atom_to_concept,
        "concept_to_atom": concept_to_atom,
        "deepest_concept": deepest,
        "deepest_atom": concept_to_atom.get(deepest) if deepest else None,
        "root_concept": root,
        "root_atom": concept_to_atom.get(root) if root else None,
        "consistency": consistency,
    }


# ---------------------------------------------------------------------------
# query generation and execution
# ---------------------------------------------------------------------------


def first_answer_token(text: str) -> str:
    match = re.search(r"[A-Za-z_][A-Za-z0-9_]*", str(text or ""))
    return match.group(0) if match else ""


def normalize_answer(text: str) -> str:
    value = re.sub(r"\s+", " ", str(text or "").strip())
    if value.endswith("."):
        value = value[:-1].strip()
    return value


def check_answer(expected: str, continuation: str) -> Tuple[bool, str]:
    raw_got = re.sub(r"\s+", " ", str(continuation or "").strip())
    want = normalize_answer(expected)
    if not raw_got.endswith("."):
        return False, f"missing final dot (expected {want}.)"
    got = normalize_answer(raw_got)
    if got == want:
        return True, f"exact answer: {want or 'empty'}"
    return False, f"expected {want}. got {got or 'empty'}"


def default_queries(program: Dict[str, Any], rng: Optional[random.Random] = None) -> List[str]:
    edges = program.get("edges") or []
    queries: List[str] = []
    if program.get("path_start") and program.get("path_end"):
        start, end = program["path_start"], program["path_end"]
        queries.append(f"pfad({start}, {end})")
        queries.append(f"pfad({end}, {start})")
    if edges:
        u, v = edges[0]
        queries.append(f"kante({u}, {v})")
    if program.get("deepest_atom") and program.get("root_atom"):
        queries.append(f"pfad({program['deepest_atom']}, {program['root_atom']})")
        queries.append(f"pfad({program['root_atom']}, {program['deepest_atom']})")
    if not queries:
        nodes = program.get("nodes") or []
        if len(nodes) >= 2:
            queries = [f"pfad({nodes[0]}, {nodes[-1]})", f"pfad({nodes[-1]}, {nodes[0]})"]
    if rng is not None and program.get("path_start"):
        queries.append(f"pfad({program['path_start']}, X)")
    deduped: List[str] = []
    for query in queries:
        if query not in deduped:
            deduped.append(query)
    return deduped


def answer_program_queries(
    program: Dict[str, Any],
    queries: Optional[Sequence[str]] = None,
    include_binding: bool = True,
) -> List[Dict[str, Any]]:
    query_list = list(queries) if queries else default_queries(program)
    if include_binding and program.get("path_start"):
        binding_query = f"pfad({program['path_start']}, X)"
        if binding_query not in query_list:
            query_list.append(binding_query)
    results: List[Dict[str, Any]] = []
    for query in query_list:
        result = answer_query(program["program"], query)
        result["expected"] = result.get("answer", "error.")
        result["expected_token"] = first_answer_token(result.get("answer", ""))
        result["category"] = _query_category(query, result)
        results.append(result)
    return results


def _query_category(query: str, result: Dict[str, Any]) -> str:
    if "?" in query:
        return "invalid"
    if re.match(r"^\s*pfad\s*\(", query):
        if result.get("query_vars"):
            return "path_binding"
        return "path_true" if result.get("true") else "path_false"
    if re.match(r"^\s*kante\s*\(", query):
        return "edge_true" if result.get("true") else "edge_false"
    if result.get("query_vars"):
        return "binding"
    return "true" if result.get("true") else "false"


def _queries_for_program(
    program: Dict[str, Any],
    engine: PrologEngine,
    rng: random.Random,
    queries_per_program: int,
) -> List[Tuple[str, str]]:
    start = program.get("path_start")
    end = program.get("path_end")
    edges = program.get("edges") or []
    queries: List[Tuple[str, str]] = []
    if start and end:
        queries.append((f"pfad({start}, {end})", "path_true"))
        queries.append((f"pfad({end}, {start})", "path_false"))
    if edges:
        u, v = edges[0]
        queries.append((f"kante({u}, {v})", "edge_true"))
    nodes = program.get("nodes") or []
    if len(nodes) >= 2:
        for _ in range(8):
            a, b = rng.choice(nodes), rng.choice(nodes)
            if a == b:
                continue
            res = engine.solve(f"pfad({a}, {b})", max_steps=10000)
            if res["answer"] not in ("true.", "false."):
                continue
            kind = "reach_true" if res["true"] else "reach_false"
            pair = (f"pfad({a}, {b})", kind)
            if pair not in queries:
                queries.append(pair)
                break
    if start and queries_per_program >= 4:
        queries.append((f"pfad({start}, X)", "path_binding"))
    # deterministic balance true/false
    while len(queries) < queries_per_program:
        if len(queries) % 2 == 0 and start and end:
            queries.append((f"kante({end}, {start})", "edge_false"))
        else:
            queries.append((f"pfad({start}, {start})", "self_negative"))
        if len(queries) > 16:
            break
    return queries[:queries_per_program]


def build_prolog_corpus(
    count: int = 60,
    seed: int = 1337,
    max_depth: int = 8,
    queries_per_program: int = 3,
) -> Tuple[str, Dict[str, Any]]:
    count = max(1, int(count))
    max_depth = max(1, int(max_depth))
    queries_per_program = max(1, int(queries_per_program))
    rng = random.Random(int(seed))
    programs: List[Dict[str, Any]] = []
    examples: List[Dict[str, Any]] = []
    seen: set = set()
    text_blocks: List[str] = []
    for index in range(count):
        depth = 1 + (index % max_depth)
        attempt = 0
        program = None
        while attempt < 2000:
            attempt_seed = int(seed) + index * 104729 + attempt * 7919
            candidate = generate_program(
                attempt_seed,
                depth=depth,
                program_id=index,
            )
            if candidate["program"] not in seen:
                program = candidate
                break
            attempt += 1
        if program is None:
            raise RuntimeError(f"could not generate distinct Prolog program {index}")
        seen.add(program["program"])
        if not program["consistency"].get("ok"):
            raise RuntimeError(
                f"generated an inconsistent program: {program['consistency'].get('errors')}"
            )
        engine = PrologEngine(program["program"])
        pending = _queries_for_program(program, engine, rng, queries_per_program)
        stored_program = {
            key: value
            for key, value in program.items()
            if key not in ("order",)
        }
        programs.append(stored_program)
        for query_index, (query, kind) in enumerate(pending):
            result = answer_query(program["program"], query)
            if not result.get("valid"):
                raise RuntimeError(f"Prolog query failed: {query}: {result.get('error')}")
            prompt = f"{program['program']}\n?- {query}.\n"
            example_id = len(examples)
            expected = result["answer"]
            example = {
                "id": example_id,
                "program_id": program["id"],
                "query": query,
                "query_kind": kind,
                "category": kind,
                "expected": expected,
                "expected_token": first_answer_token(expected),
                "answer": expected,
                "true": bool(result.get("true")),
                "solutions": result.get("answers", []),
                "query_result": {
                    "query": query,
                    "answer": expected,
                    "true": bool(result.get("true")),
                    "answers": result.get("answers", []),
                    "steps": result.get("steps", 0),
                    "truncated": bool(result.get("truncated")),
                },
                "prompt": prompt,
            }
            examples.append(example)
            text_blocks.append(prompt + expected + "\n")
    metadata = {
        "type": "prolog",
        "mode": "prolog",
        "seed": int(seed),
        "max_depth": max_depth,
        "program_count": len(programs),
        "example_count": len(examples),
        "queries_per_program": queries_per_program,
        "consistent": all(p.get("consistency", {}).get("ok") for p in programs),
        "engine": "builtin definite-clause Prolog subset (programs are SWI-Prolog compatible)",
        "dictionary": {
            "predicates": {"kante": 2, "pfad": 2},
            "rules": [
                "pfad(X, Y) :- kante(X, Y).",
                "pfad(X, Z) :- kante(X, Y), pfad(Y, Z).",
            ],
            "atoms": {str(p["id"]): p.get("dictionary", {}).get("atoms", {}) for p in programs},
        },
        "programs": programs,
        "examples": examples,
    }
    return "\n".join(text_blocks), metadata


def build_prolog_corpus_from_ontology(
    nodes: Dict[str, Dict[str, Any]],
    count: int = 60,
    seed: int = 1337,
    max_depth: int = 8,
    queries_per_program: int = 3,
) -> Tuple[str, Dict[str, Any]]:
    count = max(1, int(count))
    max_depth = max(1, int(max_depth))
    queries_per_program = max(1, int(queries_per_program))
    rng = random.Random(int(seed))
    base = program_from_ontology(nodes, program_id=0)
    if not base["consistency"].get("ok"):
        raise RuntimeError(
            "ontology graph cannot be converted to a consistent Prolog program: "
            + "; ".join(base["consistency"].get("errors") or [])
        )
    programs: List[Dict[str, Any]] = [base]
    examples: List[Dict[str, Any]] = []
    text_blocks: List[str] = []

    def add_program_examples(program: Dict[str, Any], query_pairs: Sequence[Tuple[str, str]]) -> None:
        for query, kind in query_pairs:
            result = answer_query(program["program"], query)
            if not result.get("valid"):
                raise RuntimeError(f"Prolog query failed: {query}: {result.get('error')}")
            expected = result["answer"]
            prompt = f"{program['program']}\n?- {query}.\n"
            examples.append({
                "id": len(examples),
                "program_id": program["id"],
                "query": query,
                "query_kind": kind,
                "category": kind,
                "expected": expected,
                "expected_token": first_answer_token(expected),
                "answer": expected,
                "true": bool(result.get("true")),
                "solutions": result.get("answers", []),
                "query_result": {
                    "query": query,
                    "answer": expected,
                    "true": bool(result.get("true")),
                    "answers": result.get("answers", []),
                    "steps": result.get("steps", 0),
                    "truncated": bool(result.get("truncated")),
                },
                "prompt": prompt,
            })
            text_blocks.append(prompt + expected + "\n")

    base_pairs: List[Tuple[str, str]] = []
    deepest = base.get("deepest_atom")
    root = base.get("root_atom")
    if deepest and root:
        base_pairs.append((f"pfad({deepest}, {root})", "ont_path_true"))
        base_pairs.append((f"pfad({root}, {deepest})", "ont_path_false"))
    if base.get("edges"):
        u, v = base["edges"][0]
        base_pairs.append((f"kante({u}, {v})", "ont_edge_true"))
        base_pairs.append((f"kante({v}, {u})", "ont_edge_false"))
    if deepest:
        base_pairs.append((f"pfad({deepest}, X)", "ont_path_binding"))
    for query in default_queries(base):
        kind = _query_category(query, answer_query(base["program"], query))
        pair = (query, kind)
        if pair not in base_pairs:
            base_pairs.append(pair)
    add_program_examples(base, base_pairs[: max(queries_per_program, min(len(base_pairs), 5))])

    seen = {base["program"]}
    for index in range(1, count):
        depth = 1 + ((index - 1) % max_depth)
        attempt = 0
        program = None
        while attempt < 2000:
            candidate = generate_program(
                int(seed) + index * 104729 + attempt * 7919,
                depth=depth,
                program_id=index,
            )
            if candidate["program"] not in seen:
                program = candidate
                break
            attempt += 1
        if program is None:
            raise RuntimeError(f"could not generate distinct Prolog program {index}")
        seen.add(program["program"])
        if not program["consistency"].get("ok"):
            raise RuntimeError(
                f"generated an inconsistent program: {program['consistency'].get('errors')}"
            )
        programs.append({
            key: value for key, value in program.items() if key not in ("order",)
        })
        engine = PrologEngine(program["program"])
        pairs = _queries_for_program(program, engine, rng, queries_per_program)
        add_program_examples(program, pairs)

    dictionary = dict(base.get("dictionary") or _dictionary_for())
    dictionary["programs"] = {
        str(program.get("id")): (program.get("dictionary") or {}).get("atoms", {})
        for program in programs
    }
    metadata = {
        "type": "prolog",
        "mode": "prolog",
        "seed": int(seed),
        "max_depth": max_depth,
        "program_count": len(programs),
        "example_count": len(examples),
        "queries_per_program": queries_per_program,
        "consistent": all(p.get("consistency", {}).get("ok") for p in programs),
        "ontology": True,
        "engine": "builtin definite-clause Prolog subset (programs are SWI-Prolog compatible)",
        "dictionary": dictionary,
        "programs": programs,
        "examples": examples,
    }
    return "\n".join(text_blocks), metadata


def write_prolog_corpus_from_ontology(
    path: pathlib.Path,
    nodes: Dict[str, Dict[str, Any]],
    count: int = 60,
    seed: int = 1337,
    max_depth: int = 8,
    queries_per_program: int = 3,
) -> Dict[str, Any]:
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text, metadata = build_prolog_corpus_from_ontology(
        nodes,
        count=count,
        seed=seed,
        max_depth=max_depth,
        queries_per_program=queries_per_program,
    )
    path.write_text(text, encoding="utf-8")
    sidecar = path.with_suffix(".prolog.json")
    sidecar.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return {
        "path": str(path),
        "sidecar": str(sidecar),
        "bytes": len(text),
        "programs": metadata["program_count"],
        "examples": metadata["example_count"],
        "metadata": metadata,
    }


def write_prolog_corpus(
    path: pathlib.Path,
    count: int = 60,
    seed: int = 1337,
    max_depth: int = 8,
    queries_per_program: int = 3,
) -> Dict[str, Any]:
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text, metadata = build_prolog_corpus(
        count=count,
        seed=seed,
        max_depth=max_depth,
        queries_per_program=queries_per_program,
    )
    path.write_text(text, encoding="utf-8")
    sidecar = path.with_suffix(".prolog.json")
    sidecar.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return {
        "path": str(path),
        "sidecar": str(sidecar),
        "bytes": len(text),
        "programs": metadata["program_count"],
        "examples": metadata["example_count"],
        "metadata": metadata,
    }


# ---------------------------------------------------------------------------
# context for model probing / dashboard / CLI
# ---------------------------------------------------------------------------


def prolog_sidecar_for(data_path: pathlib.Path) -> pathlib.Path:
    data_path = pathlib.Path(data_path)
    return data_path.with_suffix(".prolog.json")


def is_prolog_path(data_path: pathlib.Path) -> bool:
    path = pathlib.Path(data_path)
    suffix = path.suffix.lower()
    return (
        prolog_sidecar_for(path).exists()
        or path.with_suffix(".pl.json").exists()
        or suffix in (".pl", ".prolog")
    )


def load_prolog_context(data_path: pathlib.Path) -> Optional["PrologContext"]:
    path = pathlib.Path(data_path)
    candidates = [prolog_sidecar_for(path), path.with_suffix(".pl.json")]
    for sidecar in candidates:
        if sidecar.exists():
            try:
                metadata = json.loads(sidecar.read_text(encoding="utf-8"))
                if metadata.get("type") == "prolog" or metadata.get("programs"):
                    return PrologContext(metadata, data_path=path)
            except Exception:
                return None
    if path.suffix.lower() in (".pl", ".prolog") and path.exists():
        try:
            text = path.read_text(encoding="utf-8")
        except Exception:
            return None
        if not text.strip():
            return None
        consistency = validate_program(text)
        program_info = {
            "id": 0,
            "program": text,
            "edges": consistency.get("edges", []),
            "nodes": sorted({arg for edge in consistency.get("edges", []) for arg in edge}),
            "consistency": consistency,
            "dictionary": _dictionary_for(),
        }
        queries = default_queries(program_info)
        queries = [q for q in queries if not q.endswith("X)")] or [
            f"pfad({program_info['nodes'][0]}, {program_info['nodes'][-1]})"
            if len(program_info.get("nodes", [])) >= 2
            else "true"
        ]
        examples = []
        for query in queries:
            result = answer_query(text, query)
            examples.append({
                "id": len(examples),
                "program_id": 0,
                "query": query,
                "category": _query_category(query, result),
                "query_kind": _query_category(query, result),
                "expected": result.get("answer", "error."),
                "expected_token": first_answer_token(result.get("answer", "")),
                "answer": result.get("answer", "error."),
                "true": bool(result.get("true")),
                "solutions": result.get("answers", []),
                "query_result": result,
                "prompt": f"{text}\n?- {query}.\n",
            })
        metadata = {
            "type": "prolog",
            "mode": "prolog",
            "seed": None,
            "max_depth": 0,
            "program_count": 1,
            "example_count": len(examples),
            "queries_per_program": len(examples),
            "consistent": consistency.get("ok", False),
            "engine": "builtin definite-clause Prolog subset (programs are SWI-Prolog compatible)",
            "dictionary": _dictionary_for(),
            "programs": [program_info],
            "examples": examples,
        }
        return PrologContext(metadata, data_path=path)
    return None


class PrologContext:
    def __init__(self, metadata: Dict[str, Any], data_path: Optional[pathlib.Path] = None):
        self.metadata = metadata or {}
        self.data_path = pathlib.Path(data_path) if data_path is not None else None
        self.programs = list(self.metadata.get("programs") or [])
        self.program_by_id = {int(item.get("id", index)): item for index, item in enumerate(self.programs)}
        self.examples = list(self.metadata.get("examples") or [])
        for index, example in enumerate(self.examples):
            example.setdefault("id", index)
            program = self.program_by_id.get(int(example.get("program_id", 0)), self.programs[0] if self.programs else None)
            if program is not None:
                example.setdefault("prompt", f"{program.get('program', '')}\n?- {example.get('query', '' )}.\n")
            example.setdefault("answer", example.get("expected", ""))
            example.setdefault("expected", example.get("answer", ""))
            example.setdefault("expected_token", first_answer_token(example.get("expected", "")))
            example.setdefault("category", example.get("query_kind", "query"))

    @property
    def consistent(self) -> bool:
        return bool(self.metadata.get("consistent", all(p.get("consistency", {}).get("ok") for p in self.programs)))

    @property
    def dictionary(self) -> Dict[str, Any]:
        return self.metadata.get("dictionary") or {}

    def program_for_id(self, program_id: int) -> Optional[Dict[str, Any]]:
        return self.program_by_id.get(int(program_id))

    def quality_tests(self, limit: int = 100) -> List[Dict[str, Any]]:
        items = list(self.examples)
        if not items and self.programs:
            program = self.programs[0]
            for result in answer_program_queries(program):
                if result.get("query") and result.get("valid"):
                    items.append({
                        "prompt": f"{program['program']}\n?- {result['query']}.\n",
                        "query": result["query"],
                        "expected": result["answer"],
                        "expected_token": result.get("expected_token", first_answer_token(result["answer"])),
                        "category": result.get("category", "prolog"),
                        "answer": result["answer"],
                    })
        return items[: max(0, int(limit))]

    def prompt_examples(self, limit: int = 30) -> List[str]:
        prompts: List[str] = []
        seen: set = set()
        for item in self.quality_tests(max(limit * 2, limit)):
            prompt = str(item.get("prompt", ""))
            if prompt and prompt not in seen:
                seen.add(prompt)
                prompts.append(prompt)
            if len(prompts) >= limit:
                break
        return prompts

    def answer_prompt(self, prompt: str) -> Dict[str, Any]:
        text = str(prompt or "")
        marker = text.rfind("?-")
        if marker == -1:
            return {
                "valid": False,
                "error": "no Prolog query ('?- ... .') found in prompt",
                "answer": "error.",
                "expected": "error.",
                "expected_token": "",
            }
        program_text = text[:marker].strip()
        query_part = text[marker + 2 :].strip()
        query_part = query_part.split("\n", 1)[0].strip()
        if query_part.endswith("."):
            query_part = query_part[:-1].strip()
        result = answer_query(program_text, query_part)
        result["program"] = program_text
        result["query_text"] = query_part
        result["expected"] = result.get("answer", "error.")
        result["expected_token"] = first_answer_token(result.get("answer", ""))
        result["category"] = _query_category(query_part, result)
        return result

    def evaluate(
        self,
        prompt: str,
        continuation: str,
        expected: Optional[str] = None,
    ) -> Tuple[bool, str, Dict[str, Any]]:
        info = self.answer_prompt(prompt)
        target = expected if expected is not None else info.get("expected", "")
        ok, rule = check_answer(target, continuation)
        if not info.get("valid"):
            return False, f"Prolog execution failed: {info.get('error')}", info
        if ok:
            info_text = f"Prolog executed {info.get('query_text', '')} -> {normalize_answer(target)}; model predicted {normalize_answer(continuation)}"
        else:
            info_text = f"Prolog executed {info.get('query_text', '')} -> {normalize_answer(target)}; {rule}"
        return ok, info_text, info

    def random_tests(
        self,
        count: int = 20,
        seed: int = 1337,
        max_depth: int = 8,
        queries_per_program: int = 1,
    ) -> List[Dict[str, Any]]:
        count = max(1, int(count))
        rng = random.Random(int(seed))
        rows: List[Dict[str, Any]] = []
        seen: set = set()
        attempts = 0
        while len(rows) < count and attempts < max(50, count * 20):
            attempts += 1
            depth = rng.randint(1, max(1, int(max_depth)))
            program = generate_program(
                seed=int(seed) + attempts * 104729,
                depth=depth,
                program_id=len(rows),
            )
            if not program["consistency"].get("ok"):
                continue
            engine = PrologEngine(program["program"])
            choices = _queries_for_program(program, engine, rng, max(1, queries_per_program))
            for query, kind in choices:
                if len(rows) >= count:
                    break
                result = answer_query(program["program"], query)
                if not result.get("valid"):
                    continue
                key = (program["program"], query)
                if key in seen:
                    continue
                seen.add(key)
                prompt = f"{program['program']}\n?- {query}.\n"
                rows.append({
                    "id": len(rows),
                    "program_id": program["id"],
                    "program": program["program"],
                    "query": query,
                    "query_kind": kind,
                    "category": kind,
                    "prompt": prompt,
                    "target": query,
                    "expected": result["answer"],
                    "answer": result["answer"],
                    "expected_token": first_answer_token(result["answer"]),
                    "true": bool(result.get("true")),
                    "solutions": result.get("answers", []),
                    "query_result": result,
                    "depth": program["depth"],
                })
        return rows

    def summary_dict(self) -> Dict[str, Any]:
        depth_values = [
            int(p.get("depth") or p.get("consistency", {}).get("edge_count") or 0)
            for p in self.programs
        ]
        return {
            "mode": "prolog",
            "program_count": len(self.programs),
            "example_count": len(self.examples),
            "consistent": self.consistent,
            "max_depth": max(depth_values) if depth_values else 0,
            "queries_per_program": self.metadata.get("queries_per_program"),
            "engine": self.metadata.get("engine", "builtin definite-clause Prolog subset"),
            "dictionary": self.dictionary,
        }


def bundle_from_context(
    context: PrologContext,
    count: int = 5,
    seed: int = 1337,
    depth: int = 4,
    query: Optional[str] = None,
) -> Dict[str, Any]:
    summary = context.summary_dict()
    ontology_program = context.programs[0] if context.programs else None
    generated = generate_programs(count=count, seed=seed, depth=depth)
    generated_bundles = []
    for program in generated:
        queries = [query] if query else default_queries(program)
        answers = answer_program_queries(
            program, queries=queries, include_binding=not bool(query)
        )
        generated_bundles.append({
            "id": program["id"],
            "seed": program["seed"],
            "depth": program["depth"],
            "nodes": program["nodes"],
            "edges": program["edges"],
            "program": program["program"],
            "dictionary": program["dictionary"],
            "consistency": program["consistency"],
            "answers": answers,
        })
    ontology_answers = []
    if ontology_program:
        queries = [query] if query else default_queries(ontology_program)
        ontology_answers = answer_program_queries(
            ontology_program, queries=queries, include_binding=not bool(query)
        )
    return {
        "mode": "prolog",
        "summary": summary,
        "source_program": ontology_program["program"] if ontology_program else None,
        "source_program_id": ontology_program.get("id") if ontology_program else None,
        "source_dictionary": (ontology_program or {}).get("dictionary", {}),
        "source_consistency": (ontology_program or {}).get("consistency", {}),
        "source_answers": ontology_answers,
        "generated": generated_bundles,
        "queries": [query] if query else [],
        "engine": summary.get("engine"),
    }


__all__ = [
    "PrologEngine",
    "PrologContext",
    "PrologSyntaxError",
    "answer_program_queries",
    "answer_query",
    "atom_names",
    "bundle_from_context",
    "build_prolog_corpus",
    "build_prolog_corpus_from_ontology",
    "check_answer",
    "default_queries",
    "first_answer_token",
    "generate_program",
    "generate_programs",
    "is_prolog_path",
    "load_prolog_context",
    "normalize_answer",
    "program_from_ontology",
    "prolog_sidecar_for",
    "render_program",
    "validate_program",
    "write_prolog_corpus",
    "write_prolog_corpus_from_ontology",
]
