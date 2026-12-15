#!/usr/bin/env python3
"""
worldllm.py - a self-bootstrapping world-model LLM trainer.

This implementation uses autograd + NumPy, so it runs on Alpine/musl and
other systems without a glibc PyTorch build.  On first use uv installs
the dependencies and the script transparently restarts itself.

Examples:
    python3 worldllm.py train --run 001
    python3 worldllm.py train --run 002 --layers 4 --heads 4 --embd 128 \
        --block-size 64 --batch-size 16 --steps 2000
    python3 worldllm.py sample --run 001 --prompt "a whale is a mammal so it is an"
    python3 worldllm.py play --run 001
    python3 worldllm.py list
    python3 worldllm.py summary --run 001
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import pathlib
import pickle
import random
import re
import resource
import shutil
import socket
import subprocess
import sys
import time
import traceback
import urllib.request
import threading
import uuid
from html import escape as html_escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse
from dataclasses import asdict, dataclass, fields
from typing import Any, Dict, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# self bootstrap with uv
# ---------------------------------------------------------------------------

SCRIPT_PATH = pathlib.Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parent
DEFAULT_DATA = PROJECT_ROOT / "world.txt"
DEFAULT_RUNS = PROJECT_ROOT / "runs"
VENV_DIR = PROJECT_ROOT / ".venv-worldllm"

_VERSION_FILES = (
    "worldllm.py",
    "atlas_analysis.py",
    "prolog_world.py",
    "generate_ontology_50.py",
    "start_test_run",
    "enable_gpu.sh",
)


def code_version(root: Optional[pathlib.Path] = None) -> str:
    base = pathlib.Path(root) if root is not None else PROJECT_ROOT
    digest = hashlib.sha1()
    for name in _VERSION_FILES:
        path = base / name
        if path.exists():
            digest.update(name.encode("ascii", "ignore"))
            digest.update(path.read_bytes())
    return digest.hexdigest()[:12]


CODE_VERSION = code_version()


def git_pull_repository(repo_root: Optional[pathlib.Path] = None) -> Dict[str, Any]:
    root = pathlib.Path(repo_root) if repo_root is not None else PROJECT_ROOT
    version_before = code_version(root)

    def head() -> str:
        try:
            return subprocess.check_output(
                ["git", "-C", str(root), "rev-parse", "HEAD"],
                text=True, stderr=subprocess.DEVNULL, timeout=10,
            ).strip()
        except Exception:
            return ""

    if not (root / ".git").exists():
        return {
            "ok": False, "changed": False, "status": "error",
            "message": "No git repository found next to worldllm.py.",
            "output": "", "version_before": version_before, "version_after": version_before,
            "needs_reload": False,
        }
    if shutil.which("git") is None:
        return {
            "ok": False, "changed": False, "status": "error",
            "message": "git is not installed or not on PATH.",
            "output": "", "version_before": version_before, "version_after": version_before,
            "needs_reload": False,
        }
    before = head()
    try:
        result = subprocess.run(
            ["git", "-C", str(root), "pull", "--ff-only"],
            capture_output=True, text=True, timeout=90,
        )
        output = "\n".join(part for part in (result.stdout, result.stderr) if part).strip()
        after = head()
        version_after = code_version(root)
        changed = bool((before and after and before != after) or version_after != version_before)
        if result.returncode == 0:
            if changed:
                status = "pulled"
                message = "Pulled new changes."
            else:
                status = "up_to_date"
                message = "Already up to date."
        else:
            status = "error"
            message = "git pull failed. Working tree may be dirty, detached, or offline."
        return {
            "ok": result.returncode == 0,
            "changed": changed,
            "status": status,
            "message": message,
            "output": output,
            "head_before": before,
            "head_after": after,
            "version_before": version_before,
            "version_after": version_after,
            "needs_reload": bool(changed),
        }
    except subprocess.TimeoutExpired:
        return {
            "ok": False, "changed": False, "status": "error",
            "message": "git pull timed out after 90 seconds.",
            "output": "", "version_before": version_before, "version_after": version_before,
            "needs_reload": False,
        }
    except Exception as exc:
        return {
            "ok": False, "changed": False, "status": "error",
            "message": f"git pull failed: {exc}",
            "output": "", "version_before": version_before, "version_after": version_before,
            "needs_reload": False,
        }
BOOTSTRAP_ENV = "WORLDLLM_BOOTSTRAPPED"
NO_BOOTSTRAP_ENV = "WORLDLLM_NO_BOOTSTRAP"
PYTHON_VERSION_ENV = "WORLDLLM_PYTHON"

DEPENDENCIES = ("autograd", "rich", "plotext", "numpy")


def _venv_python() -> pathlib.Path:
    if os.name == "nt":
        return VENV_DIR / "Scripts" / "python.exe"
    return VENV_DIR / "bin" / "python"


def _venv_python_version(python_path: pathlib.Path):
    try:
        output = subprocess.check_output(
            [str(python_path), "-c", "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}')"],
            text=True,
            timeout=5,
        ).strip()
        major, minor = output.split(".")
        return int(major), int(minor)
    except Exception:
        return None


def _deps_available() -> bool:
    for name in DEPENDENCIES:
        if importlib.util.find_spec(name) is None:
            return False
    try:
        import autograd  # noqa: F401
        import rich  # noqa: F401
        import plotext  # noqa: F401
        import numpy  # noqa: F401
        return getattr(plotext, "__version__", "") == "5.3.2"
    except Exception:
        return False


def _gpu_support_requested() -> bool:
    argv = list(sys.argv[1:])
    if not argv or argv[0] != "train":
        return False
    if os.environ.get("WORLDLLM_NO_GPU_BOOTSTRAP") == "1":
        return False
    device = None
    for index, arg in enumerate(argv):
        if arg == "--device" and index + 1 < len(argv):
            device = argv[index + 1]
        elif arg.startswith("--device="):
            device = arg.split("=", 1)[1]
    if device == "cpu":
        return False
    return shutil.which("nvidia-smi") is not None or sys.platform == "darwin"


def _ensure_gpu_torch(target_python: str) -> bool:
    """Install a GPU PyTorch wheel once when a train command asks for auto/cuda."""
    if not _gpu_support_requested():
        return False
    marker = VENV_DIR / ".gpu_torch_install_failed"
    check = subprocess.run(
        [target_python, "-c", "import torch"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if check.returncode == 0:
        cuda_check = subprocess.run(
            [
                target_python,
                "-c",
                "import torch; raise SystemExit(0 if torch.cuda.is_available() else 1)",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if cuda_check.returncode != 0:
            index_url = os.environ.get(
                "WORLDLLM_TORCH_INDEX",
                "https://download.pytorch.org/whl/cu124",
            )
            print(
                "[bootstrap] PyTorch is installed but CUDA is not available.\n"
                f"  For a CUDA build run:\n"
                f"  uv pip install --python {target_python} torch --index-url {index_url} --force-reinstall",
                file=sys.stderr,
            )
        return False
    if marker.exists():
        print(
            "[bootstrap] Skipping PyTorch install after a previous failure.\n"
            f"  Retry manually: uv pip install --python {target_python} torch "
            f"--index-url {os.environ.get('WORLDLLM_TORCH_INDEX', 'https://download.pytorch.org/whl/cu124')}",
            file=sys.stderr,
        )
        return False
    uv = shutil.which("uv")
    if uv is None:
        print(
            "[bootstrap] GPU detected but uv is not on PATH; cannot install PyTorch.",
            file=sys.stderr,
        )
        return False
    print(
        "[bootstrap] GPU detected; installing PyTorch (one-time, large download) ..."
    )
    command = [uv, "pip", "install", "--python", str(target_python), "torch"]
    if shutil.which("nvidia-smi") is not None:
        command += [
            "--index-url",
            os.environ.get(
                "WORLDLLM_TORCH_INDEX",
                "https://download.pytorch.org/whl/cu124",
            ),
        ]
    try:
        subprocess.run(command, check=True)
        if marker.exists():
            marker.unlink()
        return True
    except subprocess.CalledProcessError:
        try:
            marker.write_text("failed", encoding="utf-8")
        except Exception:
            pass
        version = _venv_python_version(pathlib.Path(target_python))
        hint = ""
        if version is not None and version >= (3, 14):
            hint = (
                f"\n  Python {version[0]}.{version[1]} has no PyTorch wheels.\n"
                "  Recreate the environment with Python 3.12:\n"
                "    rm -rf .venv-worldllm\n"
                "    WORLDLLM_PYTHON=3.12 ./start_test_run ...\n"
            )
        print(
            "[bootstrap] PyTorch installation failed; continuing with the NumPy "
            "CPU backend. Set WORLDLLM_TORCH_INDEX for a different wheel index."
            + hint,
            file=sys.stderr,
        )
        return False


def _bootstrap() -> None:
    if os.environ.get(BOOTSTRAP_ENV) == "1":
        _ensure_gpu_torch(sys.executable)
        return
    if _deps_available():
        _ensure_gpu_torch(sys.executable)
        return
    if os.environ.get(NO_BOOTSTRAP_ENV) == "1":
        print(
            "Missing Python packages and %s=1 is set.\n"
            "Install manually with:\n"
            "  uv venv .venv-worldllm --python 3.12\n"
            "  uv pip install --python .venv-worldllm/bin/python autograd rich 'plotext==5.3.2' numpy"
            % NO_BOOTSTRAP_ENV,
            file=sys.stderr,
        )
        raise SystemExit(1)

    uv = shutil.which("uv")
    if uv is None:
        print(
            "uv is not installed or not on PATH.\n"
            "Install uv first: https://docs.astral.sh/uv/  (curl -LsSf https://astral.sh/uv/install.sh | sh)\n"
            "Then run this script again.",
            file=sys.stderr,
        )
        raise SystemExit(1)

    vpy = _venv_python()
    if vpy.exists() and _gpu_support_requested():
        version = _venv_python_version(vpy)
        if version is not None and version >= (3, 14):
            print(
                "[bootstrap] PyTorch does not publish wheels for Python "
                f"{version[0]}.{version[1]}. Recreating {VENV_DIR.name} with Python 3.12 ..."
            )
            shutil.rmtree(VENV_DIR, ignore_errors=True)
    if not vpy.exists():
        if VENV_DIR.exists():
            print(f"[bootstrap] removing broken environment: {VENV_DIR.name}")
            shutil.rmtree(VENV_DIR, ignore_errors=True)
        pyver = os.environ.get(PYTHON_VERSION_ENV, sys.executable)
        print(f"[bootstrap] creating {VENV_DIR.name} with Python {pyver} via uv ...")
        created = False
        if _gpu_support_requested():
            candidates = ("3.12", "3.13", pyver, sys.executable, "3.11", "3.10")
        else:
            candidates = (pyver, sys.executable, "3.13", "3.12", "3.11", "3.10")
        for candidate in candidates:
            try:
                subprocess.run(
                    [uv, "venv", str(VENV_DIR), "--python", candidate, "--clear"],
                    check=True,
                )
                created = True
                break
            except subprocess.CalledProcessError:
                continue
        if not created:
            print(
                "Could not create a Python environment with uv.\n"
                "Set %s to a Python executable that exists, for example /usr/bin/python3."
                % PYTHON_VERSION_ENV,
                file=sys.stderr,
            )
            raise SystemExit(1)

    check = subprocess.run(
        [str(vpy), "-c", "import autograd, rich, numpy, plotext; assert plotext.__version__ == '5.3.2'"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if check.returncode != 0:
        print("[bootstrap] installing autograd, rich, plotext and numpy with uv ...")
        try:
            subprocess.run(
                [uv, "pip", "install", "--python", str(vpy), "autograd", "rich", "plotext==5.3.2", "numpy"],
                check=True,
            )
        except subprocess.CalledProcessError:
            print(
                "\nDependency installation failed.\n"
                "Hints:\n"
                "  - Check your internet connection.\n"
                "  - You can retry, or create .venv-worldllm manually with uv.",
                file=sys.stderr,
            )
            raise SystemExit(1)

    _ensure_gpu_torch(str(vpy))

    env = os.environ.copy()
    env[BOOTSTRAP_ENV] = "1"
    print("[bootstrap] restarting with the project environment ...")
    os.execve(str(vpy), [str(vpy), str(SCRIPT_PATH), *sys.argv[1:]], env)


if __name__ == "__main__":
    _bootstrap()

# ---------------------------------------------------------------------------
# heavy imports (available after bootstrap)
# ---------------------------------------------------------------------------

import autograd.numpy as np  # noqa: E402
from autograd import grad  # noqa: E402
import numpy as _np  # noqa: E402  (plain numpy for analysis / linear algebra)
import atlas_analysis  # noqa: E402
import prolog_world  # noqa: E402

try:  # optional GPU backend, still in this file
    import torch  # noqa: E402
    import torch.nn.functional as torch_F  # noqa: E402
    TORCH_AVAILABLE = True
except Exception:
    torch = None
    torch_F = None
    TORCH_AVAILABLE = False
from rich import box  # noqa: E402
from rich.console import Console, Group  # noqa: E402
from rich.live import Live  # noqa: E402
from rich.panel import Panel  # noqa: E402
from rich.progress_bar import ProgressBar  # noqa: E402
from rich.table import Table  # noqa: E402
from rich.text import Text  # noqa: E402
import plotext as plt  # noqa: E402

console = Console(highlight=False)

# ---------------------------------------------------------------------------
# constants and default inference examples
# ---------------------------------------------------------------------------

TOKEN_PATTERNS = {
    "word": re.compile(r"[a-z]+|[.,]"),
    "word-chars": re.compile(r"[a-z]+|[ ,.]"),
    "chars": re.compile(r"[a-z ,.]"),
    "prolog": re.compile(r":-|\?-|[A-Za-z_][A-Za-z0-9_]*|[(),.\n ]|\S"),
}
TOKEN_RE = TOKEN_PATTERNS["word"]
VALID_RUN_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
TOKENIZER_MODES = tuple(TOKEN_PATTERNS.keys())

DEFAULT_PROMPTS = [
    "a cat is a",
    "a dog is not a",
    "not every animal is a",
    "not every mammal is a",
    "a whale is a mammal so it is an",
    "a spider is an animal so it is not an",
    "a cow can eat",
    "a horse can",
    "a human can see a",
    "a fish can swim in",
    "a bird can",
    "a cat can drink",
    "a horse is a",
    "a cow is a",
    "a human is a",
    "a man is a",
    "a woman is a",
    "a bird is an",
    "a fish is an",
    "a plant is a",
    "a mammal is an",
    "an animal is a",
    "a dog is not a cat and a dog is not a",
    "a horse is not a",
    "a cow is not a",
    "not every bird is a",
    "not every fish is an",
    "a dog can see a",
    "a horse can eat",
    "a cow can eat a",
]
DEFAULT_PROMPTS = [prompt for prompt in DEFAULT_PROMPTS if " can" not in prompt]


# (prompt, test type, subject)
SEMANTIC_TESTS = [
    ("a cat is a", "is_a", "cat"),
    ("a dog is a", "is_a", "dog"),
    ("a whale is a", "is_a", "whale"),
    ("a fish is a", "is_a", "fish"),
    ("a mammal is an", "is_a", "mammal"),
    ("a bird is an", "is_a", "bird"),
    ("not every animal is a", "not_every", "animal"),
    ("not every mammal is a", "not_every", "mammal"),
    ("a cat is not a", "not_a", "cat"),
    ("a dog is not a", "not_a", "dog"),
    ("a whale is not a", "not_a", "whale"),
    ("a fish is not a", "not_a", "fish"),
    ("a bat is not a", "not_a", "bat"),
    ("a spider is not an", "not_a", "spider"),
    ("a frog is not a", "not_a", "frog"),
    ("a dog can", "can_verb", "dog"),
    ("a cat can", "can_verb", "cat"),
    ("a bird can", "can_verb", "bird"),
    ("a fish can", "can_verb", "fish"),
    ("a human can", "can_verb", "human"),
    ("a dog can see a", "can_see", "dog"),
    ("a cat can see a", "can_see", "cat"),
    ("a human can see a", "can_see", "human"),
]

# ---------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------


@dataclass
class ModelConfig:
    vocab_size: int
    block_size: int = 32
    n_layer: int = 2
    n_head: int = 2
    n_embd: int = 64
    mlp_mult: int = 4
    mlp_size: int = 0
    dropout: float = 0.0
    bias: bool = True
    tie_weights: bool = True


@dataclass
class TrainConfig:
    batch_size: int = 16
    grad_accum: int = 1
    steps: int = 500
    epochs: int = 0
    steps_per_epoch: int = 0
    lr: float = 1e-4
    min_lr: float = 1e-5
    warmup: int = 50
    lr_schedule: str = "cosine"
    lr_step_size: int = 0
    lr_gamma: float = 0.5
    plateau_patience: int = 3
    plateau_factor: float = 0.5
    weight_decay: float = 0.01
    l1_lambda: float = 0.0
    l2_lambda: float = 0.0
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    eval_interval: int = 50
    eval_batches: int = 10
    sample_interval: int = 50
    sample_count: int = 30
    quality_count: int = 100
    content_loss: bool = True
    curriculum: bool = True
    sample_max_words: int = 30
    sample_temperature: float = 0.5
    sample_top_k: int = 20
    log_interval: int = 5
    save_interval: int = 100
    seed: int = 1337
    device: str = "cpu"
    dtype: str = "float32"
    no_plot: bool = False
    train_forever: bool = False
    early_stop_patience: int = 0
    no_continue_prompt: bool = False
    prolog: bool = False
    prolog_depth: int = 8
    prolog_programs: int = 80
    prolog_queries: int = 3


def mlp_hidden_size(config: ModelConfig) -> int:
    return config.mlp_size if config.mlp_size > 0 else config.mlp_mult * config.n_embd


def _filter_dataclass(cls, data: Dict[str, Any]):
    allowed = {f.name for f in fields(cls)}
    return {k: v for k, v in data.items() if k in allowed}


# ---------------------------------------------------------------------------
# errors and small utilities
# ---------------------------------------------------------------------------


class UserError(Exception):
    def __init__(self, message: str, hint: Optional[str] = None):
        super().__init__(message)
        self.message = message
        self.hint = hint


def die(message: str, hint: Optional[str] = None, title: str = "error") -> None:
    body = Text()
    body.append(message, style="bold red")
    if hint:
        body.append("\n\n")
        body.append(hint, style="white")
    console.print(Panel(body, title=f"[bold red]{title}[/]", border_style="red"))
    raise SystemExit(1)


def safe_json_load(path: pathlib.Path) -> Dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise UserError(f"File not found: {path}")
    except json.JSONDecodeError as exc:
        raise UserError(
            f"Could not parse JSON file: {path}",
            f"JSON error: {exc}. Delete or repair the file and try again.",
        )


def append_jsonl(path: pathlib.Path, record: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=True) + "\n")


def format_duration(seconds: Optional[float]) -> str:
    if seconds is None:
        return "—"
    try:
        value = float(seconds)
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(value):
        return "—"
    value = max(0, int(round(value)))
    if value < 60:
        return f"{value}s"
    minutes, secs = divmod(value, 60)
    if minutes < 60:
        return f"{minutes}m {secs:02d}s"
    hours, minutes = divmod(minutes, 60)
    if hours < 24:
        return f"{hours}h {minutes:02d}m"
    days, hours = divmod(hours, 24)
    return f"{days}d {hours:02d}h"


def human_int(value: int) -> str:
    return f"{value:,}"


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


# ---------------------------------------------------------------------------
# tokenizer and data
# ---------------------------------------------------------------------------


class WordTokenizer:
    def __init__(self, vocab: Sequence[str], mode: str = "word-chars"):
        if mode not in TOKEN_PATTERNS:
            raise UserError(
                f"Unknown tokenizer mode: {mode!r}",
                "Choose one of: " + ", ".join(TOKENIZER_MODES),
            )
        self.mode = mode
        self.vocab = list(vocab)
        self.stoi = {token: i for i, token in enumerate(self.vocab)}
        self.itos = {i: token for i, token in enumerate(self.vocab)}
        self.pad_id = self.stoi["<pad>"]
        self.unk_id = self.stoi["<unk>"]

    def __len__(self) -> int:
        return len(self.vocab)

    @classmethod
    def from_text(cls, text: str, mode: str = "word-chars") -> "WordTokenizer":
        pattern = TOKEN_PATTERNS[mode]
        source = text if mode == "prolog" else text.lower()
        tokens = sorted(set(pattern.findall(source)))
        return cls(["<pad>", "<unk>", *tokens], mode)

    def encode(self, text: str) -> List[int]:
        pattern = TOKEN_PATTERNS[self.mode]
        source = text if self.mode == "prolog" else text.lower()
        tokens = pattern.findall(source)
        return [self.stoi.get(token, self.unk_id) for token in tokens]

    def decode(self, ids: Sequence[int]) -> str:
        if self.mode == "word":
            parts: List[str] = []
            for raw in ids:
                token = self.itos.get(int(raw), "<unk>")
                if token in ("<pad>", "<unk>"):
                    continue
                if token in ".,":
                    if parts:
                        parts[-1] += token
                    else:
                        parts.append(token)
                else:
                    parts.append(token)
            return " ".join(parts)
        # word-chars, chars and prolog store spacing/punctuation explicitly.
        return "".join(
            self.itos.get(int(raw), "")
            for raw in ids
            if self.itos.get(int(raw), "") not in ("<pad>", "<unk>")
        )

    def is_word_token(self, token: str) -> bool:
        if self.mode == "prolog":
            return bool(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", token))
        return bool(re.fullmatch(r"[a-z]+", token))

    def to_dict(self) -> Dict[str, Any]:
        return {"type": "word", "mode": self.mode, "vocab": self.vocab}

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "WordTokenizer":
        return cls(data["vocab"], data.get("mode", "word"))


def read_data_text(path: pathlib.Path) -> str:
    if not path.exists():
        raise UserError(
            f"Training data not found: {path}",
            "Create world.txt first with `python3 generate_world.py`, or pass --data PATH.",
        )
    if not path.is_file():
        raise UserError(f"Training data path is not a file: {path}")
    text = path.read_text(encoding="utf-8")
    if not text.strip():
        raise UserError(f"Training data is empty: {path}")
    return text


def encode_and_split(text: str, tokenizer: WordTokenizer, val_fraction: float = 0.1):
    ids = tokenizer.encode(text)
    if len(ids) < 16:
        raise UserError(
            f"Training data is too small ({len(ids)} tokens).",
            "Add more text or lower --block-size.",
        )
    data = np.asarray(ids, dtype=np.int64)
    split = max(1, int(len(data) * (1.0 - val_fraction)))
    split = min(split, len(data) - 1)
    return data[:split], data[split:]


def encode_prolog_split(
    text: str,
    tokenizer: WordTokenizer,
    block_size: int,
    val_fraction: float = 0.1,
):
    ids = tokenizer.encode(text)
    if len(ids) < 16:
        raise UserError(
            f"Prolog data is too small ({len(ids)} tokens).",
            "Generate more Prolog programs (--prolog-programs), or lower --block-size.",
        )
    data = np.asarray(ids, dtype=np.int64)
    min_side = max(2, int(block_size) + 2)
    val_count = max(min_side, int(len(data) * val_fraction))
    val_count = min(val_count, max(1, len(data) - min_side))
    split = len(data) - val_count
    if split <= block_size + 1 or len(data) - split <= block_size + 1:
        raise UserError(
            f"Prolog data has {len(data)} tokens, too little for block size {block_size} "
            "on both train and validation split.",
            "Lower --block-size, pass a larger --data file, or use --prolog-programs with more programs.",
        )
    return data[:split], data[split:]


def _sentence_complexity(sentence: str) -> int:
    words = sentence.split()
    score = len(words)
    if " and " in sentence:
        score += 30
    if sentence.startswith("if "):
        score += 8
    if " so " in sentence:
        score += 5
    if " not " in sentence:
        score += 2
    return score


def build_curriculum_data(
    text: str,
    tokenizer: WordTokenizer,
    seed: int = 1337,
    val_fraction: float = 0.1,
):
    """Sentence-level split with train sentences sorted simple -> complex."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    if len(sentences) < 30:
        return encode_and_split(text, tokenizer, val_fraction)
    rng = random.Random(seed)
    indices = list(range(len(sentences)))
    rng.shuffle(indices)
    val_count = max(1, int(len(sentences) * val_fraction))
    val_sentences = [sentences[i] for i in indices[:val_count]]
    train_sentences = [sentences[i] for i in indices[val_count:]]
    train_sentences.sort(key=_sentence_complexity)
    train_ids = tokenizer.encode(" ".join(train_sentences))
    val_ids = tokenizer.encode(" ".join(val_sentences))
    if len(train_ids) < 16 or len(val_ids) < 2:
        return encode_and_split(text, tokenizer, val_fraction)
    return (
        np.asarray(train_ids, dtype=np.int64),
        np.asarray(val_ids, dtype=np.int64),
    )


def get_curriculum_batch(
    data: np.ndarray,
    block_size: int,
    batch_size: int,
    rng: np.random.Generator,
    fraction: float,
):
    fraction = max(0.15, min(1.0, float(fraction)))
    limit = max(block_size + 2, int(len(data) * fraction))
    limit = min(limit, len(data))
    return get_batch(data[:limit], block_size, batch_size, rng)


def get_batch(
    data: np.ndarray,
    block_size: int,
    batch_size: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    if len(data) <= block_size + 1:
        raise UserError(
            f"Not enough tokens for block size {block_size}: {len(data)} tokens in split.",
            "Lower --block-size or use a larger --data file.",
        )
    high = len(data) - block_size - 1
    ix = rng.integers(0, high, size=batch_size)
    x = np.stack([data[i : i + block_size] for i in ix])
    y = np.stack([data[i + 1 : i + block_size + 1] for i in ix])
    return x, y


# ---------------------------------------------------------------------------
# tiny transformer in autograd / numpy
# ---------------------------------------------------------------------------

PARAM_NAMES: List[str] = []


def _normal(rng: np.random.Generator, shape, std=0.02, dtype=np.float32):
    return (rng.standard_normal(shape) * std).astype(dtype)


def init_params(config: ModelConfig, rng: np.random.Generator, dtype=np.float32) -> Dict[str, np.ndarray]:
    global PARAM_NAMES
    C = config.n_embd
    V = config.vocab_size
    params: Dict[str, np.ndarray] = {}
    params["token_embedding"] = _normal(rng, (V, C), 0.02, dtype)
    params["position_embedding"] = _normal(rng, (config.block_size, C), 0.02, dtype)
    for i in range(config.n_layer):
        prefix = f"blocks.{i}"
        params[f"{prefix}.ln1.g"] = np.ones(C, dtype=dtype)
        params[f"{prefix}.ln1.b"] = np.zeros(C, dtype=dtype)
        params[f"{prefix}.attn.wqkv"] = _normal(rng, (C, 3 * C), 0.02, dtype)
        params[f"{prefix}.attn.bqkv"] = np.zeros(3 * C, dtype=dtype) if config.bias else None
        params[f"{prefix}.attn.wproj"] = _normal(rng, (C, C), 0.02 / math.sqrt(2 * config.n_layer), dtype)
        params[f"{prefix}.attn.bproj"] = np.zeros(C, dtype=dtype) if config.bias else None
        params[f"{prefix}.ln2.g"] = np.ones(C, dtype=dtype)
        params[f"{prefix}.ln2.b"] = np.zeros(C, dtype=dtype)
        hidden = mlp_hidden_size(config)
        params[f"{prefix}.mlp.w1"] = _normal(rng, (C, hidden), 0.02, dtype)
        params[f"{prefix}.mlp.b1"] = np.zeros(hidden, dtype=dtype) if config.bias else None
        params[f"{prefix}.mlp.w2"] = _normal(rng, (hidden, C), 0.02 / math.sqrt(2 * config.n_layer), dtype)
        params[f"{prefix}.mlp.b2"] = np.zeros(C, dtype=dtype) if config.bias else None
    params["lnf.g"] = np.ones(C, dtype=dtype)
    params["lnf.b"] = np.zeros(C, dtype=dtype)
    if not config.tie_weights:
        params["lm_head"] = _normal(rng, (C, V), 0.02, dtype)
    params = {k: v for k, v in params.items() if v is not None}
    PARAM_NAMES = list(params.keys())
    return params


def pack_params(params: Dict[str, np.ndarray]) -> List[np.ndarray]:
    return [params[name] for name in PARAM_NAMES]


def unpack_params(flat: Sequence[np.ndarray]) -> Dict[str, np.ndarray]:
    return {name: value for name, value in zip(PARAM_NAMES, flat)}


def param_count(params: Dict[str, np.ndarray]) -> int:
    return int(sum(p.size for p in params.values()))


def layer_norm(x, g, b, eps=1e-5):
    mu = np.mean(x, axis=-1, keepdims=True)
    centered = x - mu
    var = np.mean(centered * centered, axis=-1, keepdims=True)
    return centered / np.sqrt(var + eps) * g + b


def gelu(x):
    return 0.5 * x * (1.0 + np.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))


def apply_dropout(x, p: float, train: bool, rng: Optional[np.random.Generator]):
    if not train or p <= 0 or rng is None:
        return x
    keep = (rng.random(x.shape) >= p).astype(x.dtype) / (1.0 - p)
    return x * keep


def attention(params, prefix, x, config: ModelConfig, train: bool, rng):
    B, T, C = x.shape
    H = config.n_head
    D = C // H
    qkv = x @ params[f"{prefix}.attn.wqkv"]
    if config.bias:
        qkv = qkv + params[f"{prefix}.attn.bqkv"]
    q = qkv[..., :C]
    k = qkv[..., C : 2 * C]
    v = qkv[..., 2 * C :]
    q = np.transpose(q.reshape(B, T, H, D), (0, 2, 1, 3))
    k = np.transpose(k.reshape(B, T, H, D), (0, 2, 1, 3))
    v = np.transpose(v.reshape(B, T, H, D), (0, 2, 1, 3))
    scores = (q @ np.transpose(k, (0, 1, 3, 2))) * (1.0 / math.sqrt(D))
    mask = np.tril(np.ones((T, T), dtype=bool))
    scores = np.where(mask, scores, -1e9)
    scores = scores - np.max(scores, axis=-1, keepdims=True)
    exp_scores = np.exp(scores)
    att = exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)
    att = apply_dropout(att, config.dropout, train, rng)
    y = att @ v
    y = np.transpose(y, (0, 2, 1, 3)).reshape(B, T, C)
    y = y @ params[f"{prefix}.attn.wproj"]
    if config.bias:
        y = y + params[f"{prefix}.attn.bproj"]
    return y


def mlp(params, prefix, x, config: ModelConfig, train: bool, rng):
    h = x @ params[f"{prefix}.mlp.w1"]
    if config.bias:
        h = h + params[f"{prefix}.mlp.b1"]
    h = gelu(h)
    h = h @ params[f"{prefix}.mlp.w2"]
    if config.bias:
        h = h + params[f"{prefix}.mlp.b2"]
    return apply_dropout(h, config.dropout, train, rng)


def forward_logits(params, config: ModelConfig, idx: np.ndarray, train: bool = False, rng=None):
    B, T = idx.shape
    x = params["token_embedding"][idx] + params["position_embedding"][:T]
    x = apply_dropout(x, config.dropout, train, rng)
    for i in range(config.n_layer):
        prefix = f"blocks.{i}"
        h = layer_norm(x, params[f"{prefix}.ln1.g"], params[f"{prefix}.ln1.b"])
        h = attention(params, prefix, h, config, train, rng)
        x = x + apply_dropout(h, config.dropout, train, rng)
        h = layer_norm(x, params[f"{prefix}.ln2.g"], params[f"{prefix}.ln2.b"])
        h = mlp(params, prefix, h, config, train, rng)
        x = x + apply_dropout(h, config.dropout, train, rng)
    x = layer_norm(x, params["lnf.g"], params["lnf.b"])
    if config.tie_weights:
        logits = x @ params["token_embedding"].T
    else:
        logits = x @ params["lm_head"]
    return logits


def cross_entropy(logits, targets: np.ndarray, weights=None):
    V = logits.shape[-1]
    m = np.max(logits, axis=-1, keepdims=True)
    shifted = logits - m
    logsumexp = np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    log_probs = shifted - logsumexp
    onehot = np.eye(V, dtype=logits.dtype)[targets]
    token_loss = -np.sum(onehot * log_probs, axis=-1)
    if weights is None:
        return np.mean(token_loss)
    denom = np.sum(weights)
    return np.sum(token_loss * weights) / np.maximum(denom, 1e-8)


def token_weight_vector(tokenizer: WordTokenizer) -> np.ndarray:
    """Per-token loss weights that focus learning on ontology content words."""
    weights = np.ones(len(tokenizer), dtype=np.float32)
    relation_words = {"not": 0.9, "can": 0.9, "has": 0.9, "is": 0.45, "are": 0.45}
    function_words = {"a", "an", "the", "every", "if", "then", "so", "and", "it", "no"}
    for token_id, token in tokenizer.itos.items():
        if token in ("<pad>", "<unk>"):
            weights[token_id] = 0.0
        elif token == " " or token in ".,":
            weights[token_id] = 0.05
        elif token in relation_words:
            weights[token_id] = relation_words[token]
        elif token in function_words:
            weights[token_id] = 0.15
        elif tokenizer.is_word_token(token):
            weights[token_id] = 1.0
        else:
            weights[token_id] = 0.1
    return weights


def loss_fn_for_batch(
    config: ModelConfig,
    x,
    y,
    train: bool,
    rng,
    l1_lambda: float = 0.0,
    l2_lambda: float = 0.0,
    token_weights=None,
):
    def loss_fn(flat):
        params = unpack_params(flat)
        logits = forward_logits(params, config, x, train=train, rng=rng)
        weights = token_weights[y] if token_weights is not None else None
        loss = cross_entropy(logits, y, weights)
        if l1_lambda:
            for param in params.values():
                if param.ndim >= 2:
                    loss = loss + l1_lambda * np.sum(np.abs(param))
        if l2_lambda:
            for param in params.values():
                if param.ndim >= 2:
                    loss = loss + l2_lambda * np.sum(param * param)
        return loss

    return loss_fn


# ---------------------------------------------------------------------------
# optimizer
# ---------------------------------------------------------------------------


class AdamW:
    def __init__(self, params: Dict[str, np.ndarray], beta1=0.9, beta2=0.95, eps=1e-8):
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.m = {name: np.zeros_like(p) for name, p in params.items()}
        self.v = {name: np.zeros_like(p) for name, p in params.items()}
        self.t = 0

    def state_dict(self):
        return {"m": self.m, "v": self.v, "t": self.t}

    def load_state_dict(self, state):
        self.m = {k: np.asarray(v) for k, v in state["m"].items()}
        self.v = {k: np.asarray(v) for k, v in state["v"].items()}
        self.t = int(state["t"])

    def step(self, params: Dict[str, np.ndarray], grads: Dict[str, np.ndarray], lr: float, weight_decay: float):
        self.t += 1
        b1 = self.beta1
        b2 = self.beta2
        bias1 = 1.0 - b1 ** self.t
        bias2 = 1.0 - b2 ** self.t
        for name, param in params.items():
            g = grads[name]
            m = b1 * self.m[name] + (1.0 - b1) * g
            v = b2 * self.v[name] + (1.0 - b2) * (g * g)
            self.m[name] = m
            self.v[name] = v
            mhat = m / bias1
            vhat = v / bias2
            update = mhat / (np.sqrt(vhat) + self.eps)
            if param.ndim >= 2 and weight_decay:
                update = update + weight_decay * param
            param -= lr * update


def clip_grads(grads: Dict[str, np.ndarray], clip: float) -> float:
    total = 0.0
    for g in grads.values():
        total += float(np.sum(g * g))
    norm = math.sqrt(total)
    if norm > clip and norm > 0:
        scale = clip / (norm + 1e-12)
        for key in grads:
            grads[key] = grads[key] * scale
    return norm




# ---------------------------------------------------------------------------
# optional GPU backend (same file, auto-detected)
# ---------------------------------------------------------------------------
if TORCH_AVAILABLE:
    class TorchWorldModel:
        def __init__(self, config, device: str, dtype: str = "float32"):
            self.config = config
            self.device = torch.device(device)
            self.dtype = torch.float64 if dtype == "float64" else torch.float32
            self.p: Dict[str, torch.nn.Parameter] = {}

        def _make(self, name: str, value, dtype=None):
            if isinstance(value, torch.Tensor):
                tensor = value.to(
                    device=self.device, dtype=dtype or self.dtype
                ).clone()
            else:
                array = _np.asarray(value)
                tensor = torch.as_tensor(
                    array, dtype=dtype or self.dtype, device=self.device
                ).clone()
            self.p[name] = torch.nn.Parameter(tensor)

        def load_numpy(self, params: Dict[str, np.ndarray]) -> None:
            with torch.no_grad():
                for name, value in params.items():
                    tensor = torch.as_tensor(_np.asarray(value), dtype=self.dtype, device=self.device)
                    if name in self.p:
                        self.p[name].copy_(tensor)
                    else:
                        self._make(name, tensor)

        def forward(self, idx: torch.Tensor, train: bool = False) -> torch.Tensor:
            config = self.config
            B, T = idx.shape
            C = config.n_embd
            H = config.n_head
            D = C // H
            x = self.p["token_embedding"][idx] + self.p["position_embedding"][:T].unsqueeze(0)
            dropout = float(getattr(config, "dropout", 0.0))
            if train and dropout > 0:
                x = torch_F.dropout(x, p=dropout, training=True)
            for i in range(config.n_layer):
                prefix = f"blocks.{i}"
                ln1 = torch_F.layer_norm(
                    x, (C,), weight=self.p.get(f"{prefix}.ln1.g"), bias=self.p.get(f"{prefix}.ln1.b")
                )
                qkv = ln1 @ self.p[f"{prefix}.attn.wqkv"]
                if config.bias:
                    qkv = qkv + self.p[f"{prefix}.attn.bqkv"]
                q, k, v = qkv[..., :C], qkv[..., C : 2 * C], qkv[..., 2 * C :]
                q = q.reshape(B, T, H, D).transpose(1, 2)
                k = k.reshape(B, T, H, D).transpose(1, 2)
                v = v.reshape(B, T, H, D).transpose(1, 2)
                scores = (q @ k.transpose(-1, -2)) * (1.0 / math.sqrt(D))
                mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=idx.device))
                scores = scores.masked_fill(~mask, -1e9)
                att = torch.softmax(scores, dim=-1)
                if train and dropout > 0:
                    att = torch_F.dropout(att, p=dropout, training=True)
                y = (att @ v).transpose(1, 2).reshape(B, T, C)
                y = y @ self.p[f"{prefix}.attn.wproj"]
                if config.bias:
                    y = y + self.p[f"{prefix}.attn.bproj"]
                x = x + y
                ln2 = torch_F.layer_norm(
                    x, (C,), weight=self.p.get(f"{prefix}.ln2.g"), bias=self.p.get(f"{prefix}.ln2.b")
                )
                h = ln2 @ self.p[f"{prefix}.mlp.w1"]
                if config.bias:
                    h = h + self.p[f"{prefix}.mlp.b1"]
                h = torch_F.gelu(h, approximate="tanh")
                h = h @ self.p[f"{prefix}.mlp.w2"]
                if config.bias:
                    h = h + self.p[f"{prefix}.mlp.b2"]
                if train and dropout > 0:
                    h = torch_F.dropout(h, p=dropout, training=True)
                x = x + h
            x = torch_F.layer_norm(
                x, (C,), weight=self.p.get("lnf.g"), bias=self.p.get("lnf.b")
            )
            if config.tie_weights:
                return x @ self.p["token_embedding"].T
            return x @ self.p["lm_head"]


    class TorchTrainer:
        def __init__(self, params: Dict[str, np.ndarray], model_config, train_config, device: str):
            self.config = model_config
            self.train_config = train_config
            self.device = torch.device(device)
            self.model = TorchWorldModel(
                model_config, device, dtype=getattr(train_config, "dtype", "float32")
            )
            self.model.load_numpy(params)
            if self.device.type == "cuda":
                wrong = [name for name, parameter in self.model.p.items() if not parameter.is_cuda]
                if wrong:
                    raise RuntimeError(
                        "GPU verification failed: parameters not on CUDA: "
                        + ", ".join(wrong[:5])
                    )
                probe = torch.randn(16, 16, device=self.device)
                _ = probe @ probe
                torch.cuda.synchronize()
            self.grad_accum = max(1, int(train_config.grad_accum))
            self.steps_done = 0
            self.first_step_verified = False
            self.optimizer = torch.optim.AdamW(
                list(self.model.p.values()),
                lr=float(train_config.lr),
                betas=(float(train_config.beta1), float(train_config.beta2)),
                eps=1e-8,
                weight_decay=float(train_config.weight_decay),
            )
            self.last_loss = 0.0
            self._loss_sum = 0.0
            if self.device.type == "cuda":
                try:
                    torch.backends.cuda.matmul.allow_tf32 = True
                    torch.backends.cudnn.allow_tf32 = True
                except Exception:
                    pass

        def begin_step(self) -> None:
            self.optimizer.zero_grad(set_to_none=True)
            self._loss_sum = 0.0

        def accumulate(self, x: np.ndarray, y: np.ndarray, token_weights=None) -> None:
            xb = torch.as_tensor(x, dtype=torch.long, device=self.device)
            yb = torch.as_tensor(y, dtype=torch.long, device=self.device)
            logits = self.model.forward(xb, train=True)
            flat_logits = logits.reshape(-1, self.config.vocab_size)
            target = yb.reshape(-1)
            loss = torch_F.cross_entropy(flat_logits, target, reduction="none")
            if token_weights is not None:
                weight_tensor = torch.as_tensor(
                    _np.asarray(token_weights), dtype=loss.dtype, device=self.device
                )
                weights = weight_tensor[target]
                loss = (loss * weights).sum() / torch.clamp(weights.sum(), min=1e-8)
            else:
                loss = loss.mean()
            if self.train_config.l1_lambda:
                for parameter in self.model.p.values():
                    if parameter.ndim >= 2:
                        loss = loss + float(self.train_config.l1_lambda) * torch.abs(parameter).sum()
            if self.train_config.l2_lambda:
                for parameter in self.model.p.values():
                    if parameter.ndim >= 2:
                        loss = loss + float(self.train_config.l2_lambda) * (parameter * parameter).sum()
            self._loss_sum += float(loss.detach())
            (loss / self.grad_accum).backward()

        def finish_step(self, lr: float, grad_clip: float) -> float:
            for group in self.optimizer.param_groups:
                group["lr"] = float(lr)
            parameters = [p for p in self.model.p.values() if p.grad is not None]
            if parameters:
                total_norm = torch.sqrt(
                    torch.sum(torch.stack([p.grad.detach().norm(2) ** 2 for p in parameters]))
                )
                torch.nn.utils.clip_grad_norm_(parameters, float(grad_clip))
            else:
                total_norm = torch.tensor(0.0, device=self.device)
            self.optimizer.step()
            self.last_loss = self._loss_sum / self.grad_accum
            self.steps_done += 1
            if self.device.type == "cuda":
                self.first_step_verified = True
            return float(total_norm)

        def telemetry(self) -> Dict[str, Any]:
            data: Dict[str, Any] = {"device": str(self.device), "steps_done": self.steps_done}
            if self.device.type == "cuda":
                try:
                    data["allocated_mb"] = round(torch.cuda.memory_allocated() / 1024**2, 1)
                    data["reserved_mb"] = round(torch.cuda.memory_reserved() / 1024**2, 1)
                    data["max_allocated_mb"] = round(torch.cuda.max_memory_allocated() / 1024**2, 1)
                except Exception:
                    pass
            return data

        def sync_to_numpy(self, params: Dict[str, np.ndarray]) -> None:
            with torch.no_grad():
                for name, parameter in self.model.p.items():
                    if name not in params:
                        continue
                    target = _np.asarray(params[name])
                    source = parameter.detach().to("cpu").numpy()
                    if target.shape != source.shape:
                        continue
                    target[...] = source.astype(target.dtype, copy=False)

def lr_scale(step: int, config: TrainConfig) -> float:
    floor = config.min_lr / config.lr if config.lr > 0 else 0.0
    schedule = config.lr_schedule
    if schedule == "onecycle":
        # Visible rise for the first 30% of the run, then cosine decay.
        warmup_steps = max(1, int(config.steps * 0.3))
        if step < warmup_steps:
            return max(1e-6, float(step + 1) / float(warmup_steps))
        remaining = max(1, config.steps - warmup_steps)
        progress = min(max((step - warmup_steps) / float(remaining), 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return max(floor, cosine)
    if config.warmup > 0 and step < config.warmup:
        return float(step + 1) / float(config.warmup)
    if config.steps <= config.warmup:
        return 1.0
    if schedule == "constant":
        return 1.0
    if schedule == "plateau":
        return 1.0
    if config.train_forever:
        return 1.0
    if schedule == "step":
        step_size = config.lr_step_size or config.steps_per_epoch or 1
        decays = max(0, step // max(1, step_size))
        return max(floor, config.lr_gamma ** decays)
    progress = (step - config.warmup) / float(config.steps - config.warmup)
    progress = min(max(progress, 0.0), 1.0)
    if schedule == "linear":
        return max(floor, 1.0 - progress)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return max(floor, cosine)


# ---------------------------------------------------------------------------
# model summary and dashboard
# ---------------------------------------------------------------------------


def print_model_summary(
    params: Dict[str, np.ndarray],
    model_config: ModelConfig,
    train_config: TrainConfig,
    tokenizer: WordTokenizer,
) -> None:
    console.print()
    console.rule("[bold cyan]MODEL SUMMARY[/]")
    dims = model_config.n_embd
    heads = model_config.n_head
    head_dim = dims // heads
    hidden = mlp_hidden_size(model_config)
    vocab = model_config.vocab_size
    block = model_config.block_size
    total = param_count(params)
    token_params = int(params["token_embedding"].size)
    pos_params = int(params["position_embedding"].size)
    block_params = sum(int(p.size) for name, p in params.items() if name.startswith("blocks."))
    lnf_params = sum(int(p.size) for name, p in params.items() if name.startswith("lnf."))
    lm_head_params = 0 if model_config.tie_weights else int(params["lm_head"].size)
    embedding_params = token_params + pos_params

    summary = Table(title="Model summary", box=box.ROUNDED, show_header=False)
    summary.add_column("Key", style="cyan", no_wrap=True)
    summary.add_column("Value", style="white")
    backend_label = (
        f"torch {train_config.device}"
        if str(train_config.device).startswith(("cuda", "mps"))
        else "autograd + numpy (CPU)"
    )
    rows = [
        ("architecture", "decoder-only transformer"),
        ("backend", backend_label),
        ("tokenizer", tokenizer.mode),
        ("vocab_size", human_int(vocab)),
        ("block_size / context", str(block)),
        ("layers (blocks)", str(model_config.n_layer)),
        ("heads", str(heads)),
        ("dims (n_embd)", str(dims)),
        ("head_dim", str(head_dim)),
        ("mlp_mult", str(model_config.mlp_mult)),
        ("mlp_size", "auto (mlp_mult x dims)" if model_config.mlp_size == 0 else str(model_config.mlp_size)),
        ("mlp_hidden", str(hidden)),
        ("dropout", str(model_config.dropout)),
        ("bias", str(model_config.bias)),
        ("tie_weights", str(model_config.tie_weights)),
        ("dtype", train_config.dtype),
        ("total_params", human_int(total)),
        ("embedding_params", human_int(embedding_params)),
        ("transformer_params", human_int(block_params)),
        ("final_norm_params", human_int(lnf_params)),
        ("lm_head_params", "tied to token_embedding" if model_config.tie_weights else human_int(lm_head_params)),
        ("trainable_params", human_int(total)),
    ]
    for key, value in rows:
        summary.add_row(key, str(value))
    console.print(summary)

    layer_table = Table(title="model.summary() - architecture tree", box=box.ROUNDED)
    layer_table.add_column("Layer", style="cyan", no_wrap=True)
    layer_table.add_column("Type", style="magenta", no_wrap=True, width=11)
    layer_table.add_column("Settings", style="white", overflow="fold")
    layer_table.add_column("Params", justify="right", style="green", no_wrap=True)
    layer_table.add_row(
        "Model", "Transformer",
        "pre-norm, residual stream, causal self-attention", human_int(total),
    )
    layer_table.add_row(
        "├─ token_embedding", "Embed",
        f"({human_int(vocab)},{dims})", human_int(token_params),
    )
    layer_table.add_row(
        "├─ position_embedding", "Embed",
        f"({block},{dims})", human_int(pos_params),
    )
    for i in range(model_config.n_layer):
        prefix = f"blocks.{i}"
        attn = sum(int(p.size) for name, p in params.items() if name.startswith(f"{prefix}.attn."))
        mlp = sum(int(p.size) for name, p in params.items() if name.startswith(f"{prefix}.mlp."))
        ln1 = sum(int(p.size) for name, p in params.items() if name.startswith(f"{prefix}.ln1."))
        ln2 = sum(int(p.size) for name, p in params.items() if name.startswith(f"{prefix}.ln2."))
        is_last_block = i == model_config.n_layer - 1
        top = "└─" if is_last_block else "├─"
        child = "   " if is_last_block else "│  "
        layer_table.add_row(
            f"{top} {prefix}", "Block",
            f"residual stream, heads={heads}, head_dim={head_dim}",
            human_int(ln1 + attn + ln2 + mlp),
        )
        layer_table.add_row(
            f"{child}├─ ln1", "LN", f"({dims},)", human_int(ln1),
        )
        layer_table.add_row(
            f"{child}├─ attn", "Attn",
            f"heads={heads}, head_dim={head_dim}, qkv=({dims},{3 * dims}), proj=({dims},{dims})",
            human_int(attn),
        )
        layer_table.add_row(
            f"{child}├─ ln2", "LN", f"({dims},)", human_int(ln2),
        )
        layer_table.add_row(
            f"{child}└─ mlp", "MLP",
            f"w1=({dims},{hidden}), w2=({hidden},{dims}), gelu",
            human_int(mlp),
        )
    layer_table.add_row(
        "├─ ln_f", "LN", f"({dims},)", human_int(lnf_params),
    )
    if model_config.tie_weights:
        layer_table.add_row(
            "└─ lm_head", "Linear",
            f"({dims},{human_int(vocab)}), tied to token_embedding", "0 extra",
        )
    else:
        layer_table.add_row(
            "└─ lm_head", "Linear",
            f"({dims},{human_int(vocab)})", human_int(lm_head_params),
        )
    layer_table.add_section()
    layer_table.add_row("TOTAL", "", "", human_int(total))
    console.print(layer_table)
    console.print(
        "[dim]Each Block uses pre-norm and a residual stream: "
        "x = x + attn(ln1(x)); x = x + mlp(ln2(x)).[/]"
    )

    info = Table(title="Training configuration", box=box.SIMPLE, show_header=False)
    info.add_column("Key", style="cyan")
    info.add_column("Value", style="white")
    rows = [
        ("batch_size", train_config.batch_size),
        ("grad_accum", train_config.grad_accum),
        ("epochs", train_config.epochs),
        ("steps_per_epoch", train_config.steps_per_epoch),
        ("steps", train_config.steps),
        ("lr", train_config.lr),
        ("min_lr", train_config.min_lr),
        ("warmup", train_config.warmup),
        ("lr_schedule", train_config.lr_schedule),
        ("lr_step_size", train_config.lr_step_size),
        ("lr_gamma", train_config.lr_gamma),
        ("plateau_patience", train_config.plateau_patience),
        ("plateau_factor", train_config.plateau_factor),
        ("weight_decay", train_config.weight_decay),
        ("l1_lambda", train_config.l1_lambda),
        ("l2_lambda", train_config.l2_lambda),
        ("dtype", train_config.dtype),
        ("train_forever", train_config.train_forever),
        ("early_stop_patience", train_config.early_stop_patience),
        ("continue_prompt", not train_config.no_continue_prompt),
    ]
    if getattr(train_config, "prolog", False):
        rows.extend([
            ("prolog", True),
            ("prolog_depth", getattr(train_config, "prolog_depth", 8)),
            ("prolog_programs", getattr(train_config, "prolog_programs", 80)),
            ("prolog_queries", getattr(train_config, "prolog_queries", 3)),
        ])
    for key, value in rows:
        info.add_row(key, str(value))
    console.print(info)


def make_loss_plot(
    train_hist: List[Tuple[int, float]],
    val_hist: List[Tuple[int, float]],
    width: int = 100,
    height: int = 14,
    current_step: Optional[int] = None,
    steps_per_epoch: int = 0,
    current_lr: Optional[float] = None,
) -> str:
    if not train_hist and not val_hist:
        return "waiting for the first loss values ..."
    try:
        def downsample(hist: List[Tuple[int, float]]) -> List[Tuple[int, float]]:
            if len(hist) <= 300:
                return hist
            stride = len(hist) // 300 + 1
            sampled = hist[::stride]
            if sampled[-1] != hist[-1]:
                sampled.append(hist[-1])
            return sampled

        plt.clf()
        plt.plotsize(max(30, width), max(6, height))
        tr = downsample(train_hist)
        va = downsample(val_hist)
        if tr:
            plt.plot([x for x, _ in tr], [y for _, y in tr], label="train", marker="braille")
        if va:
            plt.plot([x for x, _ in va], [y for _, y in va], label="val", marker="braille")
        title = "loss"
        if current_step is not None and steps_per_epoch > 0:
            epoch = current_step / steps_per_epoch
            title = f"loss  step={current_step}  epoch={epoch:.2f}"
            if current_lr is not None:
                title += f"  lr={current_lr:.2e}"
        plt.title(title)
        plt.xlabel("step")
        plt.ylabel("loss")
        plt.theme("dark")
        return plt.build()
    except Exception as exc:
        return f"plot unavailable: {exc}"


def make_lr_plot(
    lr_hist: List[Tuple[int, float]],
    width: int = 50,
    height: int = 14,
    current_step: Optional[int] = None,
    steps_per_epoch: int = 0,
) -> str:
    if not lr_hist:
        return "waiting for the first learning-rate values ..."
    try:
        def downsample(hist: List[Tuple[int, float]]) -> List[Tuple[int, float]]:
            if len(hist) <= 300:
                return hist
            stride = len(hist) // 300 + 1
            sampled = hist[::stride]
            if sampled[-1] != hist[-1]:
                sampled.append(hist[-1])
            return sampled

        plt.clf()
        plt.plotsize(max(30, width), max(6, height))
        values = downsample(lr_hist)
        plt.plot([x for x, _ in values], [y for _, y in values], label="lr", marker="braille")
        title = "learning rate"
        if current_step is not None and steps_per_epoch > 0:
            epoch = current_step / steps_per_epoch
            title = f"learning rate  step={current_step}  epoch={epoch:.2f}"
        plt.title(title)
        plt.xlabel("step")
        plt.ylabel("lr")
        plt.theme("dark")
        return plt.build()
    except Exception as exc:
        return f"plot unavailable: {exc}"


def plots_renderable(
    train_hist: List[Tuple[int, float]],
    val_hist: List[Tuple[int, float]],
    lr_hist: List[Tuple[int, float]],
    current_step: int,
    steps_per_epoch: int,
    current_lr: float,
    no_plot: bool,
    show_lr: bool,
    width: int,
    height: int = 14,
    title_prefix: str = "",
):
    if no_plot:
        return Text("plot disabled with --no-plot", style="dim")
    loss_panel = Panel(
        Text.from_ansi(
            make_loss_plot(
                train_hist,
                val_hist,
                width=width,
                height=height,
                current_step=current_step,
                steps_per_epoch=steps_per_epoch,
                current_lr=current_lr,
            )
        ),
        title=f"{title_prefix}loss",
        border_style="green",
    )
    if not show_lr:
        return loss_panel
    lr_panel = Panel(
        Text.from_ansi(
            make_lr_plot(
                lr_hist,
                width=width,
                height=height,
                current_step=current_step,
                steps_per_epoch=steps_per_epoch,
            )
        ),
        title=f"{title_prefix}learning rate",
        border_style="yellow",
    )
    return Group(lr_panel, loss_panel)


class Dashboard:
    def __init__(
        self,
        run_label: str,
        model_config: ModelConfig,
        train_config: TrainConfig,
        dtype_name: str,
        total_params: int,
        prompts: Sequence[str],
        params: Dict[str, np.ndarray],
        data_label: str = "",
        tokenizer_mode: str = "",
    ):
        self.run_label = run_label
        self.model_config = model_config
        self.train_config = train_config
        self.dtype_name = dtype_name
        self.total_params = total_params
        self.params = params
        self.prompts = list(prompts)
        self.data_label = data_label
        self.tokenizer_mode = tokenizer_mode
        self.web_url: Optional[str] = None
        self.tokens_per_step = (
            train_config.batch_size * model_config.block_size * train_config.grad_accum
        )
        self.tokens_seen = 0
        self.train_delta: Optional[float] = None
        self.best_step: Optional[int] = None
        self.train_hist: List[Tuple[int, float]] = []
        self.val_hist: List[Tuple[int, float]] = []
        self.lr_hist: List[Tuple[int, float]] = []
        self.step = 0
        self.latest_train: Optional[float] = None
        self.latest_val: Optional[float] = None
        self.latest_lr: float = train_config.lr
        self.latest_tok_s: float = 0.0
        self.latest_grad: float = 0.0
        self.best_val: Optional[float] = None
        self.status = "starting"
        self.examples: List[Tuple[str, str, int, bool, str]] = []
        self.examples_step: Optional[int] = None
        self.semantic_results: List[Tuple[str, str, str, bool]] = []
        self.semantic_accuracy: Optional[float] = None
        self.semantic_step: Optional[int] = None
        self.semantic_hist: List[Tuple[int, float, int, int]] = []
        self.started = time.time()

    def add_train(self, step: int, loss: float, lr: float, tok_s: float, grad: float) -> None:
        previous = self.latest_train
        self.step = step
        self.latest_train = loss
        self.latest_lr = lr
        self.latest_tok_s = tok_s
        self.latest_grad = grad
        self.train_delta = None if previous is None else loss - previous
        self.tokens_seen = (step + 1) * self.tokens_per_step
        self.train_hist.append((step, loss))
        self.lr_hist.append((step, lr))

    def add_val(self, step: int, loss: float) -> None:
        self.latest_val = loss
        self.val_hist.append((step, loss))
        if self.best_val is None or loss < self.best_val:
            self.best_val = loss
            self.best_step = step

    def set_examples(self, examples: List[Tuple[str, str, int, bool, str]]) -> None:
        self.examples = examples
        self.examples_step = self.step

    def set_semantic(self, results: List[Tuple[str, str, str, bool]], accuracy: float) -> None:
        self.semantic_results = results
        self.semantic_accuracy = accuracy
        self.semantic_step = self.step
        correct = sum(1 for item in results if len(item) > 3 and item[3])
        total = len(results)
        entry = (self.step, accuracy, correct, total)
        if self.semantic_hist and self.semantic_hist[-1][0] == self.step:
            self.semantic_hist[-1] = entry
        else:
            self.semantic_hist.append(entry)

    def _model_summary(self) -> Panel:
        dims = self.model_config.n_embd
        heads = self.model_config.n_head
        head_dim = dims // heads
        vocab = self.model_config.vocab_size
        block = self.model_config.block_size
        total = param_count(self.params)
        table = Table(title="model.summary()", box=box.SIMPLE_HEAVY, expand=False)
        table.add_column("Module", style="cyan", no_wrap=True)
        table.add_column("Type", style="magenta", no_wrap=True)
        table.add_column("Output shape", style="white", no_wrap=True)
        table.add_column("Heads", style="white", no_wrap=True)
        table.add_column("Params", justify="right", style="green", no_wrap=True)
        out = f"(batch,seq,{dims})"
        token_params = int(self.params["token_embedding"].size)
        pos_params = int(self.params["position_embedding"].size)
        table.add_row("token_embedding", "Embedding", out, "-", human_int(token_params))
        table.add_row("position_embedding", "Embedding", out, "-", human_int(pos_params))
        for i in range(self.model_config.n_layer):
            prefix = f"blocks.{i}"
            block_params = sum(
                int(p.size) for name, p in self.params.items() if name.startswith(prefix + ".")
            )
            table.add_row(
                prefix,
                "Block",
                out,
                f"{heads} x {head_dim}",
                human_int(block_params),
            )
        lnf_params = sum(
            int(p.size) for name, p in self.params.items() if name.startswith("lnf.")
        )
        table.add_row("ln_f", "LayerNorm", out, "-", human_int(lnf_params))
        if self.model_config.tie_weights:
            table.add_row("lm_head", "Linear", f"(batch,seq,{human_int(vocab)})", "-", "0 extra")
        else:
            table.add_row(
                "lm_head", "Linear", f"(batch,seq,{human_int(vocab)})", "-",
                human_int(int(self.params["lm_head"].size)),
            )
        table.add_section()
        table.add_row("TOTAL", "", "", "", human_int(total))
        return Panel(table, border_style="cyan")

    def _semantic_table(self, limit: int = 6) -> Panel:
        if not self.semantic_results:
            return Panel(
                Text("waiting for the first semantic check ...", style="dim"),
                title="semantic check",
                border_style="magenta",
            )
        correct_count = sum(1 for item in self.semantic_results if len(item) > 3 and item[3])
        total = len(self.semantic_results)
        accuracy = self.semantic_accuracy or 0.0
        table = Table(
            title=f"semantic check (greedy) - {correct_count}/{total} correct ({accuracy * 100:.1f}%)",
            box=box.SIMPLE_HEAVY,
            expand=True,
        )
        table.add_column("#", justify="right", style="dim", width=3)
        table.add_column("category", style="magenta", width=13)
        table.add_column("prompt", style="cyan", ratio=2)
        table.add_column("prediction", style="green", ratio=1)
        table.add_column("rule", style="white", ratio=2)
        table.add_column("result", justify="center", width=9)
        for i, item in enumerate(self.semantic_results[:limit], 1):
            prompt, prediction, rule, ok = item[:4]
            category = item[4] if len(item) > 4 else "-"
            table.add_row(
                str(i),
                Text(category),
                Text(prompt),
                Text(prediction or "-"),
                Text(rule),
                Text("correct", style="green") if ok else Text("wrong", style="red"),
            )
        if total > limit:
            table.add_row(
                "",
                Text(f"{total - limit} more tests in the final table", style="dim"),
                "", "", "",
            )
        return Panel(table, border_style="magenta")

    def _header(self) -> Panel:
        grid = Table.grid(padding=(0, 2))
        for _ in range(4):
            grid.add_column(justify="left")
        head_dim = self.model_config.n_embd // self.model_config.n_head
        hidden = mlp_hidden_size(self.model_config)
        if self.model_config.mlp_size > 0:
            mlp_label = f"{hidden} explicit"
        else:
            mlp_label = f"{hidden} ({self.model_config.mlp_mult}x dims)"
        if self.train_config.train_forever:
            target_epochs = "forever"
        elif self.train_config.epochs > 0:
            target_epochs = str(self.train_config.epochs)
        else:
            target_epochs = "steps"
        grid.add_row(
            Text(f"run {self.run_label}", style="bold cyan"),
            Text(f"data {self.data_label or '-'}", style="white"),
            Text(f"tokenizer {self.tokenizer_mode or '-'}", style="white"),
            Text(f"dtype {self.dtype_name}", style="white"),
        )
        grid.add_row(
            Text(
                f"model L{self.model_config.n_layer} H{self.model_config.n_head} "
                f"E{self.model_config.n_embd} B{self.model_config.block_size}",
                style="white",
            ),
            Text(f"head_dim {head_dim}", style="white"),
            Text(f"mlp {mlp_label}", style="white"),
            Text(f"params {human_int(self.total_params)}", style="green"),
        )
        grid.add_row(
            Text(f"lr_schedule {self.train_config.lr_schedule}", style="white"),
            Text(
                f"batch {self.train_config.batch_size}x{self.train_config.grad_accum}",
                style="white",
            ),
            Text(f"target epochs {target_epochs}", style="white"),
            Text(f"status {self.status}", style="yellow"),
        )
        return Panel(
            Group(
                grid,
                Text(f"web {self.web_url or 'off'}", style="cyan"),
            ),
            title="[bold]run overview[/]",
            border_style="cyan",
            box=box.ROUNDED,
        )

    def _stats(self) -> Panel:
        table = Table.grid(padding=(0, 2))
        for _ in range(4):
            table.add_column(justify="left")
        train = "-" if self.latest_train is None else f"{self.latest_train:.4f}"
        if self.train_delta is None:
            trend = Text("")
        elif self.train_delta < 0:
            trend = Text(f"  ▼ {abs(self.train_delta):.4f}", style="green")
        elif self.train_delta > 0:
            trend = Text(f"  ▲ {self.train_delta:.4f}", style="red")
        else:
            trend = Text("  =", style="dim")
        train_cell = Text.assemble(Text(f"train {train}", style="green"), trend)
        val = "-" if self.latest_val is None else f"{self.latest_val:.4f}"
        best = "-" if self.best_val is None else f"{self.best_val:.4f}"
        if self.best_step is not None and self.train_config.steps_per_epoch > 0:
            best += f" @ {self.best_step} ({self.best_step / self.train_config.steps_per_epoch:.1f} ep)"
        elapsed = time.time() - self.started
        if self.step > 0:
            eta = elapsed / max(1, self.step) * max(0, self.train_config.steps - self.step)
        else:
            eta = 0.0
        current_epoch = (
            self.step / self.train_config.steps_per_epoch
            if self.train_config.steps_per_epoch > 0
            else 0.0
        )
        if self.semantic_results:
            correct = sum(1 for item in self.semantic_results if len(item) > 3 and item[3])
            total_checks = len(self.semantic_results)
            acc = self.semantic_accuracy or 0.0
            semantic = f"{correct}/{total_checks} ({acc * 100:.1f}%)"
        else:
            semantic = "-"
        early = (
            f"patience {self.train_config.early_stop_patience} ep"
            if self.train_config.early_stop_patience > 0
            else "off"
        )
        if self.best_step is not None and self.train_config.steps_per_epoch > 0:
            since_best = f"{(self.step - self.best_step) / self.train_config.steps_per_epoch:.2f} ep"
        else:
            since_best = "-"
        ms_per_step = (
            1000.0 * self.tokens_per_step / self.latest_tok_s
            if self.latest_tok_s > 0
            else 0.0
        )
        table.add_row(
            Text(f"step {self.step}/{self.train_config.steps}", style="cyan"),
            Text(f"epoch {current_epoch:.2f}", style="dim"),
            train_cell,
            Text(f"val {val}", style="magenta"),
        )
        table.add_row(
            Text(f"best {best}", style="magenta"),
            Text(f"lr {self.latest_lr:.2e}", style="yellow"),
            Text(f"grad {self.latest_grad:.2f}", style="yellow"),
            Text(f"tok/s {self.latest_tok_s:,.0f}", style="white"),
        )
        table.add_row(
            Text(f"tokens {human_int(self.tokens_seen)}", style="white"),
            Text(f"elapsed {elapsed:,.0f}s", style="white"),
            Text(f"eta {eta:,.0f}s", style="white"),
            Text(f"ms/step {ms_per_step:,.0f}", style="white"),
        )
        table.add_row(
            Text(f"best step {self.best_step if self.best_step is not None else '-'}", style="dim"),
            Text(f"since best {since_best}", style="dim"),
            Text(f"early stop {early}", style="dim"),
            Text(f"semantic {semantic}", style="magenta"),
        )
        return Panel(table, title="training metrics", border_style="blue", box=box.ROUNDED)

    def _progress(self) -> Panel:
        completed = min(self.step, self.train_config.steps)
        total = max(1, self.train_config.steps)
        pct = 100.0 * completed / total
        bar = ProgressBar(total=total, completed=completed, width=48, complete_style="green")
        return Panel(
            Group(
                Text(f"{pct:5.1f}%  {completed:,} / {total:,} steps", style="white"),
                bar,
            ),
            title="progress",
            border_style="cyan",
            box=box.ROUNDED,
        )

    def _examples_table(self, limit: int = 4) -> Panel:
        table = Table(
            title=(
                f"live inference examples (first {limit}, full table after training; "
                f"max {self.train_config.sample_max_words} words, stop at dot, checked against ontology)"
            ),
            box=box.SIMPLE_HEAVY,
            expand=True,
        )
        table.add_column("#", justify="right", style="dim", width=3)
        table.add_column("prompt", style="cyan", ratio=2)
        table.add_column("continuation", style="green", ratio=3)
        table.add_column("words", justify="right", style="yellow", width=7)
        table.add_column("check", justify="center", width=9)
        table.add_column("top 5", style="white", ratio=2)
        table.add_column("rule", style="white", ratio=2)
        if not self.examples:
            table.add_row("", Text("waiting for the first sample ...", style="dim"), "", "", "", "", "")
        else:
            for i, item in enumerate(self.examples[:limit], 1):
                prompt, continuation, words, correct, rule = item[:5]
                branches = item[5] if len(item) > 5 else []
                status = Text("correct", style="green") if correct else Text("wrong", style="red")
                alt_text = " ".join(
                    f"{alt.get('token', '?')}({float(alt.get('p', 0)) * 100:.0f}%)"
                    for alt in branches[:5]
                ) or "-"
                table.add_row(
                    str(i),
                    Text(prompt),
                    Text(continuation),
                    str(words),
                    status,
                    Text(alt_text),
                    Text(rule or "-"),
                )
            if len(self.examples) > limit:
                table.add_row(
                    "",
                    Text(f"{len(self.examples) - limit} more examples in the final table", style="dim"),
                    "", "", "", "", "",
                )
        return Panel(table, border_style="green")

    def render(self):
        current_epoch = (
            self.step / self.train_config.steps_per_epoch
            if self.train_config.steps_per_epoch > 0
            else 0.0
        )
        train = "-" if self.latest_train is None else f"{self.latest_train:.4f}"
        val = "-" if self.latest_val is None else f"{self.latest_val:.4f}"
        best = "-" if self.best_val is None else f"{self.best_val:.4f}"
        line = Text.assemble(
            Text(f"step {self.step}/{self.train_config.steps}", style="bold cyan"),
            Text(f"  epoch {current_epoch:.2f}", style="white"),
            Text(f"  train {train}", style="green"),
            Text(f"  val {val}", style="magenta"),
            Text(f"  best {best}", style="magenta"),
        )
        total = max(1, self.train_config.steps)
        completed = min(self.step, total)
        bar = ProgressBar(
            total=total,
            completed=completed,
            width=max(20, console.width - 20),
            complete_style="green",
        )
        web_panel = Panel(
            Text(
                f"Live browser: {self.web_url if self.web_url else 'off (--no-web)'}",
                style="bold cyan",
            ),
            title="browser",
            border_style="cyan",
            box=box.ROUNDED,
        )
        progress_panel = Panel(
            Group(line, bar),
            title="progress",
            border_style="cyan",
            box=box.ROUNDED,
        )
        loss_panel = Panel(
            Text.from_ansi(
                make_loss_plot(
                    self.train_hist,
                    self.val_hist,
                    width=max(40, console.width - 4),
                    height=12,
                    current_step=self.step,
                    steps_per_epoch=self.train_config.steps_per_epoch,
                    current_lr=None,
                )
            ),
            title="loss",
            border_style="green",
            box=box.ROUNDED,
        )
        return Group(web_panel, progress_panel, loss_panel)


# ---------------------------------------------------------------------------
# checkpointing
# ---------------------------------------------------------------------------


def save_checkpoint(
    path: pathlib.Path,
    params: Dict[str, np.ndarray],
    optimizer: AdamW,
    step: int,
    best_val: Optional[float],
    history: Dict[str, List[Tuple[int, float]]],
    model_config: ModelConfig,
    train_config: TrainConfig,
    tokenizer: WordTokenizer,
    lr_multiplier: float = 1.0,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": "worldllm-autograd-v1",
        "step": step,
        "best_val": best_val,
        "history": history,
        "model_config": asdict(model_config),
        "train_config": asdict(train_config),
        "tokenizer": tokenizer.to_dict(),
        "params": params,
        "optimizer": optimizer.state_dict(),
        "lr_multiplier": lr_multiplier,
        "saved_at": now(),
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(path)


def load_checkpoint(path: pathlib.Path) -> Dict[str, Any]:
    if not path.exists():
        raise UserError(
            f"Checkpoint not found: {path}",
            "Train first with `python3 worldllm.py train --run <id>`, or pass --run to an existing run.",
        )
    try:
        with path.open("rb") as handle:
            payload = pickle.load(handle)
        global PARAM_NAMES
        PARAM_NAMES = list(payload.get("params", {}).keys())
        return payload
    except Exception as exc:
        raise UserError(
            f"Could not load checkpoint: {path}",
            f"{exc}\nThe checkpoint may be corrupted or from an incompatible version.",
        )


def load_run(
    run_dir: pathlib.Path,
    checkpoint_name: str = "last",
):
    if not run_dir.exists():
        raise UserError(
            f"Run folder not found: {run_dir}",
            "Use `python3 worldllm.py list` to see available runs.",
        )
    ckpt_path = run_dir / f"model_{checkpoint_name}.pkl"
    payload = load_checkpoint(ckpt_path)
    model_config = ModelConfig(**_filter_dataclass(ModelConfig, payload["model_config"]))
    train_config = TrainConfig(**_filter_dataclass(TrainConfig, payload["train_config"]))
    tokenizer = WordTokenizer.from_dict(payload["tokenizer"])
    params = payload["params"]
    return params, tokenizer, model_config, train_config, payload, ckpt_path


def latest_run_id(out_dir: pathlib.Path) -> Optional[str]:
    """Return the run id with the most recently modified last checkpoint."""
    candidates: List[Tuple[float, str]] = []
    if out_dir.exists():
        for child in out_dir.iterdir():
            if not child.is_dir() or not child.name.startswith("run_"):
                continue
            checkpoint = child / "model_last.pkl"
            if checkpoint.exists():
                candidates.append((checkpoint.stat().st_mtime, child.name[4:]))
    if not candidates:
        return None
    return max(candidates)[1]


def resolve_init_checkpoint(
    out_dir: pathlib.Path,
    spec: str,
    checkpoint_name: str = "last",
) -> Tuple[pathlib.Path, Optional[pathlib.Path]]:
    """Resolve a checkpoint file or a run directory to (checkpoint, config)."""
    path = pathlib.Path(spec).expanduser()
    if path.is_dir():
        candidate = path / f"model_{checkpoint_name}.pkl"
        if not candidate.exists():
            candidate = path / "model_last.pkl"
        if not candidate.exists():
            raise UserError(
                f"No checkpoint found in: {path}",
                "Pass a run directory containing model_last.pkl, or a checkpoint file.",
            )
        config = path / "config.json"
        return candidate, config if config.exists() else None
    if not path.exists():
        # convenience: treat a bare run id as a run inside --out
        run_candidate = out_dir / f"run_{spec}"
        if run_candidate.is_dir():
            return resolve_init_checkpoint(out_dir, str(run_candidate), checkpoint_name)
        raise UserError(
            f"Checkpoint not found: {path}",
            "Pass an existing model_last.pkl / model_best.pkl or a run directory.",
        )
    config = path.parent / "config.json"
    return path, config if config.exists() else None


def cli_flag_present(flag: str) -> bool:
    return any(arg == flag or arg.startswith(flag + "=") for arg in sys.argv[1:])


def apply_checkpoint_arch_to_args(
    args: argparse.Namespace,
    payload: Dict[str, Any],
    allow_block_override: bool = False,
) -> ModelConfig:
    """Force architecture flags to the checkpoint's architecture.

    A warm start can change the corpus, vocabulary and context length, but the
    transformer shape must stay the same so every non-embedding tensor can be
    copied. For --resume this is exactly the old behaviour; for --init-from it
    prevents incompatible CLI defaults from silently creating a different model.
    """
    config = ModelConfig(**_filter_dataclass(ModelConfig, payload["model_config"]))
    args.layers = config.n_layer
    args.heads = config.n_head
    args.embd = config.n_embd
    args.mlp_mult = config.mlp_mult
    args.mlp_size = config.mlp_size
    args.no_bias = not config.bias
    args.no_tie_weights = not config.tie_weights
    if getattr(args, "resume", False) or not allow_block_override:
        args.block_size = config.block_size
    return config


def warm_start_params(
    payload: Dict[str, Any],
    model_config: ModelConfig,
    tokenizer: WordTokenizer,
    rng: np.random.Generator,
    dtype,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Load weights from an older checkpoint into a (possibly) new vocabulary.

    Non-embedding tensors are copied when their shapes match. Token and
    position embeddings are remapped by token string and by position index, so
    a new corpus with additional words or a longer context can warm-start from
    an existing model instead of starting from random weights.
    """
    old_config = ModelConfig(**_filter_dataclass(ModelConfig, payload["model_config"]))
    for field in ("n_layer", "n_head", "n_embd", "mlp_mult", "mlp_size", "bias", "tie_weights"):
        if getattr(old_config, field) != getattr(model_config, field):
            raise UserError(
                f"Cannot warm-start: architecture field {field!r} differs "
                f"({getattr(old_config, field)!r} -> {getattr(model_config, field)!r}).",
                "Keep --layers/--heads/--embd/--mlp-* and --no-bias/--no-tie-weights "
                "compatible with the checkpoint, or start a new random run.",
            )
    old_params = payload["params"]
    for required in ("token_embedding", "position_embedding"):
        if required not in old_params:
            raise UserError(
                f"Checkpoint is missing {required!r}.",
                "Use a checkpoint produced by this worldllm version.",
            )
    old_tokenizer = WordTokenizer.from_dict(payload["tokenizer"])
    new_params = init_params(model_config, rng, dtype)
    copied = 0
    skipped: List[str] = []
    for name, old_value in old_params.items():
        if name in ("token_embedding", "position_embedding", "lm_head"):
            continue
        new_value = new_params.get(name)
        if new_value is not None and tuple(new_value.shape) == tuple(np.asarray(old_value).shape):
            new_params[name] = np.asarray(old_value, dtype=new_value.dtype).copy()
            copied += 1
        else:
            skipped.append(name)

    old_embedding = np.asarray(old_params["token_embedding"])
    new_embedding = np.asarray(new_params["token_embedding"]).copy()
    mapped_tokens = 0
    for token, old_id in old_tokenizer.stoi.items():
        new_id = tokenizer.stoi.get(token)
        if new_id is None or old_id >= old_embedding.shape[0] or new_id >= new_embedding.shape[0]:
            continue
        new_embedding[new_id] = old_embedding[old_id]
        mapped_tokens += 1
    new_params["token_embedding"] = new_embedding

    if "lm_head" in old_params and "lm_head" in new_params:
        old_head = np.asarray(old_params["lm_head"])
        new_head = np.asarray(new_params["lm_head"]).copy()
        for token, old_id in old_tokenizer.stoi.items():
            new_id = tokenizer.stoi.get(token)
            if new_id is None or old_id >= old_head.shape[0] or new_id >= new_head.shape[0]:
                continue
            new_head[new_id] = old_head[old_id]
        new_params["lm_head"] = new_head

    old_position = np.asarray(old_params["position_embedding"])
    new_position = np.asarray(new_params["position_embedding"]).copy()
    shared_positions = min(old_position.shape[0], new_position.shape[0])
    new_position[:shared_positions] = old_position[:shared_positions]
    new_params["position_embedding"] = new_position

    new_tokens = sum(1 for token in tokenizer.stoi if token not in old_tokenizer.stoi)
    stats = {
        "copied_params": copied,
        "skipped_params": skipped,
        "mapped_tokens": mapped_tokens,
        "new_tokens": new_tokens,
        "old_step": int(payload.get("step", 0)),
        "old_best_val": payload.get("best_val"),
        "old_context": int(old_config.block_size),
        "new_context": int(model_config.block_size),
        "old_vocab": int(len(old_tokenizer)),
        "new_vocab": int(len(tokenizer)),
    }
    return new_params, stats


# ---------------------------------------------------------------------------
# generation helpers
# ---------------------------------------------------------------------------


def prettify_continuation(continuation: str, mode: str = "word") -> str:
    if not continuation:
        return ""
    if mode != "word":
        return continuation
    if continuation[0] in ".,":
        return continuation
    return " " + continuation


def generate_for_prompt(
    params: Dict[str, np.ndarray],
    model_config: ModelConfig,
    tokenizer: WordTokenizer,
    prompt: str,
    max_words: int,
    temperature: float,
    top_k: int,
    rng: np.random.Generator,
) -> Tuple[str, int]:
    prompt_ids_text = prompt
    if tokenizer.mode not in ("word", "prolog") and prompt_ids_text and not prompt_ids_text.endswith(" "):
        prompt_ids_text += " "
    ids = tokenizer.encode(prompt_ids_text)
    if not ids:
        ids = [tokenizer.unk_id]
    if len(ids) > model_config.block_size:
        ids = ids[-model_config.block_size :]
    idx = np.asarray([ids], dtype=np.int64)
    stop_id = tokenizer.stoi.get(".", None)
    generated: List[int] = []
    words = 0
    prev_letter = False
    max_new_tokens = max_words * 16 + 16
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -model_config.block_size :]
        logits = forward_logits(params, model_config, idx_cond, train=False)
        logits = np.asarray(logits[0, -1, :], dtype=np.float64)
        if temperature <= 0:
            next_id = int(np.argmax(logits))
        else:
            logits = logits / max(temperature, 1e-8)
            if top_k > 0:
                top = np.argpartition(logits, -min(top_k, len(logits)))[-min(top_k, len(logits)) :]
                keep = np.full_like(logits, -np.inf)
                keep[top] = logits[top]
                logits = keep
            logits = logits - np.max(logits)
            probs = np.exp(logits)
            probs = probs / np.sum(probs)
            next_id = int(rng.choice(len(probs), p=probs))
        idx = np.concatenate([idx, np.asarray([[next_id]], dtype=np.int64)], axis=1)
        if next_id in (tokenizer.pad_id, tokenizer.unk_id):
            continue
        token = tokenizer.itos.get(next_id)
        if token is None:
            continue
        generated.append(next_id)
        if token == ".":
            break
        if tokenizer.mode == "chars":
            is_letter = token.isalpha()
            if is_letter and not prev_letter:
                words += 1
            prev_letter = is_letter
        else:
            if tokenizer.is_word_token(token):
                words += 1
        if words >= max_words:
            break
    return tokenizer.decode(generated), words


def generate_examples(
    params: Dict[str, np.ndarray],
    model_config: ModelConfig,
    tokenizer: WordTokenizer,
    prompts: Sequence[str],
    max_words: int,
    temperature: float,
    top_k: int,
    seed: int,
    context: Optional[SemanticContext] = None,
    branch_k: int = 5,
) -> List[Tuple[str, str, int, bool, str, List[Dict[str, Any]]]]:
    results: List[Tuple[str, str, int, bool, str, List[Dict[str, Any]]]] = []
    for i, prompt in enumerate(prompts):
        rng = np.random.default_rng(seed + i * 17)
        continuation, words = generate_for_prompt(
            params,
            model_config,
            tokenizer,
            prompt,
            max_words,
            temperature,
            top_k,
            rng,
        )
        if context is not None:
            correct, rule = evaluate_live_example(prompt, continuation, context)
        else:
            correct, rule = False, "no ontology context"
        branches = []
        if tokenizer.mode != "chars":
            branches = predict_top_words(
                params, model_config, tokenizer, prompt, k=max(1, branch_k)
            )
        results.append((prompt, continuation, words, bool(correct), rule, branches))
    return results


def print_sample_table(
    examples: Sequence[Tuple[str, str, int, bool, str]],
    title: str = "samples",
) -> None:
    table = Table(title=title, box=box.ROUNDED, expand=True)
    table.add_column("#", justify="right", style="dim", width=3)
    table.add_column("prompt", style="cyan", ratio=2)
    table.add_column("continuation", style="green", ratio=3)
    table.add_column("words", justify="right", style="yellow", width=7)
    table.add_column("check", justify="center", width=9)
    table.add_column("top 5", style="white", ratio=2)
    table.add_column("rule", style="white", ratio=2)
    for i, item in enumerate(examples, 1):
        prompt, continuation, words, correct, rule = item[:5]
        branches = item[5] if len(item) > 5 else []
        status = Text("correct", style="green") if correct else Text("wrong", style="red")
        alt_text = " ".join(
            f"{alt.get('token', '?')}({float(alt.get('p', 0)) * 100:.0f}%)"
            for alt in branches[:5]
        ) or "-"
        table.add_row(
            str(i),
            Text(prompt),
            Text(continuation),
            str(words),
            status,
            Text(alt_text),
            Text(rule or "-"),
        )
    console.print(table)


# ---------------------------------------------------------------------------
# semantic checking against the ontology
# ---------------------------------------------------------------------------


DETERMINERS = {
    "a", "an", "the", "some", "any", "this", "that", "these", "those", "another",
}
PREFIX_WORDS = DETERMINERS | {
    "hot", "cold", "warm", "cool", "wet", "dry", "big", "small", "tall", "short",
    "long", "fast", "slow", "old", "young", "new", "good", "bad", "true", "false",
    "hard", "soft", "full", "empty", "alive", "dead", "loud", "quiet", "clean",
    "dirty", "strong", "weak", "light", "dark", "male", "female", "high", "low",
    "very", "much", "more", "less", "same", "different", "other", "many", "few",
    "no", "all", "each", "both", "every",
}


def _clean_phrase(phrase: str) -> str:
    phrase = re.sub(r"[^a-z ]+", " ", phrase.lower())
    phrase = re.sub(r"\s+", " ", phrase).strip()
    words = phrase.split()
    while words and words[0] in DETERMINERS:
        words.pop(0)
    return " ".join(words)


class SemanticOntology:
    def __init__(self, nodes: Dict[str, Dict[str, Any]], disjoint_skip: Sequence[Sequence[str]]):
        self.nodes = nodes
        self.disjoint_skip = {frozenset(pair) for pair in disjoint_skip}

    def __contains__(self, name: str) -> bool:
        return name in self.nodes

    def ancestors(self, name: str) -> List[str]:
        out: List[str] = []
        seen = set()
        cur = self.nodes.get(name, {}).get("parent")
        while cur is not None and cur not in seen:
            out.append(cur)
            seen.add(cur)
            cur = self.nodes.get(cur, {}).get("parent")
        return out

    def is_ancestor(self, a: str, b: str) -> bool:
        return a in self.ancestors(b)

    def normalize(self, name: str) -> Optional[str]:
        name = _clean_phrase(name)
        if not name:
            return None
        if name in self.nodes:
            return name
        for other, info in self.nodes.items():
            if info.get("plural") == name:
                return other
        for suffix, replacement in (("ies", "y"), ("es", ""), ("s", "")):
            if name.endswith(suffix):
                candidate = name[: -len(suffix)] + replacement
                if candidate in self.nodes:
                    return candidate
        return None

    def siblings(self, name: str) -> List[str]:
        parent = self.nodes.get(name, {}).get("parent")
        if parent is None:
            return []
        return [
            other
            for other, node in self.nodes.items()
            if node.get("parent") == parent and other != name
        ]

    def descendants(self, name: str) -> List[str]:
        out: List[str] = []

        def walk(current: str) -> None:
            for other, node in self.nodes.items():
                if node.get("parent") == current:
                    out.append(other)
                    walk(other)

        walk(name)
        return out


class SemanticContext:
    def __init__(
        self,
        ontology: Optional[SemanticOntology],
        can_verbs: Dict[str, set],
        can_objects: Dict[Tuple[str, str], set],
        cannot_verbs: Dict[str, set],
        has_facts: set,
        opposite_facts: set,
        property_facts: set,
    ):
        self.ontology = ontology
        self.can_verbs = can_verbs
        self.can_objects = can_objects
        self.cannot_verbs = cannot_verbs
        self.has_facts = has_facts
        self.opposite_facts = opposite_facts
        self.property_facts = property_facts


def load_semantic_ontology(data_path: pathlib.Path) -> Optional[SemanticOntology]:
    sidecar = data_path.with_suffix(".ontology.json")
    if sidecar.exists():
        try:
            payload = json.loads(sidecar.read_text(encoding="utf-8"))
            return SemanticOntology(
                payload.get("nodes", {}),
                payload.get("disjoint_skip", []),
            )
        except Exception:
            return None
    if "ontology" not in data_path.stem.lower():
        return None
    try:
        import generate_ontology_world as onto
        nodes = {name: {"parent": node.parent} for name, node in onto.NODES.items()}
        return SemanticOntology(nodes, [tuple(pair) for pair in onto.DISJOINT_SKIP])
    except Exception:
        return None


def build_semantic_context(data_path: pathlib.Path) -> Optional[SemanticContext]:
    try:
        text = read_data_text(data_path)
    except UserError:
        return None
    from collections import defaultdict

    can_verbs: Dict[str, set] = defaultdict(set)
    can_objects: Dict[Tuple[str, str], set] = defaultdict(set)
    cannot_verbs: Dict[str, set] = defaultdict(set)
    has_facts = set()
    opposite_facts = set()
    property_facts = set()
    can_re = re.compile(r"^(?:a |an |the )?(.+?) can (not )?([a-z]+)(?: (.+?))?$")
    has_re = re.compile(r"^(?:a |an |the )?(.+?) has (?:a |an |the )?(.+?)$")
    opposite_re = re.compile(r"^(.+?) is the opposite of (.+)$")
    property_re = re.compile(
        r"^(?:a |an |the )?(.+?) (?:is|are) "
        r"(hot|cold|warm|cool|wet|dry|big|small|tall|short|long|fast|slow|"
        r"old|young|new|good|bad|true|false|hard|soft|full|empty|alive|dead|"
        r"loud|quiet|clean|dirty|strong|weak|light|dark|high|low)$"
    )
    for raw in text.split(". "):
        sentence = raw.strip()
        if not sentence:
            continue
        if sentence.endswith("."):
            sentence = sentence[:-1]
        if sentence.startswith("if "):
            continue
        for part in re.split(r"\s*(?:,\s*)?and\s+", sentence):
            part = part.strip()
            if not part:
                continue
            match = can_re.match(part)
            if match:
                subject = _clean_phrase(match.group(1))
                negative = bool(match.group(2))
                verb = match.group(3)
                obj = match.group(4)
                if negative:
                    cannot_verbs[subject].add(verb)
                    continue
                can_verbs[subject].add(verb)
                if obj:
                    can_objects[(subject, verb)].add(_clean_phrase(obj))
                continue
            match = has_re.match(part)
            if match:
                has_facts.add((_clean_phrase(match.group(1)), _clean_phrase(match.group(2))))
                continue
            match = opposite_re.match(part)
            if match:
                a = _clean_phrase(match.group(1))
                b = _clean_phrase(match.group(2))
                opposite_facts.add((a, b))
                opposite_facts.add((b, a))
                continue
            match = property_re.match(part)
            if match:
                property_facts.add((_clean_phrase(match.group(1)), match.group(2)))
                continue
    ontology = load_semantic_ontology(data_path)
    return SemanticContext(
        ontology,
        can_verbs,
        can_objects,
        cannot_verbs,
        has_facts,
        opposite_facts,
        property_facts,
    )


def first_word(text: str) -> str:
    match = re.search(r"[a-z]+", text)
    return match.group(0) if match else ""


def first_content_word(text: str) -> str:
    for word in re.findall(r"[a-z]+", text):
        if word not in DETERMINERS:
            return word
    return ""


def evaluate_semantic(
    context: SemanticContext,
    test_type: str,
    subject: str,
    prediction: str,
) -> Tuple[bool, str]:
    if not prediction:
        return False, "no word predicted"
    ontology = context.ontology
    def examples(items: Sequence[str], limit: int = 4) -> str:
        shown = list(dict.fromkeys(items))[:limit]
        return ", ".join(shown)

    if test_type == "is_a":
        if ontology is None:
            return False, "ontology unavailable"
        ancestors = ontology.ancestors(subject)
        valid = set(ancestors) | {subject}
        rule = f"ancestor of {subject}"
        if ancestors:
            rule += f" (e.g. {examples(ancestors)})"
        return prediction in valid, rule
    if test_type == "not_a":
        if ontology is None:
            return False, "ontology unavailable"
        siblings = sorted(ontology.siblings(subject))
        rule = f"disjoint from {subject}"
        if siblings:
            rule += f" (e.g. {examples(siblings)})"
        if prediction not in ontology.nodes:
            return False, rule
        if prediction == subject:
            return False, rule
        if ontology.is_ancestor(prediction, subject) or ontology.is_ancestor(subject, prediction):
            return False, rule
        if frozenset((subject, prediction)) in ontology.disjoint_skip:
            return False, rule
        return True, rule
    if test_type == "not_every":
        if ontology is None:
            return False, "ontology unavailable"
        descendants = ontology.descendants(subject)
        rule = f"proper subtype of {subject}"
        if descendants:
            rule += f" (e.g. {examples(descendants)})"
        if prediction not in ontology.nodes:
            return False, rule
        if prediction == subject:
            return False, rule
        return ontology.is_ancestor(subject, prediction), rule
    if test_type == "can_verb":
        valid = context.can_verbs.get(subject, set())
        rule = f"verb for {subject}"
        if valid:
            rule += f" (e.g. {examples(sorted(valid))})"
        return prediction in valid, rule
    if test_type == "can_see":
        valid = context.can_objects.get((subject, "see"), set())
        rule = f"object {subject} can see"
        if valid:
            rule += f" (e.g. {examples(sorted(valid))})"
        return prediction in valid, rule
    if test_type == "has":
        valid = {obj for (subj, obj) in context.has_facts if subj == subject}
        rule = f"part of {subject}"
        if valid:
            rule += f" (e.g. {examples(sorted(valid))})"
        return prediction in valid, rule
    if test_type == "property":
        valid = {adj for (subj, adj) in context.property_facts if subj == subject}
        rule = f"property of {subject}"
        if valid:
            rule += f" (e.g. {examples(sorted(valid))})"
        return prediction in valid, rule
    if test_type == "can_not_verb":
        valid = context.cannot_verbs.get(subject, set())
        rule = f"cannot verb for {subject}"
        if valid:
            rule += f" (e.g. {examples(sorted(valid))})"
        return prediction in valid, rule
    return False, "no matching test"


def predict_top_words(
    params: Dict[str, np.ndarray],
    model_config: ModelConfig,
    tokenizer: WordTokenizer,
    prompt: str,
    k: int = 5,
) -> List[Dict[str, Any]]:
    text = prompt
    if tokenizer.mode not in ("word", "prolog") and text and not text.endswith(" "):
        text += " "
    ids = tokenizer.encode(text)
    if not ids:
        ids = [tokenizer.unk_id]
    ids = ids[-model_config.block_size :]
    idx = np.asarray([ids], dtype=np.int64)
    logits = forward_logits(params, model_config, idx, train=False)
    logits = np.asarray(logits[0, -1, :], dtype=np.float64)
    for token_id, token in tokenizer.itos.items():
        if token in DETERMINERS or not re.fullmatch(r"[a-z]+", token):
            logits[token_id] = -np.inf
    finite = np.isfinite(logits)
    if not finite.any():
        return []
    shifted = logits - np.max(logits[finite])
    exp_scores = np.where(finite, np.exp(shifted), 0.0)
    total = exp_scores.sum()
    if total <= 0:
        return []
    probs = exp_scores / total
    order = np.argsort(np.where(finite, probs, -np.inf))[::-1]
    out = []
    for token_id in order:
        if not np.isfinite(logits[token_id]):
            break
        out.append(
            {
                "token": tokenizer.itos.get(int(token_id), ""),
                "p": float(probs[token_id]),
            }
        )
        if len(out) >= k:
            break
    return out


def predict_next_word(
    params: Dict[str, np.ndarray],
    model_config: ModelConfig,
    tokenizer: WordTokenizer,
    prompt: str,
) -> str:
    top = predict_top_words(params, model_config, tokenizer, prompt, k=1)
    return top[0]["token"] if top else ""


CLAUSE_CONNECTOR_RE = re.compile(
    r"\s*(?:,\s*(?:and|but|so|because)\s+|\s+(?:and|but|so|because)\s+)\s*"
)


def split_clauses(text: str) -> List[str]:
    sentences = re.split(r"(?<=[.!?])\s+", text.lower())
    clauses: List[str] = []
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        sentence = sentence.rstrip(".!?")
        for part in CLAUSE_CONNECTOR_RE.split(sentence):
            part = part.strip()
            if part:
                clauses.append(part)
    return clauses


def find_node_in_phrase(phrase: str, ontology: Optional[SemanticOntology]) -> Optional[str]:
    if ontology is None:
        return None
    cleaned = _clean_phrase(phrase)
    if not cleaned:
        return None
    cleaned = re.sub(r"^(?:kind of|type of) ", "", cleaned)
    if cleaned in ontology.nodes:
        return cleaned
    underscored = cleaned.replace(" ", "_")
    if underscored in ontology.nodes:
        return underscored
    words = cleaned.split()
    if len(words) == 1:
        return ontology.normalize(words[0])
    if len(words) > 3:
        return None
    head = ontology.normalize(words[-1])
    if head is None:
        return None
    for word in words[:-1]:
        if word not in PREFIX_WORDS:
            return None
    return head


def _is_water_body(node: Optional[str], ontology: Optional[SemanticOntology]) -> bool:
    if node is None:
        return False
    if node == "water":
        return True
    if ontology is None:
        return node in {"sea", "ocean", "river", "lake"}
    return node == "water_body" or node in {"sea", "ocean", "river", "lake"} or ontology.is_ancestor("water_body", node)


def evaluate_clause(
    clause: str,
    context: SemanticContext,
    last_subject: Optional[str] = None,
) -> Tuple[bool, str, Optional[str]]:
    ontology = context.ontology
    text = clause.strip().lower()
    text = re.sub(r"^(if|then|so|because|and|but|also)\s+", "", text).strip()
    if not text:
        return None, "empty clause", None
    if last_subject:
        text = re.sub(r"^(it|they|he|she|this|that)\b", last_subject, text)

    conditional = re.match(
        r"^(?:a |an |the )?thing is (.+?) then it is (not )?(.+)$", text
    )
    if conditional:
        subject = find_node_in_phrase(conditional.group(1), ontology)
        negative = bool(conditional.group(2))
        obj = find_node_in_phrase(conditional.group(3), ontology)
        if ontology is None:
            return False, "ontology unavailable", subject
        if subject and obj:
            if negative:
                rule = f"if {subject} then not {obj}"
                if subject == obj:
                    return False, rule, subject
                if ontology.is_ancestor(obj, subject) or ontology.is_ancestor(subject, obj):
                    return False, rule, subject
                if frozenset((subject, obj)) in ontology.disjoint_skip:
                    return False, rule, subject
                return True, rule, subject
            rule = f"if {subject} then {obj}"
            if obj == subject or ontology.is_ancestor(obj, subject):
                return True, rule, subject
            return False, rule, subject
        return False, "no matching fact", subject

    match = re.match(r"^(?:not every|not all)\s+(.+?)\s+(?:is|are)\s+(.+)$", text)
    if match:
        subject = find_node_in_phrase(match.group(1), ontology)
        obj = find_node_in_phrase(match.group(2), ontology)
        if ontology is None:
            return False, "ontology unavailable", subject
        if subject and obj:
            rule = f"not every {subject} is {obj}"
            if subject == obj:
                return False, rule, subject
            if ontology.is_ancestor(obj, subject):
                return False, rule, subject
            # Y is a descendant, disjoint, or otherwise not an ancestor of X:
            # there exists an X that is not Y, so the statement is true.
            return True, rule, subject
        return False, "no matching fact", subject

    match = re.match(r"^(.+?)\s+(?:is|are)\s+not\s+(.+)$", text)
    if match:
        subject = find_node_in_phrase(match.group(1), ontology)
        obj = find_node_in_phrase(match.group(2), ontology)
        if ontology is None:
            return False, "ontology unavailable", subject
        if subject is None:
            cleaned_subject = _clean_phrase(match.group(1))
            return None, f"unknown concept: {cleaned_subject}", cleaned_subject or None
        if subject and obj:
            rule = f"{subject} is not {obj}"
            if subject == obj:
                return False, rule, subject
            if ontology.is_ancestor(obj, subject) or ontology.is_ancestor(subject, obj):
                return False, rule, subject
            if frozenset((subject, obj)) in ontology.disjoint_skip:
                return False, rule, subject
            return True, rule, subject
        return False, "no matching fact", subject

    match = re.match(r"^(.+?)\s+(?:is|are)\s+the opposite of\s+(.+)$", text)
    if match:
        a = _clean_phrase(match.group(1))
        b = _clean_phrase(match.group(2))
        if (a, b) in context.opposite_facts or (b, a) in context.opposite_facts:
            return True, f"{a} is the opposite of {b}", None
        return False, "no matching fact", None

    match = re.match(
        r"^(.+?)\s+(cannot|can not|can)\s+([a-z]+)"
        r"(?:\s+(?:(?:in|on|at|to|from|with|under|over)\s+)?(.+))?$",
        text,
    )
    if match:
        subject = find_node_in_phrase(match.group(1), ontology)
        mode = match.group(2)
        verb = match.group(3)
        obj_phrase = match.group(4)
        obj = find_node_in_phrase(obj_phrase, ontology) if obj_phrase else None
        if subject is None:
            return False, "no matching fact", None
        subject_verbs = context.can_verbs.get(subject, set())
        cannot = context.cannot_verbs.get(subject, set())
        all_verbs = set().union(*context.can_verbs.values()) if context.can_verbs else set()
        positive = verb in subject_verbs
        negative = verb in cannot
        if obj_phrase:
            if verb == "swim" and _is_water_body(obj, ontology):
                pass
            elif verb == "fly" and obj in {"air", "sky"}:
                pass
            elif verb in {"walk", "run", "jump"} and obj in {
                "ground", "earth", "field", "forest", "mountain", "hill", "valley",
            }:
                pass
            else:
                positive = positive and bool(obj) and obj in context.can_objects.get((subject, verb), set())
        rule = f"{subject} {mode} {verb}" + (f" {obj}" if obj else "")
        if mode == "can":
            if positive:
                return True, rule, subject
            if subject in context.can_verbs or negative:
                return False, rule, subject
            return None, rule, subject
        if positive:
            return False, rule, subject
        if negative:
            return True, rule, subject
        if subject in context.can_verbs and verb in all_verbs:
            return True, rule, subject
        return None, rule, subject

    match = re.match(r"^(.+?)\s+(?:has|have)\s+(.+)$", text)
    if match:
        subject = find_node_in_phrase(match.group(1), ontology)
        obj = find_node_in_phrase(match.group(2), ontology)
        rule = f"{subject} has {obj}" if subject and obj else "has"
        if subject and obj and (subject, obj) in context.has_facts:
            return True, rule, subject
        return None, rule, subject

    match = re.match(r"^(.+?)\s+(?:is|are)\s+(.+)$", text)
    if match:
        subject = find_node_in_phrase(match.group(1), ontology)
        obj_phrase = match.group(2)
        obj = find_node_in_phrase(obj_phrase, ontology)
        if subject is None:
            cleaned_subject = _clean_phrase(match.group(1))
            return None, f"unknown concept: {cleaned_subject}", cleaned_subject or None
        if obj is not None and ontology is not None:
            rule = f"{subject} is {obj}"
            if obj == subject or ontology.is_ancestor(obj, subject):
                return True, rule, subject
            return False, rule, subject
        cleaned = _clean_phrase(obj_phrase)
        adj = cleaned.split()[-1] if cleaned else ""
        if (subject, adj) in context.property_facts:
            return True, f"{subject} is {adj}", subject
        return False, "no matching fact", subject

    return False, "no matching fact", None


_CHAIN_SENTENCE_RE = re.compile(
    r"^(?P<subject>.+?)\s+(?:is|are)\s+(?:(?P<premise_neg>not)\s+)?(?P<premise>.+?)\s+"
    r"(?:so|therefore|and)\s+(?:it|they)\s+(?:is|are)\s+"
    r"(?:(?P<conclusion_neg>not)\s+)?(?P<conclusion>.+)$"
)


def _evaluate_chain_sentence(
    text: str,
    context: SemanticContext,
) -> Optional[List[Tuple[str, Optional[bool], str]]]:
    """Evaluate 'X is Y so it is Z' as premise + pronoun conclusion."""
    ontology = context.ontology
    if ontology is None:
        return None
    match = _CHAIN_SENTENCE_RE.match(text.strip().rstrip(".!?"))
    if not match:
        return None
    subject_phrase = match.group("subject").strip()
    premise_phrase = match.group("premise").strip()
    conclusion_phrase = match.group("conclusion").strip()
    premise_negated = bool(match.group("premise_neg"))
    conclusion_negated = bool(match.group("conclusion_neg"))
    subject = find_node_in_phrase(subject_phrase, ontology)
    premise = find_node_in_phrase(premise_phrase, ontology)
    conclusion = find_node_in_phrase(conclusion_phrase, ontology)
    if premise is None or conclusion is None:
        return None
    premise_clause = f"{subject_phrase} is {'not ' if premise_negated else ''}{premise_phrase}"
    conclusion_clause = f"it is {'not ' if conclusion_negated else ''}{conclusion_phrase}"
    premise_relation = (
        premise == conclusion
        or ontology.is_ancestor(conclusion, premise)
    )
    relation_valid = (not premise_relation) if conclusion_negated else premise_relation
    if subject is None:
        cleaned = _clean_phrase(subject_phrase)
        premise_status: Optional[bool] = None
        premise_rule = f"unknown concept: {cleaned}; premise cannot be verified"
    else:
        positive_premise = (
            premise == subject
            or ontology.is_ancestor(premise, subject)
        )
        premise_status = (not positive_premise) if premise_negated else positive_premise
        premise_rule = f"{subject} is {'not ' if premise_negated else ''}{premise}"
    if relation_valid:
        conclusion_status: Optional[bool] = True
        conclusion_rule = f"if {subject or _clean_phrase(subject_phrase)} is {premise}, then {conclusion} is an ancestor of {premise}"
        if subject is not None and (
            conclusion == subject or ontology.is_ancestor(conclusion, subject)
        ):
            conclusion_rule = f"{conclusion} is an ancestor of {subject}"
        if conclusion_negated:
            conclusion_rule += " (negated conclusion)"
    else:
        conclusion_status = False
        conclusion_rule = f"{conclusion} is not an ancestor of {premise}"
        if conclusion_negated:
            conclusion_rule = f"{conclusion} is an ancestor of {premise}, so the negated conclusion is false"
    return [
        (premise_clause, premise_status, premise_rule),
        (conclusion_clause, conclusion_status, conclusion_rule),
    ]


def evaluate_text(
    prompt: str,
    continuation: str,
    context: SemanticContext,
) -> Tuple[bool, str, List[Tuple[str, bool, str]]]:
    full_text = (prompt + " " + continuation).strip()
    ended_properly = bool(full_text.endswith("."))
    chained = _evaluate_chain_sentence(full_text, context)
    if chained is not None:
        results = chained
    else:
        clauses = split_clauses(full_text)
        results = []
        last_subject: Optional[str] = None
        for clause in clauses:
            status, rule, subject = evaluate_clause(clause, context, last_subject)
            if subject:
                last_subject = subject
            results.append((clause, status, rule))
    if not results:
        return False, "no checkable clause", results
    overall = ended_properly and all(status is True for _, status, _ in results)
    true_count = sum(1 for _, status, _ in results if status is True)
    false_count = sum(1 for _, status, _ in results if status is False)
    unknown_count = sum(1 for _, status, _ in results if status is None)
    shown = []
    for clause, status, _ in results[:6]:
        label = "true" if status is True else "false" if status is False else "unknown"
        shown.append(f"[{label}] {clause}")
    summary = " | ".join(shown)
    if len(results) > 6:
        summary += " | ..."
    if not ended_properly:
        summary += " || sentence does not end with a dot"
    summary += f" || {true_count} true, {false_count} false"
    if unknown_count:
        summary += f", {unknown_count} unknown"
    return overall, summary, results


def semantic_verdict(
    overall: bool,
    clauses: Sequence[Tuple[str, Optional[bool], str]],
    ended_properly: bool = True,
) -> str:
    if overall:
        return "correct"
    if not ended_properly or not clauses:
        return "wrong"
    statuses = [ok for _clause, ok, _rule in clauses]
    if any(ok is False for ok in statuses):
        return "wrong"
    if any(ok is None for ok in statuses):
        return "conditional" if any(ok is True for ok in statuses) else "unknown"
    return "wrong"


def evaluate_live_example(
    prompt: str,
    continuation: str,
    context: SemanticContext,
) -> Tuple[bool, str]:
    overall, summary, _ = evaluate_text(prompt, continuation, context)
    return overall, summary


_QUALITY_MASS = {"water", "air", "fire", "meat"}
_QUALITY_UNIQUE = {"sun", "moon", "earth"}


def _quality_np_word(word: str) -> str:
    if word in _QUALITY_MASS or word in _QUALITY_UNIQUE:
        return word
    return ("an " if word[:1] in "aeiou" else "a ") + word


def build_quality_tests(context: SemanticContext, limit: int = 100):
    """Build a balanced content-quality suite from the ontology and text facts."""
    if context is None or context.ontology is None:
        return list(SEMANTIC_TESTS)
    ontology = context.ontology
    nodes = list(ontology.nodes)
    buckets: Dict[str, List[Tuple[str, str, Optional[str], str]]] = {
        "is_a": [],
        "not_a": [],
        "not_every": [],
        "can_verb": [],
        "can_see": [],
        "can_not": [],
        "has": [],
        "property": [],
        "chain": [],
        "conditional": [],
    }
    seen = set()

    def add(category: str, prompt: str, test_type: str, subject: Optional[str]) -> None:
        if prompt in seen:
            return
        seen.add(prompt)
        buckets[category].append((prompt, test_type, subject, category))

    for node in nodes:
        parent = ontology.nodes[node].get("parent")
        if parent:
            article = "an" if parent[:1] in "aeiou" else "a"
            add("is_a", f"{_quality_np_word(node)} is {article}", "is_a", node)
            add(
                "conditional",
                f"if a thing is {_quality_np_word(node)} then it is a",
                "is_a",
                node,
            )
            grand = ontology.nodes[parent].get("parent") if parent in ontology.nodes else None
            if grand:
                add(
                    "chain",
                    f"{_quality_np_word(node)} is {_quality_np_word(parent)} so it is a",
                    "is_a",
                    node,
                )
        if node != "thing":
            add("not_a", f"{_quality_np_word(node)} is not a", "not_a", node)
        if ontology.descendants(node):
            add("not_every", f"not every {node} is a", "not_every", node)
        if context.can_verbs.get(node):
            add("can_verb", f"{_quality_np_word(node)} can", "can_verb", node)
        if context.can_objects.get((node, "see")):
            add("can_see", f"{_quality_np_word(node)} can see a", "can_see", node)
        if context.cannot_verbs.get(node):
            add("can_not", f"{_quality_np_word(node)} can not", "can_not_verb", node)
        parts = sorted({obj for (subj, obj) in context.has_facts if subj == node})
        if parts:
            add("has", f"{_quality_np_word(node)} has a", "has", node)
        props = sorted({adj for (subj, adj) in context.property_facts if subj == node})
        if props:
            add("property", f"{_quality_np_word(node)} is", "property", node)

    order = [
        "is_a",
        "not_a",
        "not_every",
        "can_verb",
        "can_see",
        "can_not",
        "has",
        "property",
        "chain",
        "conditional",
    ]
    tests = []
    while len(tests) < limit and any(buckets[key] for key in order):
        for key in order:
            if buckets[key] and len(tests) < limit:
                tests.append(buckets[key].pop(0))
    return tests


def _random_target_sequence(
    context: SemanticContext,
    rng: random.Random,
    max_clauses: int = 2,
) -> Optional[Tuple[str, str, str, str, str]]:
    """Return (target, prompt, expected, category, summary) for a true random sentence."""
    ontology = context.ontology
    if ontology is None:
        return None
    nodes = [name for name in ontology.nodes if name]
    if not nodes:
        return None

    def np_word(name: str) -> str:
        return _quality_np_word(name)

    def ancestors(name: str) -> List[str]:
        return ontology.ancestors(name)

    def disjoint(a: str, b: str) -> bool:
        return a != b and not ontology.is_ancestor(a, b) and not ontology.is_ancestor(b, a)

    def make_is_a() -> Optional[Tuple[str, str]]:
        candidates = [name for name in nodes if ancestors(name)]
        if not candidates:
            return None
        subject = rng.choice(candidates)
        target = rng.choice(ancestors(subject))
        return f"{np_word(subject)} is {np_word(target)}", "is_a"

    def make_not_a() -> Optional[Tuple[str, str]]:
        for _ in range(80):
            a, b = rng.choice(nodes), rng.choice(nodes)
            if disjoint(a, b):
                return f"{np_word(a)} is not {np_word(b)}", "not_a"
        return None

    def make_can() -> Optional[Tuple[str, str]]:
        subjects = [name for name, verbs in context.can_verbs.items() if verbs]
        if not subjects:
            return None
        subject = rng.choice(subjects)
        verb = rng.choice(sorted(context.can_verbs[subject]))
        objects = sorted(context.can_objects.get((subject, verb), set()))
        if objects and rng.random() < 0.7:
            obj = rng.choice(objects)
            return f"{np_word(subject)} can {verb} {np_word(obj)}", "can_verb"
        return f"{np_word(subject)} can {verb}", "can_verb"

    def make_cannot() -> Optional[Tuple[str, str]]:
        subjects = [name for name, verbs in context.cannot_verbs.items() if verbs]
        if not subjects:
            return None
        subject = rng.choice(subjects)
        verb = rng.choice(sorted(context.cannot_verbs[subject]))
        return f"{np_word(subject)} can not {verb}", "can_not"

    def make_has() -> Optional[Tuple[str, str]]:
        facts = sorted(context.has_facts)
        if not facts:
            return None
        subject, obj = rng.choice(facts)
        return f"{np_word(subject)} has {np_word(obj)}", "has"

    def make_property() -> Optional[Tuple[str, str]]:
        facts = sorted(context.property_facts)
        if not facts:
            return None
        subject, adj = rng.choice(facts)
        return f"{np_word(subject)} is {adj}", "property"

    makers = [make_is_a, make_not_a, make_can, make_cannot, make_has]
    clauses: List[str] = []
    categories: List[str] = []
    for _ in range(max(1, max_clauses)):
        maker = rng.choice(makers)
        made = maker()
        if made is None:
            continue
        clause, category = made
        if clause in clauses:
            continue
        clauses.append(clause)
        categories.append(category)
        if len(clauses) >= max_clauses:
            break
    if not clauses:
        return None
    target = " and ".join(clauses)
    # The target must be true according to the same checker the app uses.
    ok, summary, _ = evaluate_text(target + ".", "", context)
    if not ok:
        return None
    expected = target.split()[-1]
    prompt = " ".join(target.split()[:-1])
    category = categories[0] if len(categories) == 1 else "random_mixed"
    return target, prompt, expected, category, summary


def build_random_sequences(
    context: SemanticContext,
    count: int = 20,
    seed: Optional[int] = None,
    max_clauses: int = 2,
    attempts: int = 400,
) -> List[Dict[str, Any]]:
    if context is None or context.ontology is None:
        return []
    rng = random.Random(seed if seed is not None else random.SystemRandom().randrange(1 << 30))
    rows: List[Dict[str, Any]] = []
    seen: Set[str] = set()
    for _ in range(max(1, attempts)):
        if len(rows) >= count:
            break
        made = _random_target_sequence(context, rng, max_clauses=max_clauses)
        if made is None:
            continue
        target, prompt, expected, category, summary = made
        if target in seen:
            continue
        seen.add(target)
        rows.append({
            "target": target,
            "prompt": prompt,
            "expected": expected,
            "category": category,
            "target_summary": summary,
            "valid_target": True,
        })
    return rows


def build_prompt_examples(context: Optional[SemanticContext], limit: int = 30) -> List[str]:
    """Build clickable prompts whose concepts all exist in the ontology."""
    if context is None or context.ontology is None:
        return []
    ontology = context.ontology
    nodes = [name for name in ontology.nodes if name]
    if not nodes:
        return []
    rng = random.Random(1234)
    prompts: List[str] = []
    seen: set = set()

    def add_clause(clause: str) -> None:
        words = clause.split()
        if len(words) < 2:
            return
        prompt = " ".join(words[:-1]).strip()
        if not prompt or prompt in seen:
            return
        seen.add(prompt)
        prompts.append(prompt)

    for node in nodes:
        parent = ontology.nodes[node].get("parent")
        if parent:
            add_clause(f"{_quality_np_word(node)} is {_quality_np_word(parent)}")
        # Capability prompts are intentionally omitted: they end before a verb,
        # and verbs are not part of the example repertoire.
        facts = sorted(obj for subj, obj in context.has_facts if subj == node)
        if facts:
            add_clause(f"{_quality_np_word(node)} has {_quality_np_word(facts[0])}")
        ancestors = ontology.ancestors(node)
        if len(ancestors) >= 2:
            add_clause(f"{_quality_np_word(node)} is {_quality_np_word(ancestors[0])} so it is {_quality_np_word(ancestors[1])}")
        children = [
            name for name, info in ontology.nodes.items()
            if info.get("parent") == node
        ]
        if len(children) > 1:
            add_clause(f"not every {node} is {_quality_np_word(children[0])}")

    # Pairwise negatives are guaranteed true when the two concepts are disjoint.
    pairs = []
    for a in nodes:
        for b in nodes:
            if a == b:
                continue
            if not ontology.is_ancestor(a, b) and not ontology.is_ancestor(b, a):
                pairs.append((a, b))
    rng.shuffle(pairs)
    for a, b in pairs[: max(8, limit // 3)]:
        add_clause(f"{_quality_np_word(a)} is not {_quality_np_word(b)}")

    rng.shuffle(prompts)
    return prompts[:limit]


def run_random_sequence_check(
    params: Dict[str, np.ndarray],
    model_config: ModelConfig,
    tokenizer: WordTokenizer,
    context: SemanticContext,
    count: int = 20,
    seed: Optional[int] = None,
    max_clauses: int = 2,
    max_words: int = 4,
    temperature: float = 0.7,
    top_k: int = 5,
) -> Dict[str, Any]:
    rows = build_random_sequences(context, count=count, seed=seed, max_clauses=max_clauses)
    gen_rng = _np.random.default_rng(seed if seed is not None else 0)
    out: List[Dict[str, Any]] = []
    top1_hits = 0
    top5_hits = 0
    generation_hits = 0
    for item in rows:
        prompt = item["prompt"]
        expected = item["expected"]
        alternatives = predict_top_words(
            params, model_config, tokenizer, prompt, k=max(1, top_k)
        )
        for alt in alternatives:
            token = str(alt.get("token") or "")
            alt["valid"] = bool(evaluate_text(prompt, token + ".", context)[0]) if token else False
        top1_valid = bool(alternatives and alternatives[0].get("valid"))
        top5_valid = any(alt.get("valid") for alt in alternatives)
        top1_hits += 1 if top1_valid else 0
        top5_hits += 1 if top5_valid else 0
        continuation, words = generate_for_prompt(
            params,
            model_config,
            tokenizer,
            prompt,
            max_words,
            temperature,
            top_k,
            gen_rng,
        )
        overall, summary, clauses = evaluate_text(prompt, continuation, context)
        generation_hits += 1 if overall else 0
        out.append({
            **item,
            "top1": alternatives[0]["token"] if alternatives else "",
            "top1_valid": top1_valid,
            "top5_valid": top5_valid,
            "alternatives": alternatives,
            "continuation": continuation,
            "words": words,
            "generated_correct": bool(overall),
            "generated_summary": summary,
            "generated_clauses": [
                {
                    "clause": clause,
                    "correct": ok,
                    "status": "true" if ok is True else "false" if ok is False else "unknown",
                    "rule": rule,
                }
                for clause, ok, rule in clauses
            ],
        })
    total = len(out)
    return {
        "count": total,
        "seed": seed,
        "max_clauses": max_clauses,
        "top1_accuracy": top1_hits / total if total else 0.0,
        "top5_accuracy": top5_hits / total if total else 0.0,
        "generation_accuracy": generation_hits / total if total else 0.0,
        "rows": out,
    }


def complete_semantic_prediction(
    params: Dict[str, np.ndarray],
    model_config: ModelConfig,
    tokenizer: WordTokenizer,
    prompt: str,
    seed: int,
    max_words: int = 6,
) -> str:
    """Generate until a dot or conjunction, then return the first clause."""
    rng = _np.random.default_rng(seed)
    continuation, _words = generate_for_prompt(
        params,
        model_config,
        tokenizer,
        prompt,
        max_words=max_words,
        temperature=0.0,
        top_k=0,
        rng=rng,
    )
    full = (prompt + " " + continuation).strip()
    match = re.search(r"\.|\band\b", full)
    if match:
        full = full[: match.start()].strip()
    if not full:
        return (prompt + ".").strip()
    if not full.endswith("."):
        full += "."
    return full


def run_semantic_check(
    params: Dict[str, np.ndarray],
    model_config: ModelConfig,
    tokenizer: WordTokenizer,
    context: SemanticContext,
    seed: int = 1337,
    tests: Optional[Sequence[Tuple[str, str, Optional[str], str]]] = None,
    top_k: int = 5,
) -> Tuple[List[Tuple[str, str, str, bool, str, List[Dict[str, Any]], bool]], float]:
    results: List[Tuple[str, str, str, bool, str, List[Dict[str, Any]], bool]] = []
    selected_tests = list(tests) if tests is not None else list(SEMANTIC_TESTS)
    for i, item in enumerate(selected_tests):
        if len(item) >= 4:
            prompt, test_type, subject, category = item[0], item[1], item[2], item[3]
        else:
            prompt, test_type, subject = item[0], item[1], item[2]
            category = test_type
        if test_type in ("is_a", "not_a", "not_every") and context.ontology is None:
            continue
        if subject and context.ontology is not None and subject not in context.ontology.nodes:
            continue
        alternatives: List[Dict[str, Any]] = []
        if tokenizer.mode == "chars":
            rng = np.random.default_rng(seed + i * 13)
            continuation, _ = generate_for_prompt(
                params,
                model_config,
                tokenizer,
                prompt,
                1,
                0.0,
                0,
                rng,
            )
            prediction = first_content_word(continuation)
            correct, rule = evaluate_semantic(context, test_type, subject, prediction)
        else:
            candidates = predict_top_words(
                params, model_config, tokenizer, prompt, k=max(1, top_k)
            )
            prediction = candidates[0]["token"] if candidates else ""
            correct, rule = evaluate_semantic(context, test_type, subject, prediction)
            # A word such as "not" cannot be judged alone: it negates the
            # remainder of the clause. Extend until a dot/and and check the
            # full ontology statement instead.
            completion_words = {"not", "and", "so", "but", "because"}
            if candidates and not correct and prediction in completion_words:
                extended = complete_semantic_prediction(
                    params, model_config, tokenizer,
                    prompt + " " + prediction, seed + i * 131, max_words=6,
                )
                full_ok, full_summary, _clauses = evaluate_text(extended, "", context)
                correct = bool(full_ok)
                rule = full_summary
                prediction = extended[len(prompt):].strip() if extended.startswith(prompt) else extended
            for candidate_index, candidate in enumerate(candidates):
                candidate_ok, candidate_rule = evaluate_semantic(
                    context, test_type, subject, candidate["token"]
                )
                completion = None
                if not candidate_ok and candidate["token"] in completion_words:
                    extended = complete_semantic_prediction(
                        params, model_config, tokenizer,
                        prompt + " " + candidate["token"],
                        seed + i * 131 + candidate_index + 1,
                        max_words=6,
                    )
                    full_ok, full_summary, _clauses = evaluate_text(extended, "", context)
                    candidate_ok = bool(full_ok)
                    candidate_rule = full_summary
                    completion = extended[len(prompt):].strip() if extended.startswith(prompt) else extended
                alternatives.append(
                    {
                        "token": candidate["token"],
                        "p": candidate["p"],
                        "correct": bool(candidate_ok),
                        "rule": candidate_rule,
                        "completion": completion,
                    }
                )
        any_correct = any(item.get("correct") for item in alternatives) if alternatives else bool(correct)
        results.append(
            (prompt, prediction, rule, bool(correct), category, alternatives, bool(any_correct))
        )
    total = len(results)
    correct_count = sum(1 for item in results if len(item) > 3 and item[3])
    accuracy = correct_count / total if total else 0.0
    return results, accuracy


def print_semantic_table(
    results: Sequence[Tuple[str, str, str, bool]],
    accuracy: float,
    title: str = "semantic check",
) -> None:
    if not results:
        console.print(f"[yellow]{title}: no semantic tests available.[/]")
        return
    correct_count = sum(1 for item in results if len(item) > 3 and item[3])
    top5_count = sum(1 for item in results if len(item) > 6 and item[6])
    table = Table(
        title=(
            f"{title} - top1 {correct_count}/{len(results)} ({accuracy * 100:.1f}%) · "
            f"top5 {top5_count}/{len(results)} ({top5_count / max(1, len(results)) * 100:.1f}%)"
        ),
        box=box.ROUNDED,
        expand=True,
    )
    table.add_column("#", justify="right", style="dim", width=3)
    table.add_column("category", style="magenta", width=13)
    table.add_column("prompt", style="cyan", ratio=2)
    table.add_column("prediction", style="green", ratio=1)
    table.add_column("top 5", style="white", ratio=2)
    table.add_column("rule", style="white", ratio=2)
    table.add_column("result", justify="center", width=9)
    for i, item in enumerate(results, 1):
        prompt, prediction, rule, ok = item[:4]
        category = item[4] if len(item) > 4 else "-"
        alternatives = item[5] if len(item) > 5 else []
        alt_text = " ".join(
            f"{alt.get('token', '?')}{'✓' if alt.get('correct') else '✗'}"
            for alt in alternatives[:5]
        ) or "-"
        table.add_row(
            str(i),
            Text(category),
            Text(prompt),
            Text(prediction or "-"),
            Text(alt_text),
            Text(rule),
            Text("correct", style="green") if ok else Text("wrong", style="red"),
        )
    console.print(table)


# ---------------------------------------------------------------------------
# Prolog mode: executable programs, answers and next-token prediction
# ---------------------------------------------------------------------------


def predict_top_prolog_tokens(
    params: Dict[str, np.ndarray],
    model_config: ModelConfig,
    tokenizer: WordTokenizer,
    prompt: str,
    k: int = 5,
) -> List[Dict[str, Any]]:
    ids = tokenizer.encode(prompt)
    if not ids:
        ids = [tokenizer.unk_id]
    ids = ids[-model_config.block_size :]
    idx = np.asarray([ids], dtype=np.int64)
    logits = forward_logits(params, model_config, idx, train=False)
    logits = np.asarray(logits[0, -1, :], dtype=np.float64)
    for token_id, token in tokenizer.itos.items():
        if token in ("<pad>", "<unk>") or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", token):
            logits[token_id] = -np.inf
    finite = np.isfinite(logits)
    if not finite.any():
        return []
    shifted = logits - np.max(logits[finite])
    exp_scores = np.where(finite, np.exp(shifted), 0.0)
    total = exp_scores.sum()
    if total <= 0:
        return []
    probs = exp_scores / total
    order = np.argsort(np.where(finite, probs, -np.inf))[::-1]
    out: List[Dict[str, Any]] = []
    for token_id in order:
        if not np.isfinite(logits[token_id]):
            break
        out.append({
            "token": tokenizer.itos.get(int(token_id), ""),
            "p": float(probs[token_id]),
        })
        if len(out) >= k:
            break
    return out


def build_prolog_quality_tests(
    context: Optional[prolog_world.PrologContext],
    limit: int = 100,
):
    if context is None:
        return []
    return context.quality_tests(limit)


def build_prolog_prompt_examples(
    context: Optional[prolog_world.PrologContext],
    limit: int = 30,
) -> List[str]:
    if context is None:
        return []
    return context.prompt_examples(limit)


def generate_prolog_examples(
    params: Dict[str, np.ndarray],
    model_config: ModelConfig,
    tokenizer: WordTokenizer,
    context: prolog_world.PrologContext,
    prompts: Sequence[str],
    max_words: int,
    temperature: float,
    top_k: int,
    seed: int,
    branch_k: int = 5,
) -> List[Tuple[str, str, int, bool, str, List[Dict[str, Any]]]]:
    results: List[Tuple[str, str, int, bool, str, List[Dict[str, Any]]]] = []
    for i, prompt in enumerate(prompts):
        rng = np.random.default_rng(seed + i * 17)
        continuation, words = generate_for_prompt(
            params,
            model_config,
            tokenizer,
            prompt,
            max_words,
            temperature,
            top_k,
            rng,
        )
        ok, rule, info = context.evaluate(prompt, continuation)
        branches = predict_top_prolog_tokens(
            params, model_config, tokenizer, prompt, k=max(1, branch_k)
        )
        expected_token = str(info.get("expected_token") or "")
        for alt in branches:
            alt["correct"] = bool(expected_token and alt.get("token") == expected_token)
            alt["completion"] = None
        results.append((prompt, continuation, words, bool(ok), rule, branches))
    return results


def run_prolog_semantic_check(
    params: Dict[str, np.ndarray],
    model_config: ModelConfig,
    tokenizer: WordTokenizer,
    context: prolog_world.PrologContext,
    seed: int = 1337,
    tests: Optional[Sequence[Dict[str, Any]]] = None,
    top_k: int = 5,
) -> Tuple[List[Tuple[str, str, str, bool, str, List[Dict[str, Any]], bool]], float]:
    selected_tests = list(tests) if tests is not None else context.quality_tests(100)
    results: List[Tuple[str, str, str, bool, str, List[Dict[str, Any]], bool]] = []
    for i, test in enumerate(selected_tests):
        prompt = str(test.get("prompt", ""))
        category = str(test.get("category") or test.get("query_kind") or "prolog")
        expected = test.get("expected") or test.get("answer")
        if not expected:
            info = context.answer_prompt(prompt)
            expected = info.get("expected", "")
        expected_token = str(test.get("expected_token") or prolog_world.first_answer_token(str(expected or "")))
        rng = np.random.default_rng(seed + i * 13)
        continuation, _words = generate_for_prompt(
            params,
            model_config,
            tokenizer,
            prompt,
            max_words=24,
            temperature=0.0,
            top_k=0,
            rng=rng,
        )
        ok, rule, info = context.evaluate(prompt, continuation, expected=str(expected or ""))
        candidates = predict_top_prolog_tokens(
            params, model_config, tokenizer, prompt, k=max(1, top_k)
        )
        alternatives: List[Dict[str, Any]] = []
        for candidate in candidates:
            candidate_ok = bool(expected_token and candidate.get("token") == expected_token)
            alternatives.append({
                "token": candidate.get("token", ""),
                "p": candidate.get("p", 0.0),
                "correct": candidate_ok,
                "rule": (
                    f"matches expected first token {expected_token!r}"
                    if candidate_ok
                    else f"expected first token {expected_token!r}"
                ),
                "completion": None,
            })
        prediction = continuation.strip() or (
            candidates[0]["token"] if candidates else ""
        )
        any_ok = bool(ok or any(alt.get("correct") for alt in alternatives))
        results.append(
            (prompt, prediction, rule, bool(ok), category, alternatives, any_ok)
        )
    total = len(results)
    correct_count = sum(1 for item in results if len(item) > 3 and item[3])
    accuracy = correct_count / total if total else 0.0
    return results, accuracy


def run_prolog_random_check(
    params: Dict[str, np.ndarray],
    model_config: ModelConfig,
    tokenizer: WordTokenizer,
    context: prolog_world.PrologContext,
    count: int = 20,
    seed: Optional[int] = None,
    max_depth: int = 8,
    max_words: int = 12,
    temperature: float = 0.7,
    top_k: int = 5,
) -> Dict[str, Any]:
    use_seed = seed if seed is not None else 1337
    tests = context.random_tests(
        count=count, seed=use_seed, max_depth=max_depth, queries_per_program=1
    )
    gen_rng = np.random.default_rng(use_seed)
    rows: List[Dict[str, Any]] = []
    top1_hits = 0
    top5_hits = 0
    generation_hits = 0
    for item in tests:
        prompt = item["prompt"]
        expected = item["expected"]
        expected_token = item.get("expected_token") or prolog_world.first_answer_token(expected)
        alternatives = predict_top_prolog_tokens(
            params, model_config, tokenizer, prompt, k=max(1, top_k)
        )
        for alt in alternatives:
            alt["valid"] = bool(expected_token and alt.get("token") == expected_token)
        top1_valid = bool(alternatives and alternatives[0].get("valid"))
        top5_valid = any(alt.get("valid") for alt in alternatives)
        top1_hits += 1 if top1_valid else 0
        top5_hits += 1 if top5_valid else 0
        continuation, words = generate_for_prompt(
            params,
            model_config,
            tokenizer,
            prompt,
            max_words,
            temperature,
            top_k,
            gen_rng,
        )
        ok, summary, info = context.evaluate(prompt, continuation, expected=expected)
        generation_hits += 1 if ok else 0
        rows.append({
            **item,
            "target": item.get("query", item.get("target", "")),
            "prompt": prompt,
            "expected": expected,
            "category": item.get("category", item.get("query_kind", "prolog")),
            "top1": alternatives[0]["token"] if alternatives else "",
            "top1_valid": top1_valid,
            "top5_valid": top5_valid,
            "alternatives": alternatives,
            "continuation": continuation,
            "words": words,
            "generated_correct": bool(ok),
            "generated_summary": summary,
            "generated_clauses": [
                {
                    "clause": f"?- {item.get('query', '')}.",
                    "correct": bool(ok),
                    "status": "true" if ok else "false",
                    "rule": summary,
                }
            ],
        })
    total = len(rows)
    return {
        "count": total,
        "seed": seed,
        "mode": "prolog",
        "max_depth": max_depth,
        "top1_accuracy": top1_hits / total if total else 0.0,
        "top5_accuracy": top5_hits / total if total else 0.0,
        "generation_accuracy": generation_hits / total if total else 0.0,
        "rows": rows,
    }


def evaluate_prolog_live(
    context: prolog_world.PrologContext,
    prompt: str,
    continuation: str,
) -> Tuple[bool, str, List[Tuple[str, Optional[bool], str]]]:
    info = context.answer_prompt(prompt)
    if not info.get("valid"):
        return False, f"Prolog execution failed: {info.get('error')}", []
    ok, rule, info = context.evaluate(prompt, continuation)
    clause = f"?- {info.get('query_text', '')}."
    return bool(ok), rule, [(clause, bool(ok), rule)]


def ensure_prolog_run_artifacts(
    run_dir: pathlib.Path,
    train_config: TrainConfig,
    prolog_context: Optional[prolog_world.PrologContext],
    semantic_context: Optional[SemanticContext],
    data_path: pathlib.Path,
) -> Optional[Dict[str, Any]]:
    if not getattr(train_config, "prolog", False):
        return None
    bundle: Dict[str, Any] = {
        "mode": "prolog",
        "depth": getattr(train_config, "prolog_depth", 8),
        "programs": getattr(train_config, "prolog_programs", 80),
        "queries": getattr(train_config, "prolog_queries", 3),
        "data": str(data_path),
        "engine": "builtin definite-clause Prolog subset (programs are SWI-Prolog compatible)",
    }
    source_program = None
    source_answers: List[Dict[str, Any]] = []
    consistency: Dict[str, Any] = {}
    dictionary: Dict[str, Any] = {}
    if prolog_context is not None:
        bundle["summary"] = prolog_context.summary_dict()
        dictionary = prolog_context.dictionary
        if prolog_context.programs:
            first = prolog_context.programs[0]
            source_program = first.get("program")
            consistency = first.get("consistency", {})
            source_answers = prolog_world.answer_program_queries(first)
    elif semantic_context is not None and semantic_context.ontology is not None:
        program = prolog_world.program_from_ontology(semantic_context.ontology.nodes)
        source_program = program["program"]
        consistency = program.get("consistency", {})
        dictionary = program.get("dictionary", {})
        source_answers = prolog_world.answer_program_queries(program)
        bundle["summary"] = {
            "mode": "prolog",
            "program_count": 1,
            "example_count": len(source_answers),
            "consistent": bool(consistency.get("ok")),
            "max_depth": program.get("depth", 0),
            "engine": bundle["engine"],
            "dictionary": dictionary,
        }
    prolog_dir = run_dir / "prolog"
    prolog_dir.mkdir(parents=True, exist_ok=True)
    if source_program:
        (prolog_dir / "program.pl").write_text(source_program, encoding="utf-8")
    (prolog_dir / "dictionary.json").write_text(
        json.dumps(dictionary, indent=2), encoding="utf-8"
    )
    (prolog_dir / "answers.json").write_text(
        json.dumps(source_answers, indent=2), encoding="utf-8"
    )
    bundle["dictionary"] = dictionary
    bundle["source_program"] = source_program
    bundle["source_answers"] = source_answers
    bundle["consistency"] = consistency
    bundle["consistent"] = bool(consistency.get("ok", False))
    bundle["program_path"] = str(prolog_dir / "program.pl")
    bundle["dictionary_path"] = str(prolog_dir / "dictionary.json")
    bundle["answers_path"] = str(prolog_dir / "answers.json")
    bundle["sidecar"] = str(prolog_world.prolog_sidecar_for(data_path))
    config_path = run_dir / "config.json"
    if config_path.exists():
        try:
            config = safe_json_load(config_path)
            config["prolog"] = bundle
            config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
        except Exception:
            pass
    return bundle


def render_prolog_cli_bundle(bundle: Dict[str, Any]) -> str:
    program = str(bundle.get("source_program") or "")
    answers = bundle.get("source_answers") or []
    lines = [program.rstrip(), "", "% answers (executed by the built-in Prolog subset):"]
    for item in answers:
        lines.append(f"% ?- {item.get('query')}.")
        lines.append(str(item.get("answer", "error.")))
    return "\n".join(lines).rstrip() + "\n"


# ---------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------


def validate_train_args(args: argparse.Namespace) -> None:
    if args.resume and (args.init_from or args.init_run):
        raise UserError(
            "Use either --resume or --init-from/--init-run, not both.",
            "--resume continues the same run and optimizer state; --init-from/--init-run "
            "starts a new run with fresh optimizer state.",
        )
    if args.init_from and args.init_run:
        raise UserError(
            "Use either --init-from or --init-run, not both.",
            "Pass a checkpoint path with --init-from, or a run id with --init-run.",
        )
    if not VALID_RUN_RE.fullmatch(args.run):
        raise UserError(
            f"Invalid run id: {args.run!r}",
            "Use only letters, digits, dot, dash and underscore. Example: --run 001",
        )
    if args.batch_size < 1:
        raise UserError("--batch-size must be at least 1.")
    if args.grad_accum < 1:
        raise UserError("--grad-accum must be at least 1.")
    if args.steps < 0:
        raise UserError("--steps cannot be negative.")
    if args.epochs < 0:
        raise UserError("--epochs cannot be negative.")
    if args.epochs > 0 and args.steps > 0:
        raise UserError(
            "Use either --epochs or --steps, not both.",
            "Prefer --epochs for a fixed number of passes, or --steps for an exact optimizer-step count.",
        )
    if args.early_stop_patience < 0:
        raise UserError("--early-stop-patience cannot be negative.")
    if args.train_forever and (args.epochs > 0 or args.steps > 0):
        raise UserError(
            "Use --train-forever without --epochs or --steps.",
            "Train-forever runs until early stopping triggers; set --early-stop-patience to control it.",
        )
    if args.tokenizer not in TOKENIZER_MODES:
        raise UserError(
            f"Unknown tokenizer mode: {args.tokenizer!r}",
            "Choose one of: " + ", ".join(TOKENIZER_MODES),
        )
    if args.layers < 1:
        raise UserError("--layers must be at least 1.")
    if args.heads < 1:
        raise UserError("--heads must be at least 1.")
    if args.embd < 1:
        raise UserError("--embd must be at least 1.")
    if args.mlp_mult < 1:
        raise UserError("--mlp-mult must be at least 1.")
    if args.mlp_size < 0:
        raise UserError("--mlp-size cannot be negative (0 = automatic 4 x dims).")
    if args.embd % args.heads != 0:
        raise UserError(
            f"n_embd ({args.embd}) must be divisible by n_head ({args.heads}).",
            "Try --heads 4 --embd 128, or --heads 8 --embd 256.",
        )
    if args.block_size < 2:
        raise UserError("--block-size must be at least 2.")
    if not (0.0 <= args.dropout < 1.0):
        raise UserError("--dropout must be in [0, 1).")
    if args.lr <= 0:
        raise UserError("--lr must be greater than 0.")
    if args.min_lr < 0:
        raise UserError("--min-lr cannot be negative.")
    if args.min_lr > args.lr:
        raise UserError(
            f"--min-lr ({args.min_lr}) cannot be greater than --lr ({args.lr}).",
            "Lower --min-lr or raise --lr.",
        )
    if args.lr_schedule not in ("onecycle", "cosine", "linear", "constant", "step", "plateau"):
        raise UserError(
            f"Unknown --lr-schedule: {args.lr_schedule!r}",
            "Choose onecycle, cosine, linear, constant, step or plateau.",
        )
    if args.lr_step_size < 0:
        raise UserError("--lr-step-size cannot be negative.")
    if not (0.0 < args.lr_gamma < 1.0):
        raise UserError("--lr-gamma must be in (0, 1).")
    if args.plateau_patience < 0:
        raise UserError("--plateau-patience cannot be negative.")
    if not (0.0 < args.plateau_factor < 1.0):
        raise UserError("--plateau-factor must be in (0, 1).")
    if args.warmup < 0:
        raise UserError("--warmup cannot be negative.")
    if args.steps and args.warmup > args.steps:
        raise UserError(
            f"--warmup ({args.warmup}) cannot exceed --steps ({args.steps}).",
            "Lower --warmup or increase --steps.",
        )
    if not (0.0 <= args.beta1 < 1.0) or not (0.0 <= args.beta2 < 1.0):
        raise UserError("--beta1 and --beta2 must be in [0, 1).")
    if args.grad_clip <= 0:
        raise UserError("--grad-clip must be greater than 0.")
    if args.l1_lambda < 0:
        raise UserError("--l1-lambda cannot be negative.")
    if args.l2_lambda < 0:
        raise UserError("--l2-lambda cannot be negative.")
    if args.eval_interval < 1:
        raise UserError("--eval-interval must be at least 1.")
    if args.eval_batches < 1:
        raise UserError("--eval-batches must be at least 1.")
    if args.sample_interval < 0:
        raise UserError("--sample-interval cannot be negative (use 0 to disable).")
    if args.sample_count < 1:
        raise UserError("--sample-count must be at least 1.")
    if args.quality_count < 1:
        raise UserError("--quality-count must be at least 1.")
    if args.sample_max_words < 1:
        raise UserError("--sample-max-words must be at least 1.")
    if args.sample_temperature < 0:
        raise UserError("--sample-temperature cannot be negative.")
    if args.sample_top_k < 0:
        raise UserError("--sample-top-k cannot be negative (use 0 to disable).")
    if args.log_interval < 1:
        raise UserError("--log-interval must be at least 1.")
    if args.save_interval < 1:
        raise UserError("--save-interval must be at least 1.")
    if not (0 <= args.web_port <= 65535):
        raise UserError("--web-port must be between 0 and 65535.")
    if args.device not in ("auto", "cpu", "cuda", "mps"):
        raise UserError(
            f"Unknown device: {args.device!r}",
            "Use --device auto, cpu, cuda or mps.",
        )


def next_run_id(out_dir: pathlib.Path) -> str:
    highest = 0
    if out_dir.exists():
        for child in out_dir.iterdir():
            if not child.is_dir() or not child.name.startswith("run_"):
                continue
            suffix = child.name[4:]
            if suffix.isdigit():
                highest = max(highest, int(suffix))
    return f"{highest + 1:03d}"


def ensure_run_artifacts(
    run_dir: pathlib.Path,
    run_id: str,
    data_path: pathlib.Path,
    model_config: ModelConfig,
    train_config: TrainConfig,
    tokenizer: WordTokenizer,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    config_path = run_dir / "config.json"
    if not config_path.exists():
        payload = {
            "run": run_id,
            "data": str(data_path),
            "backend": "autograd+numpy",
            "model": asdict(model_config),
            "train": asdict(train_config),
            "tokenizer": tokenizer.to_dict(),
            "created": now(),
        }
        if extra:
            payload.update(extra)
        config_path.write_text(
            json.dumps(payload, indent=2),
            encoding="utf-8",
        )
    tokenizer_path = run_dir / "tokenizer.json"
    if not tokenizer_path.exists():
        tokenizer_path.write_text(
            json.dumps(tokenizer.to_dict(), indent=2),
            encoding="utf-8",
        )


def _web_badge(ok: bool) -> str:
    return '<span class="badge ok">correct</span>' if ok else '<span class="badge bad">wrong</span>'


def _web_prompt_cell(prompt: Any) -> str:
    text = str(prompt or "")
    if "\n?-" in text:
        query = text[text.rfind("?-") + 2 :].strip()
        return (
            f'<span title="{html_escape(text)}"><code>?- {html_escape(query)}</code>'
            '<br><small class="muted">full Prolog program on hover</small></span>'
        )
    return f'<code>{html_escape(text)}</code>'


def _web_svg_chart(
    series: Sequence[Tuple[str, str, Sequence[Tuple[int, float]]]],
    title: str = "",
    ylabel: str = "",
    width: int = 900,
    height: int = 300,
    compact: bool = False,
    y_min: Optional[float] = None,
    y_max: Optional[float] = None,
    milestones: Optional[Sequence[Dict[str, Any]]] = None,
) -> str:
    prepared = []
    all_points = []
    for name, color, points in series:
        pts = list(points)
        if len(pts) > 500:
            stride = len(pts) // 500 + 1
            pts = pts[::stride]
            if pts and pts[-1] != list(points)[-1]:
                pts.append(list(points)[-1])
        prepared.append((name, color, pts))
        all_points.extend(pts)
    if not all_points:
        return '<div class="muted">waiting for data ...</div>'
    xs = [p[0] for p in all_points]
    ys = [p[1] for p in all_points]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    if xmax == xmin:
        xmax = xmin + 1
    if y_min is not None:
        ymin = y_min
    if y_max is not None:
        ymax = y_max
    if ymax == ymin:
        ymin -= 1.0
        ymax += 1.0
    elif y_min is None or y_max is None:
        pad = (ymax - ymin) * 0.06
        if y_min is None:
            ymin -= pad
        if y_max is None:
            ymax += pad
    if compact and y_min is None and y_max is None and ymax > ymin:
        # round the mini plot to readable axis values instead of 7.688 / 5.113
        span = ymax - ymin
        step = 10 ** math.floor(math.log10(span)) / 2
        ymin = math.floor(ymin / step) * step
        ymax = math.ceil(ymax / step) * step
    if compact:
        left, right, top, bottom = 42, 10, 26, 24
    else:
        left, right, top, bottom = 74, 22, 42, 48
    plot_w = width - left - right
    plot_h = height - top - bottom

    def sx(x: float) -> float:
        return left + (x - xmin) / (xmax - xmin) * plot_w

    def sy(y: float) -> float:
        return top + plot_h - (y - ymin) / (ymax - ymin) * plot_h

    parts = [f'<svg viewBox="0 0 {width} {height}" class="chart" role="img">']
    parts.append('<defs>')
    for index, (_name, color, _pts) in enumerate(prepared):
        parts.append(
            f'<linearGradient id="chart-fill-{index}" x1="0" y1="0" x2="0" y2="1">'
            f'<stop offset="0%" stop-color="{color}" stop-opacity="0.20"/>'
            f'<stop offset="100%" stop-color="{color}" stop-opacity="0"/>'
            '</linearGradient>'
        )
    parts.append('</defs>')
    parts.append(f'<rect x="0" y="0" width="{width}" height="{height}" rx="14" fill="#0b1220"/>')
    parts.append(
        f'<rect x="{left}" y="{top}" width="{plot_w}" height="{plot_h}" rx="8" '
        'fill="rgba(2,6,23,.38)" stroke="rgba(148,163,184,.08)"/>'
    )
    grid_n = 2 if compact else 6
    for i in range(grid_n + 1):
        y = top + plot_h * i / grid_n
        val = ymax - (ymax - ymin) * i / grid_n
        parts.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_w}" y2="{y:.1f}" '
            'stroke="#1e293b" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{left - 8}" y="{y + 4:.1f}" text-anchor="end" '
            f'font-size="{10 if compact else 11}" fill="#94a3b8">{val:.4g}</text>'
        )
    parts.append(
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_h}" '
        'stroke="#475569" stroke-width="1"/>'
    )
    parts.append(
        f'<line x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" y2="{top + plot_h}" '
        'stroke="#475569" stroke-width="1"/>'
    )
    x_n = 2 if compact else 6
    for i in range(x_n + 1):
        x = left + plot_w * i / x_n
        val = xmin + (xmax - xmin) * i / x_n
        parts.append(
            f'<text x="{x:.1f}" y="{top + plot_h + (15 if compact else 20)}" '
            f'text-anchor="middle" font-size="{10 if compact else 11}" fill="#94a3b8">'
            f'{val:.0f}</text>'
        )
    milestone_points = []
    if milestones:
        seen_steps = set()
        for item in milestones:
            try:
                step_value = float(item.get("step"))
            except (TypeError, ValueError):
                continue
            if step_value in seen_steps or step_value < xmin or step_value > xmax:
                continue
            seen_steps.add(step_value)
            mx = sx(step_value)
            label = str(item.get("label") or item.get("name") or "milestone")
            parts.append(
                f'<line x1="{mx:.1f}" y1="{top}" x2="{mx:.1f}" y2="{top + plot_h}" '
                'stroke="#fbbf24" stroke-opacity="0.20" stroke-width="1" stroke-dasharray="3 4"/>'
            )
            milestone_points.append((mx, label, step_value))
    base_y = sy(0) if ymin < 0 < ymax else top + plot_h
    for index, (name, color, pts) in enumerate(prepared):
        if not pts:
            continue
        coords = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in pts)
        area = " ".join(
            [f"{sx(pts[0][0]):.1f},{base_y:.1f}"]
            + [f"{sx(x):.1f},{sy(y):.1f}" for x, y in pts]
            + [f"{sx(pts[-1][0]):.1f},{base_y:.1f}"]
        )
        parts.append(f'<polygon fill="url(#chart-fill-{index})" points="{area}"/>')
        parts.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="{2.2 if compact else 2.6}" '
            f'stroke-linejoin="round" stroke-linecap="round" points="{coords}"/>'
        )
        last_x, last_y = pts[-1]
        parts.append(
            f'<circle cx="{sx(last_x):.1f}" cy="{sy(last_y):.1f}" r="{3.2 if compact else 3.8}" '
            f'fill="#0b1220" stroke="{color}" stroke-width="2"/>'
        )
        if not compact:
            for x, y in pts:
                parts.append(
                    f'<circle class="chart-hit" cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="5.5" '
                    f'fill="transparent" pointer-events="all" style="cursor:crosshair">'
                    f'<title>{html_escape(name)} · step {x:.0f} · {y:.5g}</title></circle>'
                )
    marker_size = 3.0 if compact else 4.0
    for marker_index, (mx, label, step_value) in enumerate(milestone_points):
        my = top + 7
        parts.append(
            f'<path class="milestone-marker" data-step="{step_value:.0f}" '
            f'd="M{mx:.1f} {my - marker_size:.1f} L{mx + marker_size:.1f} {my:.1f} '
            f'L{mx:.1f} {my + marker_size:.1f} L{mx - marker_size:.1f} {my:.1f} Z" '
            'fill="#fbbf24" stroke="#0b1220" stroke-width="1">'
            f'<title>{html_escape(label)} · step {step_value:.0f}</title></path>'
        )
        if not compact:
            label_x = min(max(mx + 5, left + 2), left + plot_w - 92)
            label_y = top + 15 + (marker_index % 3) * 10
            parts.append(
                f'<text class="milestone-label" x="{label_x:.1f}" y="{label_y:.1f}" '
                f'font-size="8.5" fill="#fbbf24" pointer-events="none">'
                f'{html_escape(label[:26])}</text>'
            )
    lx = left
    legend_y = 12 if compact else 22
    for name, color, _ in prepared:
        parts.append(
            f'<line x1="{lx}" y1="{legend_y}" x2="{lx + 16}" y2="{legend_y}" '
            f'stroke="{color}" stroke-width="3"/>'
        )
        parts.append(
            f'<text x="{lx + 22}" y="{legend_y + 4}" font-size="{10 if compact else 12}" '
            f'fill="#e2e8f0">{html_escape(name)}</text>'
        )
        lx += 92 if compact else 120
    if not compact:
        parts.append(
            f'<text x="{left}" y="14" font-size="13" fill="#cbd5e1">{html_escape(title)}</text>'
        )
        parts.append(
            f'<text x="{left + plot_w / 2:.1f}" y="{height - 12}" text-anchor="middle" '
            'font-size="10" fill="#64748b">step</text>'
        )
        parts.append(
            f'<text x="16" y="{top + plot_h / 2}" font-size="11" fill="#94a3b8" '
            f'transform="rotate(-90 16 {top + plot_h / 2})" text-anchor="middle">'
            f'{html_escape(ylabel)}</text>'
        )
    parts.append("</svg>")
    inner = "".join(parts)
    if compact:
        return inner
    return (
        '<div class="chart-interactive">'
        '<button type="button" class="chart-reset" title="reset zoom">reset zoom</button>'
        + inner
        + '</div>'
    )


# ---------------------------------------------------------------------------
# latent atlas: internals of the world model
# ---------------------------------------------------------------------------

_ATLAS_MASS = {"water", "air", "fire", "meat"}
_ATLAS_UNIQUE = {"sun", "moon", "earth"}


def _atlas_np_word(word: str) -> str:
    if word in _ATLAS_MASS or word in _ATLAS_UNIQUE:
        return word
    return ("an " if word[:1] in "aeiou" else "a ") + word


def _atlas_clean(value, digits: int = 4):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return round(number, digits)


def _atlas_json(value, digits: int = 4):
    if isinstance(value, (list, tuple)):
        return [_atlas_json(item, digits) for item in value]
    array = _np.asarray(value)
    if array.ndim == 0:
        return _atlas_clean(array.item(), digits)
    return [_atlas_json(item, digits) for item in array]


def _atlas_list(array, digits: int = 4):
    return _atlas_json(array, digits)


def _atlas_nested(array, digits: int = 4):
    return _atlas_json(array, digits)


def _atlas_layer_labels(config: ModelConfig) -> List[str]:
    return ["embedding"] + [f"block {index + 1}" for index in range(config.n_layer)]


def _softmax_rows(logits):
    logits = _np.asarray(logits, dtype=_np.float64)
    shifted = logits - _np.max(logits, axis=-1, keepdims=True)
    exp = _np.exp(shifted)
    return exp / _np.sum(exp, axis=-1, keepdims=True)


def _unembed(params: Dict[str, np.ndarray], config: ModelConfig, hidden):
    if config.tie_weights:
        return hidden @ params["token_embedding"].T
    return hidden @ params["lm_head"]


def _forward_capture(
    params: Dict[str, np.ndarray],
    config: ModelConfig,
    idx: np.ndarray,
    intervention: Optional[Dict[str, Any]] = None,
    ablate: Optional[Dict[str, Any]] = None,
):
    """Run one forward pass and return the residual stream + internals.

    intervention = {"layer": int, "alpha": float, "direction": np.ndarray}
    is applied to the last token position after the given layer boundary.
    Layer 0 is the embedding stream; layer i+1 is the stream after block i.
    """
    B, T = idx.shape
    x = _np.asarray(
        params["token_embedding"][idx] + params["position_embedding"][:T],
        dtype=_np.float64,
    )

    def intervene(stream, layer_index):
        if intervention is None:
            return stream
        if int(intervention.get("layer", -1)) != layer_index:
            return stream
        direction = _np.asarray(intervention.get("direction", 0.0), dtype=_np.float64)
        out = stream.copy()
        if intervention.get("mode") == "project_out":
            norm = float(_np.linalg.norm(direction))
            if norm > 1e-12:
                unit = direction / norm
                projection = (out[:, -1, :] @ unit)[:, None] * unit
                out[:, -1, :] = out[:, -1, :] - projection
        else:
            alpha = float(intervention.get("alpha", 0.0))
            out[:, -1, :] = out[:, -1, :] + alpha * direction
        return out

    x = intervene(x, 0)
    if ablate is not None and ablate.get("head") is None and int(ablate.get("layer", -1)) == 0:
        x = x.copy()
        x[:, -1, :] = 0.0
    states = [x.copy()]
    layers: List[Dict[str, Any]] = []
    H = config.n_head
    C = config.n_embd
    D = C // H
    for i in range(config.n_layer):
        prefix = f"blocks.{i}"
        ln1 = layer_norm(x, params[f"{prefix}.ln1.g"], params[f"{prefix}.ln1.b"])
        qkv = ln1 @ params[f"{prefix}.attn.wqkv"]
        if config.bias:
            qkv = qkv + params[f"{prefix}.attn.bqkv"]
        q = qkv[..., :C].reshape(B, T, H, D).transpose(0, 2, 1, 3)
        k = qkv[..., C : 2 * C].reshape(B, T, H, D).transpose(0, 2, 1, 3)
        v = qkv[..., 2 * C :].reshape(B, T, H, D).transpose(0, 2, 1, 3)
        scores = (q @ k.transpose(0, 1, 3, 2)) * (1.0 / math.sqrt(D))
        mask = _np.tril(_np.ones((T, T), dtype=bool))
        scores = _np.where(mask, scores, -1e9)
        scores = scores - _np.max(scores, axis=-1, keepdims=True)
        exp_scores = _np.exp(scores)
        att = exp_scores / _np.sum(exp_scores, axis=-1, keepdims=True)
        y = att @ v
        if (
            ablate is not None
            and ablate.get("head") is not None
            and int(ablate.get("layer", -1)) == i
        ):
            y = y.copy()
            y[:, int(ablate["head"]), -1, :] = 0.0
        y = y.transpose(0, 2, 1, 3).reshape(B, T, C)
        y = y @ params[f"{prefix}.attn.wproj"]
        if config.bias:
            y = y + params[f"{prefix}.attn.bproj"]
        x = x + y
        after_attention = x.copy()
        ln2 = layer_norm(x, params[f"{prefix}.ln2.g"], params[f"{prefix}.ln2.b"])
        pre = ln2 @ params[f"{prefix}.mlp.w1"]
        if config.bias:
            pre = pre + params[f"{prefix}.mlp.b1"]
        act = gelu(pre)
        mlp_out = act @ params[f"{prefix}.mlp.w2"]
        if config.bias:
            mlp_out = mlp_out + params[f"{prefix}.mlp.b2"]
        x = x + mlp_out
        if ablate is not None and ablate.get("head") is None and int(ablate.get("layer", -1)) == i + 1:
            x = x.copy()
            x[:, -1, :] = 0.0
        x = intervene(x, i + 1)
        states.append(x.copy())
        layers.append(
            {
                "ln1": _np.asarray(ln1),
                "attention": _np.asarray(att),
                "attention_output": _np.asarray(y),
                "after_attention": _np.asarray(after_attention),
                "ln2": _np.asarray(ln2),
                "mlp_pre": _np.asarray(pre),
                "mlp_activation": _np.asarray(act),
                "mlp_output": _np.asarray(mlp_out),
            }
        )
    final_norm = _np.asarray(layer_norm(x, params["lnf.g"], params["lnf.b"]))
    logits = _np.asarray(_unembed(params, config, final_norm))
    return {
        "states": states,
        "layers": layers,
        "final_norm": final_norm,
        "logits": logits,
    }


def _pca_fit(matrix, k: int = 3):
    data = _np.asarray(matrix, dtype=_np.float64)
    if data.size == 0:
        return data.reshape(0, 0), _np.zeros(0), _np.zeros(0)
    if data.ndim == 1:
        data = data[:, None]
    mean = data.mean(axis=0)
    centered = data - mean
    try:
        _, singular, vt = _np.linalg.svd(centered, full_matrices=False)
    except _np.linalg.LinAlgError:
        return _np.zeros((data.shape[0], 0)), _np.zeros(0), mean
    keep = min(k, vt.shape[0])
    coords = centered @ vt[:keep].T
    variance = singular**2
    total = variance.sum()
    explained = variance[:keep] / total if total > 0 else _np.zeros(keep)
    return coords, explained, mean


def _parent_map(context: Optional[SemanticContext]) -> Dict[str, str]:
    if context is None or context.ontology is None:
        return {}
    return {
        name: info["parent"]
        for name, info in context.ontology.nodes.items()
        if info.get("parent")
    }


def _node_depth(name: str, parents: Dict[str, str]) -> int:
    depth = 0
    seen = set()
    current = name
    while current in parents and current not in seen:
        seen.add(current)
        current = parents[current]
        depth += 1
    return depth


def _atlas_nodes(context: Optional[SemanticContext]):
    parents = _parent_map(context)
    if context is None or context.ontology is None or not context.ontology.nodes:
        return [], parents
    children = {}
    for child, parent in parents.items():
        children.setdefault(parent, []).append(child)
    nodes = []
    for name in context.ontology.nodes:
        parent = parents.get(name)
        depth = _node_depth(name, parents)
        siblings = [other for other in children.get(parent, []) if other != name]
        nodes.append(
            {
                "id": name,
                "label": name,
                "parent": parent,
                "depth": depth,
                "siblings": siblings[:8],
            }
        )
    nodes.sort(key=lambda item: (item["depth"], item["label"]))
    return nodes, parents


def _encode_prompt(tokenizer: WordTokenizer, prompt: str) -> List[int]:
    text = prompt
    if tokenizer.mode != "word" and text and not text.endswith(" "):
        text += " "
    ids = tokenizer.encode(text)
    return ids


def _atlas_prompts(context: Optional[SemanticContext], tokenizer: WordTokenizer, config: ModelConfig):
    candidates: List[str] = []
    parents = _parent_map(context)
    if parents:
        edges = sorted(
            parents.items(), key=lambda item: (_node_depth(item[0], parents), item[0])
        )
        wanted = {"cat", "dog", "horse", "cow", "human", "mammal", "bird", "fish", "animal"}
        ordered = [edge for edge in edges if edge[0] in wanted] + [
            edge for edge in edges if edge[0] not in wanted
        ]
        used = set()
        for child, parent in ordered:
            if len(candidates) >= 5:
                break
            if child in used:
                continue
            used.add(child)
            candidates.append(f"{_atlas_np_word(child)} is {_atlas_np_word(parent)}")
        # one negative example
        for child, parent in ordered:
            siblings = [s for s in parents if parents.get(s) == parent and s != child]
            if siblings:
                candidates.append(
                    f"{_atlas_np_word(child)} is not {_atlas_np_word(siblings[0])}"
                )
                break
        # one transitive chain
        for child, parent in ordered:
            grand = parents.get(parent)
            if grand:
                candidates.append(
                    f"{_atlas_np_word(child)} is {_atlas_np_word(parent)} so it is "
                    f"{_atlas_np_word(grand)}"
                )
                break
    if not candidates:
        candidates = [
            "a cat is an animal",
            "a dog is a mammal",
            "a cat is not a dog",
            "a mammal is an animal so it is a thing",
            "a horse is big",
        ]
    prompts = []
    seen = set()
    for text in candidates:
        if text in seen:
            continue
        seen.add(text)
        ids = _encode_prompt(tokenizer, text)
        if not ids or len(ids) > config.block_size:
            continue
        labels = [tokenizer.itos.get(int(token), "<unk>") for token in ids]
        prompts.append(
            {
                "text": text,
                "ids": [int(token) for token in ids],
                "labels": labels,
            }
        )
        if len(prompts) >= 7:
            break
    return prompts


def _concept_matrices(
    params: Dict[str, np.ndarray],
    config: ModelConfig,
    tokenizer: WordTokenizer,
    nodes: List[Dict[str, Any]],
):
    layer_count = config.n_layer + 1
    vectors = [[] for _ in range(layer_count)]
    mlp_vectors = [[] for _ in range(config.n_layer)]
    present = []
    kept_nodes = []
    for node in nodes:
        name = node["id"]
        node_word = _atlas_np_word(name)
        templates = [
            node_word,
            f"{node_word} is",
            f"{node_word} can",
            f"every {name} is",
        ]
        per_layer = [[] for _ in range(layer_count)]
        per_mlp = [[] for _ in range(config.n_layer)]
        for text in templates:
            ids = tokenizer.encode(text)
            if not ids or len(ids) > config.block_size:
                continue
            labels = [tokenizer.itos.get(int(token), "<unk>") for token in ids]
            positions = [index for index, label in enumerate(labels) if label == name]
            if not positions:
                continue
            capture = _forward_capture(params, config, np.asarray([ids], dtype=np.int64))
            position = positions[-1]
            for layer_index, state in enumerate(capture["states"]):
                per_layer[layer_index].append(state[0, position, :])
            for block_index, layer in enumerate(capture["layers"]):
                per_mlp[block_index].append(layer["mlp_activation"][0, position, :])
        if not any(per_layer):
            continue
        kept_nodes.append(node)
        for layer_index in range(layer_count):
            if per_layer[layer_index]:
                vectors[layer_index].append(_np.mean(per_layer[layer_index], axis=0))
            else:
                vectors[layer_index].append(_np.zeros(config.n_embd))
        for block_index in range(config.n_layer):
            if per_mlp[block_index]:
                mlp_vectors[block_index].append(_np.mean(per_mlp[block_index], axis=0))
            else:
                mlp_vectors[block_index].append(_np.zeros(mlp_hidden_size(config)))
    return kept_nodes, vectors, mlp_vectors


def _cosine_matrix(matrix):
    data = _np.asarray(matrix, dtype=_np.float64)
    if data.size == 0:
        return _np.zeros((0, 0))
    norms = _np.linalg.norm(data, axis=1, keepdims=True)
    norms[norms < 1e-12] = 1.0
    unit = data / norms
    return unit @ unit.T


def _pearson(a, b):
    a = _np.asarray(a, dtype=_np.float64).ravel()
    b = _np.asarray(b, dtype=_np.float64).ravel()
    if a.size < 2 or b.size < 2:
        return 0.0
    a = a - a.mean()
    b = b - b.mean()
    denom = _np.linalg.norm(a) * _np.linalg.norm(b)
    if denom < 1e-12:
        return 0.0
    return float(a @ b / denom)


def _rankdata(values):
    values = _np.asarray(values, dtype=_np.float64)
    order = _np.argsort(_np.argsort(values))
    return order.astype(_np.float64)


def _spearman(a, b):
    return _pearson(_rankdata(a), _rankdata(b))


def _ancestor_matrix(nodes: List[Dict[str, Any]], parents: Dict[str, str]):
    ids = [node["id"] for node in nodes]
    index = {name: i for i, name in enumerate(ids)}
    matrix = _np.zeros((len(ids), len(ids)))
    for i, name in enumerate(ids):
        current = parents.get(name)
        seen = set()
        while current is not None and current not in seen:
            if current in index:
                matrix[i, index[current]] = 1.0
            seen.add(current)
            current = parents.get(current)
    return matrix


def _cv_diag_r2(x, y, folds: int = 5):
    x = _np.asarray(x, dtype=_np.float64)
    y = _np.asarray(y, dtype=_np.float64)
    n = x.shape[0]
    if n < folds * 2 or x.shape[0] != y.shape[0]:
        return None
    rng = _np.random.default_rng(7)
    order = rng.permutation(n)
    ss_res = 0.0
    ss_tot = 0.0
    mean_y = y.mean(axis=0)
    for chunk in _np.array_split(order, folds):
        mask = _np.ones(n, dtype=bool)
        mask[chunk] = False
        xtr, ytr = x[mask], y[mask]
        xte, yte = x[chunk], y[chunk]
        mx = xtr.mean(axis=0)
        my = ytr.mean(axis=0)
        var = ((xtr - mx) ** 2).sum(axis=0)
        var[var < 1e-12] = 1.0
        slope = ((xtr - mx) * (ytr - my)).sum(axis=0) / var
        intercept = my - slope * mx
        pred = xte * slope + intercept
        ss_res += float(((yte - pred) ** 2).sum())
        ss_tot += float(((yte - mean_y) ** 2).sum())
    if ss_tot < 1e-12:
        return None
    return 1.0 - ss_res / ss_tot


def _loo_centroid_accuracy(x, labels):
    x = _np.asarray(x, dtype=_np.float64)
    classes = sorted(set(labels))
    if x.shape[0] < 3 or len(classes) < 2:
        return None, None
    correct = 0
    for i in range(x.shape[0]):
        centroids = {}
        for klass in classes:
            members = [j for j in range(x.shape[0]) if j != i and labels[j] == klass]
            if members:
                centroids[klass] = x[members].mean(axis=0)
        if not centroids:
            continue
        distances = {
            klass: float(_np.linalg.norm(x[i] - centroid))
            for klass, centroid in centroids.items()
        }
        guess = min(distances, key=distances.get)
        correct += int(guess == labels[i])
    counts = {klass: labels.count(klass) for klass in classes}
    baseline = max(counts.values()) / len(labels)
    return correct / len(labels), baseline


def _cka_matrix(representation_matrices):
    matrices = [_np.asarray(matrix, dtype=_np.float64) for matrix in representation_matrices]
    count = len(matrices)
    out = _np.zeros((count, count))
    centered = []
    for matrix in matrices:
        centered.append(matrix - matrix.mean(axis=0, keepdims=True))
    for i in range(count):
        for j in range(count):
            x, y = centered[i], centered[j]
            kx = x @ x.T
            ky = y @ y.T
            denom = math.sqrt(float((kx * kx).sum()) * float((ky * ky).sum()))
            out[i, j] = float((kx * ky).sum()) / denom if denom > 1e-12 else 0.0
    return out


def _logit_lens(
    params: Dict[str, np.ndarray],
    config: ModelConfig,
    tokenizer: WordTokenizer,
    states,
    top_k: int = 3,
):
    result = []
    for layer_index, state in enumerate(states):
        normed = layer_norm(state, params["lnf.g"], params["lnf.b"])
        logits = _np.asarray(_unembed(params, config, normed))
        probs = _softmax_rows(logits[0])
        rows = []
        for position in range(probs.shape[0]):
            order = _np.argsort(probs[position])[::-1][:top_k]
            rows.append(
                [
                    {
                        "token": tokenizer.itos.get(int(index), "<unk>"),
                        "p": _atlas_clean(probs[position, index], 4),
                    }
                    for index in order
                ]
            )
        result.append(rows)
    return result


def _atlas_steering(
    params: Dict[str, np.ndarray],
    config: ModelConfig,
    tokenizer: WordTokenizer,
    nodes: List[Dict[str, Any]],
    concept_vectors,
    parents: Dict[str, str],
):
    if not nodes or not concept_vectors:
        return None
    ids = [node["id"] for node in nodes]
    index = {name: i for i, name in enumerate(ids)}
    edges = [(child, parent) for child, parent in parents.items() if child in index and parent in index]
    if not edges:
        return None
    subject = "cat" if "cat" in index else edges[0][0]
    target = parents.get(subject)
    if not target:
        return None
    prompt = f"{_atlas_np_word(subject)} is a"
    ids_prompt = _encode_prompt(tokenizer, prompt)
    if not ids_prompt or len(ids_prompt) > config.block_size:
        return None
    target_id = tokenizer.stoi.get(target)
    if target_id is None:
        return None
    alphas = [-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0]
    layer_count = config.n_layer + 1
    curves = []
    for layer_index in range(layer_count):
        child_vectors = _np.asarray([concept_vectors[layer_index][index[c]] for c, _ in edges])
        parent_vectors = _np.asarray([concept_vectors[layer_index][index[p]] for _, p in edges])
        direction = (parent_vectors - child_vectors).mean(axis=0)
        norm = _np.linalg.norm(direction)
        if norm > 1e-12:
            direction = direction / norm
        else:
            direction = _np.zeros(config.n_embd)
        probs = []
        for alpha in alphas:
            capture = _forward_capture(
                params,
                config,
                np.asarray([ids_prompt], dtype=np.int64),
                intervention={"layer": layer_index, "alpha": alpha, "direction": direction},
            )
            final_probs = _softmax_rows(capture["logits"][0, -1])
            probs.append(_atlas_clean(final_probs[target_id], 4))
        curves.append(probs)
    return {
        "prompt": prompt,
        "subject": subject,
        "target": target,
        "alphas": alphas,
        "curves": curves,
        "total_effect": _atlas_clean(
            max(curves[-1]) - min(curves[-1]), 4
        ) if curves else None,
    }


def _atlas_chain(
    params: Dict[str, np.ndarray],
    config: ModelConfig,
    tokenizer: WordTokenizer,
    parents: Dict[str, str],
):
    if not parents:
        return []
    subject = "cat" if "cat" in parents else next(iter(parents))
    pairs = []
    seen = set()
    while subject in parents and subject not in seen and len(pairs) < 6:
        seen.add(subject)
        parent = parents[subject]
        pairs.append((subject, parent))
        subject = parent
    chain = []
    for child, parent in pairs:
        article = "an" if parent[:1] in "aeiou" else "a"
        prompt = f"{_atlas_np_word(child)} is {article}"
        ids = _encode_prompt(tokenizer, prompt)
        target_id = tokenizer.stoi.get(parent)
        if not ids or target_id is None or len(ids) > config.block_size:
            continue
        capture = _forward_capture(params, config, np.asarray([ids], dtype=np.int64))
        probs = []
        for state in capture["states"]:
            normed = layer_norm(state, params["lnf.g"], params["lnf.b"])
            logits = _np.asarray(_unembed(params, config, normed))
            row = _softmax_rows(logits[0, -1])
            probs.append(_atlas_clean(row[target_id], 4))
        chain.append(
            {
                "child": child,
                "parent": parent,
                "prompt": prompt,
                "probs": probs,
            }
        )
    return chain


def _concept_decode(params: Dict[str, np.ndarray], config: ModelConfig, tokenizer: WordTokenizer, vector, top_k: int = 5):
    normed = layer_norm(
        _np.asarray(vector, dtype=_np.float64).reshape(1, 1, -1),
        params["lnf.g"],
        params["lnf.b"],
    )
    logits = _np.asarray(_unembed(params, config, normed))[0, 0]
    probs = _softmax_rows(logits)
    order = _np.argsort(probs)[::-1]
    out = []
    for index in order:
        token = tokenizer.itos.get(int(index), "<unk>")
        if not tokenizer.is_word_token(token):
            continue
        out.append({"token": token, "p": _atlas_clean(probs[index], 4)})
        if len(out) >= top_k:
            break
    return out


def _atlas_identity(
    params: Dict[str, np.ndarray],
    config: ModelConfig,
    tokenizer: WordTokenizer,
    nodes: List[Dict[str, Any]],
    concept_vectors,
    parents: Dict[str, str],
):
    if not nodes or not concept_vectors:
        return None
    ids = [node["id"] for node in nodes]
    index = {name: i for i, name in enumerate(ids)}
    layer_count = config.n_layer + 1
    token_ids = {name: tokenizer.stoi.get(name) for name in ids}
    decode = []
    nearest = []
    self_rate = []
    parent_rate = []
    alignment = []
    min_pair = []
    closest_pair = []
    for layer_index in range(layer_count):
        vectors = _np.asarray(concept_vectors[layer_index], dtype=_np.float64)
        layer_decode = []
        layer_nearest = []
        self_hits = 0
        parent_hits = 0
        align_values = []
        for i, name in enumerate(ids):
            top = _concept_decode(params, config, tokenizer, vectors[i], 5)
            layer_decode.append(top)
            if top and top[0]["token"] == name:
                self_hits += 1
            if top and parents.get(name) and top[0]["token"] == parents[name]:
                parent_hits += 1
            token_id = token_ids.get(name)
            if token_id is not None:
                token_vector = _np.asarray(params["token_embedding"][token_id], dtype=_np.float64)
                denom = _np.linalg.norm(vectors[i]) * _np.linalg.norm(token_vector)
                align_values.append(float(vectors[i] @ token_vector / denom) if denom > 1e-12 else 0.0)
            sims = []
            for j, other in enumerate(ids):
                if i == j:
                    continue
                denom = _np.linalg.norm(vectors[i]) * _np.linalg.norm(vectors[j])
                cosine = float(vectors[i] @ vectors[j] / denom) if denom > 1e-12 else 0.0
                sims.append((cosine, other))
            if sims:
                sims.sort(reverse=True)
                layer_nearest.append({"id": sims[0][1], "cosine": _atlas_clean(sims[0][0], 4)})
            else:
                layer_nearest.append({"id": None, "cosine": None})
        # closest distinct pair in this stream
        best = (None, None, -2.0)
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                denom = _np.linalg.norm(vectors[i]) * _np.linalg.norm(vectors[j])
                cosine = float(vectors[i] @ vectors[j] / denom) if denom > 1e-12 else 0.0
                if cosine > best[2]:
                    best = (ids[i], ids[j], cosine)
        decode.append(layer_decode)
        nearest.append(layer_nearest)
        self_rate.append(_atlas_clean(self_hits / max(1, len(ids)), 4))
        parent_rate.append(_atlas_clean(parent_hits / max(1, len(ids)), 4))
        alignment.append(_atlas_clean(float(_np.mean(align_values)) if align_values else 0.0, 4))
        min_pair.append(_atlas_clean(best[2], 4))
        closest_pair.append({"a": best[0], "b": best[1], "cosine": _atlas_clean(best[2], 4)})
    return {
        "decode": decode,
        "nearest": nearest,
        "self_rate": self_rate,
        "parent_rate": parent_rate,
        "token_alignment": alignment,
        "min_pair_cosine": min_pair,
        "closest_pair": closest_pair,
    }


def _graph_distance_matrix(nodes: List[Dict[str, Any]], parents: Dict[str, str]):
    ids = [node["id"] for node in nodes]
    index = {name: i for i, name in enumerate(ids)}
    adjacency = {name: set() for name in ids}
    for child, parent in parents.items():
        if child in index and parent in index:
            adjacency[child].add(parent)
            adjacency[parent].add(child)
    distances = _np.full((len(ids), len(ids)), -1, dtype=int)
    for i, start in enumerate(ids):
        queue = [start]
        seen = {start: 0}
        head = 0
        while head < len(queue):
            current = queue[head]
            head += 1
            for neighbor in adjacency[current]:
                if neighbor not in seen:
                    seen[neighbor] = seen[current] + 1
                    queue.append(neighbor)
        for name, depth in seen.items():
            distances[i, index[name]] = depth
    return distances


def _effective_rank(matrix) -> float:
    data = _np.asarray(matrix, dtype=_np.float64)
    if data.size == 0:
        return 0.0
    data = data - data.mean(axis=0, keepdims=True)
    try:
        singular = _np.linalg.svd(data, compute_uv=False)
    except _np.linalg.LinAlgError:
        return 0.0
    energy = singular**2
    total = energy.sum()
    if total <= 1e-12:
        return 0.0
    probs = energy / total
    entropy = -_np.sum(probs * _np.log(probs + 1e-12))
    return float(_np.exp(entropy))


def _atlas_world_model(
    nodes: List[Dict[str, Any]],
    parents: Dict[str, str],
    concept_vectors,
):
    if not nodes or not concept_vectors:
        return None
    ids = [node["id"] for node in nodes]
    graph_distance = _graph_distance_matrix(nodes, parents)
    layer_count = len(concept_vectors)
    effective_rank = []
    anisotropy = []
    precision_related = []
    precision_edge = []
    margins = []
    nn_edges = []
    max_k = 8
    for layer_index in range(layer_count):
        vectors = _np.asarray(concept_vectors[layer_index], dtype=_np.float64)
        norms = _np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms < 1e-12] = 1.0
        unit = vectors / norms
        cosine = unit @ unit.T
        effective_rank.append(_atlas_clean(_effective_rank(vectors), 4))
        offdiag = cosine[~_np.eye(len(ids), dtype=bool)]
        anisotropy.append(_atlas_clean(float(offdiag.mean()) if offdiag.size else 0.0, 4))
        rel_curve = []
        edge_curve = []
        layer_edges = []
        for i in range(len(ids)):
            order = _np.argsort(cosine[i])[::-1]
            ranked = [int(j) for j in order if j != i]
            for k in range(1, max_k + 1):
                top = ranked[:k]
                related = sum(1 for j in top if 1 <= graph_distance[i, j] <= 2)
                exact = sum(1 for j in top if graph_distance[i, j] == 1)
                rel_curve.append((k, related / max(1, k)))
                edge_curve.append((k, exact / max(1, k)))
            for j in ranked[:3]:
                layer_edges.append(
                    {
                        "source": ids[i],
                        "target": ids[j],
                        "cosine": _atlas_clean(cosine[i, j], 4),
                        "distance": int(graph_distance[i, j]),
                    }
                )
        # average precision curves over nodes
        rel_avg = []
        edge_avg = []
        for k in range(1, max_k + 1):
            rel_avg.append(
                _atlas_clean(
                    _np.mean([value for kk, value in rel_curve if kk == k]), 4
                )
            )
            edge_avg.append(
                _atlas_clean(
                    _np.mean([value for kk, value in edge_curve if kk == k]), 4
                )
            )
        precision_related.append(rel_avg)
        precision_edge.append(edge_avg)
        bins = {1: [], 2: [], 3: []}
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                distance = int(graph_distance[i, j])
                if distance == 1:
                    bins[1].append(float(cosine[i, j]))
                elif distance == 2:
                    bins[2].append(float(cosine[i, j]))
                elif distance >= 3:
                    bins[3].append(float(cosine[i, j]))
        margins.append(
            {
                "edge": _atlas_clean(_np.mean(bins[1]) if bins[1] else None, 4),
                "sibling": _atlas_clean(_np.mean(bins[2]) if bins[2] else None, 4),
                "unrelated": _atlas_clean(_np.mean(bins[3]) if bins[3] else None, 4),
            }
        )
        nn_edges.append(layer_edges)
    return {
        "graph_distance": graph_distance.tolist(),
        "effective_rank": effective_rank,
        "anisotropy": anisotropy,
        "precision_related": precision_related,
        "precision_edge": precision_edge,
        "margins": margins,
        "nn_edges": nn_edges,
    }


def _atlas_causal(
    params: Dict[str, np.ndarray],
    config: ModelConfig,
    tokenizer: WordTokenizer,
    parents: Dict[str, str],
):
    if not parents:
        return None
    subject = "cat" if "cat" in parents else next(iter(parents))
    target = parents[subject]
    article = "an" if target[:1] in "aeiou" else "a"
    prompt = f"{_atlas_np_word(subject)} is {article}"
    ids = _encode_prompt(tokenizer, prompt)
    target_id = tokenizer.stoi.get(target)
    if not ids or target_id is None or len(ids) > config.block_size:
        return None
    idx = np.asarray([ids], dtype=np.int64)
    base = _forward_capture(params, config, idx)
    base_probs = _softmax_rows(base["logits"][0, -1])
    base_p = float(base_probs[target_id])
    layer_effects = []
    labels = _atlas_layer_labels(config)
    for layer_index in range(config.n_layer + 1):
        capture = _forward_capture(
            params, config, idx, ablate={"layer": layer_index, "head": None}
        )
        probs = _softmax_rows(capture["logits"][0, -1])
        probability = float(probs[target_id])
        layer_effects.append(
            {
                "layer": labels[layer_index],
                "p": _atlas_clean(probability, 4),
                "delta": _atlas_clean(base_p - probability, 4),
            }
        )
    head_effects = []
    for block in range(config.n_layer):
        row = []
        for head in range(config.n_head):
            capture = _forward_capture(
                params, config, idx, ablate={"layer": block, "head": head}
            )
            probs = _softmax_rows(capture["logits"][0, -1])
            probability = float(probs[target_id])
            row.append(_atlas_clean(base_p - probability, 4))
        head_effects.append(row)
    return {
        "prompt": prompt,
        "subject": subject,
        "target": target,
        "p_base": _atlas_clean(base_p, 4),
        "layers": labels,
        "layer_effects": layer_effects,
        "head_effects": head_effects,
    }


def _twonn_dimension(matrix) -> Optional[float]:
    data = _np.asarray(matrix, dtype=_np.float64)
    n = data.shape[0]
    if n < 4:
        return None
    diff = data[:, None, :] - data[None, :, :]
    distances = _np.sqrt((diff * diff).sum(axis=-1))
    _np.fill_diagonal(distances, _np.inf)
    distances.sort(axis=1)
    r1 = distances[:, 0]
    r2 = distances[:, 1]
    mask = (r1 > 1e-12) & (r2 > 1e-12)
    if mask.sum() < 3:
        return None
    mu = r2[mask] / r1[mask]
    return _atlas_clean(float(mask.sum() / _np.sum(_np.log(mu))), 4)


def _procrustes_similarity(x, y) -> float:
    x = _np.asarray(x, dtype=_np.float64)
    y = _np.asarray(y, dtype=_np.float64)
    if x.size == 0 or y.size == 0 or x.shape[0] != y.shape[0]:
        return 0.0
    xc = x - x.mean(axis=0, keepdims=True)
    yc = y - y.mean(axis=0, keepdims=True)
    nx = float(_np.linalg.norm(xc))
    ny = float(_np.linalg.norm(yc))
    if nx < 1e-12 or ny < 1e-12:
        return 0.0
    try:
        _, singular, _ = _np.linalg.svd(xc.T @ yc, full_matrices=False)
    except _np.linalg.LinAlgError:
        return 0.0
    return _atlas_clean(float(singular.sum() / (nx * ny)), 4)


def _graph_spectral_embedding(nodes: List[Dict[str, Any]], parents: Dict[str, str], k: int = 3):
    ids = [node["id"] for node in nodes]
    index = {name: i for i, name in enumerate(ids)}
    n = len(ids)
    adjacency = _np.zeros((n, n), dtype=_np.float64)
    for child, parent in parents.items():
        if child in index and parent in index:
            i, j = index[child], index[parent]
            adjacency[i, j] = 1.0
            adjacency[j, i] = 1.0
    degree = _np.diag(adjacency.sum(axis=1))
    laplacian = degree - adjacency
    try:
        values, vectors = _np.linalg.eigh(laplacian)
    except _np.linalg.LinAlgError:
        return _np.zeros((n, 0))
    order = _np.argsort(values)
    vectors = vectors[:, order]
    keep = max(1, min(k, n - 2))
    embedding = vectors[:, 1 : 1 + keep]
    return embedding


def _atlas_deep(nodes: List[Dict[str, Any]], parents: Dict[str, str], concept_vectors):
    if not nodes or not concept_vectors:
        return None
    final = _np.asarray(concept_vectors[-1], dtype=_np.float64)
    graph_embedding = _graph_spectral_embedding(nodes, parents, k=3)
    intrinsic = []
    proc_final = []
    proc_graph = []
    for layer_vectors in concept_vectors:
        vectors = _np.asarray(layer_vectors, dtype=_np.float64)
        intrinsic.append(_twonn_dimension(vectors))
        proc_final.append(_procrustes_similarity(vectors, final))
        proc_graph.append(_procrustes_similarity(vectors, graph_embedding))
    return {
        "intrinsic_dimension": intrinsic,
        "procrustes_to_final": proc_final,
        "graph_procrustes": proc_graph,
        "spectral_dim": int(graph_embedding.shape[1]) if graph_embedding.size else 0,
    }


def _atlas_relation_matrix(
    params: Dict[str, np.ndarray],
    config: ModelConfig,
    tokenizer: WordTokenizer,
    nodes: List[Dict[str, Any]],
    parents: Dict[str, str],
):
    if not nodes or not parents:
        return None
    available = {node["id"] for node in nodes}
    preferred = ["cat", "dog", "horse", "cow", "bird", "fish", "mammal", "animal", "human", "plant"]
    subjects = [name for name in preferred if name in parents][:8]
    for name in nodes:
        if len(subjects) >= 8:
            break
        if name["id"] in parents and name["id"] not in subjects:
            subjects.append(name["id"])
    targets = []
    for subject in subjects:
        parent = parents[subject]
        if parent not in targets:
            targets.append(parent)
    for extra in ("mammal", "animal", "thing", "bird", "fish", "plant"):
        if len(targets) >= 8:
            break
        if extra in available and extra not in targets:
            targets.append(extra)
    targets = targets[:8]
    target_ids = [tokenizer.stoi.get(target) for target in targets]
    matrix = []
    for subject in subjects:
        article = "an" if subject[:1] in "aeiou" else "a"
        prompts = [
            f"{_atlas_np_word(subject)} is a",
            f"{_atlas_np_word(subject)} is an",
        ]
        best = [0.0] * len(targets)
        for prompt in prompts:
            ids = _encode_prompt(tokenizer, prompt)
            if not ids or len(ids) > config.block_size:
                continue
            capture = _forward_capture(params, config, np.asarray([ids], dtype=np.int64))
            probs = _softmax_rows(capture["logits"][0, -1])
            for index, target_id in enumerate(target_ids):
                if target_id is not None:
                    best[index] = max(best[index], float(probs[target_id]))
        matrix.append([_atlas_clean(value, 4) for value in best])
    return {
        "subjects": subjects,
        "targets": targets,
        "probabilities": matrix,
    }


def _atlas_dla(
    params: Dict[str, np.ndarray],
    config: ModelConfig,
    tokenizer: WordTokenizer,
    nodes: List[Dict[str, Any]],
    parents: Dict[str, str],
):
    if not nodes or not parents:
        return None
    ids = [node["id"] for node in nodes]
    subject = "cat" if "cat" in parents else next(iter(parents))
    target = parents[subject]
    target_index = tokenizer.stoi.get(target)
    if target_index is None:
        return None
    candidates = [name for name in ids if name != subject and name != target]
    same_parent = [name for name in candidates if parents.get(name) == parents.get(target)]
    competitor = same_parent[0] if same_parent else (candidates[0] if candidates else None)
    if competitor is None:
        return None
    competitor_index = tokenizer.stoi.get(competitor)
    if competitor_index is None:
        return None
    article = "an" if target[:1] in "aeiou" else "a"
    prompt = f"{_atlas_np_word(subject)} is {article}"
    prompt_ids = _encode_prompt(tokenizer, prompt)
    if not prompt_ids or len(prompt_ids) > config.block_size:
        return None
    capture = _forward_capture(params, config, np.asarray([prompt_ids], dtype=np.int64))
    unembedding = params["token_embedding"] if config.tie_weights else params["lm_head"]
    direction = _np.asarray(unembedding[target_index] - unembedding[competitor_index], dtype=_np.float64)
    norm = float(_np.linalg.norm(direction)) or 1.0
    embedding_write = _np.asarray(capture["states"][0][0, -1], dtype=_np.float64)
    components = []
    for block, layer in enumerate(capture["layers"]):
        attn = _np.asarray(layer["attention_output"][0, -1], dtype=_np.float64)
        mlp = _np.asarray(layer["mlp_output"][0, -1], dtype=_np.float64)
        components.append(
            {
                "layer": f"block {block + 1}",
                "attention": _atlas_clean(float(attn @ direction / norm), 4),
                "mlp": _atlas_clean(float(mlp @ direction / norm), 4),
            }
        )
    logits = capture["logits"][0, -1]
    return {
        "prompt": prompt,
        "subject": subject,
        "target": target,
        "competitor": competitor,
        "embedding": _atlas_clean(float(embedding_write @ direction / norm), 4),
        "components": components,
        "total": _atlas_clean(
            float(embedding_write @ direction / norm)
            + sum(item["attention"] + item["mlp"] for item in components),
            4,
        ),
        "actual_logit_difference": _atlas_clean(float(logits[target_index] - logits[competitor_index]), 4),
    }


def _atlas_tuned_lens(
    params: Dict[str, np.ndarray],
    config: ModelConfig,
    tokenizer: WordTokenizer,
    prompt_data: List[Dict[str, Any]],
    parents: Dict[str, str],
):
    if not prompt_data or not parents:
        return None
    c = config.n_embd
    layer_count = config.n_layer + 1
    x_layers = []
    for layer_index in range(layer_count):
        rows = []
        for prompt in prompt_data:
            states = prompt.get("states") or []
            if layer_index < len(states):
                rows.append(_np.asarray(states[layer_index], dtype=_np.float64))
        if not rows:
            x_layers.append(_np.zeros((0, c)))
        else:
            x_layers.append(_np.vstack(rows))
    final_states = _np.vstack([
        _np.asarray(prompt["states"][-1], dtype=_np.float64)
        for prompt in prompt_data
    ])
    if final_states.shape[0] < 4:
        return None
    translators = []
    agreement = []
    for layer_index in range(layer_count):
        x = x_layers[layer_index]
        if x.shape[0] != final_states.shape[0] or x.size == 0:
            translators.append(None)
            agreement.append(None)
            continue
        xa = _np.hstack([x, _np.ones((x.shape[0], 1))])
        reg = 1e-2
        gram = xa.T @ xa + reg * _np.eye(xa.shape[1])
        try:
            weights = _np.linalg.solve(gram, xa.T @ final_states)
        except _np.linalg.LinAlgError:
            translators.append(None)
            agreement.append(None)
            continue
        translators.append(weights)
        tuned = xa @ weights
        tuned_norm = layer_norm(tuned, params["lnf.g"], params["lnf.b"])
        final_norm = layer_norm(final_states, params["lnf.g"], params["lnf.b"])
        tuned_logits = _np.asarray(_unembed(params, config, tuned_norm))
        final_logits = _np.asarray(_unembed(params, config, final_norm))
        tuned_top = _np.argmax(tuned_logits, axis=1)
        final_top = _np.argmax(final_logits, axis=1)
        agreement.append(_atlas_clean(float((tuned_top == final_top).mean()), 4))
    chain = []
    subject = "cat" if "cat" in parents else next(iter(parents))
    pairs = []
    seen = set()
    while subject in parents and subject not in seen and len(pairs) < 6:
        seen.add(subject)
        parent = parents[subject]
        pairs.append((subject, parent))
        subject = parent
    for child, parent in pairs:
        article = "an" if parent[:1] in "aeiou" else "a"
        prompt = f"{_atlas_np_word(child)} is {article}"
        ids = _encode_prompt(tokenizer, prompt)
        target_id = tokenizer.stoi.get(parent)
        if not ids or target_id is None or len(ids) > config.block_size:
            continue
        capture = _forward_capture(params, config, np.asarray([ids], dtype=np.int64))
        logit_probs = []
        tuned_probs = []
        for layer_index, state in enumerate(capture["states"]):
            state = _np.asarray(state[0, -1], dtype=_np.float64)
            normed = layer_norm(state.reshape(1, -1), params["lnf.g"], params["lnf.b"])
            logits = _np.asarray(_unembed(params, config, normed))
            probs = _softmax_rows(logits[0])
            logit_probs.append(_atlas_clean(float(probs[target_id]), 4))
            weights = translators[layer_index]
            if weights is not None:
                xa = _np.concatenate([state, [1.0]]).reshape(1, -1)
                tuned_state = xa @ weights
                tuned_normed = layer_norm(tuned_state, params["lnf.g"], params["lnf.b"])
                tuned_logits = _np.asarray(_unembed(params, config, tuned_normed))
                tuned_probs.append(_atlas_clean(float(_softmax_rows(tuned_logits[0])[target_id]), 4))
            else:
                tuned_probs.append(None)
        chain.append(
            {
                "child": child,
                "parent": parent,
                "prompt": prompt,
                "logit": logit_probs,
                "tuned": tuned_probs,
            }
        )
    return {
        "agreement": agreement,
        "chain": chain,
    }


def _is_ancestor_name(a: str, b: str, parents: Dict[str, str]) -> bool:
    current = parents.get(b)
    seen = set()
    while current is not None and current not in seen:
        if current == a:
            return True
        seen.add(current)
        current = parents.get(current)
    return False


def _atlas_behavior(
    params: Dict[str, np.ndarray],
    config: ModelConfig,
    tokenizer: WordTokenizer,
    nodes: List[Dict[str, Any]],
    parents: Dict[str, str],
):
    if not nodes or not parents:
        return None
    available = {node["id"] for node in nodes}
    allowed_ids = [
        (tokenizer.stoi.get(name), name)
        for name in available
        if tokenizer.stoi.get(name) is not None
    ]
    if len(allowed_ids) < 2:
        return None
    edges = []
    for child, parent in sorted(parents.items()):
        if child not in available:
            continue
        article = "an" if parent[:1] in "aeiou" else "a"
        prompt = f"{_atlas_np_word(child)} is {article}"
        ids = _encode_prompt(tokenizer, prompt)
        if not ids or len(ids) > config.block_size:
            continue
        capture = _forward_capture(params, config, np.asarray([ids], dtype=np.int64))
        probs = _softmax_rows(capture["logits"][0, -1])
        best_id, predicted = max(allowed_ids, key=lambda item: float(probs[item[0]]))
        probability = float(probs[best_id])
        correct = predicted == parent
        semantic = correct or _is_ancestor_name(predicted, child, parents)
        edges.append(
            {
                "child": child,
                "true_parent": parent,
                "predicted": predicted,
                "probability": _atlas_clean(probability, 4),
                "correct": bool(correct),
                "ancestor": bool(semantic),
            }
        )
    if not edges:
        return None
    labels = sorted({edge["true_parent"] for edge in edges} | {edge["predicted"] for edge in edges})
    index = {label: i for i, label in enumerate(labels)}
    confusion = [[0 for _ in labels] for _ in labels]
    for edge in edges:
        confusion[index[edge["true_parent"]]][index[edge["predicted"]]] += 1
    accuracy = sum(1 for edge in edges if edge["correct"]) / len(edges)
    semantic_accuracy = sum(1 for edge in edges if edge["ancestor"]) / len(edges)
    return {
        "edges": edges,
        "accuracy": _atlas_clean(accuracy, 4),
        "semantic_accuracy": _atlas_clean(semantic_accuracy, 4),
        "confusion": confusion,
        "labels": labels,
        "graph_edges": [
            {"source": edge["child"], "target": edge["predicted"], "correct": edge["correct"]}
            for edge in edges
        ],
    }


def _atlas_surgery(
    params: Dict[str, np.ndarray],
    config: ModelConfig,
    tokenizer: WordTokenizer,
    nodes: List[Dict[str, Any]],
    parents: Dict[str, str],
    concept_vectors,
):
    if not nodes or not parents or not concept_vectors:
        return None
    index = {node["id"]: i for i, node in enumerate(nodes)}
    preferred = ["cat", "mammal", "animal", "thing", "dog", "bird", "fish", "plant", "horse", "cow"]
    concepts = [name for name in preferred if name in index][:10]
    if len(concepts) < 2:
        return None
    subject = "cat" if "cat" in parents else next(iter(parents))
    target = parents[subject]
    target_id = tokenizer.stoi.get(target)
    if target_id is None:
        return None
    article = "an" if target[:1] in "aeiou" else "a"
    prompt = f"{_atlas_np_word(subject)} is {article}"
    ids = _encode_prompt(tokenizer, prompt)
    if not ids or len(ids) > config.block_size:
        return None
    idx = np.asarray([ids], dtype=np.int64)
    base = _forward_capture(params, config, idx)
    base_p = float(_softmax_rows(base["logits"][0, -1])[target_id])
    layer_count = config.n_layer + 1
    effects = []
    for concept in concepts:
        row = []
        for layer_index in range(layer_count):
            direction = _np.asarray(concept_vectors[layer_index][index[concept]], dtype=_np.float64)
            capture = _forward_capture(
                params,
                config,
                idx,
                intervention={"layer": layer_index, "mode": "project_out", "direction": direction},
            )
            probability = float(_softmax_rows(capture["logits"][0, -1])[target_id])
            row.append(_atlas_clean(base_p - probability, 4))
        effects.append(row)
    return {
        "prompt": prompt,
        "subject": subject,
        "target": target,
        "p_base": _atlas_clean(base_p, 4),
        "concepts": concepts,
        "layers": _atlas_layer_labels(config),
        "effects": effects,
    }


def _single_linkage(distances):
    n = distances.shape[0]
    active = {i: {"members": [i]} for i in range(n)}
    pair_distance = {}
    for i in range(n):
        for j in range(i + 1, n):
            pair_distance[(i, j)] = float(distances[i, j])
    merges = []
    next_id = n
    while len(active) > 1:
        best_pair = None
        best_value = float("inf")
        for (a, b), value in pair_distance.items():
            if a in active and b in active and value < best_value:
                best_value = value
                best_pair = (a, b)
        if best_pair is None:
            break
        a, b = best_pair
        new_id = next_id
        next_id += 1
        merges.append(
            {
                "left": int(a),
                "right": int(b),
                "distance": _atlas_clean(best_value, 4),
                "size": len(active[a]["members"]) + len(active[b]["members"]),
            }
        )
        for k in list(active.keys()):
            if k in (a, b):
                continue
            key_a = (min(a, k), max(a, k))
            key_b = (min(b, k), max(b, k))
            value = min(pair_distance.get(key_a, float("inf")), pair_distance.get(key_b, float("inf")))
            pair_distance[(min(new_id, k), max(new_id, k))] = value
        active[new_id] = {"members": active[a]["members"] + active[b]["members"]}
        del active[a]
        del active[b]
        for key in list(pair_distance.keys()):
            if key[0] in (a, b) or key[1] in (a, b):
                del pair_distance[key]
    children = {n + i: (merge["left"], merge["right"]) for i, merge in enumerate(merges)}
    order: List[int] = []

    def walk(node):
        if node < n:
            order.append(node)
            return
        left, right = children[node]
        walk(left)
        walk(right)

    if merges:
        walk(n + len(merges) - 1)
    else:
        order = list(range(n))
    return merges, order


def _atlas_dendrogram(nodes: List[Dict[str, Any]], concept_vectors):
    if not nodes or not concept_vectors:
        return None
    labels = [node["id"] for node in nodes]
    merges = []
    orders = []
    for layer_vectors in concept_vectors:
        vectors = _np.asarray(layer_vectors, dtype=_np.float64)
        norms = _np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms < 1e-12] = 1.0
        unit = vectors / norms
        cosine = unit @ unit.T
        distances = _np.clip(1.0 - cosine, 0.0, 2.0)
        layer_merges, order = _single_linkage(distances)
        merges.append(layer_merges)
        orders.append(order)
    return {"labels": labels, "merges": merges, "order": orders}


def _build_atlas(
    params: Dict[str, np.ndarray],
    config: ModelConfig,
    tokenizer: WordTokenizer,
    context: Optional[SemanticContext],
    step: int,
    run_id: str,
    data_label: str,
):
    nodes, parents = _atlas_nodes(context)
    prompts = _atlas_prompts(context, tokenizer, config)
    layer_labels = _atlas_layer_labels(config)
    layer_count = config.n_layer + 1

    prompt_data = []
    all_vectors = []
    vector_slots = []
    layer_representations = [[] for _ in range(layer_count)]
    capture_cache = []
    for prompt in prompts:
        ids = prompt["ids"]
        capture = _forward_capture(params, config, np.asarray([ids], dtype=np.int64))
        capture_cache.append(capture)
        states = capture["states"]
        attention = [layer["attention"][0] for layer in capture["layers"]]
        mlp = [layer["mlp_activation"][0] for layer in capture["layers"]]
        lens = _logit_lens(params, config, tokenizer, states)
        prompt_entry = {
            "text": prompt["text"],
            "labels": prompt["labels"],
            "ids": prompt["ids"],
            "attention": _atlas_nested(attention, 4),
            "attn_out": _atlas_nested(
                [layer["attention_output"][0] for layer in capture["layers"]], 4
            ),
            "mlp_out": _atlas_nested(
                [layer["mlp_output"][0] for layer in capture["layers"]], 4
            ),
            "mlp": _atlas_nested(mlp, 4),
            "logit_lens": [
                [
                    [
                        {"token": item["token"], "p": item["p"]}
                        for item in position
                    ]
                    for position in layer_rows
                ]
                for layer_rows in lens
            ],
            "states": _atlas_nested([state[0] for state in states], 4),
        }
        prompt_data.append(prompt_entry)
        for layer_index, state in enumerate(states):
            for position in range(state.shape[1]):
                all_vectors.append(state[0, position, :])
                vector_slots.append(("token", len(prompt_data) - 1, layer_index, position))
            layer_representations[layer_index].append(state[0])

    concept_nodes, concept_vectors, concept_mlp_vectors = (
        _concept_matrices(params, config, tokenizer, nodes) if nodes else ([], [], [])
    )
    concept_present = []
    for layer_index in range(layer_count):
        if concept_vectors and concept_vectors[layer_index]:
            for node_index in range(len(concept_nodes)):
                vec = concept_vectors[layer_index][node_index]
                all_vectors.append(vec)
                vector_slots.append(("concept", node_index, layer_index, 0))
        concept_present.append(
            len(concept_vectors[layer_index]) if concept_vectors else 0
        )

    combined = _np.asarray(all_vectors, dtype=_np.float64) if all_vectors else _np.zeros((0, config.n_embd))
    coords, explained, _ = _pca_fit(combined, 3)
    coord_index = {}
    for index, slot in enumerate(vector_slots):
        coord_index[slot] = coords[index] if coords.size else _np.zeros(3)

    for prompt_index, prompt_entry in enumerate(prompt_data):
        trajectory = []
        for layer_index in range(layer_count):
            row = []
            for position in range(len(prompt_entry["labels"])):
                row.append(
                    [
                        _atlas_clean(value, 4)
                        for value in coord_index[("token", prompt_index, layer_index, position)]
                    ]
                )
            trajectory.append(row)
        prompt_entry["pca"] = trajectory

    concept_pca = []
    for layer_index in range(layer_count):
        row = []
        for node_index in range(len(concept_nodes)):
            row.append(
                [
                    _atlas_clean(value, 4)
                    for value in coord_index[("concept", node_index, layer_index, 0)]
                ]
            )
        concept_pca.append(row)

    # ---- linearity metrics -------------------------------------------------
    metrics = []
    if concept_nodes:
        ids = [node["id"] for node in concept_nodes]
        index = {name: i for i, name in enumerate(ids)}
        edge_pairs = [
            (index[child], index[parent])
            for child, parent in parents.items()
            if child in index and parent in index
        ]
        ancestor = _ancestor_matrix(concept_nodes, parents)
        upper = _np.triu_indices(len(concept_nodes), k=1)
        for layer_index in range(layer_count):
            vectors = _np.asarray(concept_vectors[layer_index])
            if len(edge_pairs) < 2:
                metrics.append(
                    {
                        "layer": layer_labels[layer_index],
                        "relation_concentration": None,
                        "cv_r2": None,
                        "parent_accuracy": None,
                        "parent_baseline": None,
                        "structure_correlation": None,
                    }
                )
                continue
            child = _np.asarray([vectors[child_index] for child_index, _ in edge_pairs])
            parent = _np.asarray([vectors[parent_index] for _, parent_index in edge_pairs])
            deltas = parent - child
            norms = _np.linalg.norm(deltas, axis=1, keepdims=True)
            norms[norms < 1e-12] = 1.0
            unit = deltas / norms
            concentration = float(_np.linalg.norm(unit.mean(axis=0)))
            labels = [parents[ids[child_index]] for child_index, _ in edge_pairs]
            accuracy, baseline = _loo_centroid_accuracy(child, labels)
            cosine = _cosine_matrix(vectors)
            correlation = _spearman(cosine[upper], ancestor[upper])
            metrics.append(
                {
                    "layer": layer_labels[layer_index],
                    "relation_concentration": _atlas_clean(concentration, 4),
                    "cv_r2": _atlas_clean(_cv_diag_r2(child, parent), 4),
                    "parent_accuracy": _atlas_clean(accuracy, 4),
                    "parent_baseline": _atlas_clean(baseline, 4),
                    "structure_correlation": _atlas_clean(correlation, 4),
                }
            )

    cka = _cka_matrix([_np.vstack(rows) for rows in layer_representations]) if prompts else _np.zeros((0, 0))
    steering = (
        _atlas_steering(params, config, tokenizer, concept_nodes, concept_vectors, parents)
        if concept_nodes
        else None
    )
    chain = _atlas_chain(params, config, tokenizer, parents) if parents else []
    identity = _atlas_identity(
        params, config, tokenizer, concept_nodes, concept_vectors, parents
    ) if concept_nodes else None
    world_model = (
        _atlas_world_model(concept_nodes, parents, concept_vectors)
        if concept_nodes
        else None
    )
    causal = _atlas_causal(params, config, tokenizer, parents) if parents else None
    deep = _atlas_deep(concept_nodes, parents, concept_vectors) if concept_nodes else None
    relation_matrix = (
        _atlas_relation_matrix(params, config, tokenizer, concept_nodes, parents)
        if concept_nodes
        else None
    )
    dla = _atlas_dla(params, config, tokenizer, concept_nodes, parents) if concept_nodes else None
    tuned_lens = (
        _atlas_tuned_lens(params, config, tokenizer, prompt_data, parents)
        if prompt_data
        else None
    )
    behavior = (
        _atlas_behavior(params, config, tokenizer, concept_nodes, parents)
        if concept_nodes
        else None
    )
    surgery = (
        _atlas_surgery(
            params, config, tokenizer, concept_nodes, parents, concept_vectors
        )
        if concept_nodes
        else None
    )
    dendrogram = (
        _atlas_dendrogram(concept_nodes, concept_vectors) if concept_nodes else None
    )
    token_vectors = []
    for node in concept_nodes:
        token_id = tokenizer.stoi.get(node["id"])
        if token_id is None:
            token_vectors.append(None)
        else:
            token_vectors.append(_atlas_json(params["token_embedding"][token_id], 4))

    return {
        "meta": {
            "step": int(step),
            "run": run_id,
            "data": data_label,
            "tokenizer": tokenizer.mode,
            "vocab_size": int(config.vocab_size),
            "block_size": int(config.block_size),
            "n_layer": int(config.n_layer),
            "n_head": int(config.n_head),
            "n_embd": int(config.n_embd),
            "mlp_hidden": int(mlp_hidden_size(config)),
            "layers": layer_labels,
            "created": now(),
        },
        "pca_explained": [_atlas_clean(value, 4) for value in explained],
        "prompts": prompt_data,
        "nodes": concept_nodes,
        "concept_pca": concept_pca,
        "concept_vectors": [_atlas_nested(layer, 4) for layer in concept_vectors],
        "concept_mlp_vectors": [_atlas_nested(layer, 4) for layer in concept_mlp_vectors],
        "concept_present": concept_present,
        "edges": [
            {"source": node["id"], "target": node["parent"]}
            for node in concept_nodes
            if node["parent"] in {item["id"] for item in concept_nodes}
        ],
        "metrics": metrics,
        "cka": _atlas_list(cka, 4),
        "steering": steering,
        "chain": chain,
        "identity": identity,
        "token_vectors": token_vectors,
        "world_model": world_model,
        "causal": causal,
        "deep": deep,
        "relation_matrix": relation_matrix,
        "dla": dla,
        "tuned_lens": tuned_lens,
        "behavior": behavior,
        "surgery": surgery,
        "dendrogram": dendrogram,
        "citations": [
            {"label": "Linear representation hypothesis", "url": "https://arxiv.org/abs/2311.03658"},
            {"label": "Language models represent space and time", "url": "https://arxiv.org/abs/2310.02207"},
            {"label": "The geometry of truth", "url": "https://arxiv.org/abs/2310.06824"},
            {"label": "CKA similarity", "url": "https://arxiv.org/abs/1905.00414"},
            {"label": "Locating and editing factual associations (ROME)", "url": "https://arxiv.org/abs/2202.05262"},
            {"label": "World Models (Ha & Schmidhuber)", "url": "https://arxiv.org/abs/1803.10122"},
            {"label": "A comprehensive survey of world models", "url": "https://arxiv.org/abs/2411.14499"},
            {"label": "DreamerV3 world model", "url": "https://arxiv.org/abs/2301.04104"},
            {"label": "Attention rollout", "url": "https://arxiv.org/abs/2005.00928"},
            {"label": "Tuned lens", "url": "https://arxiv.org/abs/2303.08112"},
            {"label": "Activation patching best practices", "url": "https://arxiv.org/abs/2309.16042"},
            {"label": "Path patching / IOI circuit", "url": "https://arxiv.org/abs/2211.00593"},
            {"label": "Model stitching", "url": "https://arxiv.org/abs/2106.07682"},
            {"label": "TwoNN intrinsic dimension", "url": "https://www.nature.com/articles/s41598-017-11873-y"},
            {"label": "LEACE concept erasure", "url": "https://arxiv.org/abs/2306.03819"},
        ],
    }


def _safe_slug(text: str, limit: int = 64) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", str(text).lower()).strip("_")
    return (slug or "milestone")[:limit]


def _milestone_root(run_dir: pathlib.Path) -> pathlib.Path:
    root = run_dir / "milestones"
    root.mkdir(parents=True, exist_ok=True)
    return root


def save_milestone(
    run_dir: pathlib.Path,
    key: str,
    label: str,
    step: int,
    params: Dict[str, np.ndarray],
    model_config: ModelConfig,
    tokenizer: WordTokenizer,
    train_config: TrainConfig,
    atlas_data: Dict[str, Any],
    examples: Sequence[Any],
    semantic_results: Sequence[Any],
    metrics: Dict[str, Any],
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    root = _milestone_root(run_dir)
    slug = f"{int(step):06d}__{_safe_slug(key)}"
    folder = root / slug
    if folder.exists():
        try:
            return safe_json_load(folder / "meta.json")
        except UserError:
            pass
    stats = atlas_analysis.summarize(atlas_data, params)
    topology_layers = (stats.get("topology") or {}).get("layers") or []
    max_betti1 = max((int(layer.get("max_betti1", 0)) for layer in topology_layers), default=0)
    max_betti0 = max((int(layer.get("max_betti0", 0)) for layer in topology_layers), default=0)
    world = atlas_data.get("world_model") or {}
    effective_rank = (world.get("effective_rank") or [None])[-1]
    meta = {
        "name": slug,
        "key": key,
        "label": label,
        "step": int(step),
        "created": now(),
        "metrics": metrics,
        "sample_count": len(examples or []),
        "semantic_count": len(semantic_results or []),
        "model_config": asdict(model_config),
        "tokenizer_mode": tokenizer.mode,
        "max_betti1": max_betti1,
        "max_betti0": max_betti0,
        "effective_rank": effective_rank,
        **(extra or {}),
    }
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (folder / "atlas.json").write_text(json.dumps(atlas_data), encoding="utf-8")
    (folder / "stats.json").write_text(json.dumps(stats), encoding="utf-8")
    (folder / "samples.json").write_text(
        json.dumps({"examples": list(examples or []), "semantic": list(semantic_results or [])}),
        encoding="utf-8",
    )
    with (folder / "params.pkl").open("wb") as handle:
        pickle.dump(
            {
                "format": "worldllm-milestone-v1",
                "step": int(step),
                "params": params,
                "model_config": asdict(model_config),
                "tokenizer": tokenizer.to_dict(),
                "train_config": asdict(train_config),
            },
            handle,
            protocol=pickle.HIGHEST_PROTOCOL,
        )
    return meta


def list_milestones(run_dir: pathlib.Path) -> List[Dict[str, Any]]:
    root = run_dir / "milestones"
    if not root.exists():
        return []
    items: List[Dict[str, Any]] = []
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        meta_path = child / "meta.json"
        if not meta_path.exists():
            continue
        try:
            items.append(safe_json_load(meta_path))
        except UserError:
            continue
    items.sort(key=lambda item: (item.get("step", 0), item.get("name", "")))
    return items


def load_milestone(run_dir: pathlib.Path, name: str) -> Optional[Dict[str, Any]]:
    folder = run_dir / "milestones" / name
    if not folder.exists() or not (folder / "meta.json").exists():
        return None
    meta = safe_json_load(folder / "meta.json")
    stats = safe_json_load(folder / "stats.json") if (folder / "stats.json").exists() else {}
    atlas = safe_json_load(folder / "atlas.json") if (folder / "atlas.json").exists() else {}
    samples = safe_json_load(folder / "samples.json") if (folder / "samples.json").exists() else {}
    return {"meta": meta, "stats": stats, "atlas": atlas, "samples": samples, "folder": str(folder)}


def _joint_milestone_geometry(a: Dict[str, Any], b: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    a_atlas = a.get("atlas") or {}
    b_atlas = b.get("atlas") or {}
    a_nodes = a_atlas.get("nodes") or []
    b_nodes = b_atlas.get("nodes") or []
    b_index = {node["id"]: i for i, node in enumerate(b_nodes)}
    common = [node for node in a_nodes if node["id"] in b_index]
    if len(common) < 3:
        return None
    a_index = {node["id"]: i for i, node in enumerate(a_nodes)}
    a_vectors = a_atlas.get("concept_vectors") or []
    b_vectors = b_atlas.get("concept_vectors") or []
    layer_count = min(len(a_vectors), len(b_vectors))
    pca_a = []
    pca_b = []
    raw_a = []
    raw_b = []
    explained = []
    for layer in range(layer_count):
        xa = _np.asarray([a_vectors[layer][a_index[node["id"]]] for node in common], dtype=_np.float64)
        xb = _np.asarray([b_vectors[layer][b_index[node["id"]]] for node in common], dtype=_np.float64)
        combined = _np.vstack([xa, xb])
        coords, variance, _ = _pca_fit(combined, 3)
        pca_a.append(_atlas_nested(coords[: len(common)]))
        pca_b.append(_atlas_nested(coords[len(common) :]))
        raw_a.append(_atlas_nested(xa))
        raw_b.append(_atlas_nested(xb))
        explained.append([_atlas_clean(value, 4) for value in variance])
    edges = []
    ids = {node["id"] for node in common}
    for edge in a_atlas.get("edges") or []:
        if edge.get("source") in ids and edge.get("target") in ids:
            edges.append(edge)
    return {
        "nodes": common,
        "edges": edges,
        "layers": (a_atlas.get("meta") or {}).get("layers", [])[:layer_count],
        "pca": {"a": pca_a, "b": pca_b},
        "raw": {"a": raw_a, "b": raw_b},
        "explained": explained,
    }


def milestone_compare(
    run_dir: pathlib.Path,
    a_name: str,
    b_name: str,
) -> Dict[str, Any]:
    a = load_milestone(run_dir, a_name)
    b = load_milestone(run_dir, b_name)
    if a is None or b is None:
        raise UserError(
            "Could not load both milestones.",
            "Refresh the milestone list and choose two existing entries.",
        )
    a_atlas = a["atlas"]
    b_atlas = b["atlas"]
    report = atlas_analysis.compare_milestone_report(a, b)
    def summary(item):
        atlas = item["atlas"]
        meta = item["meta"]
        stats = item["stats"]
        return {
            "meta": meta,
            "metrics": atlas.get("metrics", []),
            "deep": atlas.get("deep"),
            "world_model": atlas.get("world_model"),
            "topology": stats.get("topology", {}),
            "parameters": stats.get("parameters", {}),
            "activations": stats.get("activations", {}),
            "identity": atlas.get("identity"),
            "samples": item.get("samples", {}),
        }
    return {
        "a": summary(a),
        "b": summary(b),
        "narrative": report["claims"],
        "triggers": report["triggers"],
        "overview": report["overview"],
        "deltas": report["deltas"],
        "geometry": _joint_milestone_geometry(a, b),
    }


def _append_prompt_word(prompt: str, token: str, tokenizer: WordTokenizer) -> str:
    if tokenizer.mode == "chars":
        return prompt + token
    if not prompt or prompt.endswith(" "):
        return prompt + token
    return prompt + " " + token


def _branch_preview(
    params: Dict[str, np.ndarray],
    config: ModelConfig,
    tokenizer: WordTokenizer,
    prompt: str,
    width: int = 5,
    depth: int = 2,
) -> List[Dict[str, Any]]:
    """Deterministic top-k next-token tree for the playground."""
    if tokenizer.mode == "chars":
        return []

    def expand(text: str, level: int) -> List[Dict[str, Any]]:
        if level <= 0:
            return []
        alternatives = predict_top_words(params, config, tokenizer, text, k=max(1, width))
        out: List[Dict[str, Any]] = []
        for alt in alternatives:
            token = str(alt.get("token") or "")
            if not token:
                continue
            branch_text = _append_prompt_word(text, token, tokenizer)
            out.append({
                "token": token,
                "p": float(alt.get("p") or 0.0),
                "text": branch_text,
                "children": expand(branch_text, level - 1),
            })
        return out

    return expand(prompt, depth)


def _trace_prediction(
    params: Dict[str, np.ndarray],
    config: ModelConfig,
    tokenizer: WordTokenizer,
    prompt: str,
    max_words: int,
    temperature: float,
    top_k: int,
    rng,
):
    """Generate a continuation and return a compact residual-stream trace."""
    text = prompt
    if tokenizer.mode != "word" and text and not text.endswith(" "):
        text += " "
    ids = tokenizer.encode(text)
    if not ids:
        ids = [tokenizer.unk_id]
    if len(ids) > config.block_size:
        ids = ids[-config.block_size :]
    generated_tokens: List[int] = []
    steps = []
    trace_vectors = []
    trace_slots = []
    words = 0
    prev_letter = False
    max_new_tokens = max_words * 16 + 16
    for _ in range(max_new_tokens):
        idx = _np.asarray([ids[-config.block_size :]], dtype=_np.int64)
        capture = _forward_capture(params, config, idx)
        logits = _np.asarray(capture["logits"][0, -1], dtype=_np.float64)
        if temperature <= 0:
            next_id = int(_np.argmax(logits))
        else:
            scaled = logits / max(temperature, 1e-8)
            if top_k > 0:
                top = _np.argpartition(scaled, -min(top_k, len(scaled)))[-min(top_k, len(scaled)) :]
                keep = _np.full_like(scaled, -_np.inf)
                keep[top] = scaled[top]
                scaled = keep
            probs = _softmax_rows(scaled)
            next_id = int(rng.choice(len(probs), p=probs))
        token = tokenizer.itos.get(next_id, "<unk>")
        layer_probs = []
        for state in capture["states"]:
            normed = layer_norm(state, params["lnf.g"], params["lnf.b"])
            lens_logits = _np.asarray(_unembed(params, config, normed))
            lens_probs = _softmax_rows(lens_logits[0, -1])
            order = _np.argsort(lens_probs)[::-1][:3]
            layer_probs.append(
                [
                    {
                        "token": tokenizer.itos.get(int(index), "<unk>"),
                        "p": _atlas_clean(lens_probs[index], 4),
                    }
                    for index in order
                ]
            )
        raw_states = [state[0, -1, :] for state in capture["states"]]
        context_labels = [
            tokenizer.itos.get(int(token), "<unk>")
            for token in idx[0]
        ]
        step_index = len(steps)
        for layer_index, raw_state in enumerate(raw_states):
            trace_vectors.append(raw_state)
            trace_slots.append((step_index, layer_index))
        steps.append(
            {
                "token": token,
                "step": len(generated_tokens) + 1,
                "states": _atlas_nested(raw_states, 4),
                "context": context_labels,
                "logit_lens": layer_probs,
                "attention": _atlas_nested(
                    [layer["attention"][0, :, -1, :] for layer in capture["layers"]], 4
                ),
                "mlp_top": [
                    [
                        {"unit": int(unit), "value": _atlas_clean(value, 4)}
                        for unit, value in sorted(
                            enumerate(layer["mlp_activation"][0, -1, :]),
                            key=lambda item: abs(float(item[1])),
                            reverse=True,
                        )[:6]
                    ]
                    for layer in capture["layers"]
                ],
            }
        )
        ids.append(next_id)
        if next_id in (tokenizer.pad_id, tokenizer.unk_id):
            continue
        generated_tokens.append(next_id)
        if token == ".":
            break
        if tokenizer.mode == "chars":
            is_letter = token.isalpha()
            if is_letter and not prev_letter:
                words += 1
            prev_letter = is_letter
        else:
            if tokenizer.is_word_token(token):
                words += 1
        if words >= max_words:
            break
    trace_pca = []
    trace_explained = []
    if trace_vectors:
        coords, explained, _ = _pca_fit(_np.asarray(trace_vectors, dtype=_np.float64), 3)
        trace_explained = [_atlas_clean(value, 4) for value in explained]
        for step_index, step in enumerate(steps):
            row = []
            for layer_index in range(len(step["states"])):
                slot = trace_slots.index((step_index, layer_index))
                row.append([_atlas_clean(value, 4) for value in coords[slot]])
            trace_pca.append(row)
    return {
        "prompt": prompt,
        "continuation": tokenizer.decode(generated_tokens),
        "tokens": [tokenizer.itos.get(int(token), "<unk>") for token in generated_tokens],
        "steps": steps,
        "pca": trace_pca,
        "pca_explained": trace_explained,
        "layers": _atlas_layer_labels(config),
    }


def _web_model_tree(params: Dict[str, np.ndarray], config: ModelConfig, device: str = "cpu") -> str:
    dims = config.n_embd
    heads = config.n_head
    head_dim = dims // heads
    hidden = mlp_hidden_size(config)
    vocab = config.vocab_size
    block = config.block_size
    total = param_count(params)
    token_params = int(params["token_embedding"].size)
    pos_params = int(params["position_embedding"].size)
    lines = [
        f"Model  Transformer  pre-norm, residual stream, causal self-attention  params={human_int(total)}",
        f"├─ token_embedding  Embedding  ({human_int(vocab)},{dims})  params={human_int(token_params)}",
        f"├─ position_embedding  Embedding  ({block},{dims})  params={human_int(pos_params)}",
    ]
    for i in range(config.n_layer):
        prefix = f"blocks.{i}"
        attn = sum(int(p.size) for name, p in params.items() if name.startswith(prefix + ".attn."))
        mlp = sum(int(p.size) for name, p in params.items() if name.startswith(prefix + ".mlp."))
        ln1 = sum(int(p.size) for name, p in params.items() if name.startswith(prefix + ".ln1."))
        ln2 = sum(int(p.size) for name, p in params.items() if name.startswith(prefix + ".ln2."))
        last = i == config.n_layer - 1
        top = "└─" if last else "├─"
        child = "   " if last else "│  "
        lines.append(
            f"{top} {prefix}  Block  residual stream, heads={heads}, head_dim={head_dim}  "
            f"params={human_int(ln1 + attn + ln2 + mlp)}"
        )
        lines.append(f"{child}├─ ln1  LayerNorm  ({dims},)  params={human_int(ln1)}")
        lines.append(
            f"{child}├─ attn  Attn  heads={heads}, head_dim={head_dim}, "
            f"qkv=({dims},{3 * dims}), proj=({dims},{dims})  params={human_int(attn)}"
        )
        lines.append(f"{child}├─ ln2  LayerNorm  ({dims},)  params={human_int(ln2)}")
        lines.append(
            f"{child}└─ mlp  MLP  w1=({dims},{hidden}), w2=({hidden},{dims}), gelu  "
            f"params={human_int(mlp)}"
        )
    lnf = sum(int(p.size) for name, p in params.items() if name.startswith("lnf."))
    lines.append(f"├─ ln_f  LayerNorm  ({dims},)  params={human_int(lnf)}")
    if config.tie_weights:
        lines.append(
            f"└─ lm_head  Linear  ({dims},{human_int(vocab)}) tied to token_embedding  0 extra"
        )
    else:
        lines.append(
            f"└─ lm_head  Linear  ({dims},{human_int(vocab)})  "
            f"params={human_int(int(params['lm_head'].size))}"
        )
    return "\n".join(lines)


def _probe_relation_sets(
    atlas: Dict[str, Any],
    context: Optional[SemanticContext],
    layer: int,
) -> List[Dict[str, Any]]:
    nodes = atlas.get("nodes") or []
    vectors = atlas.get("concept_vectors") or []
    if not nodes or layer >= len(vectors):
        return []
    layer_vectors = vectors[layer] or []
    entries = []
    for node, vector in zip(nodes, layer_vectors):
        if vector:
            entries.append((node, vector))
    if len(entries) < 6:
        return []
    parents = {}
    if context is not None and context.ontology is not None:
        parents = {
            name: info["parent"]
            for name, info in context.ontology.nodes.items()
            if info.get("parent")
        }

    def add(key: str, label: str, description: str, values: List[str]) -> None:
        if len(values) != len(entries):
            return
        classes = set(values)
        if len(classes) < 2:
            return
        counts = {name: values.count(name) for name in classes}
        if min(counts.values()) < 2:
            return
        entries_out.append({
            "key": key,
            "label": label,
            "description": description,
            "vectors": [vector for _node, vector in entries],
            "labels": values,
        })

    entries_out: List[Dict[str, Any]] = []
    add(
        "parent",
        "direct is-a parent",
        "Predict the immediate parent concept from the internal concept vector.",
        [str(node.get("parent") or "") for node, _vector in entries],
    )
    add(
        "depth",
        "root depth",
        "Predict how many is-a steps separate the concept from the root.",
        [str(_node_depth(str(node.get("id")), parents)) for node, _vector in entries],
    )
    if context is not None and context.ontology is not None:
        ontology = context.ontology
        ancestor_candidates = ["thing", "animal", "mammal", "plant", "body", "star", "human", "bird"]
        for ancestor in ancestor_candidates:
            if ancestor not in ontology.nodes:
                continue
            values = []
            for node, _vector in entries:
                name = str(node.get("id"))
                values.append("yes" if name == ancestor or ontology.is_ancestor(ancestor, name) else "no")
            add(
                f"is_{ancestor}",
                f"is a descendant of {ancestor}",
                f"Binary is-a relation: is the concept {ancestor} or below it in the graph?",
                values,
            )
        verbs = sorted({verb for verbs in context.can_verbs.values() for verb in verbs})
        for verb in verbs:
            values = [
                "yes" if verb in context.can_verbs.get(str(node.get("id")), set()) else "no"
                for node, _vector in entries
            ]
            add(
                f"can_{verb}",
                f"can {verb}",
                f"Binary capability relation: can the concept {verb}?",
                values,
            )
        has_values = [
            "yes" if any(subject == str(node.get("id")) for subject, _obj in context.has_facts) else "no"
            for node, _vector in entries
        ]
        add(
            "has_part",
            "has a body part",
            "Binary possession relation: does the concept have any stored body part?",
            has_values,
        )
        adjectives = sorted({adj for _subject, adj in context.property_facts})
        for adjective in adjectives:
            values = [
                "yes" if (str(node.get("id")), adjective) in context.property_facts else "no"
                for node, _vector in entries
            ]
            add(
                f"property_{adjective}",
                f"property: {adjective}",
                f"Binary property relation: is the concept described as {adjective}?",
                values,
            )
    return entries_out


def _probe_explanation(label: str, kind: str, result: Dict[str, Any]) -> str:
    accuracy = float(result.get("accuracy") or 0.0)
    baseline = float(result.get("baseline") or 0.0)
    delta = (accuracy - baseline) * 100
    kind_label = "Linear" if kind == "linear" else "Nonlinear MLP"
    if delta >= 15:
        judgement = "a strong readable signal"
    elif delta >= 5:
        judgement = "a moderate readable signal"
    elif delta >= -5:
        judgement = "roughly baseline performance, so this relation is not clearly readable"
    else:
        judgement = "below baseline, so this relation is not readable in this snapshot"
    text = (
        f"{kind_label} probe for {label}: {accuracy * 100:.0f}% test accuracy versus "
        f"{baseline * 100:.0f}% majority baseline ({delta:+.0f} points). That is {judgement}."
    )
    confusion = result.get("confusion") or []
    classes = result.get("classes") or []
    best = None
    for row, truth in enumerate(classes):
        for col, predicted in enumerate(classes):
            if row == col:
                continue
            count = int((confusion[row] or [])[col] or 0)
            if count and (best is None or count > best[2]):
                best = (truth, predicted, count)
    if best:
        text += f" Most confusion: true {best[0]} predicted as {best[1]} ({best[2]} cases)."
    return text


def _semantic_wrongness_key(item: Dict[str, Any]) -> Tuple[int, float, str]:
    alternatives = item.get("alternatives") or []
    wrong = [alt for alt in alternatives if not alt.get("correct")]
    wrong_mass = sum(float(alt.get("p", 0) or 0) for alt in wrong)
    return (-len(wrong), -wrong_mass, str(item.get("prompt", "")).lower())


def _training_health(
    train_hist: Sequence[Tuple[int, float]],
    val_hist: Sequence[Tuple[int, float]],
    best_step: Optional[int],
    step: int,
    semantic_accuracy: Optional[float],
    space_rate: Optional[float],
    train_config: TrainConfig,
) -> Dict[str, Any]:
    """Small, explainable loss-diagnosis used by the overview panel."""
    def recent(hist: Sequence[Tuple[int, float]], count: int = 18):
        rows = [(int(s), float(v)) for s, v in hist if v is not None][-count:]
        return rows

    tr = recent(train_hist)
    va = recent(val_hist)
    def slope(rows):
        if len(rows) < 2:
            return None
        first, last = rows[0], rows[-1]
        if last[0] == first[0]:
            return None
        return (last[1] - first[1]) / (last[0] - first[0])

    train_slope = slope(tr)
    val_slope = slope(va)
    train_change = (tr[-1][1] - tr[0][1]) if len(tr) > 1 else None
    val_change = (va[-1][1] - va[0][1]) if len(va) > 1 else None
    since_best = (step - int(best_step)) if best_step is not None else None
    status = "early"
    title = "Waiting for a loss trend"
    detail = "The model needs a few more evaluation points before a trend is meaningful."
    recs: List[Dict[str, str]] = []

    if len(va) >= 4 and val_slope is not None:
        flat_threshold = max(0.008, abs(va[0][1]) * 0.004)
        is_flat = abs(val_change or 0.0) <= flat_threshold
        train_falling = train_slope is not None and train_slope < -0.0008
        if val_slope > 0.0012:
            status = "worsening"
            title = "Validation loss is rising"
            detail = "The model is getting worse on held-out text. That usually means overfitting, too high a learning rate, or a bad data/curriculum transition."
            recs = [
                {"action": "Resume from the best checkpoint", "why": f"Best validation loss was at step {best_step if best_step is not None else '?'}."},
                {"action": "Lower the learning rate or use the decay phase", "why": "Smaller updates reduce late-run oscillation."},
                {"action": "Increase dropout / weight decay or reduce model size", "why": "Regularisation helps when train loss keeps falling but validation loss rises."},
                {"action": "Check the data/curriculum change at this step", "why": "A distribution shift can look like a sudden validation regression."},
            ]
        elif is_flat or (since_best is not None and since_best > 250 and val_slope > -0.0005):
            status = "stagnating"
            if train_falling:
                title = "Validation loss has plateaued while training loss is still falling"
                detail = "The model is fitting the training distribution but not generalising further. This is the classic overfitting/plateau pattern."
                recs = [
                    {"action": "Use the best checkpoint, not the latest one", "why": f"Best validation loss was at step {best_step if best_step is not None else '?'}; latest step is {step}."},
                    {"action": "Increase regularisation (dropout, weight decay, label smoothing)", "why": "It slows memorisation when train and validation diverge."},
                    {"action": "Add more varied data or a harder curriculum stage", "why": "The model may have exhausted the useful signal in the current data order."},
                    {"action": "Try a smaller model or a lower learning rate", "why": "Both reduce the capacity/speed of memorisation."},
                ]
            else:
                title = "Validation loss has plateaued"
                detail = "Both losses are moving very little. The run is not learning much from additional steps at the current settings."
                recs = [
                    {"action": "Change the learning-rate phase", "why": "A one-cycle restart, a lower minimum LR, or a short warmup can escape a flat region."},
                    {"action": "Increase model capacity or context length", "why": "The current model may be too small to represent the next regularity."},
                    {"action": "Increase batch size or gradient accumulation", "why": "Less noisy gradients often help on a plateau."},
                    {"action": "Check the curriculum/data mix", "why": "If the data is too repetitive, more epochs cannot add new structure."},
                ]
        elif val_slope < -0.001:
            status = "improving"
            title = "Validation loss is improving"
            detail = "The current learning-rate phase and data order are still productive."
            if since_best is not None and since_best > 100:
                recs.append({"action": "Keep the best checkpoint safe", "why": "Validation improvements are still happening, but the best step is already some distance back."})
        else:
            title = "Validation loss is moving slowly"
            detail = "The trend is weak. Watch the next few evaluations before changing hyperparameters."
            recs = [
                {"action": "Wait one more evaluation window", "why": "Small fluctuations are normal near a plateau."},
                {"action": "If it stays flat, lower LR and add regularisation", "why": "That is the safest next intervention."},
            ]

    if semantic_accuracy is not None and semantic_accuracy < 0.35 and status in ("stagnating", "improving"):
        recs.append({
            "action": "Inspect semantic failures before adding epochs",
            "why": f"Semantic accuracy is only {semantic_accuracy * 100:.0f}%; loss can improve while the ontology read-out stays weak.",
        })
    if space_rate is not None and space_rate < 0.8:
        recs.append({
            "action": "Check sampling/tokenizer and lower temperature",
            "why": f"Word separation is {space_rate * 100:.0f}%; low spacing can make content metrics look worse than the internal model is.",
        })
    if not recs and status == "early":
        recs.append({"action": "Let the run reach the next evaluation", "why": "There is not enough history for a reliable diagnosis yet."})

    return {
        "status": status,
        "title": title,
        "detail": detail,
        "train_slope": train_slope,
        "val_slope": val_slope,
        "val_change": val_change,
        "since_best": since_best,
        "recommendations": recs[:5],
    }


def _web_model_tree_html(
    params: Dict[str, np.ndarray],
    config: ModelConfig,
    device: str = "cpu",
) -> str:
    """Nested, readable HTML module table (no preformatted tree)."""
    dims = config.n_embd
    heads = config.n_head
    head_dim = dims // max(1, heads)
    hidden = mlp_hidden_size(config)
    vocab = config.vocab_size
    block = config.block_size
    total = max(1, param_count(params))

    def shape_of(name: str) -> str:
        value = params.get(name)
        return "–" if value is None else "(" + ",".join(str(int(dim)) for dim in value.shape) + ")"

    rows: List[Dict[str, Any]] = []

    def add(depth: int, name: str, kind: str, settings: str, count: int, note: str = "", branch: str = "└─") -> None:
        rows.append({
            "depth": depth,
            "name": name,
            "kind": kind,
            "settings": settings,
            "count": int(count),
            "note": note,
            "branch": branch,
        })

    add(0, "Model", "Transformer", f"pre-norm · residual stream · causal attention · {config.n_layer} blocks", total, f"device {device}", "")
    add(1, "token_embedding", "Embedding", shape_of("token_embedding"), int(params["token_embedding"].size), "maps token ids to vectors", "├─")
    add(1, "position_embedding", "Embedding", shape_of("position_embedding"), int(params["position_embedding"].size), f"learned positions · context {block}", "├─")
    for i in range(config.n_layer):
        prefix = f"blocks.{i}"
        last_block = i == config.n_layer - 1
        block_branch = "└─" if last_block else "├─"
        attn_count = sum(int(value.size) for key, value in params.items() if key.startswith(prefix + ".attn."))
        mlp_count = sum(int(value.size) for key, value in params.items() if key.startswith(prefix + ".mlp."))
        ln1_count = sum(int(value.size) for key, value in params.items() if key.startswith(prefix + ".ln1."))
        ln2_count = sum(int(value.size) for key, value in params.items() if key.startswith(prefix + ".ln2."))
        add(
            1, f"blocks.{i}", "Block",
            f"residual width {dims} · {heads} heads × {head_dim} dims",
            ln1_count + attn_count + ln2_count + mlp_count,
            "one transformer block",
            block_branch,
        )
        child_prefix = "   " if last_block else "│  "
        add(2, f"{prefix}.ln1", "LayerNorm", shape_of(f"{prefix}.ln1.g"), ln1_count, "normalises before attention", child_prefix + "├─")
        add(2, f"{prefix}.attn", "Attention", f"qkv {shape_of(f'{prefix}.attn.wqkv')} · proj {shape_of(f'{prefix}.attn.wproj')}", attn_count, "causal self-attention", child_prefix + "├─")
        add(3, f"{prefix}.attn.wqkv", "Linear", shape_of(f"{prefix}.attn.wqkv"), int(params.get(f"{prefix}.attn.wqkv", np.zeros(0)).size), "fused query/key/value", child_prefix + "│  ├─")
        if config.bias:
            add(3, f"{prefix}.attn.bqkv", "Bias", shape_of(f"{prefix}.attn.bqkv"), int(params.get(f"{prefix}.attn.bqkv", np.zeros(0)).size), "qkv bias", child_prefix + "│  ├─")
        add(3, f"{prefix}.attn.wproj", "Linear", shape_of(f"{prefix}.attn.wproj"), int(params.get(f"{prefix}.attn.wproj", np.zeros(0)).size), "head output projection", child_prefix + "│  ├─")
        if config.bias:
            add(3, f"{prefix}.attn.bproj", "Bias", shape_of(f"{prefix}.attn.bproj"), int(params.get(f"{prefix}.attn.bproj", np.zeros(0)).size), "projection bias", child_prefix + "│  └─")
        add(2, f"{prefix}.ln2", "LayerNorm", shape_of(f"{prefix}.ln2.g"), ln2_count, "normalises before MLP", child_prefix + "├─")
        add(2, f"{prefix}.mlp", "MLP", f"w1 {shape_of(f'{prefix}.mlp.w1')} · w2 {shape_of(f'{prefix}.mlp.w2')} · GELU", mlp_count, f"hidden width {hidden}", child_prefix + "└─")
        add(3, f"{prefix}.mlp.w1", "Linear", shape_of(f"{prefix}.mlp.w1"), int(params.get(f"{prefix}.mlp.w1", np.zeros(0)).size), "expand to hidden width", child_prefix + "   ├─")
        if config.bias:
            add(3, f"{prefix}.mlp.b1", "Bias", shape_of(f"{prefix}.mlp.b1"), int(params.get(f"{prefix}.mlp.b1", np.zeros(0)).size), "hidden bias", child_prefix + "   ├─")
        add(3, f"{prefix}.mlp.w2", "Linear", shape_of(f"{prefix}.mlp.w2"), int(params.get(f"{prefix}.mlp.w2", np.zeros(0)).size), "project back to residual width", child_prefix + "   ├─")
        if config.bias:
            add(3, f"{prefix}.mlp.b2", "Bias", shape_of(f"{prefix}.mlp.b2"), int(params.get(f"{prefix}.mlp.b2", np.zeros(0)).size), "output bias", child_prefix + "   └─")
    lnf_count = sum(int(value.size) for key, value in params.items() if key.startswith("lnf."))
    add(1, "ln_f", "LayerNorm", shape_of("lnf.g"), lnf_count, "final normalisation", "├─")
    if config.tie_weights:
        add(1, "lm_head", "Linear", f"({dims},{vocab})", 0, "tied to token_embedding · 0 extra params", "└─")
    else:
        add(1, "lm_head", "Linear", shape_of("lm_head"), int(params["lm_head"].size), "unembedding to vocabulary", "└─")

    body = []
    for row in rows:
        share = 100.0 * row["count"] / total
        depth = row["depth"]
        branch = html_escape(row["branch"]) if row["branch"] else ""
        note = html_escape(row["note"]) if row["note"] else ""
        body.append(
            f'<tr class="model-depth-{depth}">'
            f'<td class="module-cell"><span class="tree-node" style="padding-left:{depth * 17}px">'
            f'<span class="tree-branch">{branch}</span><span class="tree-name">{html_escape(row["name"])}</span></span>'
            f'{f"<span class='tree-note'>{note}</span>" if note else ""}</td>'
            f'<td><span class="module-kind">{html_escape(row["kind"])}</span></td>'
            f'<td class="rule">{html_escape(row["settings"])}</td>'
            f'<td class="num">{human_int(row["count"])}</td>'
            f'<td class="share-cell"><div class="share-bar"><i style="width:{max(0.4, share):.1f}%"></i></div>'
            f'<span>{share:.1f}%</span></td>'
            '</tr>'
        )
    return (
        '<div class="model-tree-wrap"><table class="model-tree-table"><thead><tr>'
        '<th>module</th><th>type</th><th>shape / settings</th><th>params</th><th>share</th>'
        '</tr></thead><tbody>' + "".join(body) + '</tbody></table></div>'
    )


def _push_points_through_block(
    params: Dict[str, np.ndarray],
    config: ModelConfig,
    points: np.ndarray,
    block_index: int,
) -> np.ndarray:
    """Apply one transformer block to arbitrary residual points."""
    if block_index < 0 or block_index >= config.n_layer:
        return points
    x = _np.asarray(points, dtype=_np.float64)[:, None, :]
    prefix = f"blocks.{block_index}"
    normed = layer_norm(x, params[f"{prefix}.ln1.g"], params[f"{prefix}.ln1.b"])
    x = x + attention(params, prefix, normed, config, False, None)
    normed = layer_norm(x, params[f"{prefix}.ln2.g"], params[f"{prefix}.ln2.b"])
    x = x + mlp(params, prefix, normed, config, False, None)
    return x[:, 0, :]


def _betti_intervals(curve: Dict[str, Any]) -> Dict[str, Any]:
    thresholds = [float(value) for value in curve.get("thresholds", [])]
    betti1 = [int(value) for value in curve.get("betti1", [])]
    intervals = []
    start = None
    for index, value in enumerate(betti1):
        if value > 0 and start is None:
            start = thresholds[index] if index < len(thresholds) else 0.0
        elif value <= 0 and start is not None:
            intervals.append([start, thresholds[index] if index < len(thresholds) else start])
            start = None
    if start is not None and thresholds:
        intervals.append([start, thresholds[-1]])
    if thresholds:
        lo, hi = thresholds[0], thresholds[-1]
        grid = [lo + (hi - lo) * i / 60.0 for i in range(61)]
        landscape = [
            max((min(t - birth, death - t) for birth, death in intervals), default=0.0)
            for t in grid
        ]
    else:
        grid = []
        landscape = []
    return {
        "h1_intervals": intervals,
        "h1_landscape_x": grid,
        "h1_landscape": landscape,
        "h0_intervals": [[0.0, float(value)] for value in curve.get("h0_top_lifetimes", [])],
    }


def _grid_topology_data(
    params: Dict[str, np.ndarray],
    config: ModelConfig,
    atlas: Dict[str, Any],
    layers: Sequence[int],
    dims: Sequence[int],
    resolution: int = 4,
    span: float = 1.0,
    mode: str = "selected",
) -> Dict[str, Any]:
    vectors = (atlas.get("concept_vectors") or [[]])[0]
    base = _np.asarray([vector for vector in vectors if vector], dtype=_np.float64)
    if base.ndim != 2 or not len(base):
        return {"error": "no concept vectors for the grid base"}
    width = base.shape[1]
    mean = base.mean(axis=0)
    lo = base.min(axis=0)
    hi = base.max(axis=0)
    center = (lo + hi) / 2.0
    half = (hi - lo) / 2.0 * max(0.1, min(3.0, float(span)))
    resolution = max(2, min(7, int(resolution)))
    mode = "all" if str(mode) == "all" else "selected"
    chosen: List[int] = []
    for dim in dims:
        try:
            value = int(dim)
        except (TypeError, ValueError):
            continue
        if 0 <= value < width and value not in chosen:
            chosen.append(value)
    if mode == "selected":
        if len(chosen) < 2:
            for candidate in range(width):
                if candidate not in chosen:
                    chosen.append(candidate)
                if len(chosen) >= 2:
                    break
        chosen = chosen[:3]
        axes = [
            _np.linspace(center[dim] - half[dim], center[dim] + half[dim], resolution)
            for dim in chosen
        ]
        mesh = _np.meshgrid(*axes, indexing="ij")
        points = _np.tile(mean, (resolution ** len(chosen), 1))
        for axis_index, dim in enumerate(chosen):
            points[:, dim] = mesh[axis_index].ravel()
        axis_labels = [f"dim {dim}" for dim in chosen]
    else:
        rows = [mean.copy()]
        for dim in range(width):
            for value in _np.linspace(center[dim] - half[dim], center[dim] + half[dim], resolution):
                point = mean.copy()
                point[dim] = value
                rows.append(point)
        points = _np.asarray(rows, dtype=_np.float64)
        axis_labels = ["PC1", "PC2", "PC3"]

    current = points
    previous_layer = 0
    states: List[Tuple[int, np.ndarray]] = []
    layer_names = _atlas_layer_labels(config)
    for layer in sorted({max(0, min(int(item), config.n_layer)) for item in layers}):
        while previous_layer < layer:
            current = _push_points_through_block(params, config, current, previous_layer)
            previous_layer += 1
        states.append((layer, current.copy()))

    if mode == "selected":
        input_display = points[:, chosen]
        displays = [state[:, chosen] for _layer, state in states]
        display_kind = "selected_2d" if len(chosen) == 2 else "selected_3d"
        explained_all = []
    else:
        combined = _np.vstack([points] + [state for _layer, state in states])
        coords, explained, _ = _pca_fit(combined, 3)
        if coords.shape[1] < 3:
            coords = _np.pad(coords, ((0, 0), (0, 3 - coords.shape[1])))
        input_display = coords[: len(points)]
        displays = []
        offset = len(points)
        for _layer, state in states:
            displays.append(coords[offset : offset + len(state)])
            offset += len(state)
        display_kind = "pca3d"
        explained_all = [_atlas_clean(value, 4) for value in explained]

    results = []
    for index, (layer, state) in enumerate(states):
        display = displays[index]
        persistence = atlas_analysis.rips_persistence(state, max_points=64, steps=50)
        if persistence is None:
            persistence = {
                "thresholds": [], "betti0": [], "betti1": [],
                "max_betti0": 0, "max_betti1": 0, "h0_intervals": [],
                "h1_intervals": [], "h1_landscape_x": [], "h1_landscape": [],
                "h1_finite_intervals": [], "h0_infinite": 0, "h1_infinite": 0,
                "n": 0, "subsampled": False,
            }
        displacement = float(_np.linalg.norm(display - input_display, axis=1).mean()) if len(display) == len(input_display) else 0.0
        results.append({
            "layer": layer,
            "layer_name": layer_names[layer] if layer < len(layer_names) else f"stream {layer}",
            "display": _atlas_nested(display, 4),
            "display_kind": display_kind,
            "axis_labels": axis_labels,
            "mean_display_displacement": _atlas_clean(displacement, 4),
            "persistence": persistence,
            "betti": persistence,
            "h1_intervals": persistence.get("h1_intervals", []),
            "h1_landscape_x": persistence.get("h1_landscape_x", []),
            "h1_landscape": persistence.get("h1_landscape", []),
        })

    tda_points = results[0]["persistence"].get("n", 0) if results else 0
    note = (
        "All embedding dimensions are swept one axis at a time (others at the concept mean), "
        "and input + every selected layer are projected with one shared PCA so the movement is comparable. "
        if mode == "all" else
        "The grid spans the selected 2–3 dimensions; the plot shows those same output dimensions and connects each input point to its pushed position. "
    )
    note += (
        f"Exact Rips persistence for H0/H1 is computed on a deterministic farthest-point sample "
        f"of up to 64 points ({tda_points} used)."
    )
    return {
        "mode": mode,
        "dims": chosen,
        "resolution": resolution,
        "span": span,
        "input_display": _atlas_nested(input_display, 4),
        "input_axis_labels": axis_labels,
        "display_kind": display_kind,
        "grid_points": int(len(points)),
        "explained": explained_all,
        "layers": results,
        "note": note,
        "source": "grid",
    }


def _load_milestone_payload(item: Dict[str, Any]):
    folder = pathlib.Path(item.get("folder") or "")
    path = folder / "params.pkl"
    if not path.exists():
        raise UserError("Milestone has no stored parameters.")
    with path.open("rb") as handle:
        payload = pickle.load(handle)
    config = ModelConfig(**_filter_dataclass(ModelConfig, payload["model_config"]))
    return payload["params"], config


def _web_sections(state: Dict[str, Any]) -> Dict[str, str]:
    run_id = state["run_id"]
    data_label = state["data"]
    tokenizer_mode = state["tokenizer"]
    config = state["model_config"]
    train_config = state["train_config"]
    params = state["params"]
    train_hist = state["train_hist"]
    val_hist = state["val_hist"]
    lr_hist = state["lr_hist"]
    examples = state["examples"]
    semantic_results = state["semantic_results"]
    semantic_accuracy = state["semantic_accuracy"] or 0.0
    examples_step = state.get("examples_step")
    semantic_step = state.get("semantic_step")
    semantic_hist = state.get("semantic_hist", [])
    saved_predictions = state.get("saved_predictions", [])
    milestones = state.get("milestones", [])
    step = state["step"]
    latest_train = state["latest_train"]
    latest_val = state["latest_val"]
    latest_lr = state["latest_lr"]
    latest_grad = state["latest_grad"]
    latest_tok_s = state["latest_tok_s"]
    device_label = state.get("device_label", "CPU · autograd+numpy")
    gpu_active = bool(state.get("gpu_active", False))
    gpu_telemetry = state.get("gpu_telemetry") or {}
    best_val = state["best_val"]
    best_step = state["best_step"]
    elapsed = state["elapsed"]
    live = state["live"]
    updated = state["updated"]

    steps_per_epoch = train_config.steps_per_epoch or 0
    epoch = step / steps_per_epoch if steps_per_epoch > 0 else 0.0
    best_epoch = (
        best_step / steps_per_epoch if best_step is not None and steps_per_epoch > 0 else None
    )
    tokens_per_step = (
        train_config.batch_size * config.block_size * train_config.grad_accum
    )
    tokens_seen = (step + 1) * tokens_per_step
    semantic_correct = sum(1 for item in semantic_results if len(item) > 3 and item[3])
    semantic_total = len(semantic_results)
    paused = bool(state.get("paused"))
    seconds_per_step = (
        tokens_per_step / latest_tok_s
        if latest_tok_s and latest_tok_s > 0
        else None
    )
    total_steps = max(1, int(train_config.steps))
    remaining_steps = max(0, total_steps - step)
    eta_total = remaining_steps * seconds_per_step if seconds_per_step is not None else None
    overall_progress = max(0.0, min(1.0, step / total_steps)) if total_steps else 0.0
    if steps_per_epoch > 0:
        next_epoch_step = ((step // steps_per_epoch) + 1) * steps_per_epoch
        if next_epoch_step <= step:
            next_epoch_step = step + steps_per_epoch
        next_epoch_step = min(total_steps, next_epoch_step)
        eta_epoch = (max(0, next_epoch_step - step) * seconds_per_step
                     if seconds_per_step is not None else None)
        epoch_progress = (step % steps_per_epoch) / steps_per_epoch
    else:
        next_epoch_step = None
        eta_epoch = None
        epoch_progress = 0.0
    quality_interval = int(train_config.sample_interval)
    if quality_interval > 0:
        next_quality_step = ((step // quality_interval) + 1) * quality_interval
        if next_quality_step <= step:
            next_quality_step = step + quality_interval
        next_quality_step = min(total_steps, next_quality_step)
        eta_quality = (max(0, next_quality_step - step) * seconds_per_step
                       if seconds_per_step is not None else None)
        quality_progress = (step % quality_interval) / quality_interval
    else:
        next_quality_step = None
        eta_quality = None
        quality_progress = 0.0
    eval_interval = int(train_config.eval_interval)
    if eval_interval > 0:
        next_eval_step = ((step // eval_interval) + 1) * eval_interval
        if next_eval_step <= step:
            next_eval_step = step + eval_interval
        next_eval_step = min(total_steps, next_eval_step)
        eta_eval = (max(0, next_eval_step - step) * seconds_per_step
                    if seconds_per_step is not None else None)
        eval_progress = (step % eval_interval) / eval_interval
    else:
        next_eval_step = None
        eta_eval = None
        eval_progress = 0.0

    def fmt(value: Optional[float], digits: int = 4) -> str:
        return "-" if value is None else f"{value:.{digits}f}"

    live_badge = (
        '<span class="pill live"><span class="dot"></span>LIVE</span>'
        if live
        else '<span class="pill done">FINISHED</span>'
    )
    header = (
        f'<div class="headline"><span class="run">run {html_escape(run_id)}</span> {live_badge}</div>'
        f'<div class="sub">data <b>{html_escape(data_label)}</b> · tokenizer '
        f'<b>{html_escape(tokenizer_mode)}</b> · device <b>{html_escape(device_label)}</b> · '
        f'step <b>{step}</b> · epoch <b>{epoch:.2f}</b> · updated <b>{html_escape(updated)}</b></div>'
    )
    warm_info = state.get("warm_start")
    if warm_info:
        header += (
            f'<div class="sub">warm start from step <b>{warm_info.get("old_step", 0)}</b>'
            f' · vocab <b>{warm_info.get("old_vocab", "?")} → {warm_info.get("new_vocab", "?")}</b>'
            f' · context <b>{warm_info.get("old_context", "?")} → {warm_info.get("new_context", "?")}</b>'
            f' · optimizer reset</div>'
        )

    def card(label: str, value: str, cls: str = "") -> str:
        return (
            f'<div class="card {cls}"><div class="label">{html_escape(label)}</div>'
            f'<div class="value">{html_escape(value)}</div></div>'
        )

    cards = '<div class="cards">' + "".join([
        card("train loss", fmt(latest_train)),
        card("val loss", fmt(latest_val)),
        card("best val", fmt(best_val)),
        card("lr", f"{latest_lr:.2e}"),
        card("grad norm", fmt(latest_grad, 2)),
        card("tok/s", f"{latest_tok_s:,.0f}"),
        card("tokens seen", human_int(tokens_seen)),
        card("elapsed", f"{elapsed:,.0f}s"),
        card("best step", "-" if best_step is None else str(best_step)),
        card("best epoch", "-" if best_epoch is None else f"{best_epoch:.2f}"),
        card("semantic", f"{semantic_correct}/{semantic_total} ({semantic_accuracy * 100:.1f}%)"),
        card("params", human_int(param_count(params))),
    ]) + '</div>'

    space_rate = None
    if examples:
        space_hits = 0
        for item in examples:
            continuation = item[1] if len(item) > 1 else ""
            if re.search(r"[a-z]+ [a-z]+", continuation or ""):
                space_hits += 1
        space_rate = space_hits / len(examples)
    health_info = _training_health(
        train_hist, val_hist, best_step, step, semantic_accuracy, space_rate, train_config
    )

    train_trend = None
    if len(train_hist) >= 2:
        train_trend = float(train_hist[-1][1] - train_hist[-2][1])
    trend_text = ""
    if train_trend is not None:
        arrow = "▼" if train_trend < 0 else "▲" if train_trend > 0 else "="
        cls = "down" if train_trend < 0 else "up" if train_trend > 0 else "flat"
        trend_text = f'<span class="trend {cls}">{arrow} {abs(train_trend):.4f}</span>'

    def chip(label: str, value: str, extra: str = "") -> str:
        return (
            f'<div class="chip"><span>{html_escape(label)}</span>'
            f'<b>{html_escape(value)}</b>{extra}</div>'
        )

    topstats = '<div class="topstats">' + "".join([
        chip("step", f"{step}/{train_config.steps}"),
        chip("epoch", f"{epoch:.2f}"),
        chip("device", device_label),
        chip("eta", format_duration(eta_total)),
        chip("train", fmt(latest_train), trend_text),
        chip("val", fmt(latest_val)),
        chip("best", fmt(best_val)),
        chip("lr", f"{latest_lr:.2e}"),
        chip("semantic", f"{semantic_accuracy * 100:.1f}%"),
        chip("grad", fmt(latest_grad, 2)),
    ] + ([chip("gpu mem", f"{gpu_telemetry.get('allocated_mb', '?')} MB")] if gpu_active else [])) + '</div>'

    def eta_card(label: str, value: str, detail: str, progress: float) -> str:
        width = max(0.0, min(100.0, progress * 100.0))
        return (
            '<div class="eta-card">'
            f'<div class="k">{html_escape(label)}</div>'
            f'<div class="v">{html_escape(value)}</div>'
            f'<div class="bar"><i style="width:{width:.2f}%"></i></div>'
            f'<div class="s">{html_escape(detail)}</div>'
            '</div>'
        )

    state_label = "paused" if paused else ("finished" if step >= train_config.steps else "running")
    eta_html = '<div class="eta-grid">' + "".join([
        eta_card(
            "overall ETA",
            format_duration(eta_total),
            f"{remaining_steps} steps left · {state_label}",
            overall_progress,
        ),
        eta_card(
            "next epoch",
            format_duration(eta_epoch),
            (
                f"step {step} → {next_epoch_step} · epoch {epoch:.2f}"
                if next_epoch_step is not None
                else "epochs disabled"
            ),
            epoch_progress,
        ),
        eta_card(
            "next content check",
            format_duration(eta_quality),
            (
                f"every {quality_interval} steps · {semantic_total} checks"
                if quality_interval > 0
                else "content checks disabled"
            ),
            quality_progress,
        ),
        eta_card(
            "next eval",
            format_duration(eta_eval),
            (
                f"every {eval_interval} steps · step {step} → {next_eval_step}"
                if eval_interval > 0
                else "eval disabled"
            ),
            eval_progress,
        ),
    ]) + '</div>'

    mini_plot = (
        '<div class="mini-title">loss</div>'
        + _web_svg_chart(
            [("train", "#38bdf8", train_hist), ("val", "#a78bfa", val_hist)],
            width=260,
            height=140,
            compact=True,
            milestones=milestones,
        )
    )

    quality_cls = (
        "good" if semantic_accuracy >= 0.7 else "ok" if semantic_accuracy >= 0.4 else "bad"
    )
    quality = (
        f'<div class="quality"><div class="ring {quality_cls}" '
        f'style="--pct:{semantic_accuracy * 100:.1f}">'
        f'<div class="ring-inner"><b>{semantic_accuracy * 100:.1f}%</b>'
        '<small>semantic</small></div></div>'
        '<div class="quality-copy"><div class="quality-title">content quality</div>'
        f'<div class="quality-sub">{semantic_correct}/{semantic_total} checks correct</div>'
        f'<div class="quality-sub">best val {fmt(best_val)} · best step '
        f'{best_step if best_step is not None else "-"} · epoch {epoch:.2f}</div></div></div>'
    )

    if health_info["status"] == "improving":
        health_cls = "good"
    elif health_info["status"] in ("stagnating", "early"):
        health_cls = "ok"
    else:
        health_cls = "bad"
    rec_html = "".join(
        f'<li><b>{html_escape(item["action"])}</b><span>{html_escape(item["why"])}</span></li>'
        for item in health_info["recommendations"]
    )
    trend_bits = []
    if health_info.get("val_change") is not None:
        trend_bits.append(f'validation change {health_info["val_change"]:+.4f} over the recent window')
    if health_info.get("since_best") is not None:
        trend_bits.append(f'{health_info["since_best"]} steps since best val')
    health = (
        f'<div class="health {health_cls}"><div class="health-mark"></div>'
        f'<div class="health-body"><div class="health-title">{html_escape(health_info["title"])}</div>'
        f'<div class="health-sub">{html_escape(health_info["detail"])}</div>'
        f'<div class="health-sub muted">{" · ".join(trend_bits)} · best val {fmt(best_val)} at step '
        f'{best_step if best_step is not None else "-"}</div>'
        f'<div class="health-rec"><div class="health-rec-title">what to try next</div><ul>{rec_html}</ul></div>'
        '</div></div>'
    )

    dims = config.n_embd
    heads = config.n_head
    head_dim = dims // heads
    hidden = mlp_hidden_size(config)
    total = param_count(params)
    token_params = int(params["token_embedding"].size)
    pos_params = int(params["position_embedding"].size)
    block_params = sum(int(p.size) for name, p in params.items() if name.startswith("blocks."))
    lnf_params = sum(int(p.size) for name, p in params.items() if name.startswith("lnf."))
    lm_head_params = 0 if config.tie_weights else int(params["lm_head"].size)
    backend_label = (
        f"torch {train_config.device}"
        if str(train_config.device).startswith(("cuda", "mps"))
        else "autograd + numpy (CPU)"
    )
    summary_rows = [
        ("architecture", "decoder-only transformer"),
        ("backend", backend_label),
        ("tokenizer", tokenizer_mode),
        ("vocab_size", human_int(config.vocab_size)),
        ("block_size", str(config.block_size)),
        ("layers", str(config.n_layer)),
        ("heads", str(heads)),
        ("dims", str(dims)),
        ("head_dim", str(head_dim)),
        ("mlp_mult", str(config.mlp_mult)),
        ("mlp_size", "auto" if config.mlp_size == 0 else str(config.mlp_size)),
        ("mlp_hidden", str(hidden)),
        ("dropout", str(config.dropout)),
        ("bias", str(config.bias)),
        ("tie_weights", str(config.tie_weights)),
        ("total_params", human_int(total)),
        ("embedding_params", human_int(token_params + pos_params)),
        ("transformer_params", human_int(block_params)),
        ("final_norm_params", human_int(lnf_params)),
        ("lm_head_params", "tied" if config.tie_weights else human_int(lm_head_params)),
    ]
    summary_table = '<table class="kv"><tbody>' + "".join(
        f'<tr><th>{html_escape(str(k))}</th><td>{html_escape(str(v))}</td></tr>'
        for k, v in summary_rows
    ) + '</tbody></table>'
    layer_rows = [
        ("Model", "Transformer", "pre-norm, residual stream, causal self-attention", total),
        ("token_embedding", "Embedding", f"({human_int(config.vocab_size)},{dims})", token_params),
        ("position_embedding", "Embedding", f"({config.block_size},{dims})", pos_params),
    ]
    for i in range(config.n_layer):
        prefix = f"blocks.{i}"
        attn = sum(int(p.size) for name, p in params.items() if name.startswith(prefix + ".attn."))
        mlp = sum(int(p.size) for name, p in params.items() if name.startswith(prefix + ".mlp."))
        ln1 = sum(int(p.size) for name, p in params.items() if name.startswith(prefix + ".ln1."))
        ln2 = sum(int(p.size) for name, p in params.items() if name.startswith(prefix + ".ln2."))
        layer_rows.append(
            (f"blocks.{i}", "Block", f"residual stream, heads={heads}, head_dim={head_dim}", ln1 + attn + ln2 + mlp)
        )
        layer_rows.append((f"blocks.{i}.ln1", "LayerNorm", f"({dims},)", ln1))
        layer_rows.append(
            (f"blocks.{i}.attn", "Attn", f"heads={heads}, head_dim={head_dim}, qkv=({dims},{3 * dims}), proj=({dims},{dims})", attn)
        )
        layer_rows.append((f"blocks.{i}.ln2", "LayerNorm", f"({dims},)", ln2))
        layer_rows.append(
            (f"blocks.{i}.mlp", "MLP", f"w1=({dims},{hidden}), w2=({hidden},{dims}), gelu", mlp)
        )
    layer_rows.append(("ln_f", "LayerNorm", f"({dims},)", lnf_params))
    if config.tie_weights:
        layer_rows.append(("lm_head", "Linear", f"({dims},{human_int(config.vocab_size)}) tied to token_embedding", 0))
    else:
        layer_rows.append(("lm_head", "Linear", f"({dims},{human_int(config.vocab_size)})", lm_head_params))
    layer_table = (
        '<h3>layer table</h3><table class="data model-table"><thead><tr>'
        '<th>Layer</th><th>Type</th><th>Settings</th><th>Params</th>'
        '</tr></thead><tbody>'
        + "".join(
            f'<tr><td><code>{html_escape(name)}</code></td><td>{html_escape(kind)}</td>'
            f'<td class="rule">{html_escape(settings)}</td>'
            f'<td class="num">{human_int(count)}</td></tr>'
            for name, kind, settings, count in layer_rows
        )
        + '</tbody></table>'
    )
    model_kpis = (
        '<div class="model-kpis">'
        + "".join(
            f'<div class="model-kpi"><span>{html_escape(label)}</span><b>{html_escape(value)}</b></div>'
            for label, value in (
                ("total params", human_int(total)),
                ("blocks", str(config.n_layer)),
                ("residual width", str(dims)),
                ("heads", str(heads)),
                ("vocab", human_int(config.vocab_size)),
                ("context", str(config.block_size)),
            )
        )
        + '</div>'
    )
    model_summary = (
        model_kpis
        + '<div class="grid2 model-summary-grid"><div>' + summary_table + '</div>'
        '<div class="model-reading"><h3>how to read this</h3>'
        '<p>The nested table below is the actual parameter tree. Each indented row is a real submodule; the '
        '<b>share</b> bar shows how much of the model lives there.</p>'
        '<p>The residual stream is the shared highway: every block adds an attention write and an MLP write. '
        'That is why the tree has two branches per block.</p>'
        '<p class="muted">Need a copy-paste version? The Config tab keeps the raw configuration; the latent atlas raw-data view exports the full analysis JSON.</p>'
        '</div></div>'
        + _web_model_tree_html(params, config, str(train_config.device))
    )

    def config_table(title: str, obj: Any) -> str:
        rows = "".join(
            f'<tr><th>{html_escape(str(k))}</th><td>{html_escape(str(v))}</td></tr>'
            for k, v in asdict(obj).items()
        )
        return f'<table class="kv"><thead><tr><th colspan="2">{html_escape(title)}</th></tr></thead><tbody>{rows}</tbody></table>'

    config_html = '<div class="grid2">' + config_table("model config", config) + config_table("training config", train_config) + '</div>'

    loss_plot = _web_svg_chart(
        [("train", "#38bdf8", train_hist), ("val", "#a78bfa", val_hist)],
        title="loss",
        ylabel="loss",
        milestones=milestones,
    )
    lr_plot = _web_svg_chart(
        [("lr", "#fbbf24", lr_hist)],
        title="learning rate",
        ylabel="lr",
        milestones=milestones,
    )
    semantic_points = [(s, acc * 100.0) for s, acc, _, _ in semantic_hist]
    semantic_plot = _web_svg_chart(
        [("accuracy", "#34d399", semantic_points)],
        title="semantic accuracy",
        ylabel="%",
        height=300,
        y_min=0.0,
        y_max=100.0,
        milestones=milestones,
    )

    if examples:
        example_correct = sum(1 for item in examples if len(item) > 3 and item[3])
        example_pct = 100.0 * example_correct / len(examples)
        rows = []
        for i, item in enumerate(examples, 1):
            prompt, continuation, words, correct, rule = item[:5]
            branches = item[5] if len(item) > 5 else []
            alt_badges = " ".join(
                f'<span class="atlas-badge">{html_escape(str(alt.get("token", "?")))} '
                f'<small>{float(alt.get("p", 0)) * 100:.0f}%</small></span>'
                for alt in branches[:5]
            ) or '<span class="muted">–</span>'
            rows.append(
                f'<tr><td class="num">{i}</td><td>{_web_prompt_cell(prompt)}</td>'
                f'<td><code>{html_escape(continuation)}</code></td>'
                f'<td class="num">{words}</td><td>{_web_badge(correct)}</td>'
                f'<td>{alt_badges}</td>'
                f'<td class="rule">{html_escape(rule or "-")}</td></tr>'
            )
        examples_html = (
            f'<div class="semantic-summary"><div class="semantic-score">'
            f'{example_correct}/{len(examples)}</div>'
            f'<div class="progress"><span style="width:{example_pct:.1f}%"></span></div>'
            f'<div class="muted">examples correct · generated at step '
            f'{examples_step if examples_step is not None else "-"}</div></div>'
            '<table class="data"><thead><tr><th>#</th><th>prompt</th><th>continuation</th>'
            '<th>words</th><th>check</th><th>top 5 branches</th><th>rule / clauses</th></tr></thead><tbody>'
            + "".join(rows)
            + "</tbody></table>"
        )
    else:
        examples_html = '<div class="muted">waiting for the first sample ...</div>'

    if semantic_results:
        prepared = []
        category_stats: Dict[str, List[int]] = {}
        top5_correct = 0
        for i, item in enumerate(semantic_results, 1):
            prompt, prediction, rule, ok = item[:4]
            category = item[4] if len(item) > 4 else "-"
            alternatives = item[5] if len(item) > 5 else []
            any_ok = bool(item[6]) if len(item) > 6 else bool(ok)
            top5_correct += 1 if any_ok else 0
            bucket = category_stats.setdefault(category, [0, 0, 0])
            bucket[0] += 1
            bucket[1] += 1 if ok else 0
            bucket[2] += 1 if any_ok else 0
            wrong_alts = [alt for alt in alternatives if not alt.get("correct")]
            prepared.append({
                "i": i,
                "prompt": prompt,
                "prediction": prediction,
                "rule": rule,
                "ok": bool(ok),
                "category": category,
                "alternatives": alternatives,
                "any_ok": any_ok,
                "wrong_count": len(wrong_alts),
                "wrong_probability": sum(float(alt.get("p", 0) or 0) for alt in wrong_alts),
            })
        def alt_badge(alt):
            completion = alt.get("completion")
            title = f' title="{html_escape(str(completion))}"' if completion else ""
            return (
                f'<span class="atlas-badge {("self" if alt.get("correct") else "other")}"{title}>'
                f'{html_escape(str(alt.get("token", "?")))} '
                f'<small>{float(alt.get("p", 0)) * 100:.0f}%</small></span>'
            )
        def semantic_table(items):
            if not items:
                return ""
            rows = []
            for number, item in enumerate(items, 1):
                alt_badges = " ".join(alt_badge(alt) for alt in item["alternatives"][:5]) or '<span class="muted">–</span>'
                row_class = "" if item["ok"] else "semantic-wrong"
                rows.append(
                    f'<tr class="{row_class}"><td class="num">{number}</td>'
                    f'<td><span class="atlas-badge">{html_escape(item["category"])}</span></td>'
                    f'<td>{_web_prompt_cell(item["prompt"])}</td>'
                    f'<td><code>{html_escape(item["prediction"] or "-")}</code></td>'
                    f'<td>{alt_badges}</td>'
                    f'<td class="rule">{html_escape(item["rule"])}</td>'
                    f'<td>{_web_badge(item["ok"])}'
                    + (f'<br><small class="wrong-count">wrong top5: {item["wrong_count"]}/{len(item["alternatives"])} · {item["wrong_probability"] * 100:.0f}%</small>' if not item["ok"] else "")
                    + '</td></tr>'
                )
            return (
                '<table class="data"><thead><tr><th>#</th><th>category</th><th>prompt</th>'
                '<th>prediction</th><th>top 5 paths</th><th>rule</th><th>result</th></tr></thead><tbody>'
                + "".join(rows)
                + "</tbody></table>"
            )
        wrong_items = sorted(
            (item for item in prepared if not item["ok"]),
            key=_semantic_wrongness_key,
        )
        correct_items = [item for item in prepared if item["ok"]]
        cat_cards = []
        for category in sorted(category_stats):
            total, correct, any_correct = category_stats[category]
            acc = correct / total if total else 0.0
            any_acc = any_correct / total if total else 0.0
            color = "#34d399" if acc >= 0.7 else "#fbbf24" if acc >= 0.4 else "#fb7185"
            cat_cards.append(
                '<div class="quality-cat">'
                f'<div class="qc-head"><span>{html_escape(category)}</span>'
                f'<span>{acc * 100:.0f}% <small>top1 · {any_acc * 100:.0f}% top5 · {correct}/{total}</small></span></div>'
                f'<div class="qc-bar"><i style="width:{acc * 100:.1f}%;background:{color};box-shadow:0 0 12px {color}"></i></div>'
                f'<div class="qc-bar" style="margin-top:3px"><i style="width:{any_acc * 100:.1f}%;background:#a78bfa;box-shadow:0 0 10px #a78bfa"></i></div>'
                '</div>'
            )
        wrong_table = (
            semantic_table(wrong_items)
            if wrong_items
            else '<div class="semantic-all-good">All checks passed in this snapshot.</div>'
        )
        correct_block = ""
        if correct_items:
            open_attr = " open" if not wrong_items else ""
            correct_block = (
                f'<details class="semantic-correct-details"{open_attr}>'
                f'<summary>Correct checks ({len(correct_items)})</summary>'
                + semantic_table(correct_items)
                + '</details>'
            )
        semantic_html = (
            f'<div class="semantic-summary"><div class="semantic-score">'
            f'{semantic_accuracy * 100:.1f}%</div>'
            f'<div class="progress"><span style="width:{semantic_accuracy * 100:.1f}%"></span></div>'
            f'<div class="muted">{semantic_correct}/{semantic_total} top1 correct · '
            f'{top5_correct}/{semantic_total} top5 correct · checked at step '
            f'{semantic_step if semantic_step is not None else "-"}</div></div>'
            f'<div class="semantic-counts"><span class="badge ok">{semantic_correct} correct</span>'
            f'<span class="badge bad">{len(wrong_items)} wrong</span>'
            f'<span class="badge unknown">{semantic_total} total</span></div>'
            f'<h3 class="semantic-section-title">wrong sentences first · {len(wrong_items)}</h3>'
            + wrong_table
            + correct_block
            + '<h3>by category</h3><div class="quality-cats">' + "".join(cat_cards) + '</div>'
        )
    else:
        semantic_html = '<div class="muted">waiting for the first semantic check ...</div>'

    if saved_predictions:
        rows = []
        for i, item in enumerate(reversed(saved_predictions), 1):
            rows.append(
                f'<tr><td class="num">{i}</td>'
                f'<td><b>{html_escape(str(item.get("name", "unnamed")))}</b></td>'
                f'<td>{_web_prompt_cell(item.get("prompt", ""))}</td>'
                f'<td><code>{html_escape(str(item.get("continuation", "")))}</code></td>'
                f'<td>{_web_badge(bool(item.get("correct", False)))}</td>'
                f'<td class="num">{item.get("step", "-")}</td>'
                f'<td class="muted">{html_escape(str(item.get("saved_at", "")))}</td></tr>'
            )
        saved_html = (
            '<table class="data"><thead><tr><th>#</th><th>name</th><th>prompt</th>'
            '<th>continuation</th><th>check</th><th>step</th><th>saved</th></tr></thead><tbody>'
            + "".join(rows)
            + '</tbody></table>'
        )
    else:
        saved_html = '<div class="muted">No saved results yet. Use Save result in the Playground.</div>'

    if milestones:
        ms_rows = []
        for item in milestones:
            meta = item.get("metrics") or {}
            sem = meta.get("semantic_accuracy")
            space_rate = meta.get("space_rate", item.get("space_rate"))
            ms_rows.append(
                '<div class="milestone-chip" data-step="' + str(item.get("step", "")) + '">'
                '<div class="ms-name">' + html_escape(str(item.get("label") or item.get("name") or "milestone")) + '</div>'
                '<div class="ms-meta">step ' + str(item.get("step", "?")) +
                ' · sem ' + (f"{sem * 100:.0f}%" if sem is not None else "–") +
                ' · spacing ' + (f"{space_rate * 100:.0f}%" if space_rate is not None else "–") +
                ' · β1 ' + str(item.get("max_betti1", 0)) +
                ' · rank ' + (f"{item['effective_rank']:.2f}" if item.get("effective_rank") is not None else "–") +
                '</div></div>'
            )
        milestones_html = (
            '<div class="milestone-list">' + "".join(ms_rows) + '</div>'
            '<div class="muted" style="margin-top:8px">Diamonds on the loss plots mark these steps; hover a diamond for its label.</div>'
        )
    else:
        milestones_html = '<div class="muted">No milestones yet. They are created automatically (spacing, content-quality, loss) or via Control → Save milestone now.</div>'

    return {
        "header": header,
        "topstats": topstats,
        "eta": eta_html,
        "mini_plot": mini_plot,
        "cards": cards,
        "quality": quality,
        "health": health,
        "model_summary": model_summary,
        "config": config_html,
        "loss_plot": loss_plot,
        "lr_plot": lr_plot,
        "semantic_plot": semantic_plot,
        "examples": examples_html,
        "semantic": semantic_html,
        "saved": saved_html,
        "milestones": milestones_html,
    }


WEB_CSS = """
:root {
  color-scheme: dark;
  --bg: #020617;
  --panel: #0b1220;
  --panel-2: #0f172a;
  --line: #1e293b;
  --line-2: #293548;
  --text: #e2e8f0;
  --muted: #94a3b8;
  --dim: #64748b;
  --accent: #38bdf8;
  --accent-2: #818cf8;
  --good: #4ade80;
  --warn: #fbbf24;
  --bad: #f87171;
  --radius: 16px;
}
* { box-sizing: border-box; }
html { scroll-behavior: smooth; }
body {
  margin: 0;
  background:
    radial-gradient(1100px 700px at 8% -8%, rgba(56,189,248,.09), transparent 55%),
    radial-gradient(900px 650px at 100% 0%, rgba(129,140,248,.09), transparent 55%),
    var(--bg);
  color: var(--text);
  font-family: Inter, ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
}
*::-webkit-scrollbar { width: 10px; height: 10px; }
*::-webkit-scrollbar-thumb { background: #1e293b; border-radius: 999px; }
*::-webkit-scrollbar-track { background: transparent; }

.app { display: grid; grid-template-columns: 292px minmax(0, 1fr); min-height: 100vh; }
.sidebar {
  position: sticky; top: 0; align-self: start; height: 100vh; overflow-y: auto;
  padding: 20px 16px; border-right: 1px solid var(--line);
  background: rgba(3, 7, 18, .88); backdrop-filter: blur(18px);
}
.main { min-width: 0; }
.topbar {
  position: sticky; top: 0; z-index: 40;
  padding: 16px 28px 14px;
  background: rgba(2, 6, 23, .86); backdrop-filter: blur(18px);
  border-bottom: 1px solid var(--line);
}
.content { max-width: 1520px; padding: 24px 28px 72px; }

.brand { display: flex; align-items: center; gap: 12px; padding: 4px 8px 18px; }
.logo-mark {
  width: 42px; height: 42px; border-radius: 13px;
  display: grid; place-items: center; font-size: 21px; font-weight: 900;
  color: #04111f; background: linear-gradient(135deg, var(--accent), var(--accent-2));
  box-shadow: 0 10px 28px rgba(56, 189, 248, .25);
}
.logo { font-size: 18px; font-weight: 800; letter-spacing: -.02em; }
.brand-sub { margin-top: 2px; color: var(--muted); font-size: 9px; text-transform: uppercase; letter-spacing: .14em; }
.sidebar-plot {
  margin-bottom: 20px; padding: 10px 12px;
  background: linear-gradient(180deg, rgba(15,23,42,.92), rgba(11,18,32,.92));
  border: 1px solid var(--line); border-radius: 14px;
}
.sidebar-plot .chart { max-height: 132px; }
.mini-title { color: var(--dim); font-size: 9px; text-transform: uppercase; letter-spacing: .12em; margin-bottom: 2px; }
.nav { display: flex; flex-direction: column; }
.nav-group { margin-bottom: 14px; }
.nav-label { padding: 0 10px; margin-bottom: 6px; color: var(--dim); font-size: 9px; text-transform: uppercase; letter-spacing: .14em; }
.tab-button {
  position: relative; display: block; width: 100%; text-align: left;
  padding: 9px 12px; border-radius: 10px; border: 1px solid transparent;
  background: transparent; color: #cbd5e1; font: inherit; font-size: 13px; font-weight: 600;
  cursor: pointer; transition: background .15s ease, border-color .15s ease, color .15s ease;
}
.tab-button:hover { background: rgba(56, 189, 248, .08); color: #f8fafc; }
.tab-button.active {
  color: #f8fafc; border-color: rgba(56,189,248,.28);
  background: linear-gradient(90deg, rgba(56,189,248,.17), rgba(129,140,248,.10));
}
.tab-button.active::before {
  content: ""; position: absolute; left: -1px; top: 8px; bottom: 8px; width: 3px;
  border-radius: 0 3px 3px 0; background: var(--accent);
}
.sidebar-footer { margin-top: 18px; padding: 14px 10px 0; border-top: 1px solid var(--line); font-size: 11px; line-height: 1.55; }
.build-tag { margin-top: 7px; font-family: var(--mono); font-size: 8px; letter-spacing: .08em; color: #475569; }

.topline { display: flex; justify-content: space-between; align-items: flex-start; gap: 16px; flex-wrap: wrap; }
.headline { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
.run { font-size: 20px; font-weight: 800; letter-spacing: -.02em; color: #f8fafc; }
.sub { margin-top: 4px; color: var(--muted); font-size: 11.5px; }
.sub b { color: var(--text); font-weight: 600; }
.pill {
  display: inline-flex; align-items: center; gap: 7px; padding: 5px 11px;
  border-radius: 999px; font-size: 10px; font-weight: 800; letter-spacing: .09em;
}
.pill.live { color: #052e16; background: var(--good); }
.pill.done { color: #111827; background: #cbd5e1; }
.dot { width: 7px; height: 7px; border-radius: 50%; background: #052e16; animation: pulse 1.2s infinite; }
@keyframes pulse { 0%,100% { opacity: 1; } 50% { opacity: .25; } }
.topstats { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 14px; }
.chip {
  flex: 1 1 100px; min-width: 92px; padding: 8px 11px;
  background: linear-gradient(180deg, rgba(15,23,42,.92), rgba(11,18,32,.92));
  border: 1px solid var(--line); border-radius: 11px;
}
.chip span { display: block; color: var(--dim); font-size: 9px; text-transform: uppercase; letter-spacing: .09em; }
.chip b { display: block; margin-top: 3px; color: #f8fafc; font-size: 15px; font-variant-numeric: tabular-nums; }
.trend { display: inline-block; margin-top: 2px; font-size: 10px; font-weight: 800; }
.trend.down { color: var(--good); } .trend.up { color: var(--bad); } .trend.flat { color: var(--muted); }
.topbar-actions { display: flex; align-items: center; gap: 10px; margin-top: 12px; flex-wrap: wrap; }
.global-search { position: relative; max-width: 560px; margin-top: 11px; }
#global-search { width: 100%; padding: 9px 12px; border-radius: 9px; border: 1px solid var(--line-2); background: rgba(2,6,23,.8); color: #e2e8f0; font: inherit; font-size: 12px; }
#global-search:focus { outline: none; border-color: rgba(56,189,248,.55); box-shadow: 0 0 0 3px rgba(56,189,248,.10); }
.search-results { display: none; position: absolute; top: calc(100% + 6px); left: 0; right: 0; z-index: 120; max-height: 360px; overflow: auto; padding: 5px; border: 1px solid rgba(56,189,248,.28); border-radius: 11px; background: #0b1220; box-shadow: 0 22px 60px rgba(0,0,0,.65); }
.search-result { width: 100%; display: flex; justify-content: space-between; align-items: baseline; gap: 12px; padding: 8px 10px; border: 0; border-radius: 8px; background: transparent; color: #cbd5e1; font: inherit; text-align: left; cursor: pointer; }
.search-result:hover, .search-result.active { background: rgba(56,189,248,.12); color: #f8fafc; }
.sidebar .global-search { max-width: none; margin: 0 0 13px; }
.sidebar .search-results { max-height: 46vh; }
.sidebar .search-result { flex-direction: column; align-items: flex-start; gap: 2px; padding: 7px 8px; }
.sidebar .search-result-label { font-size: 11px; }
.sidebar .search-result-hint { font-size: 7px; }
.sidebar-plot { cursor: pointer; transition: transform .15s ease, filter .15s ease; }
.sidebar-plot:hover { transform: translateY(-1px); filter: brightness(1.08); }
.sidebar-plot:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; border-radius: 10px; }
.search-result-label { font-size: 12px; font-weight: 650; }
.search-result-hint { font-family: var(--mono); font-size: 8px; letter-spacing: .06em; color: var(--dim); text-transform: uppercase; }
.search-focus { animation: search-pulse 2.6s ease; }
@keyframes search-pulse { 0%, 100% { box-shadow: none; } 12%, 55% { box-shadow: 0 0 0 3px rgba(56,189,248,.38), 0 0 42px rgba(56,189,248,.18); } }
#refresh-status, #save-status { font-size: 11px; }

.primary {
  border: 0; border-radius: 999px; padding: 10px 18px; cursor: pointer;
  background: linear-gradient(135deg, var(--accent), #0ea5e9); color: #04111f;
  font: inherit; font-weight: 800; box-shadow: 0 8px 24px rgba(56,189,248,.18);
  transition: transform .15s ease, filter .15s ease;
}
.primary:hover { filter: brightness(1.08); transform: translateY(-1px); }
.primary:disabled { opacity: .55; cursor: default; transform: none; }
.primary.small { padding: 8px 14px; font-size: 12px; }
.ghost {
  border: 1px solid var(--line-2); border-radius: 999px; padding: 7px 12px;
  background: transparent; color: #cbd5e1; font: inherit; font-size: 11px; font-weight: 600;
  cursor: pointer; transition: border-color .15s ease, color .15s ease, background .15s ease;
}
.ghost:hover { border-color: var(--accent); color: #f8fafc; background: rgba(56,189,248,.06); }
:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }

.page-head { margin-bottom: 18px; }
.page-head h1 { margin: 0; font-size: 25px; letter-spacing: -.035em; color: #f8fafc; }
.page-head p { margin: 6px 0 0; color: var(--muted); font-size: 13px; }
.tab-pane { display: none; }
.tab-pane.active { display: block; animation: fade .18s ease; }
@keyframes fade { from { opacity: 0; transform: translateY(3px); } to { opacity: 1; transform: none; } }

.panel {
  background: linear-gradient(180deg, rgba(15,23,42,.94), rgba(11,18,32,.94));
  border: 1px solid var(--line); border-radius: var(--radius); padding: 20px;
  box-shadow: 0 12px 34px rgba(0,0,0,.18); overflow-x: auto;
}
.panel h2 { margin: 0 0 14px; font-size: 14px; letter-spacing: .05em; text-transform: uppercase; color: #93c5fd; }
.panel h3 { margin: 20px 0 10px; font-size: 12px; letter-spacing: .07em; text-transform: uppercase; color: #bfdbfe; }
.panel + .panel { margin-top: 16px; }

.overview-grid { display: grid; grid-template-columns: minmax(0,1.15fr) minmax(280px,.85fr); gap: 16px; }
.overview-grid .panel { margin-top: 0; }
.panel-metrics { grid-column: 1 / -1; }
.panel-health, .panel-ring { min-height: 180px; }
.plot-grid { display: grid; grid-template-columns: 1.6fr 1fr; gap: 16px; margin-bottom: 16px; }
.grid2 { display: grid; grid-template-columns: minmax(0,1fr) minmax(0,1fr); gap: 16px; align-items: start; }
.model-table { margin-top: 4px; }
.model-kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(120px, 1fr)); gap: 8px; margin-bottom: 14px; }
.model-kpi { padding: 10px 12px; border: 1px solid rgba(148,163,184,.16); border-radius: 11px; background: linear-gradient(160deg, rgba(15,23,42,.8), rgba(8,14,26,.55)); }
.model-kpi span { display: block; font-family: var(--mono); font-size: 8.5px; letter-spacing: .1em; text-transform: uppercase; color: var(--muted); }
.model-kpi b { display: block; margin-top: 4px; font-size: 17px; color: #f8fafc; font-variant-numeric: tabular-nums; }
.model-summary-grid { align-items: start; }
.model-reading { padding: 14px 16px; border: 1px solid rgba(56,189,248,.18); border-radius: 12px; background: rgba(14,165,233,.05); }
.model-reading h3 { margin-top: 0 !important; }
.model-reading p { margin: 0 0 9px; font-size: 12.5px; line-height: 1.6; color: #cbd5e1; }
.model-reading p:last-child { margin-bottom: 0; }
.model-tree-wrap { margin-top: 16px; overflow: auto; border: 1px solid rgba(148,163,184,.14); border-radius: 14px; background: rgba(2,6,23,.35); }
.model-tree-table { width: 100%; border-collapse: separate; border-spacing: 0; font-size: 12px; min-width: 760px; }
.model-tree-table th { position: sticky; top: 0; z-index: 1; padding: 9px 12px; text-align: left; font-family: var(--mono); font-size: 8.5px; letter-spacing: .1em; text-transform: uppercase; color: #93c5fd; background: #0b1220; border-bottom: 1px solid rgba(148,163,184,.18); }
.model-tree-table td { padding: 7px 12px; border-bottom: 1px solid rgba(148,163,184,.075); vertical-align: middle; color: #cbd5e1; }
.model-tree-table tbody tr:hover td { background: rgba(56,189,248,.045); }
.model-tree-table tr.model-depth-0 td { background: rgba(56,189,248,.07); border-bottom-color: rgba(56,189,248,.2); }
.model-tree-table tr.model-depth-0 .tree-name { color: #f8fafc; font-weight: 800; }
.model-tree-table tr.model-depth-1 .tree-name { color: #e2e8f0; font-weight: 650; }
.model-tree-table tr.model-depth-2 .tree-name { color: #cbd5e1; }
.model-tree-table tr.model-depth-3 .tree-name { color: #94a3b8; }
.tree-node { display: inline-block; white-space: nowrap; }
.tree-branch { color: #475569; font-family: var(--mono); font-size: 10px; margin-right: 5px; }
.tree-name { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11px; }
.tree-note { display: block; margin: 3px 0 0 28px; font-size: 10px; color: var(--dim); line-height: 1.35; }
.module-kind { display: inline-block; padding: 2px 7px; border-radius: 999px; background: rgba(56,189,248,.09); border: 1px solid rgba(56,189,248,.16); color: #7dd3fc; font-family: var(--mono); font-size: 8.5px; }
.share-cell { min-width: 120px; }
.share-bar { display: inline-block; width: 72px; height: 5px; margin-right: 7px; border-radius: 999px; background: #1e293b; overflow: hidden; vertical-align: middle; }
.share-bar i { display: block; height: 100%; border-radius: 999px; background: linear-gradient(90deg, #38bdf8, #34d399); }
.share-cell span { font-family: var(--mono); font-size: 9px; color: var(--muted); }

.plot-grid .panel { margin-top: 0; }
.playground-grid { display: grid; grid-template-columns: minmax(320px,.9fr) minmax(0,1.1fr); gap: 16px; align-items: start; }
.playground-grid .panel { margin-top: 0; }
.branch-title { margin-top: 14px; font-family: var(--mono); font-size: 9px; letter-spacing: .13em; text-transform: uppercase; color: #7dd3fc; }
.branch-caption { margin: 4px 0 9px; font-size: 11.5px; line-height: 1.5; color: var(--muted); }
.branch-tree { display: grid; gap: 7px; }
.branch-children { display: grid; gap: 7px; }
.branch-children.nested { margin: 6px 0 0 13px; padding-left: 10px; border-left: 1px solid rgba(56,189,248,.22); }
.branch-node { padding: 7px 9px; border: 1px solid rgba(148,163,184,.14); border-radius: 9px; background: rgba(2,6,23,.38); }
.branch-head { display: flex; align-items: baseline; justify-content: space-between; gap: 8px; }
.branch-token { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; font-weight: 700; color: #e2e8f0; }
.branch-prob { font-family: var(--mono); font-size: 9px; color: #7dd3fc; }
.branch-bar { height: 4px; margin-top: 5px; border-radius: 999px; background: #1e293b; overflow: hidden; }
.branch-bar i { display: block; height: 100%; border-radius: 999px; background: linear-gradient(90deg, #38bdf8, #34d399); }

.health {
  display: flex; gap: 16px; align-items: center; padding: 16px 18px;
  border-radius: 14px; border: 1px solid var(--line); background: rgba(2,6,23,.5);
}
.health-mark { width: 8px; align-self: stretch; border-radius: 999px; background: var(--dim); }
.health.good { border-color: #166534; background: rgba(22,101,52,.12); }
.health.good .health-mark { background: var(--good); }
.health.ok { border-color: #92400e; background: rgba(146,64,14,.12); }
.health.ok .health-mark { background: var(--warn); }
.health.bad { border-color: #991b1b; background: rgba(153,27,27,.12); }
.health.bad .health-mark { background: var(--bad); }
.health-title { font-size: 18px; font-weight: 800; color: #f8fafc; }
.health-sub { margin-top: 4px; color: var(--muted); font-size: 13px; line-height: 1.5; }
.health-body { min-width: 0; width: 100%; }
.health-rec { margin-top: 12px; border-top: 1px solid rgba(148,163,184,.15); padding-top: 10px; }
.health-rec-title { font-family: var(--mono); font-size: 9px; letter-spacing: .12em; text-transform: uppercase; color: #93c5fd; margin-bottom: 6px; }
.health-rec ul { margin: 0; padding: 0; list-style: none; display: grid; gap: 6px; }
.health-rec li { display: grid; grid-template-columns: minmax(130px,.42fr) minmax(0,1fr); gap: 9px; font-size: 11.5px; line-height: 1.45; color: var(--muted); }
.health-rec li b { color: #e2e8f0; font-weight: 650; }
@media (max-width: 720px) { .health-rec li { grid-template-columns: 1fr; gap: 2px; } }

.quality { display: flex; align-items: center; gap: 22px; flex-wrap: wrap; }
.ring {
  width: 132px; height: 132px; border-radius: 50%;
  background: conic-gradient(var(--ring-color) calc(var(--pct) * 1%), #1e293b 0);
  display: grid; place-items: center; flex: 0 0 auto;
  box-shadow: inset 0 0 0 1px rgba(255,255,255,.04);
}
.ring.good { --ring-color: var(--good); }
.ring.ok { --ring-color: var(--warn); }
.ring.bad { --ring-color: var(--bad); }
.ring-inner {
  width: 101px; height: 101px; border-radius: 50%; background: #0b1220;
  display: flex; flex-direction: column; align-items: center; justify-content: center;
}
.ring-inner b { font-size: 24px; color: #f8fafc; }
.ring-inner small { margin-top: 2px; color: var(--muted); font-size: 9px; text-transform: uppercase; letter-spacing: .09em; }
.quality-copy { flex: 1 1 240px; }
.quality-title { font-size: 21px; font-weight: 800; color: #f8fafc; }
.quality-sub { margin-top: 6px; color: var(--muted); font-size: 13px; line-height: 1.5; }

.cards { display: grid; grid-template-columns: repeat(4, minmax(0,1fr)); gap: 12px; }
.card {
  background: rgba(2,6,23,.52); border: 1px solid var(--line); border-radius: 12px;
  padding: 13px 15px; transition: transform .15s ease, border-color .15s ease;
}
.card:hover { transform: translateY(-1px); border-color: var(--line-2); }
.card .label { color: var(--muted); font-size: 10px; text-transform: uppercase; letter-spacing: .08em; }
.card .value { margin-top: 6px; color: #f8fafc; font-size: 20px; font-weight: 800; font-variant-numeric: tabular-nums; }

.kv { width: 100%; border-collapse: collapse; font-size: 12.5px; }
.kv th, .kv td { padding: 8px 10px; border-bottom: 1px solid var(--line); text-align: left; vertical-align: top; overflow-wrap: anywhere; word-break: break-word; }
.kv th { color: var(--muted); font-weight: 600; width: 45%; }
.kv td { color: var(--text); font-variant-numeric: tabular-nums; }
.kv thead th { color: #93c5fd; font-size: 11px; letter-spacing: .07em; text-transform: uppercase; }
.tree {
  margin: 0; padding: 16px; background: rgba(2,6,23,.65); border: 1px solid var(--line);
  border-radius: 12px; overflow: auto; color: #cbd5e1;
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 12px; line-height: 1.65;
}
.data { width: 100%; border-collapse: collapse; font-size: 12.5px; }
.data th, .data td { padding: 9px 10px; border-bottom: 1px solid var(--line); text-align: left; vertical-align: top; overflow-wrap: anywhere; word-break: break-word; }
.data th { position: sticky; top: 0; z-index: 1; background: #0b1220; color: var(--muted); font-size: 10px; text-transform: uppercase; letter-spacing: .08em; }
.data tbody tr:nth-child(even) td { background: rgba(255,255,255,.015); }
.data tr:hover td { background: rgba(56,189,248,.05); }
.data code { color: var(--text); white-space: pre-wrap; word-break: break-word; }
.num { text-align: right; color: var(--muted); font-variant-numeric: tabular-nums; }
.rule { color: #cbd5e1; max-width: 520px; white-space: pre-wrap; word-break: break-word; }
.badge { display: inline-block; padding: 4px 9px; border-radius: 999px; font-size: 10px; font-weight: 800; letter-spacing: .04em; }
.badge.ok { background: rgba(5,46,22,.8); color: var(--good); border: 1px solid #166534; }
.badge.bad { background: rgba(69,10,10,.8); color: var(--bad); border: 1px solid #991b1b; }
.badge.unknown { background: rgba(120,53,15,.65); color: #fbbf24; border: 1px solid #92400e; }
.badge.warn { background: rgba(120,53,15,.55); color: #fbbf24; border: 1px solid #92400e; }
.muted { color: var(--dim); font-style: italic; }
.chart { width: 100%; height: auto; display: block; }
.chart-interactive { position: relative; border-radius: 12px; overflow: hidden; }
.chart-interactive svg.chart { cursor: grab; touch-action: none; }
.chart-interactive.dragging svg.chart { cursor: grabbing; }
.chart-reset { position: absolute; top: 7px; right: 7px; z-index: 3; border: 1px solid rgba(148,163,184,.25); background: rgba(2,6,23,.72); color: #cbd5e1; border-radius: 7px; padding: 3px 7px; font-family: var(--mono); font-size: 8px; letter-spacing: .06em; opacity: 0; transition: opacity .15s ease; cursor: pointer; }
.chart-interactive:hover .chart-reset { opacity: 1; }
.chart-reset:hover { border-color: rgba(56,189,248,.5); color: #f8fafc; }
.milestone-label { font-family: var(--mono); paint-order: stroke; stroke: rgba(2,6,23,.9); stroke-width: 2.5px; stroke-linejoin: round; }
.semantic-head { margin-bottom: 10px; color: var(--text); font-weight: 700; }
.semantic-summary { display: flex; flex-direction: column; gap: 7px; margin-bottom: 14px; }
.semantic-score { font-size: 22px; font-weight: 800; color: #f8fafc; }
.progress { height: 8px; border-radius: 999px; background: #1e293b; overflow: hidden; }
.progress span { display: block; height: 100%; border-radius: 999px; background: linear-gradient(90deg, var(--accent), var(--good)); transition: width .3s ease; }

.custom-form { display: flex; flex-direction: column; gap: 12px; }
#custom-prompt {
  width: 100%; padding: 13px 15px; border-radius: 12px; border: 1px solid #334155;
  background: rgba(2,6,23,.75); color: var(--text); font: inherit; font-size: 16px;
  outline: none; transition: border-color .15s ease, box-shadow .15s ease;
}
#custom-prompt:focus { border-color: var(--accent); box-shadow: 0 0 0 3px rgba(56,189,248,.14); }
.custom-controls { display: flex; gap: 14px; flex-wrap: wrap; align-items: center; }
.custom-controls label { color: var(--muted); font-size: 12px; display: flex; align-items: center; gap: 7px; }
.custom-controls input[type=number] {
  width: 76px; padding: 7px 8px; border-radius: 8px; border: 1px solid #334155;
  background: rgba(2,6,23,.75); color: var(--text); font: inherit;
}
.custom-controls .check { cursor: pointer; }
.save-row { display: flex; gap: 10px; flex-wrap: wrap; align-items: center; }
#custom-name {
  flex: 1 1 220px; padding: 10px 12px; border-radius: 10px; border: 1px solid #334155;
  background: rgba(2,6,23,.75); color: var(--text); font: inherit;
}
.quick-prompts { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; color: var(--muted); font-size: 12px; }
.custom-output {
  min-height: 320px; padding: 16px; border-radius: 12px;
  background: rgba(2,6,23,.65); border: 1px solid var(--line);
  overflow-wrap: anywhere;
}
.custom-line { margin-bottom: 10px; font-size: 16px; line-height: 1.8; }
.custom-line code { color: var(--text); white-space: pre-wrap; word-break: break-word; }
.custom-line b { color: var(--good); margin-left: 8px; }
.custom-output table { margin-top: 12px; }

@media (max-width: 1180px) {
  .overview-grid, .plot-grid, .playground-grid, .grid2 { grid-template-columns: 1fr; }
  .panel-metrics { grid-column: auto; }
  .cards { grid-template-columns: repeat(2, minmax(0,1fr)); }
}
@media (max-width: 980px) {
  .app { grid-template-columns: 1fr; }
  .sidebar {
    position: static; height: auto; border-right: 0; border-bottom: 1px solid var(--line);
    padding: 16px;
  }
  .nav { flex-direction: row; flex-wrap: wrap; gap: 4px; }
  .nav-group { display: flex; flex-wrap: wrap; gap: 4px; margin-bottom: 8px; }
  .nav-label { display: none; }
  .tab-button { width: auto; }
  .tab-button.active::before { display: none; }
  .topbar { position: static; }
}
@media (max-width: 640px) {
  .topbar, .content { padding-left: 14px; padding-right: 14px; }
  .cards { grid-template-columns: 1fr; }
  .chip { flex: 1 1 42%; }
  .run { font-size: 18px; }
  .quality { gap: 14px; }
  .ring { width: 112px; height: 112px; }
  .ring-inner { width: 86px; height: 86px; }
}
"""

TABS_JS = """
function currentAtlasSubtab() {
  const active = document.querySelector('.atlas-subtab.active');
  return active ? active.dataset.atlasTab : null;
}
function routeHash(tab, sub) {
  if (tab === 'atlas' && sub) return '#atlas/' + sub;
  return '#' + tab;
}
function writeRoute(tab, sub) {
  const next = routeHash(tab, sub);
  if (window.location.hash !== next) {
    history.replaceState(null, '', next);
  }
}
function readRoute() {
  const raw = decodeURIComponent((window.location.hash || '').replace(/^#/, ''));
  if (!raw) return null;
  if (raw.startsWith('atlas/')) return { tab: 'atlas', sub: raw.slice('atlas/'.length) };
  return { tab: raw.split('/')[0], sub: null };
}
function ensureAtlasLoaded() {
  if (!window.Atlas) return;
  if (window.Atlas.state && window.Atlas.state.data) return;
  const loadButton = document.getElementById('atlas-load');
  if (loadButton && !loadButton.disabled) {
    loadButton.click();
    return;
  }
  if (window.Atlas.load) window.Atlas.load(false);
}
function applyRoute(tab, sub, updateHash) {
  const button = document.querySelector('.tab-button[data-tab="' + tab + '"]');
  if (!button) return false;
  document.querySelectorAll('.tab-button').forEach(b => b.classList.toggle('active', b === button));
  document.querySelectorAll('.tab-pane').forEach(p => p.classList.toggle('active', p.id === 'pane-' + tab));
  if (updateHash) writeRoute(tab, sub);
  if (tab === 'atlas') {
    if (sub !== 'live') {
      ensureAtlasLoaded();
      setTimeout(ensureAtlasLoaded, 150);
      setTimeout(ensureAtlasLoaded, 800);
    }
    if (sub) {
      const applySub = () => {
        const subButton = document.querySelector('.atlas-subtab[data-atlas-tab="' + sub + '"]');
        if (subButton) subButton.click();
      };
      if (window.Atlas && window.Atlas.state && window.Atlas.state.data) applySub();
      else {
        setTimeout(applySub, 180);
        setTimeout(applySub, 900);
      }
    }
  }
  return true;
}
document.querySelectorAll('.tab-button').forEach(btn => {
  btn.addEventListener('click', () => {
    const tab = btn.dataset.tab;
    const sub = tab === 'atlas' ? (currentAtlasSubtab() || 'objects') : null;
    applyRoute(tab, sub, true);
  });
});
document.querySelectorAll('.atlas-subtab').forEach(btn => {
  btn.addEventListener('click', () => writeRoute('atlas', btn.dataset.atlasTab));
});
window.addEventListener('hashchange', () => {
  const route = readRoute();
  if (route) applyRoute(route.tab, route.sub, false);
});
function restoreRoute() {
  const route = readRoute();
  if (route) applyRoute(route.tab, route.sub, false);
}
function bindSidebarPlot() {
  const mini = document.getElementById('mini_plot');
  if (!mini || mini.dataset.plotBound === '1') return;
  mini.dataset.plotBound = '1';
  mini.style.cursor = 'pointer';
  mini.addEventListener('click', () => applyRoute('plots', null, true));
  mini.addEventListener('keydown', event => {
    if (event.key === 'Enter' || event.key === ' ') {
      event.preventDefault();
      applyRoute('plots', null, true);
    }
  });
  mini.setAttribute('tabindex', '0');
  mini.setAttribute('role', 'button');
  mini.setAttribute('aria-label', 'Open Plots');
}
if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', () => { restoreRoute(); bindSidebarPlot(); });
else { restoreRoute(); bindSidebarPlot(); }
setTimeout(() => { restoreRoute(); bindSidebarPlot(); }, 40);
"""

SEARCH_JS = r"""
const SEARCH_ENTRIES = [
  { label: 'Overview', tab: 'overview', keywords: 'dashboard health metrics loss trend', hint: 'Monitor' },
  { label: 'Playground', tab: 'playground', keywords: 'prompt predict branches paths', hint: 'Monitor' },
  { label: 'Control', tab: 'control', keywords: 'pause save milestone cpu memory', hint: 'Monitor' },
  { label: 'Model summary', tab: 'model', target: 'model_summary', keywords: 'architecture parameters layers nested table', hint: 'Model' },
  { label: 'Loss plot', tab: 'plots', target: 'loss_plot', keywords: 'loss zoom hover milestones', hint: 'Plots' },
  { label: 'Learning rate plot', tab: 'plots', target: 'lr_plot', keywords: 'lr schedule onecycle zoom', hint: 'Plots' },
  { label: 'Semantic accuracy plot', tab: 'plots', target: 'semantic_plot', keywords: 'semantic accuracy milestones zoom', hint: 'Plots' },
  { label: 'Semantic checks', tab: 'semantic', keywords: 'clauses true false unknown ontology', hint: 'Data' },
  { label: 'Examples', tab: 'examples', keywords: 'generated samples branches', hint: 'Data' },
  { label: 'Random ontology tests', tab: 'random', keywords: 'random sequences cloze generation ontology', hint: 'Data' },
  { label: 'Config', tab: 'config', target: 'config', keywords: 'configuration hyperparameters settings', hint: 'Model' },
  { label: 'Saved results', tab: 'saved', target: 'saved', keywords: 'saved predictions', hint: 'Data' },
  { label: 'Latent Atlas', tab: 'atlas', atlasSub: 'objects', keywords: 'internals objects planes', hint: 'Interpret' },
  { label: 'Geometry of meaning', tab: 'atlas', atlasSub: 'geometry', keywords: 'pca situs graph concepts', hint: 'Latent Atlas' },
  { label: 'Objects ↔ internals', tab: 'atlas', atlasSub: 'objects', keywords: 'identity token pca nearest', hint: 'Latent Atlas' },
  { label: 'World-model lab', tab: 'atlas', atlasSub: 'world', keywords: 'neighbors ontology world model probes graph', hint: 'Latent Atlas' },
  { label: 'Adjacency matrices', tab: 'atlas', atlasSub: 'world', target: 'atlas-card-adjacency', keywords: 'adjacency matrix graph residual mlp neuron activation model predictive power', hint: 'Latent Atlas · World-model lab' },
  { label: 'Internal graph extraction', tab: 'atlas', atlasSub: 'world', target: 'atlas-card-internal-graph', keywords: 'internal graph knn concept vectors ontology reconstruction', hint: 'Latent Atlas · World-model lab' },
  { label: 'Relation probe lab', tab: 'atlas', atlasSub: 'world', target: 'atlas-card-relation-probes', keywords: 'probe linear nonlinear parent depth can has property confusion', hint: 'Latent Atlas · World-model lab' },
  { label: 'Ontology reconstruction', tab: 'atlas', atlasSub: 'world', target: 'atlas-card-reconstruction', keywords: 'reconstruct ontology model only inferred parent graph', hint: 'Latent Atlas · World-model lab' },
  { label: 'Counterfactual relation matrix', tab: 'atlas', atlasSub: 'world', target: 'atlas-card-relation-matrix', keywords: 'relation matrix counterfactual next token parent prediction', hint: 'Latent Atlas · World-model lab' },
  { label: 'Behavior & surgery', tab: 'atlas', atlasSub: 'interventions', keywords: 'behavior surgery ablation questions', hint: 'Latent Atlas' },
  { label: 'Arrows: ontology → internals', tab: 'atlas', atlasSub: 'arrows', keywords: 'bipartite sankey quiver layer fan attribution arrows', hint: 'Latent Atlas' },
  { label: 'Residual trajectories', tab: 'atlas', atlasSub: 'trajectories', keywords: 'residual stream trajectory token path', hint: 'Latent Atlas' },
  { label: 'Heads & FFN', tab: 'atlas', atlasSub: 'circuits', keywords: 'attention heads ffn cka logit lens rollout', hint: 'Latent Atlas' },
  { label: 'Logit lens', tab: 'atlas', atlasSub: 'circuits', target: 'atlas-lens', keywords: 'logit lens probability token unembedding', hint: 'Latent Atlas · Heads & FFN' },
  { label: 'Evidence: where is cat an animal?', tab: 'atlas', atlasSub: 'evidence', keywords: 'steering probe cka chain attribution tuned lens', hint: 'Latent Atlas' },
  { label: 'Raw Atlas data', tab: 'atlas', atlasSub: 'raw', keywords: 'json download export raw arrays', hint: 'Latent Atlas' },
  { label: 'Live prediction trace', tab: 'atlas', atlasSub: 'live', keywords: 'trace residual attention logit lens', hint: 'Latent Atlas' },
  { label: 'Grid topology', tab: 'grid', keywords: 'grid pushforward persistence barcode landscape movement layers', hint: 'Interpret' },
  { label: 'Braid analysis', tab: 'braids', keywords: 'braid token movement time layers pca strands crossings trajectory', hint: 'Interpret' },
  { label: 'Prolog programs & answers', tab: 'prolog', keywords: 'prolog kante pfad logic consistent execute predict horn clauses reasoning depth', hint: 'Interpret' },
  { label: 'Braid 3-D plot', tab: 'braids', target: 'braid-3d', keywords: 'braid 3d pca layer time strands', hint: 'Braid analysis' },
  { label: 'Braid 2-D plot', tab: 'braids', target: 'braid-2d', keywords: 'braid 2d pc1 time crossings', hint: 'Braid analysis' },
  { label: 'Grid movement', tab: 'grid', target: 'grid-results', keywords: 'movement trajectories arrows layers points', hint: 'Grid topology' },
  { label: 'Milestones', tab: 'milestones', target: 'milestone-narrative', keywords: 'milestone compare snapshots A B drivers triggers', hint: 'Interpret' },
  { label: 'Playground prediction', tab: 'playground', target: 'custom-output', keywords: 'playground predict branches paths completion', hint: 'Monitor' }
];

function searchEsc(value) {
  return String(value == null ? '' : value).replace(/[&<>"']/g, ch => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
  }[ch]));
}
function searchTabExists(tab) {
  return !!document.querySelector('.tab-button[data-tab="' + tab + '"]');
}
function searchResults(query) {
  const tokens = String(query || '').toLowerCase().split(/\s+/).filter(Boolean);
  if (!tokens.length) return [];
  return SEARCH_ENTRIES
    .filter(item => searchTabExists(item.tab))
    .map(item => {
      const haystack = (item.label + ' ' + item.keywords + ' ' + (item.hint || '')).toLowerCase();
      let score = 0;
      tokens.forEach(token => {
        if (item.label.toLowerCase().includes(token)) score += 8;
        if (haystack.includes(token)) score += 3;
      });
      return { item, score };
    })
    .filter(entry => entry.score > 0)
    .sort((a, b) => b.score - a.score || a.item.label.localeCompare(b.item.label))
    .slice(0, 10)
    .map(entry => entry.item);
}
function focusSearchTarget(targetId) {
  if (!targetId) return;
  let attempts = 0;
  const find = () => {
    const target = document.getElementById(targetId);
    if (target) {
      target.scrollIntoView({ behavior: 'smooth', block: 'center' });
      target.classList.add('search-focus');
      setTimeout(() => target.classList.remove('search-focus'), 2600);
      return;
    }
    if (attempts++ < 35) setTimeout(find, 100);
  };
  find();
}
function openSearchResult(item) {
  const input = document.getElementById('global-search');
  const results = document.getElementById('global-search-results');
  if (results) results.style.display = 'none';
  if (input) input.blur();
  applyRoute(item.tab, item.atlasSub || null, true);
  focusSearchTarget(item.target);
}
function setupGlobalSearch() {
  const input = document.getElementById('global-search');
  const results = document.getElementById('global-search-results');
  if (!input || !results || input.dataset.bound === '1') return;
  input.dataset.bound = '1';
  let items = [];
  let active = -1;
  function render() {
    if (!items.length) { results.style.display = 'none'; results.innerHTML = ''; return; }
    results.innerHTML = items.map((item, index) =>
      '<button type="button" class="search-result' + (index === active ? ' active' : '') + '" data-search-index="' + index + '">' +
      '<span class="search-result-label">' + searchEsc(item.label) + '</span>' +
      '<span class="search-result-hint">' + searchEsc(item.hint || '') + '</span>' +
      '</button>'
    ).join('');
    results.style.display = 'block';
    results.querySelectorAll('.search-result').forEach(button => {
      button.addEventListener('click', () => openSearchResult(items[Number(button.dataset.searchIndex)]));
    });
  }
  function update() {
    items = searchResults(input.value);
    active = items.length ? 0 : -1;
    render();
  }
  input.addEventListener('input', update);
  input.addEventListener('focus', update);
  input.addEventListener('keydown', event => {
    if (event.key === 'ArrowDown' && items.length) {
      active = (active + 1) % items.length; render(); event.preventDefault();
    } else if (event.key === 'ArrowUp' && items.length) {
      active = (active - 1 + items.length) % items.length; render(); event.preventDefault();
    } else if (event.key === 'Enter' && active >= 0 && items[active]) {
      openSearchResult(items[active]); event.preventDefault();
    } else if (event.key === 'Escape') {
      results.style.display = 'none'; input.blur();
    }
  });
  document.addEventListener('click', event => {
    if (!results.contains(event.target) && event.target !== input) results.style.display = 'none';
  });
  document.addEventListener('keydown', event => {
    if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'k') {
      event.preventDefault(); input.focus(); input.select(); update();
    }
  });
}
if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', setupGlobalSearch);
else setupGlobalSearch();
setTimeout(setupGlobalSearch, 60);
"""

WEB_JS = """
const cache = {};
async function tick() {
  try {
    const res = await fetch('/state', { cache: 'no-store' });
    const data = await res.json();
    const pageVersion = window.__WORLLM_VERSION__ || '';
    const pageGuid = window.__WORLLM_SERVER_GUID__ || '';
    const versionChanged = !!(data.version && pageVersion && data.version !== pageVersion);
    const guidChanged = !!(data.server_guid && pageGuid && data.server_guid !== pageGuid);
    if (versionChanged || guidChanged) {
      if (data.ready === false || data.server_verified === false) {
        setTimeout(tick, 500);
        return;
      }
      location.reload();
      return;
    }
    for (const [id, html] of Object.entries(data.sections || {})) {
      if (cache[id] === html) continue;
      const el = document.getElementById(id);
      if (el) { el.innerHTML = html; cache[id] = html; }
    }
    if (window.initInteractiveCharts) window.initInteractiveCharts();
    if (data.live) setTimeout(tick, 1000);
  } catch (err) {
    setTimeout(tick, 2000);
  }
}
tick();
async function refreshCurrent() {
  const btn = document.getElementById('refresh-button');
  const status = document.getElementById('refresh-status');
  if (!btn) return;
  btn.disabled = true;
  btn.textContent = 'Updating...';
  if (status) status.textContent = 'regenerating examples and semantic checks from the live model ...';
  try {
    const res = await fetch('/refresh', { cache: 'no-store' });
    const data = await res.json();
    if (data.error) {
      if (status) status.textContent = data.error;
    } else {
      for (const [id, html] of Object.entries(data.sections || {})) {
        const el = document.getElementById(id);
        if (el) { el.innerHTML = html; cache[id] = html; }
      }
      if (window.initInteractiveCharts) window.initInteractiveCharts();
      if (status) status.textContent = 'updated at ' + new Date().toLocaleTimeString();
    }
  } catch (err) {
    if (status) status.textContent = 'update failed';
  } finally {
    btn.disabled = false;
    btn.textContent = 'Update now';
  }
}
const refreshButton = document.getElementById('refresh-button');
if (refreshButton) refreshButton.addEventListener('click', refreshCurrent);
"""


CHART_JS = r"""
function initInteractiveCharts(root) {
  (root || document).querySelectorAll('.chart-interactive').forEach(box => {
    if (box.dataset.chartBound === '1') return;
    const svg = box.querySelector('svg.chart');
    if (!svg) return;
    const original = (svg.getAttribute('viewBox') || '').split(/\s+/).map(Number);
    if (original.length !== 4 || original.some(value => Number.isNaN(value))) return;
    box.dataset.chartBound = '1';
    const [ox, oy, ow, oh] = original;
    const reset = box.querySelector('.chart-reset');
    svg.setAttribute('tabindex', '0');
    svg.setAttribute('aria-label', 'interactive chart: wheel to zoom, drag to pan, R to reset');
    let dragging = false, lastX = 0, lastY = 0;
    function resetView() {
      svg.setAttribute('viewBox', original.join(' '));
      box.classList.remove('dragging');
    }
    function zoomAt(event, factor) {
      const rect = svg.getBoundingClientRect();
      if (!rect.width || !rect.height) return;
      const vb = svg.viewBox.baseVal;
      const px = Math.min(1, Math.max(0, (event.clientX - rect.left) / rect.width));
      const py = Math.min(1, Math.max(0, (event.clientY - rect.top) / rect.height));
      const mx = vb.x + px * vb.width;
      const my = vb.y + py * vb.height;
      const nw = Math.min(ow, Math.max(ow * 0.025, vb.width * factor));
      const nh = Math.min(oh, Math.max(oh * 0.025, vb.height * factor));
      svg.setAttribute('viewBox', (mx - px * nw) + ' ' + (my - py * nh) + ' ' + nw + ' ' + nh);
    }
    if (reset) reset.addEventListener('click', resetView);
    svg.addEventListener('keydown', event => {
      if (event.key === 'r' || event.key === 'R' || event.key === '0' || event.key === 'Escape') {
        resetView();
        event.preventDefault();
      }
    });
    svg.addEventListener('wheel', event => {
      event.preventDefault();
      zoomAt(event, event.deltaY < 0 ? 0.82 : 1.22);
    }, { passive: false });
    svg.addEventListener('pointerdown', event => {
      if (event.button !== 0) return;
      dragging = true;
      lastX = event.clientX;
      lastY = event.clientY;
      box.classList.add('dragging');
      try { svg.setPointerCapture(event.pointerId); } catch (err) {}
    });
    svg.addEventListener('pointermove', event => {
      if (!dragging) return;
      const rect = svg.getBoundingClientRect();
      if (!rect.width || !rect.height) return;
      const vb = svg.viewBox.baseVal;
      const dx = (event.clientX - lastX) / rect.width * vb.width;
      const dy = (event.clientY - lastY) / rect.height * vb.height;
      svg.setAttribute('viewBox', (vb.x - dx) + ' ' + (vb.y - dy) + ' ' + vb.width + ' ' + vb.height);
      lastX = event.clientX;
      lastY = event.clientY;
    });
    function endDrag(event) {
      dragging = false;
      box.classList.remove('dragging');
      try { svg.releasePointerCapture(event.pointerId); } catch (err) {}
    }
    svg.addEventListener('pointerup', endDrag);
    svg.addEventListener('pointercancel', endDrag);
    svg.addEventListener('dblclick', resetView);
  });
}
window.initInteractiveCharts = initInteractiveCharts;
document.addEventListener('DOMContentLoaded', () => initInteractiveCharts());
setTimeout(() => initInteractiveCharts(), 80);
"""

PLAYGROUND_HTML = """ 
<div class="playground-grid">
  <div class="panel">
    <h2>prompt</h2>
    <div class="custom-form">
      <input id="custom-prompt" type="text" placeholder="e.g. a cat is a" autocomplete="off">
      <div id="quick-prompts" class="quick-prompts">
        <span>try:</span><span class="muted">loading ontology prompts …</span>
      </div>
      <div class="custom-controls">
        <label>temperature <input id="custom-temp" type="number" step="0.1" min="0" max="2" value="0.7"></label>
        <label>max words <input id="custom-max" type="number" min="1" max="64" value="30"></label>
        <label class="check"><input id="custom-auto" type="checkbox" checked> auto-refresh from live model</label>
        <button id="custom-run" class="primary">Predict</button>
      </div>
      <div class="save-row">
        <input id="custom-name" type="text" placeholder="name this result" autocomplete="off">
        <button id="custom-save" class="ghost">Save result</button>
        <span id="save-status" class="muted"></span>
      </div>
      <div id="custom-status" class="muted">live model snapshot · auto-refresh every 3s</div>
      <div class="muted">A prediction is correct only if every clause is true and the sentence ends with a dot.</div>
    </div>
  </div>
  <div class="panel">
    <h2>prediction</h2>
    <div id="custom-output" class="custom-output">
      <div class="muted">Enter a prompt and press Predict. The prediction refreshes while training continues.</div>
    </div>
  </div>
</div>
<div class="panel" style="margin-top:16px">
  <h2>residual stream monitor</h2>
  <div id="custom-trace" class="custom-trace">
    <div class="muted">Run a prediction to watch the last-position residual stream at every layer, for every generated token.</div>
  </div>
</div>
"""

PLAYGROUND_JS = """
function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, ch => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
  }[ch]));
}
let playgroundBusy = false;
let lastPlaygroundResult = null;
function renderBranches(nodes, level) {
  if (!nodes || !nodes.length) return '';
  const depth = level || 0;
  return '<div class="branch-children' + (depth ? ' nested' : '') + '">' +
    nodes.map(node => {
      const p = Number(node.p || 0);
      const width = Math.max(1, Math.min(100, p * 100));
      return '<div class="branch-node">' +
        '<div class="branch-head"><span class="branch-token">' + escapeHtml(node.token) + '</span>' +
        '<span class="branch-prob">' + (p * 100).toFixed(1) + '%</span></div>' +
        '<div class="branch-bar"><i style="width:' + width.toFixed(1) + '%"></i></div>' +
        (node.children && node.children.length ? renderBranches(node.children, depth + 1) : '') +
        '</div>';
    }).join('') + '</div>';
}
async function runPlayground() {
  if (playgroundBusy) return;
  const promptEl = document.getElementById('custom-prompt');
  const outEl = document.getElementById('custom-output');
  const statusEl = document.getElementById('custom-status');
  if (!promptEl || !outEl || !statusEl) return;
  const prompt = promptEl.value.trim();
  if (!prompt) {
    outEl.innerHTML = '<div class="muted">Enter a prompt to see a prediction.</div>';
    const traceReset = document.getElementById('custom-trace');
    if (traceReset) traceReset.innerHTML = '<div class="muted">Run a prediction to watch the last-position residual stream at every layer.</div>';
    statusEl.textContent = 'live model snapshot · auto-refresh every 3s';
    return;
  }
  playgroundBusy = true;
  lastPlaygroundResult = null;
  statusEl.textContent = 'generating from the live model ...';
  try {
    const params = new URLSearchParams({
      prompt: prompt,
      max_words: document.getElementById('custom-max').value,
      temperature: document.getElementById('custom-temp').value,
      trace: '1'
    });
    const res = await fetch('/predict?' + params.toString(), { cache: 'no-store' });
    const data = await res.json();
    if (data.error) {
      outEl.innerHTML = '<div class="muted">' + escapeHtml(data.error) + '</div>';
    } else {
      lastPlaygroundResult = data;
      const overall = data.verdict === 'correct'
        ? '<span class="badge ok">correct</span>'
        : data.verdict === 'conditional'
          ? '<span class="badge warn">conditional</span>'
          : data.verdict === 'unknown'
            ? '<span class="badge unknown">unknown</span>'
            : '<span class="badge bad">wrong</span>';
      const rows = (data.clauses || []).map(item => {
        const ok = item.status === 'true'
          ? '<span class="badge ok">true</span>'
          : item.status === 'false'
            ? '<span class="badge bad">false</span>'
            : '<span class="badge unknown">unknown</span>';
        return '<tr><td>' + ok + '</td><td><code>' + escapeHtml(item.clause) +
               '</code></td><td class="rule">' + escapeHtml(item.rule) + '</td></tr>';
      }).join('');
      outEl.innerHTML =
        '<div class="custom-line"><code>' + escapeHtml(data.prompt) + '</code>' +
        ' <b>' + escapeHtml(data.continuation) + '</b></div>' +
        '<div>' + overall + ' <span class="muted">' + (data.check_only ? 'complete sentence check · no extra words generated' : data.words + ' generated words') + '</span></div>' +
        '<table class="data"><thead><tr><th>check</th><th>clause</th><th>rule</th>' +
        '</tr></thead><tbody>' +
        (rows || '<tr><td colspan="3" class="muted">no checkable clause</td></tr>') +
        '</tbody></table>' +
        (data.check_only
          ? '<div class="branch-title">complete sentence check</div><div class="branch-caption">The prompt already ends with a sentence marker, so the checker evaluates it directly and no extra word is generated.</div>'
          : '<div class="branch-title">top 5 next-word paths</div>' +
            '<div class="branch-caption">Each card is a word the model could choose next. The bar is its conditional probability; indentation shows a second word after that branch. This is the local branching tree, not a sampled sentence.</div>' +
            '<div class="branch-tree">' + renderBranches(data.branches || [], 0) + '</div>');
      const traceEl = document.getElementById('custom-trace');
      if (traceEl && window.Atlas && data.trace) {
        traceEl.innerHTML = '';
        window.Atlas.renderTrace(data.trace, traceEl, true);
      }
    }
    statusEl.textContent = 'live model snapshot · last update ' + new Date().toLocaleTimeString();
  } catch (err) {
    outEl.innerHTML = '<div class="muted">prediction failed: ' + escapeHtml(String(err)) + '</div>';
    statusEl.textContent = 'prediction failed';
  } finally {
    playgroundBusy = false;
  }
}
const playgroundAuto = document.getElementById('custom-auto');
let playgroundTimer = null;
function schedulePlayground() {
  if (playgroundTimer) clearInterval(playgroundTimer);
  playgroundTimer = null;
  if (playgroundAuto && playgroundAuto.checked) {
    playgroundTimer = setInterval(runPlayground, 3000);
  }
}
const playgroundRun = document.getElementById('custom-run');
const playgroundPrompt = document.getElementById('custom-prompt');
if (playgroundRun) playgroundRun.addEventListener('click', runPlayground);
if (playgroundPrompt) {
  playgroundPrompt.addEventListener('keydown', e => {
    if (e.key === 'Enter') runPlayground();
  });
}
if (playgroundAuto) playgroundAuto.addEventListener('change', schedulePlayground);

async function savePlaygroundResult() {
  const statusEl = document.getElementById('save-status');
  const nameEl = document.getElementById('custom-name');
  const btn = document.getElementById('custom-save');
  if (!lastPlaygroundResult) {
    if (statusEl) statusEl.textContent = 'run a prediction first';
    return;
  }
  const name = (nameEl && nameEl.value.trim()) || 'unnamed';
  if (btn) { btn.disabled = true; btn.textContent = 'Saving...'; }
  try {
    const res = await fetch('/save_prediction', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name: name, result: lastPlaygroundResult })
    });
    const data = await res.json();
    if (data.error) {
      if (statusEl) statusEl.textContent = data.error;
    } else {
      for (const [id, html] of Object.entries(data.sections || {})) {
        const el = document.getElementById(id);
        if (el) el.innerHTML = html;
      }
      if (window.initInteractiveCharts) window.initInteractiveCharts();
      if (statusEl) statusEl.textContent = 'saved as ' + name;
    }
  } catch (err) {
    if (statusEl) statusEl.textContent = 'save failed';
  } finally {
    if (btn) { btn.disabled = false; btn.textContent = 'Save result'; }
  }
}
const saveButton = document.getElementById('custom-save');
if (saveButton) saveButton.addEventListener('click', savePlaygroundResult);

function bindQuickPrompts() {
  document.querySelectorAll('#quick-prompts .ghost').forEach(btn => {
    btn.addEventListener('click', () => {
      if (playgroundPrompt) {
        playgroundPrompt.value = btn.dataset.prompt || '';
        runPlayground();
      }
    });
  });
}
async function loadQuickPrompts() {
  const host = document.getElementById('quick-prompts');
  if (!host) return;
  try {
    const res = await fetch('/ontology_prompts?limit=12', { cache: 'no-store' });
    const data = await res.json();
    const prompts = data.prompts || [];
    if (!prompts.length) throw new Error(data.error || 'no ontology prompts');
    const quickLabel = prompt => {
      const queryIndex = prompt.lastIndexOf('?-');
      const raw = queryIndex >= 0 ? prompt.slice(queryIndex).trim() : prompt;
      return raw.length > 72 ? raw.slice(0, 69) + '…' : raw;
    };
    host.innerHTML = '<span>try:</span>' + prompts.map(prompt =>
      '<button class="ghost" title="' + escapeHtml(prompt) + '" data-prompt="' + escapeHtml(prompt) + '">' + escapeHtml(quickLabel(prompt)) + '</button>'
    ).join('');
    bindQuickPrompts();
  } catch (err) {
    host.innerHTML = '<span>try:</span><span class="muted">enter a prompt from the ontology</span>';
  }
}
loadQuickPrompts();
schedulePlayground();
"""


ATLAS_CSS = r"""
/* ------------------------------------------------------------------ */
/* Latent Atlas                                                        */
/* ------------------------------------------------------------------ */
.atlas-toolbar { display:flex; justify-content:space-between; align-items:flex-end; gap:16px; flex-wrap:wrap; margin-bottom:6px; }
.atlas-title { font-size:20px; font-weight:800; letter-spacing:-.03em; color:#f8fafc; }
.atlas-sub { margin-top:4px; color:var(--muted); font-size:12px; line-height:1.5; max-width:820px; }
.atlas-actions { display:flex; gap:8px; flex-wrap:wrap; }
.atlas-kpis { display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:10px; margin:16px 0 4px; }
.atlas-kpi { padding:12px 14px; border:1px solid var(--line); border-radius:13px; background:rgba(2,6,23,.55); }
.atlas-kpi .k { font-size:9px; letter-spacing:.14em; text-transform:uppercase; color:var(--muted); }
.atlas-kpi .v { margin-top:3px; font-size:19px; font-weight:800; color:#f8fafc; font-variant-numeric:tabular-nums; }
.atlas-kpi .s { margin-top:2px; font-size:11px; color:var(--dim); }
.atlas-subtabs { display:flex; gap:6px; flex-wrap:wrap; margin:18px 0 18px; padding-bottom:12px; border-bottom:1px solid var(--line); }
.atlas-subtab { border:1px solid transparent; background:transparent; color:#94a3b8; font:inherit; font-size:12px; font-weight:700; padding:7px 12px; border-radius:999px; cursor:pointer; }
.atlas-subtab:hover { color:#e2e8f0; background:rgba(56,189,248,.07); }
.atlas-subtab.active { color:#f8fafc; border-color:rgba(56,189,248,.32); background:linear-gradient(90deg,rgba(56,189,248,.16),rgba(167,139,250,.1)); }
.atlas-pane { display:none; }
.atlas-pane.active { display:block; animation:fade .18s ease; }
.atlas-grid { display:grid; gap:16px; margin-bottom:16px; }
.atlas-grid.two { grid-template-columns:minmax(0,1.05fr) minmax(0,.95fr); }
.atlas-grid.even { grid-template-columns:minmax(0,1fr) minmax(0,1fr); }
.atlas-card { background:linear-gradient(180deg,rgba(15,23,42,.94),rgba(8,14,26,.94)); border:1px solid var(--line); border-radius:16px; padding:16px 16px 14px; min-width:0; overflow:hidden; }
.atlas-card.wide { grid-column:1 / -1; }
.atlas-card h3 { margin:0 0 4px; font-size:12px; letter-spacing:.08em; text-transform:uppercase; color:#93c5fd; }
.atlas-caption { color:var(--muted); font-size:11.5px; line-height:1.55; margin:2px 0 10px; }
.atlas-caption b { color:#e2e8f0; }
.atlas-controls { display:flex; align-items:center; gap:10px; flex-wrap:wrap; margin:8px 0 10px; }
.atlas-controls label { display:flex; align-items:center; gap:6px; font-size:10px; letter-spacing:.06em; text-transform:uppercase; color:var(--muted); }
.atlas-controls select, .atlas-controls input[type=text], .atlas-controls input[type=number], .atlas-controls input[type=range] {
  background:rgba(2,6,23,.85); border:1px solid var(--line-2); color:#e2e8f0; border-radius:8px;
  padding:6px 8px; font:inherit; font-size:11px; max-width:220px;
}
.atlas-controls input[type=range] { padding:0; width:130px; accent-color:#38bdf8; }
.atlas-controls select:focus, .atlas-controls input:focus { outline:1px solid #38bdf8; }
.atlas-controls .check { text-transform:none; letter-spacing:0; font-size:11px; }
.atlas-canvas { width:100%; display:block; border-radius:12px; background:radial-gradient(120% 120% at 50% 0%,#0d1830 0%,#070d18 62%,#050a12 100%); cursor:grab; touch-action:none; }
.atlas-canvas:active { cursor:grabbing; }
.atlas-canvas.heat { cursor:crosshair; }
.atlas-legend { display:flex; flex-wrap:wrap; gap:12px; margin-top:8px; font-size:10px; color:var(--muted); }
.atlas-legend span { display:inline-flex; align-items:center; gap:5px; }
.atlas-legend i { width:9px; height:9px; border-radius:3px; display:inline-block; }
.atlas-table { width:100%; border-collapse:collapse; font-size:11px; }
.atlas-table th { text-align:left; color:var(--dim); font-weight:700; font-size:9px; letter-spacing:.09em; text-transform:uppercase; padding:6px 6px; border-bottom:1px solid var(--line); }
.atlas-table td { padding:6px 6px; border-bottom:1px solid rgba(30,41,59,.6); color:#cbd5e1; vertical-align:top; }
.atlas-table tr:last-child td { border-bottom:0; }
.atlas-table td.num { text-align:right; font-variant-numeric:tabular-nums; color:#e2e8f0; }
.atlas-table .good { color:#34d399; } .atlas-table .warn { color:#fbbf24; } .atlas-table .bad { color:#fb7185; }
.lens-table td { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; transition: filter .15s ease; }
.lens-table td:hover { filter: brightness(1.18); }
.lens-legend { display:flex; align-items:center; gap:6px; flex-wrap:wrap; margin-top:9px; font-family:var(--mono); font-size:8.5px; color:var(--muted); }
.lens-legend span:first-child { margin-right:4px; color:#cbd5e1; }
.lens-swatch { display:inline-block; width:22px; height:8px; border-radius:999px; border:1px solid rgba(148,163,184,.2); }
.lens-swatch.low { background:hsl(205 72% 17%); }
.lens-swatch.high { background:hsl(40 90% 71%); }
.atlas-metrics { display:grid; grid-template-columns:repeat(auto-fit,minmax(130px,1fr)); gap:8px; margin:10px 0; }
.atlas-metric { border:1px solid var(--line); border-radius:11px; padding:10px; background:rgba(2,6,23,.5); }
.atlas-metric .k { font-size:9px; text-transform:uppercase; letter-spacing:.1em; color:var(--dim); }
.atlas-metric .v { margin-top:3px; font-size:16px; font-weight:800; color:#f8fafc; font-variant-numeric:tabular-nums; }
.atlas-metric .s { font-size:10px; color:var(--muted); margin-top:2px; }
.atlas-note { border-left:2px solid #38bdf8; padding:8px 11px; background:rgba(56,189,248,.055); border-radius:0 9px 9px 0; color:#bae6fd; font-size:11.5px; line-height:1.55; margin:10px 0; }
.atlas-note.warn { border-color:#fbbf24; background:rgba(251,191,36,.06); color:#fde68a; }
.atlas-graph-scroll { overflow:auto; border-radius:12px; border:1px solid rgba(30,41,59,.6); background:rgba(2,6,23,.35); padding:4px; }
.atlas-graph-scroll svg { display:block; min-width:100%; }
.atlas-node { cursor:pointer; }
.atlas-node circle { transition:r .15s ease, fill .15s ease; }
.atlas-node:hover circle { r:9; }
.rel-probe-list { display:grid; gap:11px; margin-top:10px; }
.rel-probe-card { border:1px solid rgba(148,163,184,.15); border-radius:12px; padding:13px 14px; background:rgba(2,6,23,.36); }
.rel-probe-head { display:flex; justify-content:space-between; align-items:flex-start; gap:12px; flex-wrap:wrap; }
.rel-probe-head b { display:block; font-size:13px; color:#f8fafc; }
.rel-probe-head span { display:block; margin-top:3px; font-size:11px; color:var(--muted); }
.rel-probe-verdict { font-family:var(--mono); font-size:8.5px; letter-spacing:.08em; text-transform:uppercase; padding:3px 8px; border-radius:999px; border:1px solid rgba(148,163,184,.22); color:#94a3b8; }
.rel-probe-verdict.good { color:#86efac; border-color:rgba(74,222,128,.35); background:rgba(34,197,94,.07); }
.rel-probe-verdict.bad { color:#fda4af; border-color:rgba(251,113,133,.35); background:rgba(244,63,94,.06); }
.rel-probe-stats { display:grid; grid-template-columns:repeat(3,minmax(90px,1fr)); gap:8px; margin:11px 0; }
.rel-probe-stats > div { padding:8px 10px; border:1px solid rgba(148,163,184,.12); border-radius:9px; background:rgba(15,23,42,.45); }
.rel-probe-stats span { display:block; font-family:var(--mono); font-size:8px; letter-spacing:.09em; text-transform:uppercase; color:var(--muted); }
.rel-probe-stats b { display:block; margin-top:2px; font-size:17px; color:#f8fafc; }
.rel-probe-stats small { font-family:var(--mono); font-size:8px; color:#7dd3fc; }
.rel-probe-text { margin:5px 0; font-size:12px; line-height:1.55; color:#cbd5e1; }
.rel-probe-summary { margin:8px 0 0; padding:8px 10px; border-left:2px solid #38bdf8; background:rgba(56,189,248,.055); font-size:11.5px; line-height:1.55; color:#e2e8f0; }
.rel-probe-details { margin-top:7px; font-size:10.5px; color:var(--muted); }
.rel-probe-details summary { cursor:pointer; color:#7dd3fc; font-family:var(--mono); font-size:9px; letter-spacing:.06em; }
.probe-score { display:flex; align-items:baseline; gap:9px; margin:4px 0 3px; }
.probe-score b { font-size:22px; color:#f8fafc; }
.probe-score span { font-size:10px; color:var(--muted); }
.probe-meta { font-family:var(--mono); font-size:8.5px; color:#7dd3fc; }
.random-controls { display:flex; flex-wrap:wrap; align-items:end; gap:10px; margin:14px 0; }
.random-controls label { display:flex; flex-direction:column; gap:4px; font-family:var(--mono); font-size:8.5px; letter-spacing:.08em; text-transform:uppercase; color:var(--muted); }
.random-controls input, .random-controls select { min-width:82px; }
.random-summary { display:grid; grid-template-columns:repeat(4,minmax(100px,1fr)); gap:8px; margin-bottom:12px; }
.random-stat { padding:10px 12px; border:1px solid rgba(148,163,184,.15); border-radius:10px; background:rgba(2,6,23,.38); }
.random-stat span { display:block; font-family:var(--mono); font-size:8px; letter-spacing:.1em; text-transform:uppercase; color:var(--muted); }
.random-stat b { display:block; margin-top:3px; font-size:18px; color:#f8fafc; }
.random-table td { vertical-align:top; }
.random-target-valid { display:inline-block; margin-top:4px; font-family:var(--mono); font-size:7.5px; letter-spacing:.08em; text-transform:uppercase; color:#86efac; }
.random-table details summary { cursor:pointer; color:#7dd3fc; font-family:var(--mono); font-size:8.5px; }
.random-table details[open] { max-width:340px; color:var(--muted); font-size:10px; line-height:1.45; }
.random-table code { font-size:10.5px; }
.atlas-badge.valid { border-color:rgba(74,222,128,.35); color:#86efac; }
@media (max-width: 720px) { .random-summary { grid-template-columns:1fr 1fr; } }
.grid-intro { max-width: 980px; margin-bottom: 14px; font-size: 12.5px; line-height: 1.65; color: #cbd5e1; }
.grid-controls { display: grid; grid-template-columns: minmax(260px, 1.5fr) repeat(4, minmax(110px, .7fr)) minmax(150px, .8fr); gap: 10px; align-items: end; margin-bottom: 16px; }
.grid-field { min-width: 0; }
.grid-field-wide { grid-column: span 1; }
.grid-label { display:block; margin-bottom:5px; font-family:var(--mono); font-size:8.5px; letter-spacing:.1em; text-transform:uppercase; color:var(--muted); }
.grid-checks { display:flex; flex-wrap:wrap; gap:5px; }
.grid-check { display:inline-flex; align-items:center; gap:5px; padding:5px 8px; border:1px solid rgba(148,163,184,.18); border-radius:8px; background:rgba(2,6,23,.4); font-size:10px; color:#cbd5e1; cursor:pointer; }
.grid-check input { accent-color:#38bdf8; }
.grid-dim-row { display:flex; gap:5px; }
.grid-dim-row select { min-width:0; width:100%; }
.grid-run-field { display:flex; align-items:center; gap:8px; flex-wrap:wrap; }
.grid-results { display:grid; gap:16px; }
.grid-compare-note { font-size:11.5px; line-height:1.5; color:var(--muted); padding:9px 11px; border:1px solid rgba(148,163,184,.12); border-radius:9px; background:rgba(2,6,23,.3); }
.grid-motion-card { border:1px solid rgba(56,189,248,.22); border-radius:13px; background:linear-gradient(165deg,rgba(15,23,42,.9),rgba(8,14,26,.65)); padding:13px; margin-bottom:14px; }
.grid-motion-head { display:flex; justify-content:space-between; gap:10px; align-items:flex-start; flex-wrap:wrap; margin-bottom:8px; }
.grid-motion-head b { display:block; color:#f8fafc; font-size:13px; }
.grid-motion-head span { display:block; margin-top:3px; font-family:var(--mono); font-size:9px; color:#7dd3fc; }
.grid-motion-count { font-family:var(--mono); font-size:9px; color:var(--muted); }
.grid-motion-legend { display:flex; flex-wrap:wrap; gap:8px; margin-top:7px; font-family:var(--mono); font-size:8.5px; color:var(--muted); }
.grid-motion-legend span { display:inline-flex; align-items:center; gap:4px; }
.grid-motion-legend i { display:inline-block; width:16px; height:4px; border-radius:999px; }
.grid-layer-row { display:grid; grid-template-columns:repeat(auto-fit,minmax(360px,1fr)); gap:14px; }
.grid-layer-card { border:1px solid rgba(148,163,184,.15); border-radius:13px; background:linear-gradient(170deg,rgba(15,23,42,.78),rgba(8,14,26,.55)); padding:13px; }
.grid-card-head { display:flex; justify-content:space-between; align-items:flex-start; gap:10px; flex-wrap:wrap; margin-bottom:8px; }
.grid-card-head b { display:block; color:#f8fafc; font-size:12.5px; }
.grid-card-head span { font-family:var(--mono); font-size:9px; color:#7dd3fc; }
.grid-card-kpis { display:flex; gap:8px; flex-wrap:wrap; font-family:var(--mono); font-size:8.5px; color:var(--muted); }
.grid-card-kpis b { color:#e2e8f0; }
.grid-chart-grid { display:grid; grid-template-columns:1fr; gap:7px; margin-top:8px; }
.grid-caption { margin-top:8px; font-size:10.5px; line-height:1.5; color:var(--muted); }
.grid-empty { padding:18px; border:1px dashed rgba(148,163,184,.25); border-radius:12px; color:var(--muted); }
@media (max-width: 1180px) { .grid-controls { grid-template-columns:1fr 1fr; } .grid-field-wide { grid-column:span 2; } }
.arrow-reading .atlas-human { font-size:11.5px; line-height:1.55; color:#cbd5e1; padding:9px 10px; border:1px solid rgba(148,163,184,.13); border-radius:9px; background:rgba(2,6,23,.3); }
.arrow-reading .atlas-human b { color:#e2e8f0; }
.adj-desc { font-size:10px; line-height:1.45; color:var(--muted); margin:2px 0 6px; min-height:28px; }
.atlas-mini-title { margin:0 0 6px; font-family:var(--mono); font-size:9px; letter-spacing:.1em; text-transform:uppercase; color:#94a3b8; text-align:center; }
.atlas-human { font-size:11px; color:var(--muted); line-height:1.6; }
.atlas-human b { color:#e2e8f0; }
.atlas-human code { font-family:var(--mono); font-size:10.5px; color:#67e8f9; background:rgba(56,189,248,.08); padding:1px 4px; border-radius:4px; }
.math { display:inline-block; color:#e2e8f0; }
.math-raw { font-family:var(--mono); font-size:10.5px; color:#7dd3fc; white-space:pre-wrap; border:1px dashed rgba(56,189,248,.25); border-radius:6px; padding:2px 5px; }
.katex-display { margin:.4em 0 !important; }
.atlas-equation { margin-top:8px; padding:8px 10px; border-radius:9px; background:rgba(2,6,23,.5); border:1px solid rgba(30,41,59,.7); overflow-x:auto; font-size:12px; }
.atlas-badge { display:inline-flex; align-items:center; gap:4px; padding:2px 7px; border-radius:999px; border:1px solid rgba(56,189,248,.28); background:rgba(56,189,248,.09); color:#7dd3fc; font-family:var(--mono); font-size:9px; letter-spacing:.05em; white-space:nowrap; }
.atlas-badge.self { border-color:rgba(52,211,153,.38); background:rgba(52,211,153,.1); color:#6ee7b7; }
.atlas-badge.other { border-color:rgba(251,113,133,.38); background:rgba(251,113,133,.1); color:#fda4af; }
.atlas-fingerprint { display:block; width:100%; height:22px; border-radius:5px; background:#020617; }
.atlas-object-row { cursor:pointer; }
.atlas-object-row:hover td { background:rgba(56,189,248,.045); }
.atlas-object-row.selected td { background:rgba(56,189,248,.09); }
.atlas-object-row.selected td:first-child { box-shadow:inset 2px 0 0 #38bdf8; }
.atlas-menu { position:fixed; z-index:99999; min-width:230px; max-width:520px; padding:10px; border-radius:11px; border:1px solid #334155; background:#0b1220; box-shadow:0 18px 50px rgba(0,0,0,.55); display:none; }
.atlas-menu .lbl { font-size:9px; letter-spacing:.12em; text-transform:uppercase; color:#94a3b8; margin-bottom:6px; }
.atlas-menu code { display:block; font-family:var(--mono); font-size:10.5px; color:#7dd3fc; white-space:pre-wrap; word-break:break-word; max-height:180px; overflow:auto; background:#020617; border:1px solid #1e293b; border-radius:7px; padding:8px; margin-bottom:8px; }
.atlas-menu button { border:1px solid #334155; background:#13213a; color:#e2e8f0; border-radius:7px; padding:6px 10px; font:inherit; font-size:11px; cursor:pointer; }
.atlas-menu button:hover { border-color:#38bdf8; color:#fff; }
.atlas-tooltip { position:fixed; z-index:99998; pointer-events:none; max-width:260px; padding:7px 9px; border-radius:8px; border:1px solid #334155; background:rgba(2,6,23,.96); color:#e2e8f0; font-size:10.5px; line-height:1.45; box-shadow:0 10px 30px rgba(0,0,0,.45); display:none; }
.atlas-tooltip b { color:#7dd3fc; }
.atlas-empty { padding:26px; border:1px dashed var(--line-2); border-radius:12px; color:var(--muted); text-align:center; font-size:12px; }
.atlas-loading { display:flex; align-items:center; gap:10px; color:var(--muted); font-size:12px; padding:14px 0; }
.atlas-spinner { width:16px; height:16px; border-radius:50%; border:2px solid rgba(56,189,248,.22); border-top-color:#38bdf8; animation:atlas-spin .7s linear infinite; }
@keyframes atlas-spin { to { transform:rotate(360deg); } }
.atlas-trace-grid { display:grid; grid-template-columns:minmax(0,1.1fr) minmax(0,.9fr); gap:14px; margin-top:10px; }
.atlas-trace-card { border:1px solid var(--line); border-radius:12px; padding:10px; background:rgba(2,6,23,.4); min-width:0; }
.atlas-trace-card h4 { margin:0 0 6px; font-size:10px; letter-spacing:.1em; text-transform:uppercase; color:#93c5fd; }
.atlas-code { font-family:var(--mono); font-size:10px; color:#cbd5e1; white-space:pre-wrap; word-break:break-word; max-height:320px; overflow:auto; background:#020617; border:1px solid #1e293b; border-radius:8px; padding:10px; }
@media (max-width:980px) { .atlas-grid.two, .atlas-grid.even, .atlas-trace-grid { grid-template-columns:1fr; } }

"""

ATLAS_HTML = r"""
<div class="atlas-toolbar">
  <div>
    <div class="atlas-title">From the situs to the residual stream</div>
    <div class="atlas-sub" id="atlas-status">Analyse the current model snapshot to expose how the ontology is represented inside it.</div>
    <div class="atlas-legend" style="margin-top:7px">
      <span><b class="atlas-badge" id="atlas-stream-badge">stream: —</b></span>
      <span class="muted">the situs graph is the data-generating graph and is layer-free; the stream badge applies to the internal vectors</span>
    </div>
  </div>
  <div class="atlas-actions">
    <button id="atlas-load" class="primary small">Analyze snapshot</button>
    <button id="atlas-download" class="ghost" disabled>Download JSON</button>
  </div>
</div>
<div class="atlas-kpis" id="atlas-kpis"></div>
<div class="atlas-subtabs" id="atlas-subtabs">
  <button class="atlas-subtab" data-atlas-tab="geometry">Geometry of meaning</button>
  <button class="atlas-subtab active" data-atlas-tab="objects">Objects ↔ internals</button>
  <button class="atlas-subtab" data-atlas-tab="world">World-model lab</button>
  <button class="atlas-subtab" data-atlas-tab="interventions">Behavior &amp; surgery</button>
  <button class="atlas-subtab" data-atlas-tab="arrows">Arrows: ontology → internals</button>
  <button class="atlas-subtab" data-atlas-tab="trajectories">Residual trajectories</button>
  <button class="atlas-subtab" data-atlas-tab="circuits">Heads &amp; FFN</button>
  <button class="atlas-subtab" data-atlas-tab="evidence">Where is “cat is an animal”?</button>
  <button class="atlas-subtab" data-atlas-tab="raw">Raw data</button>
  <button class="atlas-subtab" data-atlas-tab="live">Live prediction trace</button>
</div>
<div class="atlas-pane" id="atlas-pane-geometry"></div>
<div class="atlas-pane active" id="atlas-pane-objects"></div>
<div class="atlas-pane" id="atlas-pane-world"></div>
<div class="atlas-pane" id="atlas-pane-interventions"></div>
<div class="atlas-pane" id="atlas-pane-arrows"></div>
<div class="atlas-pane" id="atlas-pane-trajectories"></div>
<div class="atlas-pane" id="atlas-pane-circuits"></div>
<div class="atlas-pane" id="atlas-pane-evidence"></div>
<div class="atlas-pane" id="atlas-pane-raw"></div>
<div class="atlas-pane" id="atlas-pane-live"></div>
<div class="atlas-menu" id="atlas-menu">
  <div class="lbl">raw LaTeX</div>
  <code id="atlas-menu-tex"></code>
  <button id="atlas-menu-copy">Copy LaTeX</button>
</div>
<div class="atlas-tooltip" id="atlas-tooltip"></div>

"""

ATLAS_JS = r"""
const Atlas = (function () {
  const state = {
    data: null,
    loading: false,
    tab: 'objects',
    layer: 0,
    prompt: 0,
    head: 0,
    trajView: '2d',
    trajColor: 'layer',
    trajLayer: 0,
    geoView: '2d',
    block: 0,
    dimX: 0,
    dimY: 1,
    dimZ: 2,
    dimView: '2d',
    showEdges: true,
    showFit: true,
    focusNode: null,
    writeToken: -1,
    sankeyK: 5,
    steerLayer: -1,
    trace: null,
    traceView: '2d',
    probe: {}
  };
  const COL = {
    cyan: '#38bdf8', violet: '#a78bfa', emerald: '#34d399', amber: '#fbbf24',
    rose: '#fb7185', slate: '#94a3b8', ink: '#0b1220', fog: '#64748b',
    blue: '#60a5fa', pink: '#f472b6'
  };
  const LAYER_RAMP = ['#38bdf8', '#818cf8', '#a78bfa', '#f472b6', '#fbbf24'];
  const STATIC_SNAPSHOT = !!window.__ATLAS_DATA__;

  function id(value) { return document.getElementById(value); }
  function refocus(idValue) {
    requestAnimationFrame(() => {
      const el = id(idValue);
      if (!el) return;
      try { el.focus({ preventScroll: true }); } catch (err) { el.focus(); }
    });
  }
  function h(value) {
    return String(value == null ? '' : value).replace(/[&<>"']/g, ch => ({
      '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
    }[ch]));
  }
  function attr(value) { return h(value); }
  const esc = h;
  function fmt(value, digits) {
    if (value == null || Number.isNaN(Number(value))) return '–';
    return Number(value).toFixed(digits == null ? 3 : digits);
  }
  function clamp(value, lo, hi) { return Math.max(lo, Math.min(hi, value)); }
  function shortToken(token) {
    if (token === ' ') return '·';
    return token == null ? '?' : token;
  }
  function layerColor(index, count) {
    const t = count <= 1 ? 0 : index / (count - 1);
    return ramp(t, LAYER_RAMP);
  }
  function hashHue(text) {
    let hash = 0;
    const value = String(text == null ? '' : text);
    for (let i = 0; i < value.length; i++) hash = (hash * 31 + value.charCodeAt(i)) % 360;
    return hash;
  }
  function tokenColor(token) { return 'hsl(' + hashHue(token) + ',76%,66%)'; }
  function depthColor(depth, maxDepth) {
    return ramp(maxDepth <= 0 ? 0 : depth / maxDepth, ['#fbbf24', '#38bdf8', '#a78bfa', '#fb7185']);
  }
  function parseHex(hex) {
    const value = hex.replace('#', '');
    return [parseInt(value.slice(0, 2), 16), parseInt(value.slice(2, 4), 16), parseInt(value.slice(4, 6), 16)];
  }
  function mix(a, b, t) {
    const x = parseHex(a), y = parseHex(b);
    const r = Math.round(x[0] + (y[0] - x[0]) * t);
    const g = Math.round(x[1] + (y[1] - x[1]) * t);
    const bl = Math.round(x[2] + (y[2] - x[2]) * t);
    return 'rgb(' + r + ',' + g + ',' + bl + ')';
  }
  function ramp(t, stops) {
    const x = clamp(t, 0, 1) * (stops.length - 1);
    const i = Math.min(stops.length - 2, Math.floor(x));
    return mix(stops[i], stops[i + 1], x - i);
  }
  function withAlpha(color, alpha) {
    if (typeof color === 'string' && color.startsWith('#')) {
      const [r, g, b] = parseHex(color);
      return 'rgba(' + r + ',' + g + ',' + b + ',' + alpha + ')';
    }
    return color;
  }
  function diverging(value, maxAbs) {
    const m = Math.max(1e-9, maxAbs);
    const t = clamp(value / m, -1, 1);
    return t >= 0 ? mix('#0b1220', '#fb7185', t) : mix('#0b1220', '#38bdf8', -t);
  }
  function sequential(value, lo, hi, from, to) {
    const t = hi - lo < 1e-12 ? 0 : (value - lo) / (hi - lo);
    return mix(from || '#0b1220', to || '#38bdf8', clamp(t, 0, 1));
  }

  const MATH_READY = () => !!(window.katex && window.katex.render);
  function math(tex, display) {
    return '<span class="math" data-tex="' + attr(tex) + '"' + (display ? ' data-display="1"' : '') + '></span>';
  }
  function renderOneMath(node) {
    const tex = node.getAttribute('data-tex') || '';
    if (MATH_READY()) {
      try {
        window.katex.render(tex, node, { throwOnError: false, displayMode: node.getAttribute('data-display') === '1' });
        node.classList.remove('math-raw');
      } catch (err) {
        node.textContent = tex;
        node.classList.add('math-raw');
      }
    } else {
      node.textContent = tex;
      node.classList.add('math-raw');
    }
  }
  function renderMathIn(root) {
    const nodes = (root || document).querySelectorAll('.math');
    nodes.forEach(renderOneMath);
    if (!MATH_READY() && nodes.length) {
      setTimeout(() => { if (MATH_READY()) nodes.forEach(renderOneMath); }, 350);
    }
  }

  function tooltip() { return id('atlas-tooltip'); }
  function showTooltip(event, html) {
    const el = tooltip();
    if (!el) return;
    el.innerHTML = html;
    el.style.display = 'block';
    const pad = 14;
    let x = event.clientX + pad;
    let y = event.clientY + pad;
    const box = el.getBoundingClientRect();
    if (x + box.width > window.innerWidth - 8) x = event.clientX - box.width - pad;
    if (y + box.height > window.innerHeight - 8) y = event.clientY - box.height - pad;
    el.style.left = Math.max(8, x) + 'px';
    el.style.top = Math.max(8, y) + 'px';
  }
  function hideTooltip() { const el = tooltip(); if (el) el.style.display = 'none'; }
  function attachHits(canvas, hits) {
    canvas._atlasHits = hits || [];
    if (canvas._atlasHoverBound) return;
    canvas._atlasHoverBound = true;
    canvas.addEventListener('mousemove', event => {
      const rect = canvas.getBoundingClientRect();
      const x = event.clientX - rect.left;
      const y = event.clientY - rect.top;
      let best = null;
      let bestDist = 144;
      for (const hit of canvas._atlasHits || []) {
        const dx = hit.x - x, dy = hit.y - y;
        const dist = dx * dx + dy * dy;
        if (dist < bestDist) { best = hit; bestDist = dist; }
      }
      if (best) showTooltip(event, best.html);
      else hideTooltip();
    });
    canvas.addEventListener('mouseleave', hideTooltip);
  }

  function prep(canvas, height) {
    const parent = canvas.parentElement;
    const width = Math.max(80, Math.floor((parent ? parent.clientWidth : 0) || canvas.clientWidth || 320));
    const h = Math.max(120, Math.floor(height || canvas.dataset.height || 320));
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    canvas.style.height = h + 'px';
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(h * dpr);
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, h);
    return { ctx, w: width, h };
  }
  function projector(points, w, h, pad) {
    const xs = points.map(p => p.x), ys = points.map(p => p.y);
    let minX = Math.min.apply(null, xs), maxX = Math.max.apply(null, xs);
    let minY = Math.min.apply(null, ys), maxY = Math.max.apply(null, ys);
    if (!isFinite(minX)) { minX = -1; maxX = 1; minY = -1; maxY = 1; }
    const spanX = Math.max(0.35, maxX - minX);
    const spanY = Math.max(0.35, maxY - minY);
    const scale = Math.min((w - 2 * pad) / spanX, (h - 2 * pad) / spanY);
    const cx = (minX + maxX) / 2, cy = (minY + maxY) / 2;
    return {
      scale,
      x: v => w / 2 + (v - cx) * scale,
      y: v => h / 2 - (v - cy) * scale
    };
  }
  function backgroundGrid(ctx, w, h) {
    ctx.save();
    ctx.strokeStyle = 'rgba(148,163,184,.075)';
    ctx.lineWidth = 1;
    for (let i = 1; i < 5; i++) {
      const x = (w * i) / 5, y = (h * i) / 5;
      ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, h); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke();
    }
    ctx.restore();
  }
  function dot(ctx, x, y, r, fill, alpha) {
    ctx.save();
    ctx.globalAlpha = alpha == null ? 1 : alpha;
    ctx.fillStyle = fill;
    ctx.shadowColor = fill;
    ctx.shadowBlur = r > 4 ? 12 : 6;
    ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2); ctx.fill();
    ctx.restore();
  }
  function label(ctx, text, x, y, color, size, align) {
    ctx.save();
    ctx.font = (size || 10) + 'px ui-sans-serif, system-ui, sans-serif';
    ctx.fillStyle = color || '#cbd5e1';
    ctx.textAlign = align || 'left';
    ctx.textBaseline = 'middle';
    ctx.shadowColor = 'rgba(2,6,23,.95)';
    ctx.shadowBlur = 4;
    ctx.fillText(text, x, y);
    ctx.restore();
  }

  function drawArrowHead(ctx, fromX, fromY, toX, toY, color, size) {
    const angle = Math.atan2(toY - fromY, toX - fromX);
    const length = size || 7;
    ctx.save();
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.moveTo(toX, toY);
    ctx.lineTo(toX - length * Math.cos(angle - 0.42), toY - length * Math.sin(angle - 0.42));
    ctx.lineTo(toX - length * Math.cos(angle + 0.42), toY - length * Math.sin(angle + 0.42));
    ctx.closePath();
    ctx.fill();
    ctx.restore();
  }
  function draw2D(canvas, scene, opts) {
    opts = opts || {};
    const pad = opts.pad == null ? 24 : opts.pad;
    const { ctx, w, h } = prep(canvas, opts.height);
    backgroundGrid(ctx, w, h);
    const all = [];
    (scene.points || []).forEach(p => all.push(p));
    (scene.lines || []).forEach(line => line.points.forEach(p => all.push(p)));
    if (!all.length) return;
    const proj = projector(all, w, h, pad);
    if (opts.voronoi) {
      const samples = (scene.points || []).map((point, index) => ({
        x: proj.x(point.x), y: proj.y(point.y), color: point.color || COL.cyan, index
      }));
      if (samples.length) {
        const step = 6;
        for (let py = pad; py < h - pad; py += step) {
          for (let px = pad; px < w - pad; px += step) {
            let best = null, bestDist = Infinity;
            for (const sample of samples) {
              const dist = (sample.x - px) ** 2 + (sample.y - py) ** 2;
              if (dist < bestDist) { best = sample; bestDist = dist; }
            }
            if (best) {
              ctx.fillStyle = withAlpha(best.color, 0.10);
              ctx.fillRect(px, py, step + 1, step + 1);
            }
          }
        }
        samples.forEach(sample => {
          ctx.save();
          ctx.strokeStyle = withAlpha(sample.color, 0.28);
          ctx.lineWidth = 0.7;
          ctx.beginPath(); ctx.arc(sample.x, sample.y, 13, 0, Math.PI * 2); ctx.stroke();
          ctx.restore();
        });
      }
    }
    (scene.lines || []).forEach(line => {
      if (!line.points.length) return;
      ctx.save();
      ctx.globalAlpha = line.alpha == null ? 0.35 : line.alpha;
      ctx.strokeStyle = line.color || COL.slate;
      ctx.lineWidth = line.width || 1;
      ctx.lineJoin = 'round'; ctx.lineCap = 'round';
      if (line.dash) ctx.setLineDash(line.dash);
      ctx.beginPath();
      line.points.forEach((p, i) => {
        const x = proj.x(p.x), y = proj.y(p.y);
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      });
      ctx.stroke();
      if (line.arrow && line.points.length >= 2) {
        const previous = line.points[line.points.length - 2];
        const last = line.points[line.points.length - 1];
        drawArrowHead(
          ctx, proj.x(previous.x), proj.y(previous.y),
          proj.x(last.x), proj.y(last.y), line.color || COL.slate, line.arrowSize || 8
        );
      }
      ctx.restore();
    });
    const hits = [];
    (scene.points || []).forEach(p => {
      const x = proj.x(p.x), y = proj.y(p.y);
      if (p.ring) {
        ctx.save();
        ctx.strokeStyle = p.color || COL.cyan;
        ctx.globalAlpha = 0.8;
        ctx.lineWidth = 1.4;
        ctx.beginPath(); ctx.arc(x, y, p.r + 5, 0, Math.PI * 2); ctx.stroke();
        ctx.restore();
      }
      dot(ctx, x, y, p.r || 4, p.color || COL.cyan, p.alpha == null ? 1 : p.alpha);
      if (opts.labels && p.label) label(ctx, shortToken(p.label), x + (p.r || 4) + 4, y - (p.r || 4) - 4, '#cbd5e1', opts.labelSize || 9.5);
      if (p.html) hits.push({ x, y, html: p.html });
    });
    attachHits(canvas, hits);
  }

  function bindRotate(canvas) {
    if (canvas._atlasRotBound) return;
    canvas._atlasRotBound = true;
    if (!canvas._atlasRot) canvas._atlasRot = { yaw: -0.65, pitch: 0.36 };
    let drag = null;
    canvas.addEventListener('pointerdown', event => {
      drag = { x: event.clientX, y: event.clientY };
      canvas.setPointerCapture(event.pointerId);
    });
    canvas.addEventListener('pointermove', event => {
      if (!drag) return;
      const rot = canvas._atlasRot;
      rot.yaw += (event.clientX - drag.x) * 0.009;
      rot.pitch = clamp(rot.pitch + (event.clientY - drag.y) * 0.009, -1.45, 1.45);
      drag = { x: event.clientX, y: event.clientY };
      if (canvas._atlasRender) canvas._atlasRender();
    });
    const stop = event => {
      drag = null;
      if (canvas.releasePointerCapture && event.pointerId != null) {
        try { canvas.releasePointerCapture(event.pointerId); } catch (err) {}
      }
    };
    canvas.addEventListener('pointerup', stop);
    canvas.addEventListener('pointercancel', stop);
  }

  function draw3D(canvas, scene, opts) {
    opts = opts || {};
    const { ctx, w, h } = prep(canvas, opts.height);
    backgroundGrid(ctx, w, h);
    const all = [];
    (scene.points || []).forEach(p => all.push(p));
    (scene.lines || []).forEach(line => line.points.forEach(p => all.push(p)));
    if (!all.length) return;
    const cx = all.reduce((s, p) => s + p.x, 0) / all.length;
    const cy = all.reduce((s, p) => s + p.y, 0) / all.length;
    const cz = all.reduce((s, p) => s + p.z, 0) / all.length;
    const radius = Math.max(0.6, Math.sqrt(all.reduce((s, p) => s + (p.x - cx) ** 2 + (p.y - cy) ** 2 + (p.z - cz) ** 2, 0) / all.length));
    const rot = canvas._atlasRot || (canvas._atlasRot = { yaw: -0.65, pitch: 0.36 });
    const cyw = Math.cos(rot.yaw), syw = Math.sin(rot.yaw);
    const cp = Math.cos(rot.pitch), sp = Math.sin(rot.pitch);
    function project(p) {
      const x0 = p.x - cx, y0 = p.y - cy, z0 = p.z - cz;
      const x1 = x0 * cyw + z0 * syw;
      const z1 = -x0 * syw + z0 * cyw;
      const y1 = y0 * cp - z1 * sp;
      const z2 = y0 * sp + z1 * cp;
      const persp = 1 / (1 + 0.16 * (z2 / radius));
      return { x: x1 * persp, y: y1 * persp, depth: z2 };
    }
    const projectedPoints = (scene.points || []).map(p => ({ p, q: project(p) }));
    const projectedLines = (scene.lines || []).map(line => ({ line, qs: line.points.map(project) }));
    const flat = projectedPoints.map(item => item.q).concat(projectedLines.flatMap(item => item.qs));
    const proj = projector(flat, w, h, opts.pad == null ? 34 : opts.pad);
    projectedLines.forEach(item => {
      ctx.save();
      ctx.globalAlpha = item.line.alpha == null ? 0.28 : item.line.alpha;
      ctx.strokeStyle = item.line.color || COL.slate;
      ctx.lineWidth = item.line.width || 1;
      if (item.line.dash) ctx.setLineDash(item.line.dash);
      ctx.beginPath();
      item.qs.forEach((q, i) => {
        const x = proj.x(q.x), y = proj.y(q.y);
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      });
      ctx.stroke();
      if (item.line.arrow && item.qs.length >= 2) {
        const previous = item.qs[item.qs.length - 2];
        const last = item.qs[item.qs.length - 1];
        drawArrowHead(
          ctx, proj.x(previous.x), proj.y(previous.y),
          proj.x(last.x), proj.y(last.y), item.line.color || COL.slate, item.line.arrowSize || 8
        );
      }
      ctx.restore();
    });
    projectedPoints.sort((a, b) => a.q.depth - b.q.depth);
    const hits = [];
    projectedPoints.forEach(item => {
      const p = item.p, x = proj.x(item.q.x), y = proj.y(item.q.y);
      const depthAlpha = clamp(0.55 + 0.45 * (1 - (item.q.depth / (radius * 2) + 0.5)), 0.35, 1);
      dot(ctx, x, y, (p.r || 4) * (0.85 + 0.3 * depthAlpha), p.color || COL.cyan, (p.alpha == null ? 1 : p.alpha) * depthAlpha);
      if (opts.labels && p.label) label(ctx, shortToken(p.label), x + 6, y - 6, '#cbd5e1', opts.labelSize || 9);
      if (p.html) hits.push({ x, y, html: p.html });
    });
    attachHits(canvas, hits);
    bindRotate(canvas);
    canvas._atlasRender = () => draw3D(canvas, scene, opts);
  }

  function drawHeatmap(canvas, matrix, opts) {
    opts = opts || {};
    const { ctx, w, h } = prep(canvas, opts.height || (matrix.length > 14 ? 360 : 300));
    const rows = matrix.length, cols = rows ? matrix[0].length : 0;
    if (!rows || !cols) { label(ctx, 'no data', w / 2, h / 2, '#64748b', 12, 'center'); return; }
    const left = opts.left == null ? 62 : opts.left;
    const right = 14, top = opts.top == null ? 24 : opts.top, bottom = opts.bottom == null ? 30 : opts.bottom;
    const plotW = Math.max(10, w - left - right), plotH = Math.max(10, h - top - bottom);
    const cw = plotW / cols, ch = plotH / rows;
    let lo = Infinity, hi = -Infinity, maxAbs = 0;
    matrix.forEach(row => row.forEach(value => {
      if (value == null || Number.isNaN(Number(value))) return;
      lo = Math.min(lo, value); hi = Math.max(hi, value); maxAbs = Math.max(maxAbs, Math.abs(value));
    }));
    if (!isFinite(lo)) { lo = 0; hi = 1; maxAbs = 1; }
    const kind = opts.kind || 'sequential';
    function color(value) {
      if (value == null || Number.isNaN(Number(value))) return '#0b1220';
      return kind === 'diverging' ? diverging(value, maxAbs) : sequential(value, lo, hi, opts.from, opts.to);
    }
    ctx.save();
    ctx.fillStyle = 'rgba(2,6,23,.72)';
    ctx.beginPath(); ctx.roundRect(left, top, plotW, plotH, 8); ctx.fill();
    ctx.restore();
    const gap = cw > 2.4 && ch > 2.4 ? 0.7 : 0;
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        ctx.fillStyle = color(matrix[r][c]);
        ctx.fillRect(left + c * cw + gap / 2, top + r * ch + gap / 2, Math.max(0.6, cw - gap), Math.max(0.6, ch - gap));
      }
    }
    ctx.save();
    ctx.strokeStyle = 'rgba(148,163,184,.24)';
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.roundRect(left, top, plotW, plotH, 8); ctx.stroke();
    ctx.restore();
    ctx.font = '9px ui-monospace, monospace';
    ctx.fillStyle = '#94a3b8';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    const rowEvery = opts.rowEvery || Math.max(1, Math.ceil(rows / 18));
    if (opts.rowLabels) {
      for (let r = 0; r < rows; r += rowEvery) {
        ctx.fillText(shortToken(opts.rowLabels[r]), left - 6, top + (r + 0.5) * ch);
      }
    }
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    const colEvery = opts.colEvery || Math.max(1, Math.ceil(cols / 12));
    if (opts.colLabels) {
      for (let c = 0; c < cols; c += colEvery) {
        ctx.save();
        ctx.translate(left + (c + 0.5) * cw, top + plotH + 5);
        ctx.rotate(-0.7);
        ctx.fillText(shortToken(opts.colLabels[c]), 0, 0);
        ctx.restore();
      }
    }
    // colorbar
    const barW = 78, barH = 5, bx = w - right - barW, by = 8;
    const grad = ctx.createLinearGradient(bx, 0, bx + barW, 0);
    if (kind === 'diverging') {
      grad.addColorStop(0, '#38bdf8'); grad.addColorStop(0.5, '#0b1220'); grad.addColorStop(1, '#fb7185');
    } else {
      grad.addColorStop(0, opts.from || '#0b1220'); grad.addColorStop(1, opts.to || '#38bdf8');
    }
    ctx.save();
    ctx.fillStyle = grad;
    ctx.beginPath(); ctx.roundRect(bx, by, barW, barH, 3); ctx.fill();
    ctx.strokeStyle = 'rgba(148,163,184,.3)';
    ctx.lineWidth = 0.8;
    ctx.beginPath(); ctx.roundRect(bx, by, barW, barH, 3); ctx.stroke();
    ctx.restore();
    ctx.font = '8px ui-monospace, monospace';
    ctx.fillStyle = '#94a3b8';
    ctx.textAlign = 'left'; ctx.textBaseline = 'middle';
    ctx.fillText(fmt(lo, 2), bx - 18, by + barH / 2);
    ctx.textAlign = 'center';
    ctx.fillText(fmt((lo + hi) / 2, 2), bx + barW / 2, by + barH + 8);
    ctx.textAlign = 'right';
    ctx.fillText(fmt(hi, 2), bx + barW + 18, by + barH / 2);
    const hits = [];
    if (opts.hitLabel) {
      canvas._atlasHeat = { matrix, left, top, cw, ch, rows, cols };
      if (!canvas._atlasHeatBound) {
        canvas._atlasHeatBound = true;
        canvas.addEventListener('mousemove', event => {
          const info = canvas._atlasHeat;
          if (!info) return;
          const rect = canvas.getBoundingClientRect();
          const c = Math.floor((event.clientX - rect.left - info.left) / info.cw);
          const r = Math.floor((event.clientY - rect.top - info.top) / info.ch);
          if (r >= 0 && r < info.rows && c >= 0 && c < info.cols) {
            const row = opts.rowLabels ? shortToken(opts.rowLabels[r]) : 'row ' + r;
            const col = opts.colLabels ? shortToken(opts.colLabels[c]) : 'col ' + c;
            showTooltip(event, '<b>' + esc(row) + '</b> × <b>' + esc(col) + '</b><br>' + esc(fmt(info.matrix[r][c], 4)));
          } else hideTooltip();
        });
        canvas.addEventListener('mouseleave', hideTooltip);
      }
    }
  }

  function drawLineChart(canvas, series, opts) {
    if (canvas) canvas.style.cursor = 'crosshair';
    opts = opts || {};
    const { ctx, w, h } = prep(canvas, opts.height || 260);
    backgroundGrid(ctx, w, h);
    const left = 54, right = 18, top = 24, bottom = 38;
    const plotW = Math.max(10, w - left - right), plotH = Math.max(10, h - top - bottom);
    const points = series.flatMap(item => item.points);
    if (!points.length) return;
    let dataXMin = opts.xMin == null ? Math.min.apply(null, points.map(p => p[0])) : opts.xMin;
    let dataXMax = opts.xMax == null ? Math.max.apply(null, points.map(p => p[0])) : opts.xMax;
    let dataYMin = opts.yMin == null ? Math.min.apply(null, points.map(p => p[1])) : opts.yMin;
    let dataYMax = opts.yMax == null ? Math.max.apply(null, points.map(p => p[1])) : opts.yMax;
    if (dataXMax - dataXMin < 1e-9) dataXMax = dataXMin + 1;
    if (dataYMax - dataYMin < 1e-9) { dataYMin -= 0.5; dataYMax += 0.5; }
    if (opts.yMin == null) { const pad = (dataYMax - dataYMin) * 0.08; dataYMin -= pad; }
    if (opts.yMax == null) { const pad = (dataYMax - dataYMin) * 0.08; dataYMax += pad; }
    let view = canvas._atlasView;
    if (!view || opts.resetView) {
      view = { xMin: dataXMin, xMax: dataXMax, yMin: dataYMin, yMax: dataYMax, zoomed: false };
      canvas._atlasView = view;
    }
    if (!view.zoomed) {
      view.xMin = dataXMin; view.xMax = dataXMax; view.yMin = dataYMin; view.yMax = dataYMax;
    }
    const xMin = view.xMin, xMax = view.xMax, yMin = view.yMin, yMax = view.yMax;
    const sx = x => left + (x - xMin) / (xMax - xMin) * plotW;
    const sy = y => top + plotH - (y - yMin) / (yMax - yMin) * plotH;
    canvas._atlasRedraw = () => drawLineChart(canvas, series, opts);
    // grid, axes, y ticks
    ctx.save();
    ctx.strokeStyle = 'rgba(148,163,184,.10)';
    ctx.lineWidth = 1;
    for (let i = 0; i <= 4; i++) {
      const y = top + plotH * i / 4;
      const value = yMax - (yMax - yMin) * i / 4;
      ctx.beginPath(); ctx.moveTo(left, y); ctx.lineTo(left + plotW, y); ctx.stroke();
      ctx.fillStyle = '#64748b'; ctx.font = '8px ui-monospace, monospace';
      ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
      ctx.fillText(fmt(value, 2), left - 7, y);
    }
    ctx.strokeStyle = 'rgba(148,163,184,.28)';
    ctx.beginPath(); ctx.moveTo(left, top); ctx.lineTo(left, top + plotH); ctx.lineTo(left + plotW, top + plotH); ctx.stroke();
    if (yMin < 0 && yMax > 0) {
      ctx.strokeStyle = 'rgba(251,191,36,.20)';
      ctx.setLineDash([3, 5]);
      const zy = sy(0);
      ctx.beginPath(); ctx.moveTo(left, zy); ctx.lineTo(left + plotW, zy); ctx.stroke();
      ctx.setLineDash([]);
    }
    ctx.restore();
    // area fills
    if (opts.fill !== false) {
      const baselineY = yMin >= 0 ? top + plotH : (yMax <= 0 ? top : sy(0));
      series.forEach(item => {
        if (!item.points.length) return;
        const color = item.color || '#38bdf8';
        const grad = ctx.createLinearGradient(0, top, 0, baselineY);
        grad.addColorStop(0, withAlpha(color, 0.16));
        grad.addColorStop(1, withAlpha(color, 0));
        ctx.save();
        ctx.beginPath();
        item.points.forEach((p, i) => { const x = sx(p[0]), y = sy(p[1]); if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y); });
        ctx.lineTo(sx(item.points[item.points.length - 1][0]), baselineY);
        ctx.lineTo(sx(item.points[0][0]), baselineY);
        ctx.closePath();
        ctx.fillStyle = grad;
        ctx.fill();
        ctx.restore();
      });
    }
    // lines + dots
    series.forEach(item => {
      if (!item.points.length) return;
      const color = item.color || '#38bdf8';
      ctx.save();
      ctx.strokeStyle = color; ctx.lineWidth = item.width || 1.8;
      ctx.globalAlpha = item.alpha == null ? 1 : item.alpha;
      ctx.lineJoin = 'round'; ctx.lineCap = 'round';
      ctx.shadowColor = withAlpha(color, 0.45); ctx.shadowBlur = 7;
      ctx.beginPath();
      item.points.forEach((p, i) => { const x = sx(p[0]), y = sy(p[1]); if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y); });
      ctx.stroke();
      ctx.restore();
      if (opts.dots !== false && item.points.length <= 60) {
        item.points.forEach(p => {
          const x = sx(p[0]), y = sy(p[1]);
          dot(ctx, x, y, 2.6, '#0b1220', 0.9);
          ctx.save();
          ctx.fillStyle = color; ctx.globalAlpha = item.alpha == null ? 1 : item.alpha;
          ctx.beginPath(); ctx.arc(x, y, 2.0, 0, Math.PI * 2); ctx.fill();
          ctx.restore();
        });
      }
    });
    // milestone markers + labels
    canvas._atlasMilestones = [];
    (opts.milestones || []).forEach((item, index) => {
      const markerStep = Number(item.step);
      if (!Number.isFinite(markerStep) || markerStep < xMin || markerStep > xMax) return;
      const mx = sx(markerStep);
      const label = String(item.label || item.name || 'milestone');
      ctx.save();
      ctx.strokeStyle = 'rgba(251,191,36,.22)';
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 4]);
      ctx.beginPath(); ctx.moveTo(mx, top); ctx.lineTo(mx, top + plotH); ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = '#fbbf24';
      ctx.beginPath();
      ctx.moveTo(mx, top + 2); ctx.lineTo(mx + 4, top + 7); ctx.lineTo(mx, top + 12); ctx.lineTo(mx - 4, top + 7);
      ctx.closePath(); ctx.fill();
      ctx.font = '7.5px ui-monospace, monospace';
      ctx.textAlign = 'left'; ctx.textBaseline = 'top';
      ctx.fillStyle = 'rgba(251,191,36,.92)';
      const labelX = Math.min(mx + 6, left + plotW - 80);
      const labelY = top + 2 + (index % 3) * 9;
      ctx.fillText(label.slice(0, 24), labelX, labelY);
      ctx.restore();
      canvas._atlasMilestones.push({ x: mx, step: markerStep, label });
    });
    // x ticks
    ctx.fillStyle = '#64748b'; ctx.font = '8px ui-monospace, monospace';
    ctx.textAlign = 'center'; ctx.textBaseline = 'top';
    for (let i = 0; i <= 4; i++) {
      const x = left + plotW * i / 4;
      const value = xMin + (xMax - xMin) * i / 4;
      ctx.fillText(fmt(value, Math.abs(value) >= 10 ? 0 : 2), x, top + plotH + 7);
    }
    if (opts.xlabel) { ctx.fillStyle = '#94a3b8'; ctx.fillText(opts.xlabel, left + plotW / 2, h - 13); }
    if (opts.ylabel) {
      ctx.save();
      ctx.translate(13, top + plotH / 2);
      ctx.rotate(-Math.PI / 2);
      ctx.fillStyle = '#94a3b8'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
      ctx.fillText(opts.ylabel, 0, 0);
      ctx.restore();
    }
    // hover
    const hitPoints = [];
    series.forEach(item => {
      item.points.forEach(p => {
        hitPoints.push({ x: sx(p[0]), y: sy(p[1]), label: item.label, value: p[1], xval: p[0], color: item.color });
      });
    });
    canvas._atlasLine = hitPoints;
    canvas._atlasBase = { xMin: dataXMin, xMax: dataXMax, yMin: dataYMin, yMax: dataYMax };
    if (!canvas._atlasLineBound) {
      canvas._atlasLineBound = true;
      canvas.addEventListener('mousemove', event => {
        const rect = canvas.getBoundingClientRect();
        const x = event.clientX - rect.left, y = event.clientY - rect.top;
        const milestone = (canvas._atlasMilestones || []).find(item =>
          Math.abs(item.x - x) <= 9 && y >= top && y <= top + plotH
        );
        if (milestone) {
          showTooltip(event, '<b>milestone</b><br>' + esc(milestone.label) + '<br>step ' + esc(fmt(milestone.step, 0)));
          return;
        }
        let best = null, bestDist = 260;
        for (const point of canvas._atlasLine || []) {
          const dist = (point.x - x) ** 2 + (point.y - y) ** 2;
          if (dist < bestDist) { best = point; bestDist = dist; }
        }
        if (best) showTooltip(event, '<b>' + esc(best.label || 'value') + '</b><br>x ' + esc(fmt(best.xval, 2)) + ' · y ' + esc(fmt(best.value, 3)));
        else hideTooltip();
      });
      canvas.addEventListener('mouseleave', hideTooltip);
    }
    if (!canvas._atlasZoomBound) {
      canvas._atlasZoomBound = true;
      canvas.title = 'wheel: zoom · drag: pan · double-click: reset';
      let dragging = false, lastX = 0, lastY = 0;
      canvas.addEventListener('wheel', event => {
        const view = canvas._atlasView;
        if (!view) return;
        event.preventDefault();
        const rect = canvas.getBoundingClientRect();
        if (!rect.width || !rect.height) return;
        const px = clamp((event.clientX - rect.left) / rect.width, 0, 1);
        const py = clamp((event.clientY - rect.top) / rect.height, 0, 1);
        const xSpan = view.xMax - view.xMin;
        const ySpan = view.yMax - view.yMin;
        const base = canvas._atlasBase || { xMin: view.xMin, xMax: view.xMax, yMin: view.yMin, yMax: view.yMax };
        const factor = event.deltaY < 0 ? 0.82 : 1.22;
        const nextX = clamp(xSpan * factor, (base.xMax - base.xMin) * 0.01, (base.xMax - base.xMin) * 4);
        const nextY = clamp(ySpan * factor, (base.yMax - base.yMin) * 0.01, (base.yMax - base.yMin) * 4);
        const mx = view.xMin + px * xSpan;
        const my = view.yMin + py * ySpan;
        view.xMin = mx - px * nextX;
        view.xMax = mx + (1 - px) * nextX;
        view.yMin = my - py * nextY;
        view.yMax = my + (1 - py) * nextY;
        view.zoomed = true;
        if (canvas._atlasRedraw) canvas._atlasRedraw();
      }, { passive: false });
      canvas.addEventListener('mousedown', event => {
        if (event.button !== 0) return;
        dragging = true;
        lastX = event.clientX;
        lastY = event.clientY;
        canvas.style.cursor = 'grabbing';
        hideTooltip();
      });
      window.addEventListener('mousemove', event => {
        if (!dragging) return;
        const view = canvas._atlasView;
        if (!view) return;
        const rect = canvas.getBoundingClientRect();
        if (!rect.width || !rect.height) return;
        const dx = (event.clientX - lastX) / rect.width * (view.xMax - view.xMin);
        const dy = (event.clientY - lastY) / rect.height * (view.yMax - view.yMin);
        view.xMin -= dx; view.xMax -= dx;
        view.yMin -= dy; view.yMax -= dy;
        view.zoomed = true;
        lastX = event.clientX;
        lastY = event.clientY;
        if (canvas._atlasRedraw) canvas._atlasRedraw();
      });
      window.addEventListener('mouseup', () => {
        if (!dragging) return;
        dragging = false;
        canvas.style.cursor = 'crosshair';
      });
      canvas.tabIndex = 0;
      canvas.setAttribute('aria-label', 'interactive chart: wheel to zoom, drag to pan, R to reset');
      canvas.addEventListener('keydown', event => {
        if (event.key === 'r' || event.key === 'R' || event.key === '0' || event.key === 'Escape') {
          canvas._atlasView = null;
          if (canvas._atlasRedraw) canvas._atlasRedraw();
          event.preventDefault();
        }
      });
      canvas.addEventListener('dblclick', () => {
        canvas._atlasView = null;
        if (canvas._atlasRedraw) canvas._atlasRedraw();
      });
    }
  }

  function drawGroupedBars(canvas, labels, series, opts) {
    if (canvas) canvas.style.cursor = 'crosshair';
    opts = opts || {};
    const { ctx, w, h } = prep(canvas, opts.height || 260);
    backgroundGrid(ctx, w, h);
    const left = 52, right = 16, top = 22, bottom = 44;
    const plotW = Math.max(10, w - left - right), plotH = Math.max(10, h - top - bottom);
    let hi = opts.max;
    if (hi == null) {
      hi = 0;
      series.forEach(item => item.values.forEach(value => { if (value != null) hi = Math.max(hi, value); }));
      hi = Math.max(0.01, hi * 1.12);
    }
    const groupW = plotW / Math.max(1, labels.length);
    const barW = Math.max(3, (groupW * 0.7) / Math.max(1, series.length));
    ctx.save();
    ctx.strokeStyle = 'rgba(148,163,184,.10)';
    ctx.lineWidth = 1;
    for (let i = 0; i <= 4; i++) {
      const y = top + plotH - plotH * i / 4;
      ctx.beginPath(); ctx.moveTo(left, y); ctx.lineTo(left + plotW, y); ctx.stroke();
      ctx.fillStyle = '#64748b'; ctx.font = '8px ui-monospace, monospace';
      ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
      ctx.fillText(fmt(hi * i / 4, 2), left - 7, y);
    }
    ctx.strokeStyle = 'rgba(148,163,184,.28)';
    ctx.beginPath(); ctx.moveTo(left, top); ctx.lineTo(left, top + plotH); ctx.lineTo(left + plotW, top + plotH); ctx.stroke();
    ctx.restore();
    const hits = [];
    labels.forEach((text, gi) => {
      series.forEach((item, si) => {
        const value = item.values[gi];
        if (value == null || Number.isNaN(Number(value))) return;
        const x = left + gi * groupW + groupW * 0.15 + si * barW;
        const bh = Math.max(1, (value / hi) * plotH);
        const y = top + plotH - bh;
        ctx.save();
        ctx.fillStyle = item.color;
        ctx.shadowColor = withAlpha(item.color, 0.35); ctx.shadowBlur = 6;
        const radius = Math.min(4, barW / 2);
        ctx.beginPath(); ctx.roundRect(x, y, Math.max(1, barW - 2), bh, [radius, radius, 0, 0]); ctx.fill();
        ctx.restore();
        if (labels.length * series.length <= 24) {
          ctx.fillStyle = '#cbd5e1'; ctx.font = '7.5px ui-monospace, monospace';
          ctx.textAlign = 'center'; ctx.textBaseline = 'bottom';
          ctx.fillText(fmt(value, 1), x + barW / 2, y - 3);
        }
        hits.push({ x: x + barW / 2, y: top + plotH - bh / 2, html: '<b>' + esc(text) + '</b><br>' + esc(fmt(value, 3)) });
      });
      ctx.save();
      ctx.translate(left + gi * groupW + groupW / 2, top + plotH + 7);
      if (labels.length > 7) ctx.rotate(-0.6);
      ctx.fillStyle = '#94a3b8'; ctx.font = '8px ui-monospace, monospace';
      ctx.textAlign = labels.length > 7 ? 'right' : 'center'; ctx.textBaseline = labels.length > 7 ? 'middle' : 'top';
      ctx.fillText(text, 0, 0);
      ctx.restore();
    });
    canvas._atlasBars = hits;
    if (!canvas._atlasBarsBound) {
      canvas._atlasBarsBound = true;
      canvas.addEventListener('mousemove', event => {
        const rect = canvas.getBoundingClientRect();
        const x = event.clientX - rect.left, y = event.clientY - rect.top;
        let best = null, bestDist = 400;
        for (const hit of canvas._atlasBars || []) {
          const dist = (hit.x - x) ** 2 + (hit.y - y) ** 2;
          if (dist < bestDist) { best = hit; bestDist = dist; }
        }
        if (best) showTooltip(event, best.html); else hideTooltip();
      });
      canvas.addEventListener('mouseleave', hideTooltip);
    }
  }

  function drawSignedBars(canvas, labels, values, opts) {
    if (canvas) canvas.style.cursor = 'crosshair';
    opts = opts || {};
    const { ctx, w, h } = prep(canvas, opts.height || 260);
    backgroundGrid(ctx, w, h);
    const left = 52, right = 14, top = 22, bottom = 46;
    const plotW = Math.max(10, w - left - right), plotH = Math.max(10, h - top - bottom);
    let hi = Math.max.apply(null, values.concat([0]));
    let lo = Math.min.apply(null, values.concat([0]));
    if (hi - lo < 1e-9) { hi = 1; lo = -1; }
    const pad = (hi - lo) * 0.12;
    hi += pad; lo -= pad;
    const zeroY = top + plotH - (0 - lo) / (hi - lo) * plotH;
    const groupW = plotW / Math.max(1, labels.length);
    const barW = Math.max(3, groupW * 0.58);
    ctx.save();
    ctx.strokeStyle = 'rgba(148,163,184,.10)';
    for (let i = 0; i <= 4; i++) {
      const value = lo + (hi - lo) * i / 4;
      const y = top + plotH - (value - lo) / (hi - lo) * plotH;
      ctx.beginPath(); ctx.moveTo(left, y); ctx.lineTo(left + plotW, y); ctx.stroke();
      ctx.fillStyle = '#64748b'; ctx.font = '8px ui-monospace, monospace';
      ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
      ctx.fillText(fmt(value, 2), left - 7, y);
    }
    ctx.strokeStyle = 'rgba(251,191,36,.38)';
    ctx.beginPath(); ctx.moveTo(left, zeroY); ctx.lineTo(left + plotW, zeroY); ctx.stroke();
    ctx.strokeStyle = 'rgba(148,163,184,.28)';
    ctx.beginPath(); ctx.moveTo(left, top); ctx.lineTo(left, top + plotH); ctx.lineTo(left + plotW, top + plotH); ctx.stroke();
    ctx.restore();
    const hits = [];
    values.forEach((value, i) => {
      if (value == null || Number.isNaN(Number(value))) return;
      const x = left + i * groupW + (groupW - barW) / 2;
      const y = top + plotH - (value - lo) / (hi - lo) * plotH;
      const color = opts.colors ? opts.colors[i % opts.colors.length] : (value >= 0 ? '#fb7185' : '#38bdf8');
      ctx.save();
      ctx.fillStyle = color;
      ctx.shadowColor = withAlpha(color, 0.35); ctx.shadowBlur = 6;
      const radius = Math.min(4, barW / 2);
      const topY = Math.min(y, zeroY);
      const height = Math.max(1, Math.abs(zeroY - y));
      ctx.beginPath(); ctx.roundRect(x, topY, barW, height, [radius, radius, radius, radius]); ctx.fill();
      ctx.restore();
      if (values.length <= 18) {
        ctx.fillStyle = '#cbd5e1'; ctx.font = '7.5px ui-monospace, monospace';
        ctx.textAlign = 'center'; ctx.textBaseline = value >= 0 ? 'bottom' : 'top';
        ctx.fillText(fmt(value, 2), x + barW / 2, value >= 0 ? y - 3 : y + 3);
      }
      ctx.save();
      ctx.translate(left + i * groupW + groupW / 2, top + plotH + 7);
      if (labels.length > 7) ctx.rotate(-0.6);
      ctx.fillStyle = '#94a3b8'; ctx.font = '8px ui-monospace, monospace';
      ctx.textAlign = labels.length > 7 ? 'right' : 'center'; ctx.textBaseline = labels.length > 7 ? 'middle' : 'top';
      ctx.fillText(labels[i], 0, 0);
      ctx.restore();
      hits.push({ x: x + barW / 2, y: value >= 0 ? zeroY - height / 2 : zeroY + height / 2, html: '<b>' + esc(labels[i]) + '</b><br>' + esc(fmt(value, 3)) });
    });
    canvas._atlasBars = hits;
    if (!canvas._atlasBarsBound) {
      canvas._atlasBarsBound = true;
      canvas.addEventListener('mousemove', event => {
        const rect = canvas.getBoundingClientRect();
        const x = event.clientX - rect.left, y = event.clientY - rect.top;
        let best = null, bestDist = 400;
        for (const hit of canvas._atlasBars || []) {
          const dist = (hit.x - x) ** 2 + (hit.y - y) ** 2;
          if (dist < bestDist) { best = hit; bestDist = dist; }
        }
        if (best) showTooltip(event, best.html); else hideTooltip();
      });
      canvas.addEventListener('mouseleave', hideTooltip);
    }
  }

  function pca2Rows(rows) {
    const n = rows.length;
    if (!n) return [];
    const d = rows[0].length;
    const mean = new Array(d).fill(0);
    rows.forEach(row => row.forEach((value, j) => { mean[j] += value / n; }));
    const x = rows.map(row => row.map((value, j) => value - mean[j]));
    const mul = v => {
      const out = new Array(d).fill(0);
      for (let i = 0; i < n; i++) {
        let dot = 0;
        for (let j = 0; j < d; j++) dot += x[i][j] * v[j];
        for (let j = 0; j < d; j++) out[j] += x[i][j] * dot;
      }
      return out;
    };
    const norm = v => Math.sqrt(v.reduce((s, value) => s + value * value, 0)) || 1;
    let v1 = new Array(d).fill(0).map((_, j) => Math.sin((j + 1) * 1.7) + 0.1);
    let len = norm(v1); v1 = v1.map(value => value / len);
    for (let it = 0; it < 36; it++) { v1 = mul(v1); len = norm(v1); v1 = v1.map(value => value / len); }
    let v2 = new Array(d).fill(0).map((_, j) => Math.cos((j + 1) * 0.9) + 0.1);
    for (let it = 0; it < 36; it++) {
      v2 = mul(v2);
      const proj = v1.reduce((s, value, j) => s + value * v2[j], 0);
      v2 = v2.map((value, j) => value - proj * v1[j]);
      len = norm(v2); v2 = v2.map(value => value / len);
    }
    return x.map(row => [
      row.reduce((s, value, j) => s + value * v1[j], 0),
      row.reduce((s, value, j) => s + value * v2[j], 0)
    ]);
  }

  function graphSVG(data) {
    const nodes = data.nodes || [];
    if (!nodes.length) return '<div class="atlas-empty">No ontology sidecar — the graph is unavailable for this data file.</div>';
    const edges = data.edges || [];
    const byDepth = {};
    nodes.forEach(node => { const d = node.depth || 0; (byDepth[d] = byDepth[d] || []).push(node); });
    const depths = Object.keys(byDepth).map(Number).sort((a, b) => a - b);
    const maxDepth = Math.max.apply(null, depths.concat([0]));
    const maxCount = Math.max.apply(null, depths.map(d => byDepth[d].length).concat([1]));
    const colW = 96, rowH = 86;
    const W = Math.max(720, maxCount * colW + 130);
    const H = (maxDepth + 1) * rowH + 34;
    const pos = {};
    depths.forEach(d => {
      const list = byDepth[d].slice().sort((a, b) => a.id.localeCompare(b.id));
      list.forEach((node, i) => {
        pos[node.id] = {
          x: W / 2 + (i - (list.length - 1) / 2) * colW,
          y: 30 + d * rowH
        };
      });
    });
    const childCount = {};
    edges.forEach(edge => { childCount[edge.target] = (childCount[edge.target] || 0) + 1; });
    const parts = ['<svg viewBox="0 0 ' + W + ' ' + H + '" role="img" style="width:' + W + 'px;height:' + H + 'px">'];
    edges.forEach(edge => {
      const a = pos[edge.source], b = pos[edge.target];
      if (!a || !b) return;
      parts.push('<path d="M' + a.x + ' ' + a.y + ' C' + a.x + ' ' + (a.y - 34) + ' ' + b.x + ' ' + (b.y + 34) + ' ' + b.x + ' ' + b.y + '" fill="none" stroke="rgba(148,163,184,.30)" stroke-width="1.1"/>');
    });
    nodes.forEach(node => {
      const p = pos[node.id];
      if (!p) return;
      const color = depthColor(node.depth || 0, maxDepth);
      const r = 5.5 + Math.min(6, (childCount[node.id] || 0) * 0.85);
      const title = node.id + (node.parent ? ' → ' + node.parent : ' (root)') + ' · depth ' + (node.depth || 0);
      parts.push('<g class="atlas-node" data-node="' + attr(node.id) + '"><title>' + h(title) + '</title>' +
        '<circle cx="' + p.x + '" cy="' + p.y + '" r="14" fill="transparent" pointer-events="all"/>' +
        (node.id === state.focusNode ? '<circle cx="' + p.x + '" cy="' + p.y + '" r="' + (r + 4) + '" fill="none" stroke="#fbbf24" stroke-width="1.5"/>' : '') +
        '<circle cx="' + p.x + '" cy="' + p.y + '" r="' + r + '" fill="' + color + '" stroke="#020617" stroke-width="1.4"/>' +
        '<text x="' + p.x + '" y="' + (p.y + r + 12) + '" text-anchor="middle" font-size="9.5" fill="#cbd5e1">' + h(node.id) + '</text></g>');
    });
    parts.push('</svg>');
    return parts.join('');
  }

  function setStatus(text, busy) {
    const el = id('atlas-status');
    if (!el) return;
    el.innerHTML = (busy ? '<span class="atlas-spinner"></span> ' : '') + h(text);
  }
  function downloadJSON() {
    if (!state.data) return;
    const blob = new Blob([JSON.stringify(state.data, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'worldllm_atlas_step_' + (state.data.meta.step || 0) + '.json';
    document.body.appendChild(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1200);
  }
  async function load(force) {
    if (state.loading) return;
    if (state.data && !force) { renderAll(); return; }
    state.loading = true;
    setStatus('Capturing residual stream, attention, MLP activations, probes and steering …', true);
    try {
      const res = await fetch('/atlas', { cache: 'no-store' });
      const data = await res.json();
      if (data.error) throw new Error(data.error);
      state.data = data;
      const lastStream = data.meta.layers.length - 1;
      state.layer = lastStream;
      state.block = Math.max(0, data.meta.n_layer - 1);
      state.prompt = 0;
      state.head = 0;
      state.trajLayer = lastStream;
      state.steerLayer = lastStream;
      state.focusNode = (data.nodes || []).some(node => node.id === 'cat') ? 'cat' : ((data.nodes || [])[0] || {}).id || null;
      setStatus('Snapshot step ' + data.meta.step + ' · ' + data.prompts.length + ' sentences · ' + data.nodes.length + ' concepts · ' + data.meta.n_layer + ' blocks.');
      const dl = id('atlas-download');
      if (dl) dl.disabled = false;
      renderAll();
    } catch (err) {
      setStatus('Analysis failed: ' + String(err.message || err));
    } finally {
      state.loading = false;
    }
  }

  function kpiHTML() {
    if (!state.data) return '';
    const metrics = state.data.metrics || [];
    let bestAcc = null, bestStruct = null;
    metrics.forEach(m => {
      if (m.parent_accuracy != null && (!bestAcc || m.parent_accuracy > bestAcc.parent_accuracy)) bestAcc = m;
      if (m.structure_correlation != null && (!bestStruct || m.structure_correlation > bestStruct.structure_correlation)) bestStruct = m;
    });
    const steer = state.data.steering;
    const wm = state.data.world_model;
    const deep = state.data.deep;
    const causal = state.data.causal;
    const layerIndex = state.layer;
    const nn3 = wm && wm.precision_related && wm.precision_related[layerIndex] ? wm.precision_related[layerIndex][2] : null;
    const graphProc = deep && deep.graph_procrustes ? deep.graph_procrustes[layerIndex] : null;
    const intrinsic = deep && deep.intrinsic_dimension ? deep.intrinsic_dimension[layerIndex] : null;
    const causalMax = causal && causal.layer_effects && causal.layer_effects.length
      ? Math.max.apply(null, causal.layer_effects.map(item => item.delta == null ? 0 : item.delta)) : null;
    const explained = (state.data.pca_explained || []).slice(0, 3).map(value => (value * 100).toFixed(1) + '%').join(' / ');
    const cards = [
      ['snapshot', 'step ' + state.data.meta.step, state.data.meta.layers.length + ' streams · dim ' + state.data.meta.n_embd],
      ['concepts', String((state.data.nodes || []).length), 'ontology nodes with vectors'],
      ['parent probe', bestAcc && bestAcc.parent_accuracy != null ? (bestAcc.parent_accuracy * 100).toFixed(0) + '%' : '–', bestAcc ? 'peak at ' + bestAcc.layer + ' · baseline ' + (bestAcc.parent_baseline * 100).toFixed(0) + '%' : 'no probe'],
      ['structural ρ', bestStruct && bestStruct.structure_correlation != null ? bestStruct.structure_correlation.toFixed(3) : '–', bestStruct ? 'best at ' + bestStruct.layer : 'no graph signal'],
      ['steering Δ', steer && steer.total_effect != null ? steer.total_effect.toFixed(3) : '–', steer ? 'p(' + steer.target + ') at final layer' : 'no direction'],
      ['NN precision@3', nn3 == null ? '–' : (nn3 * 100).toFixed(0) + '%', 'internal neighbours within graph distance 2'],
      ['graph Procrustes', graphProc == null ? '–' : graphProc.toFixed(3), 'selected stream vs graph spectrum'],
      ['TwoNN dimension', intrinsic == null ? '–' : intrinsic.toFixed(2), 'local manifold dimension'],
      ['causal Δ', causalMax == null ? '–' : causalMax.toFixed(3), 'max layer zero-ablation effect'],
      ['PCA variance', explained || '–', 'first three components']
    ];
    return cards.map(item => '<div class="atlas-kpi"><div class="k">' + h(item[0]) + '</div><div class="v">' + h(item[1]) + '</div><div class="s">' + h(item[2]) + '</div></div>').join('');
  }

  function renderGeometry() {
    const el = id('atlas-pane-geometry');
    if (!el) return;
    if (!state.data) { el.innerHTML = '<div class="atlas-empty">Analyze a snapshot to open the atlas.</div>'; return; }
    const data = state.data;
    const layers = data.meta.layers;
    const layerOptions = layers.map((name, i) => '<option value="' + i + '"' + (i === state.layer ? ' selected' : '') + '>' + h(name) + '</option>').join('');
    const metricsRows = (data.metrics || []).map(m => {
      const acc = m.parent_accuracy == null ? '–' : (m.parent_accuracy * 100).toFixed(1) + '%';
      const accCls = m.parent_accuracy != null && m.parent_baseline != null && m.parent_accuracy >= m.parent_baseline ? 'good' : 'warn';
      return '<tr><td>' + h(m.layer) + '</td><td class="num">' + (m.relation_concentration == null ? '–' : m.relation_concentration.toFixed(3)) + '</td>' +
        '<td class="num">' + (m.cv_r2 == null ? '–' : m.cv_r2.toFixed(3)) + '</td>' +
        '<td class="num ' + accCls + '">' + acc + '</td><td class="num">' + (m.parent_baseline == null ? '–' : (m.parent_baseline * 100).toFixed(1) + '%') + '</td>' +
        '<td class="num">' + (m.structure_correlation == null ? '–' : m.structure_correlation.toFixed(3)) + '</td></tr>';
    }).join('');
    el.innerHTML =
      '<div class="atlas-grid two">' +
        '<div class="atlas-card"><h3>The situs</h3>' +
          '<div class="atlas-caption">The ontology graph that generated the text. Every training sentence is a path or a statement inside this graph. <b>This graph is layer-free:</b> it is the data-generating situs, not a model state. The stream selector on the right applies to the internal concept vectors.</div>' +
          '<div class="atlas-graph-scroll">' + graphSVG(data) + '</div>' +
          '<div class="atlas-equation">' + math('G=(V,E),\\quad (u\\to v)\\in E \\iff u \\text{ is a } v', true) + '</div>' +
        '</div>' +
        '<div class="atlas-card"><h3>Concept vectors <span class="atlas-badge" id="atlas-concept-stream">stream: —</span></h3>' +
          '<div class="atlas-caption">Each node becomes a mean residual-stream state. Rotate the 3D view; the is-a edges are drawn on top. If the representation is a homomorphism, edges should become consistent directions. This is the linear representation hypothesis (Park, Choe & Veitch, 2024).</div>' +
          '<div class="atlas-controls"><label>stream <select id="atlas-layer">' + layerOptions + '</select></label>' +
          '<label>view <select id="atlas-view"><option' + (state.geoView === '2d' ? ' selected' : '') + ' value="2d">2D</option><option' + (state.geoView === '3d' ? ' selected' : '') + ' value="3d">3D</option></select></label>' +
          '<label class="check"><input type="checkbox" id="atlas-edges"' + (state.showEdges ? ' checked' : '') + '> is-a edges</label>' +
          '<label class="check"><input type="checkbox" id="atlas-fit"' + (state.showFit ? ' checked' : '') + '> linear-fit residuals</label></div>' +
          '<canvas id="atlas-concept-canvas" class="atlas-canvas" style="height:430px"></canvas>' +
          '<div class="atlas-legend"><span><i style="background:#fbbf24"></i>root</span><span><i style="background:#38bdf8"></i>depth 1</span><span><i style="background:#a78bfa"></i>depth 2</span><span><i style="background:#fb7185"></i>depth 3+</span><span><i style="background:#fb7185;opacity:.55"></i>dashed = residual of h(parent) ≈ h(child)+d</span></div>' +
          '<div class="atlas-equation">' + math('h_l(v)=\\frac{1}{|T_v|}\\sum_{t\\in T_v} H_l(v,t)', true) + '</div>' +
        '</div>' +
      '</div>' +
      '<div class="atlas-card wide"><h3>Network localization <span class="atlas-badge" id="atlas-local-title">click a node</span></h3>' +
        '<div class="atlas-caption"><b>Click any node in the situs graph.</b> This panel shows where that concept lives across layers: its residual-neuron profile, its MLP-unit profile, the nearest internal concept per layer, and a layer × concept co-activation map. Use it to see whether a concept is concentrated in one block or shared across several layers.</div>' +
        '<div class="atlas-grid two">' +
          '<div class="atlas-card"><h3>Residual neurons</h3><canvas id="atlas-local-res-canvas" class="atlas-canvas heat" style="height:250px"></canvas></div>' +
          '<div class="atlas-card"><h3>MLP units</h3><canvas id="atlas-local-mlp-canvas" class="atlas-canvas heat" style="height:250px"></canvas></div>' +
        '</div>' +
        '<h3 style="margin-top:14px">Co-activation with other concepts</h3>' +
        '<canvas id="atlas-local-coact-canvas" class="atlas-canvas heat" style="height:280px"></canvas>' +
        '<div id="atlas-local-summary" class="atlas-human" style="margin-top:8px"></div>' +
        '<div class="atlas-equation">' + math('\\mathrm{coact}_l(v,u)=\\cos(h_l(v),h_l(u)),\\quad \\mathrm{top}_l(v)=\\mathrm{argsort}(|\\mathrm{MLP}_l(v)|)', true) + '</div>' +
      '</div>' +
      '<div class="atlas-grid two">' +
        '<div class="atlas-card"><h3>Linear homomorphism test</h3>' +
          '<div class="atlas-caption">We do not assume linearity — we measure it. Relation concentration is the mean resultant length of parent−child directions. CV R² fits a diagonal affine map with 5-fold cross-validation. The parent probe is a leave-one-out nearest-centroid classifier.</div>' +
          '<table class="atlas-table"><thead><tr><th>stream</th><th>relation conc.</th><th>CV R²</th><th>parent probe</th><th>baseline</th><th>structural ρ</th></tr></thead><tbody>' + metricsRows + '</tbody></table>' +
          '<div class="atlas-equation">' + math('h_l(\\mathrm{parent}) \\approx a_l \\odot h_l(\\mathrm{child}) + b_l', true) + '</div>' +
          '<div class="atlas-note">A value near 1 for concentration means all is-a edges point in nearly the same direction. A positive structural ρ means the cosine geometry of concepts mirrors graph ancestry.</div>' +
        '</div>' +
        '<div class="atlas-card"><h3>Structural alignment</h3>' +
          '<div class="atlas-caption">Cosine similarity between concept vectors at the selected stream. Compare this matrix with the graph: blocks should correspond to branches.</div>' +
          '<canvas id="atlas-struct-canvas" class="atlas-canvas heat" style="height:360px"></canvas>' +
          '<div class="atlas-equation">' + math('S_{uv}=\\cos(h_l(u),h_l(v)),\\quad \\rho=\\mathrm{Spearman}(S_{uv},\\mathbf{1}[u\\prec v])', true) + '</div>' +
        '</div>' +
      '</div>';
    const layerSel = id('atlas-layer');
    const viewSel = id('atlas-view');
    const edgeBox = id('atlas-edges');
    const fitBox = id('atlas-fit');
    if (layerSel) layerSel.addEventListener('change', () => { state.layer = Number(layerSel.value); updateStreamBadge(); drawConcept(); drawStructure(); refocus('atlas-layer'); });
    if (viewSel) viewSel.addEventListener('change', () => { state.geoView = viewSel.value; drawConcept(); });
    if (edgeBox) edgeBox.addEventListener('change', () => { state.showEdges = edgeBox.checked; drawConcept(); });
    if (fitBox) fitBox.addEventListener('change', () => { state.showFit = fitBox.checked; drawConcept(); });
    drawConcept();
    drawStructure();
    drawLocalization();
    bindGraphNodes(el);
    renderMathIn(el);
  }

  function bindGraphNodes(root) {
    if (!root) return;
    root.querySelectorAll('.atlas-node[data-node]').forEach(group => {
      if (group._atlasNodeBound) return;
      group._atlasNodeBound = true;
      group.addEventListener('click', () => setFocusNode(group.getAttribute('data-node')));
    });
  }

  function setFocusNode(nodeId) {
    if (!nodeId) return;
    state.focusNode = nodeId;
    const select = id('atlas-arrow-concept');
    if (select) select.value = nodeId;
    if (!state.data) return;
    if (state.tab === 'geometry') { drawConcept(); drawStructure(); drawLocalization(); }
    else if (state.tab === 'objects') { drawObjectMap(); drawObjectRows(); }
    else if (state.tab === 'world') { drawNeighborGraph(); drawQuiver(); }
    else if (state.tab === 'arrows') { drawBipartite(); drawQuiver(); drawLayerFan(); }
    else if (state.tab === 'interventions') { renderInterventions(); }
  }

  function drawLocalization() {
    const data = state.data;
    const title = id('atlas-local-title');
    const resCanvas = id('atlas-local-res-canvas');
    const mlpCanvas = id('atlas-local-mlp-canvas');
    const coactCanvas = id('atlas-local-coact-canvas');
    const summary = id('atlas-local-summary');
    if (!data || !resCanvas) return;
    const nodes = data.nodes || [];
    const vectors = data.concept_vectors || [];
    const mlpVectors = data.concept_mlp_vectors || [];
    if (!nodes.length || !vectors.length) {
      if (title) title.textContent = 'no ontology';
      return;
    }
    const focusIndex = Math.max(0, nodes.findIndex(node => node.id === state.focusNode));
    const focus = nodes[focusIndex];
    if (!focus) return;
    if (title) title.textContent = focus.id + (focus.parent ? ' → ' + focus.parent : ' · root');
    const layers = data.meta.layers || [];
    const residual = vectors.map(layer => layer[focusIndex] || []);
    const dimCount = residual.length ? residual[0].length : 0;
    const dimScore = Array.from({ length: dimCount }, (_, dim) =>
      residual.reduce((sum, vector) => sum + Math.abs(vector[dim] || 0), 0)
    );
    const topDims = dimScore.map((score, dim) => ({ dim, score }))
      .sort((a, b) => b.score - a.score).slice(0, 24).map(item => item.dim);
    const resMatrix = residual.map(vector => topDims.map(dim => vector[dim] == null ? 0 : vector[dim]));
    drawHeatmap(resCanvas, resMatrix, {
      height: 250, kind: 'diverging',
      rowLabels: layers, colLabels: topDims.map(dim => 'd' + dim),
      rowEvery: 1, colEvery: 1, hitLabel: true
    });
    const blocks = mlpVectors.length ? mlpVectors[0].length : 0;
    const unitCount = mlpVectors.length && mlpVectors[0][focusIndex] ? mlpVectors[0][focusIndex].length : 0;
    const mlpResidual = mlpVectors.map(layer => layer[focusIndex] || []);
    const unitScore = Array.from({ length: unitCount }, (_, unit) =>
      mlpResidual.reduce((sum, vector) => sum + Math.abs(vector[unit] || 0), 0)
    );
    const topUnits = unitScore.map((score, unit) => ({ unit, score }))
      .sort((a, b) => b.score - a.score).slice(0, 24).map(item => item.unit);
    const mlpMatrix = mlpResidual.map(vector => topUnits.map(unit => vector[unit] == null ? 0 : vector[unit]));
    if (mlpCanvas) {
      drawHeatmap(mlpCanvas, mlpMatrix, {
        height: 250, kind: 'diverging',
        rowLabels: layers.slice(1), colLabels: topUnits.map(unit => 'u' + unit),
        rowEvery: 1, colEvery: 1, hitLabel: true
      });
    }
    // co-activation columns: most similar concepts on average, plus the parent
    const focusVectors = vectors.map(layer => layer[focusIndex] || []);
    const similarities = nodes.map((node, i) => {
      if (i === focusIndex) return null;
      const mean = focusVectors.reduce((sum, vector, layer) => {
        const other = vectors[layer][i] || [];
        return sum + cosineVectors(vector, other);
      }, 0) / Math.max(1, focusVectors.length);
      return { id: node.id, index: i, mean };
    }).filter(Boolean).sort((a, b) => b.mean - a.mean);
    const chosen = similarities.slice(0, 11);
    const parentEntry = focus.parent ? similarities.find(item => item.id === focus.parent) : null;
    if (parentEntry && !chosen.some(item => item.id === parentEntry.id)) chosen[chosen.length - 1] = parentEntry;
    const coactMatrix = vectors.map((layer, layerIndex) =>
      chosen.map(item => cosineVectors(layer[focusIndex] || [], layer[item.index] || []))
    );
    if (coactCanvas) {
      drawHeatmap(coactCanvas, coactMatrix, {
        height: 280, kind: 'sequential', from: '#0b1220', to: '#38bdf8',
        rowLabels: layers, colLabels: chosen.map(item => item.id),
        rowEvery: 1, colEvery: 1, hitLabel: true
      });
    }
    // summary text
    const perLayerDims = residual.map((vector, layer) =>
      topDims.slice().sort((a, b) => Math.abs(vector[b] || 0) - Math.abs(vector[a] || 0))
        .slice(0, 3).map(dim => 'd' + dim + '=' + fmt(vector[dim], 2)).join(' ')
    );
    const perBlockUnits = mlpResidual.map((vector, block) =>
      topUnits.slice().sort((a, b) => Math.abs(vector[b] || 0) - Math.abs(vector[a] || 0))
        .slice(0, 3).map(unit => 'u' + unit + '=' + fmt(vector[unit], 2)).join(' ')
    );
    const nearest = ((data.identity && data.identity.nearest) || []).map((layerNearest, layer) => {
      const item = layerNearest[focusIndex] || {};
      return '<b>' + h(layers[layer]) + '</b>: ' + h(item.id || '–') + ' (cos ' + fmt(item.cosine, 2) + ')';
    }).join(' · ');
    let parentLayers = '';
    if (focus.parent) {
      const parentIndex = nodes.findIndex(node => node.id === focus.parent);
      if (parentIndex >= 0) {
        const scores = vectors.map((layer, layerIndex) => ({
          layer: layers[layerIndex],
          value: cosineVectors(layer[focusIndex] || [], layer[parentIndex] || [])
        }));
        const top = scores.slice().sort((a, b) => b.value - a.value).slice(0, 3);
        parentLayers = '<br><b>closest to parent</b>: ' + top.map(item => h(item.layer) + ' (' + fmt(item.value, 2) + ')').join(' · ');
      }
    }
    if (summary) {
      summary.innerHTML =
        '<b>top residual neurons</b><br>' + perLayerDims.map((text, layer) => h(layers[layer]) + ': ' + text).join(' · ') +
        '<br><b>top MLP units</b><br>' + perBlockUnits.map((text, block) => h(layers[block + 1]) + ': ' + text).join(' · ') +
        '<br><b>nearest internal concept per layer</b><br>' + nearest + parentLayers;
    }
  }

  function drawConcept() {
    const canvas = id('atlas-concept-canvas');
    if (!canvas || !state.data) return;
    const data = state.data;
    const conceptBadge = id('atlas-concept-stream');
    if (conceptBadge) conceptBadge.textContent = 'stream: ' + (data.meta.layers[state.layer] || '—');
    const nodes = data.nodes || [];
    const coords = (data.concept_pca || [])[state.layer] || [];
    if (!nodes.length || !coords.length) {
      const ctx = canvas.getContext('2d');
      const size = prep(canvas, 430);
      label(size.ctx, 'no concept vectors for this data file', size.w / 2, size.h / 2, '#64748b', 12, 'center');
      return;
    }
    const maxDepth = Math.max.apply(null, nodes.map(n => n.depth || 0).concat([0]));
    const index = {};
    nodes.forEach((node, i) => { index[node.id] = i; });
    const points = nodes.map((node, i) => {
      const c = coords[i] || [0, 0, 0];
      const selected = node.id === state.focusNode;
      return {
        x: c[0], y: c[1], z: c[2], label: node.id,
        color: depthColor(node.depth || 0, maxDepth), r: (selected ? 6.2 : 4.5) + Math.min(3, (node.siblings || []).length * 0.12),
        ring: selected,
        html: '<b>' + esc(node.id) + '</b><br>parent: ' + esc(node.parent || '—') + '<br>depth: ' + (node.depth || 0)
      };
    });
    const lines = [];
    const edgePairs = [];
    (data.edges || []).forEach(edge => {
      if (index[edge.source] == null || index[edge.target] == null) return;
      const a = coords[index[edge.source]], b = coords[index[edge.target]];
      if (!a || !b) return;
      edgePairs.push([a, b]);
      if (state.showEdges) lines.push({ points: [{ x: a[0], y: a[1], z: a[2] }, { x: b[0], y: b[1], z: b[2] }], color: 'rgba(148,163,184,.55)', width: 1, alpha: 0.45 });
    });
    if (state.showFit && edgePairs.length) {
      const mean = [0, 0, 0];
      edgePairs.forEach(pair => { for (let d = 0; d < 3; d++) mean[d] += (pair[1][d] - pair[0][d]) / edgePairs.length; });
      edgePairs.forEach(pair => {
        const a = pair[0], b = pair[1];
        const pred = [a[0] + mean[0], a[1] + mean[1], a[2] + mean[2]];
        lines.push({
          points: [{ x: pred[0], y: pred[1], z: pred[2] }, { x: b[0], y: b[1], z: b[2] }],
          color: '#fb7185', width: 1.1, alpha: 0.55, dash: [4, 4]
        });
      });
    }
    if (state.geoView === '3d') draw3D(canvas, { points, lines }, { height: 430, labels: true, labelSize: 9 });
    else draw2D(canvas, { points, lines }, { height: 430, labels: true, labelSize: 10 });
    updateStreamBadge();
  }

  function drawStructure() {
    const canvas = id('atlas-struct-canvas');
    if (!canvas || !state.data) return;
    const nodes = state.data.nodes || [];
    const vectors = ((state.data.concept_vectors || [])[state.layer]) || [];
    if (!nodes.length || !vectors.length) return;
    const matrix = vectors.map(a => vectors.map(b => {
      let dot = 0, na = 0, nb = 0;
      for (let i = 0; i < a.length; i++) { dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
      return dot / Math.sqrt((na || 1) * (nb || 1));
    }));
    drawHeatmap(canvas, matrix, {
      height: 360, kind: 'sequential', from: '#0b1220', to: '#34d399',
      rowLabels: nodes.map(n => n.id), colLabels: nodes.map(n => n.id),
      rowEvery: 2, colEvery: 3, hitLabel: true
    });
  }

  function updateStreamBadge() {
    if (!state.data) return;
    const layers = state.data.meta.layers || [];
    const text = 'stream: ' + (layers[state.layer] || '—') + ' · ' + (state.layer + 1) + '/' + layers.length;
    const badge = id('atlas-stream-badge');
    if (badge) badge.textContent = text;
    const badge2 = id('atlas-obj-stream');
    if (badge2) badge2.textContent = text;
  }

  function fingerprintSVG(vector) {
    if (!vector || !vector.length) return '<span class="muted">no vector</span>';
    const max = Math.max.apply(null, vector.map(value => Math.abs(value)).concat([1e-9]));
    const w = 170, h = 20, step = w / vector.length;
    let rects = '';
    vector.forEach((value, i) => {
      const t = value / max;
      const color = t >= 0 ? mix('#0b1220', '#fb7185', Math.min(1, t)) : mix('#0b1220', '#38bdf8', Math.min(1, -t));
      rects += '<rect x="' + (i * step).toFixed(2) + '" y="0" width="' + (step + 0.35).toFixed(2) + '" height="' + h + '" fill="' + color + '"/>';
    });
    return '<svg class="atlas-fingerprint" viewBox="0 0 ' + w + ' ' + h + '" preserveAspectRatio="none">' + rects + '</svg>';
  }

  function renderObjects() {
    const el = id('atlas-pane-objects');
    if (!el) return;
    if (!state.data) { el.innerHTML = '<div class="atlas-empty">Analyze a snapshot first.</div>'; return; }
    const data = state.data;
    const identity = data.identity;
    const nodes = data.nodes || [];
    if (!identity || !nodes.length) {
      el.innerHTML = '<div class="atlas-empty">This data file has no ontology sidecar, so there are no real objects to map.</div>';
      return;
    }
    const layers = data.meta.layers;
    const layerOptions = layers.map((name, i) => '<option value="' + i + '"' + (i === state.layer ? ' selected' : '') + '>' + h(name) + '</option>').join('');
    const selfRate = (identity.self_rate[state.layer] || 0) * 100;
    const parentRate = (identity.parent_rate[state.layer] || 0) * 100;
    const align = identity.token_alignment[state.layer];
    const closest = identity.closest_pair[state.layer] || {};
    const probe = (data.metrics[state.layer] || {}).parent_accuracy;
    const summary = [
      ['objects recovered', selfRate.toFixed(0) + '%', 'top-1 decoded token = the real object'],
      ['parent recovered', parentRate.toFixed(0) + '%', 'top-1 decoded token = its parent'],
      ['min pair cosine', identity.min_pair_cosine[state.layer] == null ? '–' : identity.min_pair_cosine[state.layer].toFixed(3), closest.a ? 'closest: ' + closest.a + ' / ' + closest.b : ''],
      ['token alignment', align == null ? '–' : align.toFixed(3), 'cos(h, embedding of the object word)'],
      ['parent probe', probe == null ? '–' : (probe * 100).toFixed(0) + '%', 'linear read-out at this stream']
    ].map(item => '<div class="atlas-metric"><div class="k">' + h(item[0]) + '</div><div class="v">' + h(item[1]) + '</div><div class="s">' + h(item[2]) + '</div></div>').join('');
    el.innerHTML =
      '<div class="atlas-card wide"><h3>Objects ↔ internal states</h3>' +
        '<div class="atlas-caption">The situs graph is layer-free. This pane asks the sharper question: <b>at this stream, can each real object be found again as a distinct internal object?</b> A green badge means the internal concept decodes to the same word. The fingerprint is the raw residual vector; hovering a row and clicking it highlights the object in the map. Self-decode is necessary but not sufficient: even a random model preserves the input token, so read it together with the parent probe, nearest-other structure and steering.</div>' +
        '<div class="atlas-controls"><label>stream <select id="atlas-obj-layer">' + layerOptions + '</select></label><span class="atlas-badge" id="atlas-obj-stream">stream: —</span></div>' +
        '<div class="atlas-metrics">' + summary + '</div>' +
      '</div>' +
      '<div class="atlas-grid two">' +
        '<div class="atlas-card"><h3>Identity across streams</h3>' +
          '<div class="atlas-caption">Where does the 1:1 object survive? Green is self-decode (the internal concept still decodes to its own word), violet is parent-decode, amber is the linear parent probe.</div>' +
          '<canvas id="atlas-identity-canvas" class="atlas-canvas" style="height:300px"></canvas>' +
          '<div class="atlas-legend"><span><i style="background:#34d399"></i>self-decode</span><span><i style="background:#a78bfa"></i>parent-decode</span><span><i style="background:#fbbf24"></i>parent probe</span></div>' +
          '<div class="atlas-equation">' + math('\\mathrm{self}_l=\\frac{1}{|V|}\\sum_{v\\in V}\\mathbf{1}[\\mathrm{top1}(W_U\\,\\mathrm{LN}_f(h_l(v)))=v]', true) + '</div>' +
        '</div>' +
        '<div class="atlas-card"><h3>Internal map at selected stream</h3>' +
          '<div class="atlas-caption">Concept PCA at the selected stream. Click a table row to ring the corresponding internal object.</div>' +
          '<canvas id="atlas-objects-canvas" class="atlas-canvas" style="height:300px"></canvas>' +
          '<div id="atlas-object-detail" class="atlas-human" style="margin-top:8px"></div>' +
        '</div>' +
      '</div>' +
      '<div class="atlas-card wide"><h3>Token directions · PCA, neighbours, Voronoi</h3>' +
        '<div class="atlas-caption">Project the learned <b>token embeddings</b> to two dimensions. Arrows show each token direction from the centre; the optional Voronoi map shows which token owns each region of the projection. The table gives the nearest tokens in the original high-dimensional space, which is the safer geometric read.</div>' +
        '<div class="atlas-controls"><label class="check"><input id="atlas-token-arrows" type="checkbox" checked> direction arrows</label><label class="check"><input id="atlas-token-voronoi" type="checkbox"> voronoi map</label></div>' +
        '<canvas id="atlas-token-pca" class="atlas-canvas" style="height:430px"></canvas>' +
        '<div id="atlas-token-neighbors" class="atlas-human" style="margin-top:10px"></div>' +
      '</div>' +
      '<div class="atlas-card wide"><h3>1:1 correspondence table</h3>' +
        '<div class="atlas-caption">Each row is one real object. <b>fingerprint</b> = raw concept vector (blue negative, rose positive). <b>decodes to</b> = top <i>word</i> token from the final unembedding. <b>nearest other</b> = the closest other concept — a direct measure of how distinct the internal objects are.</div>' +
        '<div style="overflow:auto"><table class="atlas-table"><thead><tr><th>real object</th><th>parent</th><th>internal fingerprint</th><th>decodes to</th><th>self?</th><th>embed cos</th><th>nearest other</th><th>cos</th></tr></thead><tbody id="atlas-object-rows"></tbody></table></div>' +
      '</div>';
    const layerSel = id('atlas-obj-layer');
    if (layerSel) layerSel.addEventListener('change', () => {
      state.layer = Number(layerSel.value);
      updateStreamBadge();
      renderObjects();
      refocus('atlas-obj-layer');
    });
    if (!state.focusNode || !nodes.some(node => node.id === state.focusNode)) {
      state.focusNode = nodes.some(node => node.id === 'cat') ? 'cat' : nodes[0].id;
    }
    drawIdentity();
    drawObjectMap();
    drawObjectRows();
    drawTokenPca();
    updateStreamBadge();
    ['atlas-token-arrows', 'atlas-token-voronoi'].forEach(controlId => {
      const control = id(controlId);
      if (control) control.addEventListener('change', () => drawTokenPca());
    });
    renderMathIn(el);
  }

  function drawIdentity() {
    const canvas = id('atlas-identity-canvas');
    if (!canvas || !state.data || !state.data.identity) return;
    const identity = state.data.identity;
    const metrics = state.data.metrics || [];
    const series = [
      { color: '#34d399', width: 2.2, points: identity.self_rate.map((v, i) => [i, v || 0]) },
      { color: '#a78bfa', width: 2.0, points: identity.parent_rate.map((v, i) => [i, v || 0]) },
      { color: '#fbbf24', width: 1.6, alpha: 0.8, points: metrics.map((m, i) => [i, m.parent_accuracy == null ? 0 : m.parent_accuracy]) }
    ];
    drawLineChart(canvas, series, { height: 300, xMin: 0, xMax: Math.max(1, identity.self_rate.length - 1), yMin: 0, yMax: 1, xlabel: 'stream', ylabel: 'rate' });
  }

  function drawObjectMap() {
    const canvas = id('atlas-objects-canvas');
    if (!canvas || !state.data) return;
    const data = state.data;
    const nodes = data.nodes || [];
    const coords = (data.concept_pca || [])[state.layer] || [];
    if (!nodes.length || !coords.length) return;
    const maxDepth = Math.max.apply(null, nodes.map(n => n.depth || 0).concat([0]));
    const points = nodes.map((node, i) => ({
      x: coords[i][0], y: coords[i][1], z: coords[i][2], label: node.id,
      color: depthColor(node.depth || 0, maxDepth), r: node.id === state.focusNode ? 6 : 4.2,
      ring: node.id === state.focusNode,
      html: '<b>' + h(node.id) + '</b><br>parent: ' + h(node.parent || '—') + '<br>stream: ' + h(data.meta.layers[state.layer])
    }));
    const index = {};
    nodes.forEach((node, i) => { index[node.id] = i; });
    const lines = [];
    (data.edges || []).forEach(edge => {
      if (index[edge.source] == null || index[edge.target] == null) return;
      const a = coords[index[edge.source]], b = coords[index[edge.target]];
      if (!a || !b) return;
      lines.push({ points: [{ x: a[0], y: a[1], z: a[2] }, { x: b[0], y: b[1], z: b[2] }], color: 'rgba(148,163,184,.4)', width: 1, alpha: 0.35 });
    });
    draw2D(canvas, { points, lines }, { height: 300, labels: true, labelSize: 9 });
  }

  function pca2D(vectors) {
    if (!vectors.length) return { coords: [], components: [] };
    const n = vectors.length, d = vectors[0].length;
    if (!d) return { coords: vectors.map(() => [0, 0]), components: [] };
    const mean = new Array(d).fill(0);
    vectors.forEach(vector => { for (let j = 0; j < d; j++) mean[j] += vector[j] / n; });
    const centered = vectors.map(vector => vector.map((value, j) => value - mean[j]));
    function dot(a, b) { let sum = 0; for (let i = 0; i < a.length; i++) sum += a[i] * b[i]; return sum; }
    function norm(a) { return Math.sqrt(dot(a, a)) || 1; }
    function component(rows) {
      let vector = rows[0].map((_, j) => 1 / (j + 1));
      vector = vector.map(value => value / norm(vector));
      for (let iter = 0; iter < 60; iter++) {
        const next = new Array(d).fill(0);
        rows.forEach(row => { const projection = dot(row, vector); for (let j = 0; j < d; j++) next[j] += projection * row[j]; });
        const length = norm(next);
        if (!length) break;
        vector = next.map(value => value / length);
      }
      return vector;
    }
    const first = component(centered);
    const secondRows = centered.map(row => {
      const projection = dot(row, first);
      return row.map((value, j) => value - projection * first[j]);
    });
    const second = component(secondRows);
    return {
      coords: centered.map(row => [dot(row, first), dot(row, second)]),
      components: [first, second]
    };
  }

  function cosine(a, b) {
    let dot = 0, na = 0, nb = 0;
    for (let i = 0; i < a.length; i++) {
      dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i];
    }
    return dot / Math.sqrt((na || 1) * (nb || 1));
  }

  function tokenNeighbours(data, labels, vectors, k) {
    return vectors.map((vector, i) => {
      const ranked = vectors.map((other, j) => ({ label: labels[j], cosine: cosine(vector, other), index: j }))
        .filter(item => item.index !== i)
        .sort((a, b) => b.cosine - a.cosine)
        .slice(0, k);
      return { label: labels[i], nearest: ranked };
    });
  }

  function drawTokenPca() {
    const canvas = id('atlas-token-pca');
    if (!canvas || !state.data) return;
    const data = state.data;
    const nodes = data.nodes || [];
    const allVectors = data.token_vectors || [];
    const labels = [], vectors = [];
    allVectors.forEach((vector, i) => {
      if (!vector || !vector.length) return;
      labels.push((nodes[i] && nodes[i].id) || ('token ' + i));
      vectors.push(vector);
    });
    if (!vectors.length) {
      const size = prep(canvas, 430);
      label(size.ctx, 'no token embeddings stored in this snapshot', size.w / 2, size.h / 2, '#64748b', 12, 'center');
      return;
    }
    const projection = pca2D(vectors);
    const palette = ['#38bdf8', '#a78bfa', '#34d399', '#fbbf24', '#fb7185', '#22d3ee', '#f472b6'];
    const neighbours = tokenNeighbours(data, labels, vectors, 3);
    const arrows = id('atlas-token-arrows');
    const voronoi = id('atlas-token-voronoi');
    const showArrows = !arrows || arrows.checked;
    const showVoronoi = !!(voronoi && voronoi.checked);
    const points = labels.map((token, i) => ({
      x: projection.coords[i][0], y: projection.coords[i][1], z: 0,
      label: token, color: palette[i % palette.length], r: 4.2,
      html: '<b>' + h(token) + '</b><br>nearest: ' + h(neighbours[i].nearest.map(item => item.label + ' (' + item.cosine.toFixed(2) + ')').join(', '))
    }));
    const lines = showArrows ? points.map(point => ({
      points: [{ x: 0, y: 0, z: 0 }, point], color: withAlpha(point.color, 0.35), width: 1, alpha: 0.4
    })) : [];
    draw2D(canvas, { points, lines }, {
      height: 430, labels: true, labelSize: 9, voronoi: showVoronoi
    });
    const host = id('atlas-token-neighbors');
    if (host) {
      host.innerHTML = '<div class="atlas-caption">Nearest tokens in the original embedding space (cosine). This is not the 2-D projection; it is the real geometry.</div>' +
        '<div style="overflow:auto"><table class="atlas-table"><thead><tr><th>token</th><th>nearest 1</th><th>nearest 2</th><th>nearest 3</th></tr></thead><tbody>' +
        neighbours.map(item => '<tr><td><code>' + h(item.label) + '</code></td>' +
          item.nearest.map(near => '<td>' + h(near.label) + ' <span class="muted">' + near.cosine.toFixed(3) + '</span></td>').join('') +
          '</tr>').join('') +
        '</tbody></table></div>';
    }
  }

  function drawObjectRows() {
    const tbody = id('atlas-object-rows');
    if (!tbody || !state.data || !state.data.identity) return;
    const data = state.data;
    const nodes = data.nodes || [];
    const identity = data.identity;
    const vectors = (data.concept_vectors || [])[state.layer] || [];
    const decode = (identity.decode || [])[state.layer] || [];
    const nearest = (identity.nearest || [])[state.layer] || [];
    const rows = nodes.map((node, i) => {
      const top = (decode[i] || [])[0];
      const self = top && top.token === node.id;
      const near = nearest[i] || {};
      const tokenVector = (data.token_vectors || [])[i];
      const conceptVector = vectors[i] || [];
      let embedCos = null;
      if (tokenVector && conceptVector.length === tokenVector.length) {
        let dot = 0, na = 0, nb = 0;
        for (let d = 0; d < conceptVector.length; d++) {
          dot += conceptVector[d] * tokenVector[d];
          na += conceptVector[d] * conceptVector[d];
          nb += tokenVector[d] * tokenVector[d];
        }
        embedCos = dot / Math.sqrt((na || 1) * (nb || 1));
      }
      return '<tr class="atlas-object-row' + (node.id === state.focusNode ? ' selected' : '') + '" data-node="' + attr(node.id) + '">' +
        '<td><b>' + h(node.id) + '</b><br><span class="muted">depth ' + (node.depth || 0) + '</span></td>' +
        '<td>' + h(node.parent || '—') + '</td>' +
        '<td style="min-width:140px">' + fingerprintSVG(vectors[i]) + '</td>' +
        '<td>' + (top ? '<span class="atlas-badge' + (self ? ' self' : ' other') + '">' + h(top.token) + '</span> <span class="muted">' + fmt(top.p, 2) + '</span>' : '–') + '</td>' +
        '<td>' + (self ? '<span class="badge ok">yes</span>' : '<span class="badge bad">no</span>') + '</td>' +
        '<td class="num">' + (embedCos == null ? '–' : fmt(embedCos, 3)) + '</td>' +
        '<td>' + h(near.id || '–') + '</td>' +
        '<td class="num">' + (near.cosine == null ? '–' : fmt(near.cosine, 3)) + '</td>' +
        '</tr>';
    }).join('');
    tbody.innerHTML = rows;
    tbody.querySelectorAll('.atlas-object-row').forEach(row => {
      row.addEventListener('click', () => {
        state.focusNode = row.getAttribute('data-node');
        tbody.querySelectorAll('.atlas-object-row').forEach(other => other.classList.toggle('selected', other === row));
        drawObjectMap();
        drawObjectDetail();
      });
    });
    drawObjectDetail();
  }

  function drawObjectDetail() {
    const el = id('atlas-object-detail');
    if (!el || !state.data || !state.data.identity) return;
    const data = state.data;
    const nodes = data.nodes || [];
    const node = nodes.find(item => item.id === state.focusNode) || nodes[0];
    if (!node) return;
    const index = nodes.indexOf(node);
    const vectors = (data.concept_vectors || [])[state.layer] || [];
    const vector = vectors[index] || [];
    const ranked = vector.map((value, dim) => ({ dim, value })).sort((a, b) => Math.abs(b.value) - Math.abs(a.value)).slice(0, 6);
    const decodeAll = (data.identity.decode || []).map((layerRows, layer) =>
      '<li>' + h(data.meta.layers[layer]) + ': ' + ((layerRows[index] || []).slice(0, 3).map(item => '<span class="atlas-badge">' + h(item.token) + '</span> ' + fmt(item.p, 2)).join(' · ') || '–') + '</li>'
    ).join('');
    el.innerHTML = '<b>' + h(node.id) + '</b> · parent ' + h(node.parent || '—') + '<br>' +
      '<span class="muted">top dimensions at ' + h(data.meta.layers[state.layer]) + ':</span> ' +
      ranked.map(item => 'd' + item.dim + '=' + fmt(item.value, 2)).join(', ') +
      '<br><span class="muted">decodes to, per stream:</span><ul style="margin:4px 0 0;padding-left:16px;line-height:1.7">' + decodeAll + '</ul>';
  }

  function vectorNorm(vector) {
    return Math.sqrt((vector || []).reduce((sum, value) => sum + value * value, 0));
  }

  function renderWorldModel() {
    const el = id('atlas-pane-world');
    if (!el) return;
    if (!state.data) { el.innerHTML = '<div class="atlas-empty">Analyze a snapshot first.</div>'; return; }
    const data = state.data;
    const wm = data.world_model;
    const causal = data.causal;
    if (!wm || !causal) {
      el.innerHTML = '<div class="atlas-empty">This data file has no ontology sidecar, so graph-vs-representation and causal panels are unavailable. Residual trajectories, attention and FFN still work.</div>';
      return;
    }
    const layers = data.meta.layers;
    const layerOptions = layers.map((name, i) => '<option value="' + i + '"' + (i === state.layer ? ' selected' : '') + '>' + h(name) + '</option>').join('');
    const promptOptions = data.prompts.map((p, i) => '<option value="' + i + '"' + (i === state.prompt ? ' selected' : '') + '>' + h(p.text) + '</option>').join('');
    const currentMargins = wm.margins[state.layer] || {};
    const rankNow = wm.effective_rank[state.layer];
    const bestRelated = Math.max.apply(null, wm.precision_related[state.layer] || [0]);
    el.innerHTML =
      '<div style="display:flex;justify-content:flex-end;margin-bottom:8px"><button class="ghost small" onclick="if(window.applyRoute) applyRoute(\'prolog\', null, true); else window.location.hash=\'#prolog\'">Switch to Prolog logic →</button></div>' +
      '<div class="atlas-card wide"><h3>Internal neighborhoods ↔ ontology</h3>' +
        '<div class="atlas-caption"><b>What is plotted:</b> nodes are ontology concepts, not tokens; positions are a 2-D PCA projection of the <b>internal residual-stream concept vectors</b> at the selected stream. Grey edges are the real is-a graph; green/rose edges are the three nearest internal concepts (green = graph-related, rose = graph-far). The visible clusters/blocks are not layers or attention heads — they are regions where the model’s high-dimensional concept vectors are similar, so a “block” can mix concepts from different ontology branches.</div>' +
        '<div class="atlas-controls"><label>stream <select id="atlas-world-layer">' + layerOptions + '</select></label><span class="atlas-badge" id="atlas-world-badge">stream: —</span></div>' +
        '<canvas id="atlas-neighbor-canvas" class="atlas-canvas" style="height:440px"></canvas>' +
        '<div class="atlas-legend"><span><i style="background:#64748b"></i>ontology is-a</span><span><i style="background:#34d399"></i>internal NN · graph-related</span><span><i style="background:#fb7185"></i>internal NN · graph-far</span></div>' +
        '<div class="atlas-equation">' + math('N_k(v)=\\mathrm{kNN}_k(h_l(v)),\\qquad \\mathrm{precision@}k=\\frac{1}{|V|}\\sum_{v}\\frac{|\\{u\\in N_k(v): d_G(u,v)\\le 2\\}|}{k}', true) + '</div>' +
      '</div>' +
      '<div class="atlas-card wide" id="atlas-card-internal-graph"><h3>Internal graph extraction · concept vectors only</h3>' +
        '<div class="atlas-caption">This is an explicit graph extraction, not a visual metaphor. Left: the real ontology, laid out by its own edges. Right: a k-nearest-neighbour graph built <b>only from the internal concept vectors</b> at the selected stream, laid out by its own edges. A concept vector is the <b>residual stream at the concept token position</b>, averaged over a few templates — not a token embedding. Green internal edges connect concepts that are close in the ontology (distance ≤ 2); rose edges are graph-far. If the model has formed the ontology, the right graph should look like a noisy version of the left one.</div>' +
        '<div class="atlas-controls"><label>neighbours k <select id="atlas-internal-k"><option value="3" selected>3</option><option value="4">4</option><option value="5">5</option><option value="6">6</option><option value="8">8</option></select></label><label>layout <select id="atlas-internal-layout"><option value="force" selected>force-directed</option><option value="pca">PCA positions</option></select></label></div>' +
        '<div class="atlas-grid two">' +
          '<div><h4 class="atlas-mini-title">real ontology graph</h4><canvas id="atlas-onto-force" class="atlas-canvas" style="height:430px"></canvas></div>' +
          '<div><h4 class="atlas-mini-title">extracted internal graph</h4><canvas id="atlas-internal-force" class="atlas-canvas" style="height:430px"></canvas></div>' +
        '</div>' +
        '<div class="atlas-legend"><span><i style="background:#64748b"></i>real is-a</span><span><i style="background:#34d399"></i>internal edge · graph distance ≤ 2</span><span><i style="background:#fb7185"></i>internal edge · graph-far</span></div>' +
        '<div id="atlas-internal-stats" class="atlas-human" style="margin-top:10px"></div>' +
      '</div>' +
      '<div class="atlas-card wide" id="atlas-card-adjacency"><h3>Adjacency matrices · graph / residual / MLP / model</h3>' +
        '<div class="atlas-caption">Compare every candidate graph on the same concept set. <b>Real graph</b> is the ontology. <b>Residual kNN</b> is extracted from internal concept vectors. <b>MLP kNN</b> comes from hidden-unit activation profiles. <b>Model matrices</b> come from the next-token parent probabilities. Use the stream selector to inspect a single layer or the mean across all layers.</div>' +
        '<div class="atlas-controls"><label>stream <select id="atlas-adj-layer">' + layerOptions + '</select></label><label>k neighbours <select id="atlas-adj-k"><option value="2">2</option><option value="3" selected>3</option><option value="4">4</option><option value="5">5</option><option value="6">6</option><option value="8">8</option></select></label><label>order <select id="atlas-adj-order"><option value="graph" selected>graph hierarchy</option><option value="alpha">alphabetical</option><option value="pca">PCA order</option></select></label><span id="atlas-adj-status" class="muted"></span></div>' +
        '<div class="atlas-grid two">' +
          '<div class="atlas-card"><h4 class="atlas-mini-title">real ontology adjacency</h4><div class="adj-desc">Binary direct is-a graph. 1 = child/parent pair.</div><canvas id="atlas-adj-real" class="atlas-canvas heat" style="height:280px"></canvas></div>' +
          '<div class="atlas-card"><h4 class="atlas-mini-title">real is-a closure</h4><div class="adj-desc">1 = column is an ancestor of row (transitive is-a).</div><canvas id="atlas-adj-closure" class="atlas-canvas heat" style="height:280px"></canvas></div>' +
          '<div class="atlas-card"><h4 class="atlas-mini-title">real graph distance ≤ 2</h4><div class="adj-desc">1 = parent, child or sibling within two ontology steps.</div><canvas id="atlas-adj-distance" class="atlas-canvas heat" style="height:280px"></canvas></div>' +
          '<div class="atlas-card"><h4 class="atlas-mini-title" id="atlas-adj-residual-title">residual concept kNN · symmetric</h4><div class="adj-desc">Undirected union of kNN edges from residual concept vectors.</div><canvas id="atlas-adj-residual" class="atlas-canvas heat" style="height:280px"></canvas></div>' +
          '<div class="atlas-card"><h4 class="atlas-mini-title" id="atlas-adj-directed-title">residual concept kNN · directed</h4><div class="adj-desc">Row i = the k nearest internal concepts to concept i.</div><canvas id="atlas-adj-directed" class="atlas-canvas heat" style="height:280px"></canvas></div>' +
          '<div class="atlas-card"><h4 class="atlas-mini-title" id="atlas-adj-mlp-title">MLP activation kNN</h4><div class="adj-desc">kNN from the hidden-unit activation profile at this block.</div><canvas id="atlas-adj-mlp" class="atlas-canvas heat" style="height:280px"></canvas></div>' +
          '<div class="atlas-card"><h4 class="atlas-mini-title">model parent probabilities</h4><div class="adj-desc">p(parent target | “child is a/an”), final read-out.</div><canvas id="atlas-adj-model" class="atlas-canvas heat" style="height:280px"></canvas></div>' +
          '<div class="atlas-card"><h4 class="atlas-mini-title">model top-1 parent graph</h4><div class="adj-desc">Binary argmax of the model parent probabilities.</div><canvas id="atlas-adj-model-top" class="atlas-canvas heat" style="height:280px"></canvas></div>' +
          '<div class="atlas-card"><h4 class="atlas-mini-title" id="atlas-adj-diff-title">residual minus real</h4><div class="adj-desc">Rose = internal-only edge; blue = real-only edge; dark = agreement.</div><canvas id="atlas-adj-diff" class="atlas-canvas heat" style="height:280px"></canvas></div>' +
          '<div class="atlas-card"><h4 class="atlas-mini-title">mean residual kNN · all layers</h4><div class="adj-desc">Average symmetric kNN adjacency across every stream.</div><canvas id="atlas-adj-mean" class="atlas-canvas heat" style="height:280px"></canvas></div>' +
        '</div>' +
        '<div id="atlas-adj-reading" class="atlas-human" style="margin-top:8px"></div>' +
      '</div>' +
      '<div class="atlas-card wide" id="atlas-card-relation-probes"><h3>Probe lab · train linear vs nonlinear</h3>' +
        '<div class="atlas-caption">The ontology is fully known, so the parent label is supervised. Both probes use the same standardized concept vectors and a deterministic train/test split. A linear ridge probe asks “is the parent linearly readable?”; a small tanh MLP asks “is it readable with one nonlinear layer?” Compare each score with the majority-class baseline.</div>' +
        '<div class="atlas-controls"><label>stream <select id="atlas-probe-layer">' + layerOptions + '</select></label><button class="ghost small" data-probe-kind="linear">Train linear probe</button><button class="ghost small" data-probe-kind="mlp">Train nonlinear probe</button><span id="atlas-probe-status" class="muted"></span></div>' +
        '<div id="atlas-probe-result" class="atlas-grid two"></div>' +
      '</div>' +
      '<div class="atlas-card wide"><h3>Relation probe lab · all ontology relations</h3>' +
        '<div class="atlas-caption">Train both probes for every relation that has enough positive and negative examples in this ontology: direct parent, root depth, transitive is-a membership, can-verbs, possession and properties. Each row explains the score in plain English and exposes the confusion matrix.</div>' +
        '<div class="atlas-controls"><label>stream <select id="atlas-relprobe-layer">' + layerOptions + '</select></label><button id="atlas-relprobe-run" class="primary small">Train all relations</button><span id="atlas-relprobe-status" class="muted">not run yet</span></div>' +
        '<div id="atlas-relprobe-results"><div class="muted">Press “Train all relations” to probe every relation.</div></div>' +
      '</div>' +
      '<div class="atlas-card wide" id="atlas-card-reconstruction"><h3>Reconstruct the ontology from the model only</h3>' +
        '<div class="atlas-caption">This is the inverse direction: instead of asking whether the model matches the known graph, we read the model’s own relation matrix and infer a parent for every concept. Green = the inferred edge matches the real ontology; rose = the model proposes a different parent. The real ontology is shown next to it so you can see what the model internally believes.</div>' +
        '<div class="atlas-controls"><label>confidence threshold <input id="atlas-recon-threshold" type="range" min="0" max="1" step="0.01" value="0.01"></label><span id="atlas-recon-status" class="atlas-badge">threshold 0.01</span></div>' +
        '<div class="atlas-grid two">' +
          '<div><h4 class="atlas-mini-title">real ontology</h4><canvas id="atlas-real-onto" class="atlas-canvas" style="height:330px"></canvas></div>' +
          '<div><h4 class="atlas-mini-title">model reconstruction</h4><canvas id="atlas-recon-onto" class="atlas-canvas" style="height:330px"></canvas></div>' +
        '</div>' +
        '<div class="atlas-legend"><span><i style="background:#64748b"></i>real is-a</span><span><i style="background:#34d399"></i>inferred = real</span><span><i style="background:#fb7185"></i>inferred ≠ real</span></div>' +
        '<div id="atlas-recon-table" style="margin-top:10px"></div>' +
      '</div>' +
      '<div class="atlas-card wide" id="atlas-card-relation-matrix"><h3>Counterfactual relation matrix</h3>' +
        '<div class="atlas-caption">Read the model as a relation table: each cell is <b>p(target | “subject is a/an”)</b> at the last position. Rows are subjects, columns are target concepts. Bright cells are the is-a relations the model has internalised. This is the closest thing to a directly readable world model.</div>' +
        '<canvas id="atlas-relation-canvas" class="atlas-canvas heat" style="height:360px"></canvas>' +
        '<div class="atlas-equation">' + math('M_{s,t}=p(t\\mid \\text{“}s\\text{ is a”})=\\mathrm{softmax}(W_U\\,\\mathrm{LN}_f(H_L[-1]))[t]', true) + '</div>' +
      '</div>' +
      '<div class="atlas-grid two">' +
        '<div class="atlas-card"><h3>Graph agreement</h3>' +
          '<div class="atlas-caption">Precision@k of internal nearest neighbours against the graph: green counts parent/child/sibling, amber counts exact parent/child edges. Low values mean the internal geometry is not yet a graph homomorphism.</div>' +
          '<canvas id="atlas-precision-canvas" class="atlas-canvas" style="height:280px"></canvas>' +
          '<div class="atlas-legend"><span><i style="background:#34d399"></i>related (distance ≤ 2)</span><span><i style="background:#fbbf24"></i>exact edge</span></div>' +
        '</div>' +
        '<div class="atlas-card"><h3>Graph margins at this stream</h3>' +
          '<div class="atlas-caption">Mean cosine similarity for graph edges, siblings and unrelated pairs. A good world model orders them edge &gt; sibling &gt; unrelated.</div>' +
          '<canvas id="atlas-margin-canvas" class="atlas-canvas" style="height:280px"></canvas>' +
          '<div class="atlas-equation">' + math('\\Delta_{\\mathrm{edge}}=\\mathbb{E}[\\cos(h(u),h(v))\\mid d_G=1]-\\mathbb{E}[\\cos\\mid d_G\\ge 3]', true) + '</div>' +
        '</div>' +
      '</div>' +
      '<div class="atlas-grid two">' +
        '<div class="atlas-card"><h3>Causal ablation · layers</h3>' +
          '<div class="atlas-caption">Prompt <b>' + h(causal.prompt) + '</b>, target <b>' + h(causal.target) + '</b> (baseline p = ' + fmt(causal.p_base, 3) + '). Each point zero-ablates the last-position residual at that stream and measures the drop in p(target). Larger positive values = more causally necessary.</div>' +
          '<canvas id="atlas-causal-layer-canvas" class="atlas-canvas" style="height:260px"></canvas>' +
          '<div class="atlas-equation">' + math('\\Delta_l=p(\\mathrm{target})-p(\\mathrm{target}\\mid H_l[-1]\\leftarrow 0)', true) + '</div>' +
        '</div>' +
        '<div class="atlas-card"><h3>Causal ablation · heads</h3>' +
          '<div class="atlas-caption">Zero-ablate one attention head at the last position and measure the same p(target) drop. Rows are blocks, columns are heads.</div>' +
          '<canvas id="atlas-causal-head-canvas" class="atlas-canvas heat" style="height:260px"></canvas>' +
        '</div>' +
      '</div>' +
      '<div class="atlas-grid two">' +
        '<div class="atlas-card"><h3>Effective rank &amp; intrinsic dimension</h3>' +
          '<div class="atlas-caption">Effective rank counts the independent directions in the concept matrix; TwoNN estimates the local manifold dimension. Together they say how compressed the world model is.</div>' +
          '<canvas id="atlas-rank-canvas" class="atlas-canvas" style="height:240px"></canvas>' +
          '<canvas id="atlas-intrinsic-canvas" class="atlas-canvas" style="height:220px;margin-top:8px"></canvas>' +
          '<div class="atlas-equation">' + math('R_{\\mathrm{eff}}=\\exp\\left(-\\sum_i p_i\\log p_i\\right),\\quad d_{\\mathrm{TwoNN}}=\\frac{N-1}{\\sum_i\\log(\\mu_i)}', true) + '</div>' +
        '</div>' +
        '<div class="atlas-card"><h3>Representation vs graph distance</h3>' +
          '<div class="atlas-caption">Every pair of concepts: x = shortest-path distance in the ontology, y = cosine similarity of their internal vectors. A learned world model should show a downward trend.</div>' +
          '<canvas id="atlas-rsa-canvas" class="atlas-canvas" style="height:300px"></canvas>' +
          '<div class="atlas-legend"><span><i style="background:#34d399"></i>distance 1</span><span><i style="background:#38bdf8"></i>distance 2</span><span><i style="background:#fb7185"></i>distance ≥ 3</span></div>' +
        '</div>' +
      '</div>' +
      '<div class="atlas-grid two">' +
        '<div class="atlas-card"><h3>Procrustes alignment</h3>' +
          '<div class="atlas-caption">How close is the concept geometry to the final stream (blue) and to a spectral embedding of the ontology graph (violet)? Orthogonal Procrustes similarity is 1 when the two point clouds are the same up to rotation and scale.</div>' +
          '<canvas id="atlas-procrustes-canvas" class="atlas-canvas" style="height:280px"></canvas>' +
          '<div class="atlas-legend"><span><i style="background:#38bdf8"></i>to final stream</span><span><i style="background:#a78bfa"></i>to graph spectrum</span></div>' +
          '<div class="atlas-equation">' + math('\\mathrm{Proc}(X,Y)=\\frac{\\sum_i\\sigma_i(X_c^\\top Y_c)}{\\|X_c\\|_F\\,\\|Y_c\\|_F}', true) + '</div>' +
        '</div>' +
        '<div class="atlas-card"><h3>Reading the world-model lab</h3>' +
          '<div class="atlas-human" id="atlas-world-reading">A green internal-neighbour graph, high precision@k, positive graph margins, a strong causal effect and a Procrustes score rising toward the final stream are the signature of a linearly readable world model. If the graph spectrum score stays near zero, the ontology is not yet represented as graph geometry — only as a bag of token identities.</div>' +
          '<div class="atlas-note warn" style="margin-top:12px">Everything here is measured on the current checkpoint. A random model can have high self-decode because the residual stream preserves the token; the graph-aware panels are the ones that test learned structure.</div>' +
        '</div>' +
      '</div>' +
      '<div class="atlas-card wide"><h3>Residual write decomposition</h3>' +
        '<div class="atlas-caption">For one token, the attention and MLP writes into the residual stream at every block. This shows <b>where</b> the state is changed, not just what the final state is.</div>' +
        '<div class="atlas-controls"><label>sentence <select id="atlas-writes-prompt">' + promptOptions + '</select></label><label>token <select id="atlas-writes-token"></select></label></div>' +
        '<canvas id="atlas-writes-canvas" class="atlas-canvas" style="height:300px"></canvas>' +
        '<div class="atlas-legend"><span><i style="background:#38bdf8"></i>attention write ‖·‖</span><span><i style="background:#a78bfa"></i>MLP write ‖·‖</span></div>' +
        '<div class="atlas-equation">' + math('H_{l+1}=H_l+\\mathrm{Attn}_l(H_l)+\\mathrm{MLP}_l(H_l)', true) + '</div>' +
      '</div>';
    const layerSel = id('atlas-world-layer');
    if (layerSel) layerSel.addEventListener('change', () => {
      state.layer = Number(layerSel.value);
      updateStreamBadge();
      renderWorldModel();
      refocus('atlas-world-layer');
    });
    const promptSel = id('atlas-writes-prompt');
    const tokenSel = id('atlas-writes-token');
    function fillTokens() {
      if (!tokenSel) return;
      const prompt = data.prompts[state.prompt] || data.prompts[0];
      if (!prompt) return;
      const maxToken = prompt.labels.length - 1;
      if (state.writeToken < 0 || state.writeToken > maxToken) state.writeToken = maxToken;
      tokenSel.innerHTML = prompt.labels.map((label, i) =>
        '<option value="' + i + '"' + (i === state.writeToken ? ' selected' : '') + '>' + i + ' · ' + h(shortToken(label)) + '</option>'
      ).join('');
    }
    if (promptSel) promptSel.addEventListener('change', () => {
      state.prompt = Number(promptSel.value);
      fillTokens();
      drawWrites();
    });
    if (tokenSel) tokenSel.addEventListener('change', () => {
      state.writeToken = Number(tokenSel.value);
      drawWrites();
    });
    fillTokens();
    drawNeighborGraph();
    drawInternalGraph();
    drawAdjacencyMatrices();
    const internalK = id('atlas-internal-k');
    if (internalK) internalK.addEventListener('change', () => drawInternalGraph());
    const internalLayout = id('atlas-internal-layout');
    if (internalLayout) internalLayout.addEventListener('change', () => drawInternalGraph());
    const adjLayer = id('atlas-adj-layer');
    if (adjLayer) adjLayer.addEventListener('change', () => {
      drawAdjacencyMatrices();
      refocus('atlas-adj-layer');
    });
    const adjK = id('atlas-adj-k');
    if (adjK) adjK.addEventListener('change', () => {
      drawAdjacencyMatrices();
      refocus('atlas-adj-k');
    });
    const adjOrder = id('atlas-adj-order');
    if (adjOrder) adjOrder.addEventListener('change', () => {
      drawAdjacencyMatrices();
      refocus('atlas-adj-order');
    });
    drawReconstruction();
    const reconThreshold = id('atlas-recon-threshold');
    if (reconThreshold) reconThreshold.addEventListener('input', drawReconstruction);
    renderProbeResults();
    el.querySelectorAll('[data-probe-kind]').forEach(button => {
      button.addEventListener('click', () => runProbe(button.dataset.probeKind));
    });
    const probeLayer = id('atlas-probe-layer');
    if (probeLayer) probeLayer.addEventListener('change', () => {
      state.probe = {};
      renderProbeResults();
      refocus('atlas-probe-layer');
    });
    const relationRun = id('atlas-relprobe-run');
    if (relationRun) relationRun.addEventListener('click', runRelationProbes);
    const relationLayer = id('atlas-relprobe-layer');
    if (relationLayer) relationLayer.addEventListener('change', () => {
      const host = id('atlas-relprobe-results');
      if (host) host.innerHTML = '<div class="muted">Stream changed. Press “Train all relations” to probe again.</div>';
      refocus('atlas-relprobe-layer');
    });
    drawRelationMatrix();
    drawPrecision();
    drawMargins();
    drawCausalLayer();
    drawCausalHeads();
    drawRank();
    drawIntrinsic();
    drawRsa();
    drawProcrustes();
    drawWrites();
    updateStreamBadge();
    renderMathIn(el);
  }

  function drawNeighborGraph() {
    const canvas = id('atlas-neighbor-canvas');
    if (!canvas || !state.data || !state.data.world_model) return;
    const data = state.data;
    const nodes = data.nodes || [];
    const coords = (data.concept_pca || [])[state.layer] || [];
    if (!nodes.length || !coords.length) return;
    const index = {};
    nodes.forEach((node, i) => { index[node.id] = i; });
    const maxDepth = Math.max.apply(null, nodes.map(n => n.depth || 0).concat([0]));
    const lines = [];
    (data.edges || []).forEach(edge => {
      if (index[edge.source] == null || index[edge.target] == null) return;
      const a = coords[index[edge.source]], b = coords[index[edge.target]];
      if (!a || !b) return;
      lines.push({ points: [{ x: a[0], y: a[1], z: a[2] }, { x: b[0], y: b[1], z: b[2] }], color: 'rgba(100,116,139,.55)', width: 1.4, alpha: 0.45 });
    });
    const seen = new Set();
    (state.data.world_model.nn_edges[state.layer] || []).forEach(edge => {
      const aIndex = index[edge.source], bIndex = index[edge.target];
      if (aIndex == null || bIndex == null) return;
      const key = aIndex < bIndex ? aIndex + ':' + bIndex : bIndex + ':' + aIndex;
      if (seen.has(key)) return;
      seen.add(key);
      const a = coords[aIndex], b = coords[bIndex];
      if (!a || !b) return;
      const related = edge.distance >= 1 && edge.distance <= 2;
      lines.push({
        points: [{ x: a[0], y: a[1], z: a[2] }, { x: b[0], y: b[1], z: b[2] }],
        color: related ? '#34d399' : '#fb7185', width: 1.3, alpha: related ? 0.65 : 0.5, dash: related ? null : [4, 4]
      });
    });
    const points = nodes.map((node, i) => ({
      x: coords[i][0], y: coords[i][1], z: coords[i][2], label: node.id,
      color: depthColor(node.depth || 0, maxDepth), r: 4.2,
      html: '<b>' + h(node.id) + '</b><br>parent: ' + h(node.parent || '—') + '<br>stream: ' + h(data.meta.layers[state.layer])
    }));
    draw2D(canvas, { points, lines }, { height: 440, labels: true, labelSize: 9 });
  }

  function inferOntology(data, threshold) {
    const rm = data && data.relation_matrix;
    if (!rm || !rm.subjects || !rm.targets || !rm.probabilities) return null;
    const inferred = [];
    rm.subjects.forEach((subject, row) => {
      let best = null;
      rm.targets.forEach((target, col) => {
        if (target === subject) return;
        const p = Number((rm.probabilities[row] || [])[col] || 0);
        if (!best || p > best.p) best = { target, p };
      });
      if (best && best.p >= threshold) inferred.push({ source: subject, target: best.target, p: best.p });
    });
    return inferred;
  }

  function probeConfusionTable(result) {
    if (!result || !result.classes || !result.confusion) return '';
    const classes = result.classes || [];
    const rows = classes.map((truth, row) => {
      const counts = result.confusion[row] || [];
      return '<tr><td><code>' + h(truth) + '</code></td>' +
        counts.map((count, col) => '<td class="num ' + (row === col && count ? 'good' : '') + '">' + count + '</td>').join('') +
        '</tr>';
    }).join('');
    return '<div style="overflow:auto;margin-top:6px"><table class="atlas-table"><thead><tr><th>true ↓ / pred →</th>' +
      classes.map(label => '<th>' + h(label) + '</th>').join('') + '</tr></thead><tbody>' + rows + '</tbody></table></div>';
  }
  function relationProbeCard(relation) {
    const linear = relation.linear || {};
    const nonlinear = relation.nonlinear || {};
    const linearAcc = Number(linear.accuracy || 0) * 100;
    const mlpAcc = Number(nonlinear.accuracy || 0) * 100;
    const base = Number(linear.baseline || 0) * 100;
    const verdict = linearAcc > base + 5 ? 'readable' : linearAcc < base - 5 ? 'not readable' : 'near baseline';
    return '<div class="rel-probe-card">' +
      '<div class="rel-probe-head"><div><b>' + h(relation.label) + '</b><span>' + h(relation.description || '') + '</span></div>' +
      '<span class="rel-probe-verdict ' + (linearAcc > base + 5 ? 'good' : linearAcc < base - 5 ? 'bad' : 'neutral') + '">' + verdict + '</span></div>' +
      '<div class="rel-probe-stats">' +
        '<div><span>linear</span><b>' + linearAcc.toFixed(0) + '%</b><small>baseline ' + base.toFixed(0) + '%</small></div>' +
        '<div><span>nonlinear MLP</span><b>' + mlpAcc.toFixed(0) + '%</b><small>baseline ' + base.toFixed(0) + '%</small></div>' +
        '<div><span>test samples</span><b>' + (linear.n_test || 0) + '</b><small>train ' + (linear.n_train || 0) + '</small></div>' +
      '</div>' +
      '<p class="rel-probe-text">' + h(linear.explanation || '') + '</p>' +
      '<p class="rel-probe-text">' + h(nonlinear.explanation || '') + '</p>' +
      '<p class="rel-probe-summary">' + h(relation.summary || '') + '</p>' +
      '<details class="rel-probe-details"><summary>linear confusion matrix</summary>' + probeConfusionTable(linear) + '</details>' +
      '<details class="rel-probe-details"><summary>nonlinear confusion matrix</summary>' + probeConfusionTable(nonlinear) + '</details>' +
    '</div>';
  }
  function renderRelationProbes(data) {
    const host = id('atlas-relprobe-results');
    if (!host) return;
    if (data.error) { host.innerHTML = '<div class="atlas-empty">' + h(data.error) + '</div>'; return; }
    const relations = data.relations || [];
    if (!relations.length) { host.innerHTML = '<div class="atlas-empty">No relation had enough positive and negative examples for a probe.</div>'; return; }
    host.innerHTML = '<div class="grid-compare-note">' + h(data.note || '') + '</div>' +
      '<div class="rel-probe-list">' + relations.map(relationProbeCard).join('') + '</div>';
  }
  async function runRelationProbes() {
    const layerSelect = id('atlas-relprobe-layer');
    const status = id('atlas-relprobe-status');
    const button = id('atlas-relprobe-run');
    const host = id('atlas-relprobe-results');
    const layer = layerSelect ? layerSelect.value : String(state.layer);
    if (host) host.innerHTML = '<div class="atlas-empty">training probes for every relation …</div>';
    if (button) { button.disabled = true; button.textContent = 'Training …'; }
    if (status) status.textContent = 'training all relation probes …';
    try {
      const res = await fetch('/probe_relations?layer=' + encodeURIComponent(layer), { cache: 'no-store' });
      const data = await res.json();
      renderRelationProbes(data);
      if (status) status.textContent = data.error ? data.error : 'done · ' + new Date().toLocaleTimeString();
    } catch (err) {
      if (host) host.innerHTML = '<div class="atlas-empty">relation probe request failed: ' + h(String(err)) + '</div>';
      if (status) status.textContent = 'relation probe request failed';
    } finally {
      if (button) { button.disabled = false; button.textContent = 'Train all relations'; }
    }
  }
  function renderProbeResults() {
    const host = id('atlas-probe-result');
    if (!host) return;
    const kinds = [['linear', 'linear ridge'], ['mlp', 'nonlinear MLP']];
    host.innerHTML = kinds.map(([kind, label]) => {
      const result = state.probe[kind];
      if (!result) {
        return '<div class="atlas-card"><h4 class="atlas-mini-title">' + label + '</h4><div class="atlas-empty">not trained yet</div></div>';
      }
      if (result.loading) {
        return '<div class="atlas-card"><h4 class="atlas-mini-title">' + label + '</h4><div class="atlas-empty">training probe …</div></div>';
      }
      if (result.error) {
        return '<div class="atlas-card"><h4 class="atlas-mini-title">' + label + '</h4><div class="atlas-empty">' + h(result.error) + '</div></div>';
      }
      const acc = Number(result.accuracy || 0) * 100;
      const base = Number(result.baseline || 0) * 100;
      const rows = (result.classes || []).map((truth, row) => {
        const counts = (result.confusion || [])[row] || [];
        return '<tr><td><code>' + h(truth) + '</code></td>' +
          counts.map((count, col) => '<td class="num ' + (row === col && count ? 'good' : '') + '">' + count + '</td>').join('') + '</tr>';
      }).join('');
      return '<div class="atlas-card"><h4 class="atlas-mini-title">' + label + '</h4>' +
        '<div class="probe-score"><b>' + acc.toFixed(0) + '%</b><span>test accuracy · baseline ' + base.toFixed(0) + '%</span></div>' +
        '<div class="probe-meta">' + h(result.layer_name || '') + ' · train ' + result.n_train + ' · test ' + result.n_test + '</div>' +
        '<div style="overflow:auto;margin-top:8px"><table class="atlas-table"><thead><tr><th>true ↓ / pred →</th>' +
        (result.classes || []).map(labelName => '<th>' + h(labelName) + '</th>').join('') + '</tr></thead><tbody>' + rows + '</tbody></table></div>' +
        '<div class="atlas-caption">' + h(result.note || '') + '</div>' +
      '</div>';
    }).join('');
  }

  async function runProbe(kind) {
    const layerSelect = id('atlas-probe-layer');
    const status = id('atlas-probe-status');
    const layer = layerSelect ? layerSelect.value : String(state.layer);
    state.probe[kind] = { loading: true };
    renderProbeResults();
    document.querySelectorAll('[data-probe-kind]').forEach(button => { button.disabled = true; });
    if (status) status.textContent = 'training ' + kind + ' probe …';
    try {
      const res = await fetch('/probe?kind=' + encodeURIComponent(kind) + '&layer=' + encodeURIComponent(layer), { cache: 'no-store' });
      const data = await res.json();
      state.probe[kind] = data;
      renderProbeResults();
      if (status) status.textContent = data.error ? data.error : 'trained ' + kind + ' probe';
    } catch (err) {
      state.probe[kind] = { error: 'probe request failed: ' + String(err) };
      renderProbeResults();
      if (status) status.textContent = 'probe request failed';
    } finally {
      document.querySelectorAll('[data-probe-kind]').forEach(button => { button.disabled = false; });
    }
  }

  function drawReconstruction() {
    const realCanvas = id('atlas-real-onto');
    const reconCanvas = id('atlas-recon-onto');
    if (!realCanvas || !reconCanvas || !state.data) return;
    const data = state.data;
    const nodes = data.nodes || [];
    const coords = (data.concept_pca || [])[state.layer] || [];
    if (!nodes.length || !coords.length) return;
    const thresholdInput = id('atlas-recon-threshold');
    const threshold = thresholdInput ? Number(thresholdInput.value) : 0.01;
    const status = id('atlas-recon-status');
    if (status) status.textContent = 'threshold ' + threshold.toFixed(2);
    const index = {};
    nodes.forEach((node, i) => { index[node.id] = i; });
    const maxDepth = Math.max.apply(null, nodes.map(node => node.depth || 0).concat([0]));
    const realParent = {};
    nodes.forEach(node => { if (node.parent) realParent[node.id] = node.parent; });
    const points = nodes.map((node, i) => ({
      x: coords[i][0], y: coords[i][1], z: coords[i][2], label: node.id,
      color: depthColor(node.depth || 0, maxDepth), r: 4.2,
      html: '<b>' + h(node.id) + '</b><br>real parent: ' + h(node.parent || '—')
    }));
    const realLines = [];
    (data.edges || []).forEach(edge => {
      const a = coords[index[edge.source]], b = coords[index[edge.target]];
      if (!a || !b) return;
      realLines.push({ points: [{ x: a[0], y: a[1], z: a[2] }, { x: b[0], y: b[1], z: b[2] }], color: 'rgba(100,116,139,.6)', width: 1.2, alpha: 0.5 });
    });
    draw2D(realCanvas, { points, lines: realLines }, { height: 330, labels: true, labelSize: 8.5 });
    const inferred = inferOntology(data, threshold);
    const host = id('atlas-recon-table');
    if (!inferred) {
      draw2D(reconCanvas, { points, lines: realLines }, { height: 330, labels: true, labelSize: 8.5 });
      if (host) host.innerHTML = '<div class="atlas-empty">This snapshot has no relation matrix, so the model-side reconstruction is unavailable.</div>';
      return;
    }
    if (!inferred.length) {
      draw2D(reconCanvas, { points, lines: realLines }, { height: 330, labels: true, labelSize: 8.5 });
      if (host) host.innerHTML = '<div class="atlas-empty">No edge is above the confidence threshold ' + threshold.toFixed(2) + '. Lower the threshold to see the model’s best guesses.</div>';
      return;
    }
    const reconLines = realLines.map(line => ({ ...line, color: 'rgba(100,116,139,.18)', alpha: 0.22 }));
    let correct = 0;
    inferred.forEach(edge => {
      const a = coords[index[edge.source]], b = coords[index[edge.target]];
      if (!a || !b) return;
      const match = realParent[edge.source] === edge.target;
      if (match) correct += 1;
      reconLines.push({
        points: [{ x: a[0], y: a[1], z: a[2] }, { x: b[0], y: b[1], z: b[2] }],
        color: match ? '#34d399' : '#fb7185',
        width: 1.2 + edge.p * 2.4,
        alpha: 0.35 + Math.min(0.5, edge.p)
      });
    });
    draw2D(reconCanvas, { points, lines: reconLines }, { height: 330, labels: true, labelSize: 8.5 });
    if (host) {
      const rows = inferred.slice().sort((a, b) => b.p - a.p).map(edge => {
        const match = realParent[edge.source] === edge.target;
        return '<tr><td><code>' + h(edge.source) + '</code></td><td><b>' + h(edge.target) + '</b></td>' +
          '<td class="num">' + edge.p.toFixed(3) + '</td><td>' + h(realParent[edge.source] || '—') + '</td>' +
          '<td>' + (match ? '<span class="badge ok">match</span>' : '<span class="badge bad">different</span>') + '</td></tr>';
      }).join('');
      host.innerHTML = '<div class="atlas-caption">Inferred parent edges at threshold ' + threshold.toFixed(2) +
        ': <b>' + correct + '/' + inferred.length + '</b> match the real parent. Low-confidence edges are the model’s uncertainty, not necessarily errors.</div>' +
        '<div style="overflow:auto"><table class="atlas-table"><thead><tr><th>child</th><th>inferred parent</th><th>p</th><th>real parent</th><th>verdict</th></tr></thead><tbody>' +
        rows + '</tbody></table></div>';
    }
  }

  function graphDistances(nodes, edges) {
    const n = nodes.length;
    const index = {};
    nodes.forEach((node, i) => { index[node.id] = i; });
    const dist = Array.from({ length: n }, () => Array(n).fill(Infinity));
    for (let i = 0; i < n; i++) dist[i][i] = 0;
    (edges || []).forEach(edge => {
      const a = index[edge.source], b = index[edge.target];
      if (a == null || b == null) return;
      dist[a][b] = 1;
      dist[b][a] = 1;
    });
    for (let k = 0; k < n; k++) {
      for (let i = 0; i < n; i++) {
        if (!Number.isFinite(dist[i][k])) continue;
        for (let j = 0; j < n; j++) {
          if (dist[i][k] + dist[k][j] < dist[i][j]) dist[i][j] = dist[i][k] + dist[k][j];
        }
      }
    }
    return { dist, index };
  }
  function forceLayout(n, edges, initial, iterations) {
    if (!n) return [];
    let positions = initial && initial.length === n
      ? initial.map(point => [Number(point[0] || 0), Number(point[1] || 0)])
      : Array.from({ length: n }, (_, i) => [Math.cos(i * 2 * Math.PI / n), Math.sin(i * 2 * Math.PI / n)]);
    const maxAbs = Math.max.apply(null, positions.map(point => Math.max(Math.abs(point[0]), Math.abs(point[1]))).concat([1e-9]));
    positions = positions.map(point => [point[0] / maxAbs, point[1] / maxAbs]);
    const area = 4.0;
    const k = Math.sqrt(area / Math.max(1, n));
    let temperature = 0.18;
    for (let iter = 0; iter < iterations; iter++) {
      const disp = positions.map(() => [0, 0]);
      for (let i = 0; i < n; i++) {
        for (let j = i + 1; j < n; j++) {
          let dx = positions[i][0] - positions[j][0];
          let dy = positions[i][1] - positions[j][1];
          let distance = Math.sqrt(dx * dx + dy * dy);
          if (distance < 1e-6) { dx = 1e-4; dy = 1e-4; distance = 1e-4; }
          const force = (k * k) / distance;
          disp[i][0] += dx / distance * force;
          disp[i][1] += dy / distance * force;
          disp[j][0] -= dx / distance * force;
          disp[j][1] -= dy / distance * force;
        }
      }
      edges.forEach(([a, b]) => {
        if (a == null || b == null) return;
        let dx = positions[a][0] - positions[b][0];
        let dy = positions[a][1] - positions[b][1];
        let distance = Math.sqrt(dx * dx + dy * dy);
        if (distance < 1e-6) { dx = 1e-4; dy = 1e-4; distance = 1e-4; }
        const force = (distance * distance) / k;
        disp[a][0] -= dx / distance * force;
        disp[a][1] -= dy / distance * force;
        disp[b][0] += dx / distance * force;
        disp[b][1] += dy / distance * force;
      });
      for (let i = 0; i < n; i++) {
        const length = Math.sqrt(disp[i][0] ** 2 + disp[i][1] ** 2) || 1;
        const step = Math.min(length, temperature);
        positions[i][0] += disp[i][0] / length * step;
        positions[i][1] += disp[i][1] / length * step;
      }
      temperature *= 0.985;
    }
    function quantile(values, fraction) {
      const sorted = values.slice().sort((a, b) => a - b);
      if (!sorted.length) return 0;
      const position = (sorted.length - 1) * fraction;
      const low = Math.floor(position);
      const high = Math.ceil(position);
      if (low === high) return sorted[low];
      return sorted[low] + (sorted[high] - sorted[low]) * (position - low);
    }
    const xs = positions.map(point => point[0]);
    const ys = positions.map(point => point[1]);
    let x0 = quantile(xs, 0.04), x1 = quantile(xs, 0.96);
    let y0 = quantile(ys, 0.04), y1 = quantile(ys, 0.96);
    if (x1 - x0 < 1e-6) { x0 = Math.min.apply(null, xs); x1 = Math.max.apply(null, xs); }
    if (y1 - y0 < 1e-6) { y0 = Math.min.apply(null, ys); y1 = Math.max.apply(null, ys); }
    const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
    const sx = Math.max((x1 - x0) / 2, 1e-6);
    const sy = Math.max((y1 - y0) / 2, 1e-6);
    // Robust percentile scaling prevents one outlier from squeezing the rest of
    // the internal graph into a tiny top-left cluster.
    return positions.map(point => [
      Math.max(-1.15, Math.min(1.15, (point[0] - cx) / sx)),
      Math.max(-1.15, Math.min(1.15, (point[1] - cy) / sy))
    ]);
  }
  function drawInternalGraph() {
    const left = id('atlas-onto-force');
    const right = id('atlas-internal-force');
    if (!left || !right || !state.data) return;
    const data = state.data;
    const nodes = data.nodes || [];
    const vectors = (data.concept_vectors || [])[state.layer] || [];
    if (!nodes.length || !vectors.length) {
      const size = prep(left, 430);
      label(size.ctx, 'no internal concept vectors', size.w / 2, size.h / 2, '#64748b', 12, 'center');
      return;
    }
    const n = nodes.length;
    const kSelect = id('atlas-internal-k');
    const layoutSelect = id('atlas-internal-layout');
    const k = kSelect ? Number(kSelect.value) : 3;
    const layoutMode = layoutSelect ? layoutSelect.value : 'force';
    const { dist, index } = graphDistances(nodes, data.edges || []);
    const cosine = (a, b) => {
      let dot = 0, na = 0, nb = 0;
      for (let i = 0; i < a.length; i++) { dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
      return dot / Math.sqrt((na || 1) * (nb || 1));
    };
    const internalPairs = [];
    const seenPairs = new Set();
    for (let i = 0; i < n; i++) {
      const ranked = [];
      for (let j = 0; j < n; j++) {
        if (i === j) continue;
        ranked.push({ j, value: cosine(vectors[i], vectors[j]) });
      }
      ranked.sort((a, b) => b.value - a.value);
      ranked.slice(0, k).forEach(item => {
        const key = i < item.j ? i + ':' + item.j : item.j + ':' + i;
        if (seenPairs.has(key)) return;
        seenPairs.add(key);
        internalPairs.push({ a: i, b: item.j, cosine: item.value, distance: dist[i][item.j] });
      });
    }
    const realPairs = [];
    (data.edges || []).forEach(edge => {
      const a = index[edge.source], b = index[edge.target];
      if (a != null && b != null) realPairs.push(a < b ? [a, b] : [b, a]);
    });
    const pca = (data.concept_pca || [])[state.layer] || [];
    const init = nodes.map((node, i) => pca[i] ? [pca[i][0], pca[i][1]] : [0, 0]);
    let leftPositions, rightPositions;
    if (layoutMode === 'pca') {
      leftPositions = init;
      rightPositions = init;
    } else {
      leftPositions = forceLayout(n, realPairs, init, 240);
      rightPositions = forceLayout(n, internalPairs.map(pair => [pair.a, pair.b]), init, 240);
    }
    const maxDepth = Math.max.apply(null, nodes.map(node => node.depth || 0).concat([0]));
    function sceneFor(positions, edges, internal) {
      const points = nodes.map((node, i) => ({
        x: positions[i][0], y: positions[i][1], z: 0, label: node.id,
        color: depthColor(node.depth || 0, maxDepth), r: 4.0,
        html: '<b>' + h(node.id) + '</b><br>parent: ' + h(node.parent || '—') + '<br>stream: ' + h(data.meta.layers[state.layer])
      }));
      const lines = edges.map(edge => {
        const a = internal ? edge.a : edge[0];
        const b = internal ? edge.b : edge[1];
        const related = internal ? (edge.distance >= 1 && edge.distance <= 2) : true;
        return {
          points: [{ x: positions[a][0], y: positions[a][1], z: 0 }, { x: positions[b][0], y: positions[b][1], z: 0 }],
          color: internal ? (related ? '#34d399' : '#fb7185') : 'rgba(100,116,139,.65)',
          width: internal ? 1.2 : 1.1,
          alpha: internal ? (related ? 0.6 : 0.45) : 0.5,
          dash: internal && !related ? [4, 4] : null
        };
      });
      return { points, lines };
    }
    draw2D(left, sceneFor(leftPositions, realPairs, false), { height: 430, labels: true, labelSize: 8.5 });
    draw2D(right, sceneFor(rightPositions, internalPairs, true), { height: 430, labels: true, labelSize: 8.5 });
    const exact = internalPairs.filter(pair => pair.distance === 1).length;
    const related = internalPairs.filter(pair => pair.distance >= 1 && pair.distance <= 2).length;
    const far = internalPairs.length - related;
    const realSet = new Set(realPairs.map(pair => pair[0] + ':' + pair[1]));
    const internalSet = new Set(internalPairs.map(pair => pair.a < pair.b ? pair.a + ':' + pair.b : pair.b + ':' + pair.a));
    const recovered = realPairs.filter(pair => internalSet.has(pair[0] + ':' + pair[1])).length;
    const precision = internalPairs.length ? related / internalPairs.length : 0;
    const recall = realPairs.length ? recovered / realPairs.length : 0;
    const host = id('atlas-internal-stats');
    if (host) {
      host.innerHTML = '<b>Extraction result:</b> ' + internalPairs.length + ' internal kNN edges · ' +
        exact + ' exact parent/child · ' + related + ' graph-related (distance ≤ 2) · ' + far + ' graph-far.<br>' +
        '<b>Precision@k vs ontology:</b> ' + (precision * 100).toFixed(0) + '% · ' +
        '<b>recall of real is-a edges:</b> ' + (recall * 100).toFixed(0) + '% (' + recovered + '/' + realPairs.length + ').<br>' +
        '<span class="muted">The left and right panels use the same extraction rule but different edge sets for the layout, so you can compare the actual graph structure rather than a hand-waved cluster.</span>';
    }
  }
  function drawAdjacencyMatrices() {
    if (!state.data) return;
    const data = state.data;
    const nodes = data.nodes || [];
    if (!nodes.length) return;
    const layerSelect = id('atlas-adj-layer');
    const kSelect = id('atlas-adj-k');
    const layers = data.meta.layers || [];
    const layerIndex = layerSelect ? Math.max(0, Math.min(Number(layerSelect.value), layers.length - 1)) : state.layer;
    const k = kSelect ? Number(kSelect.value) : 3;
    const vectors = (data.concept_vectors || [])[layerIndex] || [];
    if (!vectors.length) return;
    const n = nodes.length;
    const index = {};
    nodes.forEach((node, i) => { index[node.id] = i; });
    const status = id('atlas-adj-status');
    const orderSelect = id('atlas-adj-order');
    const orderMode = orderSelect ? orderSelect.value : 'graph';
    if (status) status.textContent = 'stream ' + (layers[layerIndex] || layerIndex) + ' · k=' + k + ' · order ' + orderMode;
    const cosine = (a, b) => {
      if (!a || !b) return 0;
      let dot = 0, na = 0, nb = 0;
      for (let i = 0; i < a.length; i++) { dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
      return dot / Math.sqrt((na || 1) * (nb || 1));
    };
    function directedKnn(rows, neighbours) {
      const matrix = Array.from({ length: n }, () => Array(n).fill(0));
      for (let i = 0; i < n; i++) {
        const ranked = [];
        for (let j = 0; j < n; j++) if (i !== j) ranked.push({ j, value: cosine(rows[i], rows[j]) });
        ranked.sort((a, b) => b.value - a.value);
        ranked.slice(0, Math.max(1, neighbours)).forEach(item => { matrix[i][item.j] = item.value; });
      }
      return matrix;
    }
    function symmetrize(matrix) {
      return matrix.map((row, i) => row.map((value, j) => Math.max(value, matrix[j][i] || 0)));
    }
    function averageMatrices(matrices) {
      if (!matrices.length) return Array.from({ length: n }, () => Array(n).fill(0));
      return matrices[0].map((row, i) => row.map((_value, j) =>
        matrices.reduce((sum, matrix) => sum + (matrix[i][j] || 0), 0) / matrices.length
      ));
    }
    const real = Array.from({ length: n }, () => Array(n).fill(0));
    (data.edges || []).forEach(edge => {
      const a = index[edge.source], b = index[edge.target];
      if (a == null || b == null) return;
      real[a][b] = 1; real[b][a] = 1;
    });
    const residualDirected = directedKnn(vectors, k);
    const residual = symmetrize(residualDirected);
    const mlpLayers = data.concept_mlp_vectors || [];
    const mlpIndex = Math.max(0, Math.min(mlpLayers.length - 1, layerIndex - 1));
    const mlp = mlpLayers.length ? symmetrize(directedKnn(mlpLayers[mlpIndex] || [], k)) : null;
    const meanResidual = averageMatrices(
      (data.concept_vectors || []).map(layer => symmetrize(directedKnn(layer || [], k)))
    );
    const model = Array.from({ length: n }, () => Array(n).fill(0));
    const rm = data.relation_matrix;
    if (rm && rm.subjects && rm.targets) {
      rm.subjects.forEach((subject, row) => {
        const source = index[subject];
        if (source == null) return;
        rm.targets.forEach((target, col) => {
          const dest = index[target];
          if (dest == null) return;
          model[source][dest] = Number((rm.probabilities[row] || [])[col] || 0);
        });
      });
    }
    const modelTop = Array.from({ length: n }, () => Array(n).fill(0));
    model.forEach((row, i) => {
      let best = -1, bestValue = -Infinity;
      row.forEach((value, j) => { if (i !== j && value > bestValue) { best = j; bestValue = value; } });
      if (best >= 0) modelTop[i][best] = 1;
    });
    const closure = Array.from({ length: n }, () => Array(n).fill(0));
    nodes.forEach((node, i) => {
      let current = node.parent;
      let guard = 0;
      while (current && index[current] != null && guard++ < n) {
        closure[i][index[current]] = 1;
        current = nodes[index[current]].parent;
      }
    });
    const distances = Array.from({ length: n }, () => Array(n).fill(Infinity));
    for (let i = 0; i < n; i++) distances[i][i] = 0;
    real.forEach((row, i) => row.forEach((value, j) => { if (value) distances[i][j] = 1; }));
    for (let k2 = 0; k2 < n; k2++) {
      for (let i = 0; i < n; i++) {
        if (!Number.isFinite(distances[i][k2])) continue;
        for (let j = 0; j < n; j++) {
          if (distances[i][k2] + distances[k2][j] < distances[i][j]) distances[i][j] = distances[i][k2] + distances[k2][j];
        }
      }
    }
    const distance2 = Array.from({ length: n }, (_, i) =>
      Array.from({ length: n }, (_v, j) => i !== j && distances[i][j] <= 2 ? 1 : 0)
    );
    const diff = real.map((row, i) => row.map((value, j) => {
      const internal = residual[i][j] > 0 ? 1 : 0;
      if (value && internal) return 0;
      if (internal) return 1;
      if (value) return -1;
      return 0;
    }));
    function hierarchyOrder() {
      const children = {};
      const roots = [];
      nodes.forEach((node, i) => {
        if (node.parent && index[node.parent] != null) {
          children[index[node.parent]] = children[index[node.parent]] || [];
          children[index[node.parent]].push(i);
        } else {
          roots.push(i);
        }
      });
      const order = [];
      const visit = i => {
        order.push(i);
        (children[i] || []).sort((a, b) => nodes[a].id.localeCompare(nodes[b].id)).forEach(visit);
      };
      roots.sort((a, b) => nodes[a].id.localeCompare(nodes[b].id)).forEach(visit);
      for (let i = 0; i < n; i++) if (!order.includes(i)) order.push(i);
      return order;
    }
    let order;
    if (orderMode === 'alpha') {
      order = nodes.map((_node, i) => i).sort((a, b) => nodes[a].id.localeCompare(nodes[b].id));
    } else if (orderMode === 'pca') {
      const pca = (data.concept_pca || [])[layerIndex] || [];
      order = nodes.map((_node, i) => i).sort((a, b) => Number((pca[a] || [0])[0] || 0) - Number((pca[b] || [0])[0] || 0));
    } else {
      order = hierarchyOrder();
    }
    const reorder = matrix => order.map(i => order.map(j => matrix[i][j]));
    const labels = order.map(i => nodes[i].id);
    const common = { height: 280, kind: 'sequential', from: '#0b1220', to: '#38bdf8', rowLabels: labels, colLabels: labels, rowEvery: 2, colEvery: 2, hitLabel: true };
    drawHeatmap(id('atlas-adj-real'), reorder(real), { ...common, to: '#34d399' });
    drawHeatmap(id('atlas-adj-closure'), reorder(closure), { ...common, to: '#34d399' });
    drawHeatmap(id('atlas-adj-distance'), reorder(distance2), { ...common, to: '#38bdf8' });
    drawHeatmap(id('atlas-adj-residual'), reorder(residual), common);
    drawHeatmap(id('atlas-adj-directed'), reorder(residualDirected), common);
    drawHeatmap(id('atlas-adj-mlp'), reorder(mlp || Array.from({ length: n }, () => Array(n).fill(0))), { ...common, to: '#a78bfa' });
    drawHeatmap(id('atlas-adj-model'), reorder(model), { ...common, to: '#fbbf24' });
    drawHeatmap(id('atlas-adj-model-top'), reorder(modelTop), { ...common, to: '#fbbf24' });
    drawHeatmap(id('atlas-adj-diff'), reorder(diff), { ...common, kind: 'diverging' });
    drawHeatmap(id('atlas-adj-mean'), reorder(meanResidual), { ...common, to: '#34d399' });
    const streamName = layers[layerIndex] || ('stream ' + layerIndex);
    const mlpName = layers[Math.min(mlpIndex + 1, layers.length - 1)] || ('block ' + (mlpIndex + 1));
    const residualTitle = id('atlas-adj-residual-title');
    if (residualTitle) residualTitle.textContent = 'residual concept kNN · symmetric · ' + streamName;
    const directedTitle = id('atlas-adj-directed-title');
    if (directedTitle) directedTitle.textContent = 'residual concept kNN · directed · ' + streamName;
    const diffTitle = id('atlas-adj-diff-title');
    if (diffTitle) diffTitle.textContent = 'residual minus real · ' + streamName;
    const mlpTitle = id('atlas-adj-mlp-title');
    if (mlpTitle) mlpTitle.textContent = 'MLP activation kNN · ' + (mlp ? mlpName : 'unavailable');
    const residualBinary = residual.map(row => row.map(value => value > 0 ? 1 : 0));
    const realEdges = real.reduce((sum, row) => sum + row.reduce((a, b) => a + b, 0), 0) / 2;
    const internalEdges = residualBinary.reduce((sum, row) => sum + row.reduce((a, b) => a + b, 0), 0) / 2;
    let matched = 0;
    residualBinary.forEach((row, i) => row.forEach((value, j) => { if (j > i && value && real[i][j]) matched += 1; }));
    const precision = internalEdges ? matched / internalEdges : 0;
    const recall = realEdges ? matched / realEdges : 0;
    const reading = id('atlas-adj-reading');
    if (reading) {
      reading.innerHTML = '<b>Selected stream:</b> ' + h(streamName) + ' · <b>k:</b> ' + k + ' · <b>order:</b> ' + h(orderMode) +
        '<br><b>Residual kNN vs real graph:</b> precision ' + (precision * 100).toFixed(0) + '% · recall ' +
        (recall * 100).toFixed(0) + '% (' + matched + '/' + realEdges + ' real edges recovered; ' +
        internalEdges + ' internal edges).<br>' +
        'Rose in the difference matrix = internal-only edge; blue = real-only edge; dark = both or neither. ' +
        'The model matrices are behavioural read-outs, not causal proofs.';
    }
  }

  function drawRelationMatrix() {
    const canvas = id('atlas-relation-canvas');
    if (!canvas || !state.data || !state.data.relation_matrix) return;
    const rm = state.data.relation_matrix;
    drawHeatmap(canvas, rm.probabilities, {
      height: 360, kind: 'sequential', from: '#0b1220', to: '#fbbf24',
      rowLabels: rm.subjects, colLabels: rm.targets, rowEvery: 1, colEvery: 1, hitLabel: true
    });
  }

  function drawIntrinsic() {
    const canvas = id('atlas-intrinsic-canvas');
    if (!canvas || !state.data || !state.data.deep) return;
    const values = state.data.deep.intrinsic_dimension || [];
    const series = [{ color: '#a78bfa', width: 2.2, points: values.map((value, i) => [i, value == null ? 0 : value]) }];
    drawLineChart(canvas, series, { height: 220, xMin: 0, xMax: Math.max(1, values.length - 1), yMin: 0, xlabel: 'stream index', ylabel: 'TwoNN dimension' });
  }

  function drawProcrustes() {
    const canvas = id('atlas-procrustes-canvas');
    if (!canvas || !state.data || !state.data.deep) return;
    const deep = state.data.deep;
    const series = [
      { color: '#38bdf8', width: 2.2, points: (deep.procrustes_to_final || []).map((value, i) => [i, value == null ? 0 : value]) },
      { color: '#a78bfa', width: 2.2, points: (deep.graph_procrustes || []).map((value, i) => [i, value == null ? 0 : value]) }
    ];
    drawLineChart(canvas, series, { height: 280, xMin: 0, xMax: Math.max(1, series[0].points.length - 1), yMin: 0, yMax: 1, xlabel: 'stream index', ylabel: 'Procrustes similarity' });
    const reading = id('atlas-world-reading');
    if (reading) {
      const graphScores = deep.graph_procrustes || [];
      const bestGraph = Math.max.apply(null, graphScores.concat([0]));
      const bestLayer = graphScores.indexOf(bestGraph);
      const intrinsic = deep.intrinsic_dimension || [];
      const finalIntrinsic = intrinsic.length ? intrinsic[intrinsic.length - 1] : null;
      reading.innerHTML =
        '<b>Current snapshot, read aloud:</b> the graph-spectrum Procrustes peaks at <b>' +
        h((state.data.meta.layers || [])[bestLayer] || '–') + '</b> with <b>' + fmt(bestGraph, 3) + '</b>; ' +
        'the final-stream Procrustes is <b>' + fmt((deep.procrustes_to_final || [])[deep.procrustes_to_final.length - 1], 3) + '</b>; ' +
        'the effective rank is <b>' + fmt((state.data.world_model.effective_rank || [])[state.layer], 2) + '</b> and the final TwoNN dimension is <b>' + fmt(finalIntrinsic, 2) + '</b>. ' +
        'A graph-spectrum score near 0 means the model has not turned the ontology into graph-like geometry yet; a score near 1 means the graph can be recovered up to rotation and scale.';
    }
  }

  function drawPrecision() {
    const canvas = id('atlas-precision-canvas');
    if (!canvas || !state.data || !state.data.world_model) return;
    const wm = state.data.world_model;
    const related = wm.precision_related[state.layer] || [];
    const exact = wm.precision_edge[state.layer] || [];
    const series = [
      { color: '#34d399', width: 2.2, points: related.map((value, i) => [i + 1, value || 0]) },
      { color: '#fbbf24', width: 1.6, points: exact.map((value, i) => [i + 1, value || 0]) }
    ];
    drawLineChart(canvas, series, { height: 280, xMin: 1, xMax: related.length, yMin: 0, yMax: 1, xlabel: 'k', ylabel: 'precision@k' });
  }

  function drawMargins() {
    const canvas = id('atlas-margin-canvas');
    if (!canvas || !state.data || !state.data.world_model) return;
    const margin = state.data.world_model.margins[state.layer] || {};
    drawSignedBars(canvas, ['edge', 'sibling', 'unrelated'],
      [margin.edge, margin.sibling, margin.unrelated],
      { height: 280, colors: ['#34d399', '#38bdf8', '#fb7185'] });
  }

  function drawCausalLayer() {
    const canvas = id('atlas-causal-layer-canvas');
    if (!canvas || !state.data || !state.data.causal) return;
    const effects = state.data.causal.layer_effects || [];
    drawSignedBars(canvas, effects.map(item => item.layer),
      effects.map(item => item.delta == null ? 0 : item.delta),
      { height: 260, colors: ['#38bdf8', '#a78bfa', '#fb7185', '#fbbf24', '#34d399'] });
  }

  function drawCausalHeads() {
    const canvas = id('atlas-causal-head-canvas');
    if (!canvas || !state.data || !state.data.causal) return;
    const matrix = state.data.causal.head_effects || [];
    const labels = (state.data.meta.layers || []).slice(1);
    drawHeatmap(canvas, matrix, {
      height: 260, kind: 'diverging',
      rowLabels: labels, colLabels: Array.from({ length: matrix[0] ? matrix[0].length : 0 }, (_, i) => 'h' + i),
      rowEvery: 1, colEvery: 1, hitLabel: true
    });
  }

  function drawRank() {
    const canvas = id('atlas-rank-canvas');
    if (!canvas || !state.data || !state.data.world_model) return;
    const values = state.data.world_model.effective_rank || [];
    const series = [{ color: '#34d399', width: 2.2, points: values.map((value, i) => [i, value == null ? 0 : value]) }];
    drawLineChart(canvas, series, { height: 260, xMin: 0, xMax: Math.max(1, values.length - 1), yMin: 0, xlabel: 'stream index', ylabel: 'effective rank' });
  }

  function drawRsa() {
    const canvas = id('atlas-rsa-canvas');
    if (!canvas || !state.data || !state.data.world_model) return;
    const data = state.data;
    const vectors = (data.concept_vectors || [])[state.layer] || [];
    const distances = data.world_model.graph_distance || [];
    if (!vectors.length || !distances.length) return;
    const points = [];
    for (let i = 0; i < vectors.length; i++) {
      const a = vectors[i];
      const na = vectorNorm(a) || 1;
      for (let j = i + 1; j < vectors.length; j++) {
        const b = vectors[j];
        const nb = vectorNorm(b) || 1;
        let dot = 0;
        for (let d = 0; d < a.length; d++) dot += a[d] * b[d];
        const cosine = dot / (na * nb);
        const distance = distances[i][j];
        if (distance < 0) continue;
        const jitter = (Math.sin(i * 12.9898 + j * 78.233) * 0.16);
        const color = distance === 1 ? '#34d399' : distance === 2 ? '#38bdf8' : '#fb7185';
        points.push({
          x: distance + jitter, y: cosine, color: color, r: 2.6, alpha: 0.6,
          html: '<b>' + h(data.nodes[i].id) + '</b> ↔ <b>' + h(data.nodes[j].id) + '</b><br>distance ' + distance + ' · cosine ' + fmt(cosine, 3)
        });
      }
    }
    draw2D(canvas, { points, lines: [] }, { height: 260, labels: false });
  }

  function drawWrites() {
    const canvas = id('atlas-writes-canvas');
    if (!canvas || !state.data) return;
    const data = state.data;
    const prompt = data.prompts[state.prompt] || data.prompts[0];
    if (!prompt) return;
    const tokenIndex = clamp(state.writeToken < 0 ? prompt.labels.length - 1 : state.writeToken, 0, prompt.labels.length - 1);
    const blocks = (prompt.attn_out || []).length;
    const attnValues = [];
    const mlpValues = [];
    for (let layer = 0; layer < blocks; layer++) {
      attnValues.push(vectorNorm(prompt.attn_out[layer][tokenIndex]));
      mlpValues.push(vectorNorm(prompt.mlp_out[layer][tokenIndex]));
    }
    const labels = Array.from({ length: blocks }, (_, i) => 'block ' + (i + 1));
    drawGroupedBars(canvas, labels, [
      { color: '#38bdf8', values: attnValues },
      { color: '#a78bfa', values: mlpValues }
    ], { height: 300 });
  }

  function graphSVGModel(nodes, trueEdges, modelEdges) {
    if (!nodes || !nodes.length) return '<div class="atlas-empty">No ontology graph.</div>';
    const byDepth = {};
    nodes.forEach(node => { const d = node.depth || 0; (byDepth[d] = byDepth[d] || []).push(node); });
    const depths = Object.keys(byDepth).map(Number).sort((a, b) => a - b);
    const maxDepth = Math.max.apply(null, depths.concat([0]));
    const maxCount = Math.max.apply(null, depths.map(d => byDepth[d].length).concat([1]));
    const colW = 96, rowH = 86;
    const W = Math.max(720, maxCount * colW + 130);
    const H = (maxDepth + 1) * rowH + 34;
    const pos = {};
    depths.forEach(d => {
      const list = byDepth[d].slice().sort((a, b) => a.id.localeCompare(b.id));
      list.forEach((node, i) => {
        pos[node.id] = { x: W / 2 + (i - (list.length - 1) / 2) * colW, y: 30 + d * rowH };
      });
    });
    const parts = ['<svg viewBox="0 0 ' + W + ' ' + H + '" role="img" style="width:' + W + 'px;height:' + H + 'px">'];
    (trueEdges || []).forEach(edge => {
      const a = pos[edge.source], b = pos[edge.target];
      if (!a || !b) return;
      parts.push('<path d="M' + a.x + ' ' + a.y + ' C' + a.x + ' ' + (a.y - 32) + ' ' + b.x + ' ' + (b.y + 32) + ' ' + b.x + ' ' + b.y + '" fill="none" stroke="rgba(100,116,139,.38)" stroke-width="1.1"/>');
    });
    (modelEdges || []).forEach(edge => {
      const a = pos[edge.source], b = pos[edge.target];
      if (!a || !b) return;
      const color = edge.correct ? '#34d399' : '#fb7185';
      parts.push('<path d="M' + a.x + ' ' + a.y + ' C' + a.x + ' ' + (a.y - 38) + ' ' + b.x + ' ' + (b.y + 38) + ' ' + b.x + ' ' + b.y + '" fill="none" stroke="' + color + '" stroke-width="1.6" stroke-dasharray="' + (edge.correct ? '0' : '5 4') + '" opacity="0.8"/>');
    });
    nodes.forEach(node => {
      const p = pos[node.id];
      if (!p) return;
      const color = depthColor(node.depth || 0, maxDepth);
      const r = 5.5;
      parts.push('<g class="atlas-node" data-node="' + attr(node.id) + '"><title>' + h(node.id + (node.parent ? ' → ' + node.parent : '')) + '</title>' +
        '<circle cx="' + p.x + '" cy="' + p.y + '" r="14" fill="transparent" pointer-events="all"/>' +
        (node.id === state.focusNode ? '<circle cx="' + p.x + '" cy="' + p.y + '" r="' + (r + 4) + '" fill="none" stroke="#fbbf24" stroke-width="1.5"/>' : '') +
        '<circle cx="' + p.x + '" cy="' + p.y + '" r="' + r + '" fill="' + color + '" stroke="#020617" stroke-width="1.4"/>' +
        '<text x="' + p.x + '" y="' + (p.y + r + 12) + '" text-anchor="middle" font-size="9.5" fill="#cbd5e1">' + h(node.id) + '</text></g>');
    });
    parts.push('</svg>');
    return parts.join('');
  }

  function renderInterventions() {
    const el = id('atlas-pane-interventions');
    if (!el) return;
    if (!state.data) { el.innerHTML = '<div class="atlas-empty">Analyze a snapshot first.</div>'; return; }
    const data = state.data;
    const behavior = data.behavior;
    const surgery = data.surgery;
    const dendrogram = data.dendrogram;
    if (!behavior || !surgery || !dendrogram) {
      el.innerHTML = '<div class="atlas-empty">This data file has no ontology sidecar, so behavior/surgery panels are unavailable.</div>';
      return;
    }
    const layers = data.meta.layers;
    const layerOptions = layers.map((name, i) => '<option value="' + i + '"' + (i === state.layer ? ' selected' : '') + '>' + h(name) + '</option>').join('');
    const wrong = behavior.edges.filter(edge => !edge.correct);
    const wrongRows = wrong.slice(0, 14).map(edge =>
      '<tr><td><b>' + h(edge.child) + '</b></td><td>' + h(edge.true_parent) + '</td>' +
      '<td><span class="atlas-badge other">' + h(edge.predicted) + '</span></td>' +
      '<td class="num">' + fmt(edge.probability, 3) + '</td>' +
      '<td>' + (edge.ancestor ? '<span class="badge ok">ancestor</span>' : '<span class="badge bad">wrong</span>') + '</td></tr>'
    ).join('');
    el.innerHTML =
      '<div class="atlas-card wide"><h3>Behavioral world-model audit</h3>' +
        '<div class="atlas-caption">Instead of reading hidden states, ask the model directly: for every ontology edge, prompt <b>“child is a/an”</b> and take the top word over the ontology vocabulary. Grey edges are the true graph; green/rose edges are the model’s predicted edges. This is the world model at the behavioural level.</div>' +
        '<div class="atlas-metrics">' +
          '<div class="atlas-metric"><div class="k">exact parent</div><div class="v">' + (behavior.accuracy * 100).toFixed(0) + '%</div><div class="s">predicted = true parent</div></div>' +
          '<div class="atlas-metric"><div class="k">ancestor</div><div class="v">' + (behavior.semantic_accuracy * 100).toFixed(0) + '%</div><div class="s">predicted is an ancestor of the child</div></div>' +
          '<div class="atlas-metric"><div class="k">edges audited</div><div class="v">' + behavior.edges.length + '</div><div class="s">wrong: ' + wrong.length + '</div></div>' +
        '</div>' +
        '<div class="atlas-graph-scroll">' + graphSVGModel(data.nodes, data.edges, behavior.graph_edges) + '</div>' +
        '<div class="atlas-legend"><span><i style="background:#64748b"></i>true edge</span><span><i style="background:#34d399"></i>predicted correctly</span><span><i style="background:#fb7185"></i>predicted wrongly</span></div>' +
        '<div class="atlas-equation">' + math('\\hat p(c)=\\arg\\max_{v\\in V} p(v\\mid \\text{“}c\\text{ is a”})', true) + '</div>' +
      '</div>' +
      '<div class="atlas-grid two">' +
        '<div class="atlas-card"><h3>Wrong predictions</h3>' +
          '<div class="atlas-caption">Where the behavioural world model disagrees with the ontology. “ancestor” means the model predicted a valid but less specific category.</div>' +
          '<div style="overflow:auto"><table class="atlas-table"><thead><tr><th>child</th><th>true parent</th><th>predicted</th><th>p</th><th>status</th></tr></thead><tbody>' + (wrongRows || '<tr><td colspan="5" class="muted">none</td></tr>') + '</tbody></table></div>' +
        '</div>' +
        '<div class="atlas-card"><h3>Confusion matrix</h3>' +
          '<div class="atlas-caption">Rows = true parent, columns = predicted word. This is the behavioural analogue of the representation tables.</div>' +
          '<canvas id="atlas-behavior-confusion" class="atlas-canvas heat" style="height:360px"></canvas>' +
        '</div>' +
      '</div>' +
      '<div class="atlas-grid two">' +
        '<div class="atlas-card"><h3>Concept-direction surgery</h3>' +
          '<div class="atlas-caption">Project one concept direction out of the last-position residual stream at each layer and measure the drop in p(' + h(surgery.target) + ') for <b>' + h(surgery.prompt) + '</b>. Positive = the removed concept supported the target; negative = it suppressed it.</div>' +
          '<canvas id="atlas-surgery-canvas" class="atlas-canvas heat" style="height:340px"></canvas>' +
          '<div class="atlas-equation">' + math('H_l\\leftarrow H_l-\\mathrm{proj}_{h_l(v)}H_l', true) + '</div>' +
        '</div>' +
        '<div class="atlas-card"><h3>Decodability vs causality</h3>' +
          '<div class="atlas-caption">Each point is a stream. x = parent-probe accuracy (information is decodable), y = causal ablation effect (information is actually used). Quadrants separate “present but unused” from “causally read out”.</div>' +
          '<canvas id="atlas-decodability-canvas" class="atlas-canvas" style="height:340px"></canvas>' +
        '</div>' +
      '</div>' +
      '<div class="atlas-card wide"><h3>Internal hierarchy · single-linkage dendrogram</h3>' +
        '<div class="atlas-caption">A purely internal clustering of the concept vectors at the selected stream. Leaves are ontology nodes, coloured by graph depth. Compare this tree with the situs graph: a world model should recover the ontology’s branch structure from representation similarity alone.</div>' +
        '<div class="atlas-controls"><label>stream <select id="atlas-dendro-layer">' + layerOptions + '</select></label><span class="atlas-badge" id="atlas-dendro-badge">stream: —</span></div>' +
        '<canvas id="atlas-dendrogram-canvas" class="atlas-canvas" style="height:560px"></canvas>' +
        '<div class="atlas-equation">' + math('d_{ij}=1-\\cos(h_l(i),h_l(j)),\\qquad \\text{single-linkage: } d(A,B)=\\min_{a\\in A,b\\in B}d_{ab}', true) + '</div>' +
      '</div>';
    const dendroSel = id('atlas-dendro-layer');
    if (dendroSel) dendroSel.addEventListener('change', () => {
      state.layer = Number(dendroSel.value);
      updateStreamBadge();
      drawSurgery();
      drawDendrogram();
      drawDecodability();
      refocus('atlas-dendro-layer');
    });
    drawBehavior();
    drawSurgery();
    drawDendrogram();
    drawDecodability();
    bindGraphNodes(el);
    updateStreamBadge();
    renderMathIn(el);
  }

  function drawBehavior() {
    const canvas = id('atlas-behavior-confusion');
    if (!canvas || !state.data || !state.data.behavior) return;
    const behavior = state.data.behavior;
    drawHeatmap(canvas, behavior.confusion, {
      height: 360, kind: 'sequential', from: '#0b1220', to: '#fbbf24',
      rowLabels: behavior.labels, colLabels: behavior.labels,
      rowEvery: 1, colEvery: 1, hitLabel: true
    });
  }

  function drawSurgery() {
    const canvas = id('atlas-surgery-canvas');
    if (!canvas || !state.data || !state.data.surgery) return;
    const surgery = state.data.surgery;
    drawHeatmap(canvas, surgery.effects, {
      height: 340, kind: 'diverging',
      rowLabels: surgery.concepts, colLabels: surgery.layers,
      rowEvery: 1, colEvery: 1, hitLabel: true
    });
  }

  function drawDendrogram() {
    const canvas = id('atlas-dendrogram-canvas');
    if (!canvas || !state.data || !state.data.dendrogram) return;
    const dendro = state.data.dendrogram;
    const merges = dendro.merges[state.layer] || [];
    const order = dendro.order[state.layer] || [];
    const labels = dendro.labels || [];
    const n = labels.length;
    if (!n) return;
    const height = Math.max(420, n * 18 + 50);
    const { ctx, w, h } = prep(canvas, height);
    const left = 132, right = 24, top = 20, bottom = 34;
    const plotW = w - left - right, plotH = h - top - bottom;
    const orderIndex = {};
    order.forEach((leaf, index) => { orderIndex[leaf] = index; });
    const children = {};
    const mergeById = {};
    merges.forEach((merge, i) => {
      const id = n + i;
      children[id] = [merge.left, merge.right];
      mergeById[id] = merge;
    });
    const maxDistance = merges.length ? Math.max.apply(null, merges.map(m => m.distance)) : 1;
    const xScale = value => left + (value / Math.max(1e-9, maxDistance)) * plotW;
    const yScale = value => top + (value / Math.max(1, n - 1)) * plotH;
    const memo = {};
    function nodeY(node) {
      if (node < n) return orderIndex[node] == null ? 0 : orderIndex[node];
      if (memo[node] != null) return memo[node];
      const [a, b] = children[node];
      memo[node] = (nodeY(a) + nodeY(b)) / 2;
      return memo[node];
    }
    function drawNode(node) {
      if (node < n) return { x: 0, y: orderIndex[node] == null ? 0 : orderIndex[node] };
      const [a, b] = children[node];
      const A = drawNode(a), B = drawNode(b);
      const x = mergeById[node].distance;
      const y = (A.y + B.y) / 2;
      ctx.strokeStyle = 'rgba(148,163,184,.55)';
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo(xScale(A.x), yScale(A.y));
      ctx.lineTo(xScale(x), yScale(A.y));
      ctx.moveTo(xScale(B.x), yScale(B.y));
      ctx.lineTo(xScale(x), yScale(B.y));
      ctx.moveTo(xScale(x), yScale(A.y));
      ctx.lineTo(xScale(x), yScale(B.y));
      ctx.stroke();
      return { x, y };
    }
    const depth = {};
    (state.data.nodes || []).forEach(node => { depth[node.id] = node.depth || 0; });
    const maxDepth = Math.max.apply(null, Object.values(depth).concat([0]));
    ctx.font = '9.5px ui-monospace, monospace';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    order.forEach((leaf, index) => {
      const label = labels[leaf];
      ctx.fillStyle = depthColor(depth[label] || 0, maxDepth);
      ctx.fillText(label, left - 8, yScale(index));
    });
    if (merges.length) drawNode(n + merges.length - 1);
    ctx.strokeStyle = 'rgba(148,163,184,.25)';
    ctx.beginPath(); ctx.moveTo(left, h - bottom); ctx.lineTo(left + plotW, h - bottom); ctx.stroke();
    ctx.fillStyle = '#64748b'; ctx.textAlign = 'center'; ctx.textBaseline = 'top';
    for (let i = 0; i <= 4; i++) {
      const value = maxDistance * i / 4;
      ctx.fillText(fmt(value, 2), left + plotW * i / 4, h - bottom + 6);
    }
    const badge = id('atlas-dendro-badge');
    if (badge) badge.textContent = 'stream: ' + (state.data.meta.layers[state.layer] || '—');
  }

  function drawDecodability() {
    const canvas = id('atlas-decodability-canvas');
    if (!canvas || !state.data) return;
    const metrics = state.data.metrics || [];
    const effects = state.data.causal && state.data.causal.layer_effects ? state.data.causal.layer_effects : [];
    const points = [];
    metrics.forEach((metric, i) => {
      const effect = effects[i] ? effects[i].delta : null;
      if (metric.parent_accuracy == null || effect == null) return;
      points.push({
        x: metric.parent_accuracy, y: effect, color: layerColor(i, metrics.length),
        r: 5.4, label: metric.layer,
        html: '<b>' + h(metric.layer) + '</b><br>probe accuracy ' + fmt(metric.parent_accuracy, 3) + '<br>causal Δ ' + fmt(effect, 3)
      });
    });
    const lines = [
      { points: [{ x: 0.5, y: -1 }, { x: 0.5, y: 1 }], color: 'rgba(148,163,184,.22)', width: 1, alpha: 0.6 },
      { points: [{ x: 0, y: 0 }, { x: 1, y: 0 }], color: 'rgba(148,163,184,.22)', width: 1, alpha: 0.6 }
    ];
    draw2D(canvas, { points, lines }, { height: 340, labels: true, labelSize: 10 });
  }

  function arrowHead(ctx, x, y, angle, size, color) {
    ctx.save();
    ctx.translate(x, y);
    ctx.rotate(angle);
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.moveTo(0, 0);
    ctx.lineTo(-size, -size * 0.48);
    ctx.lineTo(-size, size * 0.48);
    ctx.closePath();
    ctx.fill();
    ctx.restore();
  }

  function curvedArrow(ctx, x1, y1, x2, y2, color, width, alpha, dash) {
    const cx1 = x1 + (x2 - x1) * 0.38;
    const cy1 = y1;
    const cx2 = x1 + (x2 - x1) * 0.62;
    const cy2 = y2;
    ctx.save();
    ctx.globalAlpha = alpha == null ? 0.7 : alpha;
    ctx.strokeStyle = color;
    ctx.lineWidth = width || 1;
    if (dash) ctx.setLineDash(dash);
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.bezierCurveTo(cx1, cy1, cx2, cy2, x2, y2);
    ctx.stroke();
    arrowHead(ctx, x2, y2, Math.atan2(y2 - cy2, x2 - cx2), 8, color);
    ctx.restore();
  }

  function fitToBox(points, x0, y0, x1, y1, pad) {
    const proj = projector(points, Math.max(1, x1 - x0), Math.max(1, y1 - y0), pad == null ? 18 : pad);
    return { x: value => x0 + proj.x(value), y: value => y0 + proj.y(value) };
  }

  function kmeans(vectors, k, iterations) {
    const n = vectors.length;
    if (!n || !vectors[0].length) return { centroids: [], assignments: [] };
    const centroids = [vectors[0].slice()];
    while (centroids.length < Math.min(k, n)) {
      let bestIndex = 0, bestDistance = -1;
      for (let i = 0; i < n; i++) {
        let nearest = Infinity;
        centroids.forEach(center => {
          let sum = 0;
          for (let d = 0; d < vectors[i].length; d++) { const diff = vectors[i][d] - center[d]; sum += diff * diff; }
          nearest = Math.min(nearest, sum);
        });
        if (nearest > bestDistance) { bestDistance = nearest; bestIndex = i; }
      }
      centroids.push(vectors[bestIndex].slice());
    }
    const assignments = new Array(n).fill(0);
    for (let iter = 0; iter < (iterations || 24); iter++) {
      for (let i = 0; i < n; i++) {
        let best = 0, bestDistance = Infinity;
        centroids.forEach((center, c) => {
          let sum = 0;
          for (let d = 0; d < vectors[i].length; d++) { const diff = vectors[i][d] - center[d]; sum += diff * diff; }
          if (sum < bestDistance) { bestDistance = sum; best = c; }
        });
        assignments[i] = best;
      }
      const sums = centroids.map(() => new Array(vectors[0].length).fill(0));
      const counts = centroids.map(() => 0);
      for (let i = 0; i < n; i++) {
        const c = assignments[i];
        counts[c] += 1;
        for (let d = 0; d < vectors[i].length; d++) sums[c][d] += vectors[i][d];
      }
      for (let c = 0; c < centroids.length; c++) {
        if (counts[c]) centroids[c] = sums[c].map(value => value / counts[c]);
      }
    }
    return { centroids, assignments };
  }

  function renderArrows() {
    const el = id('atlas-pane-arrows');
    if (!el) return;
    if (!state.data) { el.innerHTML = '<div class="atlas-empty">Analyze a snapshot first.</div>'; return; }
    const data = state.data;
    const nodes = data.nodes || [];
    const hasOntology = nodes.length && (data.concept_pca || []).length;
    const layers = data.meta.layers || [];
    const layerOptions = layers.map((name, i) => '<option value="' + i + '"' + (i === state.layer ? ' selected' : '') + '>' + h(name) + '</option>').join('');
    const conceptOptions = nodes.map(node => '<option value="' + attr(node.id) + '"' + (node.id === state.focusNode ? ' selected' : '') + '>' + h(node.id) + '</option>').join('');
    const promptOptions = data.prompts.map((p, i) => '<option value="' + i + '"' + (i === state.prompt ? ' selected' : '') + '>' + h(p.text) + '</option>').join('');
    el.innerHTML =
      '<div class="atlas-kpis" id="atlas-arrow-kpis"></div>' +
      '<div class="atlas-card wide arrow-reading"><h3>How to read the five arrows</h3>' +
        '<div class="atlas-grid two">' +
          '<div class="atlas-human"><b>1 · Bipartite map</b><br>Left = real ontology objects. Right = the same objects inside the model at one stream. Each arrow is the identity map; if arrows cross, the model’s internal layout has reorganized the graph.</div>' +
          '<div class="atlas-human"><b>2 · Soft flow</b><br>Ribbon width = how much an object belongs to an internal cluster. Several ontology branches merging into one cluster means the model compresses distinctions.</div>' +
          '<div class="atlas-human"><b>3 · Is-a quiver</b><br>Grey = the true child→parent edge. Blue dashed = h(child)+mean is-a direction. If blue lands on the parent, the relation is linear; rose is the error.</div>' +
          '<div class="atlas-human"><b>4 · Layer fan</b><br>Follow one object across streams. The gold anchor is its real identity; each panel shows where the internal state moves as depth increases.</div>' +
        '</div>' +
        '<div class="atlas-human" style="margin-top:8px"><b>5 · Token attribution</b><br>Arrows point from input tokens into the concept state. Brighter/wider means that token contributed more. This answers “which words built this internal object?”</div>' +
      '</div>' +
      (hasOntology ? (
        '<div class="atlas-card wide"><h3>1 · Bipartite correspondence map</h3>' +
          '<div class="atlas-caption">The literal picture you asked for: every real ontology node on the left, its internal concept state on the right, and an arrow between them. The right panel is the internal PCA at the selected stream. Curves are coloured by ontology depth.</div>' +
          '<div class="atlas-controls"><label>stream <select id="atlas-arrow-layer">' + layerOptions + '</select></label><span class="atlas-badge" id="atlas-arrow-badge">stream: —</span></div>' +
          '<canvas id="atlas-bipartite-canvas" class="atlas-canvas" style="height:560px"></canvas>' +
          '<div class="atlas-equation">' + math('\\phi_l: v \\in V \\;\\longmapsto\\; h_l(v) \\in \\mathbb{R}^C', true) + '</div>' +
        '</div>' +
        '<div class="atlas-card wide"><h3>2 · Soft flow from ontology to internal clusters</h3>' +
          '<div class="atlas-caption">Each real object sends a ribbon to each internal cluster. Ribbon width is the soft membership of the object in that cluster, computed from distances between its concept vector and the cluster centroids. This shows which real branches collapse into the same internal cluster.</div>' +
          '<div class="atlas-controls"><label>clusters <select id="atlas-sankey-k"><option value="4"' + (state.sankeyK === 4 ? ' selected' : '') + '>4</option><option value="5"' + (state.sankeyK === 5 ? ' selected' : '') + '>5</option><option value="6"' + (state.sankeyK === 6 ? ' selected' : '') + '>6</option><option value="8"' + (state.sankeyK === 8 ? ' selected' : '') + '>8</option></select></label></div>' +
          '<canvas id="atlas-sankey-canvas" class="atlas-canvas" style="height:620px"></canvas>' +
          '<div class="atlas-equation">' + math('w_{i,c}=\\frac{\\exp(-\\|h_l(i)-\\mu_c\\|^2/T)}{\\sum_k \\exp(-\\|h_l(i)-\\mu_k\\|^2/T)}', true) + '</div>' +
        '</div>' +
        '<div class="atlas-card wide"><h3>3 · Is-a operator quiver</h3>' +
          '<div class="atlas-caption">Every true is-a edge is an arrow from h(child) to h(parent). The dashed arrow is what the learned mean relation direction predicts, h(child)+d. The small rose segment is the residual. A good linear homomorphism makes the dashed arrow land on the parent.</div>' +
          '<canvas id="atlas-quiver-canvas" class="atlas-canvas" style="height:560px"></canvas>' +
          '<div id="atlas-quiver-summary" class="atlas-human" style="margin-top:8px"></div>' +
          '<div class="atlas-legend"><span><i style="background:#94a3b8"></i>true edge</span><span><i style="background:#38bdf8"></i>learned h(child)+d</span><span><i style="background:#fb7185"></i>residual</span><span><i style="background:#fbbf24"></i>mean d</span></div>' +
          '<div class="atlas-equation">' + math('h_l(\\mathrm{parent}) \\approx h_l(\\mathrm{child}) + d_l,\\qquad d_l=\\mathbb{E}_{(u\\to v)}[h_l(v)-h_l(u)]', true) + '</div>' +
        '</div>' +
        '<div class="atlas-card wide"><h3>4 · One real object, one arrow per layer</h3>' +
          '<div class="atlas-caption">Choose an ontology object. The left anchor is its real identity; each mini-panel is the internal concept cloud at one stream. The arrow shows where that same real object lands in each layer’s internal space. This is the layer-by-layer correspondence fan.</div>' +
          '<div class="atlas-controls"><label>object <select id="atlas-arrow-concept">' + conceptOptions + '</select></label></div>' +
          '<canvas id="atlas-layerfan-canvas" class="atlas-canvas" style="height:470px"></canvas>' +
          '<div class="atlas-legend"><span><i style="background:#fbbf24"></i>selected object</span><span><i style="background:#38bdf8"></i>child → parent in the layer</span></div>' +
          '<canvas id="atlas-fan-margin-canvas" class="atlas-canvas" style="height:200px;margin-top:8px"></canvas>' +
          '<div class="atlas-equation">' + math('v \\;\\longmapsto\\; \\{\\phi_0(v),\\phi_1(v),\\ldots,\\phi_L(v)\\}', true) + '</div>' +
        '</div>'
      ) : '<div class="atlas-card wide"><div class="atlas-empty">No ontology sidecar — the correspondence arrows need the data-generating graph.</div></div>') +
      '<div class="atlas-card wide"><h3>5 · Token → concept attribution arrows</h3>' +
        '<div class="atlas-caption">Which input tokens build the internal state at a chosen position? Attention rollout gives a composed importance for every earlier token. The arrows point from tokens into the concept state; wider and brighter means more contribution.</div>' +
        '<div class="atlas-controls"><label>sentence <select id="atlas-attr-prompt">' + promptOptions + '</select></label><label>state at token <select id="atlas-attr-token"></select></label></div>' +
        '<canvas id="atlas-attribution-canvas" class="atlas-canvas" style="height:430px"></canvas>' +
        '<div id="atlas-attr-summary" class="atlas-human" style="margin-top:8px"></div>' +
        '<div class="atlas-legend"><span><i style="background:#94a3b8"></i>low contribution</span><span><i style="background:#38bdf8"></i>medium</span><span><i style="background:#fbbf24"></i>high</span></div>' +
        '<div class="atlas-equation">' + math('\\alpha_{t\\leftarrow s} = [\\prod_l (0.5A_l+0.5I)]_{t,s}', true) + '</div>' +
      '</div>';
    const layerSel = id('atlas-arrow-layer');
    const conceptSel = id('atlas-arrow-concept');
    const promptSel = id('atlas-attr-prompt');
    const tokenSel = id('atlas-attr-token');
    const sankeyK = id('atlas-sankey-k');
    function fillTokens() {
      if (!tokenSel) return;
      const prompt = data.prompts[state.prompt] || data.prompts[0];
      if (!prompt) return;
      const maxToken = prompt.labels.length - 1;
      if (state.writeToken < 0 || state.writeToken > maxToken) state.writeToken = maxToken;
      tokenSel.innerHTML = prompt.labels.map((label, i) =>
        '<option value="' + i + '"' + (i === state.writeToken ? ' selected' : '') + '>' + i + ' · ' + h(shortToken(label)) + '</option>'
      ).join('');
    }
    if (layerSel) layerSel.addEventListener('change', () => {
      state.layer = Number(layerSel.value);
      updateStreamBadge();
      drawBipartite();
      drawSankey();
      drawQuiver();
      drawLayerFan();
      drawAttribution();
      renderArrowKpis();
      refocus('atlas-arrow-layer');
    });
    if (conceptSel) conceptSel.addEventListener('change', () => { state.focusNode = conceptSel.value; drawLayerFan(); renderArrowKpis(); });
    if (promptSel) promptSel.addEventListener('change', () => { state.prompt = Number(promptSel.value); fillTokens(); drawAttribution(); renderArrowKpis(); });
    if (tokenSel) tokenSel.addEventListener('change', () => { state.writeToken = Number(tokenSel.value); drawAttribution(); renderArrowKpis(); });
    if (sankeyK) sankeyK.addEventListener('change', () => { state.sankeyK = Number(sankeyK.value); drawSankey(); renderArrowKpis(); });
    fillTokens();
    drawBipartite();
    drawSankey();
    drawQuiver();
    drawLayerFan();
    drawAttribution();
    renderArrowKpis();
    updateStreamBadge();
    renderMathIn(el);
  }

  function cosineVectors(a, b) {
    if (!a || !b || a.length !== b.length) return 0;
    let dot = 0, na = 0, nb = 0;
    for (let i = 0; i < a.length; i++) { dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
    return dot / Math.sqrt((na || 1) * (nb || 1));
  }

  function renderArrowKpis() {
    const el = id('atlas-arrow-kpis');
    if (!el || !state.data) return;
    const data = state.data;
    const layer = state.layer;
    const nodes = data.nodes || [];
    const vectors = (data.concept_vectors || [])[layer] || [];
    const wm = data.world_model;
    const deep = data.deep;
    const preservation = wm && wm.precision_related && wm.precision_related[layer] ? wm.precision_related[layer][2] : null;
    let meanAlignment = null;
    if (nodes.length && vectors.length) {
      const index = {};
      nodes.forEach((node, i) => { index[node.id] = i; });
      const edges = (data.edges || []).filter(e => index[e.source] != null && index[e.target] != null);
      if (edges.length) {
        const mean = new Array(vectors[0].length).fill(0);
        edges.forEach(edge => {
          const a = vectors[index[edge.source]], b = vectors[index[edge.target]];
          for (let d = 0; d < mean.length; d++) mean[d] += (b[d] - a[d]) / edges.length;
        });
        meanAlignment = edges.reduce((sum, edge) => {
          const a = vectors[index[edge.source]], b = vectors[index[edge.target]];
          const delta = b.map((value, d) => value - a[d]);
          return sum + cosineVectors(delta, mean);
        }, 0) / edges.length;
      }
    }
    let purity = null;
    if (vectors.length && nodes.length) {
      const model = kmeans(vectors, state.sankeyK, 20);
      const counts = model.centroids.map(() => ({}));
      model.assignments.forEach((cluster, i) => {
        const label = nodes[i].parent || 'root';
        counts[cluster][label] = (counts[cluster][label] || 0) + 1;
      });
      let correct = 0;
      counts.forEach(bucket => {
        const values = Object.values(bucket);
        if (values.length) correct += Math.max.apply(null, values);
      });
      purity = correct / nodes.length;
    }
    let parentCosine = null;
    const selected = nodes.find(node => node.id === state.focusNode);
    if (selected && selected.parent && vectors.length) {
      const a = nodes.findIndex(node => node.id === selected.id);
      const b = nodes.findIndex(node => node.id === selected.parent);
      if (a >= 0 && b >= 0) parentCosine = cosineVectors(vectors[a], vectors[b]);
    }
    let topToken = '–', topWeight = null;
    const prompt = data.prompts[state.prompt] || data.prompts[0];
    if (prompt) {
      const T = prompt.labels.length;
      const tokenIndex = clamp(state.writeToken < 0 ? T - 1 : state.writeToken, 0, T - 1);
      const rollout = attentionRollout(prompt);
      const row = rollout[tokenIndex] || [];
      let best = -1, bestIndex = 0;
      row.forEach((value, i) => { if (value > best) { best = value; bestIndex = i; } });
      if (best >= 0) { topToken = shortToken(prompt.labels[bestIndex]); topWeight = best; }
    }
    const graphProc = deep && deep.graph_procrustes ? deep.graph_procrustes[layer] : null;
    const cards = [
      ['mapping preservation', preservation == null ? '–' : (preservation * 100).toFixed(0) + '%', 'internal 3-NN within graph distance 2'],
      ['mean is-a alignment', meanAlignment == null ? '–' : meanAlignment.toFixed(3), 'cosine to the mean relation direction'],
      ['cluster purity', purity == null ? '–' : (purity * 100).toFixed(0) + '%', 'clusters vs ontology parent'],
      ['selected parent cos', parentCosine == null ? '–' : parentCosine.toFixed(3), (selected ? selected.id + ' ↔ ' + (selected.parent || '—') : 'no selection')],
      ['top token contribution', topWeight == null ? '–' : (topWeight * 100).toFixed(0) + '%', topToken],
      ['graph Procrustes', graphProc == null ? '–' : graphProc.toFixed(3), 'selected stream vs graph spectrum']
    ];
    el.innerHTML = cards.map(item => '<div class="atlas-kpi"><div class="k">' + h(item[0]) + '</div><div class="v">' + h(item[1]) + '</div><div class="s">' + h(item[2]) + '</div></div>').join('');
  }

  function drawBipartite() {
    const canvas = id('atlas-bipartite-canvas');
    if (!canvas || !state.data || !(state.data.nodes || []).length) return;
    const data = state.data;
    const nodes = data.nodes;
    const coords = (data.concept_pca || [])[state.layer] || [];
    if (!coords.length) return;
    const { ctx, w, h } = prep(canvas, 560);
    const leftBox = { x0: 12, y0: 34, x1: Math.max(260, w * 0.3), y1: h - 30 };
    const rightBox = { x0: Math.max(320, w * 0.36), y0: 34, x1: w - 14, y1: h - 30 };
    const byDepth = {};
    nodes.forEach(node => { const d = node.depth || 0; (byDepth[d] = byDepth[d] || []).push(node); });
    const depths = Object.keys(byDepth).map(Number).sort((a, b) => a - b);
    const maxDepth = Math.max.apply(null, depths.concat([0]));
    const leftPos = {};
    depths.forEach((d, row) => {
      const list = byDepth[d].slice().sort((a, b) => a.id.localeCompare(b.id));
      list.forEach((node, i) => {
        leftPos[node.id] = {
          x: leftBox.x0 + (leftBox.x1 - leftBox.x0) * (list.length === 1 ? 0.5 : i / (list.length - 1)),
          y: leftBox.y0 + (leftBox.y1 - leftBox.y0) * (maxDepth === 0 ? 0.5 : row / maxDepth)
        };
      });
      const band = (leftBox.y1 - leftBox.y0) / Math.max(1, maxDepth + 1);
      const bandY = leftBox.y0 + (leftBox.y1 - leftBox.y0) * (maxDepth === 0 ? 0.5 : row / maxDepth) - band / 2;
      ctx.save();
      ctx.fillStyle = row % 2 === 0 ? 'rgba(56,189,248,.045)' : 'rgba(167,139,250,.035)';
      ctx.fillRect(leftBox.x0, bandY, leftBox.x1 - leftBox.x0, band);
      ctx.restore();
      label(ctx, 'depth ' + d, leftBox.x0 + 4, bandY + 8, 'rgba(148,163,184,.65)', 8, 'left');
    });
    const internalPoints = nodes.map((node, i) => ({ id: node.id, x: coords[i][0], y: coords[i][1], depth: node.depth || 0 }));
    const fit = fitToBox(internalPoints, rightBox.x0, rightBox.y0, rightBox.x1, rightBox.y1, 28);
    const rightPos = {};
    internalPoints.forEach(point => { rightPos[point.id] = { x: fit.x(point.x), y: fit.y(point.y), depth: point.depth }; });
    const nnBySource = {};
    ((data.world_model && data.world_model.nn_edges && data.world_model.nn_edges[state.layer]) || []).forEach(edge => {
      (nnBySource[edge.source] = nnBySource[edge.source] || []).push(edge);
    });
    function preservation(nodeId) {
      const list = nnBySource[nodeId] || [];
      if (!list.length) return null;
      return list.filter(edge => edge.distance >= 1 && edge.distance <= 2).length / list.length;
    }
    ctx.save();
    ctx.strokeStyle = 'rgba(148,163,184,.14)';
    ctx.strokeRect(leftBox.x0, leftBox.y0 - 10, leftBox.x1 - leftBox.x0, leftBox.y1 - leftBox.y0 + 10);
    ctx.strokeRect(rightBox.x0, rightBox.y0 - 10, rightBox.x1 - rightBox.x0, rightBox.y1 - rightBox.y0 + 10);
    ctx.restore();
    const hits = [];
    nodes.forEach(node => {
      const a = leftPos[node.id], b = rightPos[node.id];
      if (!a || !b) return;
      const p = preservation(node.id);
      const color = p == null ? '#64748b' : ramp(p, ['#fb7185', '#fbbf24', '#34d399']);
      const selected = node.id === state.focusNode;
      curvedArrow(ctx, a.x, a.y, b.x, b.y, color, selected ? 2.6 : 1.0, selected ? 0.98 : 0.28 + 0.4 * (p == null ? 0.3 : p), selected ? null : [3, 4]);
    });
    nodes.forEach(node => {
      const a = leftPos[node.id], b = rightPos[node.id];
      if (!a || !b) return;
      const color = depthColor(node.depth || 0, maxDepth);
      dot(ctx, a.x, a.y, 4.2, color, 1);
      dot(ctx, b.x, b.y, 4.2, color, 1);
      if (node.id === state.focusNode) {
        ctx.save();
        ctx.strokeStyle = '#fbbf24';
        ctx.lineWidth = 1.5;
        ctx.beginPath(); ctx.arc(a.x, a.y, 7, 0, Math.PI * 2); ctx.stroke();
        ctx.beginPath(); ctx.arc(b.x, b.y, 7, 0, Math.PI * 2); ctx.stroke();
        ctx.restore();
      }
      label(ctx, node.id, a.x, a.y + 12, '#cbd5e1', 8.5, 'center');
      label(ctx, node.id, b.x + 6, b.y - 6, '#cbd5e1', 8.5, 'left');
      const p = preservation(node.id);
      const nearest = (nnBySource[node.id] || [])[0];
      const html = '<b>' + esc(node.id) + '</b><br>parent: ' + esc(node.parent || '—') +
        '<br>depth: ' + (node.depth || 0) +
        '<br>preservation: ' + (p == null ? '—' : (p * 100).toFixed(0) + '%') +
        (nearest ? '<br>nearest internal: <b>' + esc(nearest.target) + '</b> (cos ' + fmt(nearest.cosine, 2) + ', dist ' + nearest.distance + ')' : '');
      hits.push({ x: a.x, y: a.y, html });
      hits.push({ x: b.x, y: b.y, html });
    });
    attachHits(canvas, hits);
    label(ctx, 'ONTOLOGY (layer-free)', (leftBox.x0 + leftBox.x1) / 2, 16, '#94a3b8', 10, 'center');
    label(ctx, 'INTERNAL STATE · ' + (data.meta.layers[state.layer] || ''), (rightBox.x0 + rightBox.x1) / 2, 16, '#94a3b8', 10, 'center');
    label(ctx, 'arrow colour = neighbourhood preservation', (leftBox.x1 + rightBox.x0) / 2, h - 8, '#64748b', 8.5, 'center');
    const badge = id('atlas-arrow-badge');
    if (badge) badge.textContent = 'stream: ' + (data.meta.layers[state.layer] || '—');
  }

  function drawSankey() {
    const canvas = id('atlas-sankey-canvas');
    if (!canvas || !state.data || !(state.data.nodes || []).length) return;
    const data = state.data;
    const nodes = data.nodes;
    const vectors = (data.concept_vectors || [])[state.layer] || [];
    if (!vectors.length) return;
    const { ctx, w, h } = prep(canvas, 620);
    const left = 160, right = w - 230, top = 24, bottom = h - 24;
    const k = Math.min(state.sankeyK || 5, Math.max(2, nodes.length - 1));
    const model = kmeans(vectors, k, 24);
    const centroids = model.centroids;
    if (!centroids.length) return;
    const distances = vectors.map(vector => centroids.map(center => {
      let sum = 0;
      for (let d = 0; d < vector.length; d++) { const diff = vector[d] - center[d]; sum += diff * diff; }
      return sum;
    }));
    const minDistances = distances.map(row => Math.min.apply(null, row));
    const temperature = Math.max(1e-6, minDistances.reduce((a, b) => a + b, 0) / Math.max(1, minDistances.length));
    const rawWeights = distances.map(row => {
      const min = Math.min.apply(null, row);
      const values = row.map(value => Math.exp(-(value - min) / temperature));
      const total = values.reduce((a, b) => a + b, 0) || 1;
      return values.map(value => value / total);
    });
    const totals = centroids.map((_, c) => rawWeights.reduce((sum, row) => sum + row[c], 0));
    const clusterOrder = centroids.map((_, c) => c).sort((a, b) => totals[b] - totals[a]);
    const orderIndex = {};
    clusterOrder.forEach((c, i) => { orderIndex[c] = i; });
    const order = nodes.map((node, i) => ({ node, i })).sort((a, b) => (a.node.depth - b.node.depth) || a.node.id.localeCompare(b.node.id));
    const slot = (bottom - top) / order.length;
    const palette = ['#38bdf8', '#a78bfa', '#34d399', '#fbbf24', '#fb7185', '#f472b6', '#22d3ee', '#c084fc'];
    const clusterColor = clusterOrder.map((_, i) => palette[i % palette.length]);
    const clusterHeight = clusterOrder.map(c => totals[c] * slot);
    const clusterY = [];
    let cursor = top;
    clusterHeight.forEach(height => { clusterY.push(cursor); cursor += height; });
    const rightCursor = clusterY.slice();
    const weights = rawWeights.map(row => {
      const reordered = clusterOrder.map(c => row[c]);
      const total = reordered.reduce((a, b) => a + b, 0) || 1;
      return reordered.map(value => value / total);
    });
    order.forEach((item, row) => {
      const nodeTop = top + row * slot;
      let inner = nodeTop;
      const sourceVector = vectors[item.i];
      weights[item.i].forEach((weight, c) => {
        const thickness = weight * slot;
        if (thickness <= 0.01) return;
        const y0 = inner;
        const y1 = inner + thickness;
        const cy0 = rightCursor[c];
        const cy1 = rightCursor[c] + weight * slot;
        rightCursor[c] += weight * slot;
        inner += thickness;
        ctx.beginPath();
        ctx.moveTo(left, y0);
        ctx.bezierCurveTo(left + (right - left) * 0.42, y0, left + (right - left) * 0.58, cy0, right, cy0);
        ctx.lineTo(right, cy1);
        ctx.bezierCurveTo(left + (right - left) * 0.58, cy1, left + (right - left) * 0.42, y1, left, y1);
        ctx.closePath();
        ctx.globalAlpha = item.node.id === state.focusNode ? 0.5 : 0.22;
        ctx.fillStyle = clusterColor[c];
        ctx.fill();
        ctx.globalAlpha = 1;
      });
      ctx.fillStyle = '#cbd5e1';
      ctx.font = '9px ui-monospace, monospace';
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      ctx.fillText(item.node.id, left - 8, nodeTop + slot / 2);
    });
    clusterOrder.forEach((c, ci) => {
      const height = clusterHeight[ci];
      const y = clusterY[ci] + height / 2;
      let nearestIndex = 0, nearestDistance = Infinity;
      const centroid = centroids[c];
      vectors.forEach((vector, i) => {
        let sum = 0;
        for (let d = 0; d < vector.length; d++) { const diff = vector[d] - centroid[d]; sum += diff * diff; }
        if (sum < nearestDistance) { nearestDistance = sum; nearestIndex = i; }
      });
      const members = nodes.map((node, i) => ({ node, weight: weights[i][ci] })).sort((a, b) => b.weight - a.weight).slice(0, 3);
      ctx.fillStyle = clusterColor[ci];
      ctx.beginPath();
      ctx.arc(right + 4, y, 4, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = clusterColor[ci];
      ctx.font = '10px ui-monospace, monospace';
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      ctx.fillText('cluster ' + (ci + 1) + ' · nearest ' + nodes[nearestIndex].id, right + 14, y - 14);
      ctx.fillStyle = '#94a3b8';
      ctx.font = '8px ui-monospace, monospace';
      ctx.fillText((totals[c] * 100).toFixed(0) + '% · ' + members.map(m => m.node.id).join(', '), right + 14, y + 1);
    });
    label(ctx, 'ONTOLOGY', left - 8, top - 8, '#94a3b8', 9, 'right');
    label(ctx, 'INTERNAL CLUSTERS', right + 14, top - 8, '#94a3b8', 9, 'left');
  }

  function drawQuiver() {
    const canvas = id('atlas-quiver-canvas');
    if (!canvas || !state.data || !(state.data.nodes || []).length) return;
    const data = state.data;
    const nodes = data.nodes;
    const coords = (data.concept_pca || [])[state.layer] || [];
    const vectors = (data.concept_vectors || [])[state.layer] || [];
    if (!coords.length || !vectors.length) return;
    const { ctx, w, h } = prep(canvas, 560);
    const points = coords.map((c, i) => ({ x: c[0], y: c[1], id: nodes[i].id, depth: nodes[i].depth || 0 }));
    const fit = fitToBox(points, 30, 30, w - 30, h - 30, 36);
    const pos = {};
    points.forEach(point => { pos[point.id] = { x: fit.x(point.x), y: fit.y(point.y) }; });
    const index = {};
    nodes.forEach((node, i) => { index[node.id] = i; });
    const edgePairs = (data.edges || []).filter(edge => index[edge.source] != null && index[edge.target] != null);
    const meanDelta = new Array(vectors[0].length).fill(0);
    edgePairs.forEach(edge => {
      const a = vectors[index[edge.source]], b = vectors[index[edge.target]];
      for (let d = 0; d < meanDelta.length; d++) meanDelta[d] += (b[d] - a[d]) / Math.max(1, edgePairs.length);
    });
    const alignments = [];
    edgePairs.forEach(edge => {
      const a = vectors[index[edge.source]], b = vectors[index[edge.target]];
      const delta = b.map((value, d) => value - a[d]);
      const alignment = cosineVectors(delta, meanDelta);
      alignments.push({ edge, alignment });
    });
    alignments.sort((a, b) => b.alignment - a.alignment);
    alignments.forEach(item => {
      const edge = item.edge;
      const A = pos[edge.source], B = pos[edge.target];
      if (!A || !B) return;
      const selected = edge.source === state.focusNode || edge.target === state.focusNode;
      const color = item.alignment >= 0 ? mix('#0b1220', '#34d399', item.alignment) : mix('#0b1220', '#fb7185', -item.alignment);
      curvedArrow(ctx, A.x, A.y, B.x, B.y, color, selected ? 2.3 : 1.15, selected ? 0.95 : 0.35 + 0.3 * Math.abs(item.alignment), [3, 4]);
      const a = coords[index[edge.source]];
      const pred = { x: fit.x(a[0] + meanDelta[0] * 0.85), y: fit.y(a[1] + meanDelta[1] * 0.85) };
      curvedArrow(ctx, A.x, A.y, pred.x, pred.y, '#38bdf8', 1.0, selected ? 0.85 : 0.45, [5, 4]);
      ctx.save();
      ctx.globalAlpha = selected ? 0.7 : 0.35;
      ctx.strokeStyle = '#fb7185';
      ctx.setLineDash([2, 3]);
      ctx.beginPath(); ctx.moveTo(pred.x, pred.y); ctx.lineTo(B.x, B.y); ctx.stroke();
      ctx.restore();
    });
    const cx = points.reduce((s, p) => s + pos[p.id].x, 0) / points.length;
    const cy = points.reduce((s, p) => s + pos[p.id].y, 0) / points.length;
    const mean2 = [meanDelta[0], meanDelta[1]];
    const meanNorm = Math.hypot(mean2[0], mean2[1]) || 1;
    const scale = 170;
    const endX = cx + mean2[0] / meanNorm * scale;
    const endY = cy - mean2[1] / meanNorm * scale;
    ctx.save();
    ctx.strokeStyle = '#fbbf24';
    ctx.lineWidth = 3;
    ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(endX, endY); ctx.stroke();
    arrowHead(ctx, endX, endY, Math.atan2(endY - cy, endX - cx), 11, '#fbbf24');
    ctx.restore();
    label(ctx, 'mean is-a direction d', endX + 8, endY - 8, '#fbbf24', 10, 'left');
    const hits = [];
    points.forEach(point => {
      dot(ctx, pos[point.id].x, pos[point.id].y, point.id === state.focusNode ? 5.4 : 3.6, depthColor(point.depth, 4), 1);
      if (point.id === state.focusNode) {
        ctx.save();
        ctx.strokeStyle = '#fbbf24';
        ctx.lineWidth = 1.5;
        ctx.beginPath(); ctx.arc(pos[point.id].x, pos[point.id].y, 9, 0, Math.PI * 2); ctx.stroke();
        ctx.restore();
      }
      label(ctx, point.id, pos[point.id].x + 6, pos[point.id].y - 6, '#cbd5e1', 9, 'left');
      hits.push({
        x: pos[point.id].x, y: pos[point.id].y,
        html: '<b>' + esc(point.id) + '</b><br>parent: ' + esc((nodes.find(n => n.id === point.id) || {}).parent || '—') +
          '<br>depth: ' + point.depth
      });
    });
    attachHits(canvas, hits);
    const summary = id('atlas-quiver-summary');
    if (summary) {
      const meanAlignment = alignments.length ? alignments.reduce((s, item) => s + item.alignment, 0) / alignments.length : 0;
      const strong = alignments.filter(item => item.alignment > 0.7).length;
      const worst = alignments.slice(-3).reverse();
      const best = alignments.slice(0, 3);
      summary.innerHTML = '<b>mean alignment ' + fmt(meanAlignment, 3) + '</b> · ' +
        strong + '/' + alignments.length + ' edges align &gt; 0.7 · ' +
        '<span class="muted">best:</span> ' + best.map(item => esc(item.edge.source) + '→' + esc(item.edge.target) + ' (' + fmt(item.alignment, 2) + ')').join(', ') +
        ' · <span class="muted">worst:</span> ' + worst.map(item => esc(item.edge.source) + '→' + esc(item.edge.target) + ' (' + fmt(item.alignment, 2) + ')').join(', ');
    }
  }

  function drawLayerFan() {
    const canvas = id('atlas-layerfan-canvas');
    if (!canvas || !state.data || !(state.data.nodes || []).length) return;
    const data = state.data;
    const nodes = data.nodes;
    const layers = data.meta.layers || [];
    const nodeIndex = nodes.findIndex(node => node.id === state.focusNode);
    const selectedIndex = nodeIndex >= 0 ? nodeIndex : 0;
    const selected = nodes[selectedIndex];
    if (!selected) return;
    const parentIndex = selected.parent ? nodes.findIndex(node => node.id === selected.parent) : -1;
    const { ctx, w, h } = prep(canvas, 470);
    const anchor = { x: 64, y: h / 2 };
    const panelStart = 140;
    const panelGap = 14;
    const panelW = (w - panelStart - 20 - panelGap * (layers.length - 1)) / Math.max(1, layers.length);
    const maxDepth = Math.max.apply(null, nodes.map(n => n.depth || 0).concat([0]));
    const edgeIndex = (data.edges || []).map(edge => ({ a: nodes.findIndex(n => n.id === edge.source), b: nodes.findIndex(n => n.id === edge.target) })).filter(edge => edge.a >= 0 && edge.b >= 0);
    ctx.save();
    ctx.strokeStyle = 'rgba(148,163,184,.25)';
    ctx.beginPath(); ctx.moveTo(anchor.x, anchor.y); ctx.lineTo(panelStart - 18, anchor.y); ctx.stroke();
    ctx.restore();
    dot(ctx, anchor.x, anchor.y, 7, depthColor(selected.depth || 0, maxDepth), 1);
    label(ctx, selected.id, anchor.x, anchor.y + 18, '#f8fafc', 11, 'center');
    label(ctx, 'ontology', anchor.x, anchor.y - 18, '#94a3b8', 9, 'center');
    const hits = [];
    layers.forEach((layerName, layer) => {
      const coords = (data.concept_pca || [])[layer] || [];
      if (!coords.length) return;
      const x0 = panelStart + layer * (panelW + panelGap);
      const x1 = x0 + panelW;
      const y0 = 34, y1 = h - 28;
      const points = coords.map((c, i) => ({ x: c[0], y: c[1], id: nodes[i].id }));
      const fit = fitToBox(points, x0, y0, x1, y1, 18);
      ctx.save();
      ctx.strokeStyle = 'rgba(148,163,184,.22)';
      ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
      ctx.restore();
      edgeIndex.forEach(edge => {
        ctx.save();
        ctx.globalAlpha = 0.18;
        ctx.strokeStyle = 'rgba(148,163,184,.6)';
        ctx.lineWidth = 0.8;
        ctx.beginPath();
        ctx.moveTo(fit.x(points[edge.a].x), fit.y(points[edge.a].y));
        ctx.lineTo(fit.x(points[edge.b].x), fit.y(points[edge.b].y));
        ctx.stroke();
        ctx.restore();
      });
      points.forEach((point, i) => {
        const px = fit.x(point.x), py = fit.y(point.y);
        dot(ctx, px, py, i === selectedIndex ? 5.2 : 1.8, i === selectedIndex ? '#fbbf24' : 'rgba(148,163,184,.55)', i === selectedIndex ? 1 : 0.55);
      });
      const target = coords[selectedIndex];
      const tx = fit.x(target[0]), ty = fit.y(target[1]);
      curvedArrow(ctx, anchor.x, anchor.y, tx, ty, layerColor(layer, layers.length), 1.8, 0.85, null);
      if (parentIndex >= 0) {
        const parentPoint = coords[parentIndex];
        const px = fit.x(parentPoint[0]), py = fit.y(parentPoint[1]);
        curvedArrow(ctx, tx, ty, px, py, '#38bdf8', 1.2, 0.65, [4, 3]);
        dot(ctx, px, py, 3.4, '#38bdf8', 0.9);
        label(ctx, selected.parent, px + 5, py - 5, '#7dd3fc', 8, 'left');
      }
      label(ctx, layerName, (x0 + x1) / 2, 16, '#93c5fd', 9, 'center');
      label(ctx, selected.id, tx + 7, ty - 7, '#f8fafc', 9, 'left');
      const nearest = ((data.world_model && data.world_model.nn_edges && data.world_model.nn_edges[layer]) || [])
        .filter(edge => edge.source === selected.id)
        .sort((a, b) => b.cosine - a.cosine)[0];
      hits.push({
        x: tx, y: ty,
        html: '<b>' + esc(selected.id) + '</b> · ' + esc(layerName) +
          '<br>parent: ' + esc(selected.parent || '—') +
          (nearest ? '<br>nearest internal: <b>' + esc(nearest.target) + '</b> (cos ' + fmt(nearest.cosine, 2) + ')' : '')
      });
    });
    attachHits(canvas, hits);
    drawFanMargin();
  }

  function drawFanMargin() {
    const canvas = id('atlas-fan-margin-canvas');
    if (!canvas || !state.data) return;
    const data = state.data;
    const nodes = data.nodes || [];
    const selected = nodes.find(node => node.id === state.focusNode);
    if (!selected) return;
    const parentIndex = selected.parent ? nodes.findIndex(node => node.id === selected.parent) : -1;
    const selectedIndex = nodes.findIndex(node => node.id === selected.id);
    if (selectedIndex < 0) return;
    const layers = data.meta.layers || [];
    const parentSeries = [];
    const meanSeries = [];
    layers.forEach((_, layer) => {
      const vectors = (data.concept_vectors || [])[layer] || [];
      if (!vectors.length) return;
      if (parentIndex >= 0) parentSeries.push([layer, cosineVectors(vectors[selectedIndex], vectors[parentIndex])]);
      const others = vectors.filter((_, i) => i !== selectedIndex && i !== parentIndex);
      if (others.length) {
        const mean = others.reduce((sum, vector) => sum + cosineVectors(vectors[selectedIndex], vector), 0) / others.length;
        meanSeries.push([layer, mean]);
      }
    });
    const series = [
      { color: '#38bdf8', width: 2.4, points: parentSeries },
      { color: '#64748b', width: 1.5, points: meanSeries, alpha: 0.8 }
    ];
    drawLineChart(canvas, series, {
      height: 200, xMin: 0, xMax: Math.max(1, layers.length - 1), yMin: -1, yMax: 1,
      xlabel: 'stream', ylabel: 'cosine'
    });
  }

  function drawAttribution() {
    const canvas = id('atlas-attribution-canvas');
    if (!canvas || !state.data) return;
    const data = state.data;
    const prompt = data.prompts[state.prompt] || data.prompts[0];
    if (!prompt) return;
    const T = prompt.labels.length;
    const tokenIndex = clamp(state.writeToken < 0 ? T - 1 : state.writeToken, 0, T - 1);
    const rollout = attentionRollout(prompt);
    if (!rollout.length) return;
    const { ctx, w, h } = prep(canvas, 430);
    const row = rollout[tokenIndex] || [];
    const maxWeight = Math.max.apply(null, row.concat([1e-9]));
    const node = { x: w / 2, y: h - 82 };
    const radius = Math.min(w * 0.37, h * 0.64);
    const chips = [];
    prompt.labels.forEach((token, i) => {
      const t = T === 1 ? 0.5 : i / (T - 1);
      const angle = Math.PI * (0.84 - 0.68 * t);
      chips.push({
        x: node.x + Math.cos(angle) * radius,
        y: node.y - Math.sin(angle) * radius,
        token, index: i, weight: row[i] || 0
      });
    });
    ctx.save();
    ctx.strokeStyle = 'rgba(56,189,248,.18)';
    ctx.setLineDash([3, 5]);
    ctx.beginPath();
    chips.forEach((chip, i) => { if (i === 0) ctx.moveTo(chip.x, chip.y); else ctx.lineTo(chip.x, chip.y); });
    ctx.stroke();
    ctx.restore();
    chips.forEach(chip => {
      const strength = chip.weight / maxWeight;
      const color = strength > 0.66 ? '#fbbf24' : strength > 0.33 ? '#38bdf8' : 'rgba(148,163,184,.65)';
      if (strength > 0.01) {
        curvedArrow(ctx, chip.x, chip.y, node.x, node.y, color, 0.7 + 4.6 * strength, 0.2 + 0.65 * strength, null);
      }
    });
    const gradient = ctx.createRadialGradient(node.x, node.y, 2, node.x, node.y, 42);
    gradient.addColorStop(0, 'rgba(56,189,248,.28)');
    gradient.addColorStop(0.6, 'rgba(11,18,32,.95)');
    gradient.addColorStop(1, 'rgba(2,6,23,.98)');
    ctx.save();
    ctx.fillStyle = gradient;
    ctx.strokeStyle = 'rgba(56,189,248,.65)';
    ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.arc(node.x, node.y, 40, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
    ctx.restore();
    label(ctx, 'state', node.x, node.y - 6, '#f8fafc', 10, 'center');
    label(ctx, shortToken(prompt.labels[tokenIndex]), node.x, node.y + 12, '#fbbf24', 11, 'center');
    label(ctx, 'token ' + tokenIndex + ' · ' + (data.meta.layers[state.layer] || ''), node.x, node.y + 52, '#94a3b8', 9, 'center');
    const hits = [];
    chips.forEach(chip => {
      const strength = chip.weight / maxWeight;
      const color = strength > 0.66 ? '#fbbf24' : strength > 0.33 ? '#38bdf8' : '#94a3b8';
      ctx.save();
      ctx.globalAlpha = 0.95;
      ctx.fillStyle = chip.index === tokenIndex ? 'rgba(251,191,36,.2)' : 'rgba(2,6,23,.82)';
      ctx.strokeStyle = chip.index === tokenIndex ? '#fbbf24' : 'rgba(148,163,184,.3)';
      ctx.lineWidth = chip.index === tokenIndex ? 1.4 : 1;
      ctx.font = '9.5px ui-monospace, monospace';
      const chipW = Math.max(34, ctx.measureText(shortToken(chip.token)).width + 18);
      ctx.beginPath();
      ctx.roundRect(chip.x - chipW / 2, chip.y - 12, chipW, 24, 8);
      ctx.fill(); ctx.stroke();
      ctx.restore();
      label(ctx, shortToken(chip.token), chip.x, chip.y, color, 9.5, 'center');
      if (strength > 0.25) label(ctx, (strength * 100).toFixed(0) + '%', chip.x, chip.y - 18, color, 8, 'center');
      hits.push({
        x: chip.x, y: chip.y,
        html: '<b>' + esc(shortToken(chip.token)) + '</b> · position ' + chip.index +
          '<br>rollout weight ' + (strength * 100).toFixed(1) + '%'
      });
    });
    attachHits(canvas, hits);
    const summary = id('atlas-attr-summary');
    if (summary) {
      const ranked = chips.map(chip => ({ ...chip, strength: chip.weight / maxWeight }))
        .sort((a, b) => b.strength - a.strength).slice(0, 5);
      summary.innerHTML = '<b>Top contributors to the state of “' + esc(shortToken(prompt.labels[tokenIndex])) + '”:</b> ' +
        ranked.map(chip => '<span class="atlas-badge">' + esc(shortToken(chip.token)) + '</span> ' + (chip.strength * 100).toFixed(0) + '%').join(' &nbsp; ');
    }
  }

  function renderTrajectories() {
    const el = id('atlas-pane-trajectories');
    if (!el) return;
    if (!state.data) { el.innerHTML = '<div class="atlas-empty">Analyze a snapshot first.</div>'; return; }
    const data = state.data;
    const prompts = data.prompts || [];
    if (!prompts.length) { el.innerHTML = '<div class="atlas-empty">No analysis prompts available.</div>'; return; }
    const promptOptions = prompts.map((p, i) => '<option value="' + i + '"' + (i === state.prompt ? ' selected' : '') + '>' + h(p.text) + '</option>').join('');
    const maxLayer = data.meta.layers.length - 1;
    const dims = data.meta.n_embd;
    function dimOptions(selected) {
      return Array.from({ length: dims }, (_, i) => '<option value="' + i + '"' + (i === selected ? ' selected' : '') + '>' + i + '</option>').join('');
    }
    el.innerHTML =
      '<div class="atlas-card wide"><h3>Residual trajectories</h3>' +
        '<div class="atlas-caption">Each line is one token. It starts at the embedding stream and is rewritten by every block. The selected stream is ringed. This is the same sentence you saw in the graph, now travelling through the model; the residual stream is a shared linear channel (Elhage et al., 2021).</div>' +
        '<div class="atlas-controls"><label>sentence <select id="atlas-prompt">' + promptOptions + '</select></label>' +
        '<label>stream <input id="atlas-tlayer" type="range" min="0" max="' + maxLayer + '" value="' + state.trajLayer + '"></label>' +
        '<span class="val" id="atlas-tlayer-val">' + h(data.meta.layers[state.trajLayer]) + '</span>' +
        '<label>view <select id="atlas-tview"><option value="2d"' + (state.trajView === '2d' ? ' selected' : '') + '>2D PCA</option><option value="3d"' + (state.trajView === '3d' ? ' selected' : '') + '>3D PCA</option></select></label>' +
        '<label>color <select id="atlas-tcolor"><option value="layer"' + (state.trajColor === 'layer' ? ' selected' : '') + '>by stream</option><option value="token"' + (state.trajColor === 'token' ? ' selected' : '') + '>by token</option></select></label></div>' +
        '<canvas id="atlas-traj-canvas" class="atlas-canvas" style="height:500px"></canvas>' +
        '<div class="atlas-equation">' + math('H_0=\\mathrm{Embed}(x)+\\mathrm{Pos},\\qquad H_{l+1}=H_l+\\mathrm{Attn}_l(H_l)+\\mathrm{MLP}_l(H_l)', true) + '</div>' +
      '</div>' +
      '<div class="atlas-grid two">' +
        '<div class="atlas-card"><h3>Raw residual stream</h3>' +
          '<div class="atlas-caption">The selected stream as a matrix: rows are tokens, columns are the real coordinates. No PCA, no projection. Hover any cell for its value.</div>' +
          '<canvas id="atlas-res-canvas" class="atlas-canvas heat" style="height:330px"></canvas>' +
          '<div class="atlas-equation">' + math('H_l\\in\\mathbb{R}^{T\\times C}', true) + '</div>' +
        '</div>' +
        '<div class="atlas-card"><h3>Real dimension slice</h3>' +
          '<div class="atlas-caption">Two or three actual coordinates of the residual stream. PCA shows the biggest variance; this shows the axes themselves.</div>' +
          '<div class="atlas-controls"><label>x <select id="atlas-dimx">' + dimOptions(state.dimX) + '</select></label>' +
          '<label>y <select id="atlas-dimy">' + dimOptions(state.dimY) + '</select></label>' +
          '<label>z <select id="atlas-dimz">' + dimOptions(state.dimZ) + '</select></label>' +
          '<label>view <select id="atlas-dimview"><option value="2d"' + (state.dimView === '2d' ? ' selected' : '') + '>2D</option><option value="3d"' + (state.dimView === '3d' ? ' selected' : '') + '>3D</option></select></label></div>' +
          '<canvas id="atlas-dim-canvas" class="atlas-canvas" style="height:330px"></canvas>' +
          '<div class="atlas-equation">' + math('\\pi_{ijk}(H_l)=(H_l[\\cdot,i],H_l[\\cdot,j],H_l[\\cdot,k])', true) + '</div>' +
        '</div>' +
      '</div>';
    const promptSel = id('atlas-prompt');
    const layerRange = id('atlas-tlayer');
    const layerVal = id('atlas-tlayer-val');
    const viewSel = id('atlas-tview');
    const colorSel = id('atlas-tcolor');
    function drawAll() {
      const prompt = prompts[state.prompt];
      state.trajLayer = Math.min(state.trajLayer, prompt.pca.length - 1);
      drawTrajectory(prompt);
      drawResidual(prompt);
      drawDims(prompt);
      if (layerVal) layerVal.textContent = data.meta.layers[state.trajLayer];
    }
    if (promptSel) promptSel.addEventListener('change', () => { state.prompt = Number(promptSel.value); drawAll(); });
    if (layerRange) layerRange.addEventListener('input', () => { state.trajLayer = Number(layerRange.value); drawAll(); });
    if (viewSel) viewSel.addEventListener('change', () => { state.trajView = viewSel.value; drawAll(); });
    if (colorSel) colorSel.addEventListener('change', () => { state.trajColor = colorSel.value; drawAll(); });
    ['x', 'y', 'z'].forEach((axis, i) => {
      const sel = id('atlas-dim' + axis);
      if (!sel) return;
      sel.addEventListener('change', () => {
        if (i === 0) state.dimX = Number(sel.value);
        if (i === 1) state.dimY = Number(sel.value);
        if (i === 2) state.dimZ = Number(sel.value);
        drawDims(prompts[state.prompt]);
      });
    });
    const dimView = id('atlas-dimview');
    if (dimView) dimView.addEventListener('change', () => { state.dimView = dimView.value; drawDims(prompts[state.prompt]); });
    drawAll();
    renderMathIn(el);
  }

  function drawTrajectory(prompt) {
    const canvas = id('atlas-traj-canvas');
    if (!canvas) return;
    const layers = state.data.meta.layers;
    const points = [];
    const lines = [];
    const T = prompt.labels.length;
    for (let pos = 0; pos < T; pos++) {
      const path = [];
      for (let l = 0; l < layers.length; l++) {
        const c = prompt.pca[l][pos] || [0, 0, 0];
        path.push({ x: c[0], y: c[1], z: c[2] });
      }
      if (state.trajColor === 'layer') {
        for (let l = 0; l < layers.length - 1; l++) {
          lines.push({ points: [path[l], path[l + 1]], color: layerColor(l + 1, layers.length), width: 1.15, alpha: 0.42 });
        }
      } else {
        lines.push({ points: path, color: tokenColor(prompt.labels[pos]), width: 1.2, alpha: 0.48 });
      }
      for (let l = 0; l < layers.length; l++) {
        const selected = l === state.trajLayer;
        points.push({
          x: path[l].x, y: path[l].y, z: path[l].z,
          color: state.trajColor === 'layer' ? layerColor(l, layers.length) : tokenColor(prompt.labels[pos]),
          r: selected ? 4.6 : 2.4,
          alpha: selected ? 1 : 0.55,
          ring: selected,
          label: selected ? prompt.labels[pos] : null,
          html: '<b>' + h(shortToken(prompt.labels[pos])) + '</b><br>position ' + pos + ' · ' + h(layers[l])
        });
      }
    }
    const opts = { height: 500, labels: true, labelSize: 9.5 };
    if (state.trajView === '3d') draw3D(canvas, { points, lines }, opts);
    else draw2D(canvas, { points, lines }, opts);
  }

  function drawResidual(prompt) {
    const canvas = id('atlas-res-canvas');
    if (!canvas) return;
    const matrix = prompt.states[state.trajLayer] || [];
    drawHeatmap(canvas, matrix, {
      height: 330, kind: 'diverging',
      rowLabels: prompt.labels, colLabels: Array.from({ length: (matrix[0] || []).length }, (_, i) => String(i)),
      rowEvery: 1, colEvery: Math.max(1, Math.ceil((matrix[0] || []).length / 12)), hitLabel: true
    });
  }

  function drawDims(prompt) {
    const canvas = id('atlas-dim-canvas');
    if (!canvas) return;
    const matrix = prompt.states[state.trajLayer] || [];
    const points = matrix.map((row, pos) => ({
      x: row[state.dimX] || 0, y: row[state.dimY] || 0, z: row[state.dimZ] || 0,
      color: tokenColor(prompt.labels[pos]), r: 4.5, label: prompt.labels[pos],
      html: '<b>' + h(shortToken(prompt.labels[pos])) + '</b><br>(' + state.dimX + ',' + state.dimY + ',' + state.dimZ + ') = (' +
        fmt(row[state.dimX], 3) + ', ' + fmt(row[state.dimY], 3) + ', ' + fmt(row[state.dimZ], 3) + ')'
    }));
    if (state.dimView === '3d') draw3D(canvas, { points, lines: [] }, { height: 330, labels: true, labelSize: 9 });
    else draw2D(canvas, { points, lines: [] }, { height: 330, labels: true, labelSize: 9 });
  }

  function renderCircuits() {
    const el = id('atlas-pane-circuits');
    if (!el) return;
    if (!state.data) { el.innerHTML = '<div class="atlas-empty">Analyze a snapshot first.</div>'; return; }
    const data = state.data;
    const prompts = data.prompts || [];
    const prompt = prompts[state.prompt] || prompts[0];
    if (!prompt) { el.innerHTML = '<div class="atlas-empty">No prompts.</div>'; return; }
    const layers = data.meta.layers;
    const nHead = data.meta.n_head;
    const nBlock = data.meta.n_layer;
    const promptOptions = prompts.map((p, i) => '<option value="' + i + '"' + (i === state.prompt ? ' selected' : '') + '>' + h(p.text) + '</option>').join('');
    const layerOptions = layers.slice(1).map((name, i) => '<option value="' + i + '"' + (i === Math.min(state.block, nBlock - 1) ? ' selected' : '') + '>' + h(name) + '</option>').join('');
    const headOptions = Array.from({ length: nHead }, (_, i) => '<option value="' + i + '"' + (i === Math.min(state.head, nHead - 1) ? ' selected' : '') + '>head ' + i + '</option>').join('');
    el.innerHTML =
      '<div class="atlas-grid two">' +
        '<div class="atlas-card"><h3>Attention heads</h3>' +
          '<div class="atlas-caption">Rows are query positions, columns are key positions. Each head is a learned routing matrix. Use the head selector to compare circuits.</div>' +
          '<div class="atlas-controls"><label>sentence <select id="atlas-cprompt">' + promptOptions + '</select></label>' +
          '<label>block <select id="atlas-clayer">' + layerOptions + '</select></label>' +
          '<label>head <select id="atlas-chead">' + headOptions + '</select></label></div>' +
          '<canvas id="atlas-attn-canvas" class="atlas-canvas heat" style="height:330px"></canvas>' +
          '<h3 style="margin-top:14px">Last-query attention by head</h3><canvas id="atlas-attn-all-canvas" class="atlas-canvas heat" style="height:210px"></canvas>' +
          '<h3 style="margin-top:14px">Head role fingerprints</h3><canvas id="atlas-head-roles-canvas" class="atlas-canvas heat" style="height:300px"></canvas>' +
          '<div class="atlas-caption" style="margin-top:4px">Average previous-token attention, self-attention, normalized attention entropy and attention to the first content token. These four numbers give each head a readable role before you inspect its full matrix.</div>' +
          '<div class="atlas-equation">' + math('\\mathrm{Attn}_h=\\mathrm{softmax}\\left(\\frac{Q_hK_h^\\top}{\\sqrt{d_h}}\\right),\\quad \\mathrm{head}_h=\\mathrm{Attn}_hV_h', true) + '</div>' +
        '</div>' +
        '<div class="atlas-card"><h3>Feed-forward network</h3>' +
          '<div class="atlas-caption">Post-GELU hidden activations of the FFN. This is where the model can write factual associations into the residual stream. Bright cells are active features (Meng et al., 2022).</div>' +
          '<div class="atlas-controls"><label>block <select id="atlas-flayer">' + layerOptions + '</select></label></div>' +
          '<canvas id="atlas-ffn-canvas" class="atlas-canvas heat" style="height:300px"></canvas>' +
          '<div id="atlas-ffn-top" class="atlas-human" style="margin-top:8px"></div>' +
          '<h3 style="margin-top:14px">Token geometry in FFN space</h3><canvas id="atlas-ffn-pca" class="atlas-canvas" style="height:260px"></canvas>' +
          '<div class="atlas-equation">' + math('\\mathrm{FFN}(x)=W_2\\,\\mathrm{GELU}(W_1x+b_1)+b_2', true) + '</div>' +
        '</div>' +
      '</div>' +
      '<div class="atlas-grid two">' +
        '<div class="atlas-card"><h3>Layer similarity · linear CKA</h3>' +
          '<div class="atlas-caption">Centered kernel alignment between the token representations of every stream. High values mean the geometry is preserved; low values mean the block rewrites it (Kornblith et al., 2019).</div>' +
          '<canvas id="atlas-cka-canvas" class="atlas-canvas heat" style="height:330px"></canvas>' +
          '<div class="atlas-equation">' + math('\\mathrm{CKA}(X,Y)=\\frac{\\langle X_cX_c^\\top,\\,Y_cY_c^\\top\\rangle_F}{\\|X_cX_c^\\top\\|_F\\,\\|Y_cY_c^\\top\\|_F}', true) + '</div>' +
        '</div>' +
        '<div class="atlas-card"><h3>Logit lens</h3>' +
          '<div class="atlas-caption">Apply the final norm and the unembedding to every stream. The table reads the residual stream as a next-token distribution, layer by layer (logit lens, nostalgebraist 2020). <b>Cell colour encodes probability:</b> dark blue = low, gold = high; the text colour flips at the midpoint for contrast.</div>' +
          '<div id="atlas-lens" style="overflow:auto"></div>' +
          '<div class="atlas-equation">' + math('p_l(\\cdot\\mid x)=\\mathrm{softmax}\\left(W_U\\,\\mathrm{LN}_f(H_l)\\right)', true) + '</div>' +
        '</div>' +
      '</div>' +
      '<div class="atlas-card"><h3>Attention rollout</h3>' +
        '<div class="atlas-caption">Attention weights mix across layers. Attention rollout composes the head-averaged attention matrices with the residual identity, so the final row estimates how much each input token still reaches the last position (Abnar &amp; Zuidema, 2020).</div>' +
        '<canvas id="atlas-rollout-canvas" class="atlas-canvas heat" style="height:300px"></canvas>' +
        '<div class="atlas-equation">' + math('\\tilde{A}_l=0.5A_l+0.5I,\\qquad R=\\prod_{l=1}^{L}\\tilde{A}_l', true) + '</div>' +
      '</div>';
    const promptSel = id('atlas-cprompt');
    const layerSel = id('atlas-clayer');
    const headSel = id('atlas-chead');
    const fLayer = id('atlas-flayer');
    function drawCircuits() {
      const p = prompts[state.prompt] || prompts[0];
      const layer = Math.min(state.block, nBlock - 1);
      const head = Math.min(state.head, nHead - 1);
      drawAttention(p, layer, head);
      drawAttentionAll(p, layer);
      drawHeadRoles(p);
      drawFFN(p, layer);
      drawCKA();
      drawLens(p);
      drawRollout(p);
    }
    if (promptSel) promptSel.addEventListener('change', () => { state.prompt = Number(promptSel.value); drawCircuits(); });
    if (layerSel) layerSel.addEventListener('change', () => { state.block = Number(layerSel.value); if (fLayer) fLayer.value = String(state.block); drawCircuits(); refocus('atlas-clayer'); });
    if (headSel) headSel.addEventListener('change', () => { state.head = Number(headSel.value); drawCircuits(); });
    if (fLayer) fLayer.addEventListener('change', () => { state.block = Number(fLayer.value); if (layerSel) layerSel.value = String(state.block); drawCircuits(); refocus('atlas-flayer'); });
    drawCircuits();
    renderMathIn(el);
  }

  function drawAttention(prompt, layer, head) {
    const canvas = id('atlas-attn-canvas');
    if (!canvas) return;
    const matrix = (prompt.attention[layer] || [])[head] || [];
    drawHeatmap(canvas, matrix, {
      height: 330, kind: 'sequential', from: '#0b1220', to: '#38bdf8',
      rowLabels: prompt.labels, colLabels: prompt.labels, rowEvery: 1,
      colEvery: Math.max(1, Math.ceil((prompt.labels.length) / 10)), hitLabel: true
    });
  }

  function drawAttentionAll(prompt, layer) {
    const canvas = id('atlas-attn-all-canvas');
    if (!canvas) return;
    const heads = prompt.attention[layer] || [];
    if (!heads.length) return;
    const last = heads.map(head => head[head.length - 1] || []);
    const rows = last.map((_, i) => 'h' + i);
    drawHeatmap(canvas, last, {
      height: 210, kind: 'sequential', from: '#0b1220', to: '#a78bfa',
      rowLabels: rows, colLabels: prompt.labels, rowEvery: 1,
      colEvery: Math.max(1, Math.ceil((prompt.labels.length) / 10)), hitLabel: true
    });
  }

  function drawHeadRoles(prompt) {
    const canvas = id('atlas-head-roles-canvas');
    if (!canvas || !prompt.attention) return;
    const T = prompt.labels.length;
    const words = prompt.labels.map((label, i) => ({ label, i })).filter(item =>
      /^[a-z]+$/.test(item.label) && !['a', 'an', 'the', 'every', 'if', 'not', 'is', 'can', 'has', 'so', 'then'].includes(item.label)
    );
    const subjectIndex = words.length ? words[0].i : Math.min(2, T - 1);
    const matrix = [];
    const rows = [];
    prompt.attention.forEach((heads, layer) => {
      heads.forEach((att, head) => {
        let prev = 0, self = 0, entropy = 0;
        att.forEach((row, i) => {
          const total = row.reduce((sum, value) => sum + (value || 0), 0) || 1;
          if (i > 0) prev += (row[i - 1] || 0) / total;
          self += (row[i] || 0) / total;
          let h = 0;
          row.forEach(value => { const p = (value || 0) / total; if (p > 1e-12) h -= p * Math.log(p); });
          entropy += h / Math.log(Math.max(2, T));
        });
        const lastRow = att[T - 1] || [];
        const subject = lastRow[subjectIndex] || 0;
        matrix.push([prev / T, self / T, entropy / T, subject]);
        rows.push('l' + (layer + 1) + 'h' + head);
      });
    });
    drawHeatmap(canvas, matrix, {
      height: 300, kind: 'sequential', from: '#0b1220', to: '#38bdf8',
      rowLabels: rows, colLabels: ['prev', 'self', 'entropy', 'subject'], rowEvery: 1, colEvery: 1, hitLabel: true
    });
  }

  function drawFFN(prompt, layer) {
    const canvas = id('atlas-ffn-canvas');
    if (!canvas) return;
    const matrix = prompt.mlp[layer] || [];
    if (!matrix.length) return;
    drawHeatmap(canvas, matrix, {
      height: 330, kind: 'sequential', from: '#0b1220', to: '#a78bfa',
      rowLabels: prompt.labels, colLabels: Array.from({ length: matrix[0].length }, (_, i) => String(i)),
      rowEvery: 1, colEvery: Math.max(1, Math.ceil(matrix[0].length / 14)), hitLabel: true
    });
    const top = id('atlas-ffn-top');
    if (!top) return;
    const last = matrix[matrix.length - 1] || [];
    const ranked = last.map((value, unit) => ({ unit, value })).sort((a, b) => Math.abs(b.value) - Math.abs(a.value)).slice(0, 8);
    top.innerHTML = '<b>top units at the last token</b><br>' + ranked.map(item => '<span class="atlas-badge">unit ' + item.unit + '</span> ' + fmt(item.value, 3)).join(' &nbsp; ');
    const scatter = id('atlas-ffn-pca');
    if (scatter) {
      const coords = pca2Rows(matrix);
      const points = coords.map((c, pos) => ({
        x: c[0], y: c[1], z: 0, color: tokenColor(prompt.labels[pos]), r: 4.4,
        label: prompt.labels[pos], html: '<b>' + h(shortToken(prompt.labels[pos])) + '</b><br>FFN ' + h(state.data.meta.layers[layer + 1])
      }));
      draw2D(scatter, { points, lines: [] }, { height: 260, labels: true, labelSize: 9 });
    }
  }

  function matrixMultiply(a, b) {
    const n = a.length, m = b[0].length, p = b.length;
    const out = Array.from({ length: n }, () => new Array(m).fill(0));
    for (let i = 0; i < n; i++) {
      for (let k = 0; k < p; k++) {
        const value = a[i][k];
        if (!value) continue;
        for (let j = 0; j < m; j++) out[i][j] += value * b[k][j];
      }
    }
    return out;
  }

  function attentionRollout(prompt) {
    const layers = prompt.attention || [];
    const T = (prompt.labels || []).length;
    if (!layers.length || !T) return [];
    let result = Array.from({ length: T }, (_, i) => Array.from({ length: T }, (_, j) => i === j ? 1 : 0));
    layers.forEach(heads => {
      if (!heads.length) return;
      const averaged = Array.from({ length: T }, () => new Array(T).fill(0));
      heads.forEach(head => {
        for (let i = 0; i < T; i++) {
          for (let j = 0; j < T; j++) averaged[i][j] += (head[i][j] || 0) / heads.length;
        }
      });
      for (let i = 0; i < T; i++) {
        for (let j = 0; j < T; j++) averaged[i][j] = 0.5 * averaged[i][j] + (i === j ? 0.5 : 0);
      }
      result = matrixMultiply(averaged, result);
    });
    return result.map(row => {
      const total = row.reduce((sum, value) => sum + value, 0) || 1;
      return row.map(value => value / total);
    });
  }

  function drawRollout(prompt) {
    const canvas = id('atlas-rollout-canvas');
    if (!canvas) return;
    const matrix = attentionRollout(prompt);
    drawHeatmap(canvas, matrix, {
      height: 300, kind: 'sequential', from: '#0b1220', to: '#38bdf8',
      rowLabels: prompt.labels, colLabels: prompt.labels, rowEvery: 1,
      colEvery: Math.max(1, Math.ceil((prompt.labels.length) / 10)), hitLabel: true
    });
  }

  function drawCKA() {
    const canvas = id('atlas-cka-canvas');
    if (!canvas || !state.data) return;
    const cka = state.data.cka || [];
    drawHeatmap(canvas, cka, {
      height: 330, kind: 'sequential', from: '#0b1220', to: '#34d399',
      rowLabels: state.data.meta.layers, colLabels: state.data.meta.layers,
      rowEvery: 1, colEvery: 1, hitLabel: true
    });
  }

  function lensStyle(probability, maxProbability) {
    const t = maxProbability > 0 ? Math.max(0, Math.min(1, Number(probability || 0) / maxProbability)) : 0;
    const hue = 205 - 165 * t;
    const saturation = 72 + 18 * t;
    const lightness = 17 + 54 * t;
    return {
      background: 'hsl(' + hue.toFixed(0) + ' ' + saturation.toFixed(0) + '% ' + lightness.toFixed(0) + '%)',
      color: t > 0.5 ? '#07111f' : '#e2e8f0'
    };
  }
  function lensLegend() {
    return '<div class="lens-legend"><span>cell colour = p(token)</span><i class="lens-swatch low"></i><span>low</span><i class="lens-swatch high"></i><span>high</span></div>';
  }
  function drawLens(prompt) {
    const el = id('atlas-lens');
    if (!el) return;
    const layers = state.data.meta.layers;
    const lens = prompt.logit_lens || [];
    if (!lens.length) { el.innerHTML = '<div class="atlas-empty">no lens data</div>'; return; }
    let maxP = 0;
    lens.forEach(row => (row || []).forEach(cells => {
      const cell = (cells || [])[0];
      if (cell) maxP = Math.max(maxP, Number(cell.p || 0));
    }));
    let html = '<table class="atlas-table lens-table"><thead><tr><th>token</th>' + layers.map(name => '<th>' + h(name) + '</th>').join('') + '</tr></thead><tbody>';
    prompt.labels.forEach((token, pos) => {
      html += '<tr><td><code>' + h(shortToken(token)) + '</code></td>';
      layers.forEach((_, li) => {
        const cell = (lens[li] && lens[li][pos] && lens[li][pos][0]) || null;
        if (!cell) { html += '<td class="muted">–</td>'; return; }
        const style = lensStyle(cell.p, maxP);
        html += '<td style="background:' + style.background + ';color:' + style.color + '" title="' + h(shortToken(cell.token)) + ' · p=' + fmt(cell.p, 4) + '">' + h(shortToken(cell.token)) + '<br><span>' + fmt(cell.p, 2) + '</span></td>';
      });
      html += '</tr>';
    });
    html += '</tbody></table>' + lensLegend();
    el.innerHTML = html;
  }

  function renderEvidence() {
    const el = id('atlas-pane-evidence');
    if (!el) return;
    if (!state.data) { el.innerHTML = '<div class="atlas-empty">Analyze a snapshot first.</div>'; return; }
    const data = state.data;
    const metrics = data.metrics || [];
    const steer = data.steering;
    let bestAcc = null, bestStruct = null, bestConc = null;
    metrics.forEach(m => {
      if (m.parent_accuracy != null && (!bestAcc || m.parent_accuracy > bestAcc.parent_accuracy)) bestAcc = m;
      if (m.structure_correlation != null && (!bestStruct || m.structure_correlation > bestStruct.structure_correlation)) bestStruct = m;
      if (m.relation_concentration != null && (!bestConc || m.relation_concentration > bestConc.relation_concentration)) bestConc = m;
    });
    const layerOptions = (data.meta.layers).map((name, i) => '<option value="' + i + '"' + (i === (state.steerLayer >= 0 ? state.steerLayer : data.meta.layers.length - 1) ? ' selected' : '') + '>' + h(name) + '</option>').join('');
    const probeBelow = bestAcc && bestAcc.parent_accuracy != null && bestAcc.parent_baseline != null && bestAcc.parent_accuracy < bestAcc.parent_baseline;
    const evidence =
      '<div class="atlas-note warn">Tiny-model caveat: these are measurements on the current CPU transformer, not a proof about large models. Always compare the probe with its majority baseline and the steering effect with its sampling noise.</div>' +
      '<div class="atlas-note">' +
        '<b>Where does “cat is an animal” live?</b> ' +
        'The parent probe peaks at <b>' + h(bestAcc ? bestAcc.layer : '–') + '</b> with ' +
        (bestAcc && bestAcc.parent_accuracy != null ? (bestAcc.parent_accuracy * 100).toFixed(0) + '%' : '–') +
        ' (baseline ' + (bestAcc && bestAcc.parent_baseline != null ? (bestAcc.parent_baseline * 100).toFixed(0) + '%' : '–') + ')' +
        (probeBelow ? ' — still below baseline, so this checkpoint has not yet formed a clean linear parent read-out' : '') + '. ' +
        'The strongest structural alignment is at <b>' + h(bestStruct ? bestStruct.layer : '–') + '</b> (ρ = ' + (bestStruct && bestStruct.structure_correlation != null ? bestStruct.structure_correlation.toFixed(3) : '–') + '). ' +
        (steer ? 'Adding the mean is-a direction to the last position moves p(<b>' + h(steer.target) + '</b>) by <b>' + fmt(steer.total_effect, 3) + '</b> at the final stream.' : '') +
      '</div>' +
      '<div class="atlas-caption">The probe is a leave-one-out nearest-centroid classifier on concept vectors. The steering curve is causal: we add α times the mean parent−child direction at the selected stream and run the rest of the network.</div>';
    el.innerHTML =
      '<div class="atlas-card wide"><h3>Where is the relation stored?</h3>' + evidence +
        '<div class="atlas-controls"><label>steering stream <select id="atlas-steer-layer">' + layerOptions + '</select></label></div>' +
        '<canvas id="atlas-steer-canvas" class="atlas-canvas" style="height:320px"></canvas>' +
        '<div class="atlas-legend"><span><i style="background:#38bdf8"></i>α · relation direction</span><span><i style="background:#fb7185"></i>selected stream</span></div>' +
        '<div class="atlas-equation">' + math('H_l \\leftarrow H_l + \\alpha\\,d_{\\mathrm{is\\text{-}a}},\\qquad d=\\frac{1}{|E|}\\sum_{(u\\to v)\\in E}\\frac{h_l(v)-h_l(u)}{\\|h_l(v)-h_l(u)\\|}', true) + '</div>' +
      '</div>' +
      '<div class="atlas-grid two">' +
        '<div class="atlas-card"><h3>Parent probe by stream</h3>' +
          '<div class="atlas-caption">Accuracy of reading the parent concept from the child concept vector, versus the majority-class baseline. This is a linear read-out, not a retraining of the transformer (linear probe; Alain & Bengio, 2016).</div>' +
          '<canvas id="atlas-probe-canvas" class="atlas-canvas" style="height:280px"></canvas>' +
          '<div class="atlas-equation">' + math('\\hat{y}=\\arg\\min_{c}\\|h_l(u)-\\mu_l(c)\\|_2', true) + '</div>' +
        '</div>' +
        '<div class="atlas-card"><h3>Linearity by stream</h3>' +
          '<div class="atlas-caption">Relation concentration and structural correlation across streams. A coherent world model should show a readable rise, not noise.</div>' +
          '<canvas id="atlas-linearity-canvas" class="atlas-canvas" style="height:280px"></canvas>' +
          '<div class="atlas-equation">' + math('R_l=\\left\\|\\frac{1}{|E|}\\sum_{(u\\to v)}\\frac{h_l(v)-h_l(u)}{\\|h_l(v)-h_l(u)\\|}\\right\\|_2', true) + '</div>' +
        '</div>' +
      '</div>' +
      '<div class="atlas-card wide"><h3>The chain cat → mammal → animal → thing</h3>' +
        '<div class="atlas-caption">Three next-token predictions, read out of every layer. If the model stores the taxonomy as a compositional chain, the target probability should rise as the residual stream is rewritten.</div>' +
        '<canvas id="atlas-chain-canvas" class="atlas-canvas" style="height:280px"></canvas>' +
        '<div id="atlas-chain-legend" class="atlas-legend"></div>' +
        '<div class="atlas-equation">' + math('p_l(\\mathrm{parent}\\mid \\mathrm{child\\ is\\ a})=\\mathrm{softmax}(W_U\\,\\mathrm{LN}_f(H_l))[\\mathrm{parent}]', true) + '</div>' +
      '</div>' +
      '<div class="atlas-card wide"><h3>Direct logit attribution</h3>' +
        '<div class="atlas-caption" id="atlas-dla-caption">Which component writes the target logit? The bar decomposition projects the embedding and every attention/MLP write onto the unembedding direction of the target minus a competitor. This is a first-order causal read-out of the relation.</div>' +
        '<canvas id="atlas-dla-canvas" class="atlas-canvas" style="height:300px"></canvas>' +
        '<div class="atlas-equation">' + math('\\mathrm{logit}(t)-\\mathrm{logit}(c)\\approx\\sum_j w_j\\cdot(E_t-E_c),\\quad w_j\\in\\{\\mathrm{embed},\\mathrm{attn}_l,\\mathrm{mlp}_l\\}', true) + '</div>' +
      '</div>' +
      '<div class="atlas-card wide"><h3>Tuned lens vs logit lens</h3>' +
        '<div class="atlas-caption">The logit lens applies the final unembedding directly; the tuned lens first fits a layer-specific affine translator to the final hidden state on the analysed sentences. Divergence shows where the direct read-out is brittle (Belrose et al., 2023). <b>Colour scale:</b> dark blue = low p(token), gold = high p(token).</div>' +
        '<div class="atlas-controls"><label>chain link <select id="atlas-tuned-link"></select></label></div>' +
        '<canvas id="atlas-tuned-canvas" class="atlas-canvas" style="height:280px"></canvas>' +
        '<div class="atlas-legend"><span><i style="background:#fbbf24"></i>logit lens</span><span><i style="background:#34d399"></i>tuned lens</span></div>' +
      '</div>';
    const steerSel = id('atlas-steer-layer');
    if (steerSel) steerSel.addEventListener('change', () => { state.steerLayer = Number(steerSel.value); drawSteering(); refocus('atlas-steer-layer'); });
    drawSteering();
    drawProbe();
    drawLinearity();
    drawChain();
    drawDla();
    drawTuned();
    renderMathIn(el);
  }

  function drawDla() {
    const canvas = id('atlas-dla-canvas');
    if (!canvas || !state.data || !state.data.dla) return;
    const dla = state.data.dla;
    const labels = ['embedding'];
    const values = [dla.embedding];
    const colors = ['#fbbf24'];
    (dla.components || []).forEach(item => {
      labels.push(item.layer + ' attn');
      values.push(item.attention);
      colors.push('#38bdf8');
      labels.push(item.layer + ' MLP');
      values.push(item.mlp);
      colors.push('#a78bfa');
    });
    drawSignedBars(canvas, labels, values, { height: 300, colors: colors });
    const caption = id('atlas-dla-caption');
    if (caption) {
      caption.innerHTML = 'Prompt <b>' + h(dla.prompt) + '</b>. Target <b>' + h(dla.target) +
        '</b>, competitor <b>' + h(dla.competitor) + '</b>. Measured logit difference <b>' +
        fmt(dla.actual_logit_difference, 3) + '</b>; first-order projection <b>' + fmt(dla.total, 3) +
        '</b>. Positive values push the target over the competitor.';
    }
  }

  function drawTuned() {
    const canvas = id('atlas-tuned-canvas');
    if (!canvas || !state.data || !state.data.tuned_lens) return;
    const tuned = state.data.tuned_lens;
    const chain = tuned.chain || [];
    const select = id('atlas-tuned-link');
    if (!chain.length) return;
    if (select && select.options.length !== chain.length) {
      select.innerHTML = chain.map((link, i) => '<option value="' + i + '">' + h(link.child) + ' → ' + h(link.parent) + '</option>').join('');
      select.value = '0';
      select.addEventListener('change', drawTuned);
    }
    const linkIndex = select ? Number(select.value) : 0;
    const link = chain[Math.min(linkIndex, chain.length - 1)];
    const series = [
      { color: '#fbbf24', width: 2.0, alpha: 0.9, points: (link.logit || []).map((value, i) => [i, value == null ? 0 : value]) },
      { color: '#34d399', width: 2.4, points: (link.tuned || []).map((value, i) => [i, value == null ? 0 : value]) }
    ];
    drawLineChart(canvas, series, { height: 280, xMin: 0, xMax: Math.max(1, (link.logit || []).length - 1), yMin: 0, yMax: 1, xlabel: 'stream index', ylabel: 'p(target)' });
  }

  function drawChain() {
    const canvas = id('atlas-chain-canvas');
    if (!canvas || !state.data) return;
    const chain = state.data.chain || [];
    const layers = state.data.meta.layers || [];
    const legend = id('atlas-chain-legend');
    if (!chain.length) {
      if (legend) legend.innerHTML = '<span class="muted">No chain available for this ontology.</span>';
      return;
    }
    const palette = ['#38bdf8', '#a78bfa', '#f472b6', '#fbbf24', '#34d399'];
    const series = chain.map((link, i) => ({
      color: palette[i % palette.length],
      width: 2.2,
      points: link.probs.map((value, l) => [l, value == null ? 0 : value])
    }));
    drawLineChart(canvas, series, {
      height: 280, xMin: 0, xMax: Math.max(1, layers.length - 1), yMin: 0, yMax: 1,
      xlabel: 'stream', ylabel: 'p(target)'
    });
    if (legend) {
      legend.innerHTML = chain.map((link, i) =>
        '<span><i style="background:' + palette[i % palette.length] + '"></i>' +
        h(link.child) + ' → ' + h(link.parent) + ' <span class="muted">(' + h(link.prompt) + ')</span></span>'
      ).join('');
    }
  }

  function drawSteering() {
    const canvas = id('atlas-steer-canvas');
    if (!canvas || !state.data || !state.data.steering) return;
    const steer = state.data.steering;
    const selected = state.steerLayer >= 0 ? state.steerLayer : state.data.meta.layers.length - 1;
    const series = steer.curves.map((curve, layer) => ({
      color: layer === selected ? '#fb7185' : '#38bdf8',
      width: layer === selected ? 2.8 : 1.1,
      alpha: layer === selected ? 1 : 0.34,
      points: curve.map((value, i) => [steer.alphas[i], value])
    }));
    drawLineChart(canvas, series, { height: 320, xMin: -2, xMax: 2, yMin: 0, yMax: null, xlabel: 'α · is-a direction', ylabel: 'p(target)' });
  }

  function drawProbe() {
    const canvas = id('atlas-probe-canvas');
    if (!canvas || !state.data) return;
    const metrics = state.data.metrics || [];
    drawGroupedBars(canvas, metrics.map(m => m.layer), [
      { color: '#38bdf8', values: metrics.map(m => m.parent_accuracy) },
      { color: '#64748b', values: metrics.map(m => m.parent_baseline) }
    ], { height: 280, max: 1 });
  }

  function drawLinearity() {
    const canvas = id('atlas-linearity-canvas');
    if (!canvas || !state.data) return;
    const metrics = state.data.metrics || [];
    const series = [
      { color: '#34d399', width: 2.1, points: metrics.map((m, i) => [i, m.relation_concentration == null ? 0 : m.relation_concentration]) },
      { color: '#a78bfa', width: 2.1, points: metrics.map((m, i) => [i, m.structure_correlation == null ? 0 : m.structure_correlation]) }
    ];
    drawLineChart(canvas, series, { height: 280, xMin: 0, xMax: Math.max(1, metrics.length - 1), yMin: 0, yMax: 1, xlabel: 'stream', ylabel: 'score' });
  }

  function renderRaw() {
    const el = id('atlas-pane-raw');
    if (!el) return;
    if (!state.data) { el.innerHTML = '<div class="atlas-empty">Analyze a snapshot first.</div>'; return; }
    const data = state.data;
    const serialized = JSON.stringify(data, null, 2);
    const summary = [
      ['snapshot step', data.meta.step],
      ['sentences', data.prompts.length],
      ['concepts', (data.nodes || []).length],
      ['streams', data.meta.layers.length],
      ['residual dim', data.meta.n_embd],
      ['FFN hidden dim', data.meta.mlp_hidden],
      ['heads per block', data.meta.n_head],
      ['JSON bytes', serialized.length]
    ].map(item => '<div class="atlas-metric"><div class="k">' + h(item[0]) + '</div><div class="v">' + h(item[1]) + '</div></div>').join('');
    el.innerHTML =
      '<div class="atlas-card"><h3>Complete data access</h3>' +
        '<div class="atlas-caption">Every plot above is drawn from this single JSON object: raw residual streams, concept vectors, attention tensors, FFN activations, logit-lens rows, probes, CKA and steering curves. Download it and recompute anything yourself.</div>' +
        '<div class="atlas-metrics">' + summary + '</div>' +
        '<div class="atlas-controls"><button id="atlas-download-2" class="primary small">Download JSON</button><button id="atlas-copy-json" class="ghost">Copy JSON</button></div>' +
        '<details open style="margin-top:10px"><summary class="atlas-human" style="cursor:pointer">preview first 6000 characters</summary><div class="atlas-code" id="atlas-raw-preview"></div></details>' +
        '<h3 style="margin-top:18px">Methods &amp; sources</h3>' +
        '<div class="atlas-human"><ul style="margin:0;padding-left:18px;line-height:1.8">' +
          (data.citations || []).map(item => '<li><a href="' + h(item.url) + '" target="_blank" rel="noopener" style="color:#7dd3fc">' + h(item.label) + '</a></li>').join('') +
        '</ul></div>' +
      '</div>';
    const preview = id('atlas-raw-preview');
    if (preview) preview.textContent = serialized.slice(0, 6000);
    const d2 = id('atlas-download-2');
    if (d2) d2.addEventListener('click', downloadJSON);
    const copy = id('atlas-copy-json');
    if (copy) copy.addEventListener('click', () => {
      if (navigator.clipboard) navigator.clipboard.writeText(serialized).then(() => { copy.textContent = 'Copied'; setTimeout(() => copy.textContent = 'Copy JSON', 1200); });
    });
    renderMathIn(el);
  }

  function renderTracePane() {
    const el = id('atlas-pane-live');
    if (!el) return;
    el.innerHTML =
      '<div class="atlas-card"><h3>Live residual stream monitor</h3>' +
        '<div class="atlas-caption">Type a prompt, run the model, and watch the last-position residual stream for every generated token. This is the same forward pass that produces the prediction — nothing is post-hoc.</div>' +
        '<div class="atlas-controls"><input id="atlas-trace-prompt" type="text" value="a cat is a" placeholder="prompt" autocomplete="off" style="min-width:240px">' +
        '<label>max words <input id="atlas-trace-max" type="number" min="1" max="40" value="8" style="width:64px"></label>' +
        '<label>temperature <input id="atlas-trace-temp" type="number" min="0" max="2" step="0.1" value="0.7" style="width:64px"></label>' +
        '<button id="atlas-trace-run" class="primary small"' + (STATIC_SNAPSHOT ? ' disabled' : '') + '>Run &amp; trace</button></div>' +
        '<div id="atlas-trace-out"><div class="atlas-empty">' + (STATIC_SNAPSHOT ? 'This is the static report. Open the live dashboard to trace new predictions.' : 'No prediction traced yet.') + '</div></div>' +
      '</div>';
    const run = id('atlas-trace-run');
    if (run && !STATIC_SNAPSHOT) run.addEventListener('click', runLiveTrace);
    const input = id('atlas-trace-prompt');
    if (input) input.addEventListener('keydown', event => { if (event.key === 'Enter') runLiveTrace(); });
  }

  async function runLiveTrace() {
    const promptEl = id('atlas-trace-prompt');
    const out = id('atlas-trace-out');
    const status = id('atlas-status');
    if (!promptEl || !out) return;
    const prompt = promptEl.value.trim();
    if (!prompt) { out.innerHTML = '<div class="atlas-empty">enter a prompt</div>'; return; }
    out.innerHTML = '<div class="atlas-loading"><span class="atlas-spinner"></span> running forward pass and capturing every layer …</div>';
    try {
      const query = new URLSearchParams({
        prompt: prompt,
        max_words: (id('atlas-trace-max') || {}).value || '8',
        temperature: (id('atlas-trace-temp') || {}).value || '0.7',
        trace: '1'
      });
      const res = await fetch('/predict?' + query.toString(), { cache: 'no-store' });
      const data = await res.json();
      if (data.error) throw new Error(data.error);
      const header = '<div class="atlas-note"><b>' + h(data.prompt) + '</b> → <b>' + h(data.continuation) + '</b> · ' +
        data.words + ' words · ' + (data.correct ? 'ontology check passed' : 'ontology check failed') + '</div>';
      out.innerHTML = header + '<div class="atlas-trace-host"></div>';
      renderTrace(data.trace, out.querySelector('.atlas-trace-host'), false);
      if (status) status.textContent = 'Traced prediction at ' + new Date().toLocaleTimeString();
    } catch (err) {
      out.innerHTML = '<div class="atlas-empty">trace failed: ' + h(String(err.message || err)) + '</div>';
    }
  }

  function renderTrace(trace, host, compact) {
    if (!host) return;
    if (!trace || !trace.steps || !trace.steps.length) {
      host.innerHTML = '<div class="atlas-empty">No generated tokens to trace (the model stopped immediately).</div>';
      return;
    }
    const layers = trace.layers || [];
    const steps = trace.steps;
    const height = compact ? 260 : 340;
    host.innerHTML =
      '<div class="atlas-trace-grid">' +
        '<div class="atlas-trace-card"><h4>residual paths across layers</h4>' +
          '<div class="atlas-controls"><label>view <select class="trace-view"><option value="2d">2D PCA</option><option value="3d">3D PCA</option></select></label></div>' +
          '<canvas class="atlas-canvas trace-traj" style="height:' + height + 'px"></canvas>' +
          (compact ? '' : '<div class="atlas-equation">' + math('H_l^{(t)}=\\mathrm{LN}_f(\\text{stream at generated token }t,\\text{ layer }l)', false) + '</div>') +
        '</div>' +
        '<div class="atlas-trace-card"><h4>logit lens · top token</h4><div class="trace-lens" style="overflow:auto"></div></div>' +
      '</div>' +
      '<div class="atlas-trace-grid">' +
        '<div class="atlas-trace-card"><h4>residual norm by layer</h4><canvas class="atlas-canvas heat trace-heat" style="height:' + (compact ? 210 : 260) + 'px"></canvas></div>' +
        '<div class="atlas-trace-card"><h4>attention of final token</h4><canvas class="atlas-canvas heat trace-attn" style="height:' + (compact ? 210 : 260) + 'px"></canvas></div>' +
      '</div>' +
      '<div class="atlas-trace-card" style="margin-top:14px"><h4>FFN top units · final token</h4><div class="trace-ffn atlas-human"></div></div>';
    const viewSel = host.querySelector('.trace-view');
    const canvas = host.querySelector('.trace-traj');
    let view = '2d';
    function drawPaths() {
      if (!canvas) return;
      const points = [];
      const lines = [];
      const count = steps.length;
      steps.forEach((step, s) => {
        const pca = trace.pca[s] || [];
        const color = ramp(count <= 1 ? 0 : s / (count - 1), ['#38bdf8', '#a78bfa', '#f472b6', '#fbbf24']);
        const path = pca.map(c => ({ x: c[0], y: c[1], z: c[2] }));
        lines.push({ points: path, color: color, width: 1.5, alpha: 0.55 });
        path.forEach((p, l) => {
          points.push({
            x: p.x, y: p.y, z: p.z, color: color, r: l === path.length - 1 ? 4.4 : 2.6,
            alpha: 0.85, label: l === path.length - 1 ? step.token : null,
            html: '<b>' + h(shortToken(step.token)) + '</b><br>' + h(layers[l] || ('layer ' + l)) + '<br>step ' + step.step
          });
        });
      });
      const opts = { height: height, labels: true, labelSize: 9 };
      if (view === '3d') draw3D(canvas, { points, lines }, opts);
      else draw2D(canvas, { points, lines }, opts);
    }
    if (viewSel) viewSel.addEventListener('change', () => { view = viewSel.value; drawPaths(); refocus(viewSel.id); });
    drawPaths();
    // logit lens
    const lensEl = host.querySelector('.trace-lens');
    if (lensEl) {
      let maxP = 0;
      steps.forEach(step => (step.logit_lens || []).forEach(cells => {
        const cell = (cells || [])[0];
        if (cell) maxP = Math.max(maxP, Number(cell.p || 0));
      }));
      let html = '<table class="atlas-table lens-table"><thead><tr><th>token</th>' + layers.map(l => '<th>' + h(l) + '</th>').join('') + '</tr></thead><tbody>';
      steps.forEach(step => {
        html += '<tr><td><code>' + h(shortToken(step.token)) + '</code></td>';
        layers.forEach((_, l) => {
          const cell = (step.logit_lens[l] || [])[0];
          if (!cell) { html += '<td>–</td>'; return; }
          const style = lensStyle(cell.p, maxP);
          html += '<td style="background:' + style.background + ';color:' + style.color + '" title="' + h(shortToken(cell.token)) + ' · p=' + fmt(cell.p, 4) + '">' + h(shortToken(cell.token)) + '<br><span>' + fmt(cell.p, 2) + '</span></td>';
        });
        html += '</tr>';
      });
      html += '</tbody></table>' + lensLegend();
      lensEl.innerHTML = html;
    }
    // residual norm
    const heat = host.querySelector('.trace-heat');
    if (heat) {
      const matrix = steps.map(step => (step.states || []).map(state => Math.sqrt((state || []).reduce((s, v) => s + v * v, 0))));
      drawHeatmap(heat, matrix, {
        height: compact ? 210 : 260, kind: 'sequential', from: '#0b1220', to: '#38bdf8',
        rowLabels: steps.map(step => step.token), colLabels: layers, rowEvery: 1, colEvery: 1, hitLabel: true
      });
    }
    // final attention
    const attn = host.querySelector('.trace-attn');
    if (attn) {
      const last = steps[steps.length - 1];
      const heads = last.attention || [];
      if (heads.length) {
        const rows = [];
        const labels = [];
        heads.forEach((layerHeads, l) => {
          (layerHeads || []).forEach((row, head) => {
            rows.push(row);
            labels.push('l' + (l + 1) + 'h' + head);
          });
        });
        drawHeatmap(attn, rows, {
          height: compact ? 210 : 260, kind: 'sequential', from: '#0b1220', to: '#a78bfa',
          rowLabels: labels, colLabels: last.context || [], rowEvery: 1,
          colEvery: Math.max(1, Math.ceil(((last.context || []).length) / 10)), hitLabel: true
        });
      }
    }
    // FFN top units
    const ffn = host.querySelector('.trace-ffn');
    if (ffn) {
      const last = steps[steps.length - 1];
      const top = last.mlp_top || [];
      ffn.innerHTML = top.map((units, layer) =>
        '<b>' + h(layers[layer + 1] || ('block ' + (layer + 1))) + '</b>: ' +
        units.map(item => '<span class="atlas-badge">u' + item.unit + '</span> ' + fmt(item.value, 2)).join(' ')
      ).join('<br>');
    }
    renderMathIn(host);
  }

  function renderPane(name) {
    if (name === 'geometry') renderGeometry();
    else if (name === 'objects') renderObjects();
    else if (name === 'world') renderWorldModel();
    else if (name === 'interventions') renderInterventions();
    else if (name === 'arrows') renderArrows();
    else if (name === 'trajectories') renderTrajectories();
    else if (name === 'circuits') renderCircuits();
    else if (name === 'evidence') renderEvidence();
    else if (name === 'raw') renderRaw();
    else if (name === 'live') renderTracePane();
  }
  function renderAll() {
    const kpis = id('atlas-kpis');
    if (kpis) kpis.innerHTML = kpiHTML();
    updateStreamBadge();
    renderPane(state.tab);
  }
  function activateTab(name) {
    state.tab = name;
    document.querySelectorAll('.atlas-subtab').forEach(btn => btn.classList.toggle('active', btn.dataset.atlasTab === name));
    document.querySelectorAll('.atlas-pane').forEach(pane => pane.classList.toggle('active', pane.id === 'atlas-pane-' + name));
    if (state.data || name === 'live') renderPane(name);
  }
  function setupMathMenu() {
    const menu = id('atlas-menu');
    const texEl = id('atlas-menu-tex');
    const copyBtn = id('atlas-menu-copy');
    let currentTex = '';
    function hide() { if (menu) menu.style.display = 'none'; }
    document.addEventListener('contextmenu', event => {
      const node = event.target.closest ? event.target.closest('.math') : null;
      if (!node) return;
      event.preventDefault();
      currentTex = node.getAttribute('data-tex') || '';
      if (texEl) texEl.textContent = currentTex;
      if (!menu) return;
      menu.style.display = 'block';
      const width = menu.offsetWidth || 260;
      const height = menu.offsetHeight || 140;
      menu.style.left = Math.max(8, Math.min(window.innerWidth - width - 8, event.clientX)) + 'px';
      menu.style.top = Math.max(8, Math.min(window.innerHeight - height - 8, event.clientY)) + 'px';
    });
    document.addEventListener('click', event => { if (menu && !menu.contains(event.target)) hide(); });
    document.addEventListener('keydown', event => { if (event.key === 'Escape') hide(); });
    window.addEventListener('scroll', hide, true);
    if (copyBtn) copyBtn.addEventListener('click', () => {
      if (navigator.clipboard) navigator.clipboard.writeText(currentTex);
      copyBtn.textContent = 'Copied';
      setTimeout(() => { copyBtn.textContent = 'Copy LaTeX'; }, 1000);
    });
  }
  function setup() {
    setupMathMenu();
    const loadBtn = id('atlas-load');
    if (loadBtn) loadBtn.addEventListener('click', () => load(true));
    const dl = id('atlas-download');
    if (dl) dl.addEventListener('click', downloadJSON);
    document.querySelectorAll('.atlas-subtab').forEach(btn => {
      btn.addEventListener('click', () => {
        const name = btn.dataset.atlasTab;
        activateTab(name);
        if (!state.data && name !== 'live') load(false);
      });
    });
    document.querySelectorAll('[data-tab="atlas"]').forEach(btn => {
      btn.addEventListener('click', () => {
        if (!state.data) load(false);
        else { renderAll(); renderMathIn(document); }
      });
    });
    window.addEventListener('load', () => {
      document.querySelectorAll('.math').forEach(renderOneMath);
    });
    window.addEventListener('resize', () => {
      if (!state.data) return;
      if (state.tab === 'geometry') { drawConcept(); drawStructure(); }
      if (state.tab === 'trajectories') { const p = state.data.prompts[state.prompt]; if (p) { drawTrajectory(p); drawResidual(p); drawDims(p); } }
      if (state.tab === 'circuits') { const p = state.data.prompts[state.prompt]; if (p) { drawAttention(p, Math.min(state.block, state.data.meta.n_layer - 1), Math.min(state.head, state.data.meta.n_head - 1)); drawAttentionAll(p, Math.min(state.block, state.data.meta.n_layer - 1)); drawHeadRoles(p); drawFFN(p, Math.min(state.block, state.data.meta.n_layer - 1)); drawCKA(); drawLens(p); drawRollout(p); } }
      if (state.tab === 'objects') { drawIdentity(); drawObjectMap(); drawObjectRows(); }
      if (state.tab === 'world') { drawNeighborGraph(); drawInternalGraph(); drawAdjacencyMatrices(); drawRelationMatrix(); drawPrecision(); drawMargins(); drawCausalLayer(); drawCausalHeads(); drawRank(); drawIntrinsic(); drawRsa(); drawProcrustes(); drawWrites(); }
      if (state.tab === 'interventions') { drawBehavior(); drawSurgery(); drawDendrogram(); drawDecodability(); }
      if (state.tab === 'arrows') { drawBipartite(); drawSankey(); drawQuiver(); drawLayerFan(); drawAttribution(); }
      if (state.tab === 'evidence') { drawSteering(); drawProbe(); drawLinearity(); drawChain(); drawDla(); drawTuned(); }
    });
    if (window.__ATLAS_DATA__) {
      state.data = window.__ATLAS_DATA__;
      const lastStream = state.data.meta.layers.length - 1;
      state.layer = lastStream;
      state.block = Math.max(0, state.data.meta.n_layer - 1);
      state.trajLayer = lastStream;
      state.steerLayer = lastStream;
      state.focusNode = (state.data.nodes || []).some(node => node.id === 'cat') ? 'cat' : ((state.data.nodes || [])[0] || {}).id || null;
      setStatus('Embedded snapshot step ' + state.data.meta.step + ' · ' + state.data.prompts.length + ' sentences · ' + state.data.nodes.length + ' concepts.');
      const dl2 = id('atlas-download');
      if (dl2) dl2.disabled = false;
      if (loadBtn) { loadBtn.disabled = true; loadBtn.textContent = 'Embedded snapshot'; }
      renderAll();
    } else {
      renderTracePane();
    }
  }
  setup();
  return {
    load: load,
    renderTrace: renderTrace,
    renderTracePane: renderTracePane,
    state: state,
    drawLineChart: drawLineChart,
    drawHeatmap: drawHeatmap,
    drawGroupedBars: drawGroupedBars,
    drawSignedBars: drawSignedBars,
    draw2D: draw2D,
    draw3D: draw3D,
    prep: prep
  };
})();
window.Atlas = Atlas;

"""


EXTRA_CSS = r"""
/* ------------------------------------------------------------------ */
/* Control + milestones                                                */
/* ------------------------------------------------------------------ */
.control-grid { display:grid; gap:10px; margin:14px 0; max-width:720px; }
.control-row { display:grid; grid-template-columns:110px minmax(0,1fr) 110px; align-items:center; gap:12px; }
.control-row label { font-family:var(--mono); font-size:9px; letter-spacing:.1em; text-transform:uppercase; color:var(--muted); }
.control-row input[type=range] { width:100%; }
.control-actions { display:flex; align-items:center; gap:8px; flex-wrap:wrap; margin:14px 0 6px; }
.milestone-list { display:flex; flex-wrap:wrap; gap:8px; margin-top:12px; }
.milestone-chip { cursor:pointer; border:1px solid var(--line); border-radius:11px; padding:9px 11px; background:rgba(2,6,23,.55); min-width:180px; max-width:280px; transition:.18s ease; }
.milestone-chip:hover { border-color:rgba(56,189,248,.38); background:rgba(56,189,248,.06); transform:translateY(-1px); }
.ms-name { font-size:11.5px; font-weight:700; color:#f8fafc; }
.ms-meta { margin-top:3px; font-family:var(--mono); font-size:8.5px; color:var(--dim); line-height:1.5; }
.milestone-narrative { margin:14px 0; padding:16px; border:1px solid var(--line); border-radius:14px; background:linear-gradient(180deg,rgba(15,23,42,.75),rgba(8,14,26,.6)); }
.narr-overview { padding:14px 16px; margin-bottom:14px; border:1px solid rgba(56,189,248,.22); border-radius:12px; background:rgba(14,165,233,.07); }
.narr-kicker { font-family:var(--mono); font-size:9px; letter-spacing:.14em; text-transform:uppercase; color:#7dd3fc; }
.narr-overview-title { margin-top:5px; font-size:15px; font-weight:750; color:#f8fafc; }
.narr-overview-sub { margin-top:4px; font-size:12px; line-height:1.55; color:#94a3b8; }
.narr-section-title { margin:18px 0 9px; font-family:var(--mono); font-size:9px; letter-spacing:.14em; text-transform:uppercase; color:#94a3b8; }
.narr-trigger-list, .narr-claim-list { display:grid; gap:9px; }
.narr-trigger, .narr-card { border:1px solid rgba(148,163,184,.16); border-radius:11px; padding:12px 13px; background:rgba(2,6,23,.42); }
.narr-trigger.trigger { border-color:rgba(74,222,128,.28); background:rgba(34,197,94,.055); }
.narr-trigger.driver { border-color:rgba(56,189,248,.25); background:rgba(14,165,233,.05); }
.narr-trigger.pattern { border-color:rgba(167,139,250,.26); background:rgba(139,92,246,.05); }
.narr-trigger.warning { border-color:rgba(251,113,133,.25); background:rgba(244,63,94,.045); }
.narr-trigger.caveat { border-color:rgba(148,163,184,.13); opacity:.88; }
.narr-head { display:flex; align-items:baseline; justify-content:space-between; gap:12px; flex-wrap:wrap; }
.narr-title { font-size:12.5px; font-weight:700; color:#e2e8f0; }
.narr-tag { font-family:var(--mono); font-size:8px; letter-spacing:.1em; text-transform:uppercase; padding:2px 6px; border-radius:999px; border:1px solid rgba(148,163,184,.25); color:#94a3b8; }
.narr-trigger.trigger .narr-tag { color:#86efac; border-color:rgba(74,222,128,.35); }
.narr-trigger.driver .narr-tag { color:#7dd3fc; border-color:rgba(56,189,248,.35); }
.narr-trigger.pattern .narr-tag { color:#c4b5fd; border-color:rgba(167,139,250,.35); }
.narr-trigger.warning .narr-tag { color:#fda4af; border-color:rgba(251,113,133,.35); }
.narr-values { display:inline-flex; align-items:center; gap:6px; margin-left:auto; font-family:var(--mono); font-size:10px; color:#cbd5e1; white-space:nowrap; }
.narr-values b { color:#f8fafc; font-weight:650; }
.narr-delta { font-family:var(--mono); font-size:9px; font-weight:700; padding:2px 6px; border-radius:6px; background:rgba(148,163,184,.13); color:#94a3b8; }
.narr-delta.good { color:#4ade80; background:rgba(34,197,94,.12); }
.narr-delta.bad { color:#fb7185; background:rgba(244,63,94,.12); }
.narr-delta.neutral { color:#93c5fd; background:rgba(59,130,246,.12); }
.narr-text { margin:7px 0 0; font-size:12.5px; line-height:1.65; color:#cbd5e1; }
.narr-evidence { margin-top:9px; font-size:9.5px; padding:3px 8px; }
.narr-empty { color:#94a3b8; font-size:12px; }
.milestone-drawer { position:fixed; right:18px; bottom:18px; z-index:9999; width:min(430px,calc(100vw - 36px)); max-height:62vh; overflow:auto; padding:16px; border:1px solid #334155; border-radius:16px; background:#0b1220; box-shadow:0 24px 70px rgba(0,0,0,.6); display:none; }
.milestone-drawer.open { display:block; }
.milestone-drawer .lbl { margin-bottom:8px; font-family:var(--mono); font-size:9px; letter-spacing:.14em; text-transform:uppercase; color:#94a3b8; }
.milestone-evidence-tools { display:flex; flex-wrap:wrap; gap:6px; margin:12px 0; }
.milestone-evidence-tools .ghost { font-size:10px; padding:5px 9px; }

"""

CONTROL_HTML = r"""
<div class="panel" style="margin-bottom:16px">
  <h2>training control</h2>
  <div id="control-status" class="atlas-human">loading control state …</div>
  <div class="control-grid">
    <div class="control-row">
      <label>max CPU</label>
      <input id="control-cpu" type="range" min="10" max="100" step="5" value="100">
      <span id="control-cpu-val" class="val">100%</span>
    </div>
    <div class="control-row">
      <label>max memory</label>
      <input id="control-mem" type="range" min="30" max="100" step="5" value="100">
      <span id="control-mem-val" class="val">100%</span>
    </div>
    <div class="control-row">
      <label>max GPU</label>
      <input id="control-gpu" type="range" min="0" max="100" step="5" value="100" disabled>
      <span id="control-gpu-val" class="val">unavailable</span>
    </div>
  </div>
  <div class="control-actions">
    <button id="control-pause" class="primary small">Pause training</button>
    <input id="control-milestone-name" type="text" placeholder="milestone name (optional)" style="min-width:220px">
    <button id="control-milestone" class="ghost">Save milestone now</button>
    <span id="control-message" class="muted"></span>
  </div>
  <div id="control-resources" class="atlas-human" style="margin-top:10px"></div>
</div>
<div class="panel">
  <h2>stored milestones</h2>
  <div id="control-milestones" class="atlas-human">no milestones yet</div>
</div>

"""

GIT_JS = r"""
let gitPullBusy = false;
function gitPullShow(title, message, output, spinning, ok) {
  const overlay = document.getElementById('git-pull-overlay');
  const titleEl = document.getElementById('git-pull-title');
  const messageEl = document.getElementById('git-pull-message');
  const outputEl = document.getElementById('git-pull-output');
  const spinner = document.getElementById('git-pull-spinner');
  const close = document.getElementById('git-pull-close');
  if (!overlay) return;
  overlay.hidden = false;
  if (titleEl) titleEl.textContent = title || 'Git pull';
  if (messageEl) {
    messageEl.textContent = message || '';
    messageEl.className = 'git-pull-message ' + (ok === true ? 'good' : ok === false ? 'bad' : '');
  }
  if (outputEl) outputEl.textContent = output || '';
  if (spinner) spinner.style.display = spinning ? 'inline-block' : 'none';
  if (close) close.style.display = spinning ? 'none' : 'inline-block';
  overlay.classList.toggle('busy', !!spinning);
}
function gitPullHide() {
  const overlay = document.getElementById('git-pull-overlay');
  if (overlay) overlay.hidden = true;
}
async function runGitPull() {
  if (gitPullBusy) return;
  const button = document.getElementById('git-pull-button');
  gitPullBusy = true;
  if (button) { button.disabled = true; button.textContent = 'Pulling …'; }
  gitPullShow('Git pull', 'Running git pull --ff-only in the repository …', '', true, null);
  try {
    const res = await fetch('/git_pull', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}' });
    const data = await res.json();
    if (!data.ok) {
      gitPullShow('Git pull failed', data.message || 'git pull failed', data.output || '', false, false);
      return;
    }
    if (!data.changed) {
      gitPullShow('Already up to date', data.message || 'Nothing new to pull.', data.output || '', false, true);
      return;
    }
    gitPullShow('Code updated', 'Waiting for the new server instance to be ready …', data.output || '', true, true);
    const targetVersion = data.version_after || '';
    const oldGuid = window.__WORLLM_SERVER_GUID__ || '';
    const started = Date.now();
    const waitForServer = async () => {
      try {
        const healthRes = await fetch('/health', { cache: 'no-store' });
        const health = await healthRes.json();
        const newGuid = health.server_guid || '';
        const newVersion = health.version || '';
        const versionOk = !targetVersion || newVersion === targetVersion;
        const guidOk = !oldGuid || (newGuid && newGuid !== oldGuid);
        if (health.ok && health.ready && health.server_verified !== false && versionOk && guidOk) {
          gitPullShow('Reloading', 'New instance is ready · loading the same view …', data.output || '', true, true);
          setTimeout(() => location.reload(), 700);
          return;
        }
      } catch (err) {}
      if (Date.now() - started > 60000) {
        gitPullShow('New server not ready', 'Timed out waiting for the new server instance. Check the shell output; the page was not reloaded.', data.output || '', false, false);
        return;
      }
      setTimeout(waitForServer, 700);
    };
    waitForServer();
  } catch (err) {
    gitPullShow('Git pull failed', 'Request failed: ' + String(err), '', false, false);
  } finally {
    gitPullBusy = false;
    if (button) { button.disabled = false; button.textContent = 'Git pull'; }
  }
}
const gitPullButton = document.getElementById('git-pull-button');
if (gitPullButton) gitPullButton.addEventListener('click', runGitPull);
const gitPullClose = document.getElementById('git-pull-close');
if (gitPullClose) gitPullClose.addEventListener('click', gitPullHide);
"""

CONTROL_JS = r"""
let controlState = null;
async function controlFetch() {
  try {
    const res = await fetch('/control', { cache: 'no-store' });
    const data = await res.json();
    controlState = data;
    renderControl(data);
  } catch (err) {
    const status = document.getElementById('control-status');
    if (status) status.textContent = 'control unavailable (static report or server stopped)';
  }
}
function renderControl(data) {
  const status = document.getElementById('control-status');
  const res = data.resources || {};
  if (status) {
    status.innerHTML = 'state <b>' + (data.paused ? 'PAUSED' : 'running') + '</b> · ' +
      (res.cores_active != null ? res.cores_active + '/' + res.cores_total + ' CPUs active' : '') +
      (res.memory_rss && res.memory_total ? ' · RSS ' + (res.memory_rss / 1024 / 1024 / 1024).toFixed(2) + ' GB / ' + (res.memory_total / 1024 / 1024 / 1024).toFixed(1) + ' GB' : '') +
      (res.gpu_available ? ' · GPU detected' : ' · no GPU');
  }
  const pause = document.getElementById('control-pause');
  if (pause) pause.textContent = data.paused ? 'Resume training' : 'Pause training';
  const topPause = document.getElementById('pause-button');
  if (topPause) topPause.textContent = data.paused ? 'Resume' : 'Pause';
  const cpu = document.getElementById('control-cpu');
  const mem = document.getElementById('control-mem');
  const gpu = document.getElementById('control-gpu');
  if (cpu && document.activeElement !== cpu) { cpu.value = data.cpu_percent || 100; }
  if (mem && document.activeElement !== mem) { mem.value = data.mem_percent || 100; }
  const cpuVal = document.getElementById('control-cpu-val');
  const memVal = document.getElementById('control-mem-val');
  const gpuVal = document.getElementById('control-gpu-val');
  if (cpuVal) cpuVal.textContent = (data.cpu_percent || 100) + '%';
  if (memVal) memVal.textContent = (data.mem_percent || 100) + '%';
  if (gpu && res.gpu_available) { gpu.disabled = false; gpuVal.textContent = 'available'; }
  else if (gpuVal) gpuVal.textContent = 'unavailable (CPU backend)';
  const resources = document.getElementById('control-resources');
  if (resources) {
    const urls = data.urls || {};
    const urlBits = [];
    if (urls.local) urlBits.push('<span class="atlas-badge">local</span> ' + escapeControl(urls.local));
    (urls.lan || []).forEach(url => urlBits.push('<span class="atlas-badge">LAN</span> ' + escapeControl(url)));
    if (urls.public) urlBits.push('<span class="atlas-badge other">public</span> ' + escapeControl(urls.public));
    resources.innerHTML = '<b>resources</b> · backend ' + escapeControl(res.backend || 'CPU') +
      ' · CPUs ' + (res.cores_active || '?') + '/' + (res.cores_total || '?') +
      (res.memory_rss ? ' · RSS ' + (res.memory_rss / 1024 / 1024 / 1024).toFixed(2) + ' GB' : '') +
      (res.gpu && res.gpu.length ? '<br>GPU: ' + res.gpu.map(g => escapeControl(g.name) + ' (' + g.memory_used_mb + '/' + g.memory_total_mb + ' MB, ' + g.utilization + '%)').join(' · ') : '') +
      (urlBits.length ? '<br><b>access</b> · ' + urlBits.join(' · ') : '');
  }
  const list = document.getElementById('control-milestones');
  if (list) {
    const items = data.milestones || [];
    if (!items.length) list.innerHTML = 'no milestones yet';
    else list.innerHTML = items.map(item =>
      '<div class="milestone-chip" data-name="' + escapeControl(item.name) + '">' +
      '<b>' + escapeControl(item.label || item.name) + '</b> · step ' + item.step +
      ' · ' + ((item.metrics && item.metrics.semantic_accuracy != null) ? (item.metrics.semantic_accuracy * 100).toFixed(0) + '% sem' : '') +
      ' · β1 ' + (item.max_betti1 || 0) +
      '</div>'
    ).join('');
  }
}
function escapeControl(value) {
  return String(value == null ? '' : value).replace(/[&<>"']/g, ch => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[ch]));
}
async function postControl(payload) {
  const res = await fetch('/control', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload)
  });
  const data = await res.json();
  if (data.error) {
    const status = document.getElementById('control-message');
    if (status) status.textContent = data.error;
  } else {
    controlState = data;
    renderControl(data);
    const status = document.getElementById('control-message');
    if (status) status.textContent = 'updated ' + new Date().toLocaleTimeString();
  }
  return data;
}
const controlPause = document.getElementById('control-pause');
if (controlPause) controlPause.addEventListener('click', () => {
  postControl({ action: controlState && controlState.paused ? 'resume' : 'pause' });
});
const controlCpu = document.getElementById('control-cpu');
if (controlCpu) controlCpu.addEventListener('change', () => postControl({ cpu_percent: Number(controlCpu.value) }));
const controlMem = document.getElementById('control-mem');
if (controlMem) controlMem.addEventListener('change', () => postControl({ mem_percent: Number(controlMem.value) }));
const controlGpu = document.getElementById('control-gpu');
if (controlGpu) controlGpu.addEventListener('change', () => postControl({ gpu_percent: Number(controlGpu.value) }));
const controlMilestone = document.getElementById('control-milestone');
if (controlMilestone) controlMilestone.addEventListener('click', () => {
  const nameEl = document.getElementById('control-milestone-name');
  postControl({ action: 'save_milestone', name: nameEl ? nameEl.value : null });
});
const topPauseButton = document.getElementById('pause-button');
if (topPauseButton) topPauseButton.addEventListener('click', () => {
  postControl({ action: controlState && controlState.paused ? 'resume' : 'pause' });
});
const topMilestoneButton = document.getElementById('save-milestone-button');
if (topMilestoneButton) topMilestoneButton.addEventListener('click', () => {
  postControl({ action: 'save_milestone', name: null });
});
controlFetch();
setInterval(controlFetch, 2000);

"""

BRAID_CSS = r"""
.braid-intro { max-width: 1080px; margin-bottom: 14px; font-size: 12.5px; line-height: 1.65; color: #cbd5e1; }
.braid-summary { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 8px; margin: 10px 0 14px; }
.braid-stat { padding: 10px 12px; border: 1px solid rgba(148,163,184,.16); border-radius: 10px; background: rgba(2,6,23,.4); }
.braid-stat span { display: block; font-family: var(--mono); font-size: 8px; letter-spacing: .1em; text-transform: uppercase; color: var(--muted); }
.braid-stat b { display: block; margin-top: 3px; font-size: 18px; color: #f8fafc; font-variant-numeric: tabular-nums; }
.braid-card { border: 1px solid rgba(148,163,184,.15); border-radius: 13px; background: linear-gradient(170deg, rgba(15,23,42,.8), rgba(8,14,26,.55)); padding: 13px; min-width: 0; }
.braid-desc { margin: 3px 0 7px; font-size: 10.5px; line-height: 1.45; color: var(--muted); }
.braid-explain { padding: 12px 14px; border: 1px solid rgba(56,189,248,.2); border-radius: 12px; background: rgba(14,165,233,.055); font-size: 12px; line-height: 1.65; color: #cbd5e1; }
.braid-explain b { color: #f8fafc; }
"""

GIT_CSS = r"""
.git-pull-overlay { position:fixed; inset:0; z-index:250; display:grid; place-items:center; padding:24px; background:rgba(2,6,23,.78); backdrop-filter:blur(8px); }
.git-pull-overlay[hidden] { display:none; }
.git-pull-box { width:min(620px,100%); padding:20px 22px; border:1px solid rgba(56,189,248,.3); border-radius:16px; background:linear-gradient(180deg,#0f172a,#0b1220); box-shadow:0 28px 80px rgba(0,0,0,.65); }
.git-pull-title-row { display:flex; align-items:center; gap:11px; }
.git-pull-title-row b { font-size:17px; color:#f8fafc; }
.git-spinner { width:17px; height:17px; border-radius:50%; border:2px solid rgba(148,163,184,.25); border-top-color:#38bdf8; animation:git-spin .75s linear infinite; }
@keyframes git-spin { to { transform:rotate(360deg); } }
.git-pull-message { margin-top:10px; font-size:13px; line-height:1.55; color:#cbd5e1; }
.git-pull-message.good { color:#86efac; }
.git-pull-message.bad { color:#fda4af; }
.git-pull-output { margin:12px 0 0; padding:10px 12px; max-height:220px; overflow:auto; border:1px solid rgba(148,163,184,.16); border-radius:10px; background:rgba(2,6,23,.65); color:#94a3b8; font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:10px; line-height:1.5; white-space:pre-wrap; }
.git-pull-output:empty { display:none; }
.git-pull-actions { display:flex; justify-content:flex-end; margin-top:14px; }
"""

BRAID_HTML = r"""
<div class="panel" style="margin-bottom:16px">
  <h2>braid analysis · tokens through layers as time</h2>
  <div class="braid-intro">
    Each token is a strand. Each layer is the next moment in time. The strand moves through the residual stream’s original high-dimensional space; we compute real distances and speeds there, then show a PCA view so you can see the braiding. When two projected strands cross between consecutive layers, that is a projected braid crossing. Crossings depend on the 2D/3D view; the high-dimensional distances in the tables do not.
  </div>
  <div class="atlas-controls">
    <label>sentence <select id="braid-prompt"></select></label>
    <button id="braid-run" class="primary small">Analyze braid</button>
    <span id="braid-status" class="muted">loading snapshot …</span>
  </div>
  <div id="braid-content"><div class="muted">loading token trajectories …</div></div>
</div>
"""

GRID_HTML = r"""
<div class="panel" style="margin-bottom:16px">
  <h2>grid pushforward topology</h2>
  <div class="grid-intro">
    Sample a three-dimensional grid inside the residual space, push every grid point through the selected attention + MLP blocks, and inspect the resulting point cloud with Rips Betti curves, barcodes and landscapes. This tests whether the model bends a regular high-dimensional grid into consistent topological structure. The other dimensions stay at the concept mean.
  </div>
  <div class="grid-controls">
    <div class="grid-field grid-field-wide">
      <div class="grid-label">layers to push through</div>
      <div id="grid-layers" class="grid-checks"><span class="muted">loading layers …</span></div>
    </div>
    <div class="grid-field">
      <label class="grid-label" for="grid-mode">grid mode</label>
      <select id="grid-mode"><option value="selected">selected 2–3 dims</option><option value="all">all dims (coordinate sweep + PCA)</option></select>
    </div>
    <div class="grid-field">
      <div class="grid-label">grid dimensions <span class="muted">(selected mode)</span></div>
      <div class="grid-dim-row">
        <select id="grid-dim-a"></select>
        <select id="grid-dim-b"></select>
        <select id="grid-dim-c"></select>
      </div>
    </div>
    <div class="grid-field">
      <label class="grid-label" for="grid-resolution">resolution <span id="grid-resolution-val">3</span></label>
      <input id="grid-resolution" type="range" min="3" max="6" value="3" step="1">
    </div>
    <div class="grid-field">
      <label class="grid-label" for="grid-span">span <span id="grid-span-val">1.0×</span></label>
      <input id="grid-span" type="range" min="0.3" max="2" value="1" step="0.1">
    </div>
    <div class="grid-field">
      <label class="grid-label" for="grid-milestone">compare milestone</label>
      <select id="grid-milestone"><option value="">live snapshot only</option></select>
    </div>
    <div class="grid-field">
      <div class="grid-label">movement</div>
      <label class="grid-check"><input id="grid-show-movement" type="checkbox" checked> input grid + arrows</label>
      <label class="grid-label" for="grid-movement-points" style="margin-top:6px">movement points</label>
      <select id="grid-movement-points"><option value="8">8</option><option value="16" selected>16</option><option value="32">32</option><option value="64">64</option><option value="0">all</option></select>
    </div>
    <div class="grid-field grid-run-field">
      <button id="grid-run" class="primary">Run grid topology</button>
      <span id="grid-status" class="muted">ready</span>
    </div>
  </div>
  <div id="grid-results" class="grid-results"><div class="muted">Choose layers and press Run.</div></div>
</div>
"""

RANDOM_HTML = r"""
<div class="panel" style="margin-bottom:16px">
  <h2>random ontology sequences</h2>
  <div class="grid-intro">
    Generate fresh, true sentences directly from the ontology graph, cut them before the final word, and test the model in two ways: <b>cloze</b> (are the top candidates valid completions?) and <b>full generation</b> (does the generated continuation stay true?). Every target is validated by the same ontology checker before it is used.
  </div>
  <div class="random-controls">
    <label>count <input id="random-count" type="number" min="1" max="100" step="1" value="20"></label>
    <label>seed <input id="random-seed" type="number" placeholder="random"></label>
    <label>max clauses <select id="random-clauses"><option value="1">1</option><option value="2" selected>2</option><option value="3">3</option><option value="4">4</option></select></label>
    <label>max generated words <input id="random-maxwords" type="number" min="1" max="24" step="1" value="4"></label>
    <button id="random-run" class="primary">Generate &amp; test</button>
    <button id="random-new-seed" class="ghost">New seed</button>
    <span id="random-status" class="muted">ready</span>
  </div>
  <div id="random-results"><div class="muted">Press Generate &amp; test to create random graph-true sequences.</div></div>
</div>
"""

MILESTONES_HTML = r"""
<div class="panel" style="margin-bottom:16px">
  <h2>big picture</h2>
  <div class="atlas-controls">
    <label>metric <select id="milestone-metric">
      <option value="val_loss">validation loss</option>
      <option value="semantic_accuracy">semantic accuracy</option>
      <option value="space_rate">word spacing</option>
      <option value="max_betti1">max β1</option>
      <option value="effective_rank">effective rank</option>
      <option value="correct_count">correct sentences</option>
    </select></label>
    <span id="milestone-count" class="muted">loading milestones …</span>
  </div>
  <canvas id="milestone-bigplot" class="atlas-canvas" style="height:300px"></canvas>
  <div id="milestone-list" class="milestone-list"></div>
</div>
<div class="panel">
  <h2>compare milestones</h2>
  <div class="atlas-controls">
    <label>earlier <select id="milestone-a"></select></label>
    <label>later <select id="milestone-b"></select></label>
    <button id="milestone-compare" class="primary small">Compare</button>
    <span id="milestone-compare-status" class="muted"></span>
  </div>
  <div id="milestone-narrative" class="milestone-narrative">
    <div class="muted">Save or wait for automatic milestones, then compare two snapshots.</div>
  </div>
  <div id="milestone-metrics"></div>
  <div class="atlas-card wide" style="margin-top:16px"><h3>Milestone concept geometry</h3>
    <div class="atlas-caption">Compare the concept clouds of A and B in one coordinate system. PCA modes use a <b>joint PCA</b> of both milestones, so the axes are shared; raw mode uses real selected dimensions. Gold segments connect the same concept across milestones, showing where it moved.</div>
    <div class="atlas-controls">
      <label>mode <select id="milestone-geo-mode"><option value="pca2d">joint PCA 2D</option><option value="pca3d">joint PCA 3D</option><option value="raw">raw dimensions 2D</option><option value="raw3d">raw dimensions 3D</option></select></label>
      <label>stream <select id="milestone-geo-layer"></select></label>
      <label>x <select id="milestone-geo-x"></select></label>
      <label>y <select id="milestone-geo-y"></select></label>
      <label>z <select id="milestone-geo-z"></select></label>
      <span id="milestone-geo-explained" class="muted"></span>
    </div>
    <canvas id="milestone-geometry" class="atlas-canvas" style="height:460px"></canvas>
    <div class="atlas-legend"><span><i style="background:#38bdf8"></i>A · earlier</span><span><i style="background:#a78bfa"></i>B · later</span><span><i style="background:#fbbf24"></i>same concept, A → B</span></div>
  </div>
  <div class="atlas-grid two" style="margin-top:16px">
    <div class="atlas-card"><h3>Topology · Betti curves by stream</h3>
      <div class="atlas-caption">Maximum β0/β1 per stream for the selected milestones. β1 counts loops in the Rips complex of the concept vectors.</div>
      <canvas id="milestone-topology" class="atlas-canvas" style="height:280px"></canvas>
      <div class="atlas-legend"><span><i style="background:#38bdf8"></i>A β1</span><span><i style="background:#a78bfa"></i>B β1</span><span><i style="background:#64748b"></i>β0 (dashed)</span></div>
    </div>
    <div class="atlas-card"><h3>Distribution comparison</h3>
      <div class="atlas-caption">Choose a weight tensor or an activation group and compare the stored histograms. The bands below the chart are the fraction of absolute values inside ±0.01, ±0.05, ±0.1, … .</div>
      <div class="atlas-controls"><label>tensor <select id="milestone-dist-key"></select></label></div>
      <canvas id="milestone-dist" class="atlas-canvas" style="height:280px"></canvas>
      <div id="milestone-bands" class="atlas-human"></div>
    </div>
  </div>
  <div class="atlas-card" style="margin-top:16px"><h3>Test a prompt on a milestone</h3>
    <div class="atlas-controls">
      <label>milestone <select id="milestone-test-which"><option value="b">later</option><option value="a">earlier</option></select></label>
      <input id="milestone-test-prompt" type="text" value="a cat is a" placeholder="prompt" style="min-width:260px">
      <button id="milestone-test-run" class="ghost">Predict</button>
    </div>
    <div id="milestone-test-out" class="atlas-human"></div>
  </div>
</div>
<div id="milestone-evidence" class="milestone-drawer">
  <div class="lbl">evidence</div>
  <div id="milestone-evidence-text" class="atlas-human"></div>
  <div id="milestone-evidence-tools" class="milestone-evidence-tools"></div>
  <button id="milestone-evidence-close" class="ghost">Close</button>
</div>

"""

BRAID_JS = r"""
const BRAID_COLORS = ['#38bdf8', '#a78bfa', '#34d399', '#fbbf24', '#fb7185', '#22d3ee', '#f472b6', '#f97316', '#84cc16', '#e879f9'];
let braidData = null;
let braidPrompt = 0;
function braidEsc(value) {
  return String(value == null ? '' : value).replace(/[&<>"']/g, ch => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
  }[ch]));
}
function braidColor(index) { return BRAID_COLORS[index % BRAID_COLORS.length]; }
function braidToken(label) {
  const text = String(label == null ? '' : label).trim();
  return text || '·';
}
function braidPca(vectors, k) {
  const n = vectors.length;
  if (!n) return { coords: [], explained: [] };
  const d = vectors[0].length;
  if (!d) return { coords: vectors.map(() => [0, 0, 0]), explained: [0, 0, 0] };
  const mean = new Array(d).fill(0);
  vectors.forEach(row => { for (let j = 0; j < d; j++) mean[j] += row[j] / n; });
  const centered = vectors.map(row => row.map((value, j) => value - mean[j]));
  const cov = Array.from({ length: d }, () => new Array(d).fill(0));
  centered.forEach(row => {
    for (let i = 0; i < d; i++) {
      const xi = row[i];
      if (!xi) continue;
      for (let j = i; j < d; j++) cov[i][j] += xi * row[j] / n;
    }
  });
  for (let i = 0; i < d; i++) for (let j = 0; j < i; j++) cov[i][j] = cov[j][i];
  const dot = (a, b) => { let value = 0; for (let j = 0; j < d; j++) value += a[j] * b[j]; return value; };
  const norm = a => Math.sqrt(dot(a, a)) || 1;
  const components = [];
  const totalVariance = cov.reduce((sum, row, i) => sum + row[i], 0) || 1;
  for (let c = 0; c < Math.min(k, d); c++) {
    let vector = Array.from({ length: d }, (_value, j) => Math.sin((j + 1) * (c + 2) * 1.7) + 0.2);
    vector = vector.map(value => value / norm(vector));
    for (let iter = 0; iter < 70; iter++) {
      const next = new Array(d).fill(0);
      for (let i = 0; i < d; i++) {
        let value = 0;
        for (let j = 0; j < d; j++) value += cov[i][j] * vector[j];
        next[i] = value;
      }
      components.forEach(previous => {
        const projection = dot(next, previous.vector);
        for (let j = 0; j < d; j++) next[j] -= projection * previous.vector[j];
      });
      const length = norm(next);
      if (!Number.isFinite(length) || length < 1e-12) break;
      vector = next.map(value => value / length);
    }
    const eigen = Math.max(0, dot(vector, cov.map((row, i) => row.reduce((sum, value, j) => sum + value * vector[j], 0))));
    components.push({ vector, eigen });
  }
  const coords = centered.map(row => components.map(component => dot(row, component.vector)));
  return {
    coords,
    explained: components.map(component => component.eigen / totalVariance)
  };
}
function braidFullDistance(a, b) {
  let sum = 0;
  for (let i = 0; i < a.length; i++) { const delta = a[i] - b[i]; sum += delta * delta; }
  return Math.sqrt(sum);
}
function analyzeBraid(prompt, data) {
  const labels = (prompt.labels || []).map(braidToken);
  const states = prompt.states || [];
  const layers = data.meta.layers || [];
  const L = Math.min(states.length, layers.length);
  const T = labels.length;
  if (L < 2 || T < 2) return null;
  const vectors = [];
  const flatIndex = (layer, token) => layer * T + token;
  for (let l = 0; l < L; l++) {
    for (let t = 0; t < T; t++) vectors.push(states[l][t] || []);
  }
  const pca = braidPca(vectors, 3);
  const coords = Array.from({ length: L }, (_, l) =>
    Array.from({ length: T }, (_, t) => pca.coords[flatIndex(l, t)] || [0, 0, 0])
  );
  const layerStats = [];
  let totalSpeed = 0, maxSpeed = 0, speedCount = 0;
  for (let l = 0; l < L; l++) {
    let meanNorm = 0, meanPair = 0, pairCount = 0;
    for (let t = 0; t < T; t++) meanNorm += braidFullDistance(states[l][t] || [], new Array((states[l][t] || []).length).fill(0)) / T;
    for (let i = 0; i < T; i++) for (let j = i + 1; j < T; j++) {
      meanPair += braidFullDistance(states[l][i] || [], states[l][j] || []);
      pairCount += 1;
    }
    let meanMove = 0, layerMax = 0;
    if (l < L - 1) {
      for (let t = 0; t < T; t++) {
        const move = braidFullDistance(states[l][t] || [], states[l + 1][t] || []);
        meanMove += move / T;
        layerMax = Math.max(layerMax, move);
      }
      totalSpeed += meanMove; speedCount += 1; maxSpeed = Math.max(maxSpeed, layerMax);
    }
    layerStats.push({
      layer: l,
      name: layers[l],
      meanMove,
      maxMove: layerMax,
      meanNorm: meanNorm / T,
      meanPairDistance: pairCount ? meanPair / pairCount : 0
    });
  }
  const crossings = [];
  for (let l = 0; l < L - 1; l++) {
    for (let i = 0; i < T; i++) for (let j = i + 1; j < T; j++) {
      const xi = coords[l][i][0], xj = coords[l][j][0];
      const xiNext = coords[l + 1][i][0], xjNext = coords[l + 1][j][0];
      const before = xi - xj, after = xiNext - xjNext;
      if (before === 0 || after === 0 || before * after > 0) continue;
      const fraction = before / (before - after);
      crossings.push({
        from: l, to: l + 1,
        fromName: layers[l], toName: layers[l + 1],
        pair: [i, j],
        tokens: [labels[i], labels[j]],
        point: [xi + (xiNext - xi) * fraction, l + fraction],
        fullDistanceBefore: braidFullDistance(states[l][i] || [], states[l][j] || []),
        fullDistanceAfter: braidFullDistance(states[l + 1][i] || [], states[l + 1][j] || [])
      });
    }
  }
  const tokenPaths = labels.map((token, t) => {
    let path = 0, localMax = 0;
    for (let l = 0; l < L - 1; l++) {
      const move = braidFullDistance(states[l][t] || [], states[l + 1][t] || []);
      path += move;
      localMax = Math.max(localMax, move);
    }
    return {
      token,
      index: t,
      path,
      maxMove: localMax,
      crossings: crossings.filter(event => event.pair.includes(t)).length,
      finalPc1: coords[L - 1][t][0]
    };
  });
  return {
    labels, layers: layers.slice(0, L), states: states.slice(0, L), coords,
    pcaExplained: pca.explained, layerStats, crossings, tokenPaths,
    summary: {
      strands: T,
      timeSteps: L,
      crossings: crossings.length,
      meanSpeed: speedCount ? totalSpeed / speedCount : 0,
      maxSpeed,
      meanPath: tokenPaths.reduce((sum, item) => sum + item.path, 0) / Math.max(1, tokenPaths.length)
    }
  };
}
function renderBraid(data, prompt, analysis) {
  const host = document.getElementById('braid-content');
  if (!host) return;
  if (!analysis) { host.innerHTML = '<div class="grid-empty">Not enough token states for a braid analysis.</div>'; return; }
  const s = analysis.summary;
  const summary = '<div class="braid-summary">' +
    '<div class="braid-stat"><span>strands (tokens)</span><b>' + s.strands + '</b></div>' +
    '<div class="braid-stat"><span>time steps (layers)</span><b>' + s.timeSteps + '</b></div>' +
    '<div class="braid-stat"><span>projected crossings</span><b>' + s.crossings + '</b></div>' +
    '<div class="braid-stat"><span>mean full-D move / layer</span><b>' + s.meanSpeed.toFixed(3) + '</b></div>' +
    '<div class="braid-stat"><span>max full-D move</span><b>' + s.maxSpeed.toFixed(3) + '</b></div>' +
    '<div class="braid-stat"><span>mean full-D path</span><b>' + s.meanPath.toFixed(3) + '</b></div>' +
    '</div>';
  const crossingRows = analysis.crossings.map((event, index) =>
    '<tr><td class="num">' + (index + 1) + '</td><td>' + braidEsc(event.fromName) + ' → ' + braidEsc(event.toName) + '</td>' +
    '<td><code>' + braidEsc(event.tokens[0]) + '</code> ↔ <code>' + braidEsc(event.tokens[1]) + '</code></td>' +
    '<td class="num">' + event.fullDistanceBefore.toFixed(3) + '</td>' +
    '<td class="num">' + event.fullDistanceAfter.toFixed(3) + '</td>' +
    '<td class="num">' + (event.fullDistanceAfter - event.fullDistanceBefore).toFixed(3) + '</td></tr>'
  ).join('');
  const pathRows = analysis.tokenPaths.slice().sort((a, b) => b.path - a.path).map(item =>
    '<tr><td><code style="color:' + braidColor(item.index) + '">' + braidEsc(item.token) + '</code></td>' +
    '<td class="num">' + item.path.toFixed(3) + '</td>' +
    '<td class="num">' + item.maxMove.toFixed(3) + '</td>' +
    '<td class="num">' + item.crossings + '</td>' +
    '<td class="num">' + item.finalPc1.toFixed(3) + '</td></tr>'
  ).join('');
  const layerRows = analysis.layerStats.map(row =>
    '<tr><td>' + braidEsc(row.name) + '</td><td class="num">' + row.meanMove.toFixed(3) + '</td>' +
    '<td class="num">' + row.maxMove.toFixed(3) + '</td>' +
    '<td class="num">' + row.meanNorm.toFixed(3) + '</td>' +
    '<td class="num">' + row.meanPairDistance.toFixed(3) + '</td></tr>'
  ).join('');
  const explained = analysis.pcaExplained.map(value => (value * 100).toFixed(1) + '%').join(' / ');
  const plain = '<div class="braid-explain"><b>How to read it:</b> Imagine each token as a coloured thread. Moving from the embedding to block 1, then block 2, then the final stream is “time”. The 3-D plot shows the threads in PCA space with <b>layer/time as the vertical axis</b>; the 2-D plot shows the same threads flattened to PC1 against time. When two threads swap left/right order along PC1 between two layers, that is counted as a <b>projected crossing</b> — a braid event. ' +
    'The numbers in the tables are computed in the original high-dimensional residual vectors, not in the PCA view. Crossings are view-dependent; distances and speeds are not. ' +
    'A simple rule: if the threads stay parallel, the model keeps token roles stable; if many threads cross, roles are being mixed or rewritten between layers.</div>';
  host.innerHTML = summary +
    '<div class="atlas-grid two braid-plots">' +
      '<div class="braid-card"><h4 class="atlas-mini-title">3-D braid · PC1 / PC2 / layer time</h4><div class="braid-desc">Rotate to see how token strands move through PCA space as time advances.</div><canvas id="braid-3d" class="atlas-canvas" style="height:430px"></canvas></div>' +
      '<div class="braid-card"><h4 class="atlas-mini-title">2-D braid · PC1 vs layer time</h4><div class="braid-desc">PC1 is horizontal; layer/time goes upward. Cross markers are projected crossing events.</div><canvas id="braid-2d" class="atlas-canvas" style="height:430px"></canvas></div>' +
    '</div>' +
    plain +
    '<div class="braid-card" style="margin-top:12px"><h4 class="atlas-mini-title">projected crossing events</h4>' +
      '<div class="braid-desc">The pair swaps order along PC1. Full-D columns are measured in the real residual space at the two layers.</div>' +
      (crossingRows ? '<div style="overflow:auto"><table class="atlas-table"><thead><tr><th>#</th><th>time transition</th><th>token pair</th><th>full-D before</th><th>full-D after</th><th>change</th></tr></thead><tbody>' + crossingRows + '</tbody></table></div>' : '<div class="atlas-empty">No projected crossings: all strands keep the same PC1 order across these layers.</div>') +
    '</div>' +
    '<div class="atlas-grid two" style="margin-top:12px">' +
      '<div class="braid-card"><h4 class="atlas-mini-title">token paths in full residual space</h4><div class="braid-desc">Path length is the sum of real Euclidean moves between layers. Crossings counts projected events.</div><div style="overflow:auto"><table class="atlas-table"><thead><tr><th>token</th><th>path</th><th>max move</th><th>crossings</th><th>final PC1</th></tr></thead><tbody>' + pathRows + '</tbody></table></div></div>' +
      '<div class="braid-card"><h4 class="atlas-mini-title">layer by layer</h4><div class="braid-desc">PCA variance explained: ' + braidEsc(explained) + '. Mean norms and pairwise distances are full-dimensional.</div><div style="overflow:auto"><table class="atlas-table"><thead><tr><th>layer</th><th>mean move</th><th>max move</th><th>mean norm</th><th>mean pair dist</th></tr></thead><tbody>' + layerRows + '</tbody></table></div></div>' +
    '</div>';
  drawBraidPlots(analysis);
}
function drawBraidPlots(analysis) {
  const canvas3d = document.getElementById('braid-3d');
  const canvas2d = document.getElementById('braid-2d');
  if (!window.Atlas || !canvas3d || !canvas2d) return;
  const L = analysis.layers.length, T = analysis.labels.length;
  const points3d = [];
  const lines3d = [];
  const points2d = [];
  const lines2d = [];
  for (let t = 0; t < T; t++) {
    const color = braidColor(t);
    const path3d = [];
    const path2d = [];
    for (let l = 0; l < L; l++) {
      const coord = analysis.coords[l][t] || [0, 0, 0];
      const p3 = { x: coord[0], y: coord[1], z: l, color, r: 3.4, label: l === L - 1 ? analysis.labels[t] : null };
      p3.html = '<b>' + braidEsc(analysis.labels[t]) + '</b><br>' + braidEsc(analysis.layers[l]) + ' · PC ' + coord.map(value => Number(value).toFixed(2)).join(', ');
      points3d.push(p3); path3d.push(p3);
      const p2 = { x: coord[0], y: l, z: 0, color, r: 3.4, label: l === L - 1 ? analysis.labels[t] : null };
      p2.html = p3.html;
      points2d.push(p2); path2d.push(p2);
    }
    lines3d.push({ points: path3d, color, width: 1.7, alpha: 0.62 });
    lines2d.push({ points: path2d, color, width: 1.7, alpha: 0.62 });
  }
  analysis.crossings.forEach(event => {
    points2d.push({
      x: event.point[0], y: event.point[1], z: 0, color: '#fb7185', r: 4.8,
      html: '<b>projected crossing</b><br>' + braidEsc(event.tokens[0]) + ' ↔ ' + braidEsc(event.tokens[1]) + '<br>' + braidEsc(event.fromName) + ' → ' + braidEsc(event.toName)
    });
  });
  window.Atlas.draw3D(canvas3d, { points: points3d, lines: lines3d }, { height: 430, labels: true, labelSize: 9 });
  window.Atlas.draw2D(canvas2d, { points: points2d, lines: lines2d }, { height: 430, labels: true, labelSize: 9 });
}
async function ensureBraidData() {
  if (braidData) return braidData;
  if (window.__ATLAS_DATA__) {
    braidData = window.__ATLAS_DATA__;
  } else {
    const res = await fetch('/atlas', { cache: 'no-store' });
    const data = await res.json();
    if (data.error) throw new Error(data.error);
    braidData = data;
  }
  return braidData;
}
async function initBraid() {
  const select = document.getElementById('braid-prompt');
  const status = document.getElementById('braid-status');
  const host = document.getElementById('braid-content');
  if (!select || !status) return;
  try {
    const data = await ensureBraidData();
    const prompts = data.prompts || [];
    if (!prompts.length) throw new Error('no token prompts in snapshot');
    select.innerHTML = prompts.map((prompt, index) =>
      '<option value="' + index + '">' + braidEsc(prompt.text) + '</option>'
    ).join('');
    select.value = String(Math.min(braidPrompt, prompts.length - 1));
    status.textContent = 'snapshot loaded';
    const run = () => {
      const index = Number(select.value || 0);
      const prompt = prompts[index];
      const analysis = analyzeBraid(prompt, data);
      renderBraid(data, prompt, analysis);
      status.textContent = 'analyzed · ' + prompt.labels.length + ' tokens · ' + (data.meta.layers || []).length + ' streams';
    };
    document.getElementById('braid-run').onclick = run;
    select.onchange = run;
    run();
  } catch (err) {
    status.textContent = 'braid analysis failed: ' + err.message;
    if (host) host.innerHTML = '<div class="grid-empty">' + braidEsc(err.message) + '</div>';
  }
}
if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', initBraid);
else initBraid();
setTimeout(initBraid, 80);
"""

GRID_JS = r"""
const gridState = { info: null, milestones: [], lastResults: [] };
function gridEsc(value) {
  return String(value == null ? '' : value).replace(/[&<>"']/g, ch => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
  }[ch]));
}
function gridColor(value, lo, hi) {
  const t = hi > lo ? Math.max(0, Math.min(1, (value - lo) / (hi - lo))) : 0.5;
  const hue = 205 - 165 * t;
  return 'hsl(' + hue.toFixed(0) + ' 82% ' + (35 + 30 * t).toFixed(0) + '%)';
}
function gridLayerColor(index, total) {
  const t = total > 1 ? index / (total - 1) : 0;
  return 'hsl(' + (205 - 165 * t).toFixed(0) + ' 85% ' + (48 + 18 * t).toFixed(0) + '%)';
}
async function initGridControls() {
  const layersHost = document.getElementById('grid-layers');
  if (!layersHost) return;
  try {
    const res = await fetch('/grid_info', { cache: 'no-store' });
    const info = await res.json();
    if (info.error) throw new Error(info.error);
    gridState.info = info;
    layersHost.innerHTML = (info.layers || []).map((name, index) =>
      '<label class="grid-check"><input type="checkbox" value="' + index + '"' + (index > 0 ? ' checked' : '') + '>' +
      '<span>' + gridEsc(name) + '</span></label>'
    ).join('');
    const dims = Math.max(1, Number(info.dims || 1));
    ['a', 'b', 'c'].forEach((suffix, slot) => {
      const select = document.getElementById('grid-dim-' + suffix);
      if (!select) return;
      const options = Array.from({ length: dims }, (_, index) =>
        '<option value="' + index + '"' + (index === slot ? ' selected' : '') + '>dim ' + index + '</option>'
      ).join('');
      select.innerHTML = (suffix === 'c' ? '<option value="">— 2D —</option>' : '') + options;
      if (suffix === 'c' && dims > 2) select.value = '2';
    });
    const modeSelect = document.getElementById('grid-mode');
    function syncGridMode() {
      const selected = !modeSelect || modeSelect.value === 'selected';
      ['grid-dim-a', 'grid-dim-b', 'grid-dim-c'].forEach(controlId => {
        const control = document.getElementById(controlId);
        if (control) control.disabled = !selected;
      });
    }
    if (modeSelect) modeSelect.addEventListener('change', syncGridMode);
    syncGridMode();
  } catch (err) {
    layersHost.innerHTML = '<span class="muted">grid info unavailable: ' + gridEsc(err.message) + '</span>';
  }
  try {
    const res = await fetch('/milestones', { cache: 'no-store' });
    const data = await res.json();
    gridState.milestones = data.milestones || [];
    const select = document.getElementById('grid-milestone');
    if (select) {
      select.innerHTML = '<option value="">live snapshot only</option>' +
        gridState.milestones.map(item =>
          '<option value="' + gridEsc(item.name) + '">' + gridEsc(item.label || item.name) + ' · step ' + item.step + '</option>'
        ).join('');
    }
  } catch (err) {}
  const resolution = document.getElementById('grid-resolution');
  const span = document.getElementById('grid-span');
  if (resolution) resolution.addEventListener('input', () => {
    const out = document.getElementById('grid-resolution-val');
    if (out) out.textContent = resolution.value;
  });
  if (span) span.addEventListener('input', () => {
    const out = document.getElementById('grid-span-val');
    if (out) out.textContent = Number(span.value).toFixed(1) + '×';
  });
  const run = document.getElementById('grid-run');
  if (run) run.addEventListener('click', runGridTopology);
  const movement = document.getElementById('grid-show-movement');
  if (movement) movement.addEventListener('change', () => {
    if (gridState.lastResults.length) renderGridResults(gridState.lastResults);
  });
  const movementPoints = document.getElementById('grid-movement-points');
  if (movementPoints) movementPoints.addEventListener('change', () => {
    if (gridState.lastResults.length) renderGridResults(gridState.lastResults);
  });
}
function gridSubset(items, index) {
  return items.map((item, itemIndex) => ({ item, itemIndex })).filter(entry => entry.item.layers && entry.item.layers[index]);
}
function drawGridBarcode(canvas, intervals, title) {
  if (!canvas) return;
  const dpr = window.devicePixelRatio || 1;
  const width = canvas.clientWidth || 680, height = 170;
  canvas.width = width * dpr;
  canvas.height = height * dpr;
  const ctx = canvas.getContext('2d');
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = '#0b1220';
  ctx.fillRect(0, 0, width, height);
  const left = 38, right = 14, top = 24, bottom = 24;
  const plotW = Math.max(10, width - left - right), plotH = Math.max(10, height - top - bottom);
  ctx.strokeStyle = 'rgba(148,163,184,.2)';
  ctx.beginPath(); ctx.moveTo(left, top); ctx.lineTo(left, top + plotH); ctx.lineTo(left + plotW, top + plotH); ctx.stroke();
  ctx.fillStyle = '#94a3b8';
  ctx.font = '9px ui-monospace, monospace';
  ctx.fillText(title || 'barcode', left, 13);
  if (!intervals || !intervals.length) {
    ctx.fillStyle = '#64748b';
    ctx.fillText('no persistent intervals', left + 8, top + plotH / 2);
    return;
  }
  let lo = Math.min.apply(null, intervals.map(item => item[0]));
  let hi = Math.max.apply(null, intervals.map(item => item[1]));
  if (hi - lo < 1e-9) hi = lo + 1;
  intervals.forEach((interval, index) => {
    const y = top + (index + 0.5) * plotH / intervals.length;
    const x0 = left + (interval[0] - lo) / (hi - lo) * plotW;
    const x1 = left + (interval[1] - lo) / (hi - lo) * plotW;
    ctx.strokeStyle = index % 2 ? '#38bdf8' : '#34d399';
    ctx.lineWidth = 2.2;
    ctx.beginPath(); ctx.moveTo(x0, y); ctx.lineTo(Math.max(x0 + 1, x1), y); ctx.stroke();
  });
  ctx.fillStyle = '#64748b';
  ctx.fillText(lo.toFixed(2), left, height - 7);
  ctx.fillText(hi.toFixed(2), left + plotW - 28, height - 7);
}
function renderGridResults(items) {
  const host = document.getElementById('grid-results');
  if (!host) return;
  gridState.lastResults = items;
  const movementToggle = document.getElementById('grid-show-movement');
  const showMovement = !movementToggle || movementToggle.checked;
  if (!items.length) { host.innerHTML = '<div class="grid-empty">No result.</div>'; return; }
  const maxLayers = Math.max.apply(null, items.map(item => (item.layers || []).length).concat([0]));
  let html = '<div class="grid-compare-note">Cloud colour is the third display coordinate. Betti/landscape x-axis is the Rips threshold; barcodes are exact H0/H1 persistence intervals from a boundary-matrix reduction on a deterministic farthest-point sample (up to 64 points).</div>';
  items.forEach((item, itemIndex) => {
    const layers = item.layers || [];
    const legend = '<span><i style="background:rgba(148,163,184,.65)"></i>input</span>' +
      layers.map((layer, index) =>
        '<span><i style="background:' + gridLayerColor(index, layers.length) + '"></i>' +
        gridEsc(layer.layer_name || ('layer ' + layer.layer)) + '</span>'
      ).join('');
    html += '<div class="grid-motion-card">' +
      '<div class="grid-motion-head"><div><b>movement through layers</b>' +
      '<span>' + gridEsc(item.source || 'snapshot') + ' · output of layer n becomes input of layer n+1</span></div>' +
      '<span class="grid-motion-count" id="grid-motion-count-' + itemIndex + '"></span></div>' +
      '<canvas id="grid-motion-' + itemIndex + '" class="atlas-canvas" style="height:420px"></canvas>' +
      '<div class="grid-motion-legend">' + legend + '</div>' +
      '<div class="grid-caption">Arrows point in the direction of the pushforward. Each segment starts where the previous layer ended, so the line is the actual state trajectory.</div>' +
      '</div>';
  });
  for (let layerIndex = 0; layerIndex < maxLayers; layerIndex++) {
    const entries = gridSubset(items, layerIndex);
    if (!entries.length) continue;
    html += '<div class="grid-layer-row">';
    entries.forEach(({ item, itemIndex }) => {
      const layer = item.layers[layerIndex];
      const curve = layer.betti || {};
      html += '<div class="grid-layer-card">' +
        '<div class="grid-card-head"><div><b>' + gridEsc(item.source || 'snapshot') + '</b>' +
        '<span>' + gridEsc(layer.layer_name || ('layer ' + layer.layer)) + '</span></div>' +
        '<div class="grid-card-kpis"><span>max β1 <b>' + (curve.max_betti1 || 0) + '</b></span>' +
        '<span>max β0 <b>' + (curve.max_betti0 || 0) + '</b></span>' +
        '<span>H1 intervals <b>' + ((layer.h1_intervals || []).length) + '</b></span>' +
        '<span>mean move <b>' + (layer.mean_display_displacement == null ? '–' : Number(layer.mean_display_displacement).toFixed(3)) + '</b></span></div></div>' +
        '<canvas id="grid-cloud-' + layerIndex + '-' + itemIndex + '" class="atlas-canvas" style="height:250px"></canvas>' +
        '<div class="grid-chart-grid">' +
          '<canvas id="grid-betti-' + layerIndex + '-' + itemIndex + '" class="atlas-canvas" style="height:180px"></canvas>' +
          '<canvas id="grid-barcode-' + layerIndex + '-' + itemIndex + '" class="atlas-canvas" style="height:180px"></canvas>' +
          '<canvas id="grid-landscape-' + layerIndex + '-' + itemIndex + '" class="atlas-canvas" style="height:180px"></canvas>' +
        '</div>' +
        '<div class="grid-caption">' + (item.mode === 'all' ? 'all-dims coordinate sweep · ' + (item.grid_points || '?') + ' points' : 'grid ' + (item.resolution || '?') + '³ · dims ' + (item.dims || []).join(', ')) + ' · span ' + item.span + '× · ' + (showMovement ? 'grey points = input grid, arrows = movement into this stream. ' : '') + gridEsc(item.note || '') + '</div>' +
      '</div>';
    });
    html += '</div>';
  }
  host.innerHTML = html;
  items.forEach((item, itemIndex) => {
    (item.layers || []).forEach((layer, layerIndex) => {
      const cloud = document.getElementById('grid-cloud-' + layerIndex + '-' + itemIndex);
      if (cloud && window.Atlas) {
        const points = layer.display || layer.points || [];
        const kind = layer.display_kind || 'pca3d';
        const labels = layer.axis_labels || ['PC1', 'PC2', 'PC3'];
        const zs = points.map(point => point[2] || 0);
        const lo = Math.min.apply(null, zs.concat([0]));
        const hi = Math.max.apply(null, zs.concat([0]));
        const inputPoints = showMovement ? (item.input_display || []) : [];
        const scenePoints = points.map(point => ({
          x: point[0], y: point[1], z: point[2] || 0,
          color: gridColor(point[2] || 0, lo, hi), r: 2.8,
          html: '<b>pushed grid point</b><br>' + gridEsc(labels[0] || 'x') + ' ' + Number(point[0] || 0).toFixed(2) +
            ' · ' + gridEsc(labels[1] || 'y') + ' ' + Number(point[1] || 0).toFixed(2) +
            ' · ' + gridEsc(labels[2] || 'z') + ' ' + Number(point[2] || 0).toFixed(2)
        }));
        const movementLines = [];
        if (inputPoints.length === points.length) {
          inputPoints.forEach((point, pointIndex) => {
            const pushed = points[pointIndex];
            scenePoints.push({
              x: point[0], y: point[1], z: point[2] || 0,
              color: 'rgba(148,163,184,.42)', r: 1.5,
              html: '<b>input grid point</b><br>' + gridEsc(labels[0] || 'x') + ' ' + Number(point[0] || 0).toFixed(2) +
                ' · ' + gridEsc(labels[1] || 'y') + ' ' + Number(point[1] || 0).toFixed(2)
            });
            movementLines.push({
              points: [
                { x: point[0], y: point[1], z: point[2] || 0 },
                { x: pushed[0], y: pushed[1], z: pushed[2] || 0 }
              ],
              color: 'rgba(56,189,248,.18)', width: 0.9, alpha: 0.38
            });
          });
        }
        if (kind === 'selected_2d' && window.Atlas.draw2D) {
          window.Atlas.draw2D(cloud, { points: scenePoints, lines: movementLines }, { height: 250, labels: false });
        } else if (window.Atlas.draw3D) {
          window.Atlas.draw3D(cloud, { points: scenePoints, lines: movementLines }, { height: 250, labels: false });
        }
      }
      const curve = layer.betti || {};
      const threshold = curve.thresholds || [];
      const betti = document.getElementById('grid-betti-' + layerIndex + '-' + itemIndex);
      if (betti && window.Atlas && window.Atlas.drawLineChart && threshold.length) {
        const yMax = Math.max(1, curve.max_betti0 || 1, curve.max_betti1 || 1) * 1.15;
        window.Atlas.drawLineChart(betti, [
          { label: 'β0', color: '#38bdf8', width: 2, points: threshold.map((x, i) => [x, (curve.betti0 || [])[i] || 0]) },
          { label: 'β1', color: '#fbbf24', width: 2.2, points: threshold.map((x, i) => [x, (curve.betti1 || [])[i] || 0]) }
        ], { height: 180, xMin: threshold[0], xMax: threshold[threshold.length - 1], yMin: 0, yMax: yMax, xlabel: 'Rips threshold', ylabel: 'Betti' });
      }
      const bar = document.getElementById('grid-barcode-' + layerIndex + '-' + itemIndex);
      drawGridBarcode(bar, layer.h1_intervals || [], 'H1 barcode (exact Rips)');
      const land = document.getElementById('grid-landscape-' + layerIndex + '-' + itemIndex);
      if (land && window.Atlas && window.Atlas.drawLineChart && (layer.h1_landscape || []).length) {
        window.Atlas.drawLineChart(land, [
          { label: 'H1 landscape', color: '#34d399', width: 2.2, points: (layer.h1_landscape_x || []).map((x, i) => [x, layer.h1_landscape[i] || 0]) }
        ], { height: 180, xMin: (layer.h1_landscape_x || [0])[0], xMax: (layer.h1_landscape_x || [1])[1], yMin: 0, xlabel: 'threshold', ylabel: 'landscape' });
      }
    });
  });
  items.forEach((item, itemIndex) => {
    const canvas = document.getElementById('grid-motion-' + itemIndex);
    if (!canvas || !window.Atlas) return;
    const input = item.input_display || [];
    const layers = item.layers || [];
    if (!input.length || !layers.length) return;
    const select = document.getElementById('grid-movement-points');
    const wanted = select ? Number(select.value) : 16;
    const count = wanted > 0 && wanted < input.length ? wanted : input.length;
    const indices = [];
    if (count >= input.length) {
      for (let i = 0; i < input.length; i++) indices.push(i);
    } else {
      for (let i = 0; i < count; i++) indices.push(Math.round(i * (input.length - 1) / Math.max(1, count - 1)));
    }
    const kind = layers[0].display_kind || 'pca3d';
    const points = [];
    const lines = [];
    indices.forEach(pointIndex => {
      const positions = [input[pointIndex], ...layers.map(layer => (layer.display || [])[pointIndex] || [0, 0, 0])];
      points.push({
        x: positions[0][0], y: positions[0][1], z: positions[0][2] || 0,
        color: 'rgba(148,163,184,.75)', r: 3.0,
        html: '<b>input grid point</b><br>trajectory point ' + (pointIndex + 1)
      });
      for (let segment = 0; segment < positions.length - 1; segment++) {
        const a = positions[segment];
        const b = positions[segment + 1];
        const color = gridLayerColor(segment, layers.length);
        lines.push({
          points: [
            { x: a[0], y: a[1], z: a[2] || 0 },
            { x: b[0], y: b[1], z: b[2] || 0 }
          ],
          color,
          width: 1.5,
          alpha: 0.58,
          arrow: true,
          arrowSize: 7
        });
        points.push({
          x: b[0], y: b[1], z: b[2] || 0, color, r: 1.7,
          html: '<b>' + gridEsc(layers[segment].layer_name || ('layer ' + (segment + 1))) + '</b><br>trajectory point ' + (pointIndex + 1)
        });
      }
    });
    if (kind === 'selected_2d' && window.Atlas.draw2D) {
      window.Atlas.draw2D(canvas, { points, lines }, { height: 420, labels: false });
    } else if (window.Atlas.draw3D) {
      window.Atlas.draw3D(canvas, { points, lines }, { height: 420, labels: false });
    }
    const countLabel = document.getElementById('grid-motion-count-' + itemIndex);
    if (countLabel) countLabel.textContent = indices.length + ' / ' + input.length + ' points';
  });
}
async function runGridTopology() {
  const status = document.getElementById('grid-status');
  const checked = Array.from(document.querySelectorAll('#grid-layers input:checked')).map(input => input.value);
  if (!checked.length) { if (status) status.textContent = 'select at least one layer'; return; }
  const mode = (document.getElementById('grid-mode') || {}).value || 'selected';
  const dims = ['a', 'b', 'c'].map(suffix => {
    const select = document.getElementById('grid-dim-' + suffix);
    return select ? select.value : '0';
  }).filter(value => value !== '');
  const resolution = (document.getElementById('grid-resolution') || {}).value || '3';
  const span = (document.getElementById('grid-span') || {}).value || '1';
  const milestone = (document.getElementById('grid-milestone') || {}).value || '';
  const query = 'layers=' + encodeURIComponent(checked.join(',')) +
    '&dims=' + encodeURIComponent(dims.join(',')) +
    '&resolution=' + encodeURIComponent(resolution) +
    '&span=' + encodeURIComponent(span) +
    '&mode=' + encodeURIComponent(mode);
  const host = document.getElementById('grid-results');
  if (host) host.innerHTML = '<div class="grid-empty">computing grid topology … this can take several seconds while training is running.</div>';
  const runButton = document.getElementById('grid-run');
  if (runButton) { runButton.disabled = true; runButton.textContent = 'Running …'; }
  if (status) status.textContent = 'pushing grid through the model …';
  try {
    const tasks = [fetch('/grid_topology?' + query, { cache: 'no-store' }).then(response => response.json())];
    if (milestone) {
      tasks.push(fetch('/grid_topology?' + query + '&milestone=' + encodeURIComponent(milestone), { cache: 'no-store' }).then(response => response.json()));
    }
    const items = await Promise.all(tasks);
    const failed = items.find(item => item.error);
    if (failed) throw new Error(failed.error);
    renderGridResults(items);
    if (status) status.textContent = 'done · ' + new Date().toLocaleTimeString();
  } catch (err) {
    if (status) status.textContent = 'grid topology failed: ' + err.message;
    const host = document.getElementById('grid-results');
    if (host) host.innerHTML = '<div class="grid-empty">' + gridEsc(err.message) + '</div>';
  } finally {
    if (runButton) { runButton.disabled = false; runButton.textContent = 'Run grid topology'; }
  }
}
initGridControls();
"""

RANDOM_JS = r"""
function randomEsc(value) {
  return String(value == null ? '' : value).replace(/[&<>"']/g, ch => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
  }[ch]));
}
function randomBadge(ok, text) {
  if (ok === true) return '<span class="badge ok">' + randomEsc(text || 'valid') + '</span>';
  if (ok === false) return '<span class="badge bad">' + randomEsc(text || 'false') + '</span>';
  return '<span class="badge unknown">' + randomEsc(text || 'unknown') + '</span>';
}
function renderRandomResults(data) {
  const host = document.getElementById('random-results');
  if (!host) return;
  if (data.error) { host.innerHTML = '<div class="grid-empty">' + randomEsc(data.error) + '</div>'; return; }
  const rows = data.rows || [];
  const summary = '<div class="random-summary">' +
    '<div class="random-stat"><span>true targets</span><b>' + data.count + '</b></div>' +
    '<div class="random-stat"><span>cloze top1</span><b>' + (Number(data.top1_accuracy || 0) * 100).toFixed(0) + '%</b></div>' +
    '<div class="random-stat"><span>cloze top5</span><b>' + (Number(data.top5_accuracy || 0) * 100).toFixed(0) + '%</b></div>' +
    '<div class="random-stat"><span>generation</span><b>' + (Number(data.generation_accuracy || 0) * 100).toFixed(0) + '%</b></div>' +
    '</div>';
  const body = rows.map((row, index) => {
    const alternatives = (row.alternatives || []).map(alt =>
      '<span class="atlas-badge' + (alt.valid ? ' valid' : '') + '">' + randomEsc(alt.token) +
      ' <small>' + (Number(alt.p || 0) * 100).toFixed(0) + '% ' + (alt.valid ? '✓' : '✗') + '</small></span>'
    ).join(' ') || '<span class="muted">–</span>';
    return '<tr class="' + (row.generated_correct ? '' : 'semantic-wrong') + '">' +
      '<td class="num">' + (index + 1) + '</td>' +
      '<td><span class="atlas-badge">' + randomEsc(row.category) + '</span></td>' +
      '<td title="prompt: ' + randomEsc(row.prompt) + '"><code>' + randomEsc(row.target) + '</code><br>' +
      '<span class="random-target-valid">target true by graph</span></td>' +
      '<td><b>' + randomEsc(row.expected) + '</b></td>' +
      '<td>' + randomBadge(row.top1_valid, row.top1) + '</td>' +
      '<td>' + alternatives + '</td>' +
      '<td><code>' + randomEsc(row.continuation || '—') + '</code><br>' + randomBadge(row.generated_correct) + '</td>' +
      '<td class="rule"><details><summary>why</summary>' + randomEsc(row.generated_summary || '') + '</details></td>' +
      '</tr>';
  }).join('');
  host.innerHTML = summary +
    '<div class="grid-compare-note">Each target is a true sentence generated from the graph; the target itself is therefore valid. Cloze checks whether a top candidate makes the hidden final word valid; generation checks the model’s sampled continuation. Only entity/thing relations are sampled (is-a, not-a, can, cannot, has), not adjectives like “hot” or “big”.</div>' +
    '<div style="overflow:auto"><table class="data random-table"><thead><tr><th>#</th><th>category</th><th>true target sequence</th><th>expected</th><th>top1</th><th>top5 candidates</th><th>model generated</th><th>why</th></tr></thead><tbody>' +
    (body || '<tr><td colspan="8" class="muted">no random sequences generated</td></tr>') +
    '</tbody></table></div>';
}
async function runRandomSequences() {
  const status = document.getElementById('random-status');
  const button = document.getElementById('random-run');
  const host = document.getElementById('random-results');
  const count = (document.getElementById('random-count') || {}).value || '20';
  const seed = (document.getElementById('random-seed') || {}).value || '';
  const clauses = (document.getElementById('random-clauses') || {}).value || '2';
  const maxWords = (document.getElementById('random-maxwords') || {}).value || '4';
  if (host) host.innerHTML = '<div class="grid-empty">generating random graph-true sequences and testing the model …</div>';
  if (button) { button.disabled = true; button.textContent = 'Testing …'; }
  if (status) status.textContent = 'generating and testing …';
  try {
    const query = 'count=' + encodeURIComponent(count) +
      '&max_clauses=' + encodeURIComponent(clauses) +
      '&max_words=' + encodeURIComponent(maxWords) +
      (seed !== '' ? '&seed=' + encodeURIComponent(seed) : '');
    const res = await fetch('/random_sequences?' + query, { cache: 'no-store' });
    const data = await res.json();
    renderRandomResults(data);
    if (status) status.textContent = data.error ? data.error : 'done · ' + new Date().toLocaleTimeString();
  } catch (err) {
    if (host) host.innerHTML = '<div class="grid-empty">' + randomEsc(err.message) + '</div>';
    if (status) status.textContent = 'random sequence test failed';
  } finally {
    if (button) { button.disabled = false; button.textContent = 'Generate & test'; }
  }
}
const randomRun = document.getElementById('random-run');
if (randomRun) randomRun.addEventListener('click', runRandomSequences);
const randomNewSeed = document.getElementById('random-new-seed');
if (randomNewSeed) randomNewSeed.addEventListener('click', () => {
  const seed = document.getElementById('random-seed');
  if (seed) seed.value = String(Math.floor(Math.random() * 1e9));
});
"""

MILESTONES_JS = r"""
let milestoneList = [];
let milestoneComparison = null;

function escMilestone(value) {
  return String(value == null ? '' : value).replace(/[&<>"']/g, ch => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[ch]));
}
function fmtMilestone(value, digits) {
  return value == null || Number.isNaN(Number(value)) ? '–' : Number(value).toFixed(digits == null ? 3 : digits);
}
function milestoneMetric(meta, metric) {
  const metrics = meta.metrics || {};
  if (metric === 'val_loss') return metrics.val_loss != null ? metrics.val_loss : metrics.best_val;
  if (metric === 'semantic_accuracy') return metrics.semantic_accuracy;
  if (metric === 'space_rate') return metrics.space_rate != null ? metrics.space_rate : meta.space_rate;
  if (metric === 'max_betti1') return meta.max_betti1;
  if (metric === 'effective_rank') return meta.effective_rank;
  if (metric === 'correct_count') return metrics.correct_count;
  return null;
}
function drawMilestoneBigPlot() {
  const canvas = document.getElementById('milestone-bigplot');
  if (!canvas || !window.Atlas || !window.Atlas.drawLineChart) return;
  const metric = (document.getElementById('milestone-metric') || {}).value || 'val_loss';
  const points = milestoneList
    .map(item => [item.step, milestoneMetric(item, metric)])
    .filter(pair => pair[1] != null && Number.isFinite(Number(pair[1])));
  const series = [{ color: '#38bdf8', width: 2.4, points }];
  const label = document.getElementById('milestone-count');
  if (label) label.textContent = milestoneList.length + ' milestones stored';
  window.Atlas.drawLineChart(canvas, series, {
    height: 300, xMin: 0, xMax: Math.max(1, ...milestoneList.map(m => m.step)),
    yMin: metric === 'val_loss' ? null : 0,
    xlabel: 'step', ylabel: metric.replace(/_/g, ' '),
    milestones: milestoneList
  });
}
async function loadMilestones() {
  try {
    const res = await fetch('/milestones', { cache: 'no-store' });
    const data = await res.json();
    milestoneList = data.milestones || [];
    const a = document.getElementById('milestone-a');
    const b = document.getElementById('milestone-b');
    const options = milestoneList.map(item =>
      '<option value="' + escMilestone(item.name) + '">' + escMilestone(item.label || item.name) + ' · step ' + item.step + '</option>'
    ).join('');
    if (a && document.activeElement !== a) a.innerHTML = options;
    if (b && document.activeElement !== b) b.innerHTML = options;
    if (a && b && milestoneList.length) {
      const names = milestoneList.map(item => item.name);
      if (!a.value || names.indexOf(a.value) === -1) a.value = names[0];
      if (!b.value || names.indexOf(b.value) === -1 || b.value === a.value) b.value = names[names.length - 1];
    }
    const list = document.getElementById('milestone-list');
    if (list) {
      list.innerHTML = milestoneList.length ? milestoneList.map(item =>
        '<div class="milestone-chip" data-name="' + escMilestone(item.name) + '">' +
        '<div class="ms-name">' + escMilestone(item.label || item.name) + '</div>' +
        '<div class="ms-meta">step ' + item.step + ' · sem ' + (item.metrics && item.metrics.semantic_accuracy != null ? (item.metrics.semantic_accuracy * 100).toFixed(0) + '%' : '–') +
        ' · spacing ' + (item.metrics && item.metrics.space_rate != null ? (item.metrics.space_rate * 100).toFixed(0) + '%' : '–') +
        ' · β1 ' + (item.max_betti1 || 0) + ' · rank ' + fmtMilestone(item.effective_rank, 2) + '</div></div>'
      ).join('') : '<div class="muted">No milestones yet. Use “Save milestone now” in Control or wait for an automatic milestone.</div>';
    }
    drawMilestoneBigPlot();
  } catch (err) {
    const label = document.getElementById('milestone-count');
    if (label) label.textContent = 'milestones unavailable (static report or server stopped)';
  }
}
function milestoneTool(name, label) {
  return '<button class="ghost small" data-atlas-tool="' + escMilestone(name) + '">' + escMilestone(label) + '</button>';
}
function showMilestoneEvidence(claim) {
  const drawer = document.getElementById('milestone-evidence');
  const text = document.getElementById('milestone-evidence-text');
  const tools = document.getElementById('milestone-evidence-tools');
  if (!drawer || !text || !tools) return;
  text.innerHTML = '<b>' + escMilestone(claim.title || 'comparison item') + '</b><br>' + escMilestone(claim.text) +
    '<br><br><b>why this item exists</b><br>It was inferred from the stored milestone analyses and the metric change from A to B. Open the supporting tools to inspect the raw arrays, metrics and charts.';
  const evidence = claim.evidence || [];
  tools.innerHTML = evidence.map(name => {
    const labels = {
      metrics: 'objects & internals', objects: 'objects & internals', world: 'world-model lab',
      arrows: 'arrows', topology: 'world-model lab', semantic: 'semantic checks',
      examples: 'examples', milestones: 'milestones', stats: 'distribution stats'
    };
    return milestoneTool(name, labels[name] || name);
  }).join('');
  drawer.classList.add('open');
  tools.querySelectorAll('[data-atlas-tool]').forEach(btn => {
    btn.addEventListener('click', () => openAtlasTool(btn.dataset.atlasTool));
  });
}
function renderMilestoneNarrative(report) {
  const el = document.getElementById('milestone-narrative');
  if (!el) return;
  const claims = Array.isArray(report) ? report : (report.narrative || report.claims || []);
  const triggers = Array.isArray(report) ? [] : (report.triggers || []);
  const overview = Array.isArray(report) ? null : (report.overview || null);
  let html = '';
  if (overview && overview.a && overview.b) {
    const delta = overview.step_delta == null ? '' :
      (overview.step_delta >= 0 ? '+' : '') + overview.step_delta + ' steps';
    html += '<div class="narr-overview">' +
      '<div class="narr-kicker">comparison window</div>' +
      '<div class="narr-overview-title">Step ' + escMilestone(overview.a.step) + ' → ' + escMilestone(overview.b.step) +
      (delta ? ' <span class="narr-delta neutral">' + escMilestone(delta) + '</span>' : '') + '</div>' +
      '<div class="narr-overview-sub"><b>A</b> ' + escMilestone(overview.a.label || 'earlier') +
      ' · <b>B</b> ' + escMilestone(overview.b.label || 'later') +
      (overview.time_text ? ' · about ' + escMilestone(overview.time_text) + ' apart' : '') + '</div>' +
      '</div>';
  }
  if (triggers.length) {
    html += '<div class="narr-section-title">why this milestone exists · likely drivers</div><div class="narr-trigger-list">' +
      triggers.map((item, i) =>
        '<article class="narr-trigger ' + escMilestone(item.kind || 'context') + '">' +
          '<div class="narr-head"><span class="narr-title">' + escMilestone(item.title || 'context') + '</span>' +
          '<span class="narr-tag">' + escMilestone(item.kind || item.confidence || 'context') + '</span></div>' +
          '<p class="narr-text">' + escMilestone(item.text || '') + '</p>' +
          '<button class="ghost small narr-evidence" data-trigger="' + i + '">evidence</button>' +
        '</article>'
      ).join('') + '</div>';
  }
  html += '<div class="narr-section-title">what changed</div><div class="narr-claim-list">' +
    claims.map((claim, i) => {
      const before = claim.before != null && claim.after != null ?
        '<span class="narr-values"><b>' + escMilestone(claim.before) + '</b> → <b>' + escMilestone(claim.after) + '</b>' +
        (claim.delta ? '<span class="narr-delta ' + escMilestone(claim.tone || 'neutral') + '">' + escMilestone(claim.delta) + '</span>' : '') +
        '</span>' : '';
      return '<article class="narr-card">' +
        '<div class="narr-head"><span class="narr-title">' + escMilestone(claim.title || 'metric') + '</span>' + before + '</div>' +
        '<p class="narr-text">' + escMilestone(claim.text || '') + '</p>' +
        '<button class="ghost small narr-evidence" data-claim="' + i + '">evidence</button>' +
        '</article>';
    }).join('') + '</div>';
  if (!html) html = '<div class="narr-empty">No comparison data is available yet.</div>';
  el.innerHTML = html;
  el.querySelectorAll('[data-claim]').forEach(btn => {
    btn.addEventListener('click', () => showMilestoneEvidence(claims[Number(btn.dataset.claim)]));
  });
  el.querySelectorAll('[data-trigger]').forEach(btn => {
    btn.addEventListener('click', () => showMilestoneEvidence(triggers[Number(btn.dataset.trigger)]));
  });
}
function openAtlasTool(name) {
  const atlasTab = document.querySelector('[data-tab="atlas"]');
  if (atlasTab) atlasTab.click();
  setTimeout(() => {
    const sub = document.querySelector('[data-atlas-tab="' + name + '"]');
    if (sub) sub.click();
  }, 120);
}
function milestoneMetricRows() {
  if (!milestoneComparison) return '';
  const rows = milestoneComparison.deltas || [];
  if (!rows.length) return '';
  return '<div style="overflow:auto"><table class="atlas-table"><thead><tr><th>metric</th><th>A</th><th>B</th><th>delta</th></tr></thead><tbody>' +
    rows.map(row =>
      '<tr><td>' + escMilestone(row.label || 'metric') + '</td>' +
      '<td class="num">' + escMilestone(row.before) + '</td>' +
      '<td class="num">' + escMilestone(row.after) + '</td>' +
      '<td class="num"><span class="narr-delta ' + escMilestone(row.tone || 'neutral') + '">' +
      escMilestone(row.delta) + '</span></td></tr>'
    ).join('') +
    '</tbody></table></div>';
}
let milestoneGeoState = { mode: 'pca2d', layer: 0, x: 0, y: 1, z: 2 };

function refreshMilestoneGeometryControls() {
  const geometry = milestoneComparison && milestoneComparison.geometry;
  if (!geometry) return;
  const layerSelect = document.getElementById('milestone-geo-layer');
  const xSelect = document.getElementById('milestone-geo-x');
  const ySelect = document.getElementById('milestone-geo-y');
  const zSelect = document.getElementById('milestone-geo-z');
  if (layerSelect) {
    layerSelect.innerHTML = (geometry.layers || []).map((name, i) =>
      '<option value="' + i + '">' + escMilestone(name) + '</option>'
    ).join('');
  }
  const dims = geometry.raw && geometry.raw.a && geometry.raw.a[0] && geometry.raw.a[0][0]
    ? geometry.raw.a[0][0].length : 0;
  const dimOptions = Array.from({ length: dims }, (_, i) => '<option value="' + i + '">dim ' + i + '</option>').join('');
  if (xSelect) xSelect.innerHTML = dimOptions;
  if (ySelect) ySelect.innerHTML = dimOptions;
  if (zSelect) zSelect.innerHTML = dimOptions;
  if (xSelect) xSelect.value = String(Math.min(milestoneGeoState.x, Math.max(0, dims - 1)));
  if (ySelect) ySelect.value = String(Math.min(milestoneGeoState.y, Math.max(0, dims - 1)));
  if (zSelect) zSelect.value = String(Math.min(milestoneGeoState.z, Math.max(0, dims - 1)));
  drawMilestoneGeometry();
}

function milestoneGeoVectors(which, layer, mode) {
  const geometry = milestoneComparison && milestoneComparison.geometry;
  if (!geometry) return null;
  if (mode === 'raw' || mode === 'raw3d') return (geometry.raw[which] || [])[layer] || null;
  return (geometry.pca[which] || [])[layer] || null;
}

function drawMilestoneGeometry() {
  const canvas = document.getElementById('milestone-geometry');
  if (!canvas || !milestoneComparison || !milestoneComparison.geometry || !window.Atlas) return;
  const geometry = milestoneComparison.geometry;
  const modeSelect = document.getElementById('milestone-geo-mode');
  const layerSelect = document.getElementById('milestone-geo-layer');
  const xSelect = document.getElementById('milestone-geo-x');
  const ySelect = document.getElementById('milestone-geo-y');
  const zSelect = document.getElementById('milestone-geo-z');
  const mode = modeSelect ? modeSelect.value : 'pca2d';
  const layer = layerSelect ? Number(layerSelect.value) : 0;
  const dx = xSelect ? Number(xSelect.value) : 0;
  const dy = ySelect ? Number(ySelect.value) : 1;
  const dz = zSelect ? Number(zSelect.value) : 2;
  const aVectors = milestoneGeoVectors('a', layer, mode);
  const bVectors = milestoneGeoVectors('b', layer, mode);
  if (!aVectors || !bVectors) return;
  const nodes = geometry.nodes || [];
  const use3d = mode === 'pca3d' || mode === 'raw3d';
  function coord(vector, axis) {
    if (mode === 'raw' || mode === 'raw3d') return vector[axis] || 0;
    return vector[axis] || 0;
  }
  const points = [];
  const lines = [];
  nodes.forEach((node, i) => {
    const a = aVectors[i], b = bVectors[i];
    if (!a || !b) return;
    const ax = coord(a, mode === 'raw' || mode === 'raw3d' ? dx : 0);
    const ay = coord(a, mode === 'raw' || mode === 'raw3d' ? dy : 1);
    const az = coord(a, mode === 'raw' || mode === 'raw3d' ? dz : 2);
    const bx = coord(b, mode === 'raw' || mode === 'raw3d' ? dx : 0);
    const by = coord(b, mode === 'raw' || mode === 'raw3d' ? dy : 1);
    const bz = coord(b, mode === 'raw' || mode === 'raw3d' ? dz : 2);
    const move = Math.sqrt((bx - ax) ** 2 + (by - ay) ** 2 + (bz - az) ** 2);
    lines.push({ points: [{ x: ax, y: ay, z: az }, { x: bx, y: by, z: bz }], color: '#fbbf24', width: 1, alpha: 0.35, dash: [3, 4] });
    points.push({ x: ax, y: ay, z: az, color: '#38bdf8', r: 3.4, alpha: 0.75, label: null, html: '<b>' + escMilestone(node.id) + '</b><br>milestone A' });
    points.push({
      x: bx, y: by, z: bz, color: '#a78bfa', r: 4.2, alpha: 0.95, label: node.id,
      html: '<b>' + escMilestone(node.id) + '</b><br>milestone B<br>moved ' + move.toFixed(3)
    });
  });
  const state = { height: 460, labels: true, labelSize: 9 };
  if (use3d) window.Atlas.draw3D(canvas, { points, lines }, state);
  else window.Atlas.draw2D(canvas, { points, lines }, state);
  const explained = document.getElementById('milestone-geo-explained');
  if (explained && geometry.explained && geometry.explained[layer]) {
    explained.textContent = 'joint PCA variance: ' + geometry.explained[layer].map(value => (value * 100).toFixed(1) + '%').join(' / ');
  }
}

function drawMilestoneTopology() {
  const canvas = document.getElementById('milestone-topology');
  if (!canvas || !milestoneComparison || !window.Atlas) return;
  const a = milestoneComparison.a.topology || {};
  const b = milestoneComparison.b.topology || {};
  const aLayers = a.layers || [];
  const bLayers = b.layers || [];
  const series = [
    { color: '#38bdf8', width: 2.4, points: aLayers.map(layer => [layer.layer, layer.max_betti1 || 0]) },
    { color: '#a78bfa', width: 2.4, points: bLayers.map(layer => [layer.layer, layer.max_betti1 || 0]) },
    { color: '#64748b', width: 1.2, alpha: 0.6, points: aLayers.map(layer => [layer.layer, layer.max_betti0 || 0]) }
  ];
  window.Atlas.drawLineChart(canvas, series, { height: 280, xMin: 0, xMax: Math.max(1, aLayers.length - 1, bLayers.length - 1), yMin: 0, xlabel: 'stream', ylabel: 'Betti number' });
}
function milestoneDistributionEntries(data) {
  const entries = [];
  const params = data.parameters || {};
  Object.keys(params).sort().forEach(name => {
    if (params[name] && params[name].hist) entries.push({ key: 'param:' + name, label: 'weight · ' + name });
  });
  const activations = (data.activations || {}).layers || [];
  activations.forEach(layer => {
    ['residual', 'attention_write', 'mlp_write', 'mlp_activation'].forEach(label => {
      if (layer[label] && layer[label].hist) entries.push({ key: 'act:' + layer.layer + ':' + label, label: 'layer ' + layer.layer + ' · ' + label });
    });
  });
  return entries;
}
function getMilestoneDistribution(data, key) {
  if (!key) return null;
  if (key.startsWith('param:')) return (data.parameters || {})[key.slice(6)] || null;
  const parts = key.split(':');
  if (parts[0] !== 'act') return null;
  const layer = (data.activations || {}).layers ? (data.activations.layers.find(item => String(item.layer) === parts[1])) : null;
  return layer ? layer[parts[2]] || null : null;
}
function refreshMilestoneDistOptions() {
  if (!milestoneComparison) return;
  const select = document.getElementById('milestone-dist-key');
  if (!select) return;
  const entries = milestoneDistributionEntries(milestoneComparison.a);
  const previous = select.value;
  select.innerHTML = entries.map(entry => '<option value="' + escMilestone(entry.key) + '">' + escMilestone(entry.label) + '</option>').join('');
  if (entries.some(entry => entry.key === previous)) select.value = previous;
  drawMilestoneDistribution();
}
function drawMilestoneDistribution() {
  const canvas = document.getElementById('milestone-dist');
  const bands = document.getElementById('milestone-bands');
  if (!canvas || !milestoneComparison || !window.Atlas) return;
  const key = (document.getElementById('milestone-dist-key') || {}).value;
  const a = getMilestoneDistribution(milestoneComparison.a, key);
  const b = getMilestoneDistribution(milestoneComparison.b, key);
  function centers(stats) {
    const edges = stats.hist.edges;
    return stats.hist.counts.map((count, i) => [(edges[i] + edges[i + 1]) / 2, count]);
  }
  const series = [
    { color: '#38bdf8', width: 2.2, points: a ? centers(a) : [] },
    { color: '#a78bfa', width: 2.2, points: b ? centers(b) : [] }
  ];
  window.Atlas.drawLineChart(canvas, series, { height: 280, xlabel: 'value', ylabel: 'count' });
  if (bands) {
    function bandText(stats) {
      if (!stats) return '–';
      return Object.keys(stats.abs_bands || {}).map(band => band + ': ' + (stats.abs_bands[band] * 100).toFixed(1) + '%').join(' · ');
    }
    bands.innerHTML = '<b>A</b> ' + bandText(a) + '<br><b>B</b> ' + bandText(b);
  }
}
async function compareMilestones() {
  const a = (document.getElementById('milestone-a') || {}).value;
  const b = (document.getElementById('milestone-b') || {}).value;
  const status = document.getElementById('milestone-compare-status');
  if (!a || !b) { if (status) status.textContent = 'choose two milestones'; return; }
  if (status) status.textContent = 'loading comparison …';
  try {
    const res = await fetch('/milestone_compare?a=' + encodeURIComponent(a) + '&b=' + encodeURIComponent(b), { cache: 'no-store' });
    const data = await res.json();
    if (data.error) throw new Error(data.error);
    milestoneComparison = data;
    renderMilestoneNarrative(data);
    document.getElementById('milestone-metrics').innerHTML = milestoneMetricRows();
    drawMilestoneTopology();
    refreshMilestoneDistOptions();
    refreshMilestoneGeometryControls();
    if (status) status.textContent = 'loaded';
  } catch (err) {
    if (status) status.textContent = 'comparison failed: ' + err.message;
  }
}
async function testMilestone() {
  const which = (document.getElementById('milestone-test-which') || {}).value || 'b';
  const prompt = (document.getElementById('milestone-test-prompt') || {}).value || '';
  const out = document.getElementById('milestone-test-out');
  if (!milestoneComparison || !out) return;
  const name = which === 'a' ? milestoneComparison.a.meta.name : milestoneComparison.b.meta.name;
  out.textContent = 'generating from ' + name + ' …';
  try {
    const res = await fetch('/milestone_predict?name=' + encodeURIComponent(name) + '&prompt=' + encodeURIComponent(prompt), { cache: 'no-store' });
    const data = await res.json();
    if (data.error) throw new Error(data.error);
    out.innerHTML = '<b>' + escMilestone(data.prompt) + '</b> → <b>' + escMilestone(data.continuation) + '</b><br>' +
      (data.correct ? '<span class="badge ok">correct</span>' : '<span class="badge bad">wrong</span>') +
      ' <span class="muted">' + escMilestone(data.summary) + '</span>';
  } catch (err) {
    out.textContent = 'prediction failed: ' + err.message;
  }
}
const milestoneMetricSelect = document.getElementById('milestone-metric');
if (milestoneMetricSelect) milestoneMetricSelect.addEventListener('change', drawMilestoneBigPlot);
const milestoneCompareBtn = document.getElementById('milestone-compare');
if (milestoneCompareBtn) milestoneCompareBtn.addEventListener('click', compareMilestones);
const milestoneDistSelect = document.getElementById('milestone-dist-key');
if (milestoneDistSelect) milestoneDistSelect.addEventListener('change', drawMilestoneDistribution);
['milestone-geo-mode','milestone-geo-layer','milestone-geo-x','milestone-geo-y','milestone-geo-z'].forEach(idValue => {
  const el = document.getElementById(idValue);
  if (el) el.addEventListener('change', drawMilestoneGeometry);
});
const milestoneTestBtn = document.getElementById('milestone-test-run');
if (milestoneTestBtn) milestoneTestBtn.addEventListener('click', testMilestone);
const milestoneEvidenceClose = document.getElementById('milestone-evidence-close');
if (milestoneEvidenceClose) milestoneEvidenceClose.addEventListener('click', () => document.getElementById('milestone-evidence').classList.remove('open'));
loadMilestones();
setInterval(loadMilestones, 4000);

"""


POLISH_CSS = r"""
/* ------------------------------------------------------------------ */
/* Final visual polish                                                 */
/* ------------------------------------------------------------------ */
html { scroll-behavior:smooth; }
body {
  font-feature-settings:"kern" 1,"liga" 1,"tnum" 1;
  text-rendering:optimizeLegibility;
}
.sidebar {
  background:linear-gradient(180deg,rgba(5,10,22,.96),rgba(2,6,17,.9));
  border-right-color:rgba(56,189,248,.10);
  box-shadow:inset -1px 0 0 rgba(255,255,255,.02),18px 0 60px rgba(0,0,0,.18);
}
.brand-mark { text-shadow:0 0 22px rgba(97,247,232,.22); }
.tab-button { transition:background .2s ease,border-color .2s ease,color .2s ease,transform .2s ease; }
.tab-button:hover { transform:translateX(2px); }
.tab-button.active { box-shadow:inset 0 0 22px rgba(56,189,248,.06),0 6px 18px rgba(0,0,0,.18); }
.topbar { box-shadow:0 18px 50px rgba(0,0,0,.24); }
.panel, .atlas-card {
  border-radius:18px;
  box-shadow:0 18px 46px rgba(0,0,0,.22),inset 0 1px 0 rgba(255,255,255,.04);
  transition:border-color .25s ease,box-shadow .25s ease,transform .25s ease;
}
.panel:hover, .atlas-card:hover {
  border-color:rgba(56,189,248,.20);
  box-shadow:0 22px 56px rgba(0,0,0,.26),inset 0 1px 0 rgba(255,255,255,.05);
}
.atlas-card h3 {
  display:flex; align-items:center; gap:9px;
  letter-spacing:.09em;
}
.atlas-card h3::before {
  content:""; flex:0 0 auto; width:4px; height:12px; border-radius:2px;
  background:linear-gradient(180deg,#38bdf8,#a78bfa);
  box-shadow:0 0 12px rgba(56,189,248,.42);
}
.atlas-canvas {
  border:1px solid rgba(148,163,184,.13);
  box-shadow:inset 0 0 46px rgba(0,0,0,.38),0 10px 28px rgba(0,0,0,.16);
}
.atlas-canvas:hover { border-color:rgba(56,189,248,.22); }
.atlas-kpi { transition:transform .2s ease,border-color .2s ease,background .2s ease; }
.atlas-kpi:hover {
  transform:translateY(-2px);
  border-color:rgba(56,189,248,.28);
  background:rgba(56,189,248,.045);
}
.atlas-table tbody tr { transition:background .15s ease; }
.atlas-table tbody tr:hover td { background:rgba(56,189,248,.045); }
.atlas-badge { backdrop-filter:blur(5px); }
.atlas-graph-scroll svg { filter:drop-shadow(0 10px 26px rgba(0,0,0,.24)); }
.chart { filter:drop-shadow(0 8px 22px rgba(0,0,0,.22)); }
.primary {
  background:linear-gradient(135deg,#5eead4,#38bdf8 55%,#818cf8);
  box-shadow:0 10px 28px rgba(56,189,248,.22),inset 0 1px 0 rgba(255,255,255,.35);
}
.primary:hover { box-shadow:0 12px 34px rgba(56,189,248,.3),inset 0 1px 0 rgba(255,255,255,.4); }
.ghost { transition:border-color .2s ease,color .2s ease,background .2s ease,transform .2s ease; }
.ghost:hover { transform:translateY(-1px); }
:focus-visible { outline:2px solid rgba(56,189,248,.7); outline-offset:2px; }
.milestone-chip { box-shadow:inset 0 1px 0 rgba(255,255,255,.03); }
.narr-word { transition:background .15s ease,color .15s ease,box-shadow .15s ease; }
.narr-word:hover { box-shadow:0 0 0 1px rgba(56,189,248,.25); }
.milestone-drawer { backdrop-filter:blur(16px); }
.control-row input[type=range] { accent-color:#38bdf8; }

"""


ETA_CSS = r"""
.eta-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(180px,1fr)); gap:10px; }
.eta-card {
  padding:12px 14px; border:1px solid var(--line); border-radius:14px;
  background:linear-gradient(160deg,rgba(15,23,42,.75),rgba(8,14,26,.55));
  box-shadow:inset 0 1px 0 rgba(255,255,255,.035);
}
.eta-card .k { font-family:var(--mono); font-size:9px; letter-spacing:.13em; text-transform:uppercase; color:var(--muted); }
.eta-card .v { margin-top:3px; font-size:22px; font-weight:800; letter-spacing:-.03em; color:#f8fafc; font-variant-numeric:tabular-nums; }
.eta-card .bar { height:4px; margin:9px 0 7px; border-radius:999px; background:#1e293b; overflow:hidden; }
.eta-card .bar i { display:block; height:100%; border-radius:999px; background:linear-gradient(90deg,#38bdf8,#a78bfa); transition:width .45s ease; }
.eta-card .s { font-size:10px; line-height:1.5; color:var(--dim); }

"""


QUALITY_CSS = r"""
.quality-cats { display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:8px; margin:12px 0 16px; }
.quality-cat {
  padding:10px 12px; border:1px solid var(--line); border-radius:11px;
  background:linear-gradient(160deg,rgba(15,23,42,.7),rgba(8,14,26,.5));
  box-shadow:inset 0 1px 0 rgba(255,255,255,.03);
}
.qc-head { display:flex; align-items:baseline; justify-content:space-between; gap:10px; font-family:var(--mono); font-size:9px; letter-spacing:.08em; text-transform:uppercase; color:var(--muted); }
.qc-head span:last-child { color:#f8fafc; font-weight:700; }
.qc-head small { color:var(--dim); font-size:8px; font-weight:400; }
.qc-bar { height:5px; margin-top:7px; border-radius:999px; background:#1e293b; overflow:hidden; }
.qc-bar i { display:block; height:100%; border-radius:999px; transition:width .45s ease; }
.semantic-wrong td { background:rgba(251,113,133,.045) !important; }
.semantic-counts { display:flex; flex-wrap:wrap; gap:7px; margin:-4px 0 14px; }
.wrong-count { display:inline-block; margin-top:3px; font-family:var(--mono); font-size:8px; color:#fda4af; white-space:nowrap; }
.semantic-section-title { margin:16px 0 8px !important; color:#fda4af !important; font-size:11px !important; letter-spacing:.08em; text-transform:uppercase; }
.semantic-all-good { padding:11px 13px; border:1px solid rgba(74,222,128,.28); border-radius:10px; background:rgba(34,197,94,.07); color:#86efac; font-size:12px; }
.semantic-correct-details { margin:12px 0 4px; border:1px solid rgba(148,163,184,.14); border-radius:10px; padding:9px 11px; background:rgba(2,6,23,.28); }
.semantic-correct-details summary { cursor:pointer; color:#7dd3fc; font-family:var(--mono); font-size:9px; letter-spacing:.08em; text-transform:uppercase; }
.semantic-correct-details[open] summary { margin-bottom:8px; }

"""


PROLOG_CSS = r"""
.prolog-switch { display:flex; align-items:center; gap:8px; flex-wrap:wrap; margin-bottom:14px; padding-bottom:12px; border-bottom:1px solid var(--line); }
.prolog-mode-btn { border:1px solid var(--line-2); background:rgba(2,6,23,.45); color:#94a3b8; border-radius:999px; padding:8px 14px; font:inherit; font-size:12px; font-weight:700; cursor:pointer; }
.prolog-mode-btn:hover { color:#f8fafc; border-color:rgba(56,189,248,.4); }
.prolog-mode-btn.active { color:#04111f; border-color:transparent; background:linear-gradient(135deg,#5eead4,#38bdf8 55%,#818cf8); box-shadow:0 8px 22px rgba(56,189,248,.18); }
.prolog-view[hidden] { display:none; }
.prolog-controls { display:flex; flex-wrap:wrap; align-items:end; gap:10px; margin:12px 0; }
.prolog-controls label { display:flex; flex-direction:column; gap:4px; font-family:var(--mono); font-size:8.5px; letter-spacing:.08em; text-transform:uppercase; color:var(--muted); }
.prolog-controls input, .prolog-controls select { min-width:84px; padding:8px 10px; border-radius:9px; border:1px solid var(--line-2); background:rgba(2,6,23,.75); color:#e2e8f0; font:inherit; }
.prolog-controls input[type=text] { min-width:230px; }
.prolog-code { white-space:pre-wrap; word-break:break-word; background:#020617; border:1px solid #1e293b; border-radius:10px; padding:11px; font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:10.5px; line-height:1.55; color:#cbd5e1; max-height:360px; overflow:auto; }
.prolog-grid { display:grid; grid-template-columns:minmax(0,1.15fr) minmax(0,.85fr); gap:14px; margin-top:12px; align-items:start; }
.prolog-card { border:1px solid rgba(148,163,184,.15); border-radius:13px; background:linear-gradient(165deg,rgba(15,23,42,.82),rgba(8,14,26,.6)); padding:13px; min-width:0; }
.prolog-card h3 { margin-top:0 !important; }
.prolog-badge-ok { color:#86efac; border-color:rgba(74,222,128,.35); background:rgba(34,197,94,.08); }
.prolog-badge-bad { color:#fda4af; border-color:rgba(251,113,133,.35); background:rgba(244,63,94,.08); }
.prolog-answer { font-family:ui-monospace,SFMono-Regular,Menlo,monospace; color:#86efac; }
.prolog-loading { display:flex; align-items:center; gap:9px; color:var(--muted); font-size:12px; padding:14px 0; }
.prolog-generated-card { border:1px solid rgba(56,189,248,.18); border-radius:11px; padding:11px; margin-top:10px; background:rgba(2,6,23,.35); }
.prolog-generated-head { display:flex; justify-content:space-between; gap:10px; flex-wrap:wrap; align-items:center; margin-bottom:7px; font-family:var(--mono); font-size:9px; color:#7dd3fc; }
@media (max-width: 980px) { .prolog-grid { grid-template-columns:1fr; } }
"""

PROLOG_HTML = r"""
<div class="panel" id="prolog-panel">
  <div class="prolog-switch" role="tablist" aria-label="Analysis mode">
    <button id="prolog-mode-graph" class="prolog-mode-btn" role="tab" aria-selected="false">Graph-theoretic investigation</button>
    <button id="prolog-mode-prolog" class="prolog-mode-btn active" role="tab" aria-selected="true">Prolog</button>
    <span id="prolog-mode-badge" class="atlas-badge">mode: Prolog</span>
  </div>
  <div id="prolog-view-graph" class="prolog-view" hidden>
    <div class="grid-intro">
      <b>Graph-theoretic investigation.</b> The ontology is treated as a directed graph: nodes are concepts, edges are parent relations, and graph-theoretic views inspect adjacency matrices, distances, neighbourhoods and spectra inside the model. Use this switch to move to Prolog, where the same graph becomes executable logic (facts + rules). Any generated program is a valid, logically consistent Prolog program; queries are executed by the built-in definite-clause interpreter to obtain exact Prolog answers.
    </div>
    <div id="prolog-graph-summary" class="atlas-human" style="margin:12px 0"></div>
    <div style="display:flex; gap:10px; flex-wrap:wrap">
      <button id="prolog-open-atlas" class="ghost small">Open full graph-theoretic lab (Latent Atlas)</button>
      <button id="prolog-switch-to-prolog" class="primary small">Switch to Prolog</button>
    </div>
  </div>
  <div id="prolog-view-prolog" class="prolog-view">
    <div class="grid-intro">
      <b>Prolog mode.</b> Facts are <code>kante(a, b).</code> with simple atom names (a, b, c, …); the rules define direct and transitive reachability with <code>pfad(X, Y)</code> / <code>pfad(X, Z)</code>. Programs are generated as acyclic graphs, validated for syntax, safe rules and logical consistency, and executed for real: a query like <code>?- pfad(a, e).</code> returns <code>true.</code> or <code>false.</code>, and variable queries return all bindings. The language model predicts the answer tokens; the exact answer always comes from Prolog execution, never from the model. Long chains probe long-horizon deductive reasoning (compare arXiv:2610.11592); next-token prediction is treated as proof extension modus ponens (compare arXiv:2608.08145).
    </div>
    <div id="prolog-static-note" class="atlas-note warn" hidden>Static report: showing the saved Prolog program, dictionary and executed answers. Live generation, custom queries and model-prediction refresh require the live dashboard.</div>
    <div class="prolog-controls">
      <label>count <input id="prolog-count" type="number" min="1" max="20" step="1" value="3"></label>
      <label>seed <input id="prolog-seed" type="number" value="1337"></label>
      <label>reasoning depth <input id="prolog-depth" type="number" min="1" max="22" step="1" value="4"></label>
      <label>query (optional) <input id="prolog-query" type="text" placeholder="pfad(a, e)"></label>
      <button id="prolog-run" class="primary">Generate &amp; execute</button>
      <span id="prolog-status" class="muted">ready</span>
    </div>
    <div id="prolog-results"><div class="muted">Loading Prolog bundle …</div></div>
  </div>
</div>
"""

PROLOG_JS = r"""
let PROLOG_DATA = window.__PROLOG_DATA__ || null;
const PROLOG_STATIC = !!window.__PROLOG_STATIC__;
const PROLOG_INITIAL_MODE = window.__PROLOG_MODE__ ? 'prolog' : 'graph';
function prologEsc(value) {
  return String(value == null ? '' : value).replace(/[&<>"']/g, ch => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
  }[ch]));
}
function prologSetMode(mode) {
  const graphView = document.getElementById('prolog-view-graph');
  const prologView = document.getElementById('prolog-view-prolog');
  const graphBtn = document.getElementById('prolog-mode-graph');
  const prologBtn = document.getElementById('prolog-mode-prolog');
  const badge = document.getElementById('prolog-mode-badge');
  if (!graphView || !prologView) return;
  graphView.hidden = mode !== 'graph';
  prologView.hidden = mode !== 'prolog';
  if (graphBtn) { graphBtn.classList.toggle('active', mode === 'graph'); graphBtn.setAttribute('aria-selected', mode === 'graph' ? 'true' : 'false'); }
  if (prologBtn) { prologBtn.classList.toggle('active', mode === 'prolog'); prologBtn.setAttribute('aria-selected', mode === 'prolog' ? 'true' : 'false'); }
  if (badge) badge.textContent = 'mode: ' + (mode === 'graph' ? 'graph-theoretic investigation' : 'Prolog');
}
function prologSummaryCards(data) {
  const summary = (data && data.summary) || {};
  const generated = (data && data.generated) || [];
  const sourceAnswers = (data && data.source_answers) || [];
  const cards = [
    ['programs in corpus', summary.program_count != null ? summary.program_count : '—'],
    ['examples', summary.example_count != null ? summary.example_count : sourceAnswers.length],
    ['logically consistent', summary.consistent === false ? 'no' : 'yes'],
    ['max depth', summary.max_depth != null ? summary.max_depth : '—'],
    ['generated now', generated.length],
    ['engine', summary.engine || (data && data.engine) || 'builtin Prolog subset']
  ];
  return '<div class="atlas-metrics">' + cards.map(item =>
    '<div class="atlas-metric"><div class="k">' + prologEsc(item[0]) + '</div><div class="v">' + prologEsc(item[1]) + '</div></div>'
  ).join('') + '</div>';
}
function prologAnswerTable(answers, title) {
  const rows = (answers || []).map(item => {
    const consistency = item.valid === false ? 'error' : '';
    return '<tr class="' + (item.valid === false ? 'semantic-wrong' : '') + '">' +
      '<td><code>' + prologEsc(item.query || item.query_text || '') + '</code></td>' +
      '<td class="prolog-answer">' + prologEsc(item.answer || item.expected || 'error.') + '</td>' +
      '<td><span class="atlas-badge">' + prologEsc(item.category || 'query') + '</span></td>' +
      '<td class="num">' + prologEsc(item.steps != null ? item.steps : '—') + '</td>' +
      '<td>' + (item.valid === false ? '<span class="badge bad">invalid</span>' : '<span class="badge ok">executed</span>') + '</td></tr>';
  }).join('');
  return '<div class="prolog-card"><h3>' + prologEsc(title || 'executed Prolog answers') + '</h3>' +
    '<div style="overflow:auto"><table class="data"><thead><tr><th>query</th><th>Prolog answer</th><th>category</th><th>steps</th><th>status</th></tr></thead><tbody>' +
    (rows || '<tr><td colspan="5" class="muted">no queries yet</td></tr>') + '</tbody></table></div></div>';
}
function prologPredictionTable(predictions) {
  if (!predictions || !predictions.length) return '';
  const rows = predictions.map(item =>
    '<tr class="' + (item.correct ? '' : 'semantic-wrong') + '">' +
    '<td><code>' + prologEsc(item.query || '') + '</code></td>' +
    '<td class="prolog-answer">' + prologEsc(item.expected || '') + '</td>' +
    '<td><code>' + prologEsc(String(item.prediction || '').trim() || '—') + '</code></td>' +
    '<td>' + (item.correct ? '<span class="badge ok">correct</span>' : '<span class="badge bad">wrong</span>') + '</td></tr>'
  ).join('');
  return '<div class="prolog-card"><h3>Prolog execution vs model next-token prediction</h3>' +
    '<div class="atlas-caption">Ground truth is the executed Prolog answer. The model only generates tokens after the query; a match means next-token prediction follows the logical output.</div>' +
    '<div style="overflow:auto"><table class="data"><thead><tr><th>query</th><th>Prolog answer</th><th>model prediction</th><th>result</th></tr></thead><tbody>' + rows + '</tbody></table></div></div>';
}
function renderPrologGraph(data) {
  const host = document.getElementById('prolog-graph-summary');
  if (!host) return;
  const summary = (data && data.summary) || {};
  const source = (data && data.source_program) || '';
  const facts = (source.match(/^kante\([^)]*\)\./gm) || []);
  const atoms = new Set();
  facts.forEach(line => {
    const match = line.match(/kante\(([^,]+),\s*([^)]+)\)/);
    if (match) { atoms.add(match[1].trim()); atoms.add(match[2].trim()); }
  });
  const dictionary = (data && (data.source_dictionary || summary.dictionary)) || {};
  const map = dictionary.atoms || {};
  const mapRows = Object.keys(map).slice(0, 12).map(atom =>
    '<span class="atlas-badge">' + prologEsc(atom) + ' → ' + prologEsc(map[atom]) + '</span>'
  ).join(' ');
  host.innerHTML =
    '<div class="atlas-metrics">' +
      '<div class="atlas-metric"><div class="k">graph nodes</div><div class="v">' + atoms.size + '</div></div>' +
      '<div class="atlas-metric"><div class="k">directed edges</div><div class="v">' + facts.length + '</div></div>' +
      '<div class="atlas-metric"><div class="k">transitive rule</div><div class="v">pfad/2</div><div class="s">recursive reachability</div></div>' +
      '<div class="atlas-metric"><div class="k">Prolog consistent</div><div class="v">' + (summary.consistent === false ? 'no' : 'yes') + '</div></div>' +
    '</div>' +
    '<div class="grid-compare-note">The graph-theoretic view studies the ontology as a graph (adjacency, distances, kNN, spectrum). The Prolog view turns the same acyclic edge relation into executable Horn clauses. Click “Switch to Prolog” or the Prolog button above to execute queries and compare them with model predictions.</div>' +
    (mapRows ? '<div style="margin-top:10px">dictionary: ' + mapRows + '</div>' : '');
}
function renderPrologBundle(data) {
  const host = document.getElementById('prolog-results');
  if (!host) return;
  if (!data) {
    host.innerHTML = '<div class="atlas-empty">No Prolog context or ontology sidecar available for this data file.</div>';
    return;
  }
  if (data.error) {
    host.innerHTML = '<div class="grid-empty">' + prologEsc(data.error) + '</div>';
    return;
  }
  if (data.custom && data.result) {
    host.innerHTML = prologSummaryCards(data) +
      prologAnswerTable([data.result], 'custom query execution') +
      '<div class="prolog-card"><h3>program</h3><pre class="prolog-code">' + prologEsc(data.program || '') + '</pre></div>';
    return;
  }
  const summary = data.summary || {};
  const consistency = data.source_consistency || {};
  const dictionary = data.source_dictionary || summary.dictionary || {};
  const sourceProgram = data.source_program || '';
  const sourceCard = '<div class="prolog-card"><h3>source program</h3>' +
    '<div style="margin-bottom:7px"><span class="atlas-badge ' + (consistency.ok === false ? 'prolog-badge-bad' : 'prolog-badge-ok') + '">' +
    (consistency.ok === false ? 'inconsistent' : 'valid · logically consistent') + '</span> ' +
    '<span class="atlas-badge">acyclic: ' + (consistency.acyclic === false ? 'no' : 'yes') + '</span></div>' +
    (sourceProgram ? '<pre class="prolog-code">' + prologEsc(sourceProgram) + '</pre>' : '<div class="muted">no source program</div>') +
    '</div>';
  const dictCard = '<div class="prolog-card"><h3>dictionary</h3>' +
    '<div class="atlas-caption">Predicates, rules and the atom → concept mapping used by this program (simple names a, b, c, …).</div>' +
    '<pre class="prolog-code">' + prologEsc(JSON.stringify(dictionary, null, 2)) + '</pre></div>';
  const generated = (data.generated || []).map(item => {
    const cons = item.consistency || {};
    const rows = (item.answers || []).map(ans =>
      '<tr><td><code>' + prologEsc(ans.query || '') + '</code></td><td class="prolog-answer">' + prologEsc(ans.answer || ans.expected || '') + '</td><td><span class="atlas-badge">' + prologEsc(ans.category || '') + '</span></td></tr>'
    ).join('');
    return '<div class="prolog-generated-card">' +
      '<div class="prolog-generated-head"><span>program ' + prologEsc(item.id) + ' · seed ' + prologEsc(item.seed) + ' · depth ' + prologEsc(item.depth) + '</span>' +
      '<span class="atlas-badge ' + (cons.ok === false ? 'prolog-badge-bad' : 'prolog-badge-ok') + '">' + (cons.ok === false ? 'inconsistent' : 'consistent') + '</span></div>' +
      '<pre class="prolog-code">' + prologEsc(item.program || '') + '</pre>' +
      '<div style="overflow:auto;margin-top:8px"><table class="data"><thead><tr><th>query</th><th>Prolog answer</th><th>category</th></tr></thead><tbody>' +
      (rows || '<tr><td colspan="3" class="muted">no answers</td></tr>') + '</tbody></table></div></div>';
  }).join('');
  const generatedCard = '<div class="prolog-card" style="grid-column:1/-1"><h3>generated programs &amp; executed answers</h3>' +
    '<div class="atlas-caption">Every program is freshly generated for the requested seed and depth, validated (acyclic facts, safe rules, no contradictions) and executed.</div>' +
    (generated || '<div class="muted">Press “Generate &amp; execute” to create fresh valid Prolog programs and answer their queries.</div>') + '</div>';
  host.innerHTML = prologSummaryCards(data) +
    prologPredictionTable(data.predictions) +
    '<div class="prolog-grid">' + sourceCard + dictCard + '</div>' +
    prologAnswerTable(data.source_answers, 'executed answers for source program') +
    generatedCard;
}
async function runPrologBundle() {
  if (PROLOG_STATIC) return;
  const status = document.getElementById('prolog-status');
  const button = document.getElementById('prolog-run');
  const host = document.getElementById('prolog-results');
  const count = (document.getElementById('prolog-count') || {}).value || '3';
  const seed = (document.getElementById('prolog-seed') || {}).value || '1337';
  const depth = (document.getElementById('prolog-depth') || {}).value || '4';
  const query = (document.getElementById('prolog-query') || {}).value || '';
  if (host) host.innerHTML = '<div class="prolog-loading"><span class="atlas-spinner"></span> generating and executing Prolog programs …</div>';
  if (button) { button.disabled = true; button.textContent = 'Executing …'; }
  if (status) status.textContent = 'generating and executing …';
  try {
    const params = 'count=' + encodeURIComponent(count) +
      '&seed=' + encodeURIComponent(seed) +
      '&depth=' + encodeURIComponent(depth) +
      (query ? '&query=' + encodeURIComponent(query) : '');
    const res = await fetch('/prolog?' + params, { cache: 'no-store' });
    const data = await res.json();
    PROLOG_DATA = data;
    renderPrologBundle(data);
    renderPrologGraph(data);
    if (status) status.textContent = data.error ? data.error : 'executed · ' + new Date().toLocaleTimeString();
  } catch (err) {
    if (host) host.innerHTML = '<div class="grid-empty">' + prologEsc(err.message) + '</div>';
    if (status) status.textContent = 'Prolog execution failed';
  } finally {
    if (button) { button.disabled = false; button.textContent = 'Generate & execute'; }
  }
}
function initPrologPanel() {
  if (window.__prologPanelInit) return;
  window.__prologPanelInit = true;
  const graphBtn = document.getElementById('prolog-mode-graph');
  const prologBtn = document.getElementById('prolog-mode-prolog');
  const switchBtn = document.getElementById('prolog-switch-to-prolog');
  const openAtlas = document.getElementById('prolog-open-atlas');
  if (graphBtn) graphBtn.addEventListener('click', () => prologSetMode('graph'));
  if (prologBtn) prologBtn.addEventListener('click', () => prologSetMode('prolog'));
  if (switchBtn) switchBtn.addEventListener('click', () => prologSetMode('prolog'));
  if (openAtlas) openAtlas.addEventListener('click', () => {
    if (window.applyRoute) applyRoute('atlas', 'world', true);
    else window.location.hash = '#atlas/world';
  });
  const runBtn = document.getElementById('prolog-run');
  if (runBtn) runBtn.addEventListener('click', runPrologBundle);
  if (PROLOG_STATIC) {
    const note = document.getElementById('prolog-static-note');
    if (note) note.hidden = false;
    const controls = document.querySelectorAll('#prolog-view-prolog input, #prolog-view-prolog button');
    controls.forEach(el => { el.disabled = true; });
    const status = document.getElementById('prolog-status');
    if (status) status.textContent = 'static snapshot';
  }
  prologSetMode(PROLOG_INITIAL_MODE);
  renderPrologGraph(PROLOG_DATA);
  if (PROLOG_DATA) renderPrologBundle(PROLOG_DATA);
  else {
    const host = document.getElementById('prolog-results');
    if (host) host.innerHTML = '<div class="atlas-empty">No Prolog data embedded in this report.</div>';
  }
}
if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', initPrologPanel);
else initPrologPanel();
setTimeout(initPrologPanel, 60);
"""


def _web_page(
    sections: Dict[str, str],
    live: bool,
    static: bool = False,
    atlas_data: Optional[Dict[str, Any]] = None,
    server_guid: Optional[str] = None,
    prolog_data: Optional[Dict[str, Any]] = None,
    prolog_mode: bool = False,
) -> str:
    def sec(section_id: str) -> str:
        return sections.get(section_id, "")

    def tab(tab_id: str, label: str, active: bool = False) -> str:
        cls = "tab-button active" if active else "tab-button"
        return f'<button class="{cls}" data-tab="{tab_id}">{label}</button>'

    monitor = tab("overview", "Overview", True)
    if not static:
        monitor += tab("playground", "Playground") + tab("control", "Control")
    model_group = tab("model", "Model") + tab("plots", "Plots") + tab("config", "Config")
    data_group = tab("semantic", "Semantic") + tab("examples", "Examples")
    if not static:
        data_group += tab("random", "Random tests")
    data_group += tab("saved", "Saved")
    interpret_group = tab("atlas", "Latent Atlas")
    interpret_group += tab("braids", "Braid analysis")
    interpret_group += tab("prolog", "Prolog")
    if not static:
        interpret_group += tab("grid", "Grid topology") + tab("milestones", "Milestones")

    nav = (
        '<nav class="nav">'
        '<div class="nav-group"><div class="nav-label">Monitor</div>' + monitor + '</div>'
        '<div class="nav-group"><div class="nav-label">Model</div>' + model_group + '</div>'
        '<div class="nav-group"><div class="nav-label">Interpret</div>' + interpret_group + '</div>'
        '<div class="nav-group"><div class="nav-label">Data</div>' + data_group + '</div>'
        '</nav>'
    )

    refresh_controls = (
        '' if static else
        '<div class="topbar-actions"><button id="refresh-button" class="primary small">Update now</button>'
        '<button id="pause-button" class="ghost small">Pause</button>'
        '<button id="save-milestone-button" class="ghost small">Save milestone</button>'
        '<button id="git-pull-button" class="ghost small">Git pull</button>'
        '<span id="refresh-status" class="muted"></span></div>'
    )

    sidebar = (
        '<aside class="sidebar">'
        '<div class="brand"><div class="logo-mark">w</div>'
        '<div><div class="logo">worldllm</div>'
        '<div class="brand-sub">live world model</div></div></div>'
        '<div class="global-search sidebar-search"><input id="global-search" type="search" placeholder="Search everything…  Ctrl+K" autocomplete="off"><div id="global-search-results" class="search-results"></div></div>'
        f'<div class="sidebar-plot" title="Open Plots"><div id="mini_plot">{sec("mini_plot")}</div></div>'
        + nav
        + '<div class="sidebar-footer"><div class="muted">'
        'Updates live without reload. Use Update now for fresh examples and semantic checks.'
        f'</div><div class="build-tag">build {CODE_VERSION}' + (f' · instance {server_guid[:8]}' if server_guid else '') + '</div></div>'
        '</aside>'
    )

    topbar = (
        '<header class="topbar">'
        f'<div id="header" class="topline">{sec("header")}</div>'
        f'<div id="topstats">{sec("topstats")}</div>'
        + refresh_controls
        + '</header>'
    )

    panes = (
        '<main class="content">'
        '<section class="tab-pane active" id="pane-overview">'
        '<div class="page-head"><h1>Overview</h1><p>The current state of the world model at a glance.</p></div>'
        f'<div class="panel" style="margin-bottom:16px"><h2>schedule · ETA</h2><div id="eta">{sec("eta")}</div></div>'
        '<div class="overview-grid">'
        f'<div class="panel panel-health"><div id="health">{sec("health")}</div></div>'
        f'<div class="panel panel-ring"><div id="quality">{sec("quality")}</div></div>'
        f'<div class="panel panel-metrics"><h2>metrics</h2><div id="cards">{sec("cards")}</div></div>'
        '</div>'
        '</section>'
        + ('' if static else (
            '<section class="tab-pane" id="pane-control">'
            '<div class="page-head"><h1>Training control</h1><p>Pause training, save milestones, and cap CPU / memory. GPU training is used automatically when PyTorch + CUDA/MPS are available; GPU caps are not exposed.</p></div>'
            + CONTROL_HTML +
            '</section>'
        )) +
        '<section class="tab-pane" id="pane-model">'
        '<div class="page-head"><h1>Model</h1><p>Architecture, parameter counts and every layer setting.</p></div>'
        f'<div class="panel"><h2>model summary</h2><div id="model_summary">{sec("model_summary")}</div></div>'
        '</section>'
        '<section class="tab-pane" id="pane-plots">'
        '<div class="page-head"><h1>Plots</h1><p>Loss, learning rate and semantic accuracy over time.</p></div>'
        '<div class="plot-grid">'
        f'<div class="panel"><h2>loss</h2><div id="loss_plot">{sec("loss_plot")}</div></div>'
        f'<div class="panel"><h2>learning rate</h2><div id="lr_plot">{sec("lr_plot")}</div></div>'
        '</div>'
        f'<div class="panel"><h2>milestones</h2><div id="milestones">{sec("milestones")}</div></div>'
        f'<div class="panel"><h2>semantic accuracy</h2><div id="semantic_plot">{sec("semantic_plot")}</div></div>'
        '</section>'
        '<section class="tab-pane" id="pane-semantic">'
        '<div class="page-head"><h1>Semantic checks</h1><p>Every test prompt, prediction and result.</p></div>'
        f'<div class="panel"><div id="semantic">{sec("semantic")}</div></div>'
        '</section>'
        '<section class="tab-pane" id="pane-examples">'
        '<div class="page-head"><h1>Examples</h1><p>Live generated examples with clause-by-clause checks.</p></div>'
        f'<div class="panel"><div id="examples">{sec("examples")}</div></div>'
        '</section>'
        + ('' if static else f'<section class="tab-pane" id="pane-random"><div class="page-head"><h1>Random ontology tests</h1><p>Generate fresh graph-true sequences and test the model against the ontology.</p></div>{RANDOM_HTML}</section>')
        + '<section class="tab-pane" id="pane-saved">'
        '<div class="page-head"><h1>Saved results</h1><p>Named predictions saved from the Playground.</p></div>'
        f'<div class="panel"><div id="saved">{sec("saved")}</div></div>'
        '</section>'
        + ('' if static else (
            '<section class="tab-pane" id="pane-milestones">'
            '<div class="page-head"><h1>Milestones</h1><p>Automatic and manual snapshots: big picture, topology, weight/activation distributions, homomorphism evidence and milestone testing.</p></div>'
            + MILESTONES_HTML +
            '</section>'
        )) +
        '<section class="tab-pane" id="pane-config">'
        '<div class="page-head"><h1>Configuration</h1><p>Full model and training hyperparameters.</p></div>'
        f'<div class="panel"><div id="config">{sec("config")}</div></div>'
        '</section>'
        '<section class="tab-pane" id="pane-atlas">'
        '<div class="page-head"><h1>Latent Atlas</h1><p>How the generated ontology is written into the residual stream — measured, drawn, and downloadable.</p></div>'
        + ATLAS_HTML +
        '</section>'
        + f'<section class="tab-pane" id="pane-braids"><div class="page-head"><h1>Braid analysis</h1><p>Tokens as strands moving through residual space, with layer as time.</p></div>{BRAID_HTML}</section>'
        + f'<section class="tab-pane" id="pane-prolog"><div class="page-head"><h1>Prolog logic</h1><p>Switch from graph-theoretic investigation to valid, consistent Prolog programs — executed and predicted.</p></div>{PROLOG_HTML}</section>'
        + ('' if static else f'<section class="tab-pane" id="pane-grid"><div class="page-head"><h1>Grid topology</h1><p>Push a regular residual grid through selected blocks and inspect the topology that comes out.</p></div>{GRID_HTML}</section>')
        + ('' if static else f'<section class="tab-pane" id="pane-playground"><div class="page-head"><h1>Playground</h1><p>Try your own prompt against the live model snapshot.</p></div>{PLAYGROUND_HTML}</section>')
        + '</main>'
    )

    scripts = f"<script>window.__WORLLM_VERSION__ = {json.dumps(CODE_VERSION)}; window.__WORLLM_SERVER_GUID__ = {json.dumps(server_guid or '')}; window.__PROLOG_MODE__ = {json.dumps(bool(prolog_mode))}; window.__PROLOG_STATIC__ = {json.dumps(bool(static))};</script>"
    if prolog_data is not None:
        scripts += "<script>window.__PROLOG_DATA__ = " + json.dumps(prolog_data, ensure_ascii=True) + ";</script>"
    scripts += f"<script>{TABS_JS}</script>"
    scripts += f"<script>{SEARCH_JS}</script>"
    scripts += f"<script>{CHART_JS}</script>"
    if not static:
        scripts += f"<script>{WEB_JS}</script>"
    if atlas_data is not None:
        scripts += "<script>window.__ATLAS_DATA__ = " + json.dumps(atlas_data, ensure_ascii=True) + ";</script>"
    scripts += f"<script>{ATLAS_JS}</script>"
    scripts += f"<script>{BRAID_JS}</script>"
    scripts += f"<script>{PROLOG_JS}</script>"
    if not static:
        scripts += f"<script>{PLAYGROUND_JS}</script>"
        scripts += f"<script>{CONTROL_JS}</script>"
        scripts += f"<script>{GIT_JS}</script>"
        scripts += f"<script>{GRID_JS}</script>"
        scripts += f"<script>{RANDOM_JS}</script>"
        scripts += f"<script>{MILESTONES_JS}</script>"
    return (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        "<link rel='stylesheet' href='https://cdn.jsdelivr.net/npm/katex@0.16.9/dist/katex.min.css'>"
        "<script defer src='https://cdn.jsdelivr.net/npm/katex@0.16.9/dist/katex.min.js'></script>"
        f"<title>{'worldllm report' if static else 'worldllm live'}</title>"
        f"<style>{WEB_CSS}{ATLAS_CSS}{EXTRA_CSS}{POLISH_CSS}{ETA_CSS}{QUALITY_CSS}{BRAID_CSS}{GIT_CSS}{PROLOG_CSS}</style></head><body>"
        '<div class="app">'
        + sidebar
        + '<div class="main">'
        + topbar
        + panes
        + '</div></div>'
        + '<div id="git-pull-overlay" class="git-pull-overlay" hidden>'
          '<div class="git-pull-box">'
          '<div class="git-pull-title-row"><span id="git-pull-spinner" class="git-spinner"></span><b id="git-pull-title">Git pull</b></div>'
          '<div id="git-pull-message" class="git-pull-message"></div>'
          '<pre id="git-pull-output" class="git-pull-output"></pre>'
          '<div class="git-pull-actions"><button id="git-pull-close" class="ghost small">Close</button></div>'
          '</div></div>'
        + scripts
        + "</body></html>"
    )

def _public_ip(timeout: float = 2.5) -> Optional[str]:
    endpoints = (
        "https://api.ipify.org",
        "https://ifconfig.me/ip",
        "https://icanhazip.com",
    )
    for endpoint in endpoints:
        try:
            with urllib.request.urlopen(endpoint, timeout=timeout) as response:
                value = response.read(64).decode("utf-8", errors="ignore").strip()
            if value and len(value) <= 45 and " " not in value:
                return value
        except Exception:
            continue
    return None


def _local_lan_urls(port: int) -> List[str]:
    urls = set()
    try:
        hostname = socket.gethostname()
        for info in socket.getaddrinfo(hostname, None, socket.AF_INET):
            ip = info[4][0]
            if ip and not ip.startswith("127."):
                urls.add(f"http://{ip}:{port}/")
    except Exception:
        pass
    try:
        for ip in socket.gethostbyname_ex(socket.gethostname())[2]:
            if ip and not ip.startswith("127."):
                urls.add(f"http://{ip}:{port}/")
    except Exception:
        pass
    return sorted(urls)


class _QuietThreadingHTTPServer(ThreadingHTTPServer):
    """Threading server that does not spam tracebacks for client disconnects."""

    daemon_threads = True

    def handle_error(self, request, client_address) -> None:
        exc = sys.exc_info()[1]
        if isinstance(exc, (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)):
            return
        super().handle_error(request, client_address)


class LiveWebDashboard:
    def __init__(
        self,
        run_id: str,
        run_dir: pathlib.Path,
        data_path: pathlib.Path,
        model_config: ModelConfig,
        train_config: TrainConfig,
        tokenizer: WordTokenizer,
        params: Dict[str, np.ndarray],
    ):
        self.run_id = run_id
        self.run_dir = run_dir
        self.data_path = data_path
        self.model_config = model_config
        self.train_config = train_config
        self.tokenizer = tokenizer
        self.params = params
        self.params_snapshot = {key: value.copy() for key, value in params.items()}
        self.prolog_context = None
        if getattr(train_config, "prolog", False) or prolog_world.is_prolog_path(data_path):
            self.prolog_context = prolog_world.load_prolog_context(data_path)
        self.semantic_context = (
            None if self.prolog_context is not None else build_semantic_context(data_path)
        )
        self._state: Dict[str, Any] = {}
        self._manual_examples = None
        self._manual_examples_step = None
        self._manual_semantic = None
        self._manual_semantic_step = None
        self._atlas_cache: Optional[Dict[str, Any]] = None
        self._atlas_step: Optional[int] = None
        self.training_thread_id = threading.get_native_id()
        self.control: Dict[str, Any] = {
            "paused": False,
            "cpu_percent": 100,
            "mem_percent": 100,
            "gpu_percent": None,
            "resources": resource_status(),
        }
        self.saved_path = run_dir / "saved_predictions.jsonl"
        self.saved_predictions = self._load_saved_predictions()
        self._lock = threading.RLock()
        self._sections: Dict[str, str] = {}
        self._live = True
        self._updated = now()
        self._ready = False
        self._server_verified = False
        self.server_guid = uuid.uuid4().hex
        self.reload_requested = False
        self.reload_version: Optional[str] = None
        self.server: Optional[ThreadingHTTPServer] = None
        self.port: Optional[int] = None
        self.url: Optional[str] = None
        self.host: str = "0.0.0.0"
        self.lan_urls: List[str] = []
        self.public_url: Optional[str] = None

    def update(self, **state: Any) -> None:
        full = {
            "run_id": self.run_id,
            "data": self.data_path.name,
            "tokenizer": self.tokenizer.mode,
            "model_config": self.model_config,
            "train_config": self.train_config,
            "params": self.params,
            "updated": now(),
            **state,
        }
        incoming_examples_step = full.get("examples_step")
        if self._manual_examples is not None and self._manual_examples_step is not None:
            if incoming_examples_step is None or self._manual_examples_step >= incoming_examples_step:
                full["examples"] = self._manual_examples
                full["examples_step"] = self._manual_examples_step
            else:
                self._manual_examples = None
                self._manual_examples_step = None
        incoming_semantic_step = full.get("semantic_step")
        if self._manual_semantic is not None and self._manual_semantic_step is not None:
            if incoming_semantic_step is None or self._manual_semantic_step >= incoming_semantic_step:
                full["semantic_results"] = self._manual_semantic
                full["semantic_step"] = self._manual_semantic_step
                correct = sum(1 for item in self._manual_semantic if len(item) > 3 and item[3])
                total = len(self._manual_semantic)
                accuracy = correct / total if total else 0.0
                full["semantic_accuracy"] = accuracy
                hist = list(full.get("semantic_hist", []))
                entry = (self._manual_semantic_step, accuracy, correct, total)
                hist = [item for item in hist if item[0] != self._manual_semantic_step] + [entry]
                hist.sort()
                full["semantic_hist"] = hist
            else:
                self._manual_semantic = None
                self._manual_semantic_step = None
        full["saved_predictions"] = list(self.saved_predictions)
        try:
            full["milestones"] = list_milestones(self.run_dir)
        except Exception:
            full["milestones"] = []
        sections = _web_sections(full)
        with self._lock:
            self._sections = sections
            self._state = full
            self._live = bool(full.get("live", True))
            self._updated = full["updated"]
            self._ready = True
            self.params_snapshot = {key: value.copy() for key, value in self.params.items()}
            self._persist_state(full)

    def _persist_state(self, state: Dict[str, Any]) -> None:
        try:
            payload = {
                "updated": state.get("updated", now()),
                "step": state.get("step"),
                "best_val": state.get("best_val"),
                "best_step": state.get("best_step"),
                "train_hist": list(state.get("train_hist", []) or []),
                "val_hist": list(state.get("val_hist", []) or []),
                "lr_hist": list(state.get("lr_hist", []) or []),
                "semantic_hist": list(state.get("semantic_hist", []) or []),
                "semantic_accuracy": state.get("semantic_accuracy"),
                "semantic_step": state.get("semantic_step"),
                "examples_step": state.get("examples_step"),
                "examples": list(state.get("examples", []) or []),
                "semantic_results": list(state.get("semantic_results", []) or []),
                "metrics": {
                    "latest_train": state.get("latest_train"),
                    "latest_val": state.get("latest_val"),
                    "latest_lr": state.get("latest_lr"),
                    "latest_grad": state.get("latest_grad"),
                    "latest_tok_s": state.get("latest_tok_s"),
                },
            }
            path = self.run_dir / "dashboard_state.json"
            tmp = path.with_suffix(path.suffix + ".tmp")
            tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            tmp.replace(path)
        except Exception:
            pass

    def request_reload(self, version: Optional[str] = None) -> None:
        with self._lock:
            self.reload_requested = True
            self.reload_version = version

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "sections": dict(self._sections),
                "live": self._live,
                "updated": self._updated,
                "version": CODE_VERSION,
                "ready": self._ready,
                "server_verified": self._server_verified,
                "server_guid": self.server_guid,
            }

    def _prolog_page_bundle(self) -> Optional[Dict[str, Any]]:
        try:
            context = self.prolog_context
            if context is None and self.semantic_context is not None and self.semantic_context.ontology is not None:
                program = prolog_world.program_from_ontology(self.semantic_context.ontology.nodes)
                queries = prolog_world.default_queries(program)
                answers = prolog_world.answer_program_queries(program, queries=queries)
                return {
                    "mode": "prolog",
                    "summary": {
                        "mode": "prolog",
                        "program_count": 1,
                        "example_count": len(answers),
                        "consistent": bool(program.get("consistency", {}).get("ok")),
                        "max_depth": program.get("depth", 0),
                        "engine": "builtin definite-clause Prolog subset",
                        "dictionary": program.get("dictionary", {}),
                    },
                    "source_program": program["program"],
                    "source_program_id": 0,
                    "source_dictionary": program.get("dictionary", {}),
                    "source_consistency": program.get("consistency", {}),
                    "source_answers": answers,
                    "generated": [],
                    "queries": [],
                    "engine": "builtin definite-clause Prolog subset",
                    "predictions": [],
                }
            if context is None:
                return None
            bundle = prolog_world.bundle_from_context(context, count=3, seed=1337, depth=4)
            bundle.setdefault("predictions", [])
            return bundle
        except Exception:
            return None

    def page_html(self) -> str:
        with self._lock:
            sections = dict(self._sections)
            live = self._live
        return _web_page(
            sections,
            live=live,
            static=False,
            server_guid=self.server_guid,
            prolog_data=self._prolog_page_bundle(),
            prolog_mode=bool(getattr(self.train_config, "prolog", False)),
        )

    def static_html(self) -> str:
        with self._lock:
            self.params_snapshot = {key: value.copy() for key, value in self.params.items()}
            self._atlas_cache = None
            self._atlas_step = None
            sections = dict(self._sections)
        try:
            atlas_data = self.atlas()
        except Exception:
            atlas_data = None
        return _web_page(
            sections,
            live=False,
            static=True,
            atlas_data=atlas_data,
            prolog_data=self._prolog_page_bundle(),
            prolog_mode=bool(getattr(self.train_config, "prolog", False)),
        )

    def _load_saved_predictions(self) -> List[Dict[str, Any]]:
        if not self.saved_path.exists():
            return []
        items: List[Dict[str, Any]] = []
        try:
            for line in self.saved_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    items.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        except Exception:
            return []
        return items

    def save_prediction(self, name: str, result: Dict[str, Any]) -> Dict[str, Any]:
        name = str(name).strip()[:80] or "unnamed"
        with self._lock:
            state = dict(self._state)
            step = state.get("step", 0)
        record = {
            "name": name,
            "saved_at": now(),
            "step": step,
            "prompt": str(result.get("prompt", "")),
            "continuation": str(result.get("continuation", "")),
            "words": int(result.get("words", 0)),
            "correct": bool(result.get("correct", False)),
            "summary": str(result.get("summary", "")),
            "clauses": result.get("clauses", []),
        }
        with self._lock:
            self.saved_path.parent.mkdir(parents=True, exist_ok=True)
            with self.saved_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=True) + "\n")
            self.saved_predictions.append(record)
            state = dict(self._state)
            state["saved_predictions"] = list(self.saved_predictions)
            try:
                state["milestones"] = list_milestones(self.run_dir)
            except Exception:
                state["milestones"] = []
            self._state = state
            self._sections = _web_sections(state)
            self._updated = now()
            self._persist_state(state)
            self.save_latest_snapshot()
            return self.snapshot()

    def refresh_current(self) -> Dict[str, Any]:
        with self._lock:
            state = dict(self._state)
            params = {key: value.copy() for key, value in self.params_snapshot.items()}
            config = self.model_config
            tokenizer = self.tokenizer
            context = self.semantic_context
            step = state.get("step", 0)
        if not state:
            return self.snapshot()
        prolog_context = self.prolog_context
        seed = int(time.time() * 1000) & 0x7FFFFFFF
        if prolog_context is not None:
            prompts = build_prolog_prompt_examples(
                prolog_context, max(1, self.train_config.sample_count)
            )
            examples = generate_prolog_examples(
                params,
                config,
                tokenizer,
                prolog_context,
                prompts,
                self.train_config.sample_max_words,
                self.train_config.sample_temperature,
                self.train_config.sample_top_k,
                seed,
            )
            quality_tests = build_prolog_quality_tests(
                prolog_context, self.train_config.quality_count
            )
            semantic_results, semantic_accuracy = run_prolog_semantic_check(
                params, config, tokenizer, prolog_context, seed=seed, tests=quality_tests
            )
        else:
            prompts = build_prompt_examples(
                context, max(1, self.train_config.sample_count)
            ) or DEFAULT_PROMPTS[: max(1, self.train_config.sample_count)]
            examples = generate_examples(
                params,
                config,
                tokenizer,
                prompts,
                self.train_config.sample_max_words,
                self.train_config.sample_temperature,
                self.train_config.sample_top_k,
                seed,
                context=context,
            )
            if context is not None:
                quality_tests = build_quality_tests(
                    context, self.train_config.quality_count
                )
                semantic_results, semantic_accuracy = run_semantic_check(
                    params, config, tokenizer, context, seed=seed, tests=quality_tests
                )
            else:
                semantic_results, semantic_accuracy = [], 0.0
        with self._lock:
            self._manual_examples = examples
            self._manual_examples_step = step
            self._manual_semantic = semantic_results
            self._manual_semantic_step = step
            state["examples"] = examples
            state["examples_step"] = step
            state["semantic_results"] = semantic_results
            state["semantic_accuracy"] = semantic_accuracy
            state["semantic_step"] = step
            correct = sum(1 for item in semantic_results if len(item) > 3 and item[3])
            total = len(semantic_results)
            entry = (step, semantic_accuracy, correct, total)
            hist = list(state.get("semantic_hist", []))
            hist = [item for item in hist if item[0] != step] + [entry]
            hist.sort()
            state["semantic_hist"] = hist
            state["saved_predictions"] = list(self.saved_predictions)
            self._state = state
            self._sections = _web_sections(state)
            self._updated = now()
        self._persist_state(state)
        self.save_latest_snapshot()
        return self.snapshot()

    def set_control(self, **payload: Any) -> Dict[str, Any]:
        with self._lock:
            if payload.get("paused") is not None:
                self.control["paused"] = bool(payload["paused"])
            if "cpu_percent" in payload and payload["cpu_percent"] is not None:
                percent = float(payload["cpu_percent"])
                result = apply_cpu_limit(percent, pid=self.training_thread_id)
                self.control["cpu_percent"] = percent
                self.control["cpu_result"] = result
            if "mem_percent" in payload and payload["mem_percent"] is not None:
                percent = float(payload["mem_percent"])
                result = apply_memory_limit(percent)
                self.control["mem_percent"] = percent
                self.control["mem_result"] = result
            if "gpu_percent" in payload:
                self.control["gpu_percent"] = payload["gpu_percent"]
            self.control["resources"] = resource_status(self.training_thread_id)
            self.control["urls"] = {
                "local": self.url,
                "lan": list(self.lan_urls or []),
                "public": self.public_url,
            }
            return dict(self.control)

    def save_manual_milestone(self, name: Optional[str] = None) -> Dict[str, Any]:
        with self._lock:
            state = dict(self._state)
            params = {key: value.copy() for key, value in self.params_snapshot.items()}
            model_config = self.model_config
            train_config = self.train_config
            tokenizer = self.tokenizer
            step = int(state.get("step", 0))
            examples = list(state.get("examples", []) or [])
            semantic_results = list(state.get("semantic_results", []) or [])
            metrics = {
                "step": step,
                "train_loss": state.get("latest_train"),
                "val_loss": state.get("latest_val"),
                "best_val": state.get("best_val"),
                "semantic_accuracy": state.get("semantic_accuracy"),
                "lr": state.get("latest_lr"),
                "grad_norm": state.get("latest_grad"),
                "tok_s": state.get("latest_tok_s"),
            }
        if not params:
            raise UserError("The model is not ready yet.")
        atlas_data = self.atlas()
        label = name or f"manual at step {step}"
        key = "manual_" + _safe_slug(name or now())
        return save_milestone(
            self.run_dir,
            key=key,
            label=label,
            step=step,
            params=params,
            model_config=model_config,
            tokenizer=tokenizer,
            train_config=train_config,
            atlas_data=atlas_data,
            examples=examples,
            semantic_results=semantic_results,
            metrics=metrics,
            extra={"kind": "manual"},
        )

    def save_latest_snapshot(self) -> Optional[Dict[str, Any]]:
        with self._lock:
            state = dict(self._state)
            params = {key: value.copy() for key, value in self.params_snapshot.items()}
            config = self.model_config
            tokenizer = self.tokenizer
            context = self.semantic_context
            step = int(state.get("step", 0))
        if not params:
            return None
        try:
            atlas = _build_atlas(
                params, config, tokenizer, context, step, self.run_id, self.data_path.name
            )
            stats = atlas_analysis.summarize(atlas, params)
            payload = {
                "step": step,
                "updated": now(),
                "atlas": atlas,
                "stats": stats,
                "examples": list(state.get("examples", []) or []),
                "semantic_results": list(state.get("semantic_results", []) or []),
                "metrics": {
                    "latest_train": state.get("latest_train"),
                    "latest_val": state.get("latest_val"),
                    "latest_lr": state.get("latest_lr"),
                    "latest_grad": state.get("latest_grad"),
                    "latest_tok_s": state.get("latest_tok_s"),
                    "semantic_accuracy": state.get("semantic_accuracy"),
                },
            }
            (self.run_dir / "latest_snapshot.json").write_text(
                json.dumps(payload), encoding="utf-8"
            )
            return {"step": step, "bytes": len(json.dumps(payload))}
        except Exception:
            return None

    def milestones(self) -> List[Dict[str, Any]]:
        return list_milestones(self.run_dir)

    def milestone_predict(
        self,
        name: str,
        prompt: str,
        max_words: int = 30,
        temperature: float = 0.7,
        top_k: int = 50,
    ) -> Dict[str, Any]:
        loaded = load_milestone(self.run_dir, name)
        if loaded is None:
            return {"error": "milestone not found"}
        params_path = pathlib.Path(loaded["folder"]) / "params.pkl"
        if not params_path.exists():
            return {"error": "milestone parameters are missing"}
        try:
            with params_path.open("rb") as handle:
                payload = pickle.load(handle)
        except Exception as exc:
            return {"error": f"could not load milestone: {exc}"}
        params = payload["params"]
        model_config = ModelConfig(**_filter_dataclass(ModelConfig, payload["model_config"]))
        tokenizer = WordTokenizer.from_dict(payload["tokenizer"])
        context = self.semantic_context or build_semantic_context(self.data_path)
        prolog_context = self.prolog_context
        rng = np.random.default_rng()
        continuation, words = generate_for_prompt(
            params, model_config, tokenizer, prompt, max_words, temperature, top_k, rng
        )
        if prolog_context is not None:
            overall, summary, clauses = evaluate_prolog_live(prolog_context, prompt, continuation)
        elif context is not None:
            overall, summary, clauses = evaluate_text(prompt, continuation, context)
        else:
            overall, summary, clauses = False, "no ontology context", []
        return {
            "prompt": prompt,
            "continuation": continuation,
            "words": words,
            "correct": bool(overall),
            "summary": summary,
            "clauses": [
                {
                    "clause": clause,
                    "correct": ok,
                    "status": "true" if ok is True else "false" if ok is False else "unknown",
                    "rule": rule,
                }
                for clause, ok, rule in clauses
            ],
            "milestone": name,
        }

    def atlas(self) -> Dict[str, Any]:
        with self._lock:
            step = int(self._state.get("step", 0))
            if self._atlas_cache is not None and self._atlas_step == step:
                return self._atlas_cache
            params = {key: value.copy() for key, value in self.params_snapshot.items()}
            config = self.model_config
            tokenizer = self.tokenizer
            context = self.semantic_context
            run_id = self.run_id
            data_label = self.data_path.name
        if not params:
            return {"error": "model is not ready yet"}
        atlas = _build_atlas(params, config, tokenizer, context, step, run_id, data_label)
        with self._lock:
            self._atlas_cache = atlas
            self._atlas_step = step
        return atlas

    def ontology_prompts(self, limit: int = 12) -> Dict[str, Any]:
        count = max(1, min(50, int(limit)))
        if self.prolog_context is not None:
            return {"prompts": build_prolog_prompt_examples(self.prolog_context, count)}
        prompts = build_prompt_examples(self.semantic_context, count)
        return {"prompts": prompts}

    def random_sequences(
        self,
        count: int = 20,
        seed: Optional[int] = None,
        max_clauses: int = 2,
        max_words: int = 4,
        temperature: float = 0.7,
        prolog_depth: int = 8,
    ) -> Dict[str, Any]:
        with self._lock:
            params = {key: value.copy() for key, value in self.params_snapshot.items()}
            config = self.model_config
            tokenizer = self.tokenizer
            context = self.semantic_context
            prolog_context = self.prolog_context
        if prolog_context is not None:
            return run_prolog_random_check(
                params,
                config,
                tokenizer,
                prolog_context,
                count=max(1, min(100, int(count))),
                seed=seed,
                max_depth=max(1, min(22, int(prolog_depth))),
                max_words=max(1, min(24, int(max_words))),
                temperature=max(0.0, min(2.0, float(temperature))),
                top_k=5,
            )
        if context is None or context.ontology is None:
            return {"error": "no ontology sidecar/context available"}
        return run_random_sequence_check(
            params,
            config,
            tokenizer,
            context,
            count=max(1, min(100, int(count))),
            seed=seed,
            max_clauses=max(1, min(4, int(max_clauses))),
            max_words=max(1, min(24, int(max_words))),
            temperature=max(0.0, min(2.0, float(temperature))),
        )

    def _attach_prolog_predictions(self, bundle: Dict[str, Any]) -> Dict[str, Any]:
        try:
            with self._lock:
                params = {key: value.copy() for key, value in self.params_snapshot.items()}
                config = self.model_config
                tokenizer = self.tokenizer
            if not params or tokenizer.mode != "prolog":
                bundle["predictions"] = []
                return bundle
            pairs: List[Tuple[str, Dict[str, Any]]] = []
            source_program = str(bundle.get("source_program") or "")
            for answer_item in (bundle.get("source_answers") or [])[:4]:
                pairs.append((source_program, answer_item))
            for generated in (bundle.get("generated") or [])[:1]:
                for answer_item in (generated.get("answers") or [])[:2]:
                    pairs.append((str(generated.get("program") or ""), answer_item))
            predictions: List[Dict[str, Any]] = []
            for index, (program_text, answer_item) in enumerate(pairs):
                query_text = answer_item.get("query") or answer_item.get("query_text")
                expected = answer_item.get("answer") or answer_item.get("expected") or ""
                if not program_text or not query_text:
                    continue
                prompt = f"{program_text}\n?- {query_text}.\n"
                rng = np.random.default_rng(1337 + index)
                continuation, words = generate_for_prompt(
                    params,
                    config,
                    tokenizer,
                    prompt,
                    max_words=12,
                    temperature=0.0,
                    top_k=0,
                    rng=rng,
                )
                ok, rule = prolog_world.check_answer(str(expected), continuation)
                predictions.append({
                    "query": query_text,
                    "expected": expected,
                    "prediction": continuation.strip(),
                    "words": words,
                    "correct": bool(ok),
                    "rule": rule,
                })
            bundle["predictions"] = predictions
        except Exception:
            bundle["predictions"] = []
        return bundle

    def prolog_bundle(
        self,
        count: int = 5,
        seed: Optional[int] = None,
        depth: int = 4,
        query: Optional[str] = None,
        program: Optional[str] = None,
    ) -> Dict[str, Any]:
        use_seed = int(seed) if seed is not None else 1337
        if program:
            if not query:
                return {"error": "a query is required when a custom program is supplied"}
            result = prolog_world.answer_query(program, query)
            return self._attach_prolog_predictions({
                "mode": "prolog",
                "custom": True,
                "program": program,
                "query": query,
                "result": result,
                "consistency": prolog_world.validate_program(program),
            })
        context = self.prolog_context
        if context is not None:
            return self._attach_prolog_predictions(prolog_world.bundle_from_context(
                context,
                count=max(1, min(20, int(count))),
                seed=use_seed,
                depth=max(1, min(22, int(depth))),
                query=(query or None),
            ))
        if self.semantic_context is not None and self.semantic_context.ontology is not None:
            program_info = prolog_world.program_from_ontology(self.semantic_context.ontology.nodes)
            queries = [query] if query else prolog_world.default_queries(program_info)
            answers = prolog_world.answer_program_queries(
                program_info, queries=queries, include_binding=not bool(query)
            )
            generated = []
            for item in prolog_world.generate_programs(
                count=max(1, min(20, int(count))), seed=use_seed, depth=max(1, min(22, int(depth)))
            ):
                generated.append({
                    "id": item["id"],
                    "seed": item["seed"],
                    "depth": item["depth"],
                    "nodes": item["nodes"],
                    "edges": item["edges"],
                    "program": item["program"],
                    "dictionary": item["dictionary"],
                    "consistency": item["consistency"],
                    "answers": prolog_world.answer_program_queries(
                        item, queries=[query] if query else None,
                        include_binding=not bool(query),
                    ),
                })
            return self._attach_prolog_predictions({
                "mode": "prolog",
                "summary": {
                    "mode": "prolog",
                    "program_count": 1,
                    "example_count": len(answers),
                    "consistent": bool(program_info.get("consistency", {}).get("ok")),
                    "max_depth": program_info.get("depth", 0),
                    "engine": "builtin definite-clause Prolog subset",
                    "dictionary": program_info.get("dictionary", {}),
                },
                "source_program": program_info["program"],
                "source_program_id": 0,
                "source_dictionary": program_info.get("dictionary", {}),
                "source_consistency": program_info.get("consistency", {}),
                "source_answers": answers,
                "generated": generated,
                "queries": [query] if query else [],
                "engine": "builtin definite-clause Prolog subset",
            })
        return {"error": "no Prolog context or ontology available"}

    def grid_info(self) -> Dict[str, Any]:
        labels = _atlas_layer_labels(self.model_config)
        return {
            "layers": labels,
            "n_layer": self.model_config.n_layer,
            "dims": self.model_config.n_embd,
            "default_dims": [0, 1, 2],
        }

    def grid_topology(
        self,
        layers: Sequence[int],
        dims: Sequence[int],
        resolution: int = 4,
        span: float = 1.0,
        milestone: Optional[str] = None,
        mode: str = "selected",
    ) -> Dict[str, Any]:
        if milestone:
            item = load_milestone(self.run_dir, milestone)
            if item is None:
                return {"error": "milestone not found"}
            params, config = _load_milestone_payload(item)
            atlas = item.get("atlas") or {}
            label = milestone
        else:
            with self._lock:
                params = {key: value.copy() for key, value in self.params_snapshot.items()}
                config = self.model_config
            atlas = self.atlas()
            label = "live"
        result = _grid_topology_data(params, config, atlas, layers, dims, resolution, span, mode=mode)
        if "error" not in result:
            result["source"] = label
        return result

    def probe_relations(
        self,
        layer: Optional[int] = None,
        milestone: Optional[str] = None,
    ) -> Dict[str, Any]:
        context = self.semantic_context
        if milestone:
            item = load_milestone(self.run_dir, milestone)
            if item is None:
                return {"error": "milestone not found"}
            atlas = item.get("atlas") or {}
            meta = item.get("meta") or {}
            data_name = meta.get("data")
            if data_name:
                candidate = self.data_path.parent / str(data_name)
                if candidate.exists():
                    context = build_semantic_context(candidate)
            layer_labels = (atlas.get("meta") or {}).get("layers") or []
        else:
            atlas = self.atlas()
            layer_labels = _atlas_layer_labels(self.model_config)
        layers = atlas.get("concept_vectors") or []
        if not layers:
            return {"error": "no concept vectors for this snapshot"}
        layer_index = len(layers) - 1 if layer is None else max(0, min(int(layer), len(layers) - 1))
        relation_sets = _probe_relation_sets(atlas, context, layer_index)
        relations = []
        for spec in relation_sets:
            linear = atlas_analysis.train_probe(spec["vectors"], spec["labels"], kind="linear")
            nonlinear = atlas_analysis.train_probe(spec["vectors"], spec["labels"], kind="mlp")
            if "error" in linear or "error" in nonlinear:
                continue
            linear["explanation"] = _probe_explanation(spec["label"], "linear", linear)
            nonlinear["explanation"] = _probe_explanation(spec["label"], "mlp", nonlinear)
            acc_linear = float(linear.get("accuracy") or 0.0)
            acc_mlp = float(nonlinear.get("accuracy") or 0.0)
            if acc_mlp - acc_linear > 0.1:
                summary = "The MLP is clearly better than the linear probe, so the relation is present but not one linear direction."
            elif acc_linear - acc_mlp > 0.1:
                summary = "The linear probe matches or beats the MLP, so the relation is close to linearly readable."
            else:
                summary = "Linear and nonlinear probes are similar; the signal is either weak or already close to linear."
            relations.append({
                "key": spec["key"],
                "label": spec["label"],
                "description": spec["description"],
                "linear": linear,
                "nonlinear": nonlinear,
                "summary": summary,
            })
        relations.sort(key=lambda item: float(item["linear"].get("accuracy") or 0.0), reverse=True)
        return {
            "layer": layer_index,
            "layer_name": layer_labels[layer_index] if layer_index < len(layer_labels) else f"stream {layer_index}",
            "relations": relations,
            "note": (
                "Every probe uses the same standardized concept vectors at the selected stream. "
                "Accuracy is measured on a deterministic 20% test split; compare it with the majority baseline."
            ),
        }

    def probe(
        self,
        kind: str = "linear",
        layer: Optional[int] = None,
        milestone: Optional[str] = None,
    ) -> Dict[str, Any]:
        if milestone:
            item = load_milestone(self.run_dir, milestone)
            if item is None:
                return {"error": "milestone not found"}
            atlas = item.get("atlas") or {}
            layer_labels = (atlas.get("meta") or {}).get("layers") or []
        else:
            atlas = self.atlas()
            layer_labels = _atlas_layer_labels(self.model_config)
        nodes = atlas.get("nodes") or []
        layers = atlas.get("concept_vectors") or []
        if not nodes or not layers:
            return {"error": "no concept vectors for this snapshot"}
        if layer is None:
            layer_index = len(layers) - 1
        else:
            layer_index = max(0, min(int(layer), len(layers) - 1))
        vectors = layers[layer_index] or []
        labels: List[str] = []
        used_vectors: List[Sequence[float]] = []
        for node, vector in zip(nodes, vectors):
            parent = node.get("parent")
            if not parent or not vector:
                continue
            labels.append(str(parent))
            used_vectors.append(vector)
        result = atlas_analysis.train_probe(used_vectors, labels, kind=kind)
        result["layer"] = layer_index
        result["layer_name"] = (
            layer_labels[layer_index]
            if layer_index < len(layer_labels)
            else f"stream {layer_index}"
        )
        result["milestone"] = milestone
        result["target"] = "parent"
        return result

    def predict(
        self,
        prompt: str,
        max_words: int = 30,
        temperature: float = 0.7,
        top_k: int = 50,
        with_trace: bool = False,
    ) -> Dict[str, Any]:
        prompt = prompt.strip()
        if not prompt:
            return {"error": "empty prompt"}
        with self._lock:
            params = self.params_snapshot
            config = self.model_config
            tokenizer = self.tokenizer
            context = self.semantic_context
            prolog_context = self.prolog_context
        if not params:
            return {"error": "model is not ready yet"}
        max_words = max(1, min(64, int(max_words)))
        temperature = max(0.0, min(2.0, float(temperature)))
        check_only = bool(re.search(r"[.!?]$", prompt)) and prolog_context is None
        generation_prompt = prompt
        if prolog_context is not None and "?-" in prompt and not prompt.endswith("\n"):
            generation_prompt = prompt + "\n"
        rng = np.random.default_rng()
        trace = None
        if check_only:
            continuation = ""
            words = 0
        elif with_trace:
            trace = _trace_prediction(
                params, config, tokenizer, generation_prompt, max_words, temperature, top_k, rng
            )
            continuation = trace["continuation"]
            words = sum(1 for token in trace["tokens"] if tokenizer.is_word_token(token))
        else:
            continuation, words = generate_for_prompt(
                params,
                config,
                tokenizer,
                generation_prompt,
                max_words,
                temperature,
                top_k,
                rng,
            )
        full_text = (prompt + " " + continuation).strip()
        if prolog_context is not None:
            overall, summary, clauses = evaluate_prolog_live(prolog_context, generation_prompt, continuation)
        elif context is not None:
            overall, summary, clauses = evaluate_text(prompt, continuation, context)
        else:
            overall, summary, clauses = False, "no ontology context", []
        result = {
            "prompt": prompt,
            "continuation": continuation,
            "words": words,
            "check_only": check_only,
            "correct": bool(overall),
            "verdict": semantic_verdict(bool(overall), clauses, full_text.endswith(".")),
            "summary": summary,
            "clauses": [
                {
                    "clause": clause,
                    "correct": ok,
                    "status": "true" if ok is True else "false" if ok is False else "unknown",
                    "rule": rule,
                }
                for clause, ok, rule in clauses
            ],
        }
        if trace is not None:
            result["trace"] = trace
        if check_only:
            result["branches"] = []
        elif prolog_context is not None:
            result["branches"] = predict_top_prolog_tokens(
                params, config, tokenizer, generation_prompt, k=5
            )
        else:
            result["branches"] = _branch_preview(params, config, tokenizer, prompt, width=5, depth=2)
        return result

    def start(self, port: int = 8765, host: str = "0.0.0.0") -> str:
        dashboard = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                parsed = urlparse(self.path)
                if parsed.path in ("/", "/index.html"):
                    body = dashboard.page_html()
                    ctype = "text/html"
                elif parsed.path in ("/health", "/ready"):
                    with dashboard._lock:
                        ready = bool(dashboard._ready)
                        verified = bool(dashboard._server_verified)
                        step = dashboard._state.get("step")
                    body = json.dumps({
                        "ok": True,
                        "ready": ready,
                        "server_verified": verified,
                        "server_guid": dashboard.server_guid,
                        "version": CODE_VERSION,
                        "run_id": dashboard.run_id,
                        "step": step,
                        "pid": os.getpid(),
                    }, ensure_ascii=True)
                    ctype = "application/json"
                elif parsed.path == "/state":
                    body = json.dumps(dashboard.snapshot(), ensure_ascii=True)
                    ctype = "application/json"
                elif parsed.path == "/refresh":
                    try:
                        result = dashboard.refresh_current()
                    except Exception as exc:
                        result = {"error": f"refresh failed: {exc}"}
                    body = json.dumps(result, ensure_ascii=True)
                    ctype = "application/json"
                elif parsed.path == "/atlas":
                    try:
                        result = dashboard.atlas()
                    except Exception as exc:
                        result = {"error": f"atlas failed: {exc}"}
                    body = json.dumps(result, ensure_ascii=True)
                    ctype = "application/json"
                elif parsed.path == "/control":
                    with dashboard._lock:
                        control = dict(dashboard.control)
                    control["milestones"] = dashboard.milestones()
                    control["resources"] = resource_status(dashboard.training_thread_id)
                    control["urls"] = {
                        "local": dashboard.url,
                        "lan": list(dashboard.lan_urls or []),
                        "public": dashboard.public_url,
                    }
                    body = json.dumps(control, ensure_ascii=True)
                    ctype = "application/json"
                elif parsed.path == "/milestones":
                    body = json.dumps({"milestones": dashboard.milestones()}, ensure_ascii=True)
                    ctype = "application/json"
                elif parsed.path == "/milestone":
                    query = parse_qs(parsed.query)
                    name = query.get("name", [""])[0]
                    try:
                        result = load_milestone(dashboard.run_dir, name)
                    except Exception as exc:
                        result = {"error": f"milestone load failed: {exc}"}
                    if result is None:
                        result = {"error": "milestone not found"}
                    body = json.dumps(result, ensure_ascii=True)
                    ctype = "application/json"
                elif parsed.path == "/milestone_compare":
                    query = parse_qs(parsed.query)
                    a = query.get("a", [""])[0]
                    b = query.get("b", [""])[0]
                    try:
                        result = milestone_compare(dashboard.run_dir, a, b)
                    except Exception as exc:
                        result = {"error": f"milestone comparison failed: {exc}"}
                    body = json.dumps(result, ensure_ascii=True)
                    ctype = "application/json"
                elif parsed.path == "/milestone_predict":
                    query = parse_qs(parsed.query)
                    name = query.get("name", [""])[0]
                    prompt = query.get("prompt", [""])[0]
                    try:
                        max_words = int(query.get("max_words", ["30"])[0])
                    except ValueError:
                        max_words = 30
                    try:
                        temperature = float(query.get("temperature", ["0.7"])[0])
                    except ValueError:
                        temperature = 0.7
                    try:
                        top_k = int(query.get("top_k", ["50"])[0])
                    except ValueError:
                        top_k = 50
                    try:
                        result = dashboard.milestone_predict(
                            name, prompt, max_words, temperature, top_k
                        )
                    except Exception as exc:
                        result = {"error": f"milestone prediction failed: {exc}"}
                    body = json.dumps(result, ensure_ascii=True)
                    ctype = "application/json"
                elif parsed.path == "/ontology_prompts":
                    query = parse_qs(parsed.query)
                    try:
                        limit = int(query.get("limit", ["12"])[0])
                    except ValueError:
                        limit = 12
                    try:
                        result = dashboard.ontology_prompts(limit)
                    except Exception as exc:
                        result = {"error": f"ontology prompts failed: {exc}"}
                    body = json.dumps(result, ensure_ascii=True)
                    ctype = "application/json"
                elif parsed.path == "/random_sequences":
                    query = parse_qs(parsed.query)
                    try:
                        count = int(query.get("count", ["20"])[0])
                    except ValueError:
                        count = 20
                    raw_seed = query.get("seed", [""])[0]
                    try:
                        seed = int(raw_seed) if raw_seed != "" else None
                    except ValueError:
                        seed = None
                    try:
                        max_clauses = int(query.get("max_clauses", ["2"])[0])
                    except ValueError:
                        max_clauses = 2
                    try:
                        max_words = int(query.get("max_words", ["4"])[0])
                    except ValueError:
                        max_words = 4
                    try:
                        temperature = float(query.get("temperature", ["0.7"])[0])
                    except ValueError:
                        temperature = 0.7
                    try:
                        prolog_depth = int(query.get("prolog_depth", ["8"])[0])
                    except ValueError:
                        prolog_depth = 8
                    try:
                        result = dashboard.random_sequences(
                            count=count,
                            seed=seed,
                            max_clauses=max_clauses,
                            max_words=max_words,
                            temperature=temperature,
                            prolog_depth=prolog_depth,
                        )
                    except Exception as exc:
                        result = {"error": f"random sequence test failed: {exc}"}
                    body = json.dumps(result, ensure_ascii=True)
                    ctype = "application/json"
                elif parsed.path in ("/prolog", "/prolog_generate"):
                    query = parse_qs(parsed.query)
                    try:
                        count = int(query.get("count", ["5"])[0])
                    except ValueError:
                        count = 5
                    raw_seed = query.get("seed", [""])[0]
                    try:
                        seed = int(raw_seed) if raw_seed != "" else None
                    except ValueError:
                        seed = None
                    try:
                        depth = int(query.get("depth", ["4"])[0])
                    except ValueError:
                        depth = 4
                    prolog_query = query.get("query", [""])[0] or None
                    custom_program = query.get("program", [""])[0] or None
                    try:
                        result = dashboard.prolog_bundle(
                            count=count, seed=seed, depth=depth,
                            query=prolog_query, program=custom_program,
                        )
                    except Exception as exc:
                        result = {"error": f"Prolog execution failed: {exc}"}
                    body = json.dumps(result, ensure_ascii=True)
                    ctype = "application/json"
                elif parsed.path == "/grid_info":
                    try:
                        result = dashboard.grid_info()
                    except Exception as exc:
                        result = {"error": f"grid info failed: {exc}"}
                    body = json.dumps(result, ensure_ascii=True)
                    ctype = "application/json"
                elif parsed.path == "/grid_topology":
                    query = parse_qs(parsed.query)
                    def int_list(raw, default):
                        try:
                            return [int(part) for part in str(raw).split(",") if part.strip() != ""]
                        except ValueError:
                            return list(default)
                    layers = int_list(query.get("layers", ["1"])[0], [1])
                    dims = int_list(query.get("dims", ["0,1,2"])[0], [0, 1, 2])
                    try:
                        resolution = int(query.get("resolution", ["4"])[0])
                    except ValueError:
                        resolution = 4
                    try:
                        span = float(query.get("span", ["1.0"])[0])
                    except ValueError:
                        span = 1.0
                    milestone = query.get("milestone", [""])[0] or None
                    mode = query.get("mode", ["selected"])[0]
                    try:
                        result = dashboard.grid_topology(layers, dims, resolution, span, milestone, mode=mode)
                    except Exception as exc:
                        result = {"error": f"grid topology failed: {exc}"}
                    body = json.dumps(result, ensure_ascii=True)
                    ctype = "application/json"
                elif parsed.path == "/probe_relations":
                    query = parse_qs(parsed.query)
                    raw_layer = query.get("layer", [""])[0]
                    try:
                        layer = int(raw_layer) if raw_layer != "" else None
                    except ValueError:
                        layer = None
                    milestone = query.get("milestone", [""])[0] or None
                    try:
                        result = dashboard.probe_relations(layer=layer, milestone=milestone)
                    except Exception as exc:
                        result = {"error": f"relation probe failed: {exc}"}
                    body = json.dumps(result, ensure_ascii=True)
                    ctype = "application/json"
                elif parsed.path == "/probe":
                    query = parse_qs(parsed.query)
                    kind = query.get("kind", ["linear"])[0]
                    if kind not in ("linear", "mlp"):
                        kind = "linear"
                    raw_layer = query.get("layer", [""])[0]
                    try:
                        layer = int(raw_layer) if raw_layer != "" else None
                    except ValueError:
                        layer = None
                    milestone = query.get("milestone", [""])[0] or None
                    try:
                        result = dashboard.probe(kind=kind, layer=layer, milestone=milestone)
                    except Exception as exc:
                        result = {"error": f"probe failed: {exc}"}
                    body = json.dumps(result, ensure_ascii=True)
                    ctype = "application/json"
                elif parsed.path == "/predict":
                    query = parse_qs(parsed.query)
                    prompt = query.get("prompt", [""])[0]
                    try:
                        max_words = int(query.get("max_words", ["30"])[0])
                    except ValueError:
                        max_words = 30
                    try:
                        temperature = float(query.get("temperature", ["0.7"])[0])
                    except ValueError:
                        temperature = 0.7
                    try:
                        top_k = int(query.get("top_k", ["50"])[0])
                    except ValueError:
                        top_k = 50
                    trace = query.get("trace", ["0"])[0] in ("1", "true", "yes")
                    try:
                        result = dashboard.predict(
                            prompt, max_words, temperature, top_k, with_trace=trace
                        )
                    except Exception as exc:
                        result = {"error": f"prediction failed: {exc}"}
                    body = json.dumps(result, ensure_ascii=True)
                    ctype = "application/json"
                else:
                    self.send_error(404)
                    return
                payload = body.encode("utf-8")
                try:
                    self.send_response(200)
                    self.send_header("Content-Type", f"{ctype}; charset=utf-8")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    return

            def do_POST(self) -> None:
                parsed = urlparse(self.path)
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    raw = self.rfile.read(length) if length else b"{}"
                    payload = json.loads(raw.decode("utf-8") or "{}")
                except Exception as exc:
                    payload = {}
                if parsed.path == "/git_pull":
                    try:
                        response = git_pull_repository(PROJECT_ROOT)
                        if response.get("changed"):
                            dashboard.request_reload(response.get("version_after"))
                    except Exception as exc:
                        response = {"ok": False, "status": "error", "changed": False, "message": f"git pull failed: {exc}", "output": ""}
                elif parsed.path == "/control":
                    try:
                        action = payload.get("action")
                        if action == "save_milestone":
                            response = dashboard.save_manual_milestone(payload.get("name"))
                        else:
                            if action == "pause":
                                payload["paused"] = True
                            elif action == "resume":
                                payload["paused"] = False
                            response = dashboard.set_control(
                                paused=payload.get("paused"),
                                cpu_percent=payload.get("cpu_percent"),
                                mem_percent=payload.get("mem_percent"),
                                gpu_percent=payload.get("gpu_percent"),
                            )
                    except Exception as exc:
                        response = {"error": f"control failed: {exc}"}
                elif parsed.path == "/save_prediction":
                    try:
                        name = payload.get("name", "unnamed")
                        result = payload.get("result", payload)
                        response = dashboard.save_prediction(name, result)
                    except Exception as exc:
                        response = {"error": f"save failed: {exc}"}
                elif parsed.path == "/save_milestone":
                    try:
                        response = dashboard.save_manual_milestone(payload.get("name"))
                    except Exception as exc:
                        response = {"error": f"milestone save failed: {exc}"}
                elif parsed.path in ("/prolog", "/prolog_query"):
                    try:
                        response = dashboard.prolog_bundle(
                            count=int(payload.get("count", 5)),
                            seed=payload.get("seed"),
                            depth=int(payload.get("depth", 4)),
                            query=payload.get("query"),
                            program=payload.get("program"),
                        )
                    except Exception as exc:
                        response = {"error": f"Prolog execution failed: {exc}"}
                else:
                    self.send_error(404)
                    return
                body = json.dumps(response, ensure_ascii=True).encode("utf-8")
                try:
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    return

            def log_message(self, fmt: str, *args: Any) -> None:
                return

        selected = port
        bind_host = host or "0.0.0.0"
        self.host = bind_host
        try:
            server = _QuietThreadingHTTPServer((bind_host, selected), Handler)
        except OSError:
            self.host = "127.0.0.1"
            try:
                server = _QuietThreadingHTTPServer(("127.0.0.1", selected), Handler)
            except OSError:
                server = _QuietThreadingHTTPServer(("127.0.0.1", 0), Handler)
        server.daemon_threads = True
        server.dashboard = dashboard  # type: ignore[attr-defined]
        self.server = server
        self.port = int(server.server_address[1])
        self.url = f"http://127.0.0.1:{self.port}/"
        if self.host in ("0.0.0.0", "::", ""):
            self.lan_urls = _local_lan_urls(self.port)
            public = _public_ip()
            self.public_url = f"http://{public}:{self.port}/" if public else None
        elif self.host not in ("127.0.0.1", "localhost"):
            self.lan_urls = [f"http://{self.host}:{self.port}/"]
            public = _public_ip()
            self.public_url = f"http://{public}:{self.port}/" if public else None
        else:
            self.lan_urls = []
            self.public_url = None
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        # Verify that the newly started server really answers and that we are
        # talking to this exact instance (not a stale process on the same port).
        deadline = time.time() + 5.0
        health_url = f"http://127.0.0.1:{self.port}/health"
        while time.time() < deadline:
            try:
                with urllib.request.urlopen(health_url, timeout=0.5) as response:
                    payload = json.loads(response.read().decode("utf-8"))
                if payload.get("ok") and payload.get("server_guid") == self.server_guid:
                    self._server_verified = True
                    break
            except Exception:
                time.sleep(0.05)
        if not self._server_verified:
            console.print(
                "[yellow]Server self-test did not confirm this instance; "
                "browser reload will wait for /health.[/]"
            )
        return self.url


_ACTIVE_WEB: Optional["LiveWebDashboard"] = None


_ORIGINAL_CPU_AFFINITY = None
try:
    _ORIGINAL_CPU_AFFINITY = sorted(os.sched_getaffinity(0))
except Exception:
    _ORIGINAL_CPU_AFFINITY = list(range(os.cpu_count() or 1))


def _memory_total_bytes() -> Optional[int]:
    try:
        for line in pathlib.Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                value = int(line.split()[1])
                return value * 1024
    except Exception:
        pass
    return None


def _memory_rss_bytes() -> Optional[int]:
    try:
        for line in pathlib.Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                value = int(line.split()[1])
                return value * 1024
    except Exception:
        pass
    return None


def apply_cpu_limit(percent: float, pid: Optional[int] = None) -> Dict[str, Any]:
    percent = max(1.0, min(100.0, float(percent)))
    original = list(_ORIGINAL_CPU_AFFINITY or [])
    if not original:
        return {"ok": False, "error": "CPU affinity is unavailable on this platform."}
    wanted = max(1, int(round(len(original) * percent / 100.0)))
    chosen = original[:wanted]
    targets = {0}
    if pid is not None:
        targets.add(int(pid))
    errors = []
    for target in targets:
        try:
            os.sched_setaffinity(target, set(chosen))
        except Exception as exc:
            errors.append(str(exc))
    if len(errors) == len(targets):
        return {"ok": False, "error": f"Could not set CPU affinity: {errors[0]}"}
    return {"ok": True, "cores": len(chosen), "total": len(original), "percent": percent}


def apply_memory_limit(percent: float) -> Dict[str, Any]:
    percent = max(10.0, min(100.0, float(percent)))
    total = _memory_total_bytes()
    rss = _memory_rss_bytes()
    if total is None:
        return {"ok": False, "error": "Could not read total memory from /proc/meminfo."}
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    except Exception as exc:
        return {"ok": False, "error": f"RLIMIT_AS unavailable: {exc}"}
    if percent >= 99.9:
        try:
            resource.setrlimit(resource.RLIMIT_AS, (hard, hard))
        except Exception:
            pass
        return {"ok": True, "limit": None, "percent": percent, "reset": True}
    limit = int(total * percent / 100.0)
    floor = int((rss or 0) * 1.6) + 512 * 1024 * 1024
    limit = max(limit, floor)
    if hard != resource.RLIM_INFINITY:
        limit = min(limit, hard)
    try:
        resource.setrlimit(resource.RLIMIT_AS, (limit, hard))
    except Exception as exc:
        return {"ok": False, "error": f"Could not set memory limit: {exc}"}
    return {"ok": True, "limit": limit, "percent": percent, "total": total, "rss": rss}


def resource_status(pid: Optional[int] = None) -> Dict[str, Any]:
    total = _memory_total_bytes()
    rss = _memory_rss_bytes()
    gpu_available = shutil.which("nvidia-smi") is not None
    gpu_info = []
    if gpu_available:
        try:
            result = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.total,memory.used,utilization.gpu",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=2,
            )
            for line in result.stdout.splitlines():
                parts = [part.strip() for part in line.split(",")]
                if len(parts) >= 4:
                    gpu_info.append(
                        {
                            "name": parts[0],
                            "memory_total_mb": parts[1],
                            "memory_used_mb": parts[2],
                            "utilization": parts[3],
                        }
                    )
        except Exception:
            pass
    try:
        affinity = sorted(os.sched_getaffinity(int(pid) if pid is not None else 0))
    except Exception:
        try:
            affinity = sorted(os.sched_getaffinity(0))
        except Exception:
            affinity = []
    return {
        "cores_total": len(_ORIGINAL_CPU_AFFINITY or []),
        "cores_active": len(affinity),
        "cores": affinity,
        "memory_total": total,
        "memory_rss": rss,
        "gpu_available": gpu_available,
        "gpu": gpu_info,
        "backend": "autograd+numpy (CPU)",
    }


_SIZE_RE = re.compile(r"^([0-9]+(?:\.[0-9]+)?)\s*([kmgt]?b?)$", re.IGNORECASE)
_SIZE_UNITS = {
    "": 1,
    "b": 1,
    "k": 1024,
    "kb": 1024,
    "m": 1024**2,
    "mb": 1024**2,
    "g": 1024**3,
    "gb": 1024**3,
    "t": 1024**4,
    "tb": 1024**4,
}


def parse_human_size(text: str) -> int:
    match = _SIZE_RE.fullmatch(str(text).strip().replace(" ", ""))
    if not match:
        raise UserError(
            f"Could not parse size: {text!r}",
            "Use for example 500kb, 5mb or a byte count like 5000000.",
        )
    value = float(match.group(1)) * _SIZE_UNITS[match.group(2).lower()]
    if value < 1024:
        raise UserError("Requested data size is too small (minimum 1 KB).")
    return int(value)


def choose_ontology_generator(data_path: pathlib.Path, explicit: Optional[str] = None) -> pathlib.Path:
    if explicit:
        path = pathlib.Path(explicit).expanduser()
        if not path.is_absolute():
            path = pathlib.Path(__file__).resolve().parent / path
        return path
    stem = data_path.name.lower()
    root = pathlib.Path(__file__).resolve().parent
    if "50" in stem:
        return root / "generate_ontology_50.py"
    if "small" in stem:
        return root / "generate_ontology_small.py"
    return root / "generate_ontology_world.py"


def maybe_recreate_ontology(
    args: argparse.Namespace,
    data_path: pathlib.Path,
) -> None:
    spec = getattr(args, "recreate_ontology_file", None)
    if not spec:
        return
    target = parse_human_size(spec)
    existing = data_path.stat().st_size if data_path.exists() else 0
    sidecar = data_path.with_suffix(".ontology.json")
    tolerance = max(4096, int(target * 0.05))
    if existing and sidecar.exists() and abs(existing - target) <= tolerance:
        console.print(
            f"[dim]Ontology file already ≈ {target / 1024 / 1024:.2f} MB "
            f"({existing / 1024 / 1024:.2f} MB); not regenerating: {data_path}[/]"
        )
        return
    generator = choose_ontology_generator(data_path, getattr(args, "ontology_generator", None))
    if not generator.exists():
        raise UserError(
            f"Ontology generator not found: {generator}",
            "Pass --ontology-generator PATH, or create the data file manually.",
        )
    console.print(
        f"[cyan]Regenerating ontology file[/] {data_path} "
        f"from {existing / 1024 / 1024:.2f} MB to ≈ {target / 1024 / 1024:.2f} MB ..."
    )
    command = [sys.executable, str(generator)]
    if generator.name == "generate_ontology_50.py":
        command += ["--target-bytes", str(target)]
    else:
        console.print(
            "[yellow]This generator does not support an exact target size; "
            "it will regenerate at its built-in size.[/]"
        )
    command += ["--out", str(data_path)]
    try:
        subprocess.run(command, check=True)
    except subprocess.CalledProcessError as exc:
        raise UserError(
            f"Ontology regeneration failed with exit code {exc.returncode}.",
            "Check the generator output above; the old data file was left untouched.",
        ) from exc
    size = data_path.stat().st_size if data_path.exists() else 0
    console.print(
        f"[green]Ontology regenerated:[/] {size / 1024 / 1024:.2f} MB at {data_path}"
    )


def gpu_diagnostics() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "nvidia_smi": shutil.which("nvidia-smi"),
        "torch_available": TORCH_AVAILABLE,
        "gpus": [],
        "torch_gpus": [],
    }
    if info["nvidia_smi"]:
        try:
            result = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=index,name,driver_version,memory.total,memory.free,utilization.gpu",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=4,
            )
            for line in result.stdout.splitlines():
                parts = [part.strip() for part in line.split(",")]
                if len(parts) >= 6:
                    info["gpus"].append(
                        {
                            "index": parts[0],
                            "name": parts[1],
                            "driver": parts[2],
                            "memory_total_mb": parts[3],
                            "memory_free_mb": parts[4],
                            "utilization": parts[5],
                        }
                    )
        except Exception:
            pass
    if TORCH_AVAILABLE:
        try:
            info["torch_version"] = torch.__version__
            info["cuda_available"] = torch.cuda.is_available()
            info["device_count"] = torch.cuda.device_count()
            if torch.cuda.is_available():
                for index in range(torch.cuda.device_count()):
                    free = total = None
                    try:
                        free, total = torch.cuda.mem_get_info(index)
                    except Exception:
                        pass
                    info["torch_gpus"].append(
                        {
                            "index": index,
                            "name": torch.cuda.get_device_name(index),
                            "capability": torch.cuda.get_device_capability(index),
                            "free_gb": round(free / 1024**3, 2) if free else None,
                            "total_gb": round(total / 1024**3, 2) if total else None,
                        }
                    )
        except Exception as exc:
            info["torch_error"] = str(exc)
    return info


def select_training_backend(requested: str):
    requested = (requested or "auto").lower()
    if requested == "cpu":
        return "numpy", "cpu", "CPU requested"
    if not TORCH_AVAILABLE:
        if requested in ("cuda", "mps"):
            raise UserError(
                "PyTorch is not installed in this environment.",
                "Install it with: uv pip install torch --index-url https://download.pytorch.org/whl/cu124",
            )
        if shutil.which("nvidia-smi") is not None:
            return (
                "numpy",
                "cpu",
                "NVIDIA GPU detected but PyTorch is missing; install torch for GPU training",
            )
        return "numpy", "cpu", "PyTorch not installed; using CPU"
    if requested in ("auto", "cuda"):
        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            try:
                free, total = torch.cuda.mem_get_info()
                vram = f"{free / 1024**3:.1f} GB free / {total / 1024**3:.1f} GB"
            except Exception:
                vram = "VRAM info unavailable"
            return "torch", "cuda", f"{name} · {vram}"
        if requested == "cuda":
            raise UserError(
                "CUDA was requested but no CUDA device is available.",
                "Use --device cpu, or check the NVIDIA driver / PyTorch CUDA build.",
            )
        if shutil.which("nvidia-smi") is not None:
            return (
                "numpy",
                "cpu",
                "PyTorch is installed but CUDA is unavailable; install a CUDA-enabled torch wheel",
            )
    if requested == "mps":
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "torch", "mps", "Apple MPS device"
        raise UserError(
            "MPS was requested but is not available.",
            "Use --device cpu or --device auto.",
        )
    return "numpy", "cpu", "No CUDA device found; using CPU"


def make_train_config(args: argparse.Namespace, dtype_name: str) -> TrainConfig:
    return TrainConfig(
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        steps=args.steps,
        epochs=args.epochs,
        steps_per_epoch=0,
        lr=args.lr,
        min_lr=args.min_lr,
        warmup=args.warmup,
        lr_schedule=args.lr_schedule,
        lr_step_size=args.lr_step_size,
        lr_gamma=args.lr_gamma,
        plateau_patience=args.plateau_patience,
        plateau_factor=args.plateau_factor,
        weight_decay=args.weight_decay,
        l1_lambda=args.l1_lambda,
        l2_lambda=args.l2_lambda,
        beta1=args.beta1,
        beta2=args.beta2,
        grad_clip=args.grad_clip,
        eval_interval=args.eval_interval,
        eval_batches=args.eval_batches,
        sample_interval=args.sample_interval,
        sample_count=args.sample_count,
        quality_count=args.quality_count,
        content_loss=not getattr(args, "no_content_loss", False),
        curriculum=not getattr(args, "no_curriculum", False),
        sample_max_words=args.sample_max_words,
        sample_temperature=args.sample_temperature,
        sample_top_k=args.sample_top_k,
        log_interval=args.log_interval,
        save_interval=args.save_interval,
        seed=args.seed,
        device="cpu",
        dtype=dtype_name,
        no_plot=args.no_plot,
        train_forever=args.train_forever,
        early_stop_patience=args.early_stop_patience,
        no_continue_prompt=args.no_continue_prompt,
        prolog=bool(getattr(args, "prolog", False)),
        prolog_depth=max(1, int(getattr(args, "prolog_depth", 8))),
        prolog_programs=max(1, int(getattr(args, "prolog_programs", 80))),
        prolog_queries=max(1, int(getattr(args, "prolog_queries", 3))),
    )


def _strip_argv_flags(
    argv: Sequence[str],
    value_flags: Sequence[str],
    boolean_flags: Sequence[str] = (),
) -> List[str]:
    out: List[str] = []
    index = 0
    while index < len(argv):
        arg = argv[index]
        if arg in boolean_flags:
            index += 1
            continue
        matched = False
        for name in value_flags:
            if arg == name:
                index += 2
                matched = True
                break
            if arg.startswith(name + "="):
                index += 1
                matched = True
                break
        if matched:
            continue
        out.append(arg)
        index += 1
    return out


def _auto_reload_argv(args: argparse.Namespace, port: Optional[int]) -> List[str]:
    value_flags = (
        "--run",
        "--init-from",
        "--init-run",
        "--init-checkpoint",
        "--recreate_ontology_file",
        "--web-port",
        "--web-host",
    )
    boolean_flags = ("--resume", "--no-auto-reload", "--auto-reload")
    argv = _strip_argv_flags(list(sys.argv[1:]), value_flags, boolean_flags)
    if not argv or argv[0] != "train":
        argv = ["train"] + [item for item in argv if item != "train"]
    argv += ["--run", str(args.run), "--resume"]
    if not getattr(args, "no_web", False):
        argv += ["--web-port", str(int(port if port is not None else args.web_port))]
        argv += ["--web-host", str(args.web_host)]
    return argv


def run_training(args: argparse.Namespace) -> None:
    global _ACTIVE_WEB
    dtype = np.float64 if args.dtype == "float64" else np.float32
    dtype_name = "float64" if dtype is np.float64 else "float32"
    backend, device_name, device_detail = select_training_backend(
        getattr(args, "device", "auto")
    )
    out_dir = pathlib.Path(args.out).expanduser().resolve()
    if getattr(args, "recreate_ontology_file", None):
        target_data = pathlib.Path(args.data).expanduser().resolve()
        if args.data == str(DEFAULT_DATA):
            target_data = pathlib.Path("ontology_world_50.txt").expanduser().resolve()
            console.print(
                f"[dim]No --data given; regenerating the default ontology file: {target_data}[/]"
            )
        maybe_recreate_ontology(args, target_data)
        args.data = str(target_data)
    if args.train_forever and args.early_stop_patience == 0:
        args.early_stop_patience = 50
    if args.resume and (args.init_from or args.init_run):
        raise UserError(
            "Use either --resume or --init-from/--init-run, not both.",
            "--resume continues the same run and optimizer state; "
            "--init-from/--init-run starts a new run with fresh optimizer state.",
        )
    if args.init_from and args.init_run:
        raise UserError(
            "Use either --init-from or --init-run, not both.",
            "Pass a checkpoint path with --init-from, or a run id with --init-run.",
        )
    if args.init_run and not VALID_RUN_RE.fullmatch(args.init_run):
        raise UserError(
            f"Invalid --init-run id: {args.init_run!r}",
            "Use only letters, digits, dot, dash and underscore. Example: --init-run 001",
        )

    resume_payload: Optional[Dict[str, Any]] = None
    warm_payload: Optional[Dict[str, Any]] = None
    init_path: Optional[pathlib.Path] = None
    init_config_path: Optional[pathlib.Path] = None

    if args.resume:
        if args.run == "auto":
            latest = latest_run_id(out_dir)
            if latest is None:
                raise UserError(
                    f"Cannot resume: no runs with model_last.pkl found in {out_dir}.",
                    "Start a run first, or pass --run <id> explicitly.",
                )
            args.run = latest
            console.print(f"[cyan]Auto-selected latest run for resume: {args.run}[/]")
        resume_dir = out_dir / f"run_{args.run}"
        if not resume_dir.exists():
            raise UserError(
                f"Cannot resume: run folder does not exist: {resume_dir}",
                "Start a new run by omitting --resume, or pass the correct --run id.",
            )
        resume_payload = load_checkpoint(resume_dir / "model_last.pkl")
        apply_checkpoint_arch_to_args(args, resume_payload)
    elif args.init_from or args.init_run:
        if args.init_run:
            init_path, init_config_path = resolve_init_checkpoint(
                out_dir, str(out_dir / f"run_{args.init_run}"), args.init_checkpoint
            )
        else:
            init_path, init_config_path = resolve_init_checkpoint(
                out_dir, args.init_from, args.init_checkpoint
            )
        warm_payload = load_checkpoint(init_path)
        apply_checkpoint_arch_to_args(
            args, warm_payload, allow_block_override=cli_flag_present("--block-size")
        )
        console.print(
            f"[cyan]Warm start:[/] {init_path} (step {warm_payload.get('step', 0)})"
        )

    if args.run == "auto":
        args.run = next_run_id(out_dir)
        console.print(f"[cyan]Auto-selected run id: {args.run}[/]")
    prolog_requested = bool(getattr(args, "prolog", False))
    if prolog_requested and args.tokenizer != "prolog":
        console.print(
            "[cyan]Prolog mode:[/] switching tokenizer to 'prolog' "
            "(case-preserving Prolog tokens)"
        )
        args.tokenizer = "prolog"
    validate_train_args(args)
    run_dir = out_dir / f"run_{args.run}"
    data_path = pathlib.Path(args.data).expanduser().resolve()
    if prolog_requested and not args.resume and not cli_flag_present("--data"):
        prolog_data_path = out_dir / f"prolog_corpus_run_{args.run}.pl"
        if (
            not prolog_data_path.exists()
            or not prolog_world.prolog_sidecar_for(prolog_data_path).exists()
        ):
            written = prolog_world.write_prolog_corpus(
                prolog_data_path,
                count=max(1, int(getattr(args, "prolog_programs", 80))),
                seed=int(getattr(args, "seed", 1337)),
                max_depth=max(1, int(getattr(args, "prolog_depth", 8))),
                queries_per_program=max(1, int(getattr(args, "prolog_queries", 3))),
            )
            console.print(
                f"[cyan]Prolog corpus generated:[/] {written['programs']} programs · "
                f"{written['examples']} query/answer examples · {written['bytes']:,} bytes"
            )
        data_path = prolog_data_path.resolve()
        console.print(f"[cyan]Prolog mode:[/] using generated Prolog corpus {data_path}")
    elif prolog_requested and not args.resume:
        if not prolog_world.is_prolog_path(data_path):
            ontology = load_semantic_ontology(data_path)
            if ontology is not None:
                prolog_data_path = out_dir / f"prolog_corpus_run_{args.run}.pl"
                if (
                    not prolog_data_path.exists()
                    or not prolog_world.prolog_sidecar_for(prolog_data_path).exists()
                ):
                    written = prolog_world.write_prolog_corpus_from_ontology(
                        prolog_data_path,
                        ontology.nodes,
                        count=max(1, int(getattr(args, "prolog_programs", 80))),
                        seed=int(getattr(args, "seed", 1337)),
                        max_depth=max(1, int(getattr(args, "prolog_depth", 8))),
                        queries_per_program=max(1, int(getattr(args, "prolog_queries", 3))),
                    )
                    console.print(
                        f"[cyan]Prolog corpus from ontology:[/] {written['programs']} programs · "
                        f"{written['examples']} query/answer examples · {written['bytes']:,} bytes"
                    )
                data_path = prolog_data_path.resolve()
                console.print(f"[cyan]Prolog mode:[/] converted ontology to Prolog corpus {data_path}")
            else:
                raise UserError(
                    f"Prolog mode needs a Prolog corpus (.pl) or an ontology sidecar: {data_path}",
                    "Omit --data to generate a fresh Prolog corpus automatically, or pass a .pl file.",
                )
    if args.resume:
        model_config = ModelConfig(**_filter_dataclass(ModelConfig, resume_payload["model_config"]))
        train_config = TrainConfig(**_filter_dataclass(TrainConfig, resume_payload["train_config"]))
        train_config.no_continue_prompt = args.no_continue_prompt
        if args.train_forever:
            train_config.train_forever = True
        if args.early_stop_patience > 0:
            train_config.early_stop_patience = args.early_stop_patience
        if prolog_requested:
            train_config.prolog = True
        tokenizer = WordTokenizer.from_dict(resume_payload["tokenizer"])
        if train_config.prolog and tokenizer.mode != "prolog":
            raise UserError(
                "Cannot resume a non-Prolog run in Prolog mode.",
                "Start a new run with --prolog instead of resuming this run.",
            )
        config_path = run_dir / "config.json"
        if args.data == str(DEFAULT_DATA) and config_path.exists():
            try:
                saved_data = safe_json_load(config_path).get("data")
                if saved_data:
                    data_path = pathlib.Path(saved_data).expanduser().resolve()
                    console.print(f"[dim]Using data path from run config: {data_path}[/]")
            except UserError:
                pass
        console.print(f"[cyan]Resuming run {args.run} from step {resume_payload['step']}.[/]")
        console.print("[dim]Architecture and optimizer settings are loaded from the checkpoint.[/]")
        console.print("[dim]Data is re-read below; --epochs or --steps can extend the run.[/]")
    elif warm_payload is not None:
        if run_dir.exists():
            raise UserError(
                f"Run folder already exists: {run_dir}",
                "Choose another --run id (for example --run 002) or pass --resume to continue it.",
            )
        if args.data == str(DEFAULT_DATA) and init_config_path is not None:
            try:
                saved_data = safe_json_load(init_config_path).get("data")
                if saved_data:
                    data_path = pathlib.Path(saved_data).expanduser().resolve()
                    console.print(f"[dim]Using data path from source run config: {data_path}[/]")
            except UserError:
                pass
        text = read_data_text(data_path)
        tokenizer = WordTokenizer.from_text(text, mode=args.tokenizer)
        model_config = ModelConfig(**_filter_dataclass(ModelConfig, warm_payload["model_config"]))
        model_config.vocab_size = len(tokenizer)
        model_config.block_size = args.block_size
        train_config = make_train_config(args, dtype_name)
        console.print(
            f"[cyan]Warm-starting a new run from step {warm_payload.get('step', 0)}.[/]"
        )
        console.print(
            "[dim]Transformer weights are copied, embeddings are remapped by token, "
            "and optimizer state is reset.[/]"
        )
        console.print(
            "[dim]Architecture and dropout come from the checkpoint; "
            "--epochs/--steps/--lr/--batch-size control the new run. "
            "Warm starts often work well with a smaller --lr (e.g. 3e-5 .. 1e-4).[/]"
        )
    else:
        if run_dir.exists():
            raise UserError(
                f"Run folder already exists: {run_dir}",
                "Choose another --run id (for example --run 002) or pass --resume to continue it.",
            )
        text = read_data_text(data_path)
        tokenizer = WordTokenizer.from_text(text, mode=args.tokenizer)
        model_config = ModelConfig(
            vocab_size=len(tokenizer),
            block_size=args.block_size,
            n_layer=args.layers,
            n_head=args.heads,
            n_embd=args.embd,
            mlp_mult=args.mlp_mult,
            mlp_size=args.mlp_size,
            dropout=args.dropout,
            bias=not args.no_bias,
            tie_weights=not args.no_tie_weights,
        )
        train_config = make_train_config(args, dtype_name)

    if getattr(args, "prolog", False):
        train_config.prolog = True
    if train_config.prolog:
        if not tokenizer.mode == "prolog" and resume_payload is None:
            tokenizer = WordTokenizer.from_text(read_data_text(data_path), mode="prolog")
        if not data_path.exists() and not train_config.prolog_programs:
            train_config.prolog_programs = 80
        if not data_path.exists() or not prolog_world.prolog_sidecar_for(data_path).exists():
            if train_config.prolog:
                written = prolog_world.write_prolog_corpus(
                    data_path,
                    count=max(1, int(getattr(train_config, "prolog_programs", 80))),
                    seed=int(getattr(train_config, "seed", 1337)),
                    max_depth=max(1, int(getattr(train_config, "prolog_depth", 8))),
                    queries_per_program=max(1, int(getattr(train_config, "prolog_queries", 3))),
                )
                console.print(
                    f"[cyan]Prolog corpus regenerated:[/] {written['path']} "
                    f"({written['programs']} programs, {written['examples']} examples)"
                )
    train_config.device = device_name
    train_config.dtype = dtype_name
    train_config.no_plot = args.no_plot
    token_weights = token_weight_vector(tokenizer) if train_config.content_loss else None

    text = read_data_text(data_path)
    prolog_data_stream = train_config.prolog or prolog_world.is_prolog_path(data_path)
    if train_config.curriculum and not prolog_data_stream:
        train_data, val_data = build_curriculum_data(
            text, tokenizer, seed=train_config.seed
        )
        console.print(
            "[dim]Curriculum enabled: simple sentences first, long combinations later.[/]"
        )
    else:
        if prolog_data_stream and train_config.curriculum:
            console.print(
                "[dim]Prolog mode: curriculum disabled so programs, queries and answers "
                "stay in their real sequential order.[/]"
            )
        train_data, val_data = (
            encode_prolog_split(text, tokenizer, model_config.block_size)
            if prolog_data_stream
            else encode_and_split(text, tokenizer)
        )
    if len(train_data) <= model_config.block_size + 1:
        raise UserError(
            f"Training split has only {len(train_data)} tokens but block size is {model_config.block_size}.",
            "Lower --block-size or use a larger data file.",
        )
    if len(val_data) <= model_config.block_size + 1:
        raise UserError(
            f"Validation split has only {len(val_data)} tokens but block size is {model_config.block_size}.",
            "Lower --block-size or use a larger data file.",
        )

    prolog_context = None
    semantic_context = None
    if train_config.prolog or prolog_world.is_prolog_path(data_path):
        prolog_context = prolog_world.load_prolog_context(data_path)
    if prolog_context is not None:
        semantic_context = None
        summary = prolog_context.summary_dict()
        console.print(
            f"[cyan]Prolog mode active:[/] {summary['program_count']} programs · "
            f"{summary['example_count']} query/answer examples · "
            f"max depth {summary['max_depth']} · "
            f"{'logically consistent' if summary['consistent'] else 'INCONSISTENT'} · "
            f"dictionary {len(summary.get('dictionary', {}).get('atoms', {}))} program maps"
        )
        quality_tests = build_prolog_quality_tests(prolog_context, train_config.quality_count)
        console.print(
            f"[dim]Prolog quality check: {len(quality_tests)} executed queries "
            f"(target --quality-count {train_config.quality_count}); "
            "ground truth comes from real Prolog resolution.[/]"
        )
    else:
        semantic_context = build_semantic_context(data_path)
        if semantic_context is None:
            console.print("[dim]Semantic check: no ontology sidecar for this data file.[/]")
        quality_tests = build_quality_tests(semantic_context, train_config.quality_count)
        console.print(
            f"[dim]Content-quality check: {len(quality_tests)} sentences "
            f"(target --quality-count {train_config.quality_count}).[/]"
        )

    def training_batch(step_index: int):
        if train_config.curriculum and not prolog_data_stream:
            fraction = 0.2 + 0.8 * min(1.0, step_index / max(1, train_config.steps))
            return get_curriculum_batch(
                train_data,
                model_config.block_size,
                train_config.batch_size,
                rng,
                fraction,
            )
        return get_batch(
            train_data, model_config.block_size, train_config.batch_size, rng
        )

    tokens_per_step = train_config.batch_size * model_config.block_size * train_config.grad_accum
    steps_per_epoch = max(1, len(train_data) // max(1, tokens_per_step))
    train_config.steps_per_epoch = steps_per_epoch

    approx_start = int(resume_payload["step"]) + 1 if resume_payload is not None else 0
    if train_config.train_forever:
        train_config.epochs = 0
        horizon_epochs = max(100, train_config.early_stop_patience * 2)
        train_config.steps = approx_start + steps_per_epoch * horizon_epochs
        console.print(
            f"[cyan]Train-forever enabled:[/] early stop after "
            f"{train_config.early_stop_patience} epochs without improvement."
        )
    elif resume_payload is not None:
        if args.epochs > 0:
            train_config.epochs = args.epochs
            train_config.steps = int(math.ceil(args.epochs * steps_per_epoch))
        elif args.steps > 0:
            train_config.steps = args.steps
        elif train_config.steps <= 0:
            train_config.steps = 500
    else:
        if train_config.epochs > 0:
            train_config.steps = int(math.ceil(train_config.epochs * steps_per_epoch))
        elif train_config.steps <= 0:
            train_config.steps = max(500, min(5000, steps_per_epoch // 2))
            console.print(
                f"[dim]No --steps/--epochs given: using {train_config.steps} steps "
                f"(≈ {train_config.steps / max(1, steps_per_epoch):.2f} epoch(s); "
                "pass --epochs or --steps to override).[/]"
            )

    if train_config.warmup > train_config.steps:
        raise UserError(
            f"--warmup ({train_config.warmup}) exceeds the total number of steps ({train_config.steps}).",
            "Lower --warmup, increase --epochs/--steps, or lower --batch-size/--block-size.",
        )

    rng = np.random.default_rng(train_config.seed)
    random.seed(train_config.seed)

    start_step = 0
    best_val: Optional[float] = None
    history: Dict[str, List[Tuple[int, float]]] = {"train": [], "val": []}

    warm_stats: Optional[Dict[str, Any]] = None
    if resume_payload is not None:
        params = resume_payload["params"]
        optimizer = AdamW(params, train_config.beta1, train_config.beta2)
        optimizer.load_state_dict(resume_payload["optimizer"])
        start_step = int(resume_payload["step"]) + 1
        best_val = resume_payload.get("best_val")
        loaded_history = resume_payload.get("history") or {}
        history["train"] = [tuple(x) for x in loaded_history.get("train", [])]
        history["val"] = [tuple(x) for x in loaded_history.get("val", [])]
    elif warm_payload is not None:
        params, warm_stats = warm_start_params(
            warm_payload, model_config, tokenizer, rng, dtype
        )
        optimizer = AdamW(params, train_config.beta1, train_config.beta2)
        run_dir.mkdir(parents=True, exist_ok=False)
        console.print(
            f"[green]Warm start:[/] copied {warm_stats['copied_params']} tensors · "
            f"mapped {warm_stats['mapped_tokens']} tokens · "
            f"{warm_stats['new_tokens']} new tokens · "
            f"context {warm_stats['old_context']} -> {warm_stats['new_context']} · "
            f"vocab {warm_stats['old_vocab']} -> {warm_stats['new_vocab']}"
        )
        if warm_stats["skipped_params"]:
            console.print(
                f"[yellow]Skipped tensors:[/] {', '.join(warm_stats['skipped_params'])}"
            )
    else:
        params = init_params(model_config, rng, dtype)
        optimizer = AdamW(params, train_config.beta1, train_config.beta2)
        run_dir.mkdir(parents=True, exist_ok=False)

    extra_config: Optional[Dict[str, Any]] = None
    if warm_stats is not None:
        extra_config = {
            "warm_start": True,
            "init_from": str(init_path) if init_path is not None else None,
            "init_step": warm_stats["old_step"],
            "init_best_val": warm_stats["old_best_val"],
            "init_stats": warm_stats,
        }
    ensure_run_artifacts(
        run_dir,
        args.run,
        data_path,
        model_config,
        train_config,
        tokenizer,
        extra=extra_config,
    )
    if train_config.prolog:
        prolog_bundle = ensure_prolog_run_artifacts(
            run_dir, train_config, prolog_context, semantic_context, data_path
        )
        if prolog_bundle is not None:
            console.print(
                f"[green]Prolog dict written:[/] {prolog_bundle.get('dictionary_path')} "
                f"(consistent={prolog_bundle.get('consistent')})"
            )
            if prolog_bundle.get("source_program"):
                console.print(
                    Panel(
                        Text(str(prolog_bundle["source_program"]).rstrip() + "\n% answers: " + ", ".join(
                            f"{item.get('query')} -> {item.get('answer')}"
                            for item in (prolog_bundle.get("source_answers") or [])[:4]
                        )),
                        title="[bold cyan]Prolog source program (live mode)[/]",
                        border_style="cyan",
                        box=box.ROUNDED,
                    )
                )

    torch_trainer = None
    if backend == "torch":
        try:
            torch_trainer = TorchTrainer(
                params, model_config, train_config, device_name
            )
            console.print(
                f"[green]GPU backend:[/] {device_detail} · torch training active"
            )
        except Exception as exc:
            console.print(
                f"[yellow]GPU backend could not start ({exc}); falling back to CPU.[/]"
            )
            backend = "numpy"
            device_name = "cpu"
            train_config.device = "cpu"
            torch_trainer = None
    if torch_trainer is None:
        console.print(f"[dim]Backend selected:[/] autograd + numpy (CPU) · {device_detail}")
        if shutil.which("nvidia-smi") is not None:
            console.print(
                Panel(
                    Text(
                        "NVIDIA GPU detected but the GPU backend is NOT active.\n"
                        f"Reason: {device_detail}\n\n"
                        "Run: python3 worldllm.py doctor\n"
                        "Install/fix PyTorch or pass --device cpu to acknowledge CPU training.",
                        style="yellow",
                    ),
                    title="[bold yellow]GPU NOT ACTIVE[/]",
                    border_style="yellow",
                    box=box.ROUNDED,
                )
            )
    if getattr(args, "require_gpu", False) and torch_trainer is None:
        raise UserError(
            "GPU training was required, but the GPU backend is not active.",
            f"Reason: {device_detail}. Run `python3 worldllm.py doctor` and install a CUDA PyTorch wheel.",
        )

    device_label = (
        device_detail if torch_trainer is not None else "CPU · autograd+numpy"
    )

    if start_step >= train_config.steps:
        raise UserError(
            f"Training is already at step {start_step - 1}, but --steps is {train_config.steps}.",
            "Increase --steps to continue training, or use `sample --run ...` / `play --run ...`.",
        )

    print_model_summary(params, model_config, train_config, tokenizer)
    console.print(
        f"[bold cyan]Run:[/] {run_dir}\n"
        f"[bold cyan]Data:[/] {data_path} ({human_int(len(train_data) + len(val_data))} tokens)\n"
        f"[bold cyan]Backend:[/] {('torch ' + device_name) if torch_trainer is not None else 'autograd + numpy (CPU)'}   "
        f"[bold cyan]Dtype:[/] {dtype_name}   "
        f"[bold cyan]Tokenizer:[/] {tokenizer.mode}\n"
        f"[bold cyan]Epochs:[/] {train_config.epochs}   "
        f"[bold cyan]Steps/epoch:[/] {train_config.steps_per_epoch}   "
        f"[bold cyan]Total steps:[/] {train_config.steps}   [bold cyan]Start:[/] {start_step}"
    )

    metrics_path = run_dir / "metrics.jsonl"
    samples_path = run_dir / "samples.txt"
    last_path = run_dir / "model_last.pkl"
    best_path = run_dir / "model_best.pkl"

    def do_eval(step: int) -> Optional[float]:
        eval_rng = np.random.default_rng(train_config.seed + 12345)
        total = 0.0
        count = 0
        for _ in range(train_config.eval_batches):
            x, y = get_batch(val_data, model_config.block_size, train_config.batch_size, eval_rng)
            loss_fn = loss_fn_for_batch(
                model_config, x, y, train=False, rng=None, token_weights=token_weights
            )
            loss = loss_fn(pack_params(params))
            total += float(loss)
            count += 1
        return total / count if count else None

    web_holder: Dict[str, Any] = {"web": None}

    def do_sample(step: int) -> List[Tuple[str, str, int, bool, str]]:
        current_web = web_holder.get("web")
        if current_web is not None and current_web.reload_requested and not getattr(args, "no_auto_reload", False):
            perform_auto_reload(step, "reload requested")
        if prolog_context is not None:
            prompts = build_prolog_prompt_examples(
                prolog_context, max(1, train_config.sample_count)
            )
            results = generate_prolog_examples(
                params,
                model_config,
                tokenizer,
                prolog_context,
                prompts,
                train_config.sample_max_words,
                train_config.sample_temperature,
                train_config.sample_top_k,
                train_config.seed + step,
            )
        else:
            prompts = build_prompt_examples(
                semantic_context, max(1, train_config.sample_count)
            ) or DEFAULT_PROMPTS[: max(1, train_config.sample_count)]
            results = generate_examples(
                params,
                model_config,
                tokenizer,
                prompts,
                train_config.sample_max_words,
                train_config.sample_temperature,
                train_config.sample_top_k,
                train_config.seed + step,
                context=semantic_context,
            )
        samples_path.parent.mkdir(parents=True, exist_ok=True)
        with samples_path.open("a", encoding="utf-8") as handle:
            handle.write(f"\n[step {step}] {now()}\n")
            for item in results:
                prompt, continuation, words, correct, rule = item[:5]
                branches = item[5] if len(item) > 5 else []
                status = "correct" if correct else "wrong"
                handle.write(f"prompt: {prompt}\n")
                handle.write(f"continuation: {continuation} ({words} words)\n")
                handle.write(f"check: {status} | {rule}\n")
                if branches:
                    handle.write(
                        "top5: "
                        + ", ".join(
                            f"{alt.get('token', '?')} {float(alt.get('p', 0)):.3f}"
                            for alt in branches[:5]
                        )
                        + "\n"
                    )
        return results

    def do_semantic_check(step: int):
        current_web = web_holder.get("web")
        if current_web is not None and current_web.reload_requested and not getattr(args, "no_auto_reload", False):
            perform_auto_reload(step, "reload requested")
        if prolog_context is not None:
            return run_prolog_semantic_check(
                params,
                model_config,
                tokenizer,
                prolog_context,
                seed=train_config.seed + step,
                tests=quality_tests,
            )
        if semantic_context is None:
            return [], 0.0
        return run_semantic_check(
            params,
            model_config,
            tokenizer,
            semantic_context,
            seed=train_config.seed + step,
            tests=quality_tests,
        )

    initial_prompts = (
        build_prolog_prompt_examples(prolog_context)
        if prolog_context is not None
        else (build_prompt_examples(semantic_context) or DEFAULT_PROMPTS)
    )
    dashboard = Dashboard(
        run_label=args.run,
        model_config=model_config,
        train_config=train_config,
        dtype_name=dtype_name,
        total_params=param_count(params),
        prompts=initial_prompts,
        params=params,
        data_label=data_path.name,
        tokenizer_mode=tokenizer.mode,
    )
    dashboard.train_hist = list(history["train"])
    dashboard.val_hist = list(history["val"])
    dashboard.best_val = best_val
    if history["val"]:
        best_entry = min(history["val"], key=lambda item: item[1])
        dashboard.best_step = best_entry[0]
    dashboard.started = time.time()

    if resume_payload is not None:
        dashboard.step = start_step
        if history["train"]:
            dashboard.latest_train = history["train"][-1][1]
        if history["val"]:
            dashboard.latest_val = history["val"][-1][1]
        saved_state_path = run_dir / "dashboard_state.json"
        if saved_state_path.exists():
            try:
                saved = safe_json_load(saved_state_path)
                dashboard.examples = [
                    item for item in (saved.get("examples") or [])
                    if len(item) > 0 and " can" not in str(item[0])
                ]
                dashboard.examples_step = saved.get("examples_step")
                dashboard.semantic_results = list(saved.get("semantic_results") or [])
                dashboard.semantic_accuracy = saved.get("semantic_accuracy")
                dashboard.semantic_step = saved.get("semantic_step")
                dashboard.semantic_hist = [tuple(item) for item in (saved.get("semantic_hist") or [])]
                saved_metrics = saved.get("metrics") or {}
                dashboard.latest_train = saved_metrics.get("latest_train", dashboard.latest_train)
                dashboard.latest_val = saved_metrics.get("latest_val", dashboard.latest_val)
                dashboard.latest_lr = saved_metrics.get("latest_lr", dashboard.latest_lr)
                dashboard.latest_grad = saved_metrics.get("latest_grad", dashboard.latest_grad)
                dashboard.latest_tok_s = saved_metrics.get("latest_tok_s", dashboard.latest_tok_s)
            except UserError:
                pass
        # A deleted/incomplete dashboard state should not leave a resumed run
        # stuck on “waiting for the first sample”.
        if not dashboard.examples:
            dashboard.set_examples(do_sample(start_step))
        if not dashboard.semantic_results:
            resumed_semantic, resumed_accuracy = do_semantic_check(start_step)
            dashboard.set_semantic(resumed_semantic, resumed_accuracy)

    report_path = run_dir / "report.html"
    if _ACTIVE_WEB is not None and _ACTIVE_WEB.run_dir == run_dir:
        web = _ACTIVE_WEB
        web.model_config = model_config
        web.train_config = train_config
        web.tokenizer = tokenizer
        web.params = params
        web.prolog_context = prolog_world.load_prolog_context(data_path) if (
            train_config.prolog or prolog_world.is_prolog_path(data_path)
        ) else None
        web.semantic_context = (
            None if web.prolog_context is not None else build_semantic_context(data_path)
        )
    else:
        web = LiveWebDashboard(
            run_id=args.run,
            run_dir=run_dir,
            data_path=data_path,
            model_config=model_config,
            train_config=train_config,
            tokenizer=tokenizer,
            params=params,
        )
        if not args.no_web:
            web.start(args.web_port, getattr(args, "web_host", "0.0.0.0"))
        _ACTIVE_WEB = web
    web_holder["web"] = web
    dashboard.web_url = web.url
    if os.environ.get("WORLDLLM_RELOADED") == "1":
        console.print(
            "[green]New instance is active[/] · resumed after source update · "
            f"version {CODE_VERSION}"
        )
    if web.url:
        shown_urls = [web.url] + [url for url in (web.lan_urls or []) if url != web.url]
        if web.public_url and web.public_url not in shown_urls:
            shown_urls.append(web.public_url)
        exposure = ""
        if web.host in ("0.0.0.0", "::", ""):
            exposure = (
                "\nLAN exposure is enabled by default (no authentication). "
                "Use --web-host 127.0.0.1 for local-only."
            )
            if web.public_url:
                exposure += (
                    "\nPublic URL requires router port forwarding / firewall opening for this port."
                )
        console.print(
            Panel(
                Text(
                    "Live browser dashboard:\n"
                    + "\n".join(f"  {url}" for url in shown_urls)
                    + "\n\nOpen this URL in your browser. It updates live without reload."
                    + exposure
                    + f"\nStatic report: {report_path}",
                    style="cyan",
                ),
                title="[bold cyan]browser dashboard[/]",
                border_style="cyan",
                box=box.ROUNDED,
            )
        )
    else:
        console.print(
            Panel(
                Text(
                    "Browser dashboard disabled (--no-web).\n"
                    f"Static report will be written to: {report_path}",
                    style="yellow",
                ),
                title="[bold yellow]browser dashboard[/]",
                border_style="yellow",
                box=box.ROUNDED,
            )
        )

    last_web_update = 0.0

    def update_web(live_state: bool, force: bool = False) -> None:
        nonlocal last_web_update
        now_ts = time.time()
        if not force and now_ts - last_web_update < 0.75:
            return
        last_web_update = now_ts
        web.update(
            train_hist=dashboard.train_hist,
            val_hist=dashboard.val_hist,
            lr_hist=dashboard.lr_hist,
            examples=dashboard.examples,
            examples_step=dashboard.examples_step,
            semantic_results=dashboard.semantic_results,
            semantic_accuracy=dashboard.semantic_accuracy,
            semantic_step=dashboard.semantic_step,
            semantic_hist=dashboard.semantic_hist,
            best_val=dashboard.best_val,
            best_step=dashboard.best_step,
            step=dashboard.step,
            latest_train=dashboard.latest_train,
            latest_val=dashboard.latest_val,
            latest_lr=dashboard.latest_lr,
            latest_grad=dashboard.latest_grad,
            latest_tok_s=dashboard.latest_tok_s,
            elapsed=time.time() - dashboard.started,
            live=live_state,
            paused=bool(web.control.get("paused")),
            device_label=device_label,
            gpu_active=torch_trainer is not None,
            gpu_telemetry=torch_trainer.telemetry() if torch_trainer is not None else {},
            warm_start=warm_stats,
        )
        report_path.parent.mkdir(parents=True, exist_ok=True)
        if live_state and web.url:
            report_path.write_text(
                "<!doctype html><html><head><meta charset='utf-8'>"
                f"<meta http-equiv='refresh' content='0; url={web.url}'>"
                "<title>worldllm live</title></head>"
                "<body style='background:#020617;color:#e2e8f0;font-family:sans-serif;padding:40px'>"
                f"<p>Redirecting to the live dashboard: <a style='color:#4ade80' href='{web.url}'>{web.url}</a></p>"
                "</body></html>",
                encoding="utf-8",
            )
        else:
            report_path.write_text(web.static_html(), encoding="utf-8")

    update_web(True, force=True)

    milestones_path = run_dir / "milestones.json"
    reached_milestones: set = set()
    if milestones_path.exists():
        try:
            reached_milestones = set(safe_json_load(milestones_path).get("reached", []))
        except UserError:
            reached_milestones = set()

    def _space_rate(examples) -> Optional[float]:
        if not examples:
            return None
        hits = 0
        for item in examples:
            continuation = item[1]
            if re.search(r"[a-z]+ [a-z]+", continuation or ""):
                hits += 1
        return hits / len(examples)

    def _milestone_metrics(step: int) -> Dict[str, Any]:
        examples = dashboard.examples or []
        correct_count = sum(1 for item in examples if len(item) > 3 and item[3])
        return {
            "step": step,
            "train_loss": dashboard.latest_train,
            "val_loss": dashboard.latest_val,
            "best_val": dashboard.best_val,
            "semantic_accuracy": dashboard.semantic_accuracy,
            "correct_count": correct_count,
            "sample_count": len(examples),
            "space_rate": _space_rate(examples),
            "lr": dashboard.latest_lr,
            "grad_norm": dashboard.latest_grad,
            "tok_s": dashboard.latest_tok_s,
        }

    def _milestone_candidates(step: int):
        metrics = _milestone_metrics(step)
        examples = dashboard.examples or []
        candidates = []
        if examples and "start" not in reached_milestones:
            candidates.append(("start", "first observation", {}))
        space = metrics.get("space_rate")
        if space is not None:
            for key, threshold, label in (
                ("space_50", 0.5, "keeps spaces between words ≥ 50%"),
                ("space_80", 0.8, "keeps spaces between words ≥ 80%"),
                ("space_95", 0.95, "keeps spaces between words ≥ 95%"),
            ):
                if key not in reached_milestones and space >= threshold:
                    candidates.append((key, label, {"space_rate": space}))
        correct = metrics.get("correct_count") or 0
        total = metrics.get("sample_count") or 0
        for key, threshold in (
            ("samples_8", 8), ("samples_15", 15), ("samples_22", 22), ("samples_27", 27)
        ):
            if key not in reached_milestones and correct >= threshold:
                candidates.append(
                    (key, f"{threshold}/{max(total, threshold)} sentences correct", {"correct_count": correct, "sample_count": total})
                )
        semantic_accuracy = metrics.get("semantic_accuracy")
        if semantic_accuracy is not None:
            for key, threshold in (
                ("quality_25", 0.25),
                ("quality_50", 0.50),
                ("quality_75", 0.75),
                ("quality_90", 0.90),
            ):
                if key not in reached_milestones and semantic_accuracy >= threshold:
                    candidates.append(
                        (
                            key,
                            f"content quality ≥ {threshold * 100:.0f}%",
                            {"semantic_accuracy": semantic_accuracy},
                        )
                    )
        val_loss = metrics.get("val_loss")
        if val_loss is not None:
            for key, threshold in (
                ("loss_3_5", 3.5), ("loss_3_0", 3.0), ("loss_2_5", 2.5), ("loss_2_0", 2.0)
            ):
                if key not in reached_milestones and val_loss <= threshold:
                    candidates.append((key, f"validation loss ≤ {threshold:.1f}", {"val_loss": val_loss}))
        return candidates, metrics

    def maybe_save_milestones(step: int) -> None:
        nonlocal reached_milestones
        candidates, metrics = _milestone_candidates(step)
        if not candidates:
            return
        if len(candidates) > 1:
            keys = [item[0] for item in candidates]
            labels = [item[1] for item in candidates]
            extras: Dict[str, Any] = {"keys": keys, "labels": labels}
            for _key, _label, extra in candidates:
                extras.update(extra)
            candidates = [
                (f"milestones_step_{step}", " · ".join(labels), extras)
            ]
        dashboard.status = "saving milestone"
        update_web(True, force=True)
        try:
            atlas_data = _build_atlas(
                params, model_config, tokenizer, semantic_context,
                step, args.run, data_path.name,
            )
            for key, label, extra in candidates:
                meta = save_milestone(
                    run_dir,
                    key=key,
                    label=label,
                    step=step,
                    params=params,
                    model_config=model_config,
                    tokenizer=tokenizer,
                    train_config=train_config,
                    atlas_data=atlas_data,
                    examples=dashboard.examples or [],
                    semantic_results=dashboard.semantic_results or [],
                    metrics=metrics,
                    extra={**extra, "kind": "auto"},
                )
                reached_milestones.add(key)
                for original_key in (extra.get("keys") or []):
                    reached_milestones.add(original_key)
                console.print(
                    f"[magenta]milestone[/] {meta['label']} · step {step} · {meta['name']}"
                )
            milestones_path.write_text(
                json.dumps({"reached": sorted(reached_milestones)}, indent=2),
                encoding="utf-8",
            )
        except Exception as exc:
            console.print(f"[yellow]Milestone save failed:[/] {exc}")
        finally:
            dashboard.status = "training"
            update_web(True, force=True)

    tokens_per_step = train_config.batch_size * model_config.block_size * train_config.grad_accum
    smooth_tok_s = 0.0
    smooth_grad = 0.0
    lr_multiplier = float(resume_payload.get("lr_multiplier", 1.0)) if resume_payload else 1.0
    plateau_bad = 0
    gpu_step_reported = False

    def perform_auto_reload(step_value: int, reason: str) -> None:
        console.print(
            f"[magenta]{reason}[/] · stopping old instance, saving checkpoint at step {step_value} …"
        )
        save_checkpoint(
            last_path, params, optimizer, step_value, best_val,
            history, model_config, train_config, tokenizer, lr_multiplier,
        )
        update_web(True, force=True)
        console.print("[cyan]old instance stopped[/] · starting new instance with --resume …")
        if web.server is not None:
            try:
                web.server.shutdown()
                web.server.server_close()
            except Exception:
                pass
        restart_argv = _auto_reload_argv(args, web.port)
        os.environ["WORLDLLM_RELOADED"] = "1"
        sys.stdout.flush()
        sys.stderr.flush()
        os.execv(sys.executable, [sys.executable, str(SCRIPT_PATH), *restart_argv])

    try:
        with Live(
            dashboard.render(),
            console=console,
            refresh_per_second=4,
            screen=False,
            vertical_overflow="crop",
            transient=True,
        ) as live:
            save_checkpoint(
                last_path, params, optimizer, max(0, start_step - 1), best_val,
                history, model_config, train_config, tokenizer, lr_multiplier,
            )

            step = start_step
            last_completed_step = start_step - 1
            best_step = start_step - 1
            early_stop_info = None
            auto_reload_version = CODE_VERSION
            last_auto_reload_check = time.time()
            while step < train_config.steps:
                if web.reload_requested and not getattr(args, "no_auto_reload", False):
                    perform_auto_reload(step, "reload requested")
                if web.control.get("paused"):
                    dashboard.status = "paused"
                    live.update(dashboard.render())
                    update_web(True, force=True)
                    while web.control.get("paused"):
                        if web.reload_requested and not getattr(args, "no_auto_reload", False):
                            perform_auto_reload(step, "reload requested while paused")
                        time.sleep(0.2)
                    dashboard.status = "training"
                    live.update(dashboard.render())
                dashboard.status = "training"
                step_start = time.time()
                last_loss_value = None
                lr_now = train_config.lr * lr_scale(step, train_config) * lr_multiplier

                if torch_trainer is not None:
                    torch_trainer.begin_step()
                    for micro in range(train_config.grad_accum):
                        x, y = training_batch(step)
                        torch_trainer.accumulate(x, y, token_weights=token_weights)
                    grad_norm = torch_trainer.finish_step(lr_now, train_config.grad_clip)
                    torch_trainer.sync_to_numpy(params)
                    last_completed_step = step
                    last_loss_value = torch_trainer.last_loss
                    if torch_trainer.steps_done == 1 and not gpu_step_reported:
                        telemetry = torch_trainer.telemetry()
                        console.print(
                            Panel(
                                Text(
                                    f"GPU ACTIVE: {device_detail}\n"
                                    f"first optimizer step verified · loss {last_loss_value:.4f} · "
                                    f"grad norm {grad_norm:.4f}\n"
                                    f"device {telemetry.get('device')} · "
                                    f"memory {telemetry.get('allocated_mb', '?')} MB allocated / "
                                    f"{telemetry.get('reserved_mb', '?')} MB reserved",
                                    style="green",
                                ),
                                title="[bold green]GPU training verified[/]",
                                border_style="green",
                                box=box.ROUNDED,
                            )
                        )
                        gpu_step_reported = True
                else:
                    collected_grads = None
                    for micro in range(train_config.grad_accum):
                        x, y = training_batch(step)
                        loss_fn = loss_fn_for_batch(
                            model_config,
                            x,
                            y,
                            train=True,
                            rng=rng,
                            l1_lambda=train_config.l1_lambda,
                            l2_lambda=train_config.l2_lambda,
                            token_weights=token_weights,
                        )
                        flat = pack_params(params)
                        loss = loss_fn(flat)
                        grads_flat = grad(loss_fn)(flat)
                        grads = {name: g for name, g in zip(PARAM_NAMES, grads_flat)}
                        if collected_grads is None:
                            collected_grads = {k: v / train_config.grad_accum for k, v in grads.items()}
                        else:
                            for key in collected_grads:
                                collected_grads[key] += grads[key] / train_config.grad_accum
                        last_loss_value = float(loss)

                    if collected_grads is None:
                        raise UserError("No gradients were produced.")

                    grad_norm = clip_grads(collected_grads, train_config.grad_clip)
                    optimizer.step(params, collected_grads, lr_now, train_config.weight_decay)
                    last_completed_step = step

                step_time = max(1e-9, time.time() - step_start)
                tok_s = tokens_per_step / step_time
                smooth_tok_s = tok_s if smooth_tok_s == 0 else 0.9 * smooth_tok_s + 0.1 * tok_s
                smooth_grad = grad_norm if smooth_grad == 0 else 0.9 * smooth_grad + 0.1 * grad_norm
                train_loss = last_loss_value if last_loss_value is not None else float("nan")

                if math.isnan(train_loss) or math.isinf(train_loss):
                    raise UserError(
                        f"Training loss became {train_loss} at step {step}.",
                        "Lower --lr, increase --warmup, or check that world.txt is clean.",
                    )

                dashboard.add_train(step, train_loss, lr_now, smooth_tok_s, smooth_grad)
                history["train"].append((step, train_loss))

                should_log = step % train_config.log_interval == 0 or step == train_config.steps - 1
                should_eval = step % train_config.eval_interval == 0 or step == train_config.steps - 1
                should_sample = (
                    train_config.sample_interval > 0
                    and (step % train_config.sample_interval == 0 or step == train_config.steps - 1)
                )
                should_save = step % train_config.save_interval == 0 or step == train_config.steps - 1

                if should_log and not should_eval and not should_sample:
                    live.update(dashboard.render())

                if should_eval:
                    dashboard.status = "evaluating"
                    live.update(dashboard.render())
                    val_loss = do_eval(step)
                    if val_loss is not None:
                        if math.isnan(val_loss) or math.isinf(val_loss):
                            raise UserError(
                                f"Validation loss became {val_loss} at step {step}.",
                                "Lower --lr, increase --warmup, or check the data.",
                            )
                        dashboard.add_val(step, val_loss)
                        history["val"].append((step, val_loss))
                        append_jsonl(
                            metrics_path,
                            {
                                "time": now(),
                                "step": step,
                                "train_loss": train_loss,
                                "val_loss": val_loss,
                                "lr": lr_now,
                                "tok_s": smooth_tok_s,
                                "grad_norm": smooth_grad,
                            },
                        )
                        improved = best_val is None or val_loss < best_val
                        if improved:
                            best_val = val_loss
                            best_step = step
                            plateau_bad = 0
                            save_checkpoint(
                                best_path, params, optimizer, step, best_val,
                                history, model_config, train_config, tokenizer, lr_multiplier,
                            )
                        else:
                            plateau_bad += 1
                            if (
                                train_config.lr_schedule == "plateau"
                                and train_config.plateau_patience > 0
                                and plateau_bad >= train_config.plateau_patience
                            ):
                                floor = train_config.min_lr / train_config.lr if train_config.lr > 0 else 0.0
                                new_multiplier = max(floor, lr_multiplier * train_config.plateau_factor)
                                if new_multiplier < lr_multiplier:
                                    lr_multiplier = new_multiplier
                                    plateau_bad = 0
                                    dashboard.status = (
                                        f"plateau lr -> {train_config.lr * lr_multiplier:.2e}"
                                    )
                                    live.update(dashboard.render())
                        if train_config.early_stop_patience > 0:
                            patience_steps = train_config.early_stop_patience * steps_per_epoch
                            if step - best_step >= patience_steps:
                                early_stop_info = (step, best_step, best_val)
                                dashboard.status = "early stop"
                                live.update(dashboard.render())
                                break

                if should_sample:
                    dashboard.status = "sampling examples"
                    live.update(dashboard.render())
                    results = do_sample(step)
                    dashboard.set_examples(results)
                    semantic_results, semantic_accuracy = do_semantic_check(step)
                    dashboard.set_semantic(semantic_results, semantic_accuracy)
                    dashboard.status = "training"
                    live.update(dashboard.render())
                    maybe_save_milestones(step)

                if should_eval and (dashboard.examples or dashboard.semantic_results):
                    maybe_save_milestones(step)

                if should_save:
                    save_checkpoint(
                        last_path, params, optimizer, step, best_val,
                        history, model_config, train_config, tokenizer, lr_multiplier,
                    )

                if should_eval or should_sample or should_save or should_log:
                    live.update(dashboard.render())
                update_web(True)
                if should_eval or should_sample or should_save:
                    update_web(True, force=True)

                if not getattr(args, "no_auto_reload", False) and (
                    web.reload_requested or time.time() - last_auto_reload_check >= 2.0
                ):
                    last_auto_reload_check = time.time()
                    current_version = code_version()
                    if web.reload_requested:
                        perform_auto_reload(step, "reload requested")
                    if current_version != auto_reload_version:
                        auto_reload_version = current_version
                        perform_auto_reload(
                            step,
                            f"source change detected · {current_version}",
                        )

                step += 1
                if train_config.train_forever and step >= train_config.steps:
                    train_config.steps += max(1, steps_per_epoch) * 100
                    live.update(dashboard.render())

            final_step = last_completed_step if last_completed_step >= 0 else 0
            save_checkpoint(
                last_path, params, optimizer, final_step, best_val,
                history, model_config, train_config, tokenizer, lr_multiplier,
            )
            dashboard.status = "done"
            live.update(dashboard.render())

        console.print()
        if early_stop_info is not None:
            stop_step, best_step_value, best_val_value = early_stop_info
            stop_epoch = stop_step / steps_per_epoch if steps_per_epoch else 0.0
            best_epoch = best_step_value / steps_per_epoch if steps_per_epoch else 0.0
            console.print(
                Panel(
                    Text(
                        f"Early stopping at step {stop_step} (epoch {stop_epoch:.2f}).\n"
                        f"No validation improvement for {train_config.early_stop_patience} epochs.\n"
                        f"Best val loss {best_val_value:.6f} at step {best_step_value} "
                        f"(epoch {best_epoch:.2f}).",
                        style="yellow",
                    ),
                    title="[bold yellow]early stop[/]",
                    border_style="yellow",
                )
            )
        final_plot_width = max(40, console.width - 4)
        if not train_config.no_plot:
            console.print(
                Panel(
                    Text.from_ansi(
                        make_loss_plot(
                            dashboard.train_hist,
                            dashboard.val_hist,
                            width=final_plot_width,
                            height=14,
                            current_step=dashboard.step,
                            steps_per_epoch=train_config.steps_per_epoch,
                            current_lr=None,
                        )
                    ),
                    title="final loss",
                    border_style="green",
                    box=box.ROUNDED,
                )
            )
            console.print()
        if not dashboard.examples:
            final_examples = do_sample(dashboard.step)
            dashboard.set_examples(final_examples)
        final_semantic_results, final_semantic_accuracy = do_semantic_check(dashboard.step)
        dashboard.set_semantic(final_semantic_results, final_semantic_accuracy)
        update_web(False, force=True)
        final_epoch = (
            dashboard.step / train_config.steps_per_epoch
            if train_config.steps_per_epoch > 0
            else 0.0
        )
        semantic_correct = sum(1 for item in final_semantic_results if len(item) > 3 and item[3])
        semantic_total = len(final_semantic_results)
        summary = Table.grid(padding=(0, 2))
        summary.add_column(style="cyan", no_wrap=True)
        summary.add_column(style="green")
        summary_rows = [
            ("step", str(dashboard.step)),
            ("epoch", f"{final_epoch:.2f}"),
            ("best val loss", f"{best_val:.6f}" if best_val is not None else "n/a"),
            (
                "semantic",
                f"{semantic_correct}/{semantic_total} correct "
                f"({final_semantic_accuracy * 100:.1f}%)",
            ),
            ("last checkpoint", str(last_path)),
            ("best checkpoint", str(best_path) if best_path.exists() else "(no validation yet)"),
            ("metrics", str(metrics_path)),
            ("samples", str(samples_path)),
            ("live report", web.url if web.url else "off (--no-web)"),
            ("static report", str(report_path)),
        ]
        for key, value in summary_rows:
            summary.add_row(key, str(value))
        console.print(
            Panel(
                summary,
                title="[bold green]training complete[/]",
                border_style="green",
                box=box.ROUNDED,
            )
        )
        if console.is_terminal and not train_config.no_continue_prompt:
            while True:
                try:
                    answer = console.input(
                        "[bold cyan]Continue training?[/] Enter extra epochs (e.g. 5), "
                        "or press Enter to finish: "
                    ).strip()
                except (EOFError, KeyboardInterrupt):
                    console.print("\n[dim]finished[/]")
                    return
                if not answer or answer.lower() in ("q", "quit", "done"):
                    return
                try:
                    extra_epochs = int(answer)
                except ValueError:
                    console.print(
                        "[red]Enter an integer number of epochs, or press Enter to finish.[/]"
                    )
                    continue
                if extra_epochs <= 0:
                    return
                current_step = dashboard.step
                new_target = current_step + 1 + extra_epochs * max(1, steps_per_epoch)
                new_args = argparse.Namespace(**vars(args))
                new_args.resume = True
                new_args.run = args.run
                new_args.data = str(data_path)
                new_args.steps = new_target
                new_args.epochs = 0
                new_args.train_forever = False
                new_args.early_stop_patience = train_config.early_stop_patience
                new_args.no_continue_prompt = train_config.no_continue_prompt
                console.print(
                    f"[cyan]Continuing run {args.run}:[/] {extra_epochs} more epochs "
                    f"(target {new_target} steps)."
                )
                run_training(new_args)
                return
    except KeyboardInterrupt:
        console.print("\n[yellow]Interrupted. Saving the current checkpoint ...[/]")
        try:
            save_checkpoint(
                last_path, params, optimizer, dashboard.step, best_val,
                history, model_config, train_config, tokenizer, lr_multiplier,
            )
            console.print(f"[green]Saved: {last_path}[/]")
        except Exception as exc:
            console.print(f"[red]Could not save checkpoint: {exc}[/]")
        raise SystemExit(130)
    except MemoryError:
        die(
            "Out of memory while building the computation graph.",
            "Reduce --batch-size, --block-size, --embd or --layers.\n"
            "You can also use --grad-accum to keep the effective batch size smaller.",
            title="out of memory",
        )
    except UserError:
        raise
    except Exception:
        console.print(Panel(traceback.format_exc(), title="[bold red]unexpected error[/]", border_style="red"))
        die(
            "Training stopped because of an unexpected error.",
            "Read the traceback above. If it is a model-size issue, try smaller "
            "--batch-size / --block-size / --embd / --layers.",
        )


# ---------------------------------------------------------------------------
# sample / play / list / summary / eval
# ---------------------------------------------------------------------------


def resolve_run_dir(out_dir: pathlib.Path, run: str) -> pathlib.Path:
    if not VALID_RUN_RE.fullmatch(run):
        raise UserError(
            f"Invalid run id: {run!r}",
            "Use only letters, digits, dot, dash and underscore.",
        )
    return out_dir / f"run_{run}"


def data_path_for_run(run_dir: pathlib.Path) -> pathlib.Path:
    config_path = run_dir / "config.json"
    if config_path.exists():
        try:
            saved = safe_json_load(config_path).get("data")
            if saved:
                return pathlib.Path(saved).expanduser().resolve()
        except UserError:
            pass
    return DEFAULT_DATA


def run_sample(args: argparse.Namespace) -> None:
    run_dir = resolve_run_dir(pathlib.Path(args.out).expanduser().resolve(), args.run)
    params, tokenizer, model_config, train_config, payload, ckpt_path = load_run(
        run_dir, args.checkpoint
    )
    console.print(f"[cyan]Loaded[/] {ckpt_path} [dim](step {payload.get('step', '?')})[/]")
    print_model_summary(params, model_config, train_config, tokenizer)

    if args.interactive:
        run_play_loop(
            params,
            model_config,
            tokenizer,
            args.max_words,
            args.temperature,
            args.top_k,
            args.seed,
        )
        return
    data_path = data_path_for_run(run_dir)
    prolog_context = (
        prolog_world.load_prolog_context(data_path)
        if data_path.exists() and (getattr(train_config, "prolog", False) or prolog_world.is_prolog_path(data_path))
        else None
    )
    if prolog_context is not None:
        prompts = (
            list(args.prompt)
            if args.prompt
            else build_prolog_prompt_examples(prolog_context, args.count)
        )
        examples = generate_prolog_examples(
            params,
            model_config,
            tokenizer,
            prolog_context,
            prompts,
            args.max_words,
            args.temperature,
            args.top_k,
            args.seed,
        )
        print_sample_table(examples, title=f"run {args.run} Prolog samples")
        return
    semantic_context = build_semantic_context(data_path) if data_path.exists() else None
    prompts = (
        list(args.prompt)
        if args.prompt
        else (build_prompt_examples(semantic_context, args.count) or list(DEFAULT_PROMPTS[: args.count]))
    )
    examples = generate_examples(
        params,
        model_config,
        tokenizer,
        prompts,
        args.max_words,
        args.temperature,
        args.top_k,
        args.seed,
        context=semantic_context,
    )
    print_sample_table(examples, title=f"run {args.run} samples")


def run_play_loop(
    params: Dict[str, np.ndarray],
    model_config: ModelConfig,
    tokenizer: WordTokenizer,
    max_words: int,
    temperature: float,
    top_k: int,
    seed: int,
) -> None:
    console.print(
        Panel(
            Text(
                "Interactive world-model play.\n"
                "Commands: :quit  :temp 0.7  :topk 20  :max 20  :help",
                style="cyan",
            ),
            title="[bold]play[/]",
            border_style="cyan",
        )
    )
    temperature = float(temperature)
    top_k = int(top_k)
    max_words = int(max_words)
    counter = 0
    while True:
        try:
            prompt = console.input("[bold cyan]prompt>[/] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]bye[/]")
            return
        if not prompt:
            continue
        if prompt in (":quit", ":q", ":exit"):
            console.print("[dim]bye[/]")
            return
        if prompt == ":help":
            console.print("commands: :quit :temp <n> :topk <n> :max <n>")
            continue
        if prompt.startswith(":temp "):
            try:
                temperature = float(prompt.split(maxsplit=1)[1])
                console.print(f"temperature = {temperature}")
            except ValueError:
                console.print("[red]usage: :temp 0.7[/]")
            continue
        if prompt.startswith(":topk "):
            try:
                top_k = int(prompt.split(maxsplit=1)[1])
                console.print(f"top_k = {top_k}")
            except ValueError:
                console.print("[red]usage: :topk 20[/]")
            continue
        if prompt.startswith(":max "):
            try:
                max_words = int(prompt.split(maxsplit=1)[1])
                console.print(f"max_words = {max_words}")
            except ValueError:
                console.print("[red]usage: :max 20[/]")
            continue

        rng = np.random.default_rng(seed + counter)
        counter += 1
        continuation, words = generate_for_prompt(
            params,
            model_config,
            tokenizer,
            prompt,
            max_words,
            temperature,
            top_k,
            rng,
        )
        text = prompt + prettify_continuation(continuation, tokenizer.mode)
        console.print(Panel(Text(text, style="green"), title="continuation", border_style="green"))
        console.print(f"[dim]{words} generated words[/]")


def run_list(args: argparse.Namespace) -> None:
    out_dir = pathlib.Path(args.out).expanduser().resolve()
    if not out_dir.exists():
        console.print(f"[yellow]No runs directory yet: {out_dir}[/]")
        return
    rows = []
    for run_dir in sorted(out_dir.iterdir()):
        if not run_dir.is_dir() or not run_dir.name.startswith("run_"):
            continue
        config_path = run_dir / "config.json"
        if not config_path.exists():
            continue
        try:
            cfg = safe_json_load(config_path)
        except UserError:
            continue
        run_id = cfg.get("run", run_dir.name.removeprefix("run_"))
        model_cfg = cfg.get("model", {})
        step = "-"
        val = "-"
        metrics_path = run_dir / "metrics.jsonl"
        if metrics_path.exists():
            try:
                lines = [line for line in metrics_path.read_text(encoding="utf-8").splitlines() if line.strip()]
                if lines:
                    last = json.loads(lines[-1])
                    step = str(last.get("step", "-"))
                    val = f"{float(last.get('val_loss')):.4f}" if last.get("val_loss") is not None else "-"
            except Exception:
                pass
        best_path = run_dir / "model_best.pkl"
        rows.append(
            (
                run_id,
                step,
                val,
                f"{model_cfg.get('n_layer')}L/{model_cfg.get('n_head')}H/{model_cfg.get('n_embd')}E",
                f"B{model_cfg.get('block_size')}",
                "yes" if best_path.exists() else "no",
            )
        )
    if not rows:
        console.print(f"[yellow]No valid runs found in {out_dir}[/]")
        return
    table = Table(title=f"runs in {out_dir}", box=box.ROUNDED)
    table.add_column("run", style="cyan")
    table.add_column("step", justify="right")
    table.add_column("last val", justify="right", style="magenta")
    table.add_column("model", style="green")
    table.add_column("block", style="green")
    table.add_column("best", justify="center")
    for row in rows:
        table.add_row(*row)
    console.print(table)


def run_summary(args: argparse.Namespace) -> None:
    run_dir = resolve_run_dir(pathlib.Path(args.out).expanduser().resolve(), args.run)
    params, tokenizer, model_config, train_config, payload, ckpt_path = load_run(
        run_dir, args.checkpoint
    )
    console.print(f"[cyan]Checkpoint:[/] {ckpt_path}  [dim]step {payload.get('step', '?')}[/]")
    print_model_summary(params, model_config, train_config, tokenizer)


def run_eval(args: argparse.Namespace) -> None:
    run_dir = resolve_run_dir(pathlib.Path(args.out).expanduser().resolve(), args.run)
    params, tokenizer, model_config, train_config, payload, ckpt_path = load_run(
        run_dir, args.checkpoint
    )
    data_path = pathlib.Path(args.data).expanduser().resolve()
    if not data_path.exists():
        data_path = pathlib.Path(payload.get("data", DEFAULT_DATA))
    text = read_data_text(data_path)
    prolog_eval = getattr(train_config, "prolog", False) or prolog_world.is_prolog_path(data_path)
    if prolog_eval:
        _, val_data = encode_prolog_split(text, tokenizer, model_config.block_size)
    else:
        _, val_data = encode_and_split(text, tokenizer)
    rng = np.random.default_rng(train_config.seed + 999)
    total = 0.0
    count = 0
    for _ in range(args.batches):
        x, y = get_batch(val_data, model_config.block_size, train_config.batch_size, rng)
        eval_weights = token_weight_vector(tokenizer) if train_config.content_loss else None
        loss_fn = loss_fn_for_batch(
            model_config, x, y, train=False, rng=None, token_weights=eval_weights
        )
        loss = loss_fn(pack_params(params))
        total += float(loss)
        count += 1
    if count == 0:
        die("No validation batches were evaluated.")
    console.print(
        Panel(
            Text(
                f"checkpoint: {ckpt_path}\n"
                f"batches: {count}\n"
                f"val loss: {total / count:.6f}",
                style="green",
            ),
            title="[bold green]evaluation[/]",
            border_style="green",
        )
    )


def _resolve_run_data_path(
    run_dir: pathlib.Path,
    payload: Dict[str, Any],
    explicit: Optional[str],
) -> pathlib.Path:
    if explicit:
        return pathlib.Path(explicit).expanduser().resolve()
    data_path = pathlib.Path(payload.get("data") or DEFAULT_DATA).expanduser()
    config_path = run_dir / "config.json"
    if config_path.exists():
        try:
            saved = safe_json_load(config_path).get("data")
            if saved:
                data_path = pathlib.Path(saved).expanduser()
        except UserError:
            pass
    return data_path.resolve()


def run_test_suite(args: argparse.Namespace) -> None:
    run_dir = resolve_run_dir(pathlib.Path(args.out).expanduser().resolve(), args.run)
    params, tokenizer, model_config, train_config, payload, ckpt_path = load_run(
        run_dir, args.checkpoint
    )
    data_path = _resolve_run_data_path(run_dir, payload, args.data)
    if not data_path.exists():
        data_path = pathlib.Path(DEFAULT_DATA)
    prolog_context = (
        prolog_world.load_prolog_context(data_path)
        if (getattr(train_config, "prolog", False) or prolog_world.is_prolog_path(data_path))
        else None
    )
    if prolog_context is not None:
        tests = build_prolog_quality_tests(prolog_context, args.quality_count)
        results, accuracy = run_prolog_semantic_check(
            params,
            model_config,
            tokenizer,
            prolog_context,
            seed=train_config.seed,
            tests=tests,
        )
        print_semantic_table(
            results, accuracy, title=f"Prolog execution quality · {data_path.name}"
        )
    else:
        context = build_semantic_context(data_path)
        tests = build_quality_tests(context, args.quality_count)
        results, accuracy = run_semantic_check(
            params,
            model_config,
            tokenizer,
            context,
            seed=train_config.seed,
            tests=tests,
        )
        print_semantic_table(results, accuracy, title=f"content quality · {data_path.name}")
    categories: Dict[str, List[int]] = {}
    for item in results:
        category = item[4] if len(item) > 4 else "test"
        bucket = categories.setdefault(category, [0, 0])
        bucket[0] += 1
        bucket[1] += 1 if item[3] else 0
    table = Table(title="accuracy by category", box=box.ROUNDED)
    table.add_column("category", style="magenta")
    table.add_column("correct", justify="right", style="green")
    table.add_column("total", justify="right")
    table.add_column("accuracy", justify="right", style="cyan")
    for category in sorted(categories):
        total, correct = categories[category]
        table.add_row(
            category, str(correct), str(total), f"{correct / total * 100:.1f}%"
        )
    console.print(table)
    failures = [item for item in results if not item[3]]
    if failures:
        console.print(f"[yellow]{len(failures)} failing checks[/]")
        for item in failures[:20]:
            prompt, prediction, rule, _ok = item[:4]
            category = item[4] if len(item) > 4 else "test"
            console.print(
                f"  [red]✗[/] [{category}] {prompt!r} -> {prediction!r}  ({rule})"
            )


def run_random_suite(args: argparse.Namespace) -> None:
    run_dir = resolve_run_dir(pathlib.Path(args.out).expanduser().resolve(), args.run)
    params, tokenizer, model_config, train_config, payload, ckpt_path = load_run(
        run_dir, args.checkpoint
    )
    data_path = _resolve_run_data_path(run_dir, payload, args.data)
    if not data_path.exists():
        data_path = pathlib.Path(DEFAULT_DATA)
    prolog_context = (
        prolog_world.load_prolog_context(data_path)
        if (getattr(train_config, "prolog", False) or prolog_world.is_prolog_path(data_path))
        else None
    )
    if prolog_context is not None:
        result = run_prolog_random_check(
            params,
            model_config,
            tokenizer,
            prolog_context,
            count=args.random_count,
            seed=args.seed,
            max_depth=max(1, int(getattr(args, "prolog_depth", 8))),
            max_words=args.max_words,
            temperature=args.temperature,
        )
    else:
        context = build_semantic_context(data_path)
        if context is None or context.ontology is None:
            die(
                "Could not build the semantic context.",
                "Use a data file generated together with its .ontology.json sidecar.",
            )
        result = run_random_sequence_check(
            params,
            model_config,
            tokenizer,
            context,
            count=args.random_count,
            seed=args.seed,
            max_clauses=args.max_clauses,
            max_words=args.max_words,
            temperature=args.temperature,
        )
    console.print(f"[cyan]Checkpoint:[/] {ckpt_path}")
    console.print(f"[cyan]Data:[/] {data_path}")
    console.print(
        f"[bold]{'random Prolog execution tests' if result.get('mode') == 'prolog' else 'random ontology tests'}[/] · {result['count']} sequences · "
        f"top1 {result['top1_accuracy'] * 100:.1f}% · "
        f"top5 {result['top5_accuracy'] * 100:.1f}% · "
        f"generation {result['generation_accuracy'] * 100:.1f}%"
    )
    table = Table(title="random graph-true sequences", box=box.ROUNDED)
    table.add_column("category", style="magenta")
    table.add_column("target", style="white", overflow="fold")
    table.add_column("prompt", style="cyan", overflow="fold")
    table.add_column("expected", justify="right")
    table.add_column("top1", justify="center")
    table.add_column("top5", justify="center")
    table.add_column("generated", justify="center")
    for row in result["rows"]:
        top1 = f"{row['top1']} " + ("✓" if row["top1_valid"] else "✗")
        top5 = "✓" if row["top5_valid"] else "✗"
        generated = "✓" if row["generated_correct"] else "✗"
        prompt_display = (
            str(row.get("query") or row.get("prompt", ""))
            if result.get("mode") == "prolog"
            else str(row.get("prompt", ""))
        )
        table.add_row(
            str(row.get("category", "?")),
            str(row.get("target", "")),
            prompt_display,
            str(row.get("expected", "")),
            top1,
            top5,
            generated,
        )
    console.print(table)
    failures = [row for row in result["rows"] if not row["generated_correct"]]
    if failures:
        console.print(f"[yellow]{len(failures)} generated sequences were not fully true[/]")
        for row in failures[:12]:
            console.print(
                f"  [red]✗[/] {row['prompt']!r} -> {row['continuation']!r} "
                f"({row['generated_summary']})"
            )


def run_check(args: argparse.Namespace) -> None:
    run_dir = resolve_run_dir(pathlib.Path(args.out).expanduser().resolve(), args.run)
    params, tokenizer, model_config, train_config, payload, ckpt_path = load_run(
        run_dir, args.checkpoint
    )
    data_path = _resolve_run_data_path(run_dir, payload, args.data)
    prolog_context = (
        prolog_world.load_prolog_context(data_path)
        if (getattr(train_config, "prolog", False) or prolog_world.is_prolog_path(data_path))
        else None
    )
    if prolog_context is not None:
        results, accuracy = run_prolog_semantic_check(
            params,
            model_config,
            tokenizer,
            prolog_context,
            seed=train_config.seed,
            tests=build_prolog_quality_tests(prolog_context, 100),
        )
        console.print(f"[cyan]Checkpoint:[/] {ckpt_path}")
        console.print(f"[cyan]Data:[/] {data_path}")
        print_semantic_table(
            results, accuracy, title=f"Prolog check for run {args.run}"
        )
        return
    context = build_semantic_context(data_path)
    if context is None:
        die(
            "Could not build the semantic context.",
            "Use a data file generated by generate_ontology_world.py together with its .ontology.json sidecar.",
        )
    results, accuracy = run_semantic_check(
        params,
        model_config,
        tokenizer,
        context,
        seed=train_config.seed,
    )
    console.print(f"[cyan]Checkpoint:[/] {ckpt_path}")
    console.print(f"[cyan]Data:[/] {data_path}")
    print_semantic_table(results, accuracy, title=f"semantic check for run {args.run}")


def run_prolog_suite(args: argparse.Namespace) -> None:
    source = getattr(args, "source", None)
    data_path = (
        pathlib.Path(args.data).expanduser().resolve()
        if getattr(args, "data", None)
        else None
    )
    if source is None:
        source = "ontology" if data_path is not None else "random"
    if source == "ontology" and data_path is None:
        raise UserError(
            "--source ontology requires --data PATH.",
            "Pass an ontology data file (with its .ontology.json sidecar).",
        )
    count = max(1, int(getattr(args, "count", 5)))
    seed = int(getattr(args, "seed", 1337))
    depth = max(1, int(getattr(args, "depth", 4)))
    nodes = int(getattr(args, "nodes", 0)) or None
    edges = int(getattr(args, "edges", 0)) or None
    programs: List[Dict[str, Any]] = []
    if source == "ontology":
        ontology = load_semantic_ontology(data_path)  # type: ignore[arg-type]
        if ontology is None:
            raise UserError(
                f"No ontology sidecar found for: {data_path}",
                "Use a data file generated with an .ontology.json sidecar, or omit --data for random graph programs.",
            )
        ontology_program = prolog_world.program_from_ontology(ontology.nodes)
        programs.append(ontology_program)
        if count > 1:
            programs.extend(
                prolog_world.generate_programs(
                    count=count - 1, seed=seed, depth=depth, nodes=nodes, edges=edges
                )
            )
    else:
        programs = prolog_world.generate_programs(
            count=count, seed=seed, depth=depth, nodes=nodes, edges=edges
        )
    custom_queries = list(args.query) if getattr(args, "query", None) else None
    bundles: List[Dict[str, Any]] = []
    for program in programs:
        consistency = prolog_world.validate_program(program["program"])
        if not consistency.get("ok"):
            raise UserError(
                "Generated an inconsistent Prolog program: "
                + "; ".join(consistency.get("errors") or []),
                "This should not happen; report it with the seed.",
            )
        if custom_queries:
            answers = prolog_world.answer_program_queries(
                program, queries=custom_queries, include_binding=False
            )
        else:
            answers = prolog_world.answer_program_queries(program)
        bundles.append({
            "id": program.get("id"),
            "seed": program.get("seed"),
            "depth": program.get("depth"),
            "nodes": program.get("nodes"),
            "edges": program.get("edges"),
            "program": program["program"],
            "dictionary": program.get("dictionary", {}),
            "consistency": consistency,
            "answers": answers,
        })
    predictions: List[Dict[str, Any]] = []
    if getattr(args, "run", None):
        run_dir = resolve_run_dir(
            pathlib.Path(args.runs_out).expanduser().resolve(), str(args.run)
        )
        params, tokenizer, model_config, train_config, payload, ckpt_path = load_run(
            run_dir, args.checkpoint
        )
        if tokenizer.mode != "prolog":
            console.print(
                "[yellow]Note: this run was trained with tokenizer "
                f"{tokenizer.mode!r}, not 'prolog'; predictions may be noisy.[/]"
            )
        gen_rng = np.random.default_rng(seed)
        for bundle in bundles:
            for answer_item in bundle.get("answers", []):
                prompt = f"{bundle['program']}\n?- {answer_item.get('query')}.\n"
                continuation, words = generate_for_prompt(
                    params,
                    model_config,
                    tokenizer,
                    prompt,
                    max_words=max(1, int(args.max_words)),
                    temperature=float(args.temperature),
                    top_k=max(0, int(args.top_k)),
                    rng=gen_rng,
                )
                ok, rule = prolog_world.check_answer(
                    str(answer_item.get("answer", "")), continuation
                )
                predictions.append({
                    "program_id": bundle.get("id"),
                    "query": answer_item.get("query"),
                    "prompt": prompt,
                    "expected": answer_item.get("answer"),
                    "prediction": continuation,
                    "words": words,
                    "correct": bool(ok),
                    "rule": rule,
                })
        console.print(
            f"[cyan]Model:[/] {ckpt_path} [dim](step {payload.get('step', '?')})[/]"
        )
        pred_table = Table(title="Prolog execution vs model prediction", box=box.ROUNDED)
        pred_table.add_column("program", justify="right")
        pred_table.add_column("query", style="cyan")
        pred_table.add_column("Prolog answer", style="green")
        pred_table.add_column("model prediction", style="yellow")
        pred_table.add_column("result", justify="center")
        for item in predictions:
            pred_table.add_row(
                str(item.get("program_id")),
                str(item.get("query")),
                str(item.get("expected")),
                str(item.get("prediction") or "-"),
                "correct" if item.get("correct") else "wrong",
            )
        console.print(pred_table)
    first = bundles[0]
    lines = [
        str(first["program"]).rstrip(),
        "",
        "% executed queries and exact Prolog answers:",
    ]
    for answer_item in first["answers"]:
        lines.append(f"% ?- {answer_item.get('query')}.")
        lines.append(str(answer_item.get("answer", "error.")))
    console.print(
        Panel(
            Text("\n".join(lines)),
            title="[bold cyan]Prolog program + answers[/]",
            border_style="cyan",
            box=box.ROUNDED,
        )
    )
    summary = Table(title=f"generated Prolog programs · {len(bundles)} · seed {seed}", box=box.ROUNDED)
    summary.add_column("id", justify="right")
    summary.add_column("depth", justify="right")
    summary.add_column("nodes", justify="right")
    summary.add_column("edges", justify="right")
    summary.add_column("consistent", justify="center")
    summary.add_column("queries", justify="right")
    for bundle in bundles:
        consistency = bundle.get("consistency", {})
        summary.add_row(
            str(bundle.get("id")),
            str(bundle.get("depth")),
            str(len(bundle.get("nodes") or [])),
            str(len(bundle.get("edges") or [])),
            "yes" if consistency.get("ok") else "no",
            str(len(bundle.get("answers") or [])),
        )
    console.print(summary)
    answer_table = Table(title="executed answers for program 1", box=box.ROUNDED)
    answer_table.add_column("query", style="cyan")
    answer_table.add_column("answer", style="green")
    answer_table.add_column("category", style="magenta")
    answer_table.add_column("steps", justify="right")
    for answer_item in first["answers"]:
        answer_table.add_row(
            str(answer_item.get("query")),
            str(answer_item.get("answer", "error.")),
            str(answer_item.get("category", "")),
            str(answer_item.get("steps", 0)),
        )
    console.print(answer_table)
    if not getattr(args, "no_write", False):
        out_spec = (
            pathlib.Path(args.out).expanduser().resolve()
            if getattr(args, "out", None)
            else (PROJECT_ROOT / "prolog_programs")
        )
        if out_spec.suffix.lower() in (".pl", ".prolog") and len(bundles) == 1:
            out_spec.parent.mkdir(parents=True, exist_ok=True)
            out_spec.write_text(first["program"], encoding="utf-8")
            metadata = {
                "type": "prolog",
                "mode": "prolog",
                "seed": seed,
                "max_depth": first.get("depth") or depth,
                "program_count": 1,
                "example_count": len(first["answers"]),
                "queries_per_program": len(first["answers"]),
                "consistent": bool(first["consistency"].get("ok")),
                "dictionary": first.get("dictionary", {}),
                "programs": [{
                    "id": first.get("id"),
                    "seed": first.get("seed"),
                    "depth": first.get("depth"),
                    "nodes": first.get("nodes"),
                    "edges": first.get("edges"),
                    "program": first["program"],
                    "dictionary": first.get("dictionary", {}),
                    "consistency": first["consistency"],
                }],
                "examples": [
                    {
                        "id": index,
                        "program_id": first.get("id"),
                        "query": item.get("query"),
                        "query_kind": item.get("category"),
                        "category": item.get("category"),
                        "expected": item.get("answer"),
                        "expected_token": item.get("expected_token"),
                        "answer": item.get("answer"),
                        "true": bool(item.get("true")),
                        "solutions": item.get("answers", []),
                        "query_result": item,
                        "prompt": f"{first['program']}\n?- {item.get('query')}.\n",
                    }
                    for index, item in enumerate(first["answers"])
                ],
            }
            sidecar = prolog_world.prolog_sidecar_for(out_spec)
            sidecar.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
            console.print(f"[green]wrote[/] {out_spec}")
            console.print(f"[green]wrote[/] {sidecar}")
        else:
            out_spec.mkdir(parents=True, exist_ok=True)
            for index, bundle in enumerate(bundles, 1):
                (out_spec / f"program_{index:03d}.pl").write_text(
                    bundle["program"], encoding="utf-8"
                )
            payload = {
                "mode": "prolog",
                "seed": seed,
                "depth": depth,
                "count": len(bundles),
                "consistent": all(
                    bool(bundle.get("consistency", {}).get("ok")) for bundle in bundles
                ),
                "programs": bundles,
                "predictions": predictions,
                "dictionary": {
                    "predicates": {"kante": 2, "pfad": 2},
                    "rules": [
                        "pfad(X, Y) :- kante(X, Y).",
                        "pfad(X, Z) :- kante(X, Y), pfad(Y, Z).",
                    ],
                    "atoms": {str(bundle.get("id")): bundle.get("dictionary", {}).get("atoms", {}) for bundle in bundles},
                },
            }
            if getattr(args, "run", None):
                payload["run"] = str(args.run)
                payload["checkpoint"] = str(args.checkpoint)
            (out_spec / "programs.json").write_text(
                json.dumps(payload, indent=2), encoding="utf-8"
            )
            console.print(f"[green]wrote[/] {out_spec}")


# ---------------------------------------------------------------------------
# argparse
# ---------------------------------------------------------------------------


def run_doctor(args: argparse.Namespace) -> None:
    info = gpu_diagnostics()
    lines = [
        f"python               {sys.executable}",
        f"project              {PROJECT_ROOT}",
        f"nvidia-smi           {info.get('nvidia_smi') or 'not found'}",
        f"torch available      {TORCH_AVAILABLE}",
    ]
    if TORCH_AVAILABLE:
        lines.append(f"torch version        {info.get('torch_version', '?')}")
        lines.append(f"cuda available       {info.get('cuda_available')}")
        lines.append(f"cuda device count    {info.get('device_count')}")
        for gpu in info.get("torch_gpus", []):
            lines.append(
                f"torch gpu {gpu['index']}          {gpu['name']} · "
                f"cc {gpu['capability'][0]}.{gpu['capability'][1]} · "
                f"{gpu['free_gb']} / {gpu['total_gb']} GB free"
            )
        if info.get("torch_error"):
            lines.append(f"torch error          {info['torch_error']}")
    for gpu in info.get("gpus", []):
        lines.append(
            f"nvidia-smi gpu {gpu['index']}     {gpu['name']} · driver "
            f"{gpu['driver']} · {gpu['memory_free_mb']}/{gpu['memory_total_mb']} MB free · "
            f"util {gpu['utilization']}%"
        )
    smoke = "not run"
    if TORCH_AVAILABLE and info.get("cuda_available"):
        try:
            a = torch.randn(32, 32, device="cuda")
            b = a @ a
            torch.cuda.synchronize()
            smoke = f"ok ({b.device}, {torch.cuda.get_device_name(0)})"
        except Exception as exc:
            smoke = f"FAILED: {exc}"
    lines.append(f"gpu tensor smoke test {smoke}")
    try:
        backend, device, detail = select_training_backend(getattr(args, "device", "auto"))
        lines.append(f"selected backend     {backend} / {device}")
        lines.append(f"detail               {detail}")
    except UserError as exc:
        lines.append(f"selection            error: {exc.message}")
    console.print(
        Panel(
            Text("\n".join(lines), style="cyan"),
            title="[bold cyan]worldllm doctor[/]",
            border_style="cyan",
            box=box.ROUNDED,
        )
    )
    if TORCH_AVAILABLE and not info.get("cuda_available") and info.get("nvidia_smi"):
        console.print(
            "[yellow]NVIDIA GPU present but CUDA is not available in torch.[/]\n"
            "Install a CUDA wheel:\n"
            "  uv pip install --python .venv-worldllm/bin/python torch "
            "--index-url https://download.pytorch.org/whl/cu124 --force-reinstall"
        )
    if not TORCH_AVAILABLE and info.get("nvidia_smi"):
        console.print(
            "[yellow]NVIDIA GPU present but torch is missing.[/] Run a train command "
            "once, or install torch manually as above."
        )
    if info.get("nvidia_smi") and not info.get("torch_gpus"):
        console.print(
            "[yellow]nvidia-smi sees a GPU but torch does not. This usually means "
            "a CPU-only torch wheel or a driver/CUDA mismatch. Use a CUDA wheel index "
            "that matches your driver.[/]"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="worldllm.py",
        description=(
            "Self-bootstrapping world-model LLM trainer using autograd + NumPy. "
            "On first run uv installs dependencies and the script restarts itself."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog=(
            "Bootstrap environment variables:\n"
            "  WORLDLLM_PYTHON            Python executable for the uv venv (default: current Python)\n"
            "  WORLDLLM_NO_BOOTSTRAP=1    do not auto-install\n"
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train", help="train a world model")
    train.add_argument("--run", default="auto", help="run id, or 'auto' for the next free run number")
    train.add_argument("--data", default=str(DEFAULT_DATA), help="training text file")
    train.add_argument(
        "--recreate-ontology-file", "--recreate_ontology_file",
        dest="recreate_ontology_file", default=None,
        help="regenerate the ontology data file to approximately this size (e.g. 5mb, 500kb)",
    )
    train.add_argument(
        "--ontology-generator", default=None,
        help="generator script for --recreate-ontology-file (default: auto-detect)",
    )
    train.add_argument("--out", default=str(DEFAULT_RUNS), help="runs directory")
    train.add_argument("--resume", action="store_true", help="continue an existing run (auto-selects the latest run when --run is omitted)")
    train.add_argument("--init-from", default=None, help="warm-start a NEW run from an existing checkpoint file or run directory")
    train.add_argument("--init-run", default=None, help="warm-start a NEW run from an existing --out run id (e.g. 001)")
    train.add_argument("--init-checkpoint", choices=["last", "best"], default="last", help="checkpoint to use for --init-run / --init-from directory")
    train.add_argument("--layers", type=int, default=2, help="number of transformer blocks")
    train.add_argument("--heads", type=int, default=2, help="number of attention heads")
    train.add_argument("--embd", "--dims", dest="embd", type=int, default=64, help="embedding / model dimension")
    train.add_argument("--mlp-mult", type=int, default=4, help="MLP hidden width multiplier (hidden = mlp_mult * dims)")
    train.add_argument("--mlp-size", "--mlp-dims", "--mlp-dim", dest="mlp_size", type=int, default=0, help="explicit MLP hidden size (0 = mlp_mult * dims, default 4 x dims)")
    train.add_argument("--block-size", type=int, default=32, help="context length")
    train.add_argument("--dropout", type=float, default=0.0, help="dropout rate")
    train.add_argument("--no-bias", action="store_true", help="disable linear/layernorm bias")
    train.add_argument("--no-tie-weights", action="store_true", help="do not tie input/output embeddings")
    train.add_argument("--batch-size", "--batch", dest="batch_size", type=int, default=16, help="micro batch size")
    train.add_argument("--grad-accum", type=int, default=1, help="gradient accumulation steps")
    train.add_argument("--epochs", type=int, default=0, help="number of passes over the data (overrides --steps when > 0)")
    train.add_argument("--steps", type=int, default=0, help="total optimizer steps (0 = 500 or epochs * steps_per_epoch)")
    train.add_argument("--train-forever", action="store_true", help="keep training until early stopping triggers")
    train.add_argument("--early-stop-patience", type=int, default=0, help="stop after N epochs without validation improvement (0 disables; train-forever defaults to 50)")
    train.add_argument("--tokenizer", choices=TOKENIZER_MODES, default="word-chars", help="tokenization mode")
    train.add_argument("--lr", type=float, default=1e-4, help="peak learning rate")
    train.add_argument("--min-lr", type=float, default=1e-5, help="minimum learning rate")
    train.add_argument("--warmup", type=int, default=50, help="warmup steps")
    train.add_argument("--lr-schedule", choices=["onecycle", "cosine", "linear", "constant", "step", "plateau"], default="onecycle", help="dynamic learning-rate schedule (onecycle = rise for 30%% then cosine decay)")
    train.add_argument("--lr-step-size", type=int, default=0, help="steps per LR decay for --lr-schedule step (0 = one epoch)")
    train.add_argument("--lr-gamma", type=float, default=0.5, help="LR decay factor for --lr-schedule step")
    train.add_argument("--plateau-patience", type=int, default=3, help="evals without improvement before lowering LR for --lr-schedule plateau")
    train.add_argument("--plateau-factor", type=float, default=0.5, help="LR multiplier when plateau patience is reached")
    train.add_argument("--weight-decay", type=float, default=0.01, help="AdamW decoupled weight decay")
    train.add_argument("--l1-lambda", "--l1", dest="l1_lambda", type=float, default=0.0, help="L1 / Lasso penalty added to the training loss")
    train.add_argument("--l2-lambda", "--l2", dest="l2_lambda", type=float, default=0.0, help="L2 penalty added to the training loss")
    train.add_argument("--beta1", type=float, default=0.9, help="AdamW beta1")
    train.add_argument("--beta2", type=float, default=0.95, help="AdamW beta2")
    train.add_argument("--grad-clip", type=float, default=1.0, help="gradient norm clip")
    train.add_argument("--eval-interval", type=int, default=50, help="steps between validations")
    train.add_argument("--eval-batches", type=int, default=10, help="validation batches per eval")
    train.add_argument("--sample-interval", type=int, default=50, help="steps between live samples (0 disables)")
    train.add_argument("--sample-count", type=int, default=30, help="number of live inference prompts")
    train.add_argument("--quality-count", type=int, default=100, help="number of sentences in the content-quality check")
    train.add_argument("--no-content-loss", action="store_true", help="use uniform token loss instead of content-weighted loss")
    train.add_argument("--no-curriculum", action="store_true", help="disable the simple-to-complex data curriculum")
    train.add_argument("--sample-max-words", type=int, default=30, help="max generated words per prompt")
    train.add_argument("--sample-temperature", type=float, default=0.5, help="sampling temperature")
    train.add_argument("--sample-top-k", type=int, default=20, help="top-k sampling (0 disables)")
    train.add_argument("--log-interval", type=int, default=5, help="steps between dashboard updates")
    train.add_argument("--save-interval", type=int, default=100, help="steps between checkpoints")
    train.add_argument("--seed", type=int, default=1337, help="random seed")
    train.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"], help="auto uses CUDA/MPS via PyTorch when available, otherwise NumPy CPU")
    train.add_argument("--require-gpu", action="store_true", help="fail instead of silently falling back to CPU when a GPU is expected")
    train.add_argument("--dtype", default="float32", choices=["float32", "float64"], help="numeric precision")
    train.add_argument("--no-plot", action="store_true", help="disable the live CLI loss plot")
    train.add_argument("--no-continue-prompt", action="store_true", help="do not ask to continue training when the run finishes")
    train.add_argument("--no-web", action="store_true", help="do not start the local live browser dashboard")
    train.add_argument("--web-port", type=int, default=8765, help="port for the live browser dashboard (0 = auto)")
    train.add_argument("--web-host", default="0.0.0.0", help="bind address for the live dashboard (default 0.0.0.0 = LAN-visible; use 127.0.0.1 for local-only)")
    train.add_argument("--no-auto-reload", action="store_true", help="disable automatic checkpoint + restart when source files change")
    train.add_argument("--prolog-depth", type=int, default=8, help="maximum reasoning depth for generated Prolog programs (e.g. 22 as in long-horizon Prolog probing)")
    train.add_argument("--prolog-programs", type=int, default=80, help="number of generated Prolog programs in the Prolog training corpus")
    train.add_argument("--prolog-queries", type=int, default=3, help="queries (with exact Prolog answers) per generated program")

    sample = sub.add_parser("sample", help="sample from a saved run")
    sample.add_argument("--run", default="001", help="run id")
    sample.add_argument("--out", default=str(DEFAULT_RUNS), help="runs directory")
    sample.add_argument("--checkpoint", choices=["last", "best"], default="last", help="which checkpoint")
    sample.add_argument("--prompt", action="append", help="prompt (repeatable). Defaults to built-in inference prompts.")
    sample.add_argument("--count", type=int, default=10, help="number of built-in prompts when --prompt is not given")
    sample.add_argument("--max-words", type=int, default=30, help="maximum generated words")
    sample.add_argument("--temperature", type=float, default=0.8, help="sampling temperature")
    sample.add_argument("--top-k", type=int, default=50, help="top-k sampling (0 disables)")
    sample.add_argument("--seed", type=int, default=1337, help="sampling seed")
    sample.add_argument("--device", default="cpu", choices=["auto", "cpu", "cuda", "mps"], help="device (CPU-only backend)")
    sample.add_argument("--interactive", action="store_true", help="start an interactive prompt loop")

    play = sub.add_parser("play", help="interactive sampling from a saved run")
    play.add_argument("--run", default="001", help="run id")
    play.add_argument("--out", default=str(DEFAULT_RUNS), help="runs directory")
    play.add_argument("--checkpoint", choices=["last", "best"], default="last", help="which checkpoint")
    play.add_argument("--max-words", type=int, default=30, help="maximum generated words")
    play.add_argument("--temperature", type=float, default=0.8, help="sampling temperature")
    play.add_argument("--top-k", type=int, default=50, help="top-k sampling (0 disables)")
    play.add_argument("--seed", type=int, default=1337, help="sampling seed")
    play.add_argument("--device", default="cpu", choices=["auto", "cpu", "cuda", "mps"], help="device (CPU-only backend)")

    lst = sub.add_parser("list", help="list saved runs")
    lst.add_argument("--out", default=str(DEFAULT_RUNS), help="runs directory")

    summary = sub.add_parser("summary", help="show model.summary for a saved run")
    summary.add_argument("--run", default="001", help="run id")
    summary.add_argument("--out", default=str(DEFAULT_RUNS), help="runs directory")
    summary.add_argument("--checkpoint", choices=["last", "best"], default="last", help="which checkpoint")

    ev = sub.add_parser("eval", help="evaluate a saved run on validation data")
    ev.add_argument("--run", default="001", help="run id")
    ev.add_argument("--out", default=str(DEFAULT_RUNS), help="runs directory")
    ev.add_argument("--checkpoint", choices=["last", "best"], default="last", help="which checkpoint")
    ev.add_argument("--data", default=str(DEFAULT_DATA), help="data file for validation")
    ev.add_argument("--batches", type=int, default=20, help="number of validation batches")
    ev.add_argument("--device", default="cpu", choices=["auto", "cpu", "cuda", "mps"], help="device (CPU-only backend)")

    chk = sub.add_parser("check", help="semantic correctness check against the ontology")
    chk.add_argument("--run", default="001", help="run id")
    chk.add_argument("--out", default=str(DEFAULT_RUNS), help="runs directory")
    chk.add_argument("--checkpoint", choices=["last", "best"], default="best", help="which checkpoint")
    chk.add_argument("--data", default=None, help="data file (default: from run config)")
    chk.add_argument("--device", default="cpu", choices=["auto", "cpu", "cuda", "mps"], help="device (CPU-only backend)")

    tst = sub.add_parser("test", help="run the full content-quality suite on a saved run")
    tst.add_argument("--run", default="001", help="run id")
    tst.add_argument("--out", default=str(DEFAULT_RUNS), help="runs directory")
    tst.add_argument("--checkpoint", choices=["last", "best"], default="best", help="which checkpoint")
    tst.add_argument("--data", default=None, help="data file (default: from run config)")
    tst.add_argument("--quality-count", type=int, default=100, help="number of test sentences")
    tst.add_argument("--device", default="cpu", choices=["auto", "cpu", "cuda", "mps"], help="accepted for compatibility")

    rnd = sub.add_parser("random", help="generate random graph-true sequences and test a saved run")
    rnd.add_argument("--run", default="001", help="run id")
    rnd.add_argument("--out", default=str(DEFAULT_RUNS), help="runs directory")
    rnd.add_argument("--checkpoint", choices=["last", "best"], default="best", help="which checkpoint")
    rnd.add_argument("--data", default=None, help="data file (default: from run config)")
    rnd.add_argument("--random-count", type=int, default=20, help="number of random sequences")
    rnd.add_argument("--seed", type=int, default=1337, help="random seed")
    rnd.add_argument("--max-clauses", type=int, default=2, help="max true clauses joined with 'and'")
    rnd.add_argument("--max-words", type=int, default=4, help="max generated words per sequence")
    rnd.add_argument("--temperature", type=float, default=0.7, help="sampling temperature")
    rnd.add_argument("--prolog-depth", type=int, default=8, help="maximum reasoning depth for fresh Prolog random tests")
    rnd.add_argument("--device", default="cpu", choices=["auto", "cpu", "cuda", "mps"], help="accepted for compatibility")

    plg = sub.add_parser("prolog", help="generate valid consistent Prolog programs, execute them and predict answers")
    plg.add_argument("--count", type=int, default=5, help="number of Prolog programs to generate")
    plg.add_argument("--seed", type=int, default=1337, help="random seed for deterministic program generation")
    plg.add_argument("--depth", "--prolog-depth", dest="depth", type=int, default=4, help="reasoning depth (path length) of each generated program")
    plg.add_argument("--nodes", type=int, default=0, help="number of nodes (0 = automatic from depth)")
    plg.add_argument("--edges", type=int, default=0, help="edge count (0 = automatic, always acyclic)")
    plg.add_argument("--out", default=None, help="output directory, or a .pl file when --count 1")
    plg.add_argument("--query", action="append", default=None, help="Prolog query to execute (repeatable, e.g. 'pfad(a, e)')")
    plg.add_argument("--data", default=None, help="ontology data file; convert its graph to a Prolog program")
    plg.add_argument("--source", choices=["random", "ontology"], default=None, help="program source (default: ontology when --data is given, otherwise random)")
    plg.add_argument("--run", default=None, help="optional saved run id; predict Prolog answers with the language model")
    plg.add_argument("--runs-out", default=str(DEFAULT_RUNS), help="runs directory for --run")
    plg.add_argument("--checkpoint", choices=["last", "best"], default="last", help="which checkpoint for --run")
    plg.add_argument("--max-words", type=int, default=12, help="maximum generated words for model prediction")
    plg.add_argument("--temperature", type=float, default=0.0, help="sampling temperature for model prediction")
    plg.add_argument("--top-k", type=int, default=5, help="top-k sampling for model prediction")
    plg.add_argument("--no-write", action="store_true", help="do not write programs or JSON to disk")

    doctor = sub.add_parser("doctor", help="show Python / PyTorch / CUDA / backend diagnostics")
    doctor.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"], help="device mode to report")

    parser.add_argument(
        "--prolog", action="store_true", default=False,
        help="Prolog mode: generate valid consistent Prolog programs/corpus, execute queries and predict Prolog answers",
    )
    for _subparser in sub.choices.values():
        _subparser.add_argument(
            "--prolog", action="store_true", default=argparse.SUPPRESS,
            help="Prolog mode: generate valid consistent Prolog programs/corpus, execute queries and predict Prolog answers",
        )

    return parser


def main() -> None:
    parser = build_parser()
    args, unknown = parser.parse_known_args()
    if unknown:
        if getattr(args, "command", None) == "train" and getattr(args, "run", None):
            # Compatibility for restart commands produced by older builds:
            # a boolean flag such as --resume could leave the run id as a
            # stray positional next to --run <id>.
            leftover = [token for token in unknown if str(token) != str(args.run)]
            if len(leftover) != len(unknown):
                console.print(
                    f"[yellow]Ignoring stray legacy run id:[/] {args.run}"
                )
            if leftover:
                parser.error("unrecognized arguments: " + " ".join(leftover))
        else:
            parser.error("unrecognized arguments: " + " ".join(unknown))
    try:
        if args.command == "train":
            run_training(args)
        elif args.command == "sample":
            run_sample(args)
        elif args.command == "play":
            run_sample(argparse.Namespace(
                run=args.run,
                out=args.out,
                checkpoint=args.checkpoint,
                prompt=None,
                count=10,
                max_words=args.max_words,
                temperature=args.temperature,
                top_k=args.top_k,
                seed=args.seed,
                device=args.device,
                interactive=True,
            ))
        elif args.command == "list":
            run_list(args)
        elif args.command == "summary":
            run_summary(args)
        elif args.command == "eval":
            run_eval(args)
        elif args.command == "check":
            run_check(args)
        elif args.command == "test":
            run_test_suite(args)
        elif args.command == "random":
            run_random_suite(args)
        elif args.command == "prolog":
            run_prolog_suite(args)
        elif args.command == "doctor":
            run_doctor(args)
        else:
            parser.print_help()
    except UserError as exc:
        die(exc.message, exc.hint)
    except KeyboardInterrupt:
        console.print("\n[yellow]interrupted[/]")
        raise SystemExit(130)
    except MemoryError:
        die(
            "Out of memory.",
            "Reduce --batch-size, --block-size, --embd or --layers, or use --grad-accum.",
            title="out of memory",
        )


if __name__ == "__main__":
    main()
