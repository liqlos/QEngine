"""Build, verify, and load deterministic, shareable P0 coding fixtures.

The generated fixture freezes exact Qwen4 token IDs, SHA-256 digests, output
limits, KV reservation metadata, and arrival schedules derived strictly from
committed repository files at a pinned Git revision. Private history exports
and live OpenCode CLI metadata are excluded.

Subcommands (standard library only except ``build`` and ``--check-tokenizer``):
    build   Generate manifest and compressed token arrays from a Git revision.
    verify  Check hashes, anti-injection invariants, prefix exactness, KV bounds.
    summary Print a compact overview of tiers, scenarios, and KV budgets.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import subprocess
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FIXTURE_DIR = ROOT / "replay" / "fixtures"
DEFAULT_MANIFEST = DEFAULT_FIXTURE_DIR / "p0-coding-v1.json"
DEFAULT_SOURCE_COMMIT = "f7c85f0"

SYSTEM_PROMPT = (
    "You are a CUDA and systems engineer reviewing repository excerpts. "
    "Cite relevant functions, state assumptions, and propose concrete tests."
)

# Eight domain tasks matching the coverage of opencode/parallel_ab.py, using
# exclusively committed public source files (strictly disjoint across tasks).
TASK_SPECS: list[dict[str, Any]] = [
    {
        "id": "t0_replay",
        "title": "Audit replay integrity and propose prompt-cache invalidation tests",
        "primary": "replay/session_replay.py",
        "extra_sources": [
            "replay/session_traces.py",
            "replay/compare_replay.py",
            "replay/dialogue.py",
            "replay/kv_probe.py",
            "replay/oracle.py",
            "replay/prompt.py",
        ],
    },
    {
        "id": "t1_hc",
        "title": "Review numerical stability and synchronization of the HC kernels",
        "primary": "kernels/state/hc_groups.cuh",
        "extra_sources": [
            "kernels/state/hc.cu",
            "kernels/state/hc_lane.cuh",
            "kernels/state/hc_band.cuh",
            "kernels/state/hcd.cuh",
            "kernels/state/hcu.cuh",
            "kernels/state/hc_grid.cuh",
            "kernels/state/hc_multi.cuh",
            "kernels/state/hc_split.cuh",
            "kernels/state/hc_relay.cuh",
        ],
    },
    {
        "id": "t2_idx",
        "title": "Trace memory bounds and tie handling in attention index selection",
        "primary": "kernels/attention/idx_sample.cuh",
        "extra_sources": [
            "kernels/attention/idx.cu",
            "kernels/attention/idx_cut.cuh",
            "kernels/attention/idx_grid.cuh",
            "kernels/attention/idx_long.cuh",
            "kernels/attention/idx_threshold.cuh",
            "kernels/attention/qsa_index.cuh",
        ],
    },
    {
        "id": "t3_moe_down",
        "title": "Analyze the MoE down projection for register pressure and race risks",
        "primary": "kernels/moe/down_one.cuh",
        "extra_sources": [
            "kernels/moe/down_shuffle.cuh",
            "kernels/moe/down.cu",
            "kernels/moe/gu.cu",
            "kernels/moe/route_regs.cuh",
            "kernels/moe/route_sm.cuh",
        ],
    },
    {
        "id": "t4_broker",
        "title": "Audit the broker streaming measurements and design fair A/B comparisons",
        "primary": "opencode/opencode_ab.py",
        "extra_sources": [
            "opencode/parallel_ab.py",
            "opencode/parallel_report.py",
            "opencode/fixed_ab.py",
            "broker/serve_ab.py",
            "broker/switch_ab.sh",
            "replay/workload.py",
            "replay/sweep.py",
        ],
    },
    {
        "id": "t5_pp_gate",
        "title": "Review INT8 gate pipeline staging and shared-memory lifetime",
        "primary": "kernels/prefill/pp_gate_stream.cuh",
        "extra_sources": [
            "kernels/prefill/pp_gate_deep.cuh",
            "kernels/prefill/pp_down.cuh",
            "kernels/prefill/pp_gdn.cuh",
            "kernels/prefill/pp_rows.cuh",
        ],
    },
    {
        "id": "t6_verifier",
        "title": "Find failure modes in the decode verifier and propose regression fixtures",
        "primary": "replay/decode.py",
        "extra_sources": [
            "replay/stage_probe.py",
            "replay/demo.py",
            "kernels/prefill/pp_attn.cuh",
            "kernels/prefill/pp_attn_tile.cuh",
        ],
    },
    {
        "id": "t7_qsa",
        "title": "Analyze QSA memory traffic and explain how to verify exactness",
        "primary": "kernels/attention/qsa_pipe.cuh",
        "extra_sources": [
            "kernels/attention/qsa_cohort.cuh",
            "kernels/attention/qsa_fast.cuh",
            "kernels/prefill/pp_kf_tile2.cuh",
        ],
    },
]

SHORT_TARGETS = [768, 896, 1024, 1152, 1280, 1408, 1536, 1664]
LONG_TARGETS = [8192, 9216, 10240, 11264, 12288, 13312, 14336, 15360]
SHORT_MAX_TOKENS = 512
LONG_MAX_TOKENS = 1536

PREFIX_SOURCE = "engine/patches/2.7.1/qfn271.patch"
PREFIX_TARGET_TOKENS = 12288
PREFIX_MAX_TOKENS = 512

# Staggered max_tokens force active-batch shrink transitions during generation
# (e.g. 8 -> 4 -> 2 -> 1), matching P0.2 staggered arrival/departure coverage.
STAGGERED_OUTPUT_SHORT = [512, 256, 384, 192, 512, 256, 320, 160]
STAGGERED_OUTPUT_LONG = [1536, 768, 1152, 512, 1536, 640, 1024, 384]
STAGGERED_ARRIVAL_SHORT_MS = [0, 350, 700, 1050, 1400, 1750, 2100, 2450]
STAGGERED_ARRIVAL_LONG_MS = [0, 1200, 2400, 3600, 4800, 6000, 7200, 8400]

KV_SETTINGS = {
    "pool_tokens": 229376,
    "max_seqs": 8,
    "archive_gb": 6,
    "graph_mb": 96,
    "page_align": 512,
}

ENGINE_TARGET = {
    "name": "QEngine",
    "version": "2.7.1",
    "commit": "6c62e6df7fdcff2eb86e2636c5f5825da7a6deab",
}

SAMPLING = {
    "temperature": 0.0,
    "top_p": 1.0,
    "top_k": 40,
    "min_p": 0.0,
    "seed": 13,
}

COMPARISON_MATRIX = {
    "arms": ["native_step", "native_step_batch", "fast_step_batch"],
    "session_counts": [1, 2, 4, 8],
    "k_values": [0, 1, 2],
    "repeat_orders": ["forward", "reversed"],
    "stop_policies": {
        "fixed_step_control": "ignore_eos_to_max_tokens",
        "broker_realism": "eos_or_max_tokens",
    },
}

TELEMETRY_FIELDS = [
    "request_id",
    "scenario",
    "tier",
    "arm",
    "k",
    "n",
    "repeat",
    "order",
    "admission_index",
    "arrival_ms",
    "prompt_tokens",
    "cached_tokens",
    "output_tokens",
    "queue_wait_ms",
    "prefill_wait_ms",
    "ttft_ms",
    "itl_ms",
    "e2e_ms",
    "active_segments",
    "verify_rows",
    "selected_path",
    "draft_ms",
    "verify_ms",
    "expert_misses",
    "pcie_h2d_bytes",
    "accepted_drafts",
    "proposed_drafts",
    "output_sha256",
    "logit_row_sha256",
]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_ids(ids: list[int]) -> str:
    """Stable canonical SHA-256 over little-endian uint32 token IDs."""
    buf = bytearray(len(ids) * 4)
    for i, tid in enumerate(ids):
        if tid < 0 or tid > 0xFFFFFFFF:
            raise ValueError(f"token ID out of uint32 range: {tid}")
        buf[i * 4 : (i + 1) * 4] = tid.to_bytes(4, "little")
    return sha256_bytes(bytes(buf))


def align_up(value: int, align: int) -> int:
    return (value + align - 1) // align * align


def git_rev_parse(ref: str) -> str:
    return subprocess.check_output(["git", "rev-parse", ref], cwd=ROOT, text=True).strip()


def git_show_text(commit: str, rel_path: str) -> str:
    return subprocess.check_output(
        ["git", "show", f"{commit}:{rel_path}"], cwd=ROOT, text=True
    )


def git_ls_tree_files(commit: str) -> set[str]:
    out = subprocess.check_output(
        ["git", "ls-tree", "-r", "--name-only", commit], cwd=ROOT, text=True
    )
    return set(out.splitlines())


def sanitize_code(text: str) -> str:
    """Prevent embedded chat/reasoning control tokens in source excerpts."""
    return (
        text.replace("<|", "< |")
        .replace("<think>", "< think>")
        .replace("</think>", "< /think>")
    )


def format_prefix_header(source: str) -> str:
    return (
        f"<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\nShared repository patch ({source}):\n```diff\n"
    )


def format_prefix_suffix(title: str, focus_source: str) -> str:
    return (
        f"Task: {title} Focus specifically on interactions with "
        f"{focus_source} and provide actionable verification steps."
        f"<|im_end|>\n<|im_start|>assistant\n<think>"
    )


def load_renderer(tokenizer_dir: Path) -> tuple[Any, Any, dict[str, int]]:
    import jinja2
    import jinja2.ext
    from tokenizers import Tokenizer

    class _GenerationTag(jinja2.ext.Extension):
        tags = {"generation"}

        def parse(self, parser: Any) -> Any:
            next(parser.stream)
            body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
            return jinja2.nodes.Scope(body, lineno=0)

    tok = Tokenizer.from_file(str(tokenizer_dir / "tokenizer.json"))
    env = jinja2.Environment(
        trim_blocks=True,
        lstrip_blocks=True,
        extensions=["jinja2.ext.loopcontrols", _GenerationTag],
    )
    env.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(
        jinja2.TemplateError(m)
    )
    env.filters["tojson"] = (
        lambda x, indent=None, separators=None, sort_keys=False, ensure_ascii=False: json.dumps(
            x,
            ensure_ascii=ensure_ascii,
            indent=indent,
            separators=separators,
            sort_keys=sort_keys,
        )
    )
    tpl = env.from_string((tokenizer_dir / "chat_template.jinja").read_text("utf-8"))
    specials = {
        "endoftext": tok.token_to_id("<|endoftext|>"),
        "im_start": tok.token_to_id("<|im_start|>"),
        "im_end": tok.token_to_id("<|im_end|>"),
        "think": tok.token_to_id("<think>"),
        "end_think": tok.token_to_id("</think>"),
    }
    for name, tid in specials.items():
        if tid is None:
            raise ValueError(f"missing special token in tokenizer: {name}")
    return tok, tpl, specials


def render_chat(tpl: Any, user_content: str) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
    return tpl.render(
        messages=messages,
        tools=None,
        add_generation_prompt=True,
        reasoning_effort="high",
    )


def take_lines_to_budget(
    tok: Any, tpl: Any, task_title: str, raw_sections: list[tuple[str, str]], target: int
) -> tuple[str, list[int], list[str]]:
    """Build a prompt ending on a clean line boundary with <= target tokens."""
    header = f"{task_title}\n\n"
    footer = f"\n\nReview task: {task_title}"
    full_lines: list[tuple[str, str]] = []
    for path, content in raw_sections:
        full_lines.append((path, f"### File: {path}\n```"))
        for line in sanitize_code(content).splitlines():
            full_lines.append((path, line))
        full_lines.append((path, "```"))

    def build_text(count: int) -> tuple[str, list[str]]:
        chosen = full_lines[:count]
        text = header + "\n".join(line for _, line in chosen) + footer
        used: list[str] = []
        for path, _ in chosen:
            if not used or used[-1] != path:
                used.append(path)
        return text, used

    def token_len(count: int) -> int:
        text, _ = build_text(count)
        return len(tok.encode(render_chat(tpl, text), add_special_tokens=False).ids)

    lo, hi = 1, len(full_lines)
    if token_len(hi) <= target:
        best = hi
    else:
        best = 0
        while lo <= hi:
            mid = (lo + hi) // 2
            if token_len(mid) <= target:
                best = mid
                lo = mid + 1
            else:
                hi = mid - 1
    if best <= 0:
        raise ValueError(f"target {target} too small for task {task_title}")

    text, used = build_text(best)
    rendered = render_chat(tpl, text)
    ids = tok.encode(rendered, add_special_tokens=False).ids
    return rendered, ids, used


def check_special_invariants(ids: list[int], specials: dict[str, int], label: str) -> None:
    # Expected Qwen4 template framing:
    # <|im_start|>system...<|im_end|>\n<|im_start|>system...<|im_end|>\n
    # <|im_start|>user...<|im_end|>\n<|im_start|>assistant\n<think>
    im_start = specials["im_start"]
    im_end = specials["im_end"]
    think = specials["think"]
    end_think = specials["end_think"]
    eot = specials["endoftext"]

    if ids[0] != im_start:
        raise ValueError(f"{label}: prompt does not start with <|im_start|>")
    if ids[-1] != think:
        raise ValueError(f"{label}: prompt does not end with <think>")
    if ids.count(im_start) != 4:
        raise ValueError(f"{label}: expected 4 <|im_start|>, got {ids.count(im_start)}")
    if ids.count(im_end) != 3:
        raise ValueError(f"{label}: expected 3 <|im_end|>, got {ids.count(im_end)}")
    if ids.count(think) != 1:
        raise ValueError(f"{label}: expected 1 <think>, got {ids.count(think)}")
    if end_think in ids:
        raise ValueError(f"{label}: unexpected </think> in prompt")
    if eot in ids:
        raise ValueError(f"{label}: unexpected <|endoftext|> in prompt")


def generate_scenarios(tiers_meta: dict[str, Any]) -> dict[str, Any]:
    align = KV_SETTINGS["page_align"]
    out: dict[str, Any] = {
        "decode_sync": {},
        "simultaneous": {},
        "staggered": {},
        "prefix_reuse": {},
    }

    def pack(
        task_ids: list[str],
        prompt_lens: list[int],
        max_tokens: list[int],
        arrivals_ms: list[int],
        decode_start: str,
        expected_cached: list[int] | None = None,
        warmup_first: bool = False,
    ) -> dict[str, Any]:
        reqs = []
        kv_total = 0
        for i, tid in enumerate(task_ids):
            kv_slot = align_up(prompt_lens[i] + max_tokens[i] + 1, align)
            kv_total += kv_slot
            reqs.append(
                {
                    "order": i,
                    "task_id": tid,
                    "arrival_ms": arrivals_ms[i],
                    "prompt_tokens": prompt_lens[i],
                    "max_tokens": max_tokens[i],
                    "expected_cached_tokens": expected_cached[i] if expected_cached else 0,
                    "kv_reserved_tokens": kv_slot,
                }
            )
        return {
            "decode_start": decode_start,
            "warmup_shared_prefix": warmup_first,
            "total_prompt_tokens": sum(prompt_lens),
            "total_max_output_tokens": sum(max_tokens),
            "total_kv_reserved_tokens": kv_total,
            "requests": reqs,
        }

    for tier in ("short", "long"):
        tasks = tiers_meta[tier]["tasks"]
        stagger_arr = (
            STAGGERED_ARRIVAL_SHORT_MS if tier == "short" else STAGGERED_ARRIVAL_LONG_MS
        )
        stagger_out = (
            STAGGERED_OUTPUT_SHORT if tier == "short" else STAGGERED_OUTPUT_LONG
        )
        out["decode_sync"][tier] = {}
        out["simultaneous"][tier] = {}
        out["staggered"][tier] = {}
        for n in COMPARISON_MATRIX["session_counts"]:
            sub = tasks[:n]
            tids = [t["id"] for t in sub]
            plens = [t["prompt_tokens"] for t in sub]
            mouts = [t["max_tokens"] for t in sub]
            out["decode_sync"][tier][str(n)] = pack(
                tids, plens, mouts, [0] * n, "after_all_prefill"
            )
            out["simultaneous"][tier][str(n)] = pack(
                tids, plens, mouts, [0] * n, "immediate"
            )
            out["staggered"][tier][str(n)] = pack(
                tids, plens, stagger_out[:n], stagger_arr[:n], "immediate"
            )

    ptier = tiers_meta["prefix"]
    ptasks = ptier["tasks"]
    plen = ptier["shared_prefix_tokens"]
    out["prefix_reuse"]["prefix"] = {}
    for n in COMPARISON_MATRIX["session_counts"]:
        sub = ptasks[:n]
        tids = [t["id"] for t in sub]
        plens = [t["prompt_tokens"] for t in sub]
        mouts = [t["max_tokens"] for t in sub]
        out["prefix_reuse"]["prefix"][str(n)] = pack(
            tids,
            plens,
            mouts,
            [0] * n,
            "after_prefix_warmup",
            expected_cached=[plen] * n,
            warmup_first=True,
        )
    return out


def build_fixture(
    source_commit_ref: str, tokenizer_dir: Path, manifest_path: Path
) -> None:
    commit = git_rev_parse(source_commit_ref)
    repo_files = git_ls_tree_files(commit)
    tok, tpl, specials = load_renderer(tokenizer_dir)

    # Validate file disjointness across long-tier sources and existence of prefix source.
    claimed: dict[str, str] = {}
    for spec in TASK_SPECS:
        for path in [spec["primary"], *spec["extra_sources"]]:
            if path not in repo_files:
                raise FileNotFoundError(f"{path} not found at commit {commit}")
            if path in claimed:
                raise ValueError(
                    f"source {path} claimed by both {claimed[path]} and {spec['id']}"
                )
            claimed[path] = spec["id"]
    if PREFIX_SOURCE not in repo_files:
        raise FileNotFoundError(f"{PREFIX_SOURCE} not found at commit {commit}")

    tokens_payload: dict[str, Any] = {"short": {}, "long": {}, "prefix": {"tasks": {}}}
    tiers_meta: dict[str, Any] = {
        "short": {"tasks": []},
        "long": {"tasks": []},
        "prefix": {"shared_prefix_source": PREFIX_SOURCE, "tasks": []},
    }

    for i, spec in enumerate(TASK_SPECS):
        tid = spec["id"]
        primary_text = git_show_text(commit, spec["primary"])
        all_sections = [(spec["primary"], primary_text)] + [
            (p, git_show_text(commit, p)) for p in spec["extra_sources"]
        ]

        # Short tier: head of the primary file only.
        s_rendered, s_ids, s_used = take_lines_to_budget(
            tok, tpl, spec["title"], [(spec["primary"], primary_text)], SHORT_TARGETS[i]
        )
        check_special_invariants(s_ids, specials, f"short/{tid}")
        tokens_payload["short"][tid] = s_ids
        tiers_meta["short"]["tasks"].append(
            {
                "id": tid,
                "title": spec["title"],
                "primary_source": spec["primary"],
                "sources": s_used,
                "target_tokens": SHORT_TARGETS[i],
                "prompt_tokens": len(s_ids),
                "max_tokens": SHORT_MAX_TOKENS,
                "token_ids_sha256": sha256_ids(s_ids),
                "rendered_sha256": sha256_text(s_rendered),
            }
        )

        # Long tier: primary file + disjoint supporting source files.
        l_rendered, l_ids, l_used = take_lines_to_budget(
            tok, tpl, spec["title"], all_sections, LONG_TARGETS[i]
        )
        check_special_invariants(l_ids, specials, f"long/{tid}")
        tokens_payload["long"][tid] = l_ids
        tiers_meta["long"]["tasks"].append(
            {
                "id": tid,
                "title": spec["title"],
                "primary_source": spec["primary"],
                "sources": l_used,
                "target_tokens": LONG_TARGETS[i],
                "prompt_tokens": len(l_ids),
                "max_tokens": LONG_MAX_TOKENS,
                "token_ids_sha256": sha256_ids(l_ids),
                "rendered_sha256": sha256_text(l_rendered),
            }
        )

    # Prefix-reuse tier: one shared repository patch prefix + 8 distinct suffixes.
    prefix_raw = sanitize_code(git_show_text(commit, PREFIX_SOURCE)).splitlines()
    head_text = format_prefix_header(PREFIX_SOURCE)
    lo, hi = 1, len(prefix_raw)
    best = 0
    while lo <= hi:
        mid = (lo + hi) // 2
        cand = head_text + "\n".join(prefix_raw[:mid]) + "\n```\n\n"
        n_tok = len(tok.encode(cand, add_special_tokens=False).ids)
        if n_tok <= PREFIX_TARGET_TOKENS:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    if best <= 0:
        raise ValueError("prefix target too small")

    prefix_text = head_text + "\n".join(prefix_raw[:best]) + "\n```\n\n"
    prefix_ids = tok.encode(prefix_text, add_special_tokens=False).ids
    tokens_payload["prefix"]["shared_prefix_ids"] = prefix_ids
    tiers_meta["prefix"]["shared_prefix_lines"] = best
    tiers_meta["prefix"]["shared_prefix_tokens"] = len(prefix_ids)
    tiers_meta["prefix"]["shared_prefix_sha256"] = sha256_ids(prefix_ids)
    tiers_meta["prefix"]["shared_prefix_text_sha256"] = sha256_text(prefix_text)

    for i, spec in enumerate(TASK_SPECS):
        tid = f"p{i}_{spec['id'].split('_', 1)[1]}"
        suffix_text = format_prefix_suffix(spec["title"], spec["primary"])
        suffix_ids = tok.encode(suffix_text, add_special_tokens=False).ids
        full_ids = prefix_ids + suffix_ids
        # Verify no BPE merge crosses the shared-prefix boundary.
        reencoded = tok.encode(prefix_text + suffix_text, add_special_tokens=False).ids
        if reencoded != full_ids:
            raise ValueError(f"prefix boundary BPE merge detected for {tid}")
        check_special_invariants(full_ids, specials, f"prefix/{tid}")
        tokens_payload["prefix"]["tasks"][tid] = suffix_ids
        tiers_meta["prefix"]["tasks"].append(
            {
                "id": tid,
                "title": spec["title"],
                "focus_source": spec["primary"],
                "prefix_tokens": len(prefix_ids),
                "suffix_tokens": len(suffix_ids),
                "prompt_tokens": len(full_ids),
                "max_tokens": PREFIX_MAX_TOKENS,
                "suffix_ids_sha256": sha256_ids(suffix_ids),
                "token_ids_sha256": sha256_ids(full_ids),
                "suffix_text_sha256": sha256_text(suffix_text),
            }
        )

    scenarios = generate_scenarios(tiers_meta)

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    tokens_filename = manifest_path.stem + ".tokens.json.gz"
    tokens_path = manifest_path.parent / tokens_filename
    raw_tokens_bytes = json.dumps(
        tokens_payload, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    buf = io.BytesIO()
    with gzip.GzipFile(
        filename="", mode="wb", fileobj=buf, compresslevel=9, mtime=0
    ) as gz:
        gz.write(raw_tokens_bytes)
    gz_bytes = buf.getvalue()
    tokens_path.write_bytes(gz_bytes)

    manifest = {
        "schema": "sm86.p0_fixture.v1",
        "fixture_id": manifest_path.stem,
        "source_commit": commit,
        "tokenizer_sha256": sha256_bytes((tokenizer_dir / "tokenizer.json").read_bytes()),
        "chat_template_sha256": sha256_bytes(
            (tokenizer_dir / "chat_template.jinja").read_bytes()
        ),
        "tokenizer_config_sha256": sha256_bytes(
            (tokenizer_dir / "tokenizer_config.json").read_bytes()
        ),
        "special_tokens": specials,
        "engine_target": ENGINE_TARGET,
        "kv_settings": KV_SETTINGS,
        "sampling": SAMPLING,
        "comparison_matrix": COMPARISON_MATRIX,
        "telemetry_fields": TELEMETRY_FIELDS,
        "tokens_file": tokens_filename,
        "tokens_file_sha256": sha256_bytes(gz_bytes),
        "tiers": tiers_meta,
        "scenarios": scenarios,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {manifest_path} and {tokens_path} ({len(gz_bytes)} bytes gzipped)")


def load_fixture(
    manifest_path: Path = DEFAULT_MANIFEST,
) -> tuple[dict[str, Any], dict[str, dict[str, list[int]]]]:
    """Load manifest and materialize exact prompt token_ids for every tier/task."""
    manifest = json.loads(manifest_path.read_text("utf-8"))
    tokens_path = manifest_path.parent / manifest["tokens_file"]
    gz_bytes = tokens_path.read_bytes()
    actual_gz_sha = sha256_bytes(gz_bytes)
    if actual_gz_sha != manifest["tokens_file_sha256"]:
        raise ValueError(
            f"tokens file SHA mismatch: {actual_gz_sha} != {manifest['tokens_file_sha256']}"
        )
    payload = json.loads(gzip.decompress(gz_bytes).decode("utf-8"))
    materialized: dict[str, dict[str, list[int]]] = {
        "short": payload["short"],
        "long": payload["long"],
        "prefix": {},
    }
    shared_prefix = payload["prefix"]["shared_prefix_ids"]
    for tid, suffix_ids in payload["prefix"]["tasks"].items():
        materialized["prefix"][tid] = shared_prefix + suffix_ids
    return manifest, materialized


def verify_fixture(
    manifest_path: Path, check_tokenizer: bool, tokenizer_dir: Path
) -> None:
    manifest, materialized = load_fixture(manifest_path)
    if manifest.get("schema") != "sm86.p0_fixture.v1":
        raise ValueError(f"unexpected schema: {manifest.get('schema')}")
    specials = manifest["special_tokens"]
    pool = manifest["kv_settings"]["pool_tokens"]
    align = manifest["kv_settings"]["page_align"]
    max_seqs = manifest["kv_settings"]["max_seqs"]

    long_sources: dict[str, str] = {}
    for tier in ("short", "long"):
        tasks = manifest["tiers"][tier]["tasks"]
        if len(tasks) != max_seqs:
            raise ValueError(f"{tier}: expected {max_seqs} tasks, got {len(tasks)}")
        for t in tasks:
            tid = t["id"]
            ids = materialized[tier][tid]
            if len(ids) != t["prompt_tokens"]:
                raise ValueError(f"{tier}/{tid}: length {len(ids)} != {t['prompt_tokens']}")
            if sha256_ids(ids) != t["token_ids_sha256"]:
                raise ValueError(f"{tier}/{tid}: token_ids SHA mismatch")
            check_special_invariants(ids, specials, f"{tier}/{tid}")
            if tier == "long":
                for src in t["sources"]:
                    if src in long_sources:
                        raise ValueError(
                            f"long source {src} shared by {long_sources[src]} and {tid}"
                        )
                    long_sources[src] = tid

    ptier = manifest["tiers"]["prefix"]
    plen = ptier["shared_prefix_tokens"]
    prefix_ref: list[int] | None = None
    for t in ptier["tasks"]:
        tid = t["id"]
        ids = materialized["prefix"][tid]
        if len(ids) != t["prompt_tokens"]:
            raise ValueError(f"prefix/{tid}: length mismatch")
        if len(ids[:plen]) != plen or len(ids[plen:]) != t["suffix_tokens"]:
            raise ValueError(f"prefix/{tid}: prefix/suffix split mismatch")
        if sha256_ids(ids[:plen]) != ptier["shared_prefix_sha256"]:
            raise ValueError(f"prefix/{tid}: shared prefix SHA mismatch")
        if sha256_ids(ids[plen:]) != t["suffix_ids_sha256"]:
            raise ValueError(f"prefix/{tid}: suffix SHA mismatch")
        if sha256_ids(ids) != t["token_ids_sha256"]:
            raise ValueError(f"prefix/{tid}: full token_ids SHA mismatch")
        if prefix_ref is None:
            prefix_ref = ids[:plen]
        elif ids[:plen] != prefix_ref:
            raise ValueError(f"prefix/{tid}: prefix bytes differ across tasks")
        check_special_invariants(ids, specials, f"prefix/{tid}")

    for scen_name, by_tier in manifest["scenarios"].items():
        for tier, by_n in by_tier.items():
            for n_str, entry in by_n.items():
                n = int(n_str)
                reqs = entry["requests"]
                if len(reqs) != n:
                    raise ValueError(f"{scen_name}/{tier}/{n}: request count mismatch")
                kv_sum = 0
                for req in reqs:
                    kv_expected = align_up(
                        req["prompt_tokens"] + req["max_tokens"] + 1, align
                    )
                    if req["kv_reserved_tokens"] != kv_expected:
                        raise ValueError(
                            f"{scen_name}/{tier}/{n}/{req['task_id']}: bad KV align"
                        )
                    kv_sum += kv_expected
                if kv_sum != entry["total_kv_reserved_tokens"]:
                    raise ValueError(f"{scen_name}/{tier}/{n}: KV sum mismatch")
                if kv_sum > pool:
                    raise ValueError(
                        f"{scen_name}/{tier}/{n}: KV {kv_sum} exceeds pool {pool}"
                    )

    if check_tokenizer:
        tok, tpl, tok_specials = load_renderer(tokenizer_dir)
        if tok_specials != specials:
            raise ValueError("tokenizer special IDs differ from manifest")
        if (
            sha256_bytes((tokenizer_dir / "tokenizer.json").read_bytes())
            != manifest["tokenizer_sha256"]
        ):
            raise ValueError("tokenizer.json SHA mismatch")
        if (
            sha256_bytes((tokenizer_dir / "chat_template.jinja").read_bytes())
            != manifest["chat_template_sha256"]
        ):
            raise ValueError("chat_template.jinja SHA mismatch")
        commit = manifest["source_commit"]
        for tier in ("short", "long"):
            for t in manifest["tiers"][tier]["tasks"]:
                spec = next(s for s in TASK_SPECS if s["id"] == t["id"])
                paths = (
                    [spec["primary"], *spec["extra_sources"]]
                    if tier == "long"
                    else [spec["primary"]]
                )
                sections = [(p, git_show_text(commit, p)) for p in paths]
                rendered, ids, _ = take_lines_to_budget(
                    tok, tpl, t["title"], sections, t["target_tokens"]
                )
                if ids != materialized[tier][t["id"]]:
                    raise ValueError(f"round-trip token mismatch for {tier}/{t['id']}")
                if sha256_text(rendered) != t["rendered_sha256"]:
                    raise ValueError(f"round-trip rendered SHA mismatch for {tier}/{t['id']}")

        prefix_raw = sanitize_code(
            git_show_text(commit, ptier["shared_prefix_source"])
        ).splitlines()
        prefix_text = (
            format_prefix_header(ptier["shared_prefix_source"])
            + "\n".join(prefix_raw[: ptier["shared_prefix_lines"]])
            + "\n```\n\n"
        )
        prefix_ids = tok.encode(prefix_text, add_special_tokens=False).ids
        if sha256_ids(prefix_ids) != ptier["shared_prefix_sha256"]:
            raise ValueError("round-trip shared prefix SHA mismatch")
        for t in ptier["tasks"]:
            suffix_text = format_prefix_suffix(t["title"], t["focus_source"])
            suffix_ids = tok.encode(suffix_text, add_special_tokens=False).ids
            if sha256_ids(suffix_ids) != t["suffix_ids_sha256"]:
                raise ValueError(f"round-trip prefix suffix mismatch for {t['id']}")
            if prefix_ids + suffix_ids != materialized["prefix"][t["id"]]:
                raise ValueError(f"round-trip prefix full IDs mismatch for {t['id']}")

    print(
        f"OK {manifest['fixture_id']} (commit {manifest['source_commit'][:12]}, "
        f"tokenizer_roundtrip={check_tokenizer})"
    )


def reconstruct_messages(
    manifest: dict[str, Any], tier: str, task_id: str, tokenizer_dir: Path
) -> list[dict[str, str]]:
    """Reconstruct exact OpenAI chat messages matching the frozen fixture task."""
    commit = manifest["source_commit"]
    if tier == "prefix":
        ptier = manifest["tiers"]["prefix"]
        task = next(t for t in ptier["tasks"] if t["id"] == task_id)
        prefix_raw = sanitize_code(
            git_show_text(commit, ptier["shared_prefix_source"])
        ).splitlines()
        prefix_body = (
            f"Shared repository patch ({ptier['shared_prefix_source']}):\n```diff\n"
            + "\n".join(prefix_raw[: ptier["shared_prefix_lines"]])
            + "\n```\n\n"
        )
        suffix_body = (
            f"Task: {task['title']} Focus specifically on interactions with "
            f"{task['focus_source']} and provide actionable verification steps."
        )
        expected_prefix = format_prefix_header(ptier["shared_prefix_source"]) + (
            "\n".join(prefix_raw[: ptier["shared_prefix_lines"]]) + "\n```\n\n"
        )
        if sha256_text(expected_prefix) != ptier["shared_prefix_text_sha256"]:
            raise ValueError(f"prefix text SHA mismatch for {task_id}")
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prefix_body + suffix_body},
        ]

    task = next(t for t in manifest["tiers"][tier]["tasks"] if t["id"] == task_id)
    spec = next(s for s in TASK_SPECS if s["id"] == task_id)
    paths = (
        [spec["primary"], *spec["extra_sources"]]
        if tier == "long"
        else [spec["primary"]]
    )
    sections = [(p, git_show_text(commit, p)) for p in paths]
    tok, tpl, _ = load_renderer(tokenizer_dir)
    rendered, ids, _ = take_lines_to_budget(
        tok, tpl, task["title"], sections, task["target_tokens"]
    )
    if sha256_text(rendered) != task["rendered_sha256"]:
        raise ValueError(f"rendered SHA mismatch for {tier}/{task_id}")
    if sha256_ids(ids) != task["token_ids_sha256"]:
        raise ValueError(f"token_ids SHA mismatch for {tier}/{task_id}")
    # Recover exact user message body between the framing markers.
    marker = "<|im_start|>user\n"
    end_marker = "<|im_end|>\n<|im_start|>assistant\n<think>"
    start = rendered.index(marker) + len(marker)
    stop = rendered.rindex(end_marker)
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": rendered[start:stop]},
    ]


def summarize_fixture(manifest_path: Path) -> None:
    manifest = json.loads(manifest_path.read_text("utf-8"))
    print(f"Fixture: {manifest['fixture_id']} ({manifest['schema']})")
    print(f"Source commit: {manifest['source_commit']}")
    print(
        f"Engine target: {manifest['engine_target']['name']} "
        f"{manifest['engine_target']['version']}"
    )
    print(f"KV settings: {manifest['kv_settings']}")
    print()
    for tier in ("short", "long"):
        tasks = manifest["tiers"][tier]["tasks"]
        lens = [t["prompt_tokens"] for t in tasks]
        print(
            f"Tier {tier:6s}: n={len(tasks)} prompt_tokens={lens} "
            f"total={sum(lens)} max_tokens={tasks[0]['max_tokens']}"
        )
    pt = manifest["tiers"]["prefix"]
    plens = [t["prompt_tokens"] for t in pt["tasks"]]
    print(
        f"Tier prefix: n={len(pt['tasks'])} shared_prefix={pt['shared_prefix_tokens']} "
        f"full_tokens={plens} max_tokens={pt['tasks'][0]['max_tokens']}"
    )
    print()
    for scen_name, by_tier in manifest["scenarios"].items():
        for tier, by_n in by_tier.items():
            n8 = by_n["8"]
            arr = [r["arrival_ms"] for r in n8["requests"]]
            out = [r["max_tokens"] for r in n8["requests"]]
            print(
                f"Scenario {scen_name:12s} [{tier:6s}] n=8: "
                f"kv={n8['total_kv_reserved_tokens']}/{manifest['kv_settings']['pool_tokens']} "
                f"arr_ms={arr} out={out}"
            )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    pb = sub.add_parser("build", help="Generate frozen fixture from pinned Git commit")
    pb.add_argument("--source-commit", default=DEFAULT_SOURCE_COMMIT)
    pb.add_argument("--tokenizer-dir", type=Path, default=ROOT / "build/tokenizer")
    pb.add_argument("--output", type=Path, default=DEFAULT_MANIFEST)

    pv = sub.add_parser("verify", help="Verify fixture hashes, invariants, and KV bounds")
    pv.add_argument("manifest", type=Path, nargs="?", default=DEFAULT_MANIFEST)
    pv.add_argument("--check-tokenizer", action="store_true")
    pv.add_argument("--tokenizer-dir", type=Path, default=ROOT / "build/tokenizer")

    ps = sub.add_parser("summary", help="Print compact fixture overview")
    ps.add_argument("manifest", type=Path, nargs="?", default=DEFAULT_MANIFEST)

    args = p.parse_args()
    if args.cmd == "build":
        build_fixture(args.source_commit, args.tokenizer_dir, args.output)
    elif args.cmd == "verify":
        verify_fixture(args.manifest, args.check_tokenizer, args.tokenizer_dir)
    elif args.cmd == "summary":
        summarize_fixture(args.manifest)


if __name__ == "__main__":
    main()
