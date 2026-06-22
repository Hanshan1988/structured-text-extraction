"""
run_dataset_eval.py — Run langextract against the structured extraction dataset
using either a local LM Studio server or the HuggingFace Inference API
(OpenAI-compatible endpoint), then report precision / recall / F1.

Usage
-----
  # LM Studio (server must be running at http://localhost:1234)
  python run_dataset_eval.py --backend lmstudio --model qwen3.5-4b-mlx

  # HuggingFace Inference API  (HF_TOKEN read from ../.env)
  python run_dataset_eval.py --backend huggingface \\
      --model meta-llama/Llama-3.1-8B-Instruct

  # Custom base URL (e.g. dedicated HF endpoint or remote LM Studio)
  python run_dataset_eval.py --backend huggingface \\
      --model my-model \\
      --base-url https://my-endpoint.huggingface.cloud/v1/

  # Filter by subset, limit examples, pick a specific batch file
  python run_dataset_eval.py --backend lmstudio --model qwen3.5-4b-mlx \\
      --subset medical_medication --limit 5 \\
      --dataset data/structured_extraction_100.jsonl

  # Run both batches (default when --dataset is omitted)
  python run_dataset_eval.py --backend lmstudio --model qwen3.5-4b-mlx

Evaluation
----------
For each test example the script compares predicted (class, text) pairs against
ground-truth using case-insensitive exact match, reporting:
  Precision = TP / predicted_count
  Recall    = TP / ground_truth_count
  F1        = harmonic mean of P and R

Results are written per-example to --output (JSONL) and a summary table is
printed at the end.

Environment
-----------
HF_TOKEN is read from ../.env (one directory above this file).
It can also be set directly in the shell environment.
"""

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import langextract as lx
from langextract.factory import ModelConfig


# ── .env loader ───────────────────────────────────────────────────────────────

def _load_env(env_path: Path) -> None:
    """
    Load KEY=VALUE pairs from env_path into os.environ (never overwrites).
    Tries python-dotenv first; falls back to a simple line parser.
    """
    if not env_path.exists():
        return
    try:
        from dotenv import load_dotenv          # pip install python-dotenv
        load_dotenv(env_path, override=False)
    except ImportError:
        for raw in env_path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, val = line.partition("=")
            os.environ.setdefault(
                key.strip(),
                val.strip().strip('"').strip("'"),
            )


# ── Per-subset extraction prompts ─────────────────────────────────────────────

SUBSET_PROMPTS: dict[str, str] = {
    "medical_medication": (
        "Extract all medication entities in the order they appear in the text. "
        "Use exactly these classes: medication (drug name), dosage (dose amount), "
        "route (administration route such as PO, IV, or topically), "
        "frequency (how often, e.g. BID, once daily), duration (how long)."
    ),
    "medical_clinical": (
        "Extract all clinical entities in the order they appear. "
        "Classes: symptom (patient-reported complaint), diagnosis (confirmed condition), "
        "procedure (test or medical intervention), lab_test (name of lab test), "
        "lab_value (numeric or textual result), anatomy (body part or region), "
        "finding (observed clinical sign or imaging result)."
    ),
    "legal": (
        "Extract all legal entities in the order they appear. "
        "Classes: party (named entity in the agreement), date (calendar date or year), "
        "obligation (duty or commitment), condition (trigger or prerequisite), "
        "jurisdiction (governing law, state, or court), "
        "penalty (fine, damages, or consequence), term (time period or duration)."
    ),
    "financial": (
        "Extract all financial entities in the order they appear. "
        "Classes: organization (company or institution), amount (monetary or unit value), "
        "date (time reference), instrument (financial product such as bond, stock, or index), "
        "event (corporate action or market event), percentage (rate, yield, or change), "
        "person (named individual)."
    ),
    "scientific": (
        "Extract all scientific entities in the order they appear. "
        "Classes: compound (chemical, drug, or biological molecule), "
        "measurement (numeric value with unit), method (experimental technique or protocol), "
        "organism (species, strain, or cell line), "
        "property (physical or chemical characteristic), "
        "reaction (chemical or biological transformation)."
    ),
    "news_ner": (
        "Extract all named entities in the order they appear. "
        "Classes: person (full name of individual), organization (institution or group), "
        "location (place, city, country, or region), date (time reference), "
        "event (named occurrence or action), role (title or position held by a person)."
    ),
    "ecommerce": (
        "Extract all product listing entities in the order they appear. "
        "Classes: brand (manufacturer or brand name), product (product name or model), "
        "price (listed price), specification (technical attribute, size, color, or feature), "
        "availability (stock status or delivery information), "
        "rating (review score), category (product type or category)."
    ),
    "resume": (
        "Extract all resume entities in the order they appear. "
        "Classes: person (full name), skill (technical or professional skill or certification), "
        "organization (company, university, or institution), role (job title or position), "
        "date (year or date range), education (degree or qualification), "
        "location (city, country, or region)."
    ),
}


# ── Helpers ───────────────────────────────────────────────────────────────────

def record_to_fewshot(record: dict) -> lx.data.ExampleData:
    """Convert a dataset record into a langextract few-shot ExampleData object."""
    return lx.data.ExampleData(
        text=record["text"],
        extractions=[
            lx.data.Extraction(
                extraction_class=e["extraction_class"],
                extraction_text=e["extraction_text"],
            )
            for e in record["extractions"]
        ],
    )


def compute_metrics(predicted: list[dict], ground_truth: list[dict]) -> dict:
    """
    Set-based P/R/F1 over (extraction_class, extraction_text.lower()) pairs.
    Duplicate (class, text) pairs within the same example are treated as one.
    """
    pred_set = {
        (e["extraction_class"], e["extraction_text"].strip().lower())
        for e in predicted
    }
    gt_set = {
        (e["extraction_class"], e["extraction_text"].strip().lower())
        for e in ground_truth
    }
    tp = len(pred_set & gt_set)
    precision = tp / len(pred_set) if pred_set else 0.0
    recall    = tp / len(gt_set)   if gt_set   else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0 else 0.0
    )
    return {
        "precision": round(precision, 4),
        "recall":    round(recall,    4),
        "f1":        round(f1,        4),
        "tp":        tp,
        "pred_n":    len(pred_set),
        "gt_n":      len(gt_set),
    }


def _avg(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


# ── ModelConfig factory ───────────────────────────────────────────────────────

def build_config(args: argparse.Namespace) -> ModelConfig:
    """
    Build a langextract ModelConfig for either LM Studio or HuggingFace.

    Both use provider="openai" with a custom base_url — the same pattern shown
    in run_medical_example.py.  response_format is forced to "text" so that
    non-OpenAI servers (LM Studio, HF TGI) don't reject the json_object mode
    that the OpenAI provider would otherwise send by default.
    """
    common_kwargs: dict = {
        "temperature": 0.0,
        "response_format": {"type": "text"},   # required for LM Studio & HF TGI
    }

    if args.backend == "lmstudio":
        base_url = args.base_url or "http://localhost:1234/v1"
        api_key  = "lm-studio"   # LM Studio ignores the key; any non-empty string works
        print(f"Backend : LM Studio  →  {base_url}")

    else:  # huggingface
        base_url = args.base_url or "https://router.huggingface.co/v1"
        api_key  = os.environ.get("HF_TOKEN", "")
        if not api_key:
            sys.exit(
                "ERROR: HF_TOKEN not found.\n"
                "  Add HF_TOKEN=hf_... to the .env file one level above this directory,\n"
                "  or export it in your shell before running."
            )
        print(f"Backend : HuggingFace  →  {base_url}")

    return ModelConfig(
        model_id=args.model,
        provider="openai",
        provider_kwargs={"base_url": base_url, "api_key": api_key, **common_kwargs},
    )


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Evaluate langextract on the structured extraction dataset.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument(
        "--backend", required=True, choices=["lmstudio", "huggingface"],
        help="Inference backend to use.",
    )
    p.add_argument(
        "--model", required=True,
        help="Model identifier (exact name shown in LM Studio, or HF repo id).",
    )
    p.add_argument(
        "--base-url", default=None,
        help="Override the default API base URL.",
    )
    p.add_argument(
        "--dataset", action="append", metavar="FILE", default=None,
        help=(
            "Path to a JSONL dataset file. "
            "May be repeated for multiple files. "
            "Defaults to both data/structured_extraction_100.jsonl "
            "and data/structured_extraction_long_100.jsonl."
        ),
    )
    p.add_argument(
        "--subset", default=None,
        help="Restrict evaluation to a single subset (e.g. medical_medication).",
    )
    p.add_argument(
        "--difficulty", choices=["easy", "medium", "hard"], default=None,
        help="Restrict evaluation to examples of this difficulty.",
    )
    p.add_argument(
        "--limit", type=int, default=None,
        help="Max number of test examples to run per subset.",
    )
    p.add_argument(
        "--few-shot", type=int, default=1, dest="few_shot",
        help=(
            "Number of examples to hold out as few-shot demonstrations per subset "
            "(taken from the start of each subset group). Default: 1."
        ),
    )
    p.add_argument(
        "--output", default="data/eval_results.jsonl",
        help="Path for per-example JSONL results. Default: data/eval_results.jsonl.",
    )
    p.add_argument(
        "--delay", type=float, default=0.5,
        help="Seconds to sleep between API calls (helps with rate limits). Default: 0.5.",
    )
    return p.parse_args()


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()

    # Load HF_TOKEN (and any other vars) from ../.env
    _load_env(Path(__file__).resolve().parent.parent / ".env")

    # ── Load dataset ──────────────────────────────────────────────────────────
    if args.dataset:
        dataset_paths = [Path(p) for p in args.dataset]
    else:
        dataset_paths = [
            Path("data/structured_extraction_100.jsonl"),
            Path("data/structured_extraction_long_100.jsonl"),
        ]

    all_records: list[dict] = []
    for path in dataset_paths:
        if not path.exists():
            print(f"Warning: dataset file not found — {path}", file=sys.stderr)
            continue
        loaded = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        print(f"Loaded {len(loaded):>3} records from {path}")
        all_records.extend(loaded)

    if not all_records:
        sys.exit("No records loaded. Check the --dataset path(s).")

    # Optional filters
    if args.subset:
        all_records = [r for r in all_records if r["metadata"]["subset"] == args.subset]
        if not all_records:
            sys.exit(f"No records match subset='{args.subset}'.")

    if args.difficulty:
        all_records = [
            r for r in all_records
            if r["metadata"].get("difficulty") == args.difficulty
        ]
        if not all_records:
            sys.exit(f"No records match difficulty='{args.difficulty}'.")

    print(f"Total records after filters: {len(all_records)}")

    # ── Build model config ────────────────────────────────────────────────────
    config = build_config(args)
    print(f"Model   : {args.model}")
    print(f"Few-shot: {args.few_shot} per subset  |  Delay: {args.delay}s between calls\n")

    # ── Group by subset ───────────────────────────────────────────────────────
    by_subset: dict[str, list[dict]] = defaultdict(list)
    for r in all_records:
        by_subset[r["metadata"]["subset"]].append(r)

    # ── Eval loop ─────────────────────────────────────────────────────────────
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_file = open(output_path, "w", encoding="utf-8")   # noqa: WPS515

    all_metrics: list[dict] = []
    subset_metrics: dict[str, list[dict]] = defaultdict(list)

    try:
        for subset, records in sorted(by_subset.items()):
            n_fewshot = min(args.few_shot, max(0, len(records) - 1))
            fewshot_records = records[:n_fewshot]
            test_records    = records[n_fewshot:]

            if args.limit:
                test_records = test_records[: args.limit]

            if not test_records:
                print(f"[{subset}] Skipped — no test examples after holding out {n_fewshot} few-shot.")
                continue

            prompt        = SUBSET_PROMPTS.get(subset, "Extract all named entities in order of appearance.")
            fewshot_objs  = [record_to_fewshot(r) for r in fewshot_records]

            print(f"── {subset} {'─'*(54-len(subset))}")
            print(f"   few-shot: {len(fewshot_records)}  |  test: {len(test_records)}")

            for idx, record in enumerate(test_records, 1):
                doc_id     = record.get("document_id", f"rec_{idx}")
                difficulty = record["metadata"].get("difficulty", "?")
                print(f"  [{idx:>3}/{len(test_records)}] {doc_id} ({difficulty}) … ", end="", flush=True)

                t0 = time.time()
                predicted: list[dict] = []
                error_msg: str | None = None

                try:
                    result = lx.extract(
                        text_or_documents=record["text"],
                        prompt_description=prompt,
                        examples=fewshot_objs,
                        config=config,
                        fence_output=True,          # model wraps JSON in ```json fences
                        use_schema_constraints=False,  # skip strict schema mode (required for non-OpenAI servers)
                    )
                    predicted = [
                        {
                            "extraction_class": e.extraction_class,
                            "extraction_text":  e.extraction_text,
                            **(
                                {"char_interval": {
                                    "start_pos": e.char_interval.start_pos,
                                    "end_pos":   e.char_interval.end_pos,
                                }}
                                if e.char_interval else {}
                            ),
                        }
                        for e in result.extractions
                    ]
                except Exception as exc:
                    error_msg = str(exc)

                elapsed = round(time.time() - t0, 2)
                metrics = compute_metrics(predicted, record["extractions"])

                if error_msg:
                    print(f"ERROR  ({elapsed}s)")
                    print(f"         {error_msg[:120]}")
                else:
                    print(
                        f"F1={metrics['f1']:.2f}  "
                        f"P={metrics['precision']:.2f}  "
                        f"R={metrics['recall']:.2f}  "
                        f"({metrics['tp']}/{metrics['gt_n']} matches, {elapsed}s)"
                    )

                result_record = {
                    "document_id": doc_id,
                    "subset":      subset,
                    "difficulty":  difficulty,
                    "text":        record["text"],
                    "ground_truth": record["extractions"],
                    "predicted":   predicted,
                    "metrics":     metrics,
                    "latency_s":   elapsed,
                    "model":       args.model,
                    "backend":     args.backend,
                    **({"error": error_msg} if error_msg else {}),
                }
                out_file.write(json.dumps(result_record, ensure_ascii=False) + "\n")
                out_file.flush()

                all_metrics.append(metrics)
                subset_metrics[subset].append(metrics)

                if args.delay > 0 and idx < len(test_records):
                    time.sleep(args.delay)

    finally:
        out_file.close()

    # ── Summary ───────────────────────────────────────────────────────────────
    print()
    print("=" * 65)
    print(f" SUMMARY   model={args.model}   backend={args.backend}")
    print("=" * 65)
    print(f"  {'Subset':<26} {'N':>4}  {'Prec':>6}  {'Rec':>6}  {'F1':>6}")
    print("  " + "-" * 51)
    for subset, mlist in sorted(subset_metrics.items()):
        avg_p  = _avg([m["precision"] for m in mlist])
        avg_r  = _avg([m["recall"]    for m in mlist])
        avg_f1 = _avg([m["f1"]        for m in mlist])
        print(f"  {subset:<26} {len(mlist):>4}  {avg_p:>6.3f}  {avg_r:>6.3f}  {avg_f1:>6.3f}")
    if all_metrics:
        print("  " + "-" * 51)
        print(
            f"  {'OVERALL':<26} {len(all_metrics):>4}  "
            f"{_avg([m['precision'] for m in all_metrics]):>6.3f}  "
            f"{_avg([m['recall']    for m in all_metrics]):>6.3f}  "
            f"{_avg([m['f1']        for m in all_metrics]):>6.3f}"
        )
    print("=" * 65)
    print(f"\nPer-example results → {output_path}")


if __name__ == "__main__":
    main()