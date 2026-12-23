"""Command-line runner for long, resumable RepoViva evaluations and 3-mode comparison."""

import argparse
import json
from pathlib import Path
from uuid import UUID

from app.config import get_settings
from app.db import create_pool, run_migrations
from app.evaluation.dataset import load_eval_dataset
from app.evaluation.runner import compare_eval_runs, run_evaluation
from app.indexing.embedder import LocalSentenceTransformerEmbedder
from app.llm.groq import GroqClient


def _print_progress(idx: int, total: int, qid: str, status: str) -> None:
    print(f"[{idx}/{total}] {qid}: {status}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run or compare RepoViva evaluation benchmarks.")
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Run one retrieval mode (saves per question, resumable).")
    run_p.add_argument("--repo-id", required=True, type=UUID)
    run_p.add_argument("--mode", required=True, choices=["vector", "keyword", "hybrid", "hybrid_graph"])
    run_p.add_argument("--dataset", default="eval_data/sample_40_questions.json")
    run_p.add_argument("--run-generation", action="store_true")
    run_p.add_argument("--resume-run-id", type=UUID, default=None)
    run_p.add_argument("--top-k", type=int, default=5)

    cmp_p = sub.add_parser("compare", help="Compare retrieval modes on shared completed questions.")
    cmp_p.add_argument("--vector-run", required=True, type=UUID)
    cmp_p.add_argument("--keyword-run", required=True, type=UUID)
    cmp_p.add_argument("--hybrid-run", required=True, type=UUID)
    cmp_p.add_argument("--hybrid-graph-run", type=UUID, default=None)

    args = parser.parse_args()
    settings = get_settings()
    run_migrations(settings.database_url)
    pool = create_pool(settings.database_url)

    try:
        if args.command == "run":
            dataset = load_eval_dataset(Path(args.dataset))
            embedder = LocalSentenceTransformerEmbedder(settings.embedding_model, settings.embedding_dim)
            llm = GroqClient(settings) if args.run_generation else None
            summary = run_evaluation(
                repo_id=args.repo_id,
                dataset=dataset,
                mode=args.mode,
                pool=pool,
                embedder=embedder,
                settings=settings,
                llm_client=llm,
                run_generation=args.run_generation,
                top_k=args.top_k,
                resume_run_id=args.resume_run_id,
                progress_cb=_print_progress,
            )
            print(json.dumps({**summary.__dict__, "run_id": str(summary.run_id), "repo_id": str(summary.repo_id)}, indent=2))
            if summary.status != "completed":
                print(
                    f"\nRun stopped as {summary.status}. Resume with:\n"
                    f"  python -m app.evaluation.cli run --repo-id {summary.repo_id} "
                    f"--mode {summary.retrieval_mode} --dataset {args.dataset} "
                    f"{'--run-generation ' if args.run_generation else ''}--resume-run-id {summary.run_id}"
                )
        elif args.command == "compare":
            run_map = {
                "vector": args.vector_run,
                "keyword": args.keyword_run,
                "hybrid": args.hybrid_run,
            }
            if args.hybrid_graph_run is not None:
                run_map["hybrid_graph"] = args.hybrid_graph_run
            with pool.connection() as conn:
                comparison = compare_eval_runs(conn, run_map)
            print(json.dumps(comparison, indent=2))
    finally:
        pool.close()


if __name__ == "__main__":
    main()
