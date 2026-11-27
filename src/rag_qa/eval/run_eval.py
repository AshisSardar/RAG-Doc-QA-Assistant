"""Evaluation CLI: python -m rag_qa.eval.run_eval [--no-judge] [--top-k N] [--limit N]

LLM calls: 1 answer call per question (LLM_MODEL), plus 1 judge call
per question (JUDGE_MODEL) unless --no-judge. With --retrieval-only, no LLM calls at all.
"""

import argparse
import json
import statistics
from datetime import datetime
from pathlib import Path

from rag_qa.config import get_settings
from rag_qa.eval.dataset import load_dataset
from rag_qa.eval.metrics import hit_at_k, judge_answer, precision_at_k, recall_at_k, reciprocal_rank
from rag_qa.generation.chain import answer_question
from rag_qa.generation.llm import get_judge, get_llm
from rag_qa.ingestion.loaders import SUPPORTED_EXTENSIONS
from rag_qa.ingestion.pipeline import ingest_files
from rag_qa.retrieval.retriever import retrieve
from rag_qa.vectorstore import get_vector_store


def _mean(values: list[float]) -> float | None:
    return round(statistics.fmean(values), 4) if values else None


def main(argv: list[str] | None = None) -> Path:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, help="JSONL test set (default: EVAL_DATASET)")
    p.add_argument("--docs-dir", type=Path, default=Path("data/eval/docs"), help="Corpus to ingest before evaluating")
    p.add_argument("--top-k", type=int, help="Override TOP_K")
    p.add_argument("--limit", type=int, help="Only evaluate the first N questions")
    p.add_argument("--no-judge", action="store_true", help="Skip LLM-judge answer metrics")
    p.add_argument("--retrieval-only", action="store_true", help="Retrieval metrics only: no LLM calls at all")
    args = p.parse_args(argv)

    base = get_settings()
    settings = base.model_copy(update={"collection_name": f"{base.collection_name}_eval"})
    top_k = args.top_k or settings.top_k
    items = load_dataset(args.dataset or settings.eval_dataset)[: args.limit]

    store = get_vector_store(settings)
    docs = sorted(f for f in args.docs_dir.iterdir() if f.suffix.lower() in SUPPORTED_EXTENSIONS)
    ingest_files(docs, store, settings)

    llm = None if args.retrieval_only else get_llm(settings)
    judge = None
    if not (args.retrieval_only or args.no_judge):
        judge = get_judge(settings)

    rows: list[dict] = []
    for i, item in enumerate(items, 1):
        relevant = set(item.relevant_sources)
        row: dict = {"question": item.question, "expected_answer": item.expected_answer}
        if llm is None:
            retrieved = retrieve(store, item.question, top_k, settings.retrieval_mode)
        else:
            result = answer_question(item.question, store, llm, top_k, settings.retrieval_mode)
            retrieved = result.retrieved
            row["answer"] = result.answer
            row["cited"] = [c.chunk_id for c in result.sources]
            if judge is not None:
                scores = judge_answer(judge, item.question, item.expected_answer, result.answer, retrieved, result.sources)
                row.update(scores.model_dump())
        row["retrieved"] = [{"chunk_id": c.chunk_id, "source": c.source, "score": c.score} for c in retrieved]
        if item.answerable:
            row.update(
                recall=recall_at_k(retrieved, relevant, top_k),
                precision=precision_at_k(retrieved, relevant, top_k),
                rr=reciprocal_rank(retrieved, relevant),
                hit=hit_at_k(retrieved, relevant, top_k),
            )
        rows.append(row)
        print(f"[{i}/{len(items)}] {item.question[:70]}")

    def col(name: str) -> list[float]:
        return [r[name] for r in rows if name in r]

    summary = {
        f"recall@{top_k}": _mean(col("recall")),
        f"precision@{top_k}": _mean(col("precision")),
        "mrr": _mean(col("rr")),
        f"hit_rate@{top_k}": _mean(col("hit")),
        "faithfulness": _mean(col("faithfulness")),
        "correctness": _mean(col("correctness")),
        "citation_accuracy": _mean(col("citation_accuracy")),
    }
    config = {
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "top_k": top_k,
        "retrieval_mode": settings.retrieval_mode,
        "embedding_model": f"{settings.embedding_provider}:{settings.embedding_model}",
        "vector_store": settings.vector_store,
        "llm_model": None if args.retrieval_only else f"{settings.llm_provider}:{settings.llm_model}",
        "judge_model": settings.judge_model if judge else None,
        "n_questions": len(items),
    }

    out_dir = Path(settings.reports_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = out_dir / f"eval_{stamp}.json"
    json_path.write_text(json.dumps({"config": config, "summary": summary, "rows": rows}, indent=2), encoding="utf-8")

    md = [f"# Eval report {stamp}", "", "## Config", ""]
    md += [f"- {k}: `{v}`" for k, v in config.items()]
    md += ["", "## Metrics", "", "| metric | value |", "|---|---|"]
    md += [f"| {k} | {'-' if v is None else v} |" for k, v in summary.items()]
    (out_dir / f"eval_{stamp}.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    print("\n" + "\n".join(f"{k:>20}: {'-' if v is None else v}" for k, v in summary.items()))
    print(f"\nReport: {json_path}")
    return json_path


if __name__ == "__main__":
    main()
