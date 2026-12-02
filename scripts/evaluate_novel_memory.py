"""Evaluate retrieval against the authorized novel-derived fact benchmark."""
import argparse
import csv
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from novel.config import load_config
from novel.memory import Memory, Vectorizer, retrieve
from novel.state import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--embedding', choices=['char', 'bge'], default='char')
    parser.add_argument('--top-k', type=int, default=5)
    parser.add_argument('--output', type=Path, default=ROOT / 'experiments/results/novel-memory')
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error('--top-k must be positive')

    dataset_path = ROOT / 'data/dragon_authorized_cases_lwh.json'
    dataset = json.loads(dataset_path.read_text(encoding='utf-8'))
    config = load_config()
    vectorizer = Vectorizer(config.embedding_model, config.embedding_revision) if args.embedding == 'bge' else Vectorizer()
    memories = [Memory(**{**row, 'viewers': tuple(row['viewers'])}) for row in dataset['memory_bank']]
    answerable = [case for case in dataset['cases'] if case['answerable']]
    rows = []
    for case in answerable:
        relevant = {item['fact_id'] for item in case['evidence']}
        ranked = retrieve(memories, 'lead', case['question'], len(memories) + 1, 'vector', vectorizer,
                          args.top_k, config.recent, config.half_life, config.weights)
        ranked_ids = [hit.memory.id for hit in ranked]
        hits = relevant.intersection(ranked_ids)
        first = next((rank for rank, fid in enumerate(ranked_ids, 1) if fid in relevant), None)
        rows.append({'case_id': case['id'], 'question': case['question'],
                     'gold_fact_ids': '|'.join(sorted(relevant)), 'ranked_fact_ids': '|'.join(ranked_ids),
                     'recall_at_k': len(hits) / len(relevant), 'reciprocal_rank': 1 / first if first else 0,
                     'gold_answer': case['gold_answer']})

    run = args.output / f"{args.embedding}-{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}"
    run.mkdir(parents=True)
    with (run / 'cases.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {'status': 'complete', 'mode': 'retrieval-only; no generation model called',
               'dataset': str(dataset_path.relative_to(ROOT)),
               'dataset_sha256': hashlib.sha256(dataset_path.read_bytes()).hexdigest(),
               'source_sha256': dataset['source_sha256'], 'embedding': vectorizer.label,
               'top_k': args.top_k, 'memory_count': len(memories), 'answerable_cases': len(rows),
               'recall_at_k': sum(r['recall_at_k'] for r in rows) / len(rows),
               'mrr': sum(r['reciprocal_rank'] for r in rows) / len(rows),
               'python': platform.python_version(), 'cases_file': 'cases.csv',
               'limitation': 'This measures retrieval only; refusal behavior and answer correctness require a generation evaluation.'}
    (run / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'run': str(run), **summary}, ensure_ascii=False))


if __name__ == '__main__':
    main()
