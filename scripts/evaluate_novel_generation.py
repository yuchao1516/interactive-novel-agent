"""Run a capped qwen-plus comparison on the novel-derived memory cases."""
import argparse
import hashlib
import json
import math
import platform
import random
import sys
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from novel.config import load_config
from novel.llm import MockLLM, ModelError, RemoteLLM
from novel.memory import Memory, Vectorizer, retrieve
from novel.state import ROOT


class CappedModel:
    def __init__(self, model, config, path, max_calls, budget_cny):
        self.model, self.config, self.name = model, config, model.name
        self.path, self.max_calls, self.budget_cny = path, max_calls, budget_cny
        self.calls = 0
        self.reserve = 0.0
        self.input_tokens = self.output_tokens = 0

    def complete(self, system, payload):
        input_allowance = len(system.encode()) + len(json.dumps(payload, ensure_ascii=False).encode()) + 1024
        reserve = (input_allowance * 0.8 + self.config.max_tokens * 8) / 1_000_000
        if input_allowance > 32768 or self.calls >= self.max_calls or self.reserve + reserve > self.budget_cny:
            raise ModelError('本轮调用次数或费用预留上限已达到。')
        self.calls += 1
        self.reserve += reserve
        try:
            completion = self.model.complete(system, payload)
        except Exception as error:
            with self.path.open('a', encoding='utf-8') as stream:
                stream.write(json.dumps({'call': self.calls, 'status': 'failed', 'error_type': type(error).__name__,
                                         'payload': payload, 'reserve_cny': reserve}, ensure_ascii=False) + '\n')
            raise
        self.input_tokens += completion.input_tokens or 0
        self.output_tokens += completion.output_tokens or 0
        row = {'call': self.calls, 'status': 'complete', 'payload': payload, 'content': completion.content,
               'input_tokens': completion.input_tokens, 'output_tokens': completion.output_tokens,
               'elapsed_ms': completion.elapsed_ms, 'network_retries': completion.network_retries,
               'reserve_cny': reserve}
        with self.path.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
        return completion


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--embedding', choices=['char', 'bge'], default='bge')
    parser.add_argument('--backend', choices=['mock', 'remote'], default='remote')
    parser.add_argument('--limit-per-class', type=int, default=6)
    parser.add_argument('--methods', nargs='+', choices=['M0', 'M2', 'M3'], default=['M0', 'M2', 'M3'])
    parser.add_argument('--max-calls', type=int, default=36)
    parser.add_argument('--budget-cny', type=float, default=1.0)
    parser.add_argument('--output', type=Path, default=ROOT / 'experiments/results/novel-generation')
    args = parser.parse_args()
    if args.limit_per_class < 1 or args.max_calls < 1 or not math.isfinite(args.budget_cny) or args.budget_cny <= 0:
        parser.error('样本数、调用上限和预算必须为正数。')

    dataset_path = ROOT / 'data/dragon_authorized_cases_lwh.json'
    dataset = json.loads(dataset_path.read_text(encoding='utf-8'))
    config = replace(load_config(), network_retries=0, repair_retries=0)
    raw_model = RemoteLLM(config) if args.backend == 'remote' else MockLLM()
    vectorizer = Vectorizer(config.embedding_model, config.embedding_revision) if args.embedding == 'bge' else Vectorizer()
    rng = random.Random(20261202)
    selected = []
    for answerable in (True, False):
        pool = [case for case in dataset['cases'] if case['answerable'] is answerable]
        rng.shuffle(pool)
        selected.extend(pool[:args.limit_per_class])

    run = args.output / f"{raw_model.name}-{args.embedding}-{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}"
    run.mkdir(parents=True)
    meter = CappedModel(raw_model, config, run / 'calls.jsonl', args.max_calls, args.budget_cny)
    memories = [Memory(row['id'], row['turn'], row['content'], row['kind'], row['importance'],
                       tuple(row['viewers']), row['source']) for row in dataset['memory_bank']]
    cases_out = []
    for method in dict.fromkeys(args.methods):
        for case in selected:
            ranked = [] if method == 'M0' else retrieve(memories, 'lead', case['question'], len(memories)+1,
                'vector' if method == 'M2' else 'weighted', vectorizer, config.top_k, config.recent,
                config.half_life, config.weights)
            context = [{'id': hit.memory.id, 'content': hit.memory.content, 'source': hit.memory.source}
                       for hit in ranked]
            if args.backend == 'remote':
                payload = {'question': case['question'], 'evidence_policy': '只依据 memories 作答；证据未支持时 abstained=true。',
                           'memories': context}
                system = ('你是有证据约束的小说记忆问答器。只使用用户消息中的 memories 回答，不补充外部知识或故事情节。'
                          '输出 JSON：answer 为简短答案或空字符串，evidence_ids 为支持答案的记忆 ID 数组，'
                          'abstained 为布尔值。没有直接证据时 abstained=true。')
            else:
                payload = {'request': '回忆一下：' + case['question'], 'catalog': [
                    {'id': 'recall', 'words': ['回忆']}, {'id': 'observe', 'words': ['观察']}],
                    'selected_action': None, 'profile_memory': [], 'recent': [], 'retrieved': context}
                system = 'Mock 基线只复述检索列表第一条；没有检索结果时承认没有依据。'
            completion = meter.complete(system, payload)
            try:
                parsed = json.loads(completion.content)
                if args.backend == 'remote':
                    answer = parsed['answer']
                    evidence_ids = parsed['evidence_ids']
                    abstained = parsed['abstained']
                    valid = isinstance(answer, str) and isinstance(evidence_ids, list) and isinstance(abstained, bool)
                else:
                    answer = parsed['narrative']
                    evidence_ids = [context[0]['id']] if context else []
                    abstained = not bool(context)
                    valid = isinstance(answer, str)
            except (json.JSONDecodeError, KeyError, TypeError):
                answer, evidence_ids, abstained, valid = '', [], False, False
            correct = valid and ((case['gold_answer'] in answer and not abstained) if case['answerable']
                                 else abstained)
            cases_out.append({'case_id': case['id'], 'answerable': case['answerable'], 'method': method,
                              'question': case['question'], 'gold_answer': case['gold_answer'], 'answer': answer,
                              'evidence_ids': evidence_ids, 'abstained': abstained, 'valid_json': valid,
                              'correct_heuristic': correct, 'retrieved_ids': [hit.memory.id for hit in ranked],
                              'input_tokens': completion.input_tokens, 'output_tokens': completion.output_tokens})

    with (run / 'cases.jsonl').open('w', encoding='utf-8') as stream:
        for row in cases_out:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    by_method = {}
    for method in dict.fromkeys(args.methods):
        rows = [row for row in cases_out if row['method'] == method]
        for answerable in (True, False):
            subset = [row for row in rows if row['answerable'] is answerable]
            by_method.setdefault(method, {})['answerable' if answerable else 'abstention'] = {
                'n': len(subset), 'heuristic_correct': sum(row['correct_heuristic'] for row in subset)}
    meter_info = {'calls': meter.calls, 'max_calls': args.max_calls, 'budget_cny': args.budget_cny,
                  'reserved_cny': meter.reserve, 'input_tokens': meter.input_tokens,
                  'output_tokens': meter.output_tokens,
                  'usage_estimate_cny': (meter.input_tokens * .8 + meter.output_tokens * 2) / 1_000_000}
    summary = {'status': 'complete' if len(cases_out) == len(selected) * len(set(args.methods)) else 'partial',
               'backend': 'remote-json-rag' if args.backend == 'remote' else 'deterministic-mock-echo',
               'requested_model': raw_model.name, 'embedding': vectorizer.label,
               'methods': list(dict.fromkeys(args.methods)),
               'cases_per_answerability': {str(flag).lower(): sum(c['answerable'] is flag for c in selected)
                                           for flag in (True, False)},
               'case_ids': [case['id'] for case in selected], 'case_results': by_method, 'meter': meter_info,
               'dataset_sha256': hashlib.sha256(dataset_path.read_bytes()).hexdigest(),
               'source_sha256': dataset['source_sha256'], 'python': platform.python_version(),
               'generation_heuristic_limit': 'Answer substring plus abstained JSON flag; manual semantic review is required.'}
    (run / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'run': str(run), **summary}, ensure_ascii=False))


if __name__ == '__main__':
    main()
