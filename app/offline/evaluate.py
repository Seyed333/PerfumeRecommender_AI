from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

from app.schemas import PerfumeRef, RecommendRequest
from app.services.recommender import get_recommender


def load_cases(path: Path) -> List[Dict[str, Any]]:
    with path.open('r', encoding='utf-8') as f:
        if path.suffix == '.jsonl':
            return [json.loads(line) for line in f if line.strip()]
        return json.load(f)


def main() -> None:
    parser = argparse.ArgumentParser(description='Evaluate recommendations against held-out liked/wanted perfumes.')
    parser.add_argument('--cases', required=True, help='JSON/JSONL evaluation cases.')
    parser.add_argument('--k', type=int, default=10)
    args = parser.parse_args()

    recommender = get_recommender()
    recommender.load()
    cases = load_cases(Path(args.cases))
    hits = 0
    total = 0
    reciprocal_ranks = []

    for case in cases:
        # Expected case format:
        # {"input_like_ids": [925, ...], "target_ids": [123, 456], "gender": "male", ...}
        req = RecommendRequest(
            gender=case.get('gender'),
            interested_notes=case.get('interested_notes') or [],
            desired_scent=case.get('desired_scent') or [],
            usage_situation=case.get('usage_situation'),
            usage_season=case.get('usage_season') or [],
            perfumes_like=[PerfumeRef(fragrantica_id=int(x)) for x in case.get('input_like_ids', [])],
            perfumes_have=[PerfumeRef(fragrantica_id=int(x)) for x in case.get('input_have_ids', [])],
            perfumes_want=[PerfumeRef(fragrantica_id=int(x)) for x in case.get('input_want_ids', [])],
            limit=args.k,
        )
        target_ids = set(int(x) for x in case.get('target_ids', []))
        if not target_ids:
            continue
        resp = recommender.recommend(req)
        pred_ids = [r.f_id for r in resp.recommendations]
        total += 1
        if target_ids & set(pred_ids):
            hits += 1
            first_rank = min(i + 1 for i, pid in enumerate(pred_ids) if pid in target_ids)
            reciprocal_ranks.append(1.0 / first_rank)
        else:
            reciprocal_ranks.append(0.0)

    print(json.dumps({
        'cases': total,
        f'hit@{args.k}': hits / total if total else 0.0,
        f'mrr@{args.k}': sum(reciprocal_ranks) / total if total else 0.0,
    }, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
