from __future__ import annotations

import argparse
import json
import logging
import os
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import joblib
import numpy as np
from scipy import sparse
from sentence_transformers import SentenceTransformer

try:
    import faiss  # type: ignore
except Exception:  # pragma: no cover
    faiss = None

try:
    from implicit.als import AlternatingLeastSquares
except Exception:  # pragma: no cover
    AlternatingLeastSquares = None

from app.config import get_settings
from app.logging_config import configure_logging
from app.services.availability import is_product_available
from app.services.features import build_perfume_profile
from app.services.mongodb import get_database
from app.services.normalizer import extract_fragrantica_id, parse_count

logger = logging.getLogger(__name__)


def _json_default(obj: Any) -> Any:
    if hasattr(obj, 'isoformat'):
        return obj.isoformat()
    try:
        from bson import ObjectId
        if isinstance(obj, ObjectId):
            return str(obj)
    except Exception:
        pass
    raise TypeError(f'Object of type {type(obj).__name__} is not JSON serializable')


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2, default=_json_default)


def fetch_collection(name: str, projection: Optional[Dict[str, int]] = None) -> List[Dict[str, Any]]:
    db = get_database()
    logger.info('Fetching collection %s', name)
    rows = list(db[name].find({}, projection=projection))
    logger.info('Fetched %d rows from %s', len(rows), name)
    return rows


def normalize_warehouse(rows: Iterable[Dict[str, Any]], min_stock: int) -> Dict[int, Dict[str, Any]]:
    out: Dict[int, Dict[str, Any]] = {}
    total = 0
    missing_fid = 0
    unavailable_examples: List[Dict[str, Any]] = []
    stock_field_counter: Counter[str] = Counter()
    for row in rows:
        total += 1
        f_id = extract_fragrantica_id(row.get('f_id'))
        if f_id is None:
            missing_fid += 1
            continue
        row = dict(row)
        row.pop('_id', None)
        row['f_id'] = int(f_id)
        for key in ['stock_quantity', 'quantity', 'qty', 'stock', 'is_in_stock', 'in_stock', 'stock_status', 'availability', 'status']:
            if key in row and row.get(key) is not None:
                stock_field_counter[key] += 1
        if is_product_available(row, min_stock=min_stock):
            out[int(f_id)] = row
        elif len(unavailable_examples) < 5:
            unavailable_examples.append({
                'f_id': row.get('f_id'),
                'name_en': row.get('name_en'),
                'title': row.get('title'),
                'stock_quantity': row.get('stock_quantity'),
                'is_in_stock': row.get('is_in_stock'),
                'stock_status': row.get('stock_status'),
                'availability': row.get('availability'),
                'status': row.get('status'),
                'volumes_sample': (row.get('volumes') or [])[:2],
            })
    logger.info(
        'Warehouse availability: total=%d, available=%d, missing_f_id=%d, min_stock=%d, stock_fields=%s',
        total, len(out), missing_fid, min_stock, dict(stock_field_counter),
    )
    if total and not out:
        logger.warning('No warehouse items passed availability filter. First unavailable examples: %s', unavailable_examples)
    return out


def normalize_perfumes(rows: Iterable[Dict[str, Any]]) -> Dict[int, Dict[str, Any]]:
    out: Dict[int, Dict[str, Any]] = {}
    for row in rows:
        f_id = extract_fragrantica_id(row.get('id'))
        if f_id is None:
            continue
        row = dict(row)
        row.pop('_id', None)
        row['id'] = int(f_id)
        out[int(f_id)] = row
    return out


def build_profiles(
    perfumes: Dict[int, Dict[str, Any]], warehouse: Dict[int, Dict[str, Any]]
) -> List[Dict[str, Any]]:
    # Include every PerfumeDetails profile so non-warehouse seed perfumes can still influence scoring.
    all_ids = set(perfumes.keys()) | set(warehouse.keys())
    profiles: List[Dict[str, Any]] = []
    for f_id in sorted(all_ids):
        profile = build_perfume_profile(perfumes.get(f_id, {'id': f_id}), warehouse.get(f_id))
        if profile.get('f_id') is None:
            profile['f_id'] = f_id
        profiles.append(profile)
    return profiles


def build_embeddings(
    profiles: List[Dict[str, Any]], artifact_dir: Path, model_name: str, batch_size: int
) -> None:
    ids = [int(p['f_id']) for p in profiles if p.get('f_id') is not None]
    texts = [p.get('profile_text') or f"perfume id {p.get('f_id')}" for p in profiles if p.get('f_id') is not None]
    logger.info('Encoding %d perfume profiles with %s', len(texts), model_name)
    model = SentenceTransformer(model_name)
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=True,
    ).astype('float32')
    np.save(artifact_dir / 'embeddings.npy', embeddings)
    write_json(artifact_dir / 'embedding_ids.json', ids)
    if faiss is not None:
        index = faiss.IndexFlatIP(embeddings.shape[1])
        index.add(embeddings)
        faiss.write_index(index, str(artifact_dir / 'perfume_text.faiss'))
        logger.info('Saved FAISS index with dimension %d', embeddings.shape[1])
    else:
        logger.warning('faiss is not installed; saved embeddings.npy only')


def _iter_interactions(user_doc: Dict[str, Any], weights: Dict[str, float]) -> Iterable[Tuple[int, float]]:
    sig = user_doc.get('signature_fragrance')
    if sig:
        pid = extract_fragrantica_id(sig)
        if pid is not None:
            yield int(pid), weights.get('signature_fragrance', 6.0)
    for field, weight in weights.items():
        if field == 'signature_fragrance':
            continue
        values = user_doc.get(field) or []
        if isinstance(values, dict):
            values = [values]
        for item in values:
            pid = extract_fragrantica_id(item)
            if pid is not None:
                yield int(pid), float(weight)


def build_collaborative_artifacts(
    user_rows: Iterable[Dict[str, Any]],
    profiles: List[Dict[str, Any]],
    warehouse: Dict[int, Dict[str, Any]],
    artifact_dir: Path,
    interaction_weights: Dict[str, float],
    factors: int,
    iterations: int,
    regularization: float,
    skip_als: bool,
    skip_user_graph: bool,
) -> None:
    known_item_ids = sorted({int(p['f_id']) for p in profiles if p.get('f_id') is not None})
    item_id_to_idx = {pid: i for i, pid in enumerate(known_item_ids)}
    user_id_to_idx: Dict[str, int] = {}
    row_idx: List[int] = []
    col_idx: List[int] = []
    data: List[float] = []
    user_items: Dict[str, Dict[int, float]] = {}
    item_to_users: Dict[int, List[str]] = defaultdict(list)

    for user_doc in user_rows:
        uid_value = user_doc.get('id') or user_doc.get('username') or user_doc.get('handle')
        if uid_value is None:
            continue
        uid = str(uid_value)
        interactions: Dict[int, float] = defaultdict(float)
        for pid, weight in _iter_interactions(user_doc, interaction_weights):
            if pid in item_id_to_idx:
                interactions[int(pid)] += float(weight)
        if not interactions:
            continue
        uidx = user_id_to_idx.setdefault(uid, len(user_id_to_idx))
        user_items[uid] = dict(interactions)
        for pid, weight in interactions.items():
            row_idx.append(uidx)
            col_idx.append(item_id_to_idx[pid])
            data.append(float(weight))
            if not skip_user_graph:
                item_to_users[int(pid)].append(uid)

    logger.info('Built %d users x %d items interaction matrix with %d edges', len(user_id_to_idx), len(known_item_ids), len(data))
    if data:
        user_item = sparse.csr_matrix(
            (np.array(data, dtype='float32'), (np.array(row_idx), np.array(col_idx))),
            shape=(len(user_id_to_idx), len(known_item_ids)),
        )
        sparse.save_npz(artifact_dir / 'user_item_matrix.npz', user_item)
        write_json(artifact_dir / 'user_id_to_idx.json', user_id_to_idx)
    else:
        user_item = sparse.csr_matrix((0, len(known_item_ids)), dtype='float32')

    if not skip_als and AlternatingLeastSquares is not None and user_item.shape[0] > 1 and user_item.nnz > 0:
        logger.info('Training implicit ALS: factors=%d iterations=%d regularization=%f', factors, iterations, regularization)
        model = AlternatingLeastSquares(
            factors=factors,
            regularization=regularization,
            iterations=iterations,
            random_state=42,
        )
        model.fit(user_item)
        np.savez_compressed(
            artifact_dir / 'collab_factors.npz',
            user_factors=model.user_factors.astype('float32'),
            item_factors=model.item_factors.astype('float32'),
            idx_to_item_id=np.array(known_item_ids, dtype=np.int64),
        )
    else:
        if skip_als:
            logger.warning('Skipping ALS by request.')
        elif AlternatingLeastSquares is None:
            logger.warning('implicit is not installed; skipping ALS.')
        else:
            logger.warning('Not enough interaction data; skipping ALS.')

    if not skip_user_graph:
        logger.info('Saving user-item graph: %d users, %d item postings', len(user_items), len(item_to_users))
        joblib.dump(
            {
                'user_items': user_items,
                'item_to_users': dict(item_to_users),
                'available_warehouse_ids': sorted(warehouse.keys()),
            },
            artifact_dir / 'user_item_graph.joblib',
            compress=3,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description='Build perfume recommender artifacts from MongoDB collections.')
    parser.add_argument('--artifact-dir', default=None, help='Output artifact directory. Default: ARTIFACT_DIR setting.')
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--als-factors', type=int, default=128)
    parser.add_argument('--als-iterations', type=int, default=30)
    parser.add_argument('--als-regularization', type=float, default=0.01)
    parser.add_argument('--skip-embeddings', action='store_true')
    parser.add_argument('--skip-als', action='store_true')
    parser.add_argument('--skip-user-graph', action='store_true')
    args = parser.parse_args()

    settings = get_settings()
    configure_logging(settings.log_level)
    artifact_dir = Path(args.artifact_dir or settings.artifact_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)

    start = time.time()
    warehouse_rows = fetch_collection(settings.warehouse_collection)
    perfume_rows = fetch_collection(settings.perfume_details_collection)
    user_rows = fetch_collection(settings.user_details_collection)

    warehouse = normalize_warehouse(warehouse_rows, min_stock=settings.min_available_stock)
    perfumes = normalize_perfumes(perfume_rows)
    profiles = build_profiles(perfumes, warehouse)

    write_json(artifact_dir / 'warehouse_catalog.json', list(warehouse.values()))
    write_json(artifact_dir / 'perfume_profiles.json', profiles)

    if not args.skip_embeddings:
        build_embeddings(profiles, artifact_dir, settings.embedding_model_name, args.batch_size)

    build_collaborative_artifacts(
        user_rows=user_rows,
        profiles=profiles,
        warehouse=warehouse,
        artifact_dir=artifact_dir,
        interaction_weights=settings.interaction_weights,
        factors=args.als_factors,
        iterations=args.als_iterations,
        regularization=args.als_regularization,
        skip_als=args.skip_als,
        skip_user_graph=args.skip_user_graph,
    )

    metadata = {
        'artifact_version': str(int(time.time())),
        'built_at_epoch': time.time(),
        'build_seconds': round(time.time() - start, 2),
        'embedding_model_name': settings.embedding_model_name,
        'warehouse_available_count': len(warehouse),
        'perfume_profile_count': len(profiles),
    }
    write_json(artifact_dir / 'metadata.json', metadata)
    logger.info('Build complete: %s', metadata)


if __name__ == '__main__':
    main()
