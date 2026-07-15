from __future__ import annotations

import json
import logging
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import joblib
import numpy as np
from scipy import sparse

try:
    import faiss  # type: ignore
except Exception:  # pragma: no cover
    faiss = None

from sentence_transformers import SentenceTransformer

from app.config import Settings, get_settings
from app.schemas import Recommendation, RecommendRequest, RecommendResponse
from app.services.availability import availability_score, is_product_available
from app.services.features import build_query_text
from app.services.normalizer import clean_list, clean_token, extract_fragrantica_id, top_n_dict
from app.services.scorer import (
    build_reasons,
    confidence_label,
    popularity_score,
    product_to_output_fields,
    profile_fit_score,
    total_score,
)

logger = logging.getLogger(__name__)


def _read_json(path: Path, default: Any) -> Any:
    if not path.exists():
        logger.warning('Artifact file is missing: %s', path)
        return default
    with path.open('r', encoding='utf-8') as f:
        return json.load(f)


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    denom = np.linalg.norm(matrix, axis=1, keepdims=True)
    denom[denom == 0] = 1.0
    return matrix / denom


class PerfumeRecommender:
    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self.artifact_dir = Path(self.settings.artifact_dir)
        self.loaded = False
        self.artifact_version: Optional[str] = None

        self.embedding_model: Optional[SentenceTransformer] = None
        self.faiss_index: Any = None
        self.embedding_ids: List[int] = []
        self.embedding_id_to_pos: Dict[int, int] = {}
        self.embeddings: Optional[np.ndarray] = None

        self.warehouse: Dict[int, Dict[str, Any]] = {}
        self.profiles: Dict[int, Dict[str, Any]] = {}
        self.available_ids: Set[int] = set()
        self.item_id_to_idx: Dict[int, int] = {}
        self.idx_to_item_id: List[int] = []
        self.item_factors: Optional[np.ndarray] = None
        self.item_factors_norm: Optional[np.ndarray] = None
        self.user_items: Dict[str, Dict[int, float]] = {}
        self.item_to_users: Dict[int, List[str]] = {}

    def load(self) -> None:
        logger.info('Loading recommender artifacts from %s', self.artifact_dir)
        if not self.artifact_dir.exists():
            raise FileNotFoundError(
                f'Artifact directory does not exist: {self.artifact_dir}. '
                'Run: python -m app.offline.build_indexes --artifact-dir ./data/artifacts '
                'or set ARTIFACT_DIR to the directory you used for building.'
            )
        metadata_path = self.artifact_dir / 'metadata.json'
        if not metadata_path.exists():
            raise FileNotFoundError(
                f'metadata.json not found in {self.artifact_dir}. '
                'The API is probably using a different ARTIFACT_DIR from the build command.'
            )
        metadata = _read_json(metadata_path, {})
        self.artifact_version = metadata.get('artifact_version')

        warehouse_rows = _read_json(self.artifact_dir / 'warehouse_catalog.json', [])
        self.warehouse = {int(row['f_id']): row for row in warehouse_rows if row.get('f_id') is not None}
        self.available_ids = {
            f_id for f_id, row in self.warehouse.items()
            if is_product_available(row, min_stock=self.settings.min_available_stock)
        }

        profile_rows = _read_json(self.artifact_dir / 'perfume_profiles.json', [])
        self.profiles = {int(row['f_id']): row for row in profile_rows if row.get('f_id') is not None}

        self.embedding_ids = [int(x) for x in _read_json(self.artifact_dir / 'embedding_ids.json', [])]
        self.embedding_id_to_pos = {pid: i for i, pid in enumerate(self.embedding_ids)}
        embeddings_path = self.artifact_dir / 'embeddings.npy'
        if embeddings_path.exists():
            self.embeddings = np.load(embeddings_path).astype('float32')
        if faiss is not None and (self.artifact_dir / 'perfume_text.faiss').exists():
            self.faiss_index = faiss.read_index(str(self.artifact_dir / 'perfume_text.faiss'))

        factors_path = self.artifact_dir / 'collab_factors.npz'
        if factors_path.exists():
            factors = np.load(factors_path, allow_pickle=True)
            self.item_factors = factors['item_factors'].astype('float32')
            self.item_factors_norm = _l2_normalize(self.item_factors)
            self.idx_to_item_id = [int(x) for x in factors['idx_to_item_id'].tolist()]
            self.item_id_to_idx = {pid: i for i, pid in enumerate(self.idx_to_item_id)}

        graph_path = self.artifact_dir / 'user_item_graph.joblib'
        if graph_path.exists():
            graph = joblib.load(graph_path)
            self.user_items = graph.get('user_items', {})
            self.item_to_users = graph.get('item_to_users', {})

        if not self.warehouse:
            logger.error(
                'warehouse_catalog.json loaded but contains 0 recommendable products. '
                'Check TaghaviPerfumes.f_id and stock fields, then rebuild artifacts.'
            )
        elif not self.available_ids:
            logger.error(
                'Loaded %d warehouse products but 0 are available after stock filtering. '
                'Check stock_quantity, volumes[].is_in_stock, volumes[].is_purchasable, or MIN_AVAILABLE_STOCK.',
                len(self.warehouse),
            )

        self.embedding_model = SentenceTransformer(self.settings.embedding_model_name)
        self.loaded = True
        logger.info(
            'Loaded artifacts: %d warehouse products, %d available, %d profiles, %d embeddings',
            len(self.warehouse), len(self.available_ids), len(self.profiles), len(self.embedding_ids),
        )

    def health(self) -> Dict[str, Any]:
        return {
            'loaded': self.loaded,
            'artifact_version': self.artifact_version,
            'warehouse_count': len(self.warehouse),
            'available_count': len(self.available_ids),
            'profile_count': len(self.profiles),
            'embedding_count': len(self.embedding_ids),
            'has_faiss': self.faiss_index is not None,
            'has_collab_factors': self.item_factors_norm is not None,
            'has_user_graph': bool(self.user_items and self.item_to_users),
        }

    def _ensure_loaded(self) -> None:
        if not self.loaded:
            self.load()

    def _refs_to_ids(self, refs: Sequence[Any]) -> List[Tuple[int, float]]:
        out: List[Tuple[int, float]] = []
        for ref in refs:
            if hasattr(ref, 'fragrantica_id'):
                pid = ref.fragrantica_id or extract_fragrantica_id(ref.url)
                weight = float(getattr(ref, 'weight', 1.0) or 1.0)
                if pid is None and ref.name:
                    pid = self._match_name_to_id(ref.name)
            else:
                pid = extract_fragrantica_id(ref)
                weight = 1.0
            if pid is not None:
                out.append((int(pid), weight))
        return out

    def _match_name_to_id(self, name: str) -> Optional[int]:
        # Lightweight fallback. Exact/fuzzy matching can be moved to Mongo or RapidFuzz for large catalogs.
        token = clean_token(name)
        if not token:
            return None
        best_id, best_score = None, 0.0
        for pid, profile in self.profiles.items():
            candidates = [profile.get('name'), self.warehouse.get(pid, {}).get('name_en'), self.warehouse.get(pid, {}).get('name_fa')]
            for cand in candidates:
                cand_token = clean_token(cand)
                if not cand_token:
                    continue
                if token == cand_token:
                    return pid
                overlap = len(set(token.split()) & set(cand_token.split())) / max(1, len(set(token.split()) | set(cand_token.split())))
                if overlap > best_score:
                    best_id, best_score = pid, overlap
        return best_id if best_score >= 0.75 else None

    def _seed_items(self, request: RecommendRequest) -> Dict[int, float]:
        seeds: Dict[int, float] = defaultdict(float)
        weighted_groups = [
            (request.perfumes_like, 5.0),
            (request.perfumes_want, 4.0),
            (request.perfumes_have, 3.0),
            (request.perfumes_had, 2.0),
            (request.perfumes_tested, 1.0),
        ]
        for refs, base_weight in weighted_groups:
            for pid, w in self._refs_to_ids(refs):
                seeds[pid] += base_weight * w
        if request.user_id is not None and str(request.user_id) in self.user_items:
            for pid, w in self.user_items[str(request.user_id)].items():
                seeds[int(pid)] += float(w)
        return dict(seeds)

    def _excluded_ids(self, request: RecommendRequest, seed_items: Dict[int, float]) -> Set[int]:
        excluded = set()
        if request.exclude_already_known:
            excluded.update(seed_items.keys())
        for pid, _ in self._refs_to_ids(request.perfumes_dislike):
            excluded.add(pid)
        return excluded

    def _content_candidates(self, query_text: str) -> Dict[int, float]:
        if not self.embedding_model or not query_text:
            return {}
        query = self.embedding_model.encode([query_text], normalize_embeddings=True, show_progress_bar=False).astype('float32')
        k = min(max(self.settings.recommender_topk_retrieve, 50), len(self.embedding_ids) or 1)
        scores: Dict[int, float] = {}
        if self.faiss_index is not None:
            distances, indices = self.faiss_index.search(query, k)
            for dot, idx in zip(distances[0], indices[0]):
                if idx < 0 or idx >= len(self.embedding_ids):
                    continue
                pid = self.embedding_ids[int(idx)]
                if pid in self.available_ids:
                    scores[pid] = max(scores.get(pid, 0.0), float(max(0.0, min(1.0, dot))))
        elif self.embeddings is not None:
            sims = np.dot(self.embeddings, query[0])
            top_idx = np.argpartition(-sims, min(k, len(sims) - 1))[:k]
            for idx in top_idx:
                pid = self.embedding_ids[int(idx)]
                if pid in self.available_ids:
                    scores[pid] = max(scores.get(pid, 0.0), float(max(0.0, min(1.0, sims[idx]))))
        return top_n_dict(scores, self.settings.recommender_topk_retrieve)

    def _content_seed_similarity(self, seed_items: Dict[int, float]) -> Dict[int, float]:
        if self.embeddings is None or not seed_items:
            return {}
        vecs: List[np.ndarray] = []
        weights: List[float] = []
        for pid, w in seed_items.items():
            pos = self.embedding_id_to_pos.get(pid)
            if pos is not None:
                vecs.append(self.embeddings[pos])
                weights.append(float(w))
        if not vecs:
            return {}
        centroid = np.average(np.vstack(vecs), axis=0, weights=np.array(weights, dtype='float32'))
        norm = np.linalg.norm(centroid)
        if norm > 0:
            centroid = centroid / norm
        sims = np.dot(self.embeddings, centroid.astype('float32'))
        k = min(self.settings.recommender_topk_retrieve, len(sims))
        top_idx = np.argpartition(-sims, min(k, len(sims) - 1))[:k]
        scores = {}
        for idx in top_idx:
            pid = self.embedding_ids[int(idx)]
            if pid in self.available_ids:
                scores[pid] = float(max(0.0, min(1.0, sims[idx])))
        return top_n_dict(scores, self.settings.recommender_topk_retrieve)

    def _als_candidates(self, seed_items: Dict[int, float]) -> Dict[int, float]:
        if self.item_factors_norm is None or not seed_items:
            return {}
        vecs: List[np.ndarray] = []
        weights: List[float] = []
        for pid, weight in seed_items.items():
            idx = self.item_id_to_idx.get(pid)
            if idx is not None:
                vecs.append(self.item_factors_norm[idx])
                weights.append(float(weight))
        if not vecs:
            return {}
        centroid = np.average(np.vstack(vecs), axis=0, weights=np.array(weights, dtype='float32'))
        norm = np.linalg.norm(centroid)
        if norm > 0:
            centroid = centroid / norm
        sims = np.dot(self.item_factors_norm, centroid.astype('float32'))
        k = min(self.settings.recommender_topk_retrieve, len(sims))
        top_idx = np.argpartition(-sims, min(k, len(sims) - 1))[:k]
        scores: Dict[int, float] = {}
        for idx in top_idx:
            pid = self.idx_to_item_id[int(idx)]
            if pid in self.available_ids:
                scores[pid] = float(max(0.0, min(1.0, (sims[idx] + 1.0) / 2.0)))
        return top_n_dict(scores, self.settings.recommender_topk_retrieve)

    def _similar_user_candidates(self, seed_items: Dict[int, float]) -> Dict[int, float]:
        if not seed_items or not self.item_to_users or not self.user_items:
            return {}
        candidate_counter: Counter[str] = Counter()
        for pid, seed_weight in seed_items.items():
            users = self.item_to_users.get(int(pid), [])
            for user_id in users[: self.settings.max_similar_users]:
                candidate_counter[user_id] += seed_weight
        if not candidate_counter:
            return {}
        seed_norm = sum(w * w for w in seed_items.values()) ** 0.5
        user_scores: List[Tuple[str, float]] = []
        for user_id, overlap_weight in candidate_counter.items():
            items = self.user_items.get(user_id) or {}
            user_norm = sum(float(w) * float(w) for w in items.values()) ** 0.5
            if user_norm <= 0 or seed_norm <= 0:
                continue
            # Cosine over the overlapping items; candidate_counter already holds weighted overlap.
            sim = float(overlap_weight) / (seed_norm * user_norm)
            if sim > 0:
                user_scores.append((user_id, sim))
        user_scores.sort(key=lambda x: x[1], reverse=True)
        candidate_scores: Dict[int, float] = defaultdict(float)
        for user_id, sim in user_scores[: self.settings.top_similar_users]:
            for pid, weight in (self.user_items.get(user_id) or {}).items():
                pid_int = int(pid)
                if pid_int in self.available_ids and pid_int not in seed_items:
                    candidate_scores[pid_int] += sim * float(weight)
        if not candidate_scores:
            return {}
        max_score = max(candidate_scores.values()) or 1.0
        normalized = {pid: min(1.0, score / max_score) for pid, score in candidate_scores.items()}
        return top_n_dict(normalized, self.settings.recommender_topk_retrieve)

    def _direct_similar_candidates(self, seed_items: Dict[int, float]) -> Dict[int, float]:
        scores: Dict[int, float] = {}
        for seed_id, seed_weight in seed_items.items():
            for pid in self.profiles.get(seed_id, {}).get('direct_similar_ids') or []:
                if int(pid) in self.available_ids:
                    scores[int(pid)] = max(scores.get(int(pid), 0.0), min(1.0, 0.72 + 0.03 * seed_weight))
        return scores

    def _fallback_candidates(self, excluded: Set[int]) -> Dict[int, float]:
        scores: Dict[int, float] = {}
        for pid in self.available_ids:
            if pid in excluded:
                continue
            profile = self.profiles.get(pid, {})
            product = self.warehouse.get(pid, {})
            scores[pid] = 0.70 * popularity_score(profile) + 0.30 * availability_score(product)
        if not scores:
            for pid in self.available_ids:
                profile = self.profiles.get(pid, {})
                product = self.warehouse.get(pid, {})
                scores[pid] = 0.70 * popularity_score(profile) + 0.30 * availability_score(product)
        return top_n_dict(scores, max(self.settings.recommender_topk_retrieve, 50))

    def recommend(self, request: RecommendRequest) -> RecommendResponse:
        self._ensure_loaded()
        seed_items = self._seed_items(request)
        excluded = self._excluded_ids(request, seed_items)
        seed_profiles = [self.profiles[pid] for pid in seed_items if pid in self.profiles]
        query_text = build_query_text(request, seed_profiles)

        content_query = self._content_candidates(query_text)
        content_seed = self._content_seed_similarity(seed_items)
        als_scores = self._als_candidates(seed_items)
        user_graph_scores = self._similar_user_candidates(seed_items)
        direct_similar_scores = self._direct_similar_candidates(seed_items)

        source_scores: Dict[int, Dict[str, float]] = defaultdict(dict)
        for name, scores in [
            ('content_query', content_query),
            ('content_seed', content_seed),
            ('als_score', als_scores),
            ('similar_user_score', user_graph_scores),
            ('direct_similar', direct_similar_scores),
        ]:
            for pid, score in scores.items():
                source_scores[pid][name] = score

        candidate_ids = set(source_scores.keys()) & self.available_ids
        candidate_ids = {pid for pid in candidate_ids if pid not in excluded}
        fallback_used = False
        if not candidate_ids:
            fallback_used = True
            fallback = self._fallback_candidates(excluded)
            for pid, score in fallback.items():
                source_scores[pid]['fallback_quality'] = score
            candidate_ids = set(fallback.keys())

        weights = {
            'content': self.settings.weight_content,
            'collaborative': self.settings.weight_collaborative,
            'profile': self.settings.weight_profile,
            'popularity': self.settings.weight_popularity,
            'availability': self.settings.weight_availability,
        }

        results: List[Tuple[float, Recommendation]] = []
        has_collab_signal = bool(seed_items or request.user_id is not None)
        for pid in candidate_ids:
            product = self.warehouse.get(pid)
            if not product or not is_product_available(product, self.settings.min_available_stock):
                continue
            profile = self.profiles.get(pid, {'f_id': pid, 'profile_text': ''})
            src = source_scores.get(pid, {})
            content = max(float(src.get('content_query', 0.0)), float(src.get('content_seed', 0.0)), float(src.get('fallback_quality', 0.0)))
            collaborative = max(
                float(src.get('als_score', 0.0)),
                float(src.get('similar_user_score', 0.0)),
                float(src.get('direct_similar', 0.0)),
            )
            profile_score, profile_evidence = profile_fit_score(request, profile, product)
            pop = popularity_score(profile)
            avail = availability_score(product)
            score = total_score(
                content=content,
                collaborative=collaborative,
                profile=profile_score,
                popularity=pop,
                availability=avail,
                weights=weights,
                has_collab_signal=has_collab_signal,
            )
            signal_count = sum(x > 0.05 for x in [content, collaborative, profile_score, pop, avail])
            debug = {
                **src,
                'profile_evidence': profile_evidence,
                'query_text_preview': query_text[:1000],
            }
            rec = Recommendation(
                rank=0,
                **product_to_output_fields(product, profile),
                score=round(score, 6),
                content_score=round(content, 6),
                collaborative_score=round(collaborative, 6),
                profile_score=round(profile_score, 6),
                popularity_score=round(pop, 6),
                availability_score=round(avail, 6),
                confidence=confidence_label(score, signal_count),
                reasons=build_reasons(profile, profile_evidence, src),
                debug=debug if request.debug else None,
            )
            results.append((score, rec))

        results.sort(key=lambda x: x[0], reverse=True)
        recommendations = [rec for _, rec in results[: request.limit]]
        for rank, rec in enumerate(recommendations, start=1):
            rec.rank = rank

        # Hard guarantee: return at least one available perfume if the warehouse has stock.
        if not recommendations and self.available_ids:
            fallback_used = True
            fallback = self._fallback_candidates(set())
            for pid in fallback:
                product = self.warehouse.get(pid)
                if product and is_product_available(product, self.settings.min_available_stock):
                    profile = self.profiles.get(pid, {'f_id': pid, 'profile_text': ''})
                    profile_score, profile_evidence = profile_fit_score(request, profile, product)
                    pop = popularity_score(profile)
                    avail = availability_score(product)
                    content = fallback[pid]
                    score = total_score(
                        content=content,
                        collaborative=0.0,
                        profile=profile_score,
                        popularity=pop,
                        availability=avail,
                        weights=weights,
                        has_collab_signal=False,
                    )
                    recommendations = [Recommendation(
                        rank=1,
                        **product_to_output_fields(product, profile),
                        score=round(score, 6),
                        content_score=round(content, 6),
                        collaborative_score=0.0,
                        profile_score=round(profile_score, 6),
                        popularity_score=round(pop, 6),
                        availability_score=round(avail, 6),
                        confidence='low',
                        reasons=build_reasons(profile, profile_evidence, {'fallback_quality': content}),
                        debug={'fallback': True} if request.debug else None,
                    )]
                    break

        return RecommendResponse(
            recommendations=recommendations,
            request_summary={
                'seed_perfume_ids': sorted(seed_items.keys()),
                'excluded_ids': sorted(excluded),
                'available_warehouse_count': len(self.available_ids),
                'query_text': query_text if request.debug else None,
            },
            fallback_used=fallback_used,
            artifact_version=self.artifact_version,
        )


_recommender: Optional[PerfumeRecommender] = None


def get_recommender() -> PerfumeRecommender:
    global _recommender
    if _recommender is None:
        _recommender = PerfumeRecommender()
    return _recommender
