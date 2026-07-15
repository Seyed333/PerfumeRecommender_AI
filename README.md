# Precise Perfume Recommender

Hybrid perfume recommendation API for Fragrantica + warehouse data.

The system recommends **only in-stock warehouse perfumes** from `TaghaviPerfumes`, while using:

1. **Content similarity** from perfume notes, accords, descriptions, sex, seasons, performance, opinions, designer, and warehouse metadata.
2. **Collaborative/network similarity** from Fragrantica user collections: signature, favorites, want, have, had, and tested perfumes.
3. **Direct similar links** from `PerfumeDetails.similars`.
4. **Profile fit** from endpoint inputs such as gender, season, situation, notes, desired scent, designers, and price range.
5. **Popularity/quality** from votes, love/like counts, performance, and availability.

The API always tries to return at least one available product. If no strong match exists, it returns the best available fallback and marks `fallback_used=true`.

---

## Data assumptions

MongoDB database has these collections:

- `UserProfiles`
- `UserDetails`
- `PerfumeDetails`
- `TaghaviPerfumes`

Important join key:

- `TaghaviPerfumes.f_id` = `PerfumeDetails.id` = Fragrantica perfume id.

A product is recommendable only if:

- `stock_quantity >= MIN_AVAILABLE_STOCK`, or
- at least one `volumes[]` entry has `is_in_stock=true` and `is_purchasable=true`.

---

## Project structure

```text
perfume_recommender/
  app/
    main.py                    # FastAPI API
    config.py                  # environment settings
    schemas.py                 # request/response schemas
    services/
      recommender.py           # online hybrid recommender
      scorer.py                # profile/popularity/total scoring
      features.py              # perfume feature engineering
      availability.py          # stock filtering
      normalizer.py            # id/count/text normalization
      mongodb.py               # Mongo client
    offline/
      build_indexes.py         # Mongo -> artifacts builder
      evaluate.py              # simple offline eval
  scripts/
    build_indexes.sh
    run_api.sh
    import_json_collections.sh
  data/artifacts/              # generated model/index files
  Dockerfile
  docker-compose.yml
  docker-compose.gpu.yml
  requirements.txt
  .env.example
```

---

## Setup

### 1. Configure environment

```bash
cp .env.example .env
```

Edit `.env`:

```env
MONGO_URI=mongodb://localhost:27017
MONGO_DB=fragrantica
ARTIFACT_DIR=./data/artifacts
EMBEDDING_MODEL_NAME=sentence-transformers/paraphrase-multilingual-mpnet-base-v2
USE_RERANKER=false
MIN_AVAILABLE_STOCK=1
```

For local Windows/Linux runs, keep `ARTIFACT_DIR=./data/artifacts`. Docker Compose overrides it to `/app/data/artifacts` inside the container.

For Persian + English inputs, a multilingual embedding model is recommended. The default model is multilingual and works with both English/Persian text, but you can change it to a stronger model if your server has enough memory.

---

## Run with Docker

### 1. Build image

```bash
docker compose build
```

### 2. If MongoDB is external

Set `MONGO_URI` in `.env`, then either remove the `mongo` service from `docker-compose.yml` or leave it unused.

### 3. Build recommender artifacts

This step reads MongoDB and creates:

- perfume text embeddings
- FAISS vector index
- warehouse catalog
- perfume profiles
- collaborative ALS factors
- user-item graph

```bash
docker compose run --rm api python -m app.offline.build_indexes
```

If your user graph is very large and memory is limited:

```bash
docker compose run --rm api python -m app.offline.build_indexes --skip-user-graph
```

If ALS training is too slow for the first run:

```bash
docker compose run --rm api python -m app.offline.build_indexes --skip-als
```

### 4. Start API

```bash
docker compose up -d api
```

Open:

```text
http://localhost:8000/docs
```

---

## Run locally without Docker

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
python -m app.offline.build_indexes --artifact-dir ./data/artifacts
# Make sure .env also contains: ARTIFACT_DIR=./data/artifacts
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

---

## Import JSON files into MongoDB

If you have raw JSON files locally:

```text
raw_data/
  UserProfiles.json
  UserDetails.json
  PerfumeDetails.json
  TaghaviPerfumes.json
```

Run:

```bash
MONGO_URI=mongodb://localhost:27017 MONGO_DB=fragrantica ./scripts/import_json_collections.sh ./raw_data
```


### Common issue: API loads 0 products/artifacts locally

If you build with:

```bash
python -m app.offline.build_indexes --artifact-dir ./data/artifacts
```

then your local `.env` must also contain:

```env
ARTIFACT_DIR=./data/artifacts
```

If `.env` still says `/app/data/artifacts`, that path is only correct inside Docker. On Windows local runs, the API will look in the wrong folder and load 0 products.

After building, check:

```bash
python - <<'PY'
import json
from pathlib import Path
p = Path('./data/artifacts/metadata.json')
print(json.loads(p.read_text(encoding='utf-8')))
PY
```

`warehouse_available_count` must be greater than 0. If it is 0, inspect the build log line `Warehouse availability:` and verify your `TaghaviPerfumes` stock fields.

---

## Endpoint

### `POST /recommend`

Minimal example:

```json
{
  "gender": "male",
  "interested_notes": ["bergamot", "cedar", "amber"],
  "desired_scent": ["fresh", "woody", "citrus"],
  "usage_situation": "office",
  "usage_season": ["summer", "spring"],
  "perfumes_like": [
    {"fragrantica_id": 925, "weight": 1.0}
  ],
  "limit": 10
}
```

Full example:

```json
{
  "user_id": 49324,
  "gender": "male",
  "age_interval": [30, 45],
  "interested_notes": ["orange blossom", "lemon", "bergamot", "cedar"],
  "disliked_notes": ["oud", "animalic"],
  "desired_scent": ["aquatic", "citrus", "fresh woody"],
  "main_accords": ["fresh spicy", "aromatic"],
  "preferred_designers": ["Nikos", "Dior"],
  "avoid_designers": [],
  "usage_situation": "day",
  "usage_season": ["summer", "spring"],
  "price_min": 500000,
  "price_max": 12000000,
  "perfumes_like": [
    {"fragrantica_id": 925, "weight": 1.0},
    {"url": "https://www.fragrantica.com/perfume/Dior/Sauvage-31861.html", "weight": 0.8}
  ],
  "perfumes_have": [],
  "perfumes_want": [],
  "perfumes_had": [],
  "perfumes_tested": [],
  "perfumes_dislike": [],
  "exclude_already_known": true,
  "limit": 10,
  "debug": false
}
```

Response shape:

```json
{
  "recommendations": [
    {
      "rank": 1,
      "f_id": 4917,
      "product_id": 31661,
      "name_en": "Ariana Grande - Ari",
      "name_fa": "آریانا گراند اری",
      "fragrantica_name": "Ari Ariana Grande",
      "brand": "آریانا گراند",
      "designer": "ariana grande",
      "sex": "female",
      "url": "https://alitaghaviperfume.ir/product/...",
      "image": "https://alitaghaviperfume.ir/wp-content/uploads/...jpg",
      "price_min": 620000,
      "price_max": 10400000,
      "stock_quantity": 10,
      "volumes": [
        {"volume": "sample-5mil", "price": 620000, "is_in_stock": true, "is_purchasable": true}
      ],
      "score": 0.812345,
      "content_score": 0.88,
      "collaborative_score": 0.74,
      "profile_score": 0.66,
      "popularity_score": 0.71,
      "availability_score": 1.0,
      "confidence": "high",
      "reasons": [
        "Liked or wanted by users with overlapping perfume taste.",
        "Matches notes: bergamot, cedar.",
        "Good seasonal fit for: summer."
      ],
      "debug": null
    }
  ],
  "request_summary": {
    "seed_perfume_ids": [925, 31861],
    "excluded_ids": [925, 31861],
    "available_warehouse_count": 1234,
    "query_text": null
  },
  "fallback_used": false,
  "artifact_version": "1760000000"
}
```

---

## How scoring works

Final score is a weighted hybrid score:

```text
score =
  0.40 * content_score +
  0.35 * collaborative_score +
  0.15 * profile_score +
  0.07 * popularity_score +
  0.03 * availability_score
```

If no collaborative seed exists, the collaborative weight is redistributed to content/profile matching.

### Main signals

- `content_score`: semantic similarity between the request + liked perfumes and perfume profile text.
- `collaborative_score`: max of ALS item-factor similarity, similar-user graph score, and direct Fragrantica similar links.
- `profile_score`: gender, notes, accords, season, situation, designer, price, dislike penalties.
- `popularity_score`: vote value, vote count, love/like ratio.
- `availability_score`: stock/volume availability.

### Precision safeguards

- Unavailable products are removed before scoring and again before returning.
- Explicitly disliked perfumes/notes/designers are penalized.
- Already-known perfumes are excluded by default.
- Direct similar perfumes and similar-user candidates are used, but still filtered by stock.
- If no relevant match exists, fallback is clearly marked.

---

## Evaluation

Create held-out cases like:

```json
[
  {
    "input_like_ids": [925, 31861],
    "target_ids": [51742],
    "gender": "male",
    "usage_season": ["summer"],
    "desired_scent": ["fresh", "woody"]
  }
]
```

Run:

```bash
python -m app.offline.evaluate --cases eval_cases.json --k 10
```

Output:

```json
{
  "cases": 100,
  "hit@10": 0.42,
  "mrr@10": 0.19
}
```

Recommended validation strategy:

1. For each active Fragrantica user, hide one favorite/wanted perfume.
2. Use the rest of their favorites/wants/haves as input.
3. Measure `hit@K`, `mrr@K`, and stock-filtered coverage.
4. Tune weights in `.env` based on validation, not intuition.

---

## Production notes

- Rebuild artifacts whenever warehouse stock or Fragrantica data changes materially.
- If only stock changes, a faster future improvement is to rebuild only `warehouse_catalog.json` and reload the API.
- For very large data, put artifact building on a separate worker/server and mount `data/artifacts` into the API container.
- Keep `debug=false` in production responses unless you need scoring explanations for internal QA.
- The current API is stateless. User sessions can be stored separately and converted to `RecommendRequest` objects.









{
  "gender": 'female', 'male', 'unisex', 'more_female', 'more_male' or 'any'
  "interested_notes": Optional ["bergamot", "cedar", "amber"] ,
  "desired_scent": Optional ["fresh", "woody", "citrus"],
  "usage_situation": 'day', 'night', 'office', 'date', 'party', 'formal', 'casual', 'gym', 'outdoor', 'gift' or 'any'
  "usage_season": ['spring', 'summer', 'fall', 'autumn', 'winter' or 'any'],
  "perfumes_like": optional[
    {"fragrantica_id": 925, "weight": 1.0}
  ],
  "limit": 10
}


