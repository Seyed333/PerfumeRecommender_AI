#!/usr/bin/env bash
set -euo pipefail

DB_NAME="${MONGO_DB:-fragrantica}"
URI="${MONGO_URI:-mongodb://localhost:27017}"
DATA_DIR="${1:-./raw_data}"

mongoimport --uri "$URI" --db "$DB_NAME" --collection UserProfiles --file "$DATA_DIR/UserProfiles.json" --jsonArray --drop
mongoimport --uri "$URI" --db "$DB_NAME" --collection UserDetails --file "$DATA_DIR/UserDetails.json" --jsonArray --drop
mongoimport --uri "$URI" --db "$DB_NAME" --collection PerfumeDetails --file "$DATA_DIR/PerfumeDetails.json" --jsonArray --drop
mongoimport --uri "$URI" --db "$DB_NAME" --collection TaghaviPerfumes --file "$DATA_DIR/TaghaviPerfumes.json" --jsonArray --drop
