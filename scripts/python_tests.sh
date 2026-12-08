#!/usr/bin/env bash

#
# Licensed to the Apache Software Foundation (ASF) under one or more
# contributor license agreements.  See the NOTICE file distributed with
# this work for additional information regarding copyright ownership.
# The ASF licenses this file to You under the Apache License, Version 2.0
# (the "License"); you may not use this file except in compliance with
# the License.  You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
set -e

# Temporary fix, probably related with https://bugs.launchpad.net/ubuntu/+source/opencv/+bug/1890170
# MySQL was failing with:
# from . import _mysql
# ImportError: /lib/x86_64-linux-gnu/libstdc++.so.6: cannot allocate memory in static TLS block
export LD_PRELOAD=/lib/x86_64-linux-gnu/libstdc++.so.6
export SUPERSET_CONFIG=${SUPERSET_CONFIG:-tests.integration_tests.superset_test_config}
export SUPERSET_TESTENV=true
echo "Superset config module: $SUPERSET_CONFIG"

superset db upgrade
superset init
superset load-test-users

echo "Running tests"

# Opt-in parallel run: PYTEST_XDIST_WORKERS=4 runs 4 pytest-xdist workers,
# each with its own SQLite metadata/examples DB, cache key prefix and Celery
# queue (see tests/integration_tests/superset_test_config.py).
XDIST_ARGS=()
XDIST_WORKERS="$(printf '%s' "${PYTEST_XDIST_WORKERS:-}" | tr -d '\r\n' | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')"
if [ -n "$XDIST_WORKERS" ] && [ "$XDIST_WORKERS" != "0" ]; then
  case "$XDIST_WORKERS" in
    auto|logical) ;;
    *[!0-9]*|0*)
      echo "ERROR: PYTEST_XDIST_WORKERS must be a positive integer, 'auto', 'logical', or '0' (got: $XDIST_WORKERS)" >&2
      exit 1
      ;;
  esac
  DB_URI="$(printf '%s' "${SUPERSET__SQLALCHEMY_DATABASE_URI:-}" | tr -d '\r\n' | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')"
  DB_URI_LOWER="$(printf '%s' "$DB_URI" | tr '[:upper:]' '[:lower:]')"
  case "$DB_URI_LOWER" in
    ""|sqlite:///*|sqlite+pysqlite:///*)
      if [ -n "$DB_URI_LOWER" ]; then
        DB_PATH="${DB_URI_LOWER#*:///}"
        DB_PATH_NO_QUERY="${DB_PATH%%\?*}"
        DB_QUERY=""
        case "$DB_PATH" in
          *\?*) DB_QUERY="${DB_PATH#*\?}" ;;
        esac
        if [ -z "$DB_PATH_NO_QUERY" ] || [ "$DB_PATH_NO_QUERY" = ":memory:" ] || [ "$DB_PATH_NO_QUERY" = "file::memory:" ]; then
          echo "ERROR: PYTEST_XDIST_WORKERS requires a file-based SQLite metadata DB (got in-memory URI)" >&2
          exit 1
        fi
        case "&$DB_QUERY&" in
          *"&mode=memory&"*)
            echo "ERROR: PYTEST_XDIST_WORKERS requires a file-based SQLite metadata DB (got in-memory URI)" >&2
            exit 1
            ;;
        esac
      fi
      XDIST_ARGS=(-n "$XDIST_WORKERS" --dist "${PYTEST_XDIST_DIST:-loadfile}")
      ;;
    *)
      echo "ERROR: PYTEST_XDIST_WORKERS is only supported for file-based SQLite metadata DBs (got: ${DB_URI%%://*})" >&2
      exit 1
      ;;
  esac
fi

pytest --durations-min=2 --cov-report= --cov=superset "${XDIST_ARGS[@]}" ./tests/integration_tests "$@"
