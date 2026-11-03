# syntax=docker/dockerfile:1
# The public solver: the page and the recorded runs, and the relay that forwards
# live questions to the GPU node while a window is open (linalg_solver/relay.py).
# No torch, no model: the solver itself is only ever built on the cluster.
#
#   docker compose -f webapp/deploy/docker-compose.yml up -d --build   # from the repo root
#
# WITH_RETRIEVAL=1 adds the retrieval extra (sentence-transformers, and torch for
# the CPU), so the server builds the solver itself and readers bring their own
# models (`linalg_solver/own_models.py`, LINALG_SOLVER_OWN_MODELS=1). bge-m3 is
# downloaded at the first start, not baked in: about 2 GB more image otherwise.
#
# The course books are in git, so they are in the image; what is derived from
# them (the exercise texts) is rebuilt here, never copied. The runs are not in
# the image: they are mounted read-only from the host (see docker-compose.yml).

FROM node:24-slim AS page
WORKDIR /page
COPY webapp/frontend/package.json webapp/frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY webapp/frontend/ ./
RUN npm run build

FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
ARG WITH_RETRIEVAL=0
# Before the code, so a change to the code does not download torch again. The CPU
# index: PyPI's wheels bring CUDA libraries that a server without a GPU never loads.
RUN if [ "$WITH_RETRIEVAL" = 1 ]; then \
      pip install torch --index-url https://download.pytorch.org/whl/cpu; \
    fi
WORKDIR /app
COPY . .
RUN extras=symbolic; [ "$WITH_RETRIEVAL" = 1 ] && extras=symbolic,retrieval; \
    pip install ".[$extras]" ./webapp \
 && python scripts/build_gal_evalset.py --data-dir data \
 && rm -rf /root/.cache
COPY --from=page /page/dist webapp/frontend/dist
ENV LINALG_SOLVER_ROOT=/app LINALG_SOLVER_RESULTS=/results
USER 65534
CMD ["uvicorn", "--factory", "linalg_solver.api:serve"]
