# The forecast command in a small Linux image: Python, the locked packages
# (CPU-only PyTorch, no NHITS extra) and our code. Data and models are not
# inside; they're mounted when the container runs:
#
#   docker build -t trento-forecast .
#   docker run --rm -v ./data:/app/data -v ./models:/app/models trento-forecast
#   docker run --rm -v ./data:/app/data -v ./models:/app/models trento-forecast --model models/mlp.pt --origin 2026-10-30
#
# Layout follows uv's Docker guide (docs.astral.sh/uv/guides/integration/docker).

# Debian "trixie", slim variant: the official Python image without compilers
# and docs. Pinned to the same Python as the laptop (3.12.13) so a rebuild
# next month gives the same Python.
FROM python:3.12.13-slim-trixie

# uv, pinned to the version that wrote uv.lock, copied in as a single file
# from its official image.
COPY --from=ghcr.io/astral-sh/uv:0.12.0 /uv /bin/uv

# Compile .py files to bytecode at install time, so the container doesn't
# redo it on every start. Use the image's Python, never download another.
# Copy files out of uv's cache instead of linking them: the cache lives on a
# separate mount during the build, so links would fail.
ENV UV_COMPILE_BYTECODE=1 \
    UV_PYTHON_DOWNLOADS=0 \
    UV_LINK_MODE=copy

WORKDIR /app

# Layer 1, the packages: about everything in the image by size, and it only
# changes when uv.lock does. The lock files are mounted just for this step
# rather than copied, so editing code later doesn't invalidate this layer.
# --locked: stop if uv.lock is out of date with pyproject.toml, rather than
# quietly resolving new versions. --no-dev: no pytest. The cache mount keeps
# downloads between builds without storing them in the image.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --locked --no-dev --no-install-project

# Layer 2, our code: small, and changes often, so it comes last.
COPY pyproject.toml uv.lock ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev

# Run as an ordinary user, not root: the forecast needs no special rights,
# so a bug in it shouldn't get any. A fixed user ID keeps file ownership on
# mounted folders predictable.
RUN useradd --uid 1000 --no-create-home --shell /usr/sbin/nologin forecaster
USER forecaster

# Put the environment uv built first on the PATH, so "python" is its Python.
ENV PATH="/app/.venv/bin:$PATH"

# ENTRYPOINT is the command; CMD is its default arguments, replaced by
# whatever comes after the image name in "docker run". Exec form (a JSON
# list) so Python runs directly, without a shell wrapped around it.
# Linear C is the default because it's the bar every model has to beat; the
# final pick replaces it.
ENTRYPOINT ["python", "-m", "trento_forecast.forecast"]
CMD ["--model", "models/linear_c.pt"]
