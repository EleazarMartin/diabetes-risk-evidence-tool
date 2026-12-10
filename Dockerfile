FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

WORKDIR /app
COPY pyproject.toml uv.lock README.md LICENSE ./
COPY src ./src
COPY configs ./configs
COPY data/fixtures ./data/fixtures
RUN uv sync --locked --no-dev
# Materialize the project configuration, then write the documented promoted
# artifacts through the experiment path. The image build carries only the
# committed CI-safe fixture, so the baked screen is a structural stand-in;
# production deployments mount full-extract bundles over /app/artifacts
# (see docs/OPERATIONS.md).
RUN cp configs/student.toml.example configs/student.toml \
    && uv run dsm-project --config configs/student.toml promote

EXPOSE 8000
CMD ["uv", "run", "dsm-project", "serve", "--artifact", "artifacts/screening-classifier", "--host", "0.0.0.0", "--port", "8000"]
