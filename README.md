# CS336 Spring 2026 Assignment 3: Scaling

This public repository starts from Stanford's MIT-licensed Assignment 3 starter
and adds an independent scaling-law implementation, tests, generated figures,
and a detailed Chinese guide. It is a learning record, not an official course
submission. The author is not a Stanford student and did not use the hosted
training API or Gradescope.

The official handout is available as
[PDF](./cs336_assignment3_scaling.pdf).

## Implementation guide and code

- [Detailed Chinese guide](./docs/assignment3_scaling_detailed_guide_zh.md)
- [Scaling-law analysis package](./cs336_scaling/analysis)
- [IsoFLOPs CLI](./scripts/chinchilla_isoflops.py)
- [Offline/API final-config estimator](./scripts/estimate_final_config.py)
- [Focused analysis tests](./tests/test_analysis.py)
- [Generated figures and JSON results](./docs/figures)

The course handout restricts AI use for official student submissions. This
repository was produced as an independent public study project and should not
be presented as submitted coursework.

If you see any issues with the assignment handout or code, please feel free to
raise a GitHub issue or open a pull request with a fix.

## For students

Install uv

```sh
uv sync
```

Set `A3_API_KEY` to your 8-digit student ID:

```sh
export A3_API_KEY=06123456
```

The hosted training API is available at:

```text
http://hyperturing.stanford.edu:8000
```

Click here for the [docs](http://hyperturing.stanford.edu:8000/docs) and [dashboard](http://hyperturing.stanford.edu:8000/dashboard).

See [`./examples/client_example.ipynb`](./examples/client_example.ipynb) for an
example of submitting and inspecting training runs.

## For non-students

Install dependencies:

```sh
uv sync --extra server
```

To download tokenized data:

```sh
uv run modal run scripts/1_download_tokenized_data.py
```

To run training directly:

```sh
uv run cs336_scaling/training/run.py
```

To run the API and dispatcher, set:

```sh
DATABASE_URL_PROD="postgresql://..."
DATABASE_URL_DEV="postgresql://..."
INTERNAL_API_KEY="SOMEKEY"
```

Then run:

```sh
DB_ENV=prod uv run fastapi run &
DB_ENV=prod uv run dispatcher &
```

## Reproducible local service setup

The API and scheduler now fail fast with a clear message when a required database URL or internal API key is missing. For local development:

```sh
cp .env.example .env
docker compose up -d postgres
uv sync --extra server
uv run pytest -q
```

Tests can use a TCP PostgreSQL administrator URL through `CS336_TEST_ADMIN_DATABASE_URL`, which makes the suite portable across macOS, Docker, and GitHub Actions. The offline scaling-law tests do not require PostgreSQL:

```sh
uv run --extra server pytest -q tests/test_analysis.py tests/test_config.py
```

The repository does not submit to the hosted Stanford endpoint unless a user explicitly invokes the relevant client operation with valid credentials.
