# Format, lint project
validate: format lint test

# Format project code
format:
    just --fmt
    uv run ruff format

# Check project code for type and linting errors, auto-fix if possible
lint:
    uv run ruff check --fix
    uv run ty check

# Run tests/
test:
    uv run pytest -v --color=yes

# Project mortality for an S51 forecast
[group("project")]
project_forecast:
    uv run scripts/00-download_forecast.py
    uv run scripts/01-parse_forecast.py
    uv run scripts/02-bias_adjust_forecast.py
    uv run scripts/05-project_effects.py

# Project mortality for ERA5 running total
[group("project")]
project_rt:
    uv run scripts/00-download_era5_running.py
    docker run -it --rm -v ".:/home/jovyan/poreallas" \
      -v "$HOME/.config/gcloud/application_default_credentials.json:/tmp/adc.json:ro" \
      -e "GOOGLE_APPLICATION_CREDENTIALS=/tmp/adc.json" \
      pangeo/pangeo-notebook:2026.06.04 bash -c "cd /home/jovyan/poreallas && python scripts/01-parse_era5_running_total.py"
    uv run scripts/02-bias_adjust_era5_running.py
    uv run scripts/05-project_effects_era5_running.py
