# Contributing to WhatChanged

Thank you for your interest in contributing! Here's how to get started.

## Development Setup

```bash
git clone https://github.com/YOUR_USERNAME/whatchanged.git
cd whatchanged
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

## Running Tests

```bash
pytest tests/ -v
```

## Code Style

- We use [Ruff](https://docs.astral.sh/ruff/) for linting and formatting
- Run `ruff check .` and `ruff format .` before submitting
- Type hints are required for all public functions

## Pull Request Process

1. Fork the repo and create a feature branch from `main`
2. Write tests for any new functionality
3. Ensure all tests pass: `pytest tests/ -v`
4. Run linting: `ruff check . && ruff format --check .`
5. Update documentation if needed
6. Submit a PR with a clear description of the change

## Commit Messages

Use [Conventional Commits](https://www.conventionalcommits.org/):
- `feat: add FCI algorithm support`
- `fix: correct graph diff edge reversal detection`
- `docs: update README with new CLI options`
- `test: add integration test for attribution engine`

## Reporting Bugs

Use the GitHub issue template. Include:
- Steps to reproduce
- Expected vs actual behaviour
- Python version and OS
- Sample data if applicable

## Feature Requests

Open an issue with the feature request template. Describe:
- The problem you're trying to solve
- Your proposed solution
- Why it benefits the project
