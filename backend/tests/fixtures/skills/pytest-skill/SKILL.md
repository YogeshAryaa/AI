---
name: pytest-skill
description: Generate pytest tests with fixtures, parametrization, mocks and coverage for Python code.
---
# pytest

## Fixtures
Use fixtures for setup and teardown. Scope expensive fixtures to the module or session.

## Parametrization
Use pytest.mark.parametrize to cover edge cases in one test function.

## Mocking
Patch at the point of use with monkeypatch or unittest.mock. Do not mock the code under test.

## Async
Use pytest-asyncio or anyio for coroutine tests.

## Coverage
Run with --cov and fail the build under an agreed threshold.
