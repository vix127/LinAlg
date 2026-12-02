# AGENTS.md

Guidance for agents working in this repository.

## Project structure

- `src/LinAlg/` — the library source code (e.g. `Matrix.cs`).
- `src/LinAlg.Tests/` — the xUnit test project and test source code.
- `LinAlg.slnx` — the solution file, which references both projects.
- `.github/workflows/` — CI workflows for building, testing, and CodeQL analysis.

## Branching and commits

- Never commit or push directly to the remote `main` branch.
- Always work on a separate branch and open a pull request.
- Name branches by the kind of change, for example:
  - `feature/<name>` for new features
  - `docs/<name>` for documentation
  - `fix/<name>` for bug fixes
  - `test/<name>` for test-only changes
  - `refactor/<name>` for refactors
