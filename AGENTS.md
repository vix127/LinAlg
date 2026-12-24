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
- If an AI model was involved in making a change, it should attribute itself in the commit message (e.g. `Co-Authored-By: Claude Code <noreply@anthropic.com>`).

## Development

- Target framework: `net11.0` (dotnet SDK 11.x). Solution: `LinAlg.slnx`.
- Restore: `dotnet restore`
- Build: `dotnet build --no-restore` (from repo root, or inside `src/LinAlg` / `src/LinAlg.Tests`)
- Test: `dotnet test --no-build --verbosity normal` from `src/LinAlg.Tests` (xUnit)
- Format/lint: none configured; follow the existing code style in `src/LinAlg/` (file-scoped namespaces, `var` where obvious, XML doc comments on public API)

## CI

- `.github/workflows/build.yml` — builds on push to `main` and on PRs touching `src/` or `examples/`.
- `.github/workflows/test.yml` — builds and runs `dotnet test` on the same events.
- `.github/workflows/CodeQL.yml` — CodeQL analysis on push to `main` and PRs.
