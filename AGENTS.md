# AGENTS.md

Guidance for agents working in this repository.

## Project structure

```text
LinAlg/
├── .github/
│   └── workflows/
│       ├── CodeQL.yml
│       └── test.yml
├── examples/
│   └── LinAlg.Examples/
│       ├── LinAlg.Examples.csproj
│       └── Program.cs
├── src/
│   ├── LinAlg/
│   │   ├── IMatrix.cs
│   │   ├── LinAlg.csproj
│   │   ├── RowMajorMatrix.cs          # Very long; read only when necessary.
│   │   ├── MatrixDeterminant.cs
│   │   ├── RowMajorSquareMatrix.cs
│   │   ├── MatrixMultiplier.cs        # Very long; read only when necessary.
│   │   └── MatrixScalarMultiplier.cs  # Very long; read only when necessary.
│   └── LinAlg.Tests/
│       ├── LinAlg.Tests.csproj
│       ├── MatrixMultiplyTests.cs
│       ├── MatrixScalarMultiplyTests.cs
│       ├── MatrixTests.cs
│       ├── MatrixUtilityTests.cs
│       └── RowMajorSquareMatrixTests.cs
├── .gitignore
├── AGENTS.md
├── CLAUDE.md
├── LICENSE
├── LinAlg.slnx
├── README.md
└── TODO.md
```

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

- `.github/workflows/test.yml` — restores, builds, and runs `dotnet test` on push to `main` and on PRs touching `src/`, `examples/`, or `LinAlg.slnx`.
- `.github/workflows/CodeQL.yml` — CodeQL analysis on push to `main` and PRs touching `src/`, `examples/`, or `LinAlg.slnx`.
