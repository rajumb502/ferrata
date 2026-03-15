# Contributing to Ferrata

Thank you for your interest in contributing. Ferrata is a governance framework for LLM tool calls — contributions that improve correctness, reliability, and clarity are most welcome.

---

## Getting started

```bash
git clone https://github.com/your-org/ferrata
cd ferrata

python3 -m venv .venv
source .venv/bin/activate

# No dependencies required for core development
python3 tests/test_gateway.py   # verify everything passes
```

All 8 test suites should pass before you start and after your changes:

```bash
for f in tests/test_*.py; do python3 $f; done
```

---

## What we welcome

**Bug fixes** — if something behaves differently from the spec, that's a bug. Include a failing test that demonstrates it.

**New reference implementations** — implementations of the existing interfaces (`AuditWAL`, `TenantToolRepository`, `EmbeddingBackend`, etc.) for backends not yet covered. SQLite, DynamoDB, Postgres, Redis, pgvector — all useful.

**New built-in TypeValidators** — validators for common field types (IBAN, phone numbers, postcodes, ISO currency codes, etc.) that belong in `schema_validator.py` alongside the existing ones.

**Documentation improvements** — corrections, clarifications, and better examples in the three spec documents or the examples README.

**Example improvements** — additions to the FinCorp demo that exercise features not currently shown.

---

## What to discuss first

Before writing a large pull request, open an issue to discuss:

- New plugins or changes to the pipeline order
- Changes to the public gateway API (`get_tools`, `execute`, constructor parameters)
- Changes to core data models (`CallContext`, `CallResult`, `FunctionResult`, etc.)
- New gateway-level features

These affect the spec documents and the overall design — it's worth aligning before writing code.

---

## Code guidelines

**Tests are required.** Every change to plugin logic needs a corresponding test. The test style matches the existing suites — plain Python, no framework, `PASS` / `FAIL` output. Add your tests to the relevant `tests/test_*.py` file or create a new one following the same pattern.

**No new required dependencies.** Ferrata's core has zero external dependencies. Reference implementations for external backends (Redis, DynamoDB, etc.) may introduce optional dependencies, but they must be optional — the core must remain importable and runnable without them.

**Follow the spec.** The three documents in `docs/` are the source of truth for behaviour. If your change diverges from the spec, either the spec needs updating (discuss first) or the change needs adjusting.

**Plain Python style.** No type annotation frameworks beyond the standard library. No dataclass libraries beyond `dataclasses`. Async where the spec requires it, sync where it doesn't.

---

## Submitting a pull request

1. Fork the repo and create a branch from `main`
2. Make your changes with tests
3. Run the full test suite — all tests must pass
4. Write a clear PR description explaining what changed and why
5. Reference any related issues

---

## Questions

Open a GitHub issue with the `question` label. We'll do our best to respond promptly.
