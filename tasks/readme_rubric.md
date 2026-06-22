# README Auto-Improve Rubric

Use these six criteria to score the `README.md` for the `sota-verify` project.
Score each criterion from 1 to 10. Return results as JSON with a short
justification per criterion.

## Clarity (weight: 1.2)
Every explanation is understandable on the first read. Thresholds, inputs, and
outputs are unambiguous. A new reader can explain what the suite does after one
pass.

- 1: Jargon-heavy, unclear what the project does or how to use it.
- 5: Understandable with effort; some thresholds or terms are vague.
- 10: Crystal clear; a junior engineer can read it once and get started.

## Completeness (weight: 1.3)
All sections a reader needs are present: purpose, the six tests with pass
criteria, install, quick start, data format, API reference, CLI usage,
verdict scale, and an honest "What Changed" section.

- 1: Major gaps; missing install, API, or test explanations.
- 5: Core content present but missing details (e.g., no data-format example).
- 10: No gaps; every common question is answered in the README.

## Actionability (weight: 1.4)
A reader can install and run `sota-verify` within five minutes. Examples are
copy-paste friendly and cover both CLI and programmatic use.

- 1: No working examples or install instructions.
- 5: Examples exist but are incomplete or leave the reader guessing.
- 10: Copy-paste ready; both CLI and Python API examples work out of the box.

## Conciseness (weight: 0.8)
Every paragraph and example earns its place. No redundant explanations or
filler that does not help the reader.

- 1: Bloated with repetition and off-topic text.
- 5: Mostly tight but contains a few redundant sentences.
- 10: No wasted words; every line contributes.

## Correctness (weight: 1.1)
The documented pass criteria, data format, and API signatures match the
corrected implementation in `src/sota_verify/core.py`. No outdated claims from
the original suite.

- 1: Documented behavior contradicts the code.
- 5: Mostly correct but contains one or two mismatches.
- 10: Fully consistent with the corrected test suite.

## Structure (weight: 1.0)
Logical flow and hierarchy: intro → tests → usage → API → CLI → verdict scale
→ changelog. Headings create a clear map of the document.

- 1: Disorganized; hard to locate information.
- 5: Reasonable order but some sections feel out of place.
- 10: Intuitive structure; table of contents would be effortless to follow.
