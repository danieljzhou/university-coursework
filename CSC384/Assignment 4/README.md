# CSC384 Assignment 4: Bayes Nets / Variable Elimination (starter)

This is the student-facing starter package for A4. Students implement four functions
in `bnetbase.py` and submit only that file.

## What students implement

In `bnetbase.py`, four functions marked `#IMPLEMENT`:

- `multiply_factors(Factors)`
- `restrict_factor(f, var, value)`
- `sum_out_variable(f, var)`
- `VE(Net, QueryVar, EvidenceVars)`

Everything else in `bnetbase.py` (the `Variable`, `Factor`, and `BN` classes plus
`normalize` and `min_fill_ordering`) is provided and should not be changed.

## How to run the local checker

From inside this folder:

```
python3.12 autograder.py
```

This runs the 16 public tests in `tests.py` against a small hand-built network
(`SampleQ4`). On the unmodified starter it prints `Overall Test Score: 0/16` because
nothing is implemented yet. A correct solution scores 16/16. Requires Python 3.12+.

These 16 public tests are a sanity check, not the full grade. The hidden suite used for
final marking runs additional queries on the `carDiagnosis` and full `ALARM` networks and
is not included here.

## Files

- `bnetbase.py`    the file students edit (four `#IMPLEMENT` stubs)
- `tests.py`       the 16 public tests
- `autograder.py`  entry point for the local checker
- `test_utils.py`  test harness helpers (do not edit)
- `alarm.py`       the ALARM network definition
- `carDiagnosis.py`  the carDiagnosis network definition
- `sample_script.py`  a runnable example that builds a small net and calls VE
- `alarm_gui.py` / `alarm_gui.html`  optional GUI for exploring the ALARM network
- `A4_handout.pdf`  the assignment handout

## For the reviewing TA

Suggested things to look over:

- Does the handout match what the starter asks students to do?
- Are the four `#IMPLEMENT` stubs and their docstrings clear and unambiguous?
- Run `python3.12 autograder.py` on the unmodified starter (expect 0/16, no crash), then
  again after dropping in a reference solution (expect 16/16).
- Are the public tests in `tests.py` reasonable and correctly specified?
