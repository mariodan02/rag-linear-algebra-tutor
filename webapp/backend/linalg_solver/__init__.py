"""The solver web app: what it shows, built as pure functions (the MVP).

The API (`api.py`) serialises what these modules build and the React page
(`webapp/frontend/`) only lays it out, so every rule about how a result is
shown --- one verdict per step, the four CAS outcomes kept apart, the worst
outcome governing, the CAS and the judge side by side and never merged, every
ratio with its denominator --- lives here, where it is tested.

**Nothing the app shows is a thesis figure.** It solves problems nobody curated,
with the differences from the measured arm that `config/solver.yaml` declares;
the thesis's figures come from recorded runs and `scripts/make_tables.py` only.
"""
