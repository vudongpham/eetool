# eetool development notes

- Python: conda env `ee` (`$USERPROFILE/miniconda3/envs/ee/python.exe` on Windows).
- Earth Engine project id: `earthengine1-469510`, e.g.
  `eetool.initialize(project="earthengine1-469510")`.
- The `ee` env holds a regular (not editable) install of eetool. Set
  `PYTHONPATH=src` to run the tests or scripts against this checkout.
- Tests: `python -m pytest -q`
