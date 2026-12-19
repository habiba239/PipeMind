# E2B template for the Execution agent

## Why a custom template
The generated `train.py` runs in an E2B sandbox created with **no internet access**
(`allow_internet_access=False`), so nothing can be `pip install`ed at run time. Every library the script may
import must already be inside the template. The project allows generated code to import only:

| Library | Needed for |
|---|---|
| `pandas`, `numpy`, `scipy` | data handling / math |
| `scikit-learn` | every model in `catalogs/models.json` (all are scikit-learn estimators) |
| `joblib` | saving `model.pkl` |

(plus the Python standard library). Nothing else (no xgboost / lightgbm / catboost) is used.

## The version-conflict rule (the important one)
`model.pkl` is trained **inside the sandbox** but unpickled **on your machine** for the final test evaluation and
by whoever uses the exported model. If the template's scikit-learn/numpy differ from your local ones, loading can
fail or silently predict differently. So the template must be built from the **same versions as your local
environment**:

The repository's default compatible pin set is kept in `sandbox/requirements.sandbox.txt` and
matches the host pins in `requirements.txt`:

```text
scikit-learn==1.9.1
numpy==2.4.6
scipy==1.17.1
pandas==2.3.3
joblib==1.6.0
```

If you intentionally change the versions, update both files together. You can also regenerate
a set from an already configured local Python environment with `python sandbox/print_pins.py`.
Install exactly those pins in the template (e.g. a `RUN pip install -r requirements.sandbox.txt` line on top of the
code-interpreter base image), build it with the E2B CLI/SDK for your SDK version, and use a **new template
name/ID per library change** so an existing template of yours is never overwritten.

## Pointing the project at your template
```env
E2B_API_KEY=...
E2B_TEMPLATE_ID=<your template ID (or name)>
```
Leave `E2B_TEMPLATE_ID` empty to use E2B's default code-interpreter template (its library versions will usually
differ from yours; the preflight below will tell you).

### Avoiding an ID conflict
`python-dotenv` does **not** override variables already set in your shell. A stale `export E2B_TEMPLATE_ID=...` in
your shell (or an IDE run configuration) silently beats `.env`. The project now prints a warning at start-up when
the shell value differs from `.env`; fix it with `unset E2B_TEMPLATE_ID` (Windows PowerShell:
`Remove-Item Env:E2B_TEMPLATE_ID`).

## Checking the template before a run
```bash
python check_sandbox.py
```
It creates one sandbox from `E2B_TEMPLATE_ID`, reports the template/local versions and exits with
`0` ok/warnings, `1` incompatible (missing library or scikit-learn minor / numpy major mismatch) and
`2` sandbox unreachable (template not found, bad key, service down).
`python run_graph.py ...` runs the same check automatically and stops before spending any LLM quota when the template
is incompatible; set `SANDBOX_PREFLIGHT=0` to skip it.

## What happens if something is still wrong during a run
| Symptom in the sandbox | How the project reacts |
|---|---|
| `No module named 'sklearn'` (a required library is missing) | `SANDBOX_ENVIRONMENT`: repairs stop immediately (editing `train.py` cannot fix a template), the error says to rebuild the template. |
| `No module named 'sklearn.some_submodule'` | Treated as a normal script bug; the agent repairs it. |
| template not found / 404, bad key | `RESOURCE_NOT_FOUND` / `AUTH_OR_PERMISSION`: not retried. |
| 5xx, timeouts, rate limits | retried once with backoff. |
| `model.pkl` cannot be loaded locally | clear error pointing at `check_sandbox.py`; the held-out test set is **not** consumed. |
