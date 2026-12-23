---
title: Resume Requirement Review
sdk: docker
app_port: 7860
---

# Resume Requirement Review

Compare synthetic English résumé wording with job requirements. MPNet measures text similarity. A separate rule-based review quotes matching lines and flags partial or missing evidence. Neither verifies experience, predicts hiring outcomes nor establishes fairness. Do not use for employment decisions.

The Docker demo computes two fixed examples at worker startup. It has no file reader route, text submission, classification, batch processing or external inference service. The complete Streamlit and Flask sources support local use with a separately authorized classifier. No weights, datasets or credentials are included.

## Local setup (Windows x64, Python 3.11)

From this directory in PowerShell, use an empty sibling environment and an absolute external runtime directory:

```powershell
py -3.11 -m venv ..\review-env
$py = (Resolve-Path ..\review-env\Scripts\python.exe).Path
& $py -m pip install torch==2.3.0+cpu --index-url https://download.pytorch.org/whl/cpu
& $py -m pip install -r requirements.txt -r requirements-test.txt -r requirements-browser.txt
& $py -m pip check
$env:SCREENER_RUNTIME_DIR = Join-Path (Split-Path $pwd.Path) 'review-runtime'
& $py scripts/prepare_runtime.py --matching-only
$env:HF_HUB_OFFLINE = $env:TRANSFORMERS_OFFLINE = '1'
$env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = '1'
& $py -B -c "from app.demo import examples; print(examples())"
& $py -B -m pytest -p no:cacheprovider tests --junitxml=../fast.xml
& $py -B scripts/ci_check_results.py fast ../fast.xml
```

After dependency installation, matching preparation downloads only the pinned public MPNet files. `--weights PATH` can supply an existing verified safetensors file alongside `--matching-only`. For unit tests alone, `--nlp-only` checks the installed spaCy English pipeline offline. No NLTK corpus is needed. The fast suite expects eight model-specific skips. Direct dependencies are pinned; transitive resolution can change.

The private GitHub workflow runs manually on `main` after a zero-cost quota check. It runs the CPU fast suite and checks the exact skip set. The Docker demo uses `requirements-demo.txt` and a patched CPU inference stack. The local application uses `requirements.txt` to preserve compatibility with its separately authorized classifier. Both include `requirements-common.txt`. Keep the local application and its older dependencies isolated from untrusted data and traffic.

### Optional complete local application

Use a trusted, read-only, pre-provisioned runtime root matching [the manifest](config/model_manifest.json), including NLP, MPNet, SVC and label encoder. Set `SCREENER_RUNTIME_DIR` to that root. Alternatively, with authorization, `scripts/prepare_runtime.py --from-local PATH` expects a directory containing the exact pair and downloads the public embedding and NLP resources. Never load third-party pickles without provenance and permission. The legacy `--fetch` retrieves the restricted pair; do not use it for the demo or CI.

```powershell
& $py -B scripts/prepare_runtime.py --verify
$env:SCREENER_REQUIRE_MODELS = '1'
& $py -B -m pytest -p no:cacheprovider tests --junitxml=../verified.xml
& $py -B scripts/ci_check_results.py verified ../verified.xml
powershell -File scripts/check_browser.ps1 -Python $py
& $py -m streamlit run app/streamlit_app.py
```

Chrome must be installed for the loopback browser checks. Keep ports 5498, 8598 and 8599 free. Streamlit defaults to standalone at `http://127.0.0.1:8501`. Try **Match with Job** with `Used Git for 2 years.` and `Use Git for 3 years.` Enable evidence and submit. A PDF takes precedence over pasted text. Submit again after edits; previous results describe the last submission.

For API mode run `python -m flask --app app.app run --no-reload` in the activated environment on loopback, with `API_KEYS` set securely. Start Streamlit with `USE_API=true`, `API_BASE_URL=http://127.0.0.1:5000` and `API_CLIENT_KEY` matching one key. See [API schema](openapi.yaml). Keep these servers private. Their upload parsers lack hard isolation; only use trusted synthetic files. Do not publish logs or exports.

## Docker demo and private Space

Build from this source directory. Set `DEMO_PASSWORD` via a secret manager in the runtime environment (at least 32 random ASCII characters). Never pass it as a build argument or commit it.

```powershell
docker build --no-cache -t requirement-review:local .
docker run --rm --network none requirement-review:local pip check
docker run --rm --network none -e DEMO_PASSWORD requirement-review:local python -c "from app.demo import create_app; import os; c=create_app().test_client(); assert c.get('/').status_code==401; assert b'partially evidenced' in c.get('/',auth=('viewer',os.environ['DEMO_PASSWORD'])).data"
docker run --rm -p 127.0.0.1:7860:7860 -e DEMO_PASSWORD requirement-review:local
```

Open `http://127.0.0.1:7860/` locally with username `viewer`. The last command enables networking for local browsing. For remote use require HTTPS and private, individually authorized Space membership. The shared password is a second gate; it does not identify users.

After owner approval only, create a **private Docker Space** on free CPU, configure the runtime Secret `DEMO_PASSWORD` and use this README and Dockerfile at its root. See [Docker Spaces](https://huggingface.co/docs/hub/spaces-sdks-docker). Do not attach storage. Verify signed-out denial, Basic challenge and credential forwarding on the direct app URL, successful examples, denied POST, no upload endpoint, cold restart and logs before sharing. Keep private if the proxy strips authorization or blocks the challenge. Hosting may retain request metadata. Review access logs, retention, quotas and revocation with the provider; rotate the secret on membership changes. Never send personal information in URLs or bodies. Stop the Space to withdraw service.

## Rights and publication

Retain [the MIT adaptation notice](NOTICE.txt). No blanket project license is asserted. Confirm source ownership, dependency licenses, notices, advisories and hosting rights before publication. [MPNet](https://huggingface.co/sentence-transformers/all-mpnet-base-v2) and [spaCy English](https://spacy.io/models/en) are separate upstream resources. Build layers contain downloaded assets; do not distribute the image without separate review.

Publish only a reviewed copy of the verified file list into a new, empty repository after approval. Check file hashes, scan for secrets, inspect staged paths and diffs, and verify the intended remote and visibility before the first commit and push. Keep environments, runtime assets and generated outputs outside that copy. Hosted checks and Space operation require separate verification.
