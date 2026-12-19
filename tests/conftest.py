import os
import tempfile

# Keep test runs out of the real event log, and default to demo mode unless
# CI explicitly asks for live evals (CITESURE_MODE=live).
os.environ.setdefault("CITESURE_RUNS_DIR", tempfile.mkdtemp(prefix="citesure-test-"))
os.environ.setdefault("CITESURE_MODE", "demo")
