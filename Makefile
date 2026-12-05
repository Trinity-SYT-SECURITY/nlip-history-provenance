.PHONY: setup verify demo demo-live repro repro-fuzz-6000 reanalyze test check-models

export PYDANTIC_AI_NO_BANNER=1

setup:
	uv sync --frozen

# about ten seconds: fixed attacks on AG2 and the chat-messages server, and checks C1-C4
verify:
	uv run python experiments/exp012_attack_suite.py
	uv run python experiments/exp014_generic_profile.py
	uv run python conformance/kit.py

demo:
	uv run python scripts/demo.py

# the same story with a real model (needs .env): attack, blocked, quoted, then signature vs marking with a client tool
demo-live:
	uv run python scripts/demo_live.py attack
	uv run python scripts/demo_live.py attack --protect signature
	uv run python scripts/demo_live.py quote
	uv run python scripts/demo_live.py legit --mode signature
	uv run python scripts/demo_live.py legit --mode marking

repro:
	uv run python experiments/exp001_ingress_gap.py
	uv run python experiments/exp002_negative_control.py
	uv run python experiments/exp003_client_behaviour.py
	uv run python experiments/exp004_builtin_approval.py
	uv run python experiments/exp006_se_correctness.py
	uv run python experiments/exp007_false_rejects.py
	uv run python experiments/exp008_heldout_legit.py
	uv run python experiments/exp009_runtime_cost.py
	uv run python experiments/exp012_attack_suite.py
	uv run python experiments/exp014_generic_profile.py
	uv run python experiments/exp015_ablation_gate.py
	uv run python experiments/exp017_nlip_token.py
	uv run python experiments/exp018_adaptive_fuzz.py
	uv run python experiments/exp019_pydantic_consumer.py
	uv run python experiments/exp020_pydantic_fuzz.py
	uv run python experiments/exp021_token_failure_paths.py
	uv run python experiments/exp022_issued_call_forged_result.py
	uv run python experiments/exp025_ag2_token_replay.py
	uv run python conformance/kit.py

# every profile fuzzed with 6,000 mutants
repro-fuzz-6000:
	uv run python experiments/exp018_adaptive_fuzz.py --n-chat 6000
	uv run python experiments/exp020_pydantic_fuzz.py --n 6000

# rebuild the LLM-run statistics from your own runs in results/runs (no API calls)
reanalyze:
	uv run python analysis/reanalyze.py

test:
	uv run pytest -q

check-models:
	uv run python scripts/check_models.py
