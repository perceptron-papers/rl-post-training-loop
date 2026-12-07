# agentenv-episode-reset
# One command from a fresh clone:  make verify
#
# Installs the pinned dependency set once into a base environment,
# then runs 100 episodes against clones of it, with fault injection
# (interrupted episodes, duplicate rewards) and full assertions:
# zero marker leakage, install count exactly one, every valid
# episode's reward counted exactly once.

.PHONY: verify clean

verify:
	python3 scripts/verify.py

clean:
	rm -rf base_env run artifacts
