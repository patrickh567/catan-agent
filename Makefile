# The live viewer, and a page with a run's tool calls.
#
#   make              start the viewer and open it in your browser (http://127.0.0.1:8502)
#   make PORT=8510    the same, on another port
#   make stop         stop a viewer still running on the port
#   make calls        the newest run's tool calls, turn by turn, in the browser (RUN=<time stamp> for another)
#   make models       the models, where each would go, its list price, and the keys that are missing
#   make check-models a short tool-call exchange with each model you have a key for (MODELS="kimi-k3" for some)
#   make decisions    run the decision tasks (PLAYERS="baseline agent", RUNS=3; ARGS="--fake" runs offline)
#   make tasks        collect the decision-task set again from bot games (free; replaces eval/tasks.jsonl and eval/states.jsonl.gz)
#
# Starting first stops a viewer left running on the same port, so `make` also restarts the viewer
# after a code change. Another program on the port is left alone; pick another port instead.
# Python comes from the catan-agent conda env: the active one when it is activated, otherwise
# through `conda run`.

HOST = 127.0.0.1
PORT = 8502
ENV = catan-agent

ifeq ($(CONDA_DEFAULT_ENV),$(ENV))
PYTHON = python
else
PYTHON = conda run --no-capture-output -n $(ENV) python
endif

RUN =
MODELS =
PLAYERS = baseline
RUNS = 3
ARGS =

.PHONY: viewer stop calls models check-models decisions tasks fresh-tasks

viewer: stop
	$(PYTHON) -m catan_agent.viewer --host $(HOST) --port $(PORT) --open

stop:
	@pid=$$(lsof -t -iTCP:$(PORT) -sTCP:LISTEN 2>/dev/null | head -n 1); \
	[ -z "$$pid" ] && exit 0; \
	if ! ps -o args= -p $$pid | grep -q 'catan_agent.viewer'; then \
		echo "Port $(PORT) is in use by another program (pid $$pid: $$(ps -o args= -p $$pid))."; \
		echo "Stop it, or use another port: make PORT=8510"; \
		exit 1; \
	fi; \
	echo "Stopping the viewer already running on port $(PORT) (pid $$pid)"; \
	kill $$pid; \
	for i in 1 2 3 4 5 6 7 8 9 10; do kill -0 $$pid 2>/dev/null || exit 0; sleep 0.5; done; \
	kill -9 $$pid

calls:
	$(PYTHON) -m eval.calls $(RUN)

models:
	$(PYTHON) -m catan_agent.models

check-models:
	$(PYTHON) -m catan_agent.models --check $(MODELS)

decisions:
	$(PYTHON) -m eval.decisions run --player $(PLAYERS) --runs $(RUNS) $(ARGS)

tasks:
	PYTHONHASHSEED=0 $(PYTHON) -m eval.decisions harvest --force $(ARGS)

fresh-tasks:  # a fifth round from new boards, D201-D250, held out from the tool fixes
	PYTHONHASHSEED=0 $(PYTHON) -m eval.decisions harvest --force --per-situation 5 --from-round 5 --out eval/fresh_tasks.jsonl $(ARGS)
