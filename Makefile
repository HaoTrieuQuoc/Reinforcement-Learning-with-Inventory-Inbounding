.PHONY: dashboard dashboard-install dashboard-backend dashboard-frontend dashboard-stop dashboard-test streamlit

BACKEND_PORT ?= 8010
FRONTEND_PORT ?= 5175
STREAMLIT_PORT ?= 8501

# Installs backend (pip) and frontend (npm) dependencies for the 3D dashboard.
dashboard-install:
	pip install -r dashboard/backend/requirements.txt
	cd dashboard/frontend && npm install

# Runs uvicorn alone, in the foreground.
dashboard-backend:
	VITE_DEV_ORIGIN=http://localhost:$(FRONTEND_PORT) python -m uvicorn dashboard.backend.app:app --reload --port $(BACKEND_PORT)

# Runs the Vite dev server alone, in the foreground.
dashboard-frontend:
	cd dashboard/frontend && VITE_BACKEND_PORT=$(BACKEND_PORT) npx vite --port $(FRONTEND_PORT)

# Runs backend + frontend together. Ctrl+C stops both: the trap kills the
# backgrounded uvicorn process when the foregrounded vite process exits.
dashboard:
	@trap 'kill 0' EXIT; \
	$(MAKE) dashboard-backend & \
	$(MAKE) dashboard-frontend & \
	wait

# Kills any dashboard dev servers left running in the background (e.g. from
# a previous `nohup ... &` session instead of `make dashboard`).
dashboard-stop:
	-pkill -f "uvicorn dashboard.backend.app"
	-pkill -f "vite --port $(FRONTEND_PORT)"

dashboard-test:
	python -m pytest dashboard/backend/tests -q

# Runs the Streamlit UI (ui/app.py) in the foreground.
streamlit:
	python -m streamlit run ui/app.py --server.port $(STREAMLIT_PORT)
