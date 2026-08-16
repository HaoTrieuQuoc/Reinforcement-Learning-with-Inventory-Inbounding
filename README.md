# Reinforcement Learning for Inventory Replenishment
![06-residual-sac-retail-replenishment](images/06-residual-sac-retail-replenishment.png)
This project simulates weekly replenishment decisions for five product categories:
iPhone, iPad, MacBook, Apple Watch, and AirPods. Its objective is to select
appropriate order quantities based on current inventory, demand forecasts, and
peak-demand periods in order to reduce operating costs, limit stockouts, and use
warehouse space efficiently.

> Final report: [REL-REPORT-FINAL.pdf](REL-REPORT-FINAL.pdf)

## Problem

Each episode simulates 52 weeks. At the beginning of every week, the agent
observes the inventory state and chooses five replenishment quantities, one for
each product category.

- **State:** inventory levels, demand forecasts, time and holiday signals, and
  normalized operating information.
- **Action:** the replenishment quantity for each product, constrained by its
  order limit.
- **Costs:** procurement, holding, and shortage costs.
- **Revenue:** calculated from the quantity actually sold.
- **Objective:** learn a policy that balances cost, profit, service level, and
  warehouse capacity.

The project compares four policies:

| Policy | Description | Purpose |
|---|---|---|
| Random | Selects random order quantities | Provides a basic benchmark |
| Q-learning | Tabular Q-function with off-policy updates | Offers an interpretable discrete model |
| SARSA | Tabular Q-function with on-policy updates | Evaluates the policy currently being followed |
| SAC-AlphaLR | Actor-Critic architecture for continuous actions | Serves as the main model for the problem |

SAC uses two Critic networks to reduce Q-value overestimation. The entropy
coefficient `alpha` is learned automatically, allowing the agent to balance
exploration and exploitation during training.

## Repository structure

```text
agent/                    Q-learning, SARSA, and SAC agents
env/                      Inventory environment, demand, and operating constraints
dashboard/backend/        FastAPI API and simulation data
dashboard/frontend/       3D warehouse dashboard
outputs/actor_service.pth SAC checkpoint used by the demo
tests/                    Environment and application-logic tests
config.py                 Product, cost, and capacity parameters
Makefile                  Commands for running the 3D dashboard
REL-REPORT-FINAL.pdf      Final report
```

Inside `agent/`:

- `actor.py`: generates continuous replenishment quantities and maps them to
  the valid action range.
- `critic.py`: implements SAC's two independent Q-networks.
- `replay_buffer.py`: stores and samples experience transitions.
- `sac_alphalr.py`: updates the Actor, Critics, alpha, and target Critic networks.
- `q_learning.py`: implements Q-learning with discretized inventory and forecast
  states.
- `sarsa.py`: implements SARSA using the next action selected by the current
  policy.

## Installation

Python 3.10 or later and Node.js 18 or later are required.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
make dashboard-install
```

On Windows, activate the environment with `.venv\Scripts\activate` before
installing the dependencies. The `make` commands are intended for macOS and
Linux; the individual commands below can be used on any operating system.

## Running the 3D dashboard

The dashboard is the project's main interactive demo:

```bash
make dashboard
```

Open `http://localhost:5175`. The dashboard allows users to:

- observe products moving into and out of storage racks each week;
- switch between SAC, Q-learning, SARSA, and the random policy;
- configure normal demand and holiday multipliers;
- inspect charts for cost, revenue, profit, shortages, and replenishment;
- pause or resume the simulation, select a week, and adjust playback speed.

If `make` is unavailable, run the backend and frontend in two terminals:

```bash
python -m uvicorn dashboard.backend.app:app --reload --port 8010
```

```bash
cd dashboard/frontend
npm install
npx vite --port 5175
```

## Testing

Run the tests for the 3D dashboard and build the frontend:

```bash
make dashboard-test
cd dashboard/frontend && npm run build
```

Run the complete Python test suite:

```bash
python -m pytest -q
```

## Data and checkpoints

`outputs/actor_service.pth` is the SAC checkpoint for the weekly retail
environment with a 26-dimensional state and a five-dimensional action. Before
running the simulation, the backend validates the checkpoint dimensions to
prevent a model trained under a different experimental configuration from being
loaded accidentally.

Default business parameters are defined in `config.py`. Users should adjust
normal demand and holiday multipliers through the dashboard. Edit `config.py`
only when changing underlying constraints such as capacity, costs, or order
limits.

## Training and evaluating SAC

Retrain the checkpoint for the dashboard's weekly environment:

```bash
python pipeline.py --ep 200
```

Evaluate the existing checkpoint on the fixed scenario:

```bash
python pipeline.py --eval
```

The training pipeline and dashboard use the same 26-dimensional state,
five-dimensional action, and `outputs/actor_service.pth` path. A newly trained
checkpoint can therefore be loaded directly by the 3D dashboard.
