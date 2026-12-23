#!/usr/bin/env bash
# Usage: bash setup_repo.sh [folder]
set -euo pipefail
ROOT="${1:-predictive-intelligence}"
[ -e "$ROOT" ] && { echo "$ROOT already exists, stopping."; exit 1; }
mkdir -p "$ROOT" && cd "$ROOT"

mkdir -p "."
cat > ".env.example" <<'__EOF__'
SUPABASE_URL=https://YOUR-PROJECT.supabase.co
DATABASE_URL=postgresql+psycopg://USER:PASSWORD@HOST:5432/postgres
# frontend/.env: VITE_SUPABASE_URL=https://YOUR-PROJECT.supabase.co
# frontend/.env: VITE_SUPABASE_ANON_KEY=your-anon-key
# frontend/.env: VITE_API_URL=http://localhost:8000
__EOF__

mkdir -p "."
cat > ".gitignore" <<'__EOF__'
.env
__pycache__/
node_modules/
dist/
__EOF__

mkdir -p "."
cat > "README.md" <<'__EOF__'
# Predictive Intelligence Platform: Phase 1 backend core

## Setup
1. Use a new Supabase project with asymmetric JWT signing keys (ES256/RS256).
2. Apply the SQL with `PSQL_URL=postgresql://... scripts/migrate.sh`.
3. Copy `backend/.env.example` to `backend/.env` and fill it in. Never commit it.
4. `docker compose up --build`, then open http://localhost:8000/docs
5. Frontend: `cd frontend`, copy `.env.example` to `.env`, then `npm install && npm run dev`
6. Tests: `cd backend && pip install -r requirements.txt && pytest`

Registration, login, logout and sessions are handled by Supabase Auth on the client.
The API's database role bypasses RLS, so every endpoint checks membership itself.

## Limits
- Agent dynamics are a labelled placeholder, not a predictive model.
- Population is capped at 100,000; no scale has been load-tested.

## Not built yet
Dashboard pages beyond login; business models and tables; sports models other than football; agent memory;
WebSockets; Redis/Ray/Kafka adapters; database integration and RLS tests; deployment guide.
Empty folders are placeholders.
__EOF__

mkdir -p "backend"
cat > "backend/.dockerignore" <<'__EOF__'
.env
__pycache__
__EOF__

mkdir -p "backend"
cat > "backend/.env.example" <<'__EOF__'
SUPABASE_URL=https://YOUR-PROJECT.supabase.co
DATABASE_URL=postgresql+psycopg://USER:PASSWORD@HOST:5432/postgres
__EOF__

mkdir -p "backend"
cat > "backend/Dockerfile" <<'__EOF__'
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
CMD ["uvicorn","app.main:app","--host","0.0.0.0","--port","8000"]
__EOF__

mkdir -p "backend/app"
cat > "backend/app/__init__.py" <<'__EOF__'
__EOF__

mkdir -p "backend/app/agents"
cat > "backend/app/agents/__init__.py" <<'__EOF__'
__EOF__

mkdir -p "backend/app/agents/lifecycle"
cat > "backend/app/agents/lifecycle/__init__.py" <<'__EOF__'
__EOF__

mkdir -p "backend/app/agents/lifecycle"
cat > "backend/app/agents/lifecycle/states.py" <<'__EOF__'
from enum import IntEnum

class Life(IntEnum):
    CREATED = 0; INITIALISING = 1; ACTIVE = 2; SLEEPING = 3; PAUSED = 4; TERMINATED = 5

ALLOWED = {Life.CREATED: {1, 5}, Life.INITIALISING: {2, 5}, Life.ACTIVE: {3, 4, 5},
           Life.SLEEPING: {2, 4, 5}, Life.PAUSED: {2, 5}, Life.TERMINATED: set()}

def transition(current: Life, new: Life) -> Life:
    if int(new) not in ALLOWED[current]:
        raise ValueError(f"{current.name} -> {new.name} is not allowed")
    return new
__EOF__

mkdir -p "backend/app/agents/memory"
cat > "backend/app/agents/memory/__init__.py" <<'__EOF__'
__EOF__

mkdir -p "backend/app/agents/orchestration"
cat > "backend/app/agents/orchestration/__init__.py" <<'__EOF__'
__EOF__

mkdir -p "backend/app/agents/runtime"
cat > "backend/app/agents/runtime/__init__.py" <<'__EOF__'
"""Deterministic, vectorised agent runtime. No LLM calls, no per-agent rows."""
from dataclasses import dataclass
from io import BytesIO
from typing import Protocol
from uuid import UUID, uuid5
import numpy as np
from ..lifecycle.states import Life, transition

MODEL_VERSION = "demo-consensus-0.1"  # placeholder dynamics, NOT a forecast

def agent_id(population_id: UUID, index: int) -> UUID:
    return uuid5(population_id, str(index))  # stable across restarts and branches

@dataclass
class State:
    tick: int
    belief: np.ndarray
    openness: np.ndarray
    life: np.ndarray

class Behaviour(Protocol):
    """Seam for future LLM, behavioural or RL policies (batched)."""
    def step(self, s: State, signal: float, rng: np.random.Generator) -> np.ndarray: ...

class Consensus:
    def step(self, s, signal, rng):
        target = 0.5 * s.belief.mean() + 0.5 * signal
        return np.clip(s.belief + s.openness * (target - s.belief) + rng.normal(0, 0.01, s.belief.size), 0, 1)

def initialise(n: int, seed: int) -> State:
    rng = np.random.default_rng([seed, 0])
    return State(0, rng.random(n), rng.uniform(0.05, 0.3, n), np.full(n, Life.ACTIVE, np.uint8))

def advance(s: State, signal: float, seed: int, policy: Behaviour = Consensus()) -> State:
    tick = s.tick + 1
    rng = np.random.default_rng([seed, tick])  # per-tick stream: resume == uninterrupted run
    belief = np.where(s.life == Life.ACTIVE, policy.step(s, signal, rng), s.belief)
    return State(tick, belief, s.openness, s.life)

def dump(s: State) -> bytes:
    buf = BytesIO()
    np.savez_compressed(buf, tick=s.tick, belief=s.belief, openness=s.openness, life=s.life)
    return buf.getvalue()

def load(raw: bytes) -> State:
    with np.load(BytesIO(raw), allow_pickle=False) as z:
        return State(int(z["tick"]), z["belief"], z["openness"], z["life"])

def summarise(s: State) -> dict:
    return {"mean": float(s.belief.mean()), "std": float(s.belief.std()), "ticks": s.tick, "demo": True}
__EOF__

mkdir -p "backend/app/api"
cat > "backend/app/api/__init__.py" <<'__EOF__'
__EOF__

mkdir -p "backend/app/api"
cat > "backend/app/api/simulations.py" <<'__EOF__'
import json
from typing import Literal
from uuid import UUID, uuid4
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import text
from ..database.session import engine
from ..agents.runtime import MODEL_VERSION
from ..core.security import current_user

router = APIRouter(prefix="/api/v1")

class ProjectIn(BaseModel):
    name: str = Field(min_length=1, max_length=100)

class SimulationIn(BaseModel):
    project_id: UUID
    engine: Literal["business", "sports"]
    mode: Literal["realtime", "batch", "historical", "counterfactual"] = "batch"
    seed: int = Field(ge=0, lt=2**62)
    population: int = Field(1000, ge=1, le=100_000)
    ticks: int = Field(100, ge=1, le=10_000)
    signal: float = Field(0.5, ge=0, le=1)

class BranchIn(BaseModel):
    signal: float = Field(ge=0, le=1)

def one(c, sql, **p):
    return c.execute(text(sql), p).mappings().first()

def owned(c, sim_id: UUID, user: UUID, write=False):
    row = one(c, """select s.*, m.role from simulations.simulations s
        join platform.projects p on p.id=s.project_id
        join platform.memberships m on m.organization_id=p.organization_id and m.user_id=:u
        where s.id=:id for update of s""", id=sim_id, u=user)
    if not row:
        raise HTTPException(404, "Simulation not found")
    if write and row["role"] == "viewer":
        raise HTTPException(403, "Read-only role")
    return row

def insert(c, **v):
    cols = ",".join(v)
    vals = ",".join(f":{k}" for k in v)
    c.execute(text(f"insert into simulations.simulations({cols}) values({vals})"), v)

def snapshot(c, project_id, signal):
    return one(c, "insert into platform.world_snapshots(project_id,data) values(:p,cast(:d as jsonb)) returning id",
               p=project_id, d=json.dumps({"signal": signal}))["id"]

@router.post("/projects", status_code=201)
def create_project(body: ProjectIn, user: UUID = Depends(current_user)):
    with engine.begin() as c:
        org = one(c, "insert into platform.organizations(name) values(:n) returning id", n=body.name)["id"]
        c.execute(text("insert into platform.memberships values(:o,:u,'owner')"), {"o": org, "u": user})
        pid = one(c, "insert into platform.projects(organization_id,name) values(:o,:n) returning id", o=org, n=body.name)["id"]
    return {"id": pid, "organization_id": org}

@router.post("/simulations", status_code=201)
def create(body: SimulationIn, user: UUID = Depends(current_user)):
    with engine.begin() as c:
        ok = one(c, """select 1 from platform.projects p join platform.memberships m using(organization_id)
            where p.id=:p and m.user_id=:u and m.role<>'viewer'""", p=body.project_id, u=user)
        if not ok:
            raise HTTPException(403, "No write access to project")
        sim = uuid4()
        insert(c, id=sim, population_id=sim, world_snapshot_id=snapshot(c, body.project_id, body.signal),
               model_version=MODEL_VERSION, **body.model_dump(exclude={"signal"}))
    return {"id": sim, "status": "created"}

ACTIONS = {"start": (("created",), "queued"), "pause": (("queued", "running"), "paused"),
           "resume": (("paused",), "queued"), "cancel": (("created", "queued", "running", "paused"), "cancelled")}

@router.post("/simulations/{sim_id}/{action}")
def control(sim_id: UUID, action: Literal["start", "pause", "resume", "cancel"], user: UUID = Depends(current_user)):
    allowed, new = ACTIONS[action]
    with engine.begin() as c:
        row = owned(c, sim_id, user, write=True)
        if row["status"] not in allowed:
            raise HTTPException(409, f"Cannot {action} a {row['status']} simulation")
        c.execute(text("update simulations.simulations set status=:s, attempts=0 where id=:id"), {"s": new, "id": sim_id})
    return {"id": sim_id, "status": new}

@router.post("/simulations/{sim_id}/branches", status_code=201)
def branch(sim_id: UUID, body: BranchIn, user: UUID = Depends(current_user)):
    """Counterfactual from the parent's latest checkpoint, with an isolated copy of state."""
    with engine.begin() as c:
        p = owned(c, sim_id, user, write=True)
        new = uuid4()
        insert(c, id=new, parent_id=sim_id, population_id=p["population_id"],
               world_snapshot_id=snapshot(c, p["project_id"], body.signal), project_id=p["project_id"],
               engine=p["engine"], mode="counterfactual", seed=p["seed"], population=p["population"],
               ticks=p["ticks"], model_version=p["model_version"])
        c.execute(text("""insert into simulations.simulation_checkpoints(simulation_id,tick,state)
            select :n,tick,state from simulations.simulation_checkpoints where simulation_id=:o
            order by tick desc limit 1"""), {"n": new, "o": sim_id})
    return {"id": new, "status": "created"}

@router.get("/simulations/{sim_id}")
def get(sim_id: UUID, user: UUID = Depends(current_user)):
    with engine.begin() as c:
        row = owned(c, sim_id, user)
    return {k: row[k] for k in ("id", "parent_id", "engine", "mode", "status", "seed", "model_version",
                                "result", "started_at", "completed_at")}

@router.get("/simulations/{a}/compare/{b}")
def compare(a: UUID, b: UUID, user: UUID = Depends(current_user)):
    with engine.begin() as c:
        x, y = owned(c, a, user), owned(c, b, user)
    if x["project_id"] != y["project_id"] or not (x["result"] and y["result"]):
        raise HTTPException(409, "Both must be completed and in the same project")
    return {"mean_difference": y["result"]["mean"] - x["result"]["mean"], "demo": True}
__EOF__

mkdir -p "backend/app/core"
cat > "backend/app/core/__init__.py" <<'__EOF__'
__EOF__

mkdir -p "backend/app/core"
cat > "backend/app/core/config.py" <<'__EOF__'
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    supabase_url: str = "http://localhost:54321"
    frontend_origin: str = "http://localhost:5173"
    database_url: str = "postgresql+psycopg://postgres:postgres@localhost:54322/postgres"

settings = Settings()
__EOF__

mkdir -p "backend/app/core"
cat > "backend/app/core/security.py" <<'__EOF__'
"""Verifies Supabase access tokens (asymmetric signing keys, via JWKS)."""
from uuid import UUID
import jwt
from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from .config import settings

issuer = f"{settings.supabase_url.rstrip('/')}/auth/v1"
jwks = jwt.PyJWKClient(f"{issuer}/.well-known/jwks.json")
bearer = HTTPBearer(auto_error=False)

def current_user(cred: HTTPAuthorizationCredentials | None = Depends(bearer)) -> UUID:
    if not cred:
        raise HTTPException(401, "Missing token")
    try:
        key = jwks.get_signing_key_from_jwt(cred.credentials).key
        claims = jwt.decode(cred.credentials, key, algorithms=["ES256", "RS256"],
                            audience="authenticated", issuer=issuer,
                            options={"require": ["exp", "sub"]})
        return UUID(claims["sub"])
    except (jwt.PyJWTError, ValueError):
        raise HTTPException(401, "Invalid token")
__EOF__

mkdir -p "backend/app/database"
cat > "backend/app/database/__init__.py" <<'__EOF__'
__EOF__

mkdir -p "backend/app/database"
cat > "backend/app/database/session.py" <<'__EOF__'
from sqlalchemy import create_engine
from ..core.config import settings

engine = create_engine(settings.database_url, pool_pre_ping=True)
__EOF__

mkdir -p "backend/app/engines"
cat > "backend/app/engines/__init__.py" <<'__EOF__'
__EOF__

mkdir -p "backend/app/engines/business"
cat > "backend/app/engines/business/__init__.py" <<'__EOF__'
__EOF__

mkdir -p "backend/app/engines/business"
cat > "backend/app/engines/business/domain.py" <<'__EOF__'
from dataclasses import dataclass
from typing import Protocol

@dataclass(frozen=True)
class FinancialRecord:
    company_id: str
    period: str
    revenue: float
    costs: float

class RevenueForecaster(Protocol):
    def forecast(self, history: list[FinancialRecord], periods: int) -> list[float]: ...
__EOF__

mkdir -p "backend/app/engines/sports"
cat > "backend/app/engines/sports/__init__.py" <<'__EOF__'
__EOF__

mkdir -p "backend/app/engines/sports"
cat > "backend/app/engines/sports/football.py" <<'__EOF__'
"""Poisson / Dixon-Coles score model. Rates must come from fitted data; none is included."""
import numpy as np
from scipy.stats import poisson

def score_matrix(home_rate: float, away_rate: float, rho: float = 0.0, max_goals: int = 10) -> np.ndarray:
    g = np.arange(max_goals + 1)
    m = np.outer(poisson.pmf(g, home_rate), poisson.pmf(g, away_rate))
    m[0, 0] *= 1 - home_rate * away_rate * rho
    m[0, 1] *= 1 + home_rate * rho
    m[1, 0] *= 1 + away_rate * rho
    m[1, 1] *= 1 - rho
    if (m < 0).any():
        raise ValueError("rho is out of range for these rates")
    return m / m.sum()

def markets(m: np.ndarray, line: float = 2.5) -> dict:
    total = np.add.outer(np.arange(m.shape[0]), np.arange(m.shape[1]))
    return {"home": float(np.tril(m, -1).sum()), "draw": float(np.trace(m)),
            "away": float(np.triu(m, 1).sum()), "over": float(m[total > line].sum())}
__EOF__

mkdir -p "backend/app/intelligence"
cat > "backend/app/intelligence/__init__.py" <<'__EOF__'
__EOF__

mkdir -p "backend/app"
cat > "backend/app/main.py" <<'__EOF__'
import logging
from fastapi import FastAPI, HTTPException
from sqlalchemy import text
from fastapi.middleware.cors import CORSMiddleware
from .api.simulations import router
from .core.config import settings
from .database.session import engine

logging.basicConfig(level=logging.INFO)
app = FastAPI(title="Predictive Intelligence API", version="0.1.0")
app.add_middleware(CORSMiddleware, allow_origins=[settings.frontend_origin],
                   allow_methods=["*"], allow_headers=["*"])
app.include_router(router)

@app.get("/health/live")
def live():
    return {"status": "ok"}

@app.get("/health/ready")
def ready():
    try:
        with engine.connect() as c:
            c.execute(text("select 1"))
    except Exception:
        logging.exception("readiness failed")
        raise HTTPException(503, "Database unavailable")
    return {"status": "ready"}
__EOF__

mkdir -p "backend/app/models"
cat > "backend/app/models/__init__.py" <<'__EOF__'
__EOF__

mkdir -p "backend/app/simulations"
cat > "backend/app/simulations/__init__.py" <<'__EOF__'
__EOF__

mkdir -p "backend/app/validation"
cat > "backend/app/validation/__init__.py" <<'__EOF__'
__EOF__

mkdir -p "backend/app/workers"
cat > "backend/app/workers/__init__.py" <<'__EOF__'
__EOF__

mkdir -p "backend/app/workers"
cat > "backend/app/workers/local.py" <<'__EOF__'
"""Local worker: claims jobs with a lease, checkpoints, and resumes after crashes."""
import json, logging, time
from uuid import uuid4
from sqlalchemy import text
from ..agents import runtime
from ..database.session import engine

BATCH, MAX_ATTEMPTS = 10, 3

def claim(owner):
    with engine.begin() as c:
        c.execute(text("""update simulations.simulations set status='failed' where status='running'
            and lease_until<now() and attempts>=:m"""), {"m": MAX_ATTEMPTS})
        return c.execute(text("""update simulations.simulations set status='running', lease_owner=:o,
            lease_until=now()+interval '60 seconds', attempts=attempts+1, started_at=coalesce(started_at,now())
            where id=(select id from simulations.simulations where status='queued'
              or (status='running' and lease_until<now()) order by created_at limit 1 for update skip locked)
            returning *"""), {"o": owner}).mappings().first()

def run(job, owner):
    with engine.connect() as c:
        signal = c.execute(text("select data from platform.world_snapshots where id=:i"),
                           {"i": job["world_snapshot_id"]}).scalar_one()["signal"]
        raw = c.execute(text("""select state from simulations.simulation_checkpoints
            where simulation_id=:i order by tick desc limit 1"""), {"i": job["id"]}).scalar()
    state = runtime.load(raw) if raw else runtime.initialise(job["population"], job["seed"])
    # A branch runs `ticks` in total, continuing from the parent's tick.
    while state.tick < job["ticks"]:
        for _ in range(min(BATCH, job["ticks"] - state.tick)):
            state = runtime.advance(state, signal, job["seed"])
        with engine.begin() as c:
            held = c.execute(text("""update simulations.simulations set lease_until=now()+interval '60 seconds'
                where id=:i and lease_owner=:o and status='running' returning id"""), {"i": job["id"], "o": owner}).first()
            if not held:
                return  # paused, cancelled or lease lost
            c.execute(text("""insert into simulations.simulation_checkpoints(simulation_id,tick,state)
                values(:i,:t,:s) on conflict do nothing"""), {"i": job["id"], "t": state.tick, "s": runtime.dump(state)})
    with engine.begin() as c:
        c.execute(text("""update simulations.simulations set status='completed', completed_at=now(),
            result=cast(:r as jsonb) where id=:i and lease_owner=:o and status='running'"""),
            {"r": json.dumps(runtime.summarise(state)), "i": job["id"], "o": owner})

def main():
    logging.basicConfig(level=logging.INFO)
    while True:
        try:
            owner = uuid4()
            job = claim(owner)
            if job:
                run(job, owner)
                continue
        except Exception:
            logging.exception("worker error; job is retried when its lease expires")
        time.sleep(1)

if __name__ == "__main__":
    main()
__EOF__

mkdir -p "backend"
cat > "backend/requirements.txt" <<'__EOF__'
fastapi
uvicorn[standard]
sqlalchemy>=2,<3
psycopg[binary]
pydantic-settings
pyjwt[crypto]
numpy
pytest
httpx
scipy
__EOF__

mkdir -p "backend/tests"
cat > "backend/tests/test_core.py" <<'__EOF__'
import numpy as np
import pytest
from fastapi.testclient import TestClient
from app.agents import runtime as r
from app.main import app

def go(s, n, seed=7):
    for _ in range(n):
        s = r.advance(s, 0.8, seed)
    return s

def test_reproducible_and_resumable():
    full = go(r.initialise(100, 7), 20)
    resumed = go(r.load(r.dump(go(r.initialise(100, 7), 9))), 11)
    assert np.array_equal(full.belief, resumed.belief)

def test_lifecycle():
    assert r.transition(r.Life.CREATED, r.Life.INITIALISING) == r.Life.INITIALISING
    with pytest.raises(ValueError):
        r.transition(r.Life.TERMINATED, r.Life.ACTIVE)

def test_health_and_auth():
    client = TestClient(app)
    assert client.get("/health/live").status_code == 200
    assert client.post("/api/v1/projects", json={"name": "x"}).status_code == 401
__EOF__

mkdir -p "backend/tests"
cat > "backend/tests/test_football.py" <<'__EOF__'
import pytest
from app.engines.sports.football import markets, score_matrix

def test_probabilities_sum_to_one():  # TEST FIXTURE rates, not real teams
    r = markets(score_matrix(1.4, 1.1, rho=-0.1))
    assert r["home"] + r["draw"] + r["away"] == pytest.approx(1)
__EOF__

mkdir -p "database/migrations"
cat > "database/migrations/0001_foundation.sql" <<'__EOF__'
create extension if not exists vector;
do $$ declare s text; begin
  foreach s in array array['platform','intelligence','agents','memory','simulations','business','sports','predictions','validation','audit']
  loop execute format('create schema if not exists %I', s); end loop;
end $$;

create table platform.organizations(id uuid primary key default gen_random_uuid(), name text not null, created_at timestamptz not null default now());
create table platform.memberships(
  organization_id uuid not null references platform.organizations on delete cascade,
  user_id uuid not null references auth.users on delete cascade,
  role text not null check (role in ('owner','admin','member','viewer')),
  created_at timestamptz not null default now(), primary key (organization_id,user_id));
create index on platform.memberships(user_id);
create table platform.projects(id uuid primary key default gen_random_uuid(), organization_id uuid not null references platform.organizations on delete cascade,
  name text not null, created_at timestamptz not null default now(), unique(id,organization_id));
create index on platform.projects(organization_id);
create table platform.world_snapshots(id uuid primary key default gen_random_uuid(), project_id uuid not null references platform.projects on delete cascade,
  data jsonb not null, created_at timestamptz not null default now(), unique(id,project_id));

create table simulations.simulations(
  id uuid primary key default gen_random_uuid(),
  project_id uuid not null references platform.projects on delete cascade,
  world_snapshot_id uuid not null,
  parent_id uuid references simulations.simulations,
  population_id uuid not null,
  engine text not null check (engine in ('business','sports')),
  mode text not null check (mode in ('realtime','batch','historical','counterfactual')),
  seed bigint not null check (seed >= 0),
  population int not null check (population between 1 and 100000),
  ticks int not null check (ticks between 1 and 10000),
  config jsonb not null default '{}', model_version text not null,
  status text not null default 'created' check (status in ('created','queued','running','paused','completed','cancelled','failed')),
  attempts int not null default 0, lease_owner uuid, lease_until timestamptz, result jsonb,
  created_at timestamptz not null default now(), started_at timestamptz, completed_at timestamptz,
  foreign key (world_snapshot_id,project_id) references platform.world_snapshots(id,project_id));
create index on simulations.simulations(project_id);
create index on simulations.simulations(status, created_at);
create table simulations.simulation_checkpoints(
  simulation_id uuid not null references simulations.simulations on delete cascade,
  tick int not null, state bytea not null, created_at timestamptz not null default now(), primary key(simulation_id,tick));

__EOF__

mkdir -p "database/policies"
cat > "database/policies/0001_rls.sql" <<'__EOF__'
create function platform.is_member(org uuid) returns boolean language sql stable security definer set search_path='' as
$$ select exists(select 1 from platform.memberships m where m.organization_id=org and m.user_id=auth.uid()) $$;
create function platform.can_see_project(p uuid) returns boolean language sql stable security definer set search_path='' as
$$ select exists(select 1 from platform.projects x where x.id=p and platform.is_member(x.organization_id)) $$;

alter table platform.organizations enable row level security;
alter table platform.memberships enable row level security;
alter table platform.projects enable row level security;
alter table platform.world_snapshots enable row level security;
alter table simulations.simulations enable row level security;
alter table simulations.simulation_checkpoints enable row level security;
create policy r on platform.organizations for select to authenticated using (platform.is_member(id));
create policy r on platform.memberships for select to authenticated using (platform.is_member(organization_id));
create policy r on platform.projects for select to authenticated using (platform.is_member(organization_id));
create policy r on platform.world_snapshots for select to authenticated using (platform.can_see_project(project_id));
create policy r on simulations.simulations for select to authenticated using (platform.can_see_project(project_id));
create policy r on simulations.simulation_checkpoints for select to authenticated using
  (exists(select 1 from simulations.simulations s where s.id=simulation_id));
grant usage on schema platform, simulations to authenticated;
grant select on all tables in schema platform, simulations to authenticated;
__EOF__

mkdir -p "database/schemas"
cat > "database/schemas/.gitkeep" <<'__EOF__'
__EOF__

mkdir -p "database/seeds"
cat > "database/seeds/.gitkeep" <<'__EOF__'
__EOF__

mkdir -p "."
cat > "docker-compose.yml" <<'__EOF__'
services:
  api:
    build: ./backend
    env_file: ./backend/.env
    ports: ["8000:8000"]
  worker:
    build: ./backend
    env_file: ./backend/.env
    command: python -m app.workers.local
__EOF__

mkdir -p "docs"
cat > "docs/.gitkeep" <<'__EOF__'
__EOF__

mkdir -p "frontend"
cat > "frontend/.env.example" <<'__EOF__'
VITE_SUPABASE_URL=https://YOUR-PROJECT.supabase.co
VITE_SUPABASE_ANON_KEY=your-anon-key
VITE_API_URL=http://localhost:8000
__EOF__

mkdir -p "frontend"
cat > "frontend/index.html" <<'__EOF__'
<!doctype html><html lang="en"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Predictive Intelligence</title></head><body><div id="root"></div><script type="module" src="/src/main.tsx"></script></body></html>
__EOF__

mkdir -p "frontend"
cat > "frontend/package.json" <<'__EOF__'
{
  "name": "predictive-intelligence-web",
  "private": true,
  "type": "module",
  "scripts": { "dev": "vite", "build": "tsc --noEmit && vite build" },
  "dependencies": { "@supabase/supabase-js": "2.45.4", "react": "18.3.1", "react-dom": "18.3.1" },
  "devDependencies": { "@types/react": "18.3.12", "@types/react-dom": "18.3.1", "@vitejs/plugin-react": "4.3.4", "typescript": "5.6.3", "vite": "5.4.11" }
}
__EOF__

mkdir -p "frontend/public"
cat > "frontend/public/.gitkeep" <<'__EOF__'
__EOF__

mkdir -p "frontend/src/components"
cat > "frontend/src/components/.gitkeep" <<'__EOF__'
__EOF__

mkdir -p "frontend/src/engines/business"
cat > "frontend/src/engines/business/.gitkeep" <<'__EOF__'
__EOF__

mkdir -p "frontend/src/engines/sports"
cat > "frontend/src/engines/sports/.gitkeep" <<'__EOF__'
__EOF__

mkdir -p "frontend/src/hooks"
cat > "frontend/src/hooks/.gitkeep" <<'__EOF__'
__EOF__

mkdir -p "frontend/src"
cat > "frontend/src/main.tsx" <<'__EOF__'
import type { Session } from "@supabase/supabase-js";
import { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import { Login } from "./pages/Login";
import { supabase } from "./services/supabase";

function App() {
  const [session, setSession] = useState<Session | null>(null);
  useEffect(() => {
    supabase.auth.getSession().then(({ data }) => setSession(data.session));
    const { data } = supabase.auth.onAuthStateChange((_, s) => setSession(s));
    return () => data.subscription.unsubscribe();
  }, []);
  if (!session) return <Login />;
  return (
    <main>
      <h1>Dashboard</h1>
      <p>Signed in as {session.user.email}. Demo build: no production predictions.</p>
      <button onClick={() => supabase.auth.signOut()}>Log out</button>
    </main>
  );
}

createRoot(document.getElementById("root")!).render(<App />);
__EOF__

mkdir -p "frontend/src/pages"
cat > "frontend/src/pages/Login.tsx" <<'__EOF__'
import { useState } from "react";
import { supabase } from "../services/supabase";

export function Login() {
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [message, setMessage] = useState("");
  async function run(signUp: boolean) {
    const creds = { email, password };
    const { error } = signUp ? await supabase.auth.signUp(creds) : await supabase.auth.signInWithPassword(creds);
    setMessage(error?.message ?? (signUp ? "Check your email to confirm." : ""));
  }
  return (
    <main>
      <h1>Sign in</h1>
      <input type="email" placeholder="Email" value={email} onChange={(e) => setEmail(e.target.value)} />
      <input type="password" placeholder="Password" value={password} onChange={(e) => setPassword(e.target.value)} />
      <button onClick={() => run(false)}>Log in</button>
      <button onClick={() => run(true)}>Register</button>
      <p>{message}</p>
    </main>
  );
}
__EOF__

mkdir -p "frontend/src/services"
cat > "frontend/src/services/api.ts" <<'__EOF__'
import { supabase } from "./supabase";

export async function api<T>(path: string, body?: unknown): Promise<T> {
  const { data } = await supabase.auth.getSession();
  const res = await fetch(`${import.meta.env.VITE_API_URL}${path}`, {
    method: body === undefined ? "GET" : "POST",
    headers: { "Content-Type": "application/json", Authorization: `Bearer ${data.session?.access_token}` },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (!res.ok) throw new Error(`Request failed (${res.status})`);
  return res.json() as Promise<T>;
}
__EOF__

mkdir -p "frontend/src/services"
cat > "frontend/src/services/supabase.ts" <<'__EOF__'
import { createClient } from "@supabase/supabase-js";

export const supabase = createClient(import.meta.env.VITE_SUPABASE_URL, import.meta.env.VITE_SUPABASE_ANON_KEY);
__EOF__

mkdir -p "frontend/src/stores"
cat > "frontend/src/stores/.gitkeep" <<'__EOF__'
__EOF__

mkdir -p "frontend/src/types"
cat > "frontend/src/types/.gitkeep" <<'__EOF__'
__EOF__

mkdir -p "frontend/src/utils"
cat > "frontend/src/utils/.gitkeep" <<'__EOF__'
__EOF__

mkdir -p "frontend"
cat > "frontend/tsconfig.json" <<'__EOF__'
{"compilerOptions":{"target":"ES2022","module":"ESNext","moduleResolution":"Bundler","jsx":"react-jsx","strict":true,"noEmit":true,"skipLibCheck":true,"types":["vite/client"]},"include":["src"]}
__EOF__

mkdir -p "frontend"
cat > "frontend/vite.config.ts" <<'__EOF__'
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({ plugins: [react()] });
__EOF__

mkdir -p "infrastructure/deployment"
cat > "infrastructure/deployment/.gitkeep" <<'__EOF__'
__EOF__

mkdir -p "infrastructure/docker"
cat > "infrastructure/docker/.gitkeep" <<'__EOF__'
__EOF__

mkdir -p "infrastructure/ray"
cat > "infrastructure/ray/.gitkeep" <<'__EOF__'
__EOF__

mkdir -p "infrastructure/redis"
cat > "infrastructure/redis/.gitkeep" <<'__EOF__'
__EOF__

mkdir -p "scripts"
cat > "scripts/migrate.sh" <<'__EOF__'
#!/usr/bin/env bash
# Usage: PSQL_URL=postgresql://... scripts/migrate.sh  (run once, on a new database)
set -euo pipefail
cd "$(dirname "$0")/.."
for f in database/migrations/*.sql database/policies/*.sql; do psql "$PSQL_URL" -v ON_ERROR_STOP=1 -1 -f "$f"; done
__EOF__

mkdir -p "shared/api-types"
cat > "shared/api-types/.gitkeep" <<'__EOF__'
__EOF__

mkdir -p "shared/contracts"
cat > "shared/contracts/.gitkeep" <<'__EOF__'
__EOF__

mkdir -p "shared/event-schemas"
cat > "shared/event-schemas/simulation-progress.json" <<'__EOF__'
{"$schema":"https://json-schema.org/draft/2020-12/schema","title":"SimulationProgress","type":"object","required":["simulation_id","tick"],"properties":{"simulation_id":{"type":"string","format":"uuid"},"tick":{"type":"integer","minimum":0}}}
__EOF__

chmod +x scripts/migrate.sh
git init -q
echo "Repo created in $ROOT. Next: see README.md"
