# Python / FastAPI Style Guide

This guide sets the conventions for this project. The goal is code that reads the same whoever wrote it, is easy to review, and makes mistakes hard to make.

When this guide is silent, follow [PEP 8](https://peps.python.org/pep-0008/) and the [FastAPI docs](https://fastapi.tiangolo.com/). When the tooling and this guide disagree, the tooling wins. Fix the guide.

---

## Table of contents

1. [Principles](#1-principles)
2. [Tooling](#2-tooling)
3. [Project layout](#3-project-layout)
4. [Naming](#4-naming)
5. [Formatting and imports](#5-formatting-and-imports)
6. [Type hints](#6-type-hints)
7. [FastAPI conventions](#7-fastapi-conventions)
8. [Pydantic schemas](#8-pydantic-schemas)
9. [Configuration](#9-configuration)
10. [Database access](#10-database-access)
11. [Error handling](#11-error-handling)
12. [Logging](#12-logging)
13. [Security](#13-security)
14. [Testing](#14-testing)
15. [Docstrings and comments](#15-docstrings-and-comments)
16. [API design](#16-api-design)
17. [Git and pull requests](#17-git-and-pull-requests)

---

## 1. Principles

- **Explicit over clever.** Pick the boring solution that a new teammate understands on first read.
- **Thin routes, fat services.** Route handlers deal with HTTP. Business logic lives in services that know nothing about HTTP.
- **Types are documentation.** Everything public is typed, and the type checker runs in CI.
- **Validate at the edges.** Data is validated once, when it enters (Pydantic) and trusted inside.
- **One way to do things.** If a pattern exists in the codebase, reuse it rather than inventing a second one.

---

## 2. Tooling

| Purpose | Tool |
|---|---|
| Python version | 3.12+ |
| Dependency & env management | [uv](https://docs.astral.sh/uv/) |
| Formatting | `ruff format` |
| Linting & import sorting | `ruff check` |
| Type checking | `mypy --strict` (with the Pydantic plugin) |
| Tests | `pytest`, `pytest-asyncio`, `httpx` |
| Git hooks | `pre-commit` |

All configuration lives in `pyproject.toml`:

```toml
[tool.ruff]
line-length = 88
target-version = "py312"

[tool.ruff.lint]
select = [
    "E", "W",   # pycodestyle
    "F",        # pyflakes
    "I",        # isort
    "N",        # pep8-naming
    "B",        # bugbear
    "UP",       # pyupgrade
    "SIM",      # simplify
    "C4",       # comprehensions
    "ASYNC",    # async pitfalls
    "S",        # bandit (security)
    "PT",       # pytest style
    "RUF",      # ruff-specific
]

[tool.ruff.lint.per-file-ignores]
"tests/**" = ["S101"]  # allow assert in tests

[tool.mypy]
strict = true
plugins = ["pydantic.mypy"]

[tool.pytest.ini_options]
asyncio_mode = "auto"
testpaths = ["tests"]
```

Before pushing, this must pass locally:

```bash
uv run ruff format --check .
uv run ruff check .
uv run mypy app
uv run pytest
```

---

## 3. Project layout

Organise by **domain**, not by technical layer. Everything about "users" lives in one package.

```
.
├── app/
│   ├── main.py              # app factory, lifespan, router registration
│   ├── core/
│   │   ├── config.py        # Settings (pydantic-settings)
│   │   ├── db.py            # engine, session factory
│   │   ├── exceptions.py    # base domain exceptions + handlers
│   │   ├── logging.py
│   │   └── security.py
│   ├── users/
│   │   ├── router.py        # HTTP layer only
│   │   ├── schemas.py       # Pydantic request/response models
│   │   ├── models.py        # SQLAlchemy ORM models
│   │   ├── service.py       # business logic
│   │   ├── repository.py    # data access
│   │   ├── dependencies.py  # domain-specific Depends()
│   │   └── exceptions.py    # domain-specific errors
│   └── orders/
│       └── ...
├── migrations/              # Alembic
├── tests/
│   ├── conftest.py
│   ├── users/
│   └── orders/
├── pyproject.toml
└── README.md
```

Rules:

- A domain package may import from `app.core` and from another domain's `service.py` or `schemas.py`. It never imports another domain's `repository.py` or `models.py` directly.
- No circular imports. If two domains need each other, the shared piece moves to `core` or a new domain.
- `tests/` mirrors `app/`.

---

## 4. Naming

| Thing | Style | Example |
|---|---|---|
| Modules, packages | `snake_case` | `order_items.py` |
| Functions, methods, variables | `snake_case` | `get_active_users` |
| Classes | `PascalCase` | `UserService` |
| Constants | `UPPER_SNAKE_CASE` | `MAX_PAGE_SIZE` |
| Type aliases | `PascalCase` | `SessionDep` |
| Private | leading underscore | `_hash_password` |
| URL paths | `kebab-case`, plural nouns | `/order-items` |
| JSON fields | `snake_case` | `created_at` |

Guidelines:

- Functions are verbs: `create_user`, `send_invoice`. Booleans read as questions: `is_active`, `has_access`.
- Avoid abbreviations except universal ones (`id`, `url`, `db`, `http`).
- Don't repeat the module in the name: in `users/service.py`, prefer `create()` on `UserService` over `create_user_in_user_service()`.

---

## 5. Formatting and imports

- `ruff format` is the formatter. Don't hand-format, and don't argue with it.
- Line length is 88.
- Use double quotes. Use f-strings for interpolation (except in logging; see §12).
- Imports are sorted by Ruff into three groups: standard library, third-party, first-party (`app`).
- Use absolute imports: `from app.users.service import UserService`, not `from ..service import UserService`.
- No wildcard imports (`from x import *`).

---

## 6. Type hints

- Every function signature is fully typed, including return types (`-> None` too).
- Use modern syntax: `list[str]`, `dict[str, int]`, `X | None`. Not `List`, `Dict` or `Optional`.
- Prefer `collections.abc` types for parameters (`Sequence`, `Mapping`, `Iterable`) and concrete types for return values.
- Avoid `Any`. If you must use it, leave a comment saying why.
- Use `typing.Annotated` for FastAPI parameters and dependencies (see §7).
- `# type: ignore` must name the error code and have a reason:

```python
result = legacy_call()  # type: ignore[no-untyped-call]  # vendor lib has no stubs
```

---

## 7. FastAPI conventions

### 7.1 App setup

Create the app in `main.py` and use a `lifespan` handler for startup and shutdown. Don't use the deprecated `@app.on_event`.

```python
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.core.config import settings
from app.core.db import engine
from app.core.exceptions import register_exception_handlers
from app.orders.router import router as orders_router
from app.users.router import router as users_router


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    yield
    await engine.dispose()


def create_app() -> FastAPI:
    app = FastAPI(title=settings.app_name, version=settings.version, lifespan=lifespan)
    register_exception_handlers(app)
    app.include_router(users_router, prefix="/api/v1")
    app.include_router(orders_router, prefix="/api/v1")
    return app


app = create_app()
```

### 7.2 Routers

- One `APIRouter` per domain, with a `prefix` and `tags`.
- Route handlers are short: parse input, call a service, return the result. No queries or business rules in the handler.
- Always declare `response_model` (or a return type annotation) and `status_code`.
- Give each route a `summary`, or a docstring that shows up in OpenAPI.

```python
from typing import Annotated

from fastapi import APIRouter, Depends, status

from app.users.dependencies import get_user_service
from app.users.schemas import UserCreate, UserRead
from app.users.service import UserService

router = APIRouter(prefix="/users", tags=["users"])

UserServiceDep = Annotated[UserService, Depends(get_user_service)]


@router.post("", response_model=UserRead, status_code=status.HTTP_201_CREATED)
async def create_user(payload: UserCreate, service: UserServiceDep) -> UserRead:
    """Register a new user."""
    user = await service.create(payload)
    return UserRead.model_validate(user)


@router.get("/{user_id}", response_model=UserRead)
async def get_user(user_id: int, service: UserServiceDep) -> UserRead:
    """Fetch a single user by ID."""
    user = await service.get(user_id)
    return UserRead.model_validate(user)
```

### 7.3 Dependencies

- Always use `Annotated[T, Depends(...)]`, never `param: T = Depends(...)`.
- Define reusable dependency aliases once (`SessionDep`, `CurrentUserDep`) and import them.
- Dependencies that need cleanup use `yield`.
- Use dependencies for cross-cutting concerns: DB sessions, auth, pagination, permissions.

```python
# app/core/db.py
from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import Depends
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.core.config import settings

engine = create_async_engine(str(settings.database_url), pool_pre_ping=True)
SessionLocal = async_sessionmaker(engine, expire_on_commit=False)


async def get_session() -> AsyncIterator[AsyncSession]:
    async with SessionLocal() as session:
        yield session


SessionDep = Annotated[AsyncSession, Depends(get_session)]
```

### 7.4 Async vs sync

- Use `async def` for handlers and dependencies that await I/O (DB, HTTP, cache).
- Never call blocking code (`requests`, `time.sleep`, sync DB drivers, heavy CPU work) inside `async def`. It blocks the whole event loop.
- If you must call blocking code, either make the handler a plain `def` (FastAPI runs it in a threadpool) or use `await anyio.to_thread.run_sync(fn)`.
- Use `httpx.AsyncClient` for outbound HTTP, shared via a dependency or the lifespan, not created per request.

### 7.5 Background work

- `BackgroundTasks` is for short, non-critical, fire-and-forget work (e.g. sending a notification email).
- Anything that must not be lost, takes long, or needs retries goes to a real task queue.

---

## 8. Pydantic schemas

- Use Pydantic v2 APIs: `model_validate`, `model_dump`, `ConfigDict`, `field_validator`, `model_validator`.
- Schemas live in `schemas.py`. **Never return ORM models directly** from routes, and never accept them as input.
- Name schemas by purpose:

| Suffix | Purpose |
|---|---|
| `XBase` | Shared fields (optional, only when it removes real duplication) |
| `XCreate` | Request body for creating |
| `XUpdate` | Request body for partial update (all fields optional) |
| `XRead` | Response body |
| `XFilter` | Query parameters for list endpoints |

```python
from datetime import datetime

from pydantic import BaseModel, ConfigDict, EmailStr, Field


class UserBase(BaseModel):
    email: EmailStr
    full_name: str = Field(min_length=1, max_length=200)


class UserCreate(UserBase):
    password: str = Field(min_length=12)


class UserUpdate(BaseModel):
    full_name: str | None = Field(default=None, min_length=1, max_length=200)


class UserRead(UserBase):
    model_config = ConfigDict(from_attributes=True)

    id: int
    is_active: bool
    created_at: datetime
```

Rules:

- Response schemas never contain secrets (passwords, hashes, tokens, internal flags).
- Put constraints on fields (`Field(min_length=..., ge=...)`) rather than in handlers.
- For partial updates, use `payload.model_dump(exclude_unset=True)`.
- Forbid unknown fields on request bodies where silent ignoring would hide client bugs: `model_config = ConfigDict(extra="forbid")`.

---

## 9. Configuration

- All config comes from environment variables, loaded through a single `pydantic-settings` class.
- No `os.getenv` scattered across the codebase.
- Secrets use `SecretStr` so they don't leak into logs or reprs.
- `.env` is for local development only and is git-ignored. Commit a `.env.example`.

```python
from functools import lru_cache

from pydantic import PostgresDsn, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_name: str = "my-service"
    version: str = "0.1.0"
    environment: str = "local"
    debug: bool = False

    database_url: PostgresDsn
    jwt_secret: SecretStr
    jwt_expire_minutes: int = 30


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
```

---

## 10. Database access

- Use SQLAlchemy 2.0 style (`select()`, `Mapped[...]`, `mapped_column`) with an async driver.
- All schema changes go through Alembic migrations. Never edit a migration that has been merged; add a new one.
- Queries live in `repository.py`. Services call repositories; routes call services.
- Transactions are owned by the service layer: one unit of work per use case, committed once.
- Avoid N+1 queries; use `selectinload` / `joinedload` explicitly.
- Never build SQL with string formatting.

```python
# app/users/models.py
from datetime import datetime

from sqlalchemy import String, func
from sqlalchemy.orm import Mapped, mapped_column

from app.core.db_base import Base


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(primary_key=True)
    email: Mapped[str] = mapped_column(String(320), unique=True, index=True)
    full_name: Mapped[str] = mapped_column(String(200))
    hashed_password: Mapped[str]
    is_active: Mapped[bool] = mapped_column(default=True)
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())
```

```python
# app/users/repository.py
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.users.models import User


class UserRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def get(self, user_id: int) -> User | None:
        return await self._session.get(User, user_id)

    async def get_by_email(self, email: str) -> User | None:
        result = await self._session.execute(select(User).where(User.email == email))
        return result.scalar_one_or_none()

    def add(self, user: User) -> None:
        self._session.add(user)
```

```python
# app/users/service.py
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.security import hash_password
from app.users.exceptions import EmailAlreadyRegistered, UserNotFound
from app.users.models import User
from app.users.repository import UserRepository
from app.users.schemas import UserCreate


class UserService:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session
        self._repo = UserRepository(session)

    async def get(self, user_id: int) -> User:
        user = await self._repo.get(user_id)
        if user is None:
            raise UserNotFound(user_id)
        return user

    async def create(self, payload: UserCreate) -> User:
        if await self._repo.get_by_email(payload.email):
            raise EmailAlreadyRegistered(payload.email)
        user = User(
            email=payload.email,
            full_name=payload.full_name,
            hashed_password=hash_password(payload.password),
        )
        self._repo.add(user)
        await self._session.commit()
        await self._session.refresh(user)
        return user
```

---

## 11. Error handling

- Services raise **domain exceptions**, not `HTTPException`. Services must not know about HTTP.
- A central handler maps domain exceptions to HTTP responses.
- Every error response has the same shape.
- Never return stack traces or internal messages to clients. Log them instead.
- Don't use bare `except:` or `except Exception: pass`. Catch the narrowest exception you can handle.

```python
# app/core/exceptions.py
from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse


class AppError(Exception):
    status_code: int = status.HTTP_400_BAD_REQUEST
    code: str = "bad_request"

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class NotFoundError(AppError):
    status_code = status.HTTP_404_NOT_FOUND
    code = "not_found"


class ConflictError(AppError):
    status_code = status.HTTP_409_CONFLICT
    code = "conflict"


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(AppError)
    async def handle_app_error(request: Request, exc: AppError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": {"code": exc.code, "message": exc.message}},
        )
```

```python
# app/users/exceptions.py
from app.core.exceptions import ConflictError, NotFoundError


class UserNotFound(NotFoundError):
    code = "user_not_found"

    def __init__(self, user_id: int) -> None:
        super().__init__(f"User {user_id} not found")


class EmailAlreadyRegistered(ConflictError):
    code = "email_already_registered"

    def __init__(self, email: str) -> None:
        super().__init__("Email is already registered")
```

Standard error body:

```json
{
  "error": {
    "code": "user_not_found",
    "message": "User 42 not found"
  }
}
```

---

## 12. Logging

- Use the standard `logging` module (or `structlog`), configured once in `app/core/logging.py`.
- Get loggers per module: `logger = logging.getLogger(__name__)`.
- No `print()` in application code.
- Use lazy formatting so messages are only built when emitted: `logger.info("Created user %s", user.id)`, not f-strings.
- Log in JSON in deployed environments; human-readable locally.
- Include a request ID in every log line (via middleware + `contextvars`).
- **Never log** passwords, tokens, full card numbers, or other personal data beyond what's needed.

| Level | Use for |
|---|---|
| `DEBUG` | Detail useful only when diagnosing |
| `INFO` | Normal, notable events (startup, user created) |
| `WARNING` | Unexpected but handled (retry, deprecated usage) |
| `ERROR` | A request or job failed |
| `CRITICAL` | The service can't function |

Use `logger.exception(...)` inside `except` blocks to include the traceback.

---

## 13. Security

- Hash passwords with a modern algorithm (argon2 or bcrypt) via a maintained library. Never roll your own crypto.
- Auth is a dependency (`CurrentUserDep`), applied per route or per router. Endpoints are private unless explicitly made public.
- Check authorization (can *this* user do *this* to *this* resource?) in the service layer, not only authentication.
- Configure CORS with an explicit list of origins. No `allow_origins=["*"]` together with credentials.
- Set request size limits and use pagination limits to avoid unbounded queries.
- Secrets never go in code, logs, or git history.
- Keep dependencies updated and scanned (e.g. `pip-audit` or Dependabot) in CI.
- Disable or protect `/docs` and `/redoc` in production if the API isn't public.

---

## 14. Testing

- Tests use `pytest` with async tests run by `pytest-asyncio`.
- Test through the HTTP API with `httpx.AsyncClient` for routes; test services directly for business rules.
- Override dependencies with `app.dependency_overrides`, not monkeypatching.
- Each test is independent: use a transaction that rolls back, or a fresh test database.
- Name tests `test_<unit>_<scenario>_<expected>`.
- New features and bug fixes come with tests. A bug fix includes a test that fails without the fix.
- Aim for meaningful coverage of services and error paths, not a coverage number for its own sake.

```python
# tests/conftest.py
from collections.abc import AsyncIterator

import pytest
from httpx import ASGITransport, AsyncClient

from app.main import app


@pytest.fixture
async def client() -> AsyncIterator[AsyncClient]:
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac
    app.dependency_overrides.clear()
```

```python
# tests/users/test_router.py
from httpx import AsyncClient


async def test_create_user_valid_payload_returns_201(client: AsyncClient) -> None:
    response = await client.post(
        "/api/v1/users",
        json={"email": "ada@example.com", "full_name": "Ada", "password": "a-long-password"},
    )

    assert response.status_code == 201
    body = response.json()
    assert body["email"] == "ada@example.com"
    assert "password" not in body
    assert "hashed_password" not in body


async def test_get_user_unknown_id_returns_404(client: AsyncClient) -> None:
    response = await client.get("/api/v1/users/999999")

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "user_not_found"
```

---

## 15. Docstrings and comments

- Use Google-style docstrings for public modules, classes and functions whose purpose isn't obvious from the name and types.
- Route handler docstrings become the OpenAPI description, so write them for API consumers.
- Comments explain **why**, not what. If the code needs a comment to explain what it does, try renaming or splitting it first.
- `TODO` comments include an owner or ticket: `# TODO(PROJ-123): remove after v2 migration`.

```python
def calculate_discount(order_total: Decimal, loyalty_years: int) -> Decimal:
    """Return the discount for an order.

    Args:
        order_total: Order amount before discounts.
        loyalty_years: Full years the customer has been active.

    Returns:
        Discount amount, never more than 20% of the total.
    """
```

---

## 16. API design

- **Resources are plural nouns**: `/users`, `/users/{user_id}/orders`. No verbs in paths (`/getUsers`, `/createOrder`).
- **Methods carry meaning**:

| Method | Use | Success code |
|---|---|---|
| `GET` | Read | `200` |
| `POST` | Create | `201` (+ `Location` header where useful) |
| `PUT` | Full replace | `200` |
| `PATCH` | Partial update | `200` |
| `DELETE` | Delete | `204` |

- **Versioning** is in the path: `/api/v1/...`. Breaking changes require a new version.
- **Pagination** on every list endpoint, with a server-enforced maximum page size. Use a consistent envelope:

```json
{
  "items": [],
  "total": 0,
  "limit": 50,
  "offset": 0
}
```

- **Filtering and sorting** via query parameters: `?status=active&sort=-created_at`.
- **Timestamps** are ISO 8601 in UTC (`2026-12-12T09:04:00Z`). Store timezone-aware datetimes.
- **IDs** in URLs are opaque to clients; don't expose internal meaning.
- Use the correct status codes for errors: `400` malformed, `401` unauthenticated, `403` forbidden, `404` not found, `409` conflict, `422` validation (FastAPI default).

---

## 17. Git and pull requests

### Branches

`<type>/<short-description>`, e.g. `feat/user-registration`, `fix/order-total-rounding`.

### Commits

Follow [Conventional Commits](https://www.conventionalcommits.org/):

```
feat(users): add email verification endpoint
fix(orders): round totals to 2 decimals before tax
refactor(core): extract session dependency
test(users): cover duplicate email registration
docs: update local setup in README
chore(deps): bump fastapi
```

### Pull requests

- Keep PRs small and focused: one logical change.
- The description says **what** changed and **why**, and how it was tested.
- CI must be green before review.

### Review checklist

- [ ] Ruff, mypy and tests pass
- [ ] Business logic is in services, not route handlers
- [ ] Request/response use Pydantic schemas; no ORM models leak out
- [ ] No blocking calls inside `async def`
- [ ] Errors raise domain exceptions with the standard error shape
- [ ] New endpoints have auth, `response_model`, status codes and docs
- [ ] DB changes come with an Alembic migration
- [ ] Tests cover the happy path and the main error paths
- [ ] No secrets, personal data or debug prints in code or logs
