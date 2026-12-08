# HEITS AI Voice Assistant — FastAPI + PostgreSQL Backend

Modular FastAPI backend with SQLAlchemy 2.x, Psycopg 3, Alembic migrations, Customer & Conversation CRUD APIs, and CORS configured for the React + Vite frontend (`http://localhost:5173`).

## Folder Structure

```text
backend/
  alembic/
    versions/
      0001_initial_schema.py
    env.py
    script.py.mako
  app/
    api/
      routes/
        analytics.py
        conversations.py
        customers.py
        dashboard.py
        health.py
        knowledge.py
        settings.py
      router.py
    core/
      config.py
      database.py
      exceptions.py
    models/
      application_setting.py
      base.py
      conversation.py
      conversation_message.py
      conversation_summary.py
      customer.py
      document_chunk.py
      knowledge_document.py
    repositories/
      base.py
      conversation_repository.py
      customer_repository.py
    schemas/
    services/
      conversation_service.py
      customer_service.py
      health_service.py
    main.py
  tests/
    test_api.py
    test_database_crud.py
  .env.example
  alembic.ini
  requirements.txt
```

## Windows PowerShell Setup Commands

### 1. Install Dependencies
```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Start PostgreSQL (Local Cluster)
If PostgreSQL is not running after a reboot, start it from `backend/`:
```powershell
.\start_postgres.ps1
# To stop it later:
.\stop_postgres.ps1
```

If setting up a fresh database manually using `psql`:
```powershell
psql -U postgres -h localhost -c "CREATE DATABASE heits_voice_db;"
```

### 3. Configure Environment Variables (`backend/.env`)
```powershell
Copy-Item .env.example .env
```
Edit `backend\.env` and set your real `DATABASE_URL` and `SECRET_KEY`:
```env
DATABASE_URL=postgresql+psycopg://postgres:YOUR_POSTGRES_PASSWORD@localhost:5432/heits_voice_db
SECRET_KEY=your-strong-random-secret-key
CORS_ORIGINS=http://localhost:5173
```

### 4. Run Alembic Database Migrations
```powershell
cd backend
python -m alembic upgrade head
```
(To inspect SQL without applying to a database: `python -m alembic upgrade head --sql`)

### 5. Start the FastAPI Server
```powershell
cd backend
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```
- Swagger UI: `http://127.0.0.1:8000/docs`
- Health Check: `http://127.0.0.1:8000/api/v1/health`

### 6. Run Tests
```powershell
cd backend
python -m pytest -v
```
To also run live PostgreSQL integration tests against a configured PostgreSQL test database:
```powershell
$env:TEST_POSTGRES_URL="postgresql+psycopg://postgres:YOUR_POSTGRES_PASSWORD@localhost:5432/heits_voice_test"
python -m pytest -v
```
