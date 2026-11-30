## Database setup

We use PostgreSQL hosted on Supabase (host can be edited later).

1. Activate your backend virtual environment.
2. Install dependencies:

   ```powershell
   python -m pip install -r requirements.txt
   ```

3. Copy the example configuration:

   ```powershell
   Copy-Item .env.example .env
   ```

4. Obtain the development database credentials from the Google Drive and
   fill in `.env`.

Run all commands above from `backend/`.

### Database migrations

Alembic tracks database schema changes. Its configuration and migrations
are already included in the repository; do not run `alembic init` again.

Check the connected database's migration version:

```powershell
python -m alembic current
```

For our shared development database, coordinate schema changes with the
team. A migration only needs to be applied once per database.

After changing table models in database.py, generate and review a migration:

```powershell
python -m alembic revision --autogenerate -m "Describe the change"
```

Apply pending migrations:

```powershell
python -m alembic upgrade head
```

Commit the model changes and generated migration together.