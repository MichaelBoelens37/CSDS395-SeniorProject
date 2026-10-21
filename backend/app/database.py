from sqlalchemy import create_engine, URL
from sqlalchemy.orm import Session, DeclarativeBase

from app.config import get_settings

settings = get_settings()

url = URL.create(
    drivername="postgresql+psycopg2",
    username=settings.db_user,
    password=settings.db_password,
    host=settings.db_host,
    port=settings.db_port,
    database=settings.db_name
)

engine = create_engine(
    url,
    pool_pre_ping=True,
    pool_size=2,
    max_overflow=0,
    connect_args={
        "sslmode": "require",
        "connect_timeout": 15
    }
)

class Base(DeclarativeBase):
    pass

def get_db():
    with Session(engine) as session:
        yield session