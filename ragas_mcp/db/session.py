from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from ragas_mcp.db.models import Base


def make_session_factory(db_path: str) -> sessionmaker[Session]:
    engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine, expire_on_commit=False)
