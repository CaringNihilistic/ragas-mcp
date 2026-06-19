import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from ragas_mcp.db.models import Base
from ragas_mcp.db.repository import ensure_metric_defs
from ragas_mcp.evaluation.metrics import METRIC_REGISTRY


@pytest.fixture
def db_session():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    with factory() as session:
        ensure_metric_defs(session, METRIC_REGISTRY)
        yield session
