from sqlalchemy import create_engine, Column, Integer, Text, DateTime, func
from sqlalchemy.orm import declarative_base, sessionmaker
from sqlalchemy.pool import QueuePool
from project_paths import NUTRITION_DB_PATH

DB_URL = f'sqlite:///{NUTRITION_DB_PATH.as_posix()}'
engine = create_engine(
    DB_URL,
    connect_args={'check_same_thread': False},
    poolclass=QueuePool,
    pool_size=5, max_overflow=10, pool_timeout=30,
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

class InferenceLog(Base):
    __tablename__ = 'inference_log'
    id                = Column(Integer, primary_key=True)
    request_id        = Column(Text, unique=True, nullable=False)
    detected_foods    = Column(Text)
    yolo_confs        = Column(Text)
    rag_context       = Column(Text)
    llm_prompt        = Column(Text)
    llm_response      = Column(Text)
    yolo_ms           = Column(Integer)
    embed_ms          = Column(Integer)
    faiss_ms          = Column(Integer)
    sql_ms            = Column(Integer)
    llm_ms            = Column(Integer)
    total_ms          = Column(Integer)
    prompt_tokens     = Column(Integer)
    completion_tokens = Column(Integer)
    yolo_model_sha    = Column(Text)
    ollama_model      = Column(Text)
    bge_revision      = Column(Text)
    api_version       = Column(Text)
    degraded          = Column(Integer, default=0)
    error_message     = Column(Text)
    created_at        = Column(DateTime, server_default=func.now())

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
