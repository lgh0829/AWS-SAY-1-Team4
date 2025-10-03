from sqlalchemy import Column, String, JSON, Text, DateTime
from datetime import datetime
from .database import Base

class Analysis(Base):
    __tablename__ = "analysis"

    study_uid = Column(String, primary_key=True, index=True)
    study_id = Column(String, index=True)
    content = Column(Text)
    analysis_metadata = Column(JSON)
    report_result = Column(JSON)
    created_at = Column(DateTime, default=datetime.utcnow)
    
    def to_dict(self):
        return {
            "study_uid": self.study_uid,
            "study_id": self.study_id,
            "content": self.content,
            "metadata": self.analysis_metadata,
            "report_result": self.report_result,
            "created_at": self.created_at.strftime("%Y-%m-%d %H:%M:%S") if self.created_at else None
        }
