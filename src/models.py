from pydantic import BaseModel
from typing import Optional

class TicketClassification(BaseModel):
    ticket_id: str
    category: str
    confidence_score: float
    reasoning: str
    escalation_flag: bool
    escalation_reason: str
    draft_reply: Optional[str] = None
    processing_time_ms: float = 0.0
