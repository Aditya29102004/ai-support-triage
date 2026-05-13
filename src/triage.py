import json
import re
import time
from typing import Tuple
from openai import OpenAI
from src.config import config
from src.models import TicketClassification

class TicketTriager:
    def __init__(self, confidence_threshold: float = 0.75):
        self.client = OpenAI(api_key=config.OPENAI_API_KEY)
        self.model = config.MODEL_NAME
        self.confidence_threshold = confidence_threshold

        # Hybrid Rule-Based Escalation Keywords
        self.escalation_keywords = [
            "lawsuit", "sue", "lawyer", "attorney", "legal action",
            "fraud", "scam", "stolen card", "unauthorized charge", "chargeback",
            "idiot", "stupid", "hate", "terrible company", "harassment", "abuse"
        ]
        
        # Multi-issue logic keywords
        self.billing_keywords = ["refund", "paid", "charged", "subscription", "money", "payment"]
        self.tech_keywords = ["crash", "bug", "buffering", "lagging", "app", "error", "startup"]
        self.account_keywords = ["login", "password", "account", "otp", "reset"]

    def _rule_based_escalation(self, text: str) -> Tuple[bool, str]:
        """Checks for keyword-based escalation triggers and multi-issue combinations."""
        text_lower = text.lower()
        
        # 1. Safer regex boundary matching to prevent false positives like "sue" matching "issue"
        for keyword in self.escalation_keywords:
            if re.search(rf'\b{re.escape(keyword)}\b', text_lower):
                return True, f"Rule match: '{keyword}'"
                
        # 2. Multi-issue escalation logic
        issue_types = 0
        if any(re.search(rf'\b{re.escape(k)}\b', text_lower) for k in self.billing_keywords): issue_types += 1
        if any(re.search(rf'\b{re.escape(k)}\b', text_lower) for k in self.tech_keywords): issue_types += 1
        if any(re.search(rf'\b{re.escape(k)}\b', text_lower) for k in self.account_keywords): issue_types += 1
        
        if issue_types > 1:
            return True, "Multiple issue types detected"
            
        return False, ""

    def classify_ticket(self, ticket_id: str, ticket_text: str) -> TicketClassification:
        start_time = time.time()
        
        system_prompt = """
        You are an expert customer support classification AI. 
        Analyze the given ticket text and classify it into EXACTLY ONE of the following categories:
        - Billing & Refunds
        - Content Access Issues
        - Technical Bugs
        - Account Problems
        - General Feedback
        - Abuse/Sensitive
        
        Also provide a confidence score (float between 0.0 and 1.0) and brief reasoning for the category.
        Respond ONLY with a JSON object containing: 'category', 'confidence_score', and 'reasoning'.
        """

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                response_format={ "type": "json_object" },
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": f"Ticket Text: {ticket_text}"}
                ],
                temperature=0.0
            )

            result_dict = json.loads(response.choices[0].message.content)
            category = result_dict.get("category", "Unknown")
            # Ensure confidence is a float
            confidence = float(result_dict.get("confidence_score", 0.0))
            reasoning = result_dict.get("reasoning", "No reasoning provided.")
            
        except Exception as e:
            category = "Unknown"
            confidence = 0.0
            reasoning = f"API Error: {str(e)}"

        # --- Escalation Logic ---
        escalation_flag = False
        escalation_reasons = []

        # 1. Rule-based checks (abusive, legal, fraud, multi-issue)
        rule_flag, rule_reason = self._rule_based_escalation(ticket_text)
        if rule_flag:
            escalation_flag = True
            escalation_reasons.append(rule_reason)

        # 2. Confidence score threshold (ambiguous tickets)
        if confidence < self.confidence_threshold:
            escalation_flag = True
            escalation_reasons.append(f"Low confidence ({confidence})")

        # 3. LLM-based category checks
        if category == "Abuse/Sensitive":
            escalation_flag = True
            escalation_reasons.append("Category flagged as Abuse/Sensitive")

        end_time = time.time()
        processing_time_ms = round((end_time - start_time) * 1000, 2)

        return TicketClassification(
            ticket_id=str(ticket_id),
            category=category,
            confidence_score=confidence,
            reasoning=reasoning,
            escalation_flag=escalation_flag,
            escalation_reason="; ".join(escalation_reasons) if escalation_flag else "None",
            draft_reply=None,
            processing_time_ms=processing_time_ms
        )

    def generate_reply(self, category: str, ticket_text: str) -> str:
        """Generates a concise, empathetic draft reply for specific categories."""
        if category not in ["Billing & Refunds", "Content Access Issues"]:
            return ""

        system_prompt = f"""
        You are a professional customer support agent.
        Generate a concise, empathetic support reply for a customer experiencing a '{category}' issue.
        
        Rules:
        - sound natural and human
        - avoid robotic placeholders
        - only use placeholders if absolutely necessary
        - maximum 50-80 words
        - do not overpromise
        - avoid excessive apology language
        - professional tone
        
        Good example tone: "Sorry about the duplicate charge. I understand how frustrating that can be. Our billing team is reviewing the issue and will help resolve it as quickly as possible."
        
        Do not include subject lines or internal notes, just the reply body.
        """

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": f"Customer Ticket:\n{ticket_text}"}
                ],
                temperature=0.4
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            return f"[Failed to generate reply: {str(e)}]"
