import pandas as pd
from typing import Optional
from src.triage import TicketTriager

class ClassificationPipeline:
    def __init__(self, confidence_threshold: float = 0.75):
        self.triager = TicketTriager(confidence_threshold=confidence_threshold)

    def process_csv(self, input_csv: str, output_csv: Optional[str] = None) -> pd.DataFrame:
        """
        Reads a CSV containing 'ticket_id' and 'ticket_text',
        processes it through the triage system, and returns/saves the results.
        """
        print(f"Loading data from {input_csv}...")
        df = pd.read_csv(input_csv)
        
        if 'ticket_id' not in df.columns or 'ticket_text' not in df.columns:
            raise ValueError("CSV must contain 'ticket_id' and 'ticket_text' columns")

        # Sanitize missing/NaN values from empty rows in CSV to prevent float errors
        df['ticket_id'] = df['ticket_id'].astype(str)
        df['ticket_text'] = df['ticket_text'].fillna("").astype(str)

        results = []
        total = len(df)
        
        print(f"Processing {total} tickets...")
        for idx, row in df.iterrows():
            print(f"  [{idx+1}/{total}] Classifying ticket {row['ticket_id']}...")
            classification = self.triager.classify_ticket(
                ticket_id=row['ticket_id'], 
                ticket_text=row['ticket_text']
            )
            
            # --- Step 4: Reply Generation ---
            if not classification.escalation_flag and classification.category in ["Billing & Refunds", "Content Access Issues"]:
                print(f"    -> Generating draft reply for {classification.category}...")
                reply = self.triager.generate_reply(
                    category=classification.category, 
                    ticket_text=row['ticket_text']
                )
                classification.draft_reply = reply

            results.append(classification.model_dump())

        results_df = pd.DataFrame(results)
        
        # Merge results with original data
        final_df = pd.merge(df, results_df, on='ticket_id', how='left')

        if output_csv:
            final_df.to_csv(output_csv, index=False, encoding="utf-8-sig")
            print(f"Results saved to {output_csv}")

        return final_df
