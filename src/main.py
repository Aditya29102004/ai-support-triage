import os
from src.pipeline import ClassificationPipeline

def create_sample_data():
    """Creates a sample CSV file to test the pipeline."""
    import pandas as pd
    os.makedirs('data', exist_ok=True)
    sample_data = [
        {"ticket_id": "T-101", "ticket_text": "I was overcharged for my subscription this month. Please refund me!"},
        {"ticket_id": "T-102", "ticket_text": "I'm going to sue you if my account isn't restored immediately. My lawyer is waiting."},
        {"ticket_id": "T-103", "ticket_text": "The video player keeps buffering when I try to watch the new series."},
        {"ticket_id": "T-104", "ticket_text": "I forgot my password and the reset link isn't working."},
        {"ticket_id": "T-105", "ticket_text": "Just wanted to say I love the new dark mode feature!"},
        {"ticket_id": "T-106", "ticket_text": "There is an unauthorized charge of $500 on my stolen card. Fraud!!"}
    ]
    df = pd.DataFrame(sample_data)
    df.to_csv('data/sample_tickets.csv', index=False)
    print("Created sample data at data/sample_tickets.csv")

def main():
    print("Initializing AI Support Ticket Pipeline...")
    
    # 1. Create dummy data
    create_sample_data()
    
    # 2. Initialize pipeline
    # pipeline = ClassificationPipeline(confidence_threshold=0.75)
    
    # 3. Process CSV (Uncomment to run against OpenAI)
    # try:
    #     final_df = pipeline.process_csv(
    #         input_csv='data/sample_tickets.csv',
    #         output_csv='data/classified_tickets.csv'
    #     )
    #     print("\nSample Results:")
    #     print(final_df[['ticket_id', 'category', 'escalation_flag']].head(10))
    # except Exception as e:
    #     print(f"Pipeline error: {e}")
        
    print("Pipeline ready. Uncomment the execution code in main.py to run.")

if __name__ == "__main__":
    main()
