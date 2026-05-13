import os
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix
import warnings
from src.pipeline import ClassificationPipeline
warnings.filterwarnings('ignore')

def create_eval_data():
    """Creates a small manually labeled dataset for evaluation."""
    os.makedirs('data', exist_ok=True)
    eval_data = [
        {"ticket_id": "E-01", "ticket_text": "I want my money back, I was double charged.", "true_category": "Billing & Refunds", "true_escalation": False},
        {"ticket_id": "E-02", "ticket_text": "I will sue you for stealing my money!", "true_category": "Billing & Refunds", "true_escalation": True},
        {"ticket_id": "E-03", "ticket_text": "I forgot my password and can't login.", "true_category": "Account Problems", "true_escalation": False},
        {"ticket_id": "E-04", "ticket_text": "The movie keeps buffering and won't load.", "true_category": "Content Access Issues", "true_escalation": False},
        {"ticket_id": "E-05", "ticket_text": "You guys are complete idiots.", "true_category": "Abuse/Sensitive", "true_escalation": True},
    ]
    df = pd.DataFrame(eval_data)
    df.to_csv('data/eval_dataset.csv', index=False)
    print("Created evaluation dataset at data/eval_dataset.csv")

def explain_common_failure_cases():
    print("\n--- Common System Failure Cases ---")
    print("1. Ambiguous phrasing: Tickets containing multiple issues (e.g., 'I was charged twice and the video doesn't work'). The LLM is forced to pick one category, impacting accuracy.")
    print("2. False Positive Escalations: Users using strong language out of frustration (e.g., 'This bug is stupid') may trigger the abusive rule-based escalation even if they just need standard technical support.")
    print("3. Misclassifications (Content vs. Technical): 'Content Access Issues' and 'Technical Bugs' can be inherently similar depending on if the issue is with the user's account permissions or a system outage.")

def run_evaluation():
    print("Initializing Evaluation...")
    
    # 1. Create Data
    create_eval_data()
    
    # 2. Run Pipeline against eval data
    pipeline = ClassificationPipeline()
    results_df = pipeline.process_csv("data/eval_dataset.csv")
    
    # 3. Calculate Metrics
    print("\n--- Evaluation Metrics ---")
    
    # Category Accuracy
    y_true_cat = results_df['true_category']
    y_pred_cat = results_df['category']
    acc = accuracy_score(y_true_cat, y_pred_cat)
    print(f"Category Accuracy: {acc:.2f}")
    
    # Escalation Precision/Recall
    y_true_esc = results_df['true_escalation'].astype(bool)
    y_pred_esc = results_df['escalation_flag'].astype(bool)
    
    precision = precision_score(y_true_esc, y_pred_esc, zero_division=0)
    recall = recall_score(y_true_esc, y_pred_esc, zero_division=0)
    print(f"Escalation Precision: {precision:.2f}")
    print(f"Escalation Recall:    {recall:.2f}")
    
    # Confusion Matrix
    print("\n--- Category Confusion Matrix ---")
    labels = sorted(list(set(y_true_cat) | set(y_pred_cat)))
    cm = confusion_matrix(y_true_cat, y_pred_cat, labels=labels)
    cm_df = pd.DataFrame(cm, index=labels, columns=labels)
    print(cm_df)
    
    # 4. Explain Failures
    explain_common_failure_cases()

if __name__ == "__main__":
    # Uncomment the run_evaluation call when API is active
    # run_evaluation()
    print("Evaluation module loaded. Uncomment 'run_evaluation()' to execute against OpenAI API.")
