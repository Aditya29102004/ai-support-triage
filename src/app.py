import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import pandas as pd
import uuid
from src.triage import TicketTriager
from src.pipeline import ClassificationPipeline

# Configure Streamlit page
st.set_page_config(page_title="AI Ticket Triage", page_icon="🎫", layout="wide")

st.title("🎫 AI Support Ticket Triage")
st.markdown("Test the classification and escalation pipeline using the OpenAI API.")

# Initialize Triager
def get_triager():
    return TicketTriager(confidence_threshold=0.75)

try:
    triager = get_triager()
except Exception as e:
    st.error(f"Failed to initialize Triager. Please check your .env file and API key. Error: {e}")
    st.stop()

tab1, tab2 = st.tabs(["Single Ticket Testing", "Batch CSV Processing"])

with tab1:
    st.header("Test a Single Ticket")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        ticket_subject = st.text_input("Subject (Optional)", value="")
        ticket_text = st.text_area("Ticket Description", height=200, placeholder="E.g., I was charged twice for my subscription this month!")
        
        if st.button("Run Triage", type="primary"):
            if not ticket_text.strip():
                st.warning("Please enter a ticket description.")
            else:
                with st.spinner("Analyzing ticket..."):
                    # Combine subject and description if subject exists
                    full_text = f"Subject: {ticket_subject}\n\n{ticket_text}" if ticket_subject else ticket_text
                    
                    # 1. Classify
                    result = triager.classify_ticket(ticket_id="TEST-01", ticket_text=full_text)
                    
                    # 2. Generate Reply (if applicable)
                    if not result.escalation_flag and result.category in ["Billing & Refunds", "Content Access Issues"]:
                        reply = triager.generate_reply(result.category, full_text)
                        result.draft_reply = reply
                    
                    # Display Results
                    with col2:
                        st.subheader("Triage Results")
                        
                        # Category & Confidence
                        st.metric(label="Category", value=result.category, delta=f"{result.confidence_score * 100:.1f}% Confidence", delta_color="normal")
                        
                        # Reasoning
                        st.markdown("**Reasoning:**")
                        st.info(result.reasoning)
                        
                        # Escalation
                        if result.escalation_flag:
                            st.error(f"🚨 **ESCALATED**: {result.escalation_reason}")
                        else:
                            st.success("✅ Standard Handling (No Escalation)")
                            
                        # Draft Reply
                        if result.draft_reply:
                            st.markdown("**Drafted Reply:**")
                            st.text_area("Reply", value=result.draft_reply, height=150, disabled=True)

with tab2:
    st.header("Batch Process a CSV")
    
    st.markdown("Upload a CSV containing `ticket_id` and `ticket_text` columns. We will run it through the pipeline.")
    
    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])
    
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.write("Preview of Uploaded Data:")
        st.dataframe(df.head())
        
        if st.button("Run Batch Pipeline", type="primary"):
            with st.spinner("Processing tickets through AI Pipeline..."):
                # Save temp file for pipeline to read
                temp_input = f"data/temp_{uuid.uuid4().hex}.csv"
                df.to_csv(temp_input, index=False)
                
                try:
                    pipeline = ClassificationPipeline(confidence_threshold=0.75)
                    results_df = pipeline.process_csv(temp_input)
                    
                    st.success("Batch processing complete!")
                    
                    # Display Results
                    st.dataframe(results_df)
                    
                    # Provide Download link
                    csv = results_df.to_csv(index=False, encoding="utf-8-sig").encode('utf-8')
                    st.download_button(
                        label="Download Results CSV",
                        data=csv,
                        file_name='classified_tickets.csv',
                        mime='text/csv',
                    )
                except Exception as e:
                    st.error(f"An error occurred during batch processing: {e}")
                finally:
                    # Cleanup
                    if os.path.exists(temp_input):
                        os.remove(temp_input)
