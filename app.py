import streamlit as st

from guards import guard
from mock_llm import FALLBACK, REFUSAL
from rag import load_data, build_chunks, answer_question


# Load and build the knowledge base once per Streamlit session cache.
@st.cache_resource
def get_knowledge_base():
    articles, _ = load_data()
    chunks = build_chunks(articles, strategy="article")
    return chunks


def main():
    st.set_page_config(
        page_title="Airtel Care Desk",
        page_icon="📞",
        layout="centered",
    )

    st.title("Airtel Care and Retention Desk")

    # Initialize conversation history.
    if "history" not in st.session_state:
        st.session_state.history = []

    # Load the selected retrieval configuration.
    chunks = get_knowledge_base()

    st.text_input(
        "Ask the care desk",
        key="question",
    )

    if st.button("Ask", key="ask"):
        question = st.session_state.question
        decision = guard(question)

        if decision != "allow":
            outcome = f"Blocked: {decision}"
            st.warning(outcome)

        else:
            config = {
                "strategy": "article",
                "k": 3,
                "threshold": 0.30,
            }

            try:
                answer, _ = answer_question(
                    question,
                    chunks,
                    config["strategy"],
                    config["k"],
                    config["threshold"],
                )

                if answer in (FALLBACK, REFUSAL):
                    outcome = answer
                    st.error(answer)
                else:
                    outcome = answer
                    st.success(answer)

            except Exception as exc:
                outcome = f"Error: {exc}"
                st.error(outcome)

        # Record every question and its outcome.
        st.session_state.history.append({
            "question": question,
            "outcome": outcome,
        })

    # Display conversation history in the sidebar.
    st.sidebar.title("Conversation history")

    for item in st.session_state.history:
        st.sidebar.markdown(f"**Question:** {item['question']}")
        st.sidebar.markdown(f"**Outcome:** {item['outcome']}")
        st.sidebar.divider()


if __name__ == "__main__":
    main()