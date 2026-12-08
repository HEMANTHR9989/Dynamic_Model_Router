"""Confidence-gated local classifier with an LLM label fallback."""

import streamlit as st

from classifier.router import route_prompt
from classifier.router_stats import read_counts
from models import confidence_threshold, generate_response


st.set_page_config(page_title="Prompt Model Router", page_icon="🧭", layout="centered")
st.title("Prompt Model Router")
st.caption(
    "A local classifier routes confident prompts. Only low-confidence prompts "
    "use the LLM labeler."
)

stats_area = st.empty()


def show_stats() -> None:
    counts = read_counts()
    total = counts["total_requests"]
    llm_share = counts["llm_fallback_attempts"] / total if total else 0.0
    with stats_area.container():
        st.subheader("Router dashboard")
        columns = st.columns(3)
        columns[0].metric("Classifier accepted", counts["classifier_accepted"])
        columns[1].metric("LLM fallback calls", counts["llm_fallback_attempts"])
        columns[2].metric("LLM fallback share", f"{llm_share:.1%}")
        st.caption(
            f"Valid LLM labels saved: {counts['llm_valid_labels']} · "
            f"Medium defaults after labeler failures: {counts['medium_defaults']} · "
            f"Confidence threshold: {confidence_threshold:.2f}"
        )


show_stats()
st.divider()

prompt = st.text_area("Prompt", height=150, placeholder="Enter a prompt…")

if st.button("Submit", type="primary", use_container_width=True):
    if not prompt.strip():
        st.warning("Enter a prompt first.")
    else:
        clean_prompt = prompt.strip()
        try:
            with st.spinner("Classifying and routing your prompt…"):
                decision = route_prompt(clean_prompt)
            show_stats()

            st.subheader("Routing decision")
            st.metric("Final tier", decision.tier.value)
            st.caption(f"Label source: {decision.source}")
            st.caption(
                f"Classifier proposed {decision.classifier_label} with confidence "
                f"{decision.confidence:.1%}."
            )
            st.caption(f"Answer model: {decision.answer_model}")
            if decision.label_saved:
                st.caption("The valid LLM label was saved for future retraining.")
            elif decision.llm_attempted and not decision.llm_valid:
                st.caption("The labeler failed or returned an invalid label; medium was used and nothing was saved.")
            elif decision.llm_valid and not decision.label_saved:
                st.warning("The valid LLM label was used but could not be saved to the training CSV.")

            with st.spinner(f"Generating response with {decision.answer_model}…"):
                answer = generate_response(clean_prompt, decision.answer_model)

            st.subheader("Response")
            st.markdown(answer)
        except Exception as exc:
            st.error(f"Could not process the prompt: {exc}")
