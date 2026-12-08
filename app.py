"""Confidence-gated local classifier with an LLM label fallback."""

import streamlit as st

from classifier.agent import append_labeled_query, label_single_query
from classifier.predict import predict_prompt
from classifier.router_stats import read_counts, record_decision
from models import Difficulty, answer_model_for, confidence_threshold, generate_response


st.set_page_config(page_title="Prompt Model Router", page_icon="🧭", layout="centered")
st.title("Prompt Model Router")
st.caption(
    "A local classifier handles confident prompts. The LLM labeler is used only "
    "when classifier confidence is below the configured threshold."
)

prompt = st.text_area("Prompt", height=180, placeholder="Enter a prompt…")

if st.button("Submit", type="primary", use_container_width=True):
    if not prompt.strip():
        st.warning("Enter a prompt first.")
    else:
        clean_prompt = prompt.strip()
        classifier_accepted = False
        llm_attempted = False
        llm_valid = False
        llm_saved = False
        source = ""
        confidence = 0.0
        classifier_label = ""

        try:
            with st.spinner("Checking prompt difficulty…"):
                prediction = predict_prompt(clean_prompt)
                classifier_label = prediction["label"]
                confidence = prediction["confidence"]

            if confidence >= confidence_threshold:
                final_difficulty = Difficulty(classifier_label)
                classifier_accepted = True
                source = "Local classifier"
            else:
                llm_attempted = True
                with st.spinner("Classifier confidence is low; asking the LLM labeler…"):
                    try:
                        llm_label = label_single_query(clean_prompt)
                    except Exception:
                        llm_label = None

                if llm_label in {difficulty.value for difficulty in Difficulty}:
                    final_difficulty = Difficulty(llm_label)
                    llm_valid = True
                    source = "LLM labeler"
                    try:
                        append_labeled_query(clean_prompt, llm_label)
                        llm_saved = True
                    except OSError:
                        st.warning("The valid LLM label was used, but it could not be saved to the training CSV.")
                else:
                    final_difficulty = Difficulty.MEDIUM
                    source = "Medium fallback"

            record_decision(
                classifier_accepted=classifier_accepted,
                llm_attempted=llm_attempted,
                llm_valid=llm_valid,
            )
            model_name = answer_model_for(final_difficulty)

            st.subheader("Routing")
            st.metric("Final tier", final_difficulty.value)
            st.caption(f"Label source: {source}")
            st.caption(
                f"Classifier proposed {classifier_label} with confidence {confidence:.1%}; "
                f"threshold is {confidence_threshold:.2f}."
            )
            st.caption(f"Answer model: {model_name}")
            if llm_saved:
                st.caption("The valid LLM label was added to the training CSV.")
            elif llm_attempted:
                st.caption("The LLM label was unavailable or invalid; nothing was saved and medium was used.")

            with st.spinner(f"Generating response with {model_name}…"):
                answer = generate_response(clean_prompt, model_name)

            st.subheader("Response")
            st.markdown(answer)
        except Exception as exc:
            st.error(f"Could not process the prompt: {exc}")

st.divider()
st.subheader("Router source counts")
counts = read_counts()
total = counts["total_requests"]
llm_share = counts["llm_fallback_attempts"] / total if total else 0.0
columns = st.columns(3)
columns[0].metric("Classifier accepted", counts["classifier_accepted"])
columns[1].metric("LLM fallback calls", counts["llm_fallback_attempts"])
columns[2].metric("LLM fallback share", f"{llm_share:.1%}")
st.caption(
    f"Valid LLM labels: {counts['llm_valid_labels']} · "
    f"Medium defaults after LLM failures: {counts['medium_defaults']}"
)
