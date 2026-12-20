import json

import streamlit as st
from groq import Groq, APIError, APIStatusError

st.set_page_config(
    page_title="AI Study Pack Generator",
    page_icon="📚",
    layout="wide",
)

MODEL = "openai/gpt-oss-20b"

STAGES = [
    (
        "Planning",
        "Create learning objectives, a topic sequence and a study schedule.",
        1500,
    ),
    (
        "Content Generation",
        "Write clear study notes, examples, definitions and flashcards.",
        3000,
    ),
    (
        "Assessment",
        "Create the requested number of quiz questions. Include a separate "
        "answer key with explanations.",
        2500,
    ),
    (
        "Review",
        "Review the previous outputs for clarity, consistency, factual "
        "uncertainty and alignment with the learning objectives. "
        "List specific corrections needed.",
        3000,
    ),
    (
        "Refinement",
        "Produce the complete final study pack. Apply the review feedback. "
        "Include objectives, study notes, examples, glossary, flashcards, "
        "quiz, answer key and a realistic study schedule.",
        5000,
    ),
]


def generate_study_pack(profile, progress, status):
    client = Groq(api_key=st.secrets["GROQ_API_KEY"])

    context = {
        "learner_profile": profile,
        "stages": {}
    }

    for index, (name, instruction, token_limit) in enumerate(STAGES):
        status.write(f"Running stage {index + 1} of 5 — {name}")

        prompt = f"""
You are the {name} stage of an educational study-pack workflow.

Task
{instruction}

Use the learner profile and previous stage outputs.
Match the learner's level and available study time.
Use clear Markdown. Avoid invented sources.

Context
{json.dumps(context, ensure_ascii=False)}
"""

        result = None

        for attempt in range(2):
            try:
                response = client.chat.completions.create(
                    model="openai/gpt-oss-20b",
                    messages=[
                        {
                            "role": "user",
                            "content": prompt,
                        }
                    ],
                    reasoning_effort="low",
                    max_completion_tokens=token_limit * (attempt + 1),
                )

            except APIStatusError as error:
                raise ValueError(
                    f"{name} failed with HTTP {error.status_code}. "
                    "Check the error guide below."
                ) from error

            if response.choices:
                choice = response.choices[0]
                content = choice.message.content

                if content and content.strip() and choice.finish_reason != "length":
                    result = content.strip()
                    break

            if attempt == 0:
                status.write(f"{name} returned incomplete content. Retrying.")

        if result is None:
            raise ValueError(
                f"{name} returned incomplete content twice."
            )

        context["stages"][name] = result
        progress.progress((index + 1) / len(STAGES))

    return context


st.title("📚 AI Study Pack Generator")
st.write("Create a personalized study pack using five AI stages.")

with st.form("learner_form"):
    topic = st.text_input("Study topic", placeholder="For example: Photosynthesis")
    subject = st.text_input("Subject", placeholder="For example: Biology")

    level = st.selectbox(
        "Learning level",
        ["Beginner", "Intermediate", "Advanced"],
    )

    goal = st.text_area("Learning goal")

    hours = st.number_input(
        "Study hours per week",
        min_value=0.5,
        max_value=40.0,
        value=4.0,
        step=0.5,
    )

    questions = st.slider("Number of quiz questions", 3, 15, 8)

    language = st.selectbox(
        "Output language",
        ["English", "Arabic", "Spanish", "French"],
    )

    submitted = st.form_submit_button("Generate study pack")

if submitted:
    if not topic.strip() or not subject.strip():
        st.warning("Please enter a topic and subject.")
    elif "GROQ_API_KEY" not in st.secrets:
        st.error("Add GROQ_API_KEY to Streamlit secrets.")
    else:
        profile = {
            "topic": topic.strip(),
            "subject": subject.strip(),
            "level": level,
            "goal": goal.strip(),
            "hours_per_week": hours,
            "quiz_questions": questions,
            "language": language,
        }

        progress = st.progress(0)

        try:
            with st.status(
                "Generating your study pack", expanded=True
            ) as status:
                result = generate_study_pack(
                    profile, progress, status
                )
                st.session_state["result"] = result
                status.update(
                    label="All five stages completed",
                    state="complete",
                    expanded=False,
                )

        except ValueError as error:
            st.error(str(error))

        except APIError as error:
            st.error("Groq could not complete the request. Please retry.")

if "result" in st.session_state:
    result = st.session_state["result"]
    final_pack = result["stages"]["Refinement"]

    st.markdown("## Your study pack")
    st.markdown(final_pack)

    st.download_button(
        "Download study pack",
        data=final_pack,
        file_name="study_pack.md",
        mime="text/markdown",
    )

    with st.expander("View workflow stages"):
        for name, content in result["stages"].items():
            st.markdown(f"### {name}")
            st.markdown(content)
