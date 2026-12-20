import json

import streamlit as st
from groq import Groq, APIStatusError, APIConnectionError

st.set_page_config(
    page_title="AI Study Pack Generator",
    page_icon="📚",
    layout="wide",
)

MODEL = "openai/gpt-oss-20b"

STAGES = [
    (
        "Planning",
        "Create 3 to 5 learning objectives and a concise study plan.",
        800,
    ),
    (
        "Content Generation",
        "Write concise study notes, examples, a glossary and flashcards.",
        1600,
    ),
    (
        "Assessment",
        "Create the requested number of quiz questions and a separate "
        "answer key with brief explanations.",
        1300,
    ),
    (
        "Review",
        "Check clarity, consistency, objective coverage and answer "
        "alignment. Return only a short list of corrections.",
        800,
    ),
    (
        "Refinement",
        "Produce the final study pack using the notes, quiz and review. "
        "Include objectives, explanations, examples, glossary, flashcards, "
        "quiz, answer key and study schedule.",
        2400,
    ),
]


def shorten(text, limit):
    """Keep the beginning and end of long stage outputs."""
    if len(text) <= limit:
        return text

    half = limit // 2
    return text[:half] + "\n[Middle shortened]\n" + text[-half:]


def build_context(profile, outputs, character_budget):
    """Limit the combined text passed from earlier stages."""
    context = {
        "learner_profile": profile,
        "previous_stages": {},
    }

    if outputs:
        per_stage = max(200, character_budget // len(outputs))

        for name, content in outputs.items():
            context["previous_stages"][name] = shorten(
                content, per_stage
            )

    return json.dumps(context, ensure_ascii=False)


def generate_study_pack(profile, progress, status):
    client = Groq(
        api_key=st.secrets["GROQ_API_KEY"],
        max_retries=0,
    )

    outputs = {}

    for index, (name, instruction, token_limit) in enumerate(STAGES):
        status.write(f"Running stage {index + 1} of 5 — {name}")

        result = None

        # Reduce the request size if Groq returns HTTP 413.
        budgets = [6000, 3000, 1400]

        for attempt, budget in enumerate(budgets):
            context = build_context(profile, outputs, budget)

            output_limit = token_limit

            if attempt == 1:
                output_limit = min(token_limit, 1800)
            elif attempt == 2:
                output_limit = min(token_limit, 1400)

            prompt = f"""
You are the {name} stage of a study pack workflow.

Task
{instruction}

Use the learner profile and earlier stage outputs.
Write in the requested language and match the learner's level.
Keep the response concise.
Use Markdown and avoid invented sources.

Context
{context}
"""

            try:
                response = client.chat.completions.create(
                    model=MODEL,
                    messages=[
                        {
                            "role": "user",
                            "content": prompt,
                        }
                    ],
                    reasoning_effort="low",
                    max_completion_tokens=output_limit,
                )

            except APIStatusError as error:
                if error.status_code == 413:
                    if attempt < len(budgets) - 1:
                        status.write(
                            f"{name} request was too large. "
                            "Retrying with shorter context."
                        )
                        continue

                    raise ValueError(
                        f"{name} still exceeds Groq's request limit. "
                        "Try a smaller topic or fewer quiz questions."
                    ) from error

                if error.status_code == 429:
                    raise ValueError(
                        f"{name} reached Groq's rate limit. "
                        "Wait for the limit to reset before retrying."
                    ) from error

                raise ValueError(
                    f"{name} failed with HTTP {error.status_code}."
                ) from error

            except APIConnectionError as error:
                raise ValueError(
                    f"{name} could not connect to Groq. Try again."
                ) from error

            if response.choices:
                choice = response.choices[0]
                content = choice.message.content

                if (
                    content
                    and content.strip()
                    and choice.finish_reason != "length"
                ):
                    result = content.strip()
                    break

            status.write(
                f"{name} returned incomplete content. "
                "Trying a more concise response."
            )

        if result is None:
            raise ValueError(
                f"{name} could not produce a complete response. "
                "Try fewer quiz questions."
            )

        outputs[name] = result
        progress.progress((index + 1) / len(STAGES))

    return outputs


st.title("📚 AI Study Pack Generator")
st.write("Create a personalized study pack in five stages.")

with st.form("learner_form"):
    topic = st.text_input(
        "Study topic",
        max_chars=100,
        placeholder="For example: Photosynthesis",
    )

    subject = st.text_input(
        "Subject",
        max_chars=100,
        placeholder="For example: Biology",
    )

    level = st.selectbox(
        "Learning level",
        ["Beginner", "Intermediate", "Advanced"],
    )

    goal = st.text_area(
        "Learning goal",
        max_chars=500,
    )

    hours = st.number_input(
        "Study hours per week",
        min_value=0.5,
        max_value=40.0,
        value=4.0,
        step=0.5,
    )

    questions = st.slider(
        "Number of quiz questions",
        3,
        8,
        5,
    )

    language = st.selectbox(
        "Output language",
        ["English", "Arabic", "Spanish", "French"],
    )

    submitted = st.form_submit_button("Generate study pack")

if submitted:
    st.session_state.pop("result", None)

    if not topic.strip() or not subject.strip():
        st.warning("Please enter a topic and subject.")

    else:
        try:
            api_key = st.secrets.get("GROQ_API_KEY")
        except Exception:
            api_key = None

        if not api_key:
            st.error("GROQ_API_KEY is missing from Streamlit Secrets.")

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
                    "Generating your study pack",
                    expanded=True,
                ) as status:
                    result = generate_study_pack(
                        profile, progress, status
                    )

                    st.session_state["result"] = result

                    status.update(
                        label="Study pack completed",
                        state="complete",
                        expanded=False,
                    )

            except ValueError as error:
                st.error(str(error))

            except Exception as error:
                st.error(
                    f"Generation stopped. "
                    f"Error type: {type(error).__name__}."
                )

if "result" in st.session_state:
    result = st.session_state["result"]
    final_pack = result["Refinement"]

    st.markdown("## Your study pack")
    st.markdown(final_pack)

    st.download_button(
        "Download study pack",
        data=final_pack,
        file_name="study_pack.md",
        mime="text/markdown",
    )

    with st.expander("View workflow stages"):
        for name, content in result.items():
            st.markdown(f"### {name}")
            st.markdown(content)
