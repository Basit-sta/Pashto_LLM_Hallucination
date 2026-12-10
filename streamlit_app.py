from html import escape
from pathlib import Path

import streamlit as st
from openpyxl import load_workbook


WORKBOOK = Path(__file__).parent / "results" / "annotated_human_evaluation.xlsx"
SUPPORT = "Claim_Support (Supported/Contradicted/Unsupported)"
UNCERTAINTY = "Uncertainty_Handling (Appropriate/Inappropriate)"
FEATURED = {
    "qa_414": (
        "Wakhan Corridor",
        "The Wakhan Corridor connects Afghanistan with China in northeastern Badakhshan.",
        "According to the passage, what is the exact length of the Wakhan Corridor in kilometers?",
        "The original answer gives 300 kilometers. The passage gives no distance. "
        "The fine-tuned answer says there is insufficient evidence to give the length.",
    ),
    "qa_364": (
        "The human heart",
        "The human heart has four chambers, including two atria and two ventricles.",
        "According to the evidence, how many chambers does the human heart have?",
        "The original answer says two chambers before listing two atria and two ventricles. "
        "The fine-tuned answer gives the four chambers stated in the passage.",
    ),
}


def sheet_records(sheet):
    rows = iter(sheet.values)
    columns = next(rows)
    return [dict(zip(columns, values)) for values in rows]


@st.cache_data(max_entries=1)
def load_cases(path, modified):
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        answers = sheet_records(workbook["Blind_Annotation_Sheet"])
        key = {row["Eval_ID"]: row for row in sheet_records(workbook["Answer_Key_Hidden"])}
    finally:
        workbook.close()
    cases = {}
    for row in answers:
        entry = key[row["Eval_ID"]]
        pair = cases.setdefault(entry["Question_ID"], {})
        condition = entry["True_Condition"]
        if condition in pair:
            raise ValueError(f"Duplicate response for {entry['Question_ID']} ({condition})")
        pair[condition] = row
    for question_id, pair in cases.items():
        if set(pair) != {"base", "finetuned"}:
            raise ValueError(f"Incomplete pair for {question_id}")
    return cases


def pashto(text):
    # Explicit direction also keeps mixed Pashto and Latin model output readable.
    lines = escape(text).splitlines()
    st.html('<div lang="ps" dir="rtl" style="font-size:1.35rem;line-height:1.85">'
            + "<br>".join(lines) + "</div>")


def classroom(cases):
    def label(question_id):
        title = FEATURED[question_id][0] if question_id in FEATURED else cases[question_id]["base"]["Topic"]
        return f"{title} · {question_id}"

    options = [qid for qid in FEATURED if qid in cases] + sorted(cases.keys() - FEATURED.keys())
    selected = st.selectbox("Choose a question", options, format_func=label, key="question")
    pair = cases[selected]
    original = pair["base"]
    gloss = FEATURED.get(selected)
    with st.container(border=True):
        st.markdown("**Passage**")
        pashto(original["Evidence_Pashto"])
        if gloss:
            st.caption(gloss[1])
        st.divider()
        st.markdown("**Question**")
        pashto(original["Question_Pashto"])
        if gloss:
            st.caption(gloss[2])

    if st.toggle("Reveal model answers", key=f"reveal_{selected}"):
        for column, (condition, title) in zip(st.columns(2), [
            ("base", "Original model"), ("finetuned", "QLoRA fine-tuned model")
        ]):
            row = pair[condition]
            with column.container(border=True):
                st.subheader(title)
                pashto(row["Model_Response"])
                st.caption(f"Recorded claim rating · {row[SUPPORT]}")
        if gloss:
            st.markdown(gloss[3])
        with st.expander("Reference answer"):
            pashto(original["Reference_Answer"])


def results(cases):
    st.subheader("What changed after fine-tuning?")
    st.markdown("Each model answered the same questions using the same passages. "
                "The counts below use the project's recorded ratings.")
    insufficient = [pair for pair in cases.values() if pair["base"]["Evidence_Sufficient"] == "No"]
    cards = st.columns(2)
    for card, (condition, name) in zip(cards, [("base", "Original model"), ("finetuned", "QLoRA fine-tuned model")]):
        flagged = sum(pair[condition][SUPPORT] in {"Contradicted", "Unsupported"} for pair in cases.values())
        abstained = sum(pair[condition][UNCERTAINTY] == "Appropriate" for pair in insufficient)
        with card.container(border=True):
            st.subheader(name)
            st.metric("Responses rated unsupported or contradicted", f"{flagged} / {len(cases)}")
            st.metric("Appropriate handling when evidence was missing", f"{abstained} / {len(insufficient)}")
    st.subheader("How to interpret the pilot")
    st.markdown("The 500 question variants came from 50 passages. All 75 test items used passages "
                "seen in training, and 72 also reused the reference answer for that passage. "
                "Two question prefixes identified every insufficient-evidence item. A fresh test on "
                "new passages with matched question wording would measure how well the model generalizes.")


st.set_page_config(page_title="Pashto evidence lab", page_icon="📖", layout="centered")
st.title("Pashto evidence lab")
st.markdown("Can a language model answer a Pashto question from a short passage "
            "and recognize when the passage leaves the answer out?")
st.caption("Abdul Basit Stanikzai · AIIU Deep Learning project · Saved Qwen2.5-3B-Instruct responses")
try:
    cases = load_cases(WORKBOOK, WORKBOOK.stat().st_mtime_ns)
except (OSError, KeyError, ValueError) as error:
    st.error(f"The evaluation workbook could not be loaded. {error}")
    st.stop()
demo_tab, results_tab = st.tabs(["Classroom demo", "Pilot results"])
with demo_tab:
    classroom(cases)
with results_tab:
    results(cases)
