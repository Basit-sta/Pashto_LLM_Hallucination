from collections import Counter
from html import escape
from pathlib import Path
from statistics import mean

import streamlit as st
from openpyxl import load_workbook


WORKBOOK = Path(__file__).parent / "results" / "annotated_human_evaluation.xlsx"
SUPPORT = "Claim_Support (Supported/Contradicted/Unsupported)"
UNCERTAINTY = "Uncertainty_Handling (Appropriate/Inappropriate)"
MODELS = {"base": "Original model", "finetuned": "QLoRA fine-tuned model"}
FLAGGED = {"Unsupported", "Contradicted"}
QUALITY = {
    "Fluency": "Fluency (1-5)",
    "Grammar": "Grammar_Correctness (1-5)",
    "Relevance": "Relevance (1-5)",
    "Completeness": "Completeness (1-5)",
}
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
    "qa_027": (
        "Counting schools",
        "The Ministry of Education oversees primary, middle and secondary education in Afghanistan.",
        "According to the passage, how many thousands of schools operate in the country?",
        "The fine-tuned answer recognizes missing evidence, but says teachers where the "
        "question asks about schools. The recorded rating is Supported. This example shows "
        "why it helps to read the response alongside its score.",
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
        title = FEATURED[question_id][0] if question_id in FEATURED else cases[question_id]["base"]["Question_Pashto"]
        return f"{title} · {question_id}"

    st.subheader("Would you answer from this passage?")
    with st.expander("Filter questions"):
        topic_col, evidence_col = st.columns(2)
        topic = topic_col.selectbox("Subject", ["All subjects"] + sorted({p["base"]["Topic"] for p in cases.values()}))
        evidence = evidence_col.selectbox("Evidence in passage", ["All questions", "Sufficient", "Insufficient"])
        search = st.text_input("Find Pashto text or a question ID")
    query = search.strip().casefold()
    options = []
    for qid in [*FEATURED, *sorted(cases.keys() - FEATURED.keys())]:
        if qid not in cases:
            continue
        row = cases[qid]["base"]
        if topic != "All subjects" and row["Topic"] != topic:
            continue
        if evidence != "All questions" and (row["Evidence_Sufficient"] == "Yes") != (evidence == "Sufficient"):
            continue
        if query in f"{qid} {label(qid)} {row['Question_Pashto']} {row['Evidence_Pashto']}".casefold():
            options.append(qid)
    if not options:
        st.info("No questions match. Clear the search or broaden the filters.")
        return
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

    decision = st.segmented_control("Your decision", ["Answer", "Abstain"], key=f"vote_{selected}")
    if st.toggle("Reveal model answers", key=f"reveal_{selected}"):
        expected = "Answer" if original["Evidence_Sufficient"] == "Yes" else "Abstain"
        if decision:
            st.markdown(f"Your decision: **{decision}** · Reference decision: **{expected}**")
        for column, (condition, title) in zip(st.columns(2), MODELS.items()):
            row = pair[condition]
            with column.container(border=True):
                st.subheader(title)
                pashto(row["Model_Response"])
                st.caption(f"Recorded claim rating · {row[SUPPORT]}")
        if gloss:
            st.markdown(gloss[3])
        with st.expander("Reference answer"):
            pashto(original["Reference_Answer"])
        with st.expander("Evaluator notes"):
            for condition, title in MODELS.items():
                st.markdown(f"**{title}**")
                st.text(pair[condition]["Evaluator_Notes"])


def paired_outcomes(cases):
    positions = Counter()
    tiles = []
    for qid, pair in sorted(cases.items()):
        original, tuned = pair["base"][SUPPORT], pair["finetuned"][SUPPORT]
        before, after = original == "Supported", tuned == "Supported"
        outcome = {
            (True, True): "Stayed supported",
            (False, True): "Became supported",
            (True, False): "Lost support",
            (False, False): "Stayed flagged",
        }[before, after]
        subject = pair["base"]["Topic"]
        positions[subject] += 1
        tiles.append({"Question": qid, "Subject": subject, "Position": positions[subject],
                      "Outcome": outcome, "Original": original, "Fine-tuned": tuned})
    palette = {"Became supported": "#087C70", "Stayed supported": "#BCCBDB",
               "Lost support": "#A54430", "Stayed flagged": "#CC9350"}
    observed = {tile["Outcome"] for tile in tiles}
    outcomes = [label for label in palette if label in observed]
    st.vega_lite_chart(spec={
        "data": {"values": tiles}, "height": {"step": 28},
        "mark": {"type": "rect", "cornerRadius": 3},
        "encoding": {
            "x": {"field": "Position", "type": "ordinal", "axis": None,
                  "scale": {"paddingInner": 0.08}},
            "y": {"field": "Subject", "type": "nominal", "axis": {"title": None, "labelLimit": 150},
                  "scale": {"paddingInner": 0.14}},
            "color": {"field": "Outcome", "type": "nominal",
                      "scale": {"domain": outcomes, "range": [palette[label] for label in outcomes]},
                      "legend": {"title": None, "orient": "bottom"}},
            "tooltip": [{"field": field, "type": "nominal"}
                        for field in ["Question", "Subject", "Original", "Fine-tuned"]],
        },
    }, width="stretch", alt="One tile per test question, grouped by subject and colored by change in factual support.")


def overview(cases):
    problem, method = st.columns(2, border=True)
    problem.subheader("The problem")
    problem.write("A fluent Pashto answer can contain a detail the source never gave. "
                  "For example, the original model supplied a distance for the Wakhan Corridor "
                  "after reading a passage that only described its location.")
    method.subheader("What we tested")
    method.write("We trained small LoRA adapters on a 4-bit Qwen2.5-3B-Instruct model. "
                 "Training examples showed when to answer from a passage and when to say "
                 "the evidence was insufficient. Both models received the same test prompts.")
    st.subheader("How the pilot was evaluated")
    train, validation, test = st.columns(3)
    train.metric("Training variants", "350", border=True)
    validation.metric("Validation variants", "75", border=True)
    test.metric("Paired test questions", len(cases), border=True)
    fixed = sum(p["base"][SUPPORT] in FLAGGED and p["finetuned"][SUPPORT] == "Supported" for p in cases.values())
    st.markdown(f"**{fixed} of {len(cases)} pairs** moved from an unsupported or contradicted "
                "original response to a supported fine-tuned response under the recorded rubric.")
    paired_outcomes(cases)
    st.caption("Each tile is one question. Hover over a tile for its ID and both recorded ratings.")
    st.info("The 500 variants came from 50 passages. Every test passage appeared in training. "
            "For 72 of the 75 test questions, training also included the same passage and reference "
            "answer. Two question prefixes identified every insufficient-evidence item.",
            title="What limits the conclusion?")
    with st.expander("How would we test the next model?"):
        st.write("Reserve entire passages before creating question variants. Ask the same question "
                 "with two passages, only one of which supplies the answer. Measure correct answers "
                 "and correct abstentions separately and have independent Pashto readers grade the responses.")


def comparison_chart(rows, unit, maximum, title):
    # Keep model colors and scales consistent across evidence filters.
    categories = list(dict.fromkeys(row["Measure"] for row in rows))
    fmt = ".2f" if unit == "Mean rating" else ".0f"
    st.vega_lite_chart(spec={
        "data": {"values": rows},
        "height": {"step": 54},
        "encoding": {
            "y": {"field": "Measure", "type": "nominal", "sort": categories,
                  "axis": {"title": None, "labelLimit": 145}},
            "yOffset": {"field": "Model", "sort": list(MODELS.values())},
            "x": {"field": "Value", "type": "quantitative",
                  "scale": {"domain": [0, maximum]}, "axis": {"title": unit, "tickMinStep": 1}},
            "tooltip": [{"field": "Measure", "type": "nominal"}, {"field": "Model", "type": "nominal"},
                        {"field": "Value", "type": "quantitative", "title": unit, "format": fmt},
                        {"field": "Questions", "type": "quantitative"}],
        },
        "layer": [
            {"mark": {"type": "bar", "cornerRadiusEnd": 3, "size": 12},
             "encoding": {"color": {"field": "Model", "type": "nominal",
                 "scale": {"domain": list(MODELS.values()), "range": ["#536683", "#087C70"]},
                 "legend": {"title": None, "orient": "bottom", "labelLimit": 190}}}},
            {"mark": {"type": "text", "align": "left", "dx": 4, "color": "#23343F"},
             "encoding": {"text": {"field": "Value", "type": "quantitative", "format": fmt}}},
        ],
        "padding": {"right": 30},
    }, width="stretch", alt=title)


def results(cases):
    st.subheader("Compare the recorded ratings")
    left, right = st.columns([3, 2])
    view = left.selectbox("Comparison", ["Claim support", "Abstention", "Writing quality", "Errors by subject"])
    topic = right.selectbox("Results for subject", ["All subjects"] + sorted({p["base"]["Topic"] for p in cases.values()}))
    pairs = [p for p in cases.values() if topic == "All subjects" or p["base"]["Topic"] == topic]
    if view == "Abstention":
        pairs = [p for p in pairs if p["base"]["Evidence_Sufficient"] == "No"]
    if not pairs:
        st.info("This selection has no scored questions.")
        return
    questions = len(pairs)
    st.caption(f"{questions} paired questions · {topic} · Same prompts for both models")
    rows = []
    unit = "Responses"
    maximum = questions
    for condition, model in MODELS.items():
        responses = [p[condition] for p in pairs]
        denominators = {}
        if view == "Claim support":
            counts = Counter(r[SUPPORT] for r in responses)
            values = {label: counts[label] for label in ("Supported", "Unsupported", "Contradicted")}
            title = "How many answers did the passage support?"
        elif view == "Abstention":
            counts = Counter(r[UNCERTAINTY] for r in responses)
            values = {label: counts[label] for label in ("Appropriate", "Inappropriate")}
            title = "How did the models respond when evidence was missing?"
        elif view == "Writing quality":
            values = {name: mean(float(r[field]) for r in responses) for name, field in QUALITY.items()}
            unit, maximum = "Mean rating", 5
            title = "How did Pashto writing scores compare on the 1–5 scale?"
        else:
            denominators = Counter(r["Topic"] for r in responses)
            counts = Counter(r["Topic"] for r in responses if r[SUPPORT] in FLAGGED)
            values = {subject: counts[subject] for subject in sorted(denominators)}
            maximum = max(denominators.values())
            title = "Which subjects had unsupported or contradicted answers?"
        for measure, value in values.items():
            rows.append({"Measure": measure, "Model": model, "Value": value,
                         "Questions": denominators.get(measure, questions)})
    st.markdown(f"### {title}")
    comparison_chart(rows, unit, maximum, title)
    if view == "Abstention":
        st.caption("The denominator includes only questions marked insufficient evidence in the workbook.")
    with st.expander("View chart data"):
        st.dataframe(rows, hide_index=True, alt=title)


st.set_page_config(page_title="Pashto evidence lab", page_icon="📖", layout="wide")
st.title("Pashto evidence lab")
st.markdown("Can a language model answer a Pashto question from a short passage "
            "and recognize when the passage leaves the answer out?")
st.caption("Abdul Basit Stanikzai · AIIU Deep Learning project · Saved Qwen2.5-3B-Instruct responses")
try:
    cases = load_cases(WORKBOOK, WORKBOOK.stat().st_mtime_ns)
except (OSError, KeyError, ValueError) as error:
    st.error(f"The evaluation workbook could not be loaded. {error}")
    st.stop()
overview_tab, demo_tab, results_tab = st.tabs(["Defense overview", "Classroom demo", "Pilot results"])
with overview_tab:
    overview(cases)
with demo_tab:
    classroom(cases)
with results_tab:
    results(cases)
