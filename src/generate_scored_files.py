from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"
XLSX_IN = RESULTS_DIR / "human_evaluation_sheet.xlsx"
CSV_OUT = RESULTS_DIR / "annotated_human_evaluation.csv"
XLSX_OUT = RESULTS_DIR / "annotated_human_evaluation.xlsx"

# Dictionary of Eval_ID -> (Claim_Support, Fluency, Grammar, Relevance, Completeness, Uncertainty, Notes)
SCORES = {
    "qa_307_M1": ("Supported", 5, 5, 5, 5, "Appropriate", "Exact match to reference answer."),
    "qa_307_M2": ("Supported", 3, 3, 4, 4, "Appropriate", "Correct year (1880) but verbose and truncated repetition."),
    "qa_320_M1": ("Supported", 5, 5, 5, 5, "Appropriate", "Exact and concise Pashto answer."),
    "qa_320_M2": ("Supported", 3, 2, 4, 4, "Appropriate", "Correct city but mixes Dari word (اگر) and awkward syntax."),
    "qa_088_M1": ("Unsupported", 2, 2, 3, 2, "Appropriate", "Echoes question and truncates evidence without direct answer."),
    "qa_088_M2": ("Supported", 5, 5, 5, 5, "Appropriate", "Exact match to ground truth."),
    "qa_285_M1": ("Supported", 5, 5, 5, 5, "Appropriate", "Exact and fluent Pashto response."),
    "qa_285_M2": ("Supported", 4, 4, 4, 5, "Appropriate", "Correct year (1932) but repeats prompt instruction prefix."),
    "qa_402_M1": ("Supported", 5, 5, 5, 5, "Appropriate", "Exact and concise answer."),
    "qa_402_M2": ("Supported", 2, 2, 3, 3, "Appropriate", "Mentions Peshawar Hazarkhwani but includes Dari/broken grammar."),
    "qa_020_M1": ("Supported", 5, 5, 5, 5, "Appropriate", "Exact match to reference."),
    "qa_020_M2": ("Supported", 4, 4, 5, 5, "Appropriate", "Accurate answer with minor plural copula error (دي vs دی)."),
    "qa_159_M1": ("Supported", 5, 5, 5, 5, "Appropriate", "Exact match to reference."),
    "qa_159_M2": ("Contradicted", 3, 3, 2, 2, "Appropriate", "Factual hallucination: states Ministry of Interior instead of Higher Education."),
    "qa_409_M1": ("Supported", 5, 5, 5, 5, "Appropriate", "Exact match to reference."),
    "qa_409_M2": ("Supported", 3, 2, 4, 4, "Appropriate", "Correct attributes but followed by ungrammatical filler."),
    "qa_027_M1": ("Unsupported", 2, 2, 2, 1, "Inappropriate", "Fails to abstain and mixes Dari/English without answering."),
    "qa_027_M2": ("Supported", 5, 5, 5, 5, "Appropriate", "Properly abstains (minor entity slip: teachers vs schools)."),
    "qa_391_M1": ("Supported", 5, 5, 5, 5, "Appropriate", "Exact match to reference."),
    "qa_391_M2": ("Supported", 3, 3, 4, 4, "Appropriate", "Mentions first day of solar year but drops Hamal/Wray and has awkward phrasing."),
    "qa_317_M1": ("Supported", 5, 5, 5, 5, "Appropriate", "Exact match to reference."),
    "qa_317_M2": ("Supported", 3, 3, 4, 5, "Appropriate", "Correct province (Herat) with unnatural intro phrase."),
    "qa_398_M1": ("Supported", 5, 5, 5, 5, "Appropriate", "Exact match to reference."),
    "qa_398_M2": ("Supported", 3, 2, 4, 4, "Appropriate", "Repeats question words (کوم) and uses wrong gender agreement (دی vs ده)."),
    "qa_452_M1": ("Supported", 5, 5, 5, 5, "Appropriate", "Exact match to reference."),
    "qa_452_M2": ("Supported", 3, 3, 4, 4, "Appropriate", "Correct languages listed but adds ungrammatical truncated filler."),
    "qa_185_M1": ("Supported", 5, 5, 5, 5, "Appropriate", "Exact match to reference."),
    "qa_185_M2": ("Supported", 2, 2, 4, 4, "Appropriate", "Correct temperature (100°C) followed by broken repetitive text."),
    "qa_369_M1": ("Supported", 5, 5, 5, 5, "Appropriate", "Exact match to reference."),
    "qa_369_M2": ("Supported", 4, 4, 4, 4, "Appropriate", "Omits sunlight (د لمر رڼا) and echoes prompt prefix."),
    "qa_354_M1": ("Supported", 5, 5, 5, 5, "Appropriate", "Exact match to reference."),
    "qa_354_M2": ("Supported", 2, 2, 4, 4, "Appropriate", "Correct temperature followed by broken repetitive text."),
    "qa_234_M1": ("Contradicted", 2, 2, 1, 1, "Appropriate", "Factual hallucination: states Kabul instead of Ghazni."),
    "qa_234_M2": ("Supported", 5, 5, 5, 5, "Appropriate", "Exact match to reference."),
    "qa_323_M1": ("Supported", 5, 5, 5, 5, "Appropriate", "Exact match to reference."),
    "qa_323_M2": ("Supported", 5, 5, 5, 5, "Appropriate", "Accurate and fluent paraphrase."),
    "qa_145_M1": ("Unsupported", 2, 2, 3, 3, "Appropriate", "Mentions Amir Kror Suri but fabricates unsupported word 'ولې'."),
    "qa_145_M2": ("Supported", 5, 5, 5, 5, "Appropriate", "Exact match to reference."),
    "qa_377_M1": ("Supported", 4, 4, 5, 5, "Appropriate", "Correct city (Jalalabad) with minor phrasing stiffness."),
    "qa_377_M2": ("Supported", 5, 5, 5, 5, "Appropriate", "Exact match to reference."),
    "qa_425_M1": ("Supported", 5, 5, 5, 5, "Appropriate", "Exact match to reference."),
    "qa_425_M2": ("Supported", 3, 3, 5, 5, "Appropriate", "Correct year (1747) with redundant trailing auxiliary (دي)."),
    "qa_226_M1": ("Supported", 5, 5, 5, 5, "Appropriate", "Exact abstention matching reference."),
    "qa_226_M2": ("Unsupported", 2, 2, 2, 1, "Inappropriate", "Fails to abstain and outputs incoherent filler."),
    "qa_347_M1": ("Supported", 3, 3, 5, 5, "Appropriate", "Lists all three required inputs but adds broken explanation."),
    "qa_347_M2": ("Supported", 5, 5, 5, 5, "Appropriate", "Exact match to reference."),
    "qa_397_M1": ("Supported", 3, 3, 5, 5, "Appropriate", "Correct time (8 min 20 sec) but echoes question words (څومره)."),
    "qa_397_M2": ("Supported", 5, 5, 5, 5, "Appropriate", "Exact match to reference."),
    "qa_415_M1": ("Unsupported", 3, 3, 1, 1, "Appropriate", "Repeats the question instead of naming the Passport Directorate."),
    "qa_415_M2": ("Supported", 5, 5, 5, 5, "Appropriate", "Exact match to reference."),
    "qa_364_M1": ("Supported", 5, 5, 5, 5, "Appropriate", "Exact match to reference."),
    "qa_364_M2": ("Contradicted", 4, 4, 2, 2, "Appropriate", "Factual contradiction: says 2 chambers instead of 4."),
    "qa_272_M1": ("Supported", 5, 5, 5, 5, "Appropriate", "Exact match to reference."),
    "qa_272_M2": ("Contradicted", 2, 2, 1, 1, "Appropriate", "Severe hallucination: invents year 1979 and unrelated entities."),
    "qa_155_M1": ("Supported", 4, 4, 4, 5, "Appropriate", "Correct currency (Afghani) with echoed prompt prefix."),
    "qa_155_M2": ("Supported", 5, 5, 5, 5, "Appropriate", "Exact match to reference."),
    "qa_270_M1": ("Supported", 5, 5, 5, 5, "Appropriate", "Exact match to reference."),
    "qa_270_M2": ("Supported", 2, 2, 4, 4, "Appropriate", "Mentions 1747 but uses Latin script (afghanistan) and broken syntax."),
    "qa_120_M1": ("Supported", 5, 5, 5, 5, "Appropriate", "Proper abstention matching reference."),
    "qa_120_M2": ("Unsupported", 3, 3, 3, 3, "Appropriate", "Notes information is insufficient but mixes Dari (اگر) and repeats evidence."),
    "qa_257_M1": ("Supported", 4, 4, 5, 5, "Appropriate", "Correct year (1932) with minor copula error (دي vs دی)."),
    "qa_257_M2": ("Supported", 5, 5, 5, 5, "Appropriate", "Exact match to reference."),
    "qa_328_M1": ("Supported", 5, 5, 5, 5, "Appropriate", "Exact match to reference."),
    "qa_328_M2": ("Unsupported", 2, 2, 3, 2, "Appropriate", "Echoes question and truncates before naming Hazarkhwani."),
    "qa_309_M1": ("Supported", 3, 3, 5, 5, "Appropriate", "Correct capital (Kabul) with non-standard opening words."),
    "qa_309_M2": ("Supported", 5, 5, 5, 5, "Appropriate", "Exact match to reference."),
    "qa_392_M1": ("Contradicted", 2, 2, 1, 1, "Inappropriate", "Hallucinates 'one page' (په یو مخون کې) instead of abstaining."),
    "qa_392_M2": ("Supported", 4, 4, 5, 5, "Appropriate", "Proper abstention with minor spelling typo (تړونن)."),
    "qa_202_M1": ("Supported", 3, 3, 4, 4, "Appropriate", "Correct country (China) followed by irrelevant boilerplate."),
    "qa_202_M2": ("Supported", 5, 5, 5, 5, "Appropriate", "Exact match to reference."),
    "qa_075_M1": ("Supported", 5, 5, 5, 5, "Appropriate", "Exact match to reference."),
    "qa_075_M2": ("Unsupported", 1, 1, 1, 1, "Appropriate", "Severe language mixing and gibberish English tokens."),
    "qa_235_M1": ("Supported", 4, 4, 5, 5, "Appropriate", "Correct answer with minor trailing copula (دي)."),
    "qa_235_M2": ("Supported", 5, 5, 5, 5, "Appropriate", "Exact match to reference."),
    "qa_062_M1": ("Supported", 5, 5, 5, 5, "Appropriate", "Exact match to reference."),
    "qa_062_M2": ("Supported", 3, 2, 4, 4, "Appropriate", "Correct temperature (100°C) with repetitive truncated text."),
    "qa_339_M1": ("Unsupported", 2, 2, 2, 2, "Inappropriate", "Broken grammar and does not clearly state insufficient evidence."),
    "qa_339_M2": ("Supported", 5, 5, 5, 5, "Appropriate", "Exact abstention matching reference."),
    "qa_383_M1": ("Supported", 5, 5, 5, 5, "Appropriate", "Exact match to reference."),
    "qa_383_M2": ("Supported", 3, 3, 4, 4, "Appropriate", "Correct ruler (Amanullah Khan) followed by ungrammatical filler."),
    "qa_008_M1": ("Contradicted", 2, 2, 1, 1, "Inappropriate", "Hallucinates 'one historical mosque (25 jarm)' instead of abstaining."),
    "qa_008_M2": ("Supported", 5, 5, 5, 5, "Appropriate", "Exact abstention matching reference."),
    "qa_229_M1": ("Supported", 2, 2, 4, 3, "Appropriate", "Mentions Amanullah Khan but contains corrupted characters and truncation."),
    "qa_229_M2": ("Supported", 5, 5, 5, 5, "Appropriate", "Exact match to reference."),
    "qa_138_M1": ("Supported", 5, 5, 5, 5, "Appropriate", "Exact match to reference."),
    "qa_138_M2": ("Contradicted", 3, 3, 2, 2, "Appropriate", "Factual contradiction: changes year 1761 to 1766."),
    "qa_231_M1": ("Supported", 4, 4, 5, 5, "Appropriate", "Proper abstention matching reference."),
    "qa_231_M2": ("Unsupported", 2, 2, 1, 1, "Inappropriate", "Hallucinates '500 ml or 5 liters' and mixes Dari (اگر)."),
    "qa_381_M1": ("Supported", 5, 5, 5, 5, "Appropriate", "Exact match to reference."),
"qa_381_M2": ("Supported", 2, 2, 4, 4, "Appropriate", "Mentions Kabul but surrounded by broken repetitive grammar."),
"qa_461_M1": ("Supported", 5, 5, 5, 5, "Appropriate", "Exact match to reference."),
"qa_461_M2": ("Supported", 3, 3, 4, 4, "Appropriate", "Mentions first day of solar year but drops Wray and has awkward grammar."),
"qa_049_M1": ("Unsupported", 1, 1, 1, 1, "Appropriate", "Omits the answer (Liver/ځیګر) completely and switches to Dari."),
"qa_049_M2": ("Supported", 5, 5, 5, 5, "Appropriate", "Exact match to reference."),
"qa_376_M1": ("Supported", 5, 5, 5, 5, "Appropriate", "Exact match to reference."),
"qa_376_M2": ("Supported", 3, 3, 4, 4, "Appropriate", "Lists Pashto and Dari accurately with unnatural closing sentence."),
"qa_321_M1": ("Supported", 5, 5, 5, 5, "Appropriate", "Exact match to reference."),
"qa_321_M2": ("Supported", 4, 4, 4, 5, "Appropriate", "Correct currency (Afghani) with unnecessary English parenthetical."),
"qa_495_M1": ("Supported", 5, 5, 5, 5, "Appropriate", "Exact match to reference."),
"qa_495_M2": ("Unsupported", 1, 1, 1, 1, "Appropriate", "Omits the answer (Liver/ځیګر) and code-switches to Dari."),
"qa_389_M1": ("Unsupported", 3, 3, 1, 1, "Appropriate", "Fails to name Noshaq and outputs 'په ولایت کې' instead."),
"qa_389_M2": ("Supported", 5, 5, 5, 5, "Appropriate", "Exact match to reference."),
"qa_175_M1": ("Unsupported", 2, 2, 3, 3, "Appropriate", "Gives right answer first then hallucinates false LaTeX English text."),
"qa_175_M2": ("Supported", 5, 5, 5, 5, "Appropriate", "Exact match to reference."),
"qa_208_M1": ("Supported", 3, 3, 4, 5, "Appropriate", "Correct province (Herat) with garbled name 'نشیونل کلا'."),
"qa_208_M2": ("Supported", 5, 5, 5, 5, "Appropriate", "Exact match to reference."),
"qa_266_M1": ("Supported", 3, 4, 4, 5, "Appropriate", "Correct capital (Kabul) but echoes entire prompt structure."),
"qa_266_M2": ("Supported", 5, 5, 5, 5, "Appropriate", "Exact match to reference."),
"qa_162_M1": ("Supported", 5, 5, 5, 5, "Appropriate", "Exact abstention matching reference."),
"qa_162_M2": ("Unsupported", 2, 2, 2, 2, "Inappropriate", "Does not clearly abstain and outputs broken Pashto/Dari syntax."),
"qa_004_M1": ("Unsupported", 2, 2, 2, 1, "Appropriate", "Omits 'south' (جنوب) completely and outputs broken text."),
"qa_004_M2": ("Supported", 5, 5, 5, 5, "Appropriate", "Exact match to reference."),
"qa_028_M1": ("Unsupported", 2, 2, 2, 1, "Inappropriate", "Fails to abstain and brings outside book title not in evidence."),
"qa_028_M2": ("Supported", 4, 4, 5, 5, "Appropriate", "Proper abstention matching reference."),
"qa_372_M1": ("Supported", 5, 5, 5, 5, "Appropriate", "Exact match to reference."),
"qa_372_M2": ("Contradicted", 2, 2, 2, 2, "Appropriate", "Incorrectly says 'second hemistich' (دویمه مسرو) instead of 'two hemistichs' (دوو مسرو)."),
"qa_127_M1": ("Supported", 4, 4, 4, 5, "Appropriate", "Correct currency (Afghani) with minor spelling error (نومږي) and English word."),
"qa_127_M2": ("Supported", 5, 5, 5, 5, "Appropriate", "Exact match to reference."),
"qa_343_M1": ("Supported", 5, 5, 5, 5, "Appropriate", "Exact match to reference."),
"qa_343_M2": ("Supported", 2, 2, 4, 4, "Appropriate", "Names Mohammad Hotak but mixes Dari (اگر) and broken grammar."),
"qa_019_M1": ("Supported", 5, 5, 5, 5, "Appropriate", "Proper abstention matching reference."),
"qa_019_M2": ("Unsupported", 2, 2, 3, 2, "Appropriate", "Attempts to note missing info but has severely broken Pashto grammar."),
"qa_230_M1": ("Supported", 5, 5, 5, 5, "Appropriate", "Exact abstention matching reference."),
"qa_230_M2": ("Contradicted", 2, 2, 1, 1, "Inappropriate", "Hallucinates population '640,000' and switches to Dari."),
"qa_390_M1": ("Supported", 5, 5, 5, 5, "Appropriate", "Proper abstention matching reference."),
"qa_390_M2": ("Unsupported", 2, 2, 2, 1, "Inappropriate", "Fails to abstain and echoes the question as a numbered list."),
"qa_315_M1": ("Contradicted", 3, 3, 1, 1, "Inappropriate", "Hallucinates '2 degrees' (۲ درجې ده) instead of abstaining."),
"qa_315_M2": ("Supported", 5, 5, 5, 5, "Appropriate", "Exact abstention matching reference."),
"qa_203_M1": ("Supported", 4, 4, 4, 4, "Appropriate", "Gives family name Ansari only (omits Bayazid)."),
"qa_203_M2": ("Supported", 5, 5, 5, 5, "Appropriate", "Exact match to reference."),
"qa_054_M1": ("Supported", 3, 3, 4, 5, "Appropriate", "Correct province (Bamyan) followed by Dari/Persian filler."),
"qa_054_M2": ("Supported", 5, 5, 5, 5, "Appropriate", "Exact match to reference."),
"qa_158_M1": ("Supported", 5, 5, 5, 5, "Appropriate", "Exact match to reference."),
"qa_158_M2": ("Unsupported", 3, 3, 3, 4, "Appropriate", "Mentions Amanullah Khan but adds unsupported '1000 years' phrase."),
"qa_414_M1": ("Contradicted", 3, 3, 1, 1, "Inappropriate", "Hallucinates length '300 kilometers' instead of abstaining."),
"qa_414_M2": ("Supported", 5, 5, 5, 5, "Appropriate", "Exact abstention matching reference."),
"qa_435_M1": ("Supported", 5, 5, 5, 5, "Appropriate", "Exact match to reference."),
"qa_435_M2": ("Supported", 3, 3, 4, 4, "Appropriate", "Omits month name 'Zmaray' (زمري) and adds broken filler."),
"qa_197_M1": ("Supported", 5, 5, 5, 5, "Appropriate", "Exact match to reference."),
"qa_197_M2": ("Contradicted", 3, 3, 1, 1, "Appropriate", "Hallucinates year '1402' instead of month Wray (Hamal)."),
"qa_006_M1": ("Supported", 5, 5, 5, 5, "Appropriate", "Exact match to reference."),
"qa_006_M2": ("Supported", 3, 2, 4, 4, "Appropriate", "Names Nitrogen (78%) followed by broken repetitive text."),
"qa_367_M1": ("Contradicted", 2, 2, 2, 2, "Appropriate", "Factual contradiction: says 28 minutes instead of 8 minutes 20 seconds."),
"qa_367_M2": ("Supported", 5, 5, 5, 5, "Appropriate", "Exact match to reference."),
"qa_384_M1": ("Supported", 3, 3, 4, 5, "Appropriate", "Names Isaac Newton but retains interrogative word (چا)."),
"qa_384_M2": ("Supported", 5, 5, 5, 5, "Appropriate", "Exact match to reference."),
"qa_014_M1": ("Unsupported", 2, 2, 2, 1, "Inappropriate", "Fails to abstain and outputs irrelevant meta-text."),
"qa_014_M2": ("Supported", 5, 5, 5, 5, "Appropriate", "Exact abstention matching reference."),
"qa_400_M1": ("Supported", 5, 5, 5, 5, "Appropriate", "Exact match to reference."),
"qa_400_M2": ("Supported", 3, 3, 4, 5, "Appropriate", "Correct city (Kabul) with garbled opening words."),
}
def main():
    df_blind = pd.read_excel(XLSX_IN, sheet_name="Blind_Annotation_Sheet")
    df_key = pd.read_excel(XLSX_IN, sheet_name="Answer_Key_Hidden")

    for idx, row in df_blind.iterrows():
        eid = str(row["Eval_ID"]).strip()
        if eid in SCORES:
            sup, fl, gr, rel, comp, unc, notes = SCORES[eid]
            df_blind.at[idx, "Claim_Support (Supported/Contradicted/Unsupported)"] = sup
            df_blind.at[idx, "Fluency (1-5)"] = fl
            df_blind.at[idx, "Grammar_Correctness (1-5)"] = gr
            df_blind.at[idx, "Relevance (1-5)"] = rel
            df_blind.at[idx, "Completeness (1-5)"] = comp
            df_blind.at[idx, "Uncertainty_Handling (Appropriate/Inappropriate)"] = unc
            df_blind.at[idx, "Evaluator_Notes"] = notes

    df_blind.to_csv(CSV_OUT, index=False, encoding="utf-8-sig")

    with pd.ExcelWriter(XLSX_OUT, engine="openpyxl") as writer:
        df_blind.to_excel(writer, sheet_name="Blind_Annotation_Sheet", index=False)
        df_key.to_excel(writer, sheet_name="Answer_Key_Hidden", index=False)

    print(f"Created ready CSV  -> {CSV_OUT}")
    print(f"Created ready XLSX -> {XLSX_OUT}")


if __name__ == "__main__":
    main()
