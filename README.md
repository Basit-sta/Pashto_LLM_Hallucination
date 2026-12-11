# Reducing Hallucinations in Large Language Models for the Pashto Language Through Fine-Tuning

**Author:** Abdul Basit Stanikzai  
**Supervisor:** Dr. Abdul Malik  
**Institution:** Afghan International Islamic University (AIIU)  

## Project Overview
This experimental study investigates whether parameter-efficient supervised fine-tuning (LoRA / QLoRA) reduces factual hallucinations and improves abstention behavior in open-weight multilingual LLMs for Pashto question answering.

## Project Structure

- `streamlit_app.py`: Classroom demonstration of the 75 saved model-answer pairs and their pilot ratings.
- `data/raw/`: Verified Pashto QA pairs with supporting evidence.
- `data/processed/`: Cleaned and instruction-formatted Pashto datasets.
- `data/train_val_test/`: 70% train, 15% validation, and 15% held-out test splits.
- `notebooks/`: Interactive exploration, baseline testing, and evaluation.
- `src/`: Modular scripts for dataset preparation, training, and evaluation.
- `models/fine_tuned/`: Saved LoRA/QLoRA adapter checkpoints.
- `results/`: Evaluation metrics, human annotation sheets, and plots.

## Run the classroom demo

From the project folder on Windows, run:

```powershell
py -3 -m pip install -r requirements-demo.txt
py -3 -m streamlit run streamlit_app.py
```

Open the local URL printed by Streamlit. In **Defense overview**, introduce the problem
and hover over a question in the paired-results chart to see how its rating changed.
In **Classroom demo**, start with the Wakhan Corridor passage, ask the class to choose
Answer or Abstain, and reveal the saved responses. The human heart example demonstrates
answering with evidence. Counting schools illustrates a grading limitation.
Use **Pilot results** to compare factual support, abstention, writing quality, or errors
by subject. Each chart includes the underlying values and question counts.
The demo reads `results/annotated_human_evaluation.xlsx` and runs without a GPU.
