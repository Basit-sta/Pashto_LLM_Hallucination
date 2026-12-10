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

Open the local URL printed by Streamlit. Start with the Wakhan Corridor passage, ask the
class whether it gives a distance, then reveal the saved model answers. The human heart
example shows how the models responded when the passage did contain the answer.
The demo reads `results/annotated_human_evaluation.xlsx` and runs without a GPU.
