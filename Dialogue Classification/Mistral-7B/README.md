# Mistral-7B — Joint Dialogue Classification

This folder contains the **Mistral-7B fine-tuning experiments** for *From Expectation to Response: Labeling and Classifying Fulfillment in Everyday Conversations*. The model is trained to predict three conversational labels from the final consensus-annotated DailyDialog dataset.

## Classification tasks

| Task | Input text | Predicted label |
|---|---|---|
| **Expected Response Function** | `previous_utterance` | The type of response expected from the preceding utterance (5 classes) |
| **Actual Function** | `previous_utterance` + `response` | The communicative function of the delivered response (6 classes) |
| **Fulfillment** | `context` + `previous_utterance` + `response` | Whether the expectation was fulfilled (2 classes in the final dataset) |

The label definitions used in the instruction-style prompts come from the project's original dialogue-annotation scheme. **Mismatch Type is not a classification target.**

## Dataset and training

- **Dataset:** `final_annotated_dataset.csv`, available in the repository's `Data Preparation/` folder.
- **Size:** 2,215 consensus-labeled utterance pairs from 1,958 dialogues.
- **Model:** Mistral-7B, fine-tuned using LoRA and 4-bit quantization.
- **Joint training:** Each training pair yields one instruction-style example for each of the three tasks. A **single shared LoRA adapter per fold** learns all three tasks together.
- **Evaluation:** Five grouped cross-validation folds. Dialogues and repeated identical previous utterances are kept from crossing the training/test boundary.
- **Training configuration:** 1 epoch, learning rate `2e-4`, LoRA rank `16`, effective batch size `8`, and maximum sequence length `1024` tokens.
- **Metrics:** Accuracy, per-class precision/recall/F1, Macro-F1, Weighted-F1, and pooled confusion matrices.

Five folds mean **five separately trained adapters**, not 15 models: each adapter is trained jointly on all three tasks. The folds are used for evaluation only; the fold identifier is **not** a model input.

## Results

| Task | Macro-F1 (mean ± SD across 5 folds) | Pooled accuracy |
|---|---:|---:|
| Expected Response Function | **0.822 ± 0.035** | **0.916** |
| Actual Function | **0.731 ± 0.048** | **0.900** |
| Fulfillment | **0.857 ± 0.022** | **0.857** |

The pooled metrics are calculated from **2,215 out-of-fold predictions per task**. Actual Function is the most challenging task, particularly its underrepresented *Clarification* class (1 correct prediction out of 17 examples).

**Comparability note:** Mistral-7B used a different grouped fold partition from the project's TF-IDF and RoBERTa experiments. Their scores can be described side by side, but are not from identical train/test partitions.

## Folder contents

```text
Mistral-7B/
├── Mistral7B_Final_3Tasks_1stFold.ipynb
├── Mistral7B_Final_3Tasks_2ndFold.ipynb
├── Mistral7B_Final_3Tasks_3rdFold.ipynb
├── Mistral7B_Final_3Tasks_4thFold.ipynb
├── Mistral7B_Final_3Tasks_5thFold.ipynb
├── results/
│   ├── metrics_folds/           # Evaluation metrics for each fold
│   ├── predictions_folds/       # Out-of-fold predictions for each fold
│   ├── all_fold_metrics.csv     # Metrics from all five folds
│   ├── five_fold_summary.csv    # Mean and standard deviation across folds
│   ├── pooled_metrics.csv       # Metrics pooled across all test folds
│   └── Mistral7B_Three_Confusion_Matrices_Combined.png
└── README.md
```

## Running the notebooks

1. Open a fold notebook in **Google Colab** and enable a GPU runtime.
2. Make `final_annotated_dataset.csv` available to the notebook, and set its dataset path to the location in Colab/Drive. The source CSV does not need to be modified.
3. Install the dependencies indicated in the notebook, then run its setup and data-loading cells.
4. For a **new training run**, select the desired fold (`FOLD = 1` to `5`) and follow the training and evaluation cells. Each fold uses a separate adapter and its own test partition.
5. Results and adapters are saved to Google Drive. The results included here are from the completed five-fold evaluation.

**Fold 3 note:** The uploaded Fold 3 notebook was used to **reload its previously saved trained LoRA adapter** and rerun evaluation after a Colab session reset. Its adapter files must be available at the configured Drive path; do not interpret a newly initialized base model as a trained Fold 3 model. The saved LoRA adapters and checkpoints are **not included in this GitHub folder**.

## Limitations

The ground-truth targets for classification are **LLM-consensus labels**, not independently human-validated annotations. Rare categories, especially Actual Function / Clarification, remain difficult to predict. Cross-validation was performed on one curated dataset, without a separate external test set.
