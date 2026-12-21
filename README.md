# SVM and Naive Bayes: Trilingual Sentiment Classification Results

Reproducibility package for the paper:

Y. Maulita, A. Afnan, K. Muchtar, and R. Roslidar, "A Comparative Evaluation of Support Vector Machine and Naive Bayes for Sentiment Classification in Indonesian, English, and Malay," accepted for publication in an IOP Conference Series proceedings volume.

The package compares Support Vector Machine (RBF kernel) and Multinomial Naive Bayes on binary (positive/negative) sentiment classification in Indonesian, English, and Malay, using TF-IDF features (at most 1,500 terms per language) and library-default hyperparameters. CPU only.

## Files

| File | Purpose |
|---|---|
| `indotrain_2class.csv`, `indovalid_2class.csv`, `indotest_2class.csv` | Indonesian NusaX-senti splits, neutral class removed |
| `inggristrain_2class.csv`, `inggrisvalid_2class.csv`, `inggristest_2class.csv` | English NusaX-senti splits, neutral class removed |
| `melayu_2class.csv` | Malay-Dataset Local News sentiment subset (split 80:20 in code, seed 42) |
| `vocabulary_1500.json` | The fixed 1,500-term vocabulary for each language used in the paper |
| `reproduce_tables.py` | Reproduces Tables 2 to 5 of the paper exactly, using the fixed vocabularies |
| `tie_break_sensitivity.py` | Redraws the terms tied at the 1,500-term cut-off at random and reports the spread of results (Section 3.1 of the paper) |
| `run_svm_naivebayes.py` | Original training script |
| `hasil_SVM_NaiveBayes.json` | Results of the original script |

## How to reproduce

```bash
pip install pandas numpy scikit-learn
python reproduce_tables.py
python tie_break_sensitivity.py
```

## Why the vocabulary is fixed

Many terms share the same frequency at the 1,500-term cut-off, and scikit-learn breaks these ties arbitrarily. The chosen terms, and therefore the accuracies, can change slightly with the NumPy version or the machine. `run_svm_naivebayes.py` may therefore give values that differ from the paper by a few test texts. `reproduce_tables.py` reads `vocabulary_1500.json` instead and gives the paper's values on any machine. `tie_break_sensitivity.py` shows how large this variation is.

## Results (Table 2 of the paper)

| Language | Model | Accuracy | Macro-F1 |
|---|---|---|---|
| Indonesian | SVM | 0.8849 | 0.8847 |
| Indonesian | Naive Bayes | 0.8454 | 0.8449 |
| English | Naive Bayes | 0.8717 | 0.8716 |
| English | SVM | 0.8618 | 0.8612 |
| Malay | SVM | 0.7537 | 0.6897 |
| Malay | Naive Bayes | 0.7211 | 0.6149 |

An exact McNemar test shows a clear difference only for Malay (p = 0.009). The paper also reports per-class results and a class-weighted SVM.

## Data sources

- NusaX-senti: G. I. Winata et al., EACL 2023, doi:10.18653/v1/2023.eacl-main.57
- Malay-Dataset (news sentiment): https://github.com/malaysia-ai/malaysian-dataset
