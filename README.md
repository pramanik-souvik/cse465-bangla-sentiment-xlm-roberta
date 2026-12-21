# Bangla Sentiment Classification with XLM-RoBERTa (CSE465)

![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)
![Transformers](https://img.shields.io/badge/Hugging%20Face-Transformers-FFD21E)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

A short course exercise for the CSE465 course at North South University: fine-tuning `xlm-roberta-base` to classify short Bangla comments into five sentiment classes (Funny, Happy, Neutral, Sad, Toxic), plus a quick look at the class distribution. It was mainly a way to get the Hugging Face fine-tuning workflow working end to end.

## Dataset

`data/large_sentiment_analysis_dataset.csv` has 100,000 rows with columns `Platform` (YouTube, Twitter, Google), `Comment`, `Sentiment` and `Label`. The five classes are balanced at about 20,000 rows each.

The dataset is synthetic and very repetitive: the 100,000 rows contain only 20 distinct comments, each repeated roughly 5,000 times. Any random split therefore puts the same sentences in training and test.

## Method

`roberta.ipynb` shuffles the data, makes an 80/20 split (80,000 / 20,000), and fine-tunes `xlm-roberta-base` for 3 epochs with the Hugging Face `Trainer`. `dataanalysis.ipynb` plots the class distribution.

## Results

The saved run reaches 1.00 accuracy and 1.00 macro F1 on the 20,000-row test split. Given the duplication described above, this shows the training loop works, not that the model generalizes. A meaningful evaluation needs a real, deduplicated Bangla sentiment corpus.

## Repository structure

```
.
├── data/
│   └── large_sentiment_analysis_dataset.csv
├── dataanalysis.ipynb   # class distribution plots
├── roberta.ipynb        # XLM-RoBERTa fine-tuning and evaluation
├── requirements.txt
└── LICENSE
```

## Getting started

```bash
git clone https://github.com/pramanik-souvik/cse465-bangla-sentiment-xlm-roberta.git
cd cse465-bangla-sentiment-xlm-roberta
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook
```

A CUDA GPU is recommended for `roberta.ipynb`.

## Author

Souvik Pramanik, North South University ([GitHub](https://github.com/pramanik-souvik))

## License

Released under the [MIT License](LICENSE).
