# PyTorch RNN-based QA System 🤖

This is a simple **Question-Answering system** built using PyTorch's `RNN` layer — basically a mini chatbot project. It loads 100 unique Q&A pairs from a CSV file, trains an RNN on them, and then tries to predict answers to new questions.

## What's inside?

1. **Data loading** — The `100_Unique_QA_Dataset.csv` file is loaded using pandas (contains `question` and `answer` columns).

2. **Tokenization** — Text is lowercased, `?` and `'` characters are stripped, and the text is split into words. No fancy tokenizer here, just a simple `.split()`.

3. **Vocabulary building** — All unique words (from both questions and answers) are collected into a vocabulary dictionary, where each word gets assigned a number. There's also an `<UNK>` token for unknown/out-of-vocabulary words.

4. **Dataset & DataLoader** — A custom `QADataset` class converts text into numerical indices and returns them as tensors. The `DataLoader` feeds data in batches of size 1.

5. **Model — SimpleRNN** — The architecture looks like this:
   - `Embedding` layer (converts words into 50-dim vectors)
   - `RNN` layer (64 hidden units)
   - `Linear` layer (final output size equals vocab size, to predict the answer word)

6. **Training loop** — The model trains for 20 epochs using `CrossEntropyLoss` and the `Adam` optimizer (lr=0.001).

7. **Prediction function** — The `predict()` function takes a new question, runs it through the model, and returns the predicted answer word. If the confidence (probability) is below a threshold, it prints "I don't know".

## How to run

```bash
pip install torch pandas
```

Place the dataset file (`100_Unique_QA_Dataset.csv`) at the path referenced in the code, then run the cells from top to bottom.

## Limitations

- Only predicts **single-word answers** — since the output layer predicts just one word, not a full sentence.
- Vocabulary is very small (built from only 100 Q&A pairs), so it won't generalize well to real-world questions.
- Uses a plain `RNN` — an `LSTM` or `GRU` could capture long-term dependencies better.
- No train/validation split, so there's a risk of overfitting.

## Future scope

- Use a Seq2Seq architecture to generate multi-word answers
- Try LSTM/GRU/Attention mechanisms
- Use a larger dataset for better generalization

---
That's it — a small RNN-based QA bot, a great starting point for learning and experimenting! 🚀
