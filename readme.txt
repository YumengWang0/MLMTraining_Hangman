# 🧠 TrexQuant Project — Character-Level Masked Transformer (Hangman Solver)

## Overview
This project implements a **Transformer-based character-level language model** designed to solve a **masked letter prediction task**, similar to the game *Hangman*.

The model learns to predict missing characters in partially observed words using:
- Masked language modeling (MLM)
- Transformer encoder architecture
- Optional local convolutional mixing

---

## 🚀 Key Features

- 🔤 Character-level modeling (no tokenization)
- 🎭 Random masking strategy (BERT-style)
- 🧠 Transformer Encoder backbone
- 🧩 Local CNN mixer for short-range dependencies
- ⚡ Mixed precision training (AMP)
- 🖥️ Multi-GPU support (DataParallel)
- 🔗 Weight tying between embedding and output layer

---

## 📂 Project Structure
├── main.py # training pipeline
├── model.py # model, modules
├── checkpoints/ # Saved model weights
├── data/dictionary.txt # Training data  
├── file # Report 
└── README.md



## ⚙️ Training Configuration

```python
TrainConfig(
    epochs=200,
    lr=3e-4,
    grad_clip=1.0,
    amp=True,
    use_dataparallel=True
) 

```
