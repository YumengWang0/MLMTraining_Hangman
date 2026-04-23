# %%
# data.py
import math
import random
import string
from dataclasses import dataclass
from typing import List, Tuple, Optional

import torch
from torch.utils.data import Dataset, DataLoader, random_split
import torch.nn as nn


import os
from dataclasses import dataclass
 
from torch.cuda.amp import GradScaler, autocast




SEED = 20250915
random.seed(SEED)
torch.manual_seed(SEED)

# ---------- Vocabulary ----------
class CharVocab:

    def __init__(self):
        self.tokens = ['_', '[MASK]'] + list(string.ascii_lowercase)
        self.char_to_idx = {c: i for i, c in enumerate(self.tokens)}
        self.idx_to_char = {i: c for c, i in self.char_to_idx.items()}
        self.pad_id = self.char_to_idx['_']
        self.mask_id = self.char_to_idx['[MASK]']

    def encode_char(self, c):
        c = c.lower()
        if c in self.char_to_idx:
            return self.char_to_idx[c]
        raise ValueError(f"Unknown char: {c}")

    def decode_id(self, i):
        return self.idx_to_char[i]

# ---------- Dataset ----------
class CharMaskedDataset(Dataset):
    def __init__(
        self,
        word_list,
        mask_prob  = 0.60,
        max_length = 35,
        vocab = CharVocab(),
    ):
        self.vocab = vocab
        self.max_length = max_length
        self.mask_prob = mask_prob

        # sanitize words
        words = [w.strip().lower() for w in word_list if w.isalpha()]
        self.words = [w for w in words if 0 < len(w) <= max_length]
        if len(self.words) == 0:
            raise ValueError("No valid words.")

    def __len__(self):
        return len(self.words)

    def _pad(self, chars):
        if len(chars) < self.max_length:
            chars = chars + ['_'] * (self.max_length - len(chars))
        else:
            chars = chars[:self.max_length]
        return chars

    def __getitem__(self, idx):
        word = self.words[idx]
        chars = list(word)
        chars = self._pad(chars)

        input_ids,  output_ids = [], []
        for c in chars:
            if c == '_':
                input_ids.append(self.vocab.pad_id)
                output_ids.append(-100000)
            else:
                # randomly mask letters
                if random.random() < self.mask_prob:
                    input_ids.append(self.vocab.mask_id)
                    output_ids.append(self.vocab.encode_char(c))
                else:
                    input_ids.append(self.vocab.encode_char(c))
                    output_ids.append(-100000)

        return torch.tensor(input_ids, dtype=torch.long), torch.tensor(output_ids, dtype=torch.long)


# ---------- Utilities ----------
def load_dictionary(path, max_length = 35):
    with open(path, "r") as f:
        words = f.read().strip().split()
    words = [w.lower() for w in words if w.isalpha() and 0 < len(w) <= max_length]
    return words

 

def make_loaders(
    words,
    mask_prob,
    max_length ,
    split = (0.9, 0.05, 0.05),
    seed= 42,
):

    vocab = CharVocab()
    ds = CharMaskedDataset(words, mask_prob=mask_prob, max_length=max_length, vocab=vocab)

    N = len(ds)
    n_train = int(N * split[0])
    n_val   = int(N * split[1])
    n_test  = N - n_train - n_val

    g = torch.Generator().manual_seed(seed)
    train_ds, val_ds, test_ds = random_split(ds, [n_train, n_val, n_test], generator=g)

    def make_loader2(dset, shuffle):
        return DataLoader(
            dset,
            batch_size=128,
            shuffle=shuffle,
        )

    train_loader = make_loader2(train_ds, shuffle=True)
    val_loader   = make_loader2(val_ds, shuffle=False)
    test_loader  = make_loader2(test_ds, shuffle=False)
    return vocab, train_loader, val_loader, test_loader



class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len = 256):
        super().__init__()
        self.d_model = d_model
        self.register_buffer("pe", self._build_pe(max_len), persistent=False)  # (1, L, D)

    @staticmethod
    def _make_table(d_model, L) :
        pe = torch.zeros(L, d_model)
        pos = torch.arange(0, L, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-(math.log(10000.0) / d_model)))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        return pe.unsqueeze(0)  # (1, L, D)

    def _build_pe(self, L):
        return self._make_table(self.d_model, L)

    def _maybe_extend(self, L: int):
        curL = self.pe.size(1)
        if L > curL:
          
            new_pe = self._make_table(self.d_model, L).to(self.pe.device, dtype=self.pe.dtype)
            self.pe = new_pe

    def forward(self, x):
        # x: (B, L, D)
        L = x.size(1)
        self._maybe_extend(L)
        return x + self.pe[:, :L, :]


class LocalCNN(nn.Module):
    
    def __init__(self, d_model, kernel_size =3 , dropout=0.1):
        super().__init__()
        pad = kernel_size // 2
        self.dw = nn.Conv1d(d_model, d_model, kernel_size=kernel_size, padding=pad, groups=d_model)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.gamma = nn.Parameter(torch.ones(d_model) * 1e-3)  # LayerScale-like tiny gain

    def forward(self, x):
        # x: (B, L, D)
        y = x.transpose(1, 2)         # (B, D, L)
        y = self.dw(y)
        y = self.act(y)
        y = self.drop(y)
        y = y.transpose(1, 2)         # (B, L, D)
        #residual connection 
        return x + y * self.gamma    


class TransformerHangman(nn.Module):
   
    def __init__(
        self,
        vocab_size,
        d_model = 128,
        nhead = 4,
        num_layers = 6,
        dim_feedforward = 512,
        max_len = 40,
        dropout = 0.1,
        layer_norm_eps = 1e-5,
        pad_id= 0,                 # set to index of '_' in your vocab
        emb_dropout = 0.1,
        use_local_mixer = True,
        local_kernel_size= 3,
        tie_weights = True,
    ):
        super().__init__()
        assert d_model % nhead == 0, "d_model must be divisible by nhead"
        self.pad_id = pad_id
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos_enc = SinusoidalPositionalEncoding(d_model, max_len=max_len)
        self.emb_dropout = nn.Dropout(emb_dropout)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            enc_layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(d_model, eps=layer_norm_eps),
        )
        self.local = LocalCNN(d_model, kernel_size=local_kernel_size, dropout=dropout) if use_local_mixer else None

        self.norm_out = nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.dropout = nn.Dropout(dropout)
        # lm_head layer 
        self.lm_head = nn.Linear(d_model, vocab_size, bias=True)

        # init & weight tying
        self._init_weights()
        if tie_weights:
            self.lm_head.weight = self.embedding.weight

        # ensure PAD row is zeroed (padding_idx stops grads; this sets initial value)
        with torch.no_grad():
            self.embedding.weight[self.pad_id].zero_()

    def _init_weights(self):
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.lm_head.bias)

    def forward(self, input_ids) :
 
        pad_mask = (input_ids == self.pad_id)  

        x = self.embedding(input_ids)          # (B, L, D)
        x = self.pos_enc(x)                    # (B, L, D)
        x = self.emb_dropout(x)

        x = self.encoder(x, src_key_padding_mask=pad_mask)  # (B, L, D)

        if self.local is not None:
            x = self.local(x)                  # small local residual

        x = self.norm_out(x)
        x = self.dropout(x)
        logits = self.lm_head(x)               # (B, L, V)
        return logits


@dataclass
class TrainConfig:
    epochs: int = 200
    lr: float = 3e-4
    grad_clip: float = 1.0
    log_every: int = 3
    amp: bool = True
    save_dir: str = "checkpoints"
    model_name: str = ".pt"
    use_dataparallel: bool = True  # wrap with nn.DataParallel if multiple GPUs

class Trainer:
    def __init__(
        self,
        model:  TransformerHangman, 
        device: torch.device,
        cfg: TrainConfig = TrainConfig(),
    ):
        self.device = device
        self.cfg = cfg

        # DataParallel (optional)
        if torch.cuda.device_count() > 1 and self.cfg.use_dataparallel:
            model = nn.DataParallel(model)

        self.model = model.to(self.device)
        self.criterion = nn.CrossEntropyLoss(ignore_index=-100000)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.cfg.lr)
        self.scaler = GradScaler(enabled=self.cfg.amp)

        os.makedirs(self.cfg.save_dir, exist_ok=True)

    # ------------- Save / Load -------------
    def _model_state_dict(self):
        if isinstance(self.model, nn.DataParallel):
            return self.model.module.state_dict()
        return self.model.state_dict()

    def save(self, tag: Optional[str] = None):
        name = self.cfg.model_name if tag is None else f"{os.path.splitext(self.cfg.model_name)[0]}_{tag}.pt"
        ckpt_path = os.path.join(self.cfg.save_dir, name)
        torch.save(
            {
                "model_state": self._model_state_dict(),
                "optimizer_state": self.optimizer.state_dict(),
                "config": self.cfg.__dict__,
            },
            ckpt_path,
        )
        return ckpt_path

    def load(self, path):
        ckpt = torch.load(path, map_location=self.device)
        state = ckpt.get("model_state", ckpt)
        if isinstance(self.model, nn.DataParallel):
            self.model.module.load_state_dict(state)
        else:
            self.model.load_state_dict(state)
        if "optimizer_state" in ckpt:
            self.optimizer.load_state_dict(ckpt["optimizer_state"])
        return ckpt

    # ------------- Train / Eval loops -------------
    def train_epoch(self, loader):
        self.model.train()
        total_loss, n = 0, 0
        for step, (inp, out) in enumerate(loader, 1):
            inp = inp.to(self.device, non_blocking=True)
            out = out.to(self.device, non_blocking=True)

            self.optimizer.zero_grad(set_to_none=True)
            if self.cfg.amp:
                with autocast():
                    logits = self.model(inp)
                    loss = self.criterion(logits.view(-1, logits.size(-1)), out.view(-1))
                self.scaler.scale(loss).backward()
                if self.cfg.grad_clip is not None:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                logits = self.model(inp)
                loss = self.criterion(logits.view(-1, logits.size(-1)), out.view(-1))
                loss.backward()
                if self.cfg.grad_clip is not None:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
                self.optimizer.step()

            total_loss += loss.item()
            n += 1
            if self.cfg.log_every and (step % self.cfg.log_every == 0):
                print(f" step {step:6d} | loss {total_loss/n:.4f}")

        return total_loss / n

    def fit(self, train_loader):

        best_path = None
        
        for epoch in range(1, self.cfg.epochs + 1):
            tr_loss = self.train_epoch(train_loader)            
            print(f"[Epoch {epoch:03d}/{self.cfg.epochs}] train_loss={tr_loss:.4f}")
      
        return best_path
