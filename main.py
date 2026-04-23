
import argparse
import os
import torch
from model2 import *


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dictionary_path", type=str,default="words_250000_train.txt")
    ap.add_argument("--max_length", type=int, default=35)
    ap.add_argument("--mask_prob", type=float, default=0.6)
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--save_dir", type=str, default="checkpoints")
    ap.add_argument("--model_name", type=str, default="hangman.pt")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--mode", type=str, default="train")
    ap.add_argument("--checkpoint", type=str, default="")
    ap.add_argument("--topk", type=int, default=3)
    return ap.parse_args()

def build_model(vocab_size: int, max_len: int = 35) :
    """
    return TransformerHangman(
        vocab_size=vocab_size,
        d_model=128,
        nhead=4,
        num_layers=6,
        dim_feedforward=512,
        max_len=max_len,
        dropout=0.1,
    )
    """
    
    return TransformerHangman(
    
        vocab_size,
        d_model= 512,
        nhead = 8,
        num_layers = 4,
        dim_feedforward = 1024,
        max_len= max_len,
        dropout = 0.1,
        layer_norm_eps = 1e-5,  
        use_local_conv= True,
        conv_kernel_size =3 ,
    )
    
    
def train(args):
    # Load words and make loaders
    words = load_dictionary(args.dictionary_path, max_length=args.max_length)
    vocab, train_loader, val_loader, test_loader = make_loaders(
        words,
        mask_prob=args.mask_prob,
        max_length=args.max_length,
        loader_cfg=None if args.batch_size == 128 else None,  # default config is fine
    )

    device = torch.device(args.device)
    model = build_model(vocab_size=len(vocab.tokens), max_len=max(20, args.max_length + 2))

    trainer = Trainer(
        model=model,
        device=device,
        cfg=TrainConfig(
            epochs=args.epochs,
            lr=args.lr,
            save_dir=args.save_dir,
            model_name=args.model_name,
            amp=True,
            use_dataparallel=True,
            log_every=200,
            grad_clip=1.0,
        ),
    )

    # Optionally resume / load
    if args.checkpoint:
        print(f"Loading checkpoint from: {args.checkpoint}")
        trainer.load(args.checkpoint, strict=True)

    if args.mode == "train":
        best = trainer.fit(train_loader)
   
if __name__ == "__main__":
    args = parse_args()

    train(args)


