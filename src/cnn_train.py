"""Training loop for B2. Train on the frozen TRAIN split; model selection on VALIDATION PR-AUC only.
The TEST split is never touched here. Hard wall-clock budget (default 30 min, per proposal)."""
import argparse, json, time
import numpy as np, torch, torch.nn as nn
from src.data_io import load_splits
from src.cnn_tokenizer import Tokenizer
from src.cnn_data import make_loader
from src.cnn_model import TextCNN
from src.metrics import evaluate_validation_rule
from sklearn.metrics import average_precision_score

def predict(model, loader):
    model.eval(); out = []
    with torch.no_grad():
        for x, _ in loader: out.append(torch.sigmoid(model(x)).numpy())
    return np.concatenate(out)

def train(epochs=8, batch_size=64, lr=1e-3, seed=42, budget_s=1800, patience=3, max_train=None, tag="cnn"):
    torch.manual_seed(seed); np.random.seed(seed); torch.set_num_threads(2)
    sp = load_splits(); tr, va = sp["train"], sp["val"]
    if max_train: tr = tr.sample(n=max_train, random_state=seed).reset_index(drop=True)
    tok = Tokenizer.fit(tr.text); tok.save(f"artifacts/{tag}_vocab.json")      # vocab fit on train only
    ltr, lva = make_loader(tr, tok, batch_size, True, seed), make_loader(va, tok, 256)
    model = TextCNN(len(tok.vocab)); opt = torch.optim.Adam(model.parameters(), lr=lr); lossf = nn.BCEWithLogitsLoss()
    t0, best, bad, hist = time.time(), -1, 0, []
    for ep in range(1, epochs + 1):
        model.train(); tot = n = 0
        for x, y in ltr:
            opt.zero_grad(); loss = lossf(model(x), y); loss.backward(); opt.step(); tot += loss.item() * len(y); n += len(y)
            if time.time() - t0 > budget_s: break
        sv = predict(model, lva); pr = float(average_precision_score(va.label, sv))
        hist.append({"epoch": ep, "train_loss": tot / n, "val_pr_auc": pr, "elapsed_s": round(time.time() - t0, 1)}); print(hist[-1], flush=True)
        if pr > best: best, bad = pr, 0; torch.save(model.state_dict(), f"artifacts/{tag}.pt"); best_sv = sv
        else: bad += 1
        if bad >= patience or time.time() - t0 > budget_s: break
    res = evaluate_validation_rule(best_sv, va.label, best_sv, va.label)
    out = {"history": hist, "val_at_999pct_rule": res, "n_train_used": len(tr), "vocab_size": len(tok.vocab),
           "params": sum(p.numel() for p in model.parameters()), "seed": seed}
    json.dump(out, open(f"results/{tag}_val.json", "w"), indent=2); return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--epochs", type=int, default=8)
    a = ap.parse_args()
    r = train(epochs=2 if a.smoke else a.epochs, tag="cnn_smoke" if a.smoke else "cnn")
    v = r["val_at_999pct_rule"]; print({k: (round(v[k], 4) if isinstance(v[k], float) else v[k]) for k in ("threshold", "recall", "realized_fpr", "precision", "pr_auc", "tp", "fp")}, "params", r["params"])
