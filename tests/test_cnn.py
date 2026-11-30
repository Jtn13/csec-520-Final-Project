import torch
from src.cnn_tokenizer import Tokenizer, tokenize
from src.cnn_model import TextCNN

def test_tokenizer_fit_train_only_and_length():
    tok = Tokenizer.fit(["free money <num> click url_evil_com", "free money now now"], min_freq=1)
    assert "zebra" not in tok.vocab and len(tok.encode("a " * 1000)) == 256
    assert tok.encode("zebra")[0] == 1            # unseen token -> <unk>
    assert "url_evil_com" in tokenize("go to url_evil_com now")

def test_model_shape_and_arch():
    m = TextCNN(100)
    assert m(torch.randint(0, 100, (4, 256))).shape == (4,)
    assert [c.kernel_size[0] for c in m.convs] == [3, 4, 5] and m.emb.embedding_dim == 128
    assert all(c.out_channels == 128 for c in m.convs) and m.fc.out_features == 64 and m.drop.p == 0.3
