import csv
import json
import threading
import urllib.request

import pytest

from roman_sentiment import SentimentModel, analyze, normalize, predict, tokenize
from roman_sentiment.cli import main
from roman_sentiment.model import cross_validate, load_csv


# ---------- text ----------

def test_spelling_variants_map_to_one_word():
    assert normalize("Bohot ACCHA") == ["bohat", "acha"]
    assert normalize("bahut achha") == ["bohat", "acha"]


def test_stretched_words():
    assert normalize("boooohat achaaaa") == ["bohat", "acha"]


def test_negation_after_word():
    assert "NOT_acha" in tokenize("khana acha nahi tha")
    assert "acha" not in tokenize("khana acha nahi tha")


def test_negation_at_start_goes_forward():
    assert tokenize("not recommended", bigrams=False)[0] == "NOT_recommended"


def test_contrast_counts_second_half_twice():
    toks = tokenize("late thi lekin zabardast tha", bigrams=False)
    assert toks.count("zabardast") == 2 and toks.count("late") == 1


def test_lexicon_flips_with_negation():
    assert "LEX_NEG" in tokenize("acha nahi tha")
    assert "LEX_POS" in tokenize("bura nahi tha")


# ---------- model ----------

@pytest.mark.parametrize("text,label", [
    ("khana bohat acha tha", "pos"),
    ("bohot zabardast service", "pos"),
    ("paisay zaya ho gaye", "neg"),
    ("khana bohot accha nhi tha", "neg"),
    ("delivery late thi lekin taste zabardast tha", "pos"),
    ("not recommended", "neg"),
])
def test_builtin_model(text, label):
    assert predict(text) == label


def test_analyze_fields():
    r = analyze("rider bohat tameez wala tha")
    assert set(r) >= {"label", "confidence", "probabilities", "word_scores"}
    assert abs(sum(r["probabilities"].values()) - 1) < 1e-3


def test_cross_validation_is_reasonable():
    r = cross_validate(*load_csv())
    assert r["accuracy"] > 0.8


def test_save_and_load_give_same_answers(tmp_path):
    texts, labels = load_csv()
    m = SentimentModel().fit(texts, labels)
    path = tmp_path / "model.json"
    m.save(path)
    m2 = SentimentModel.load(path)
    for t in texts[:30]:
        assert m.predict_proba(t) == pytest.approx(m2.predict_proba(t))


def test_custom_labels():
    m = SentimentModel().fit(["acha", "zabardast", "bura", "bekaar", "theek theek"],
                             ["happy", "happy", "sad", "sad", "meh"])
    assert m.predict("bohat acha") == "happy"


def test_one_label_is_an_error():
    with pytest.raises(ValueError):
        SentimentModel().fit(["a", "b"], ["pos", "pos"])


# ---------- cli ----------

def test_cli_predict_json(capsys):
    main(["predict", "--json", "khana acha tha"])
    assert json.loads(capsys.readouterr().out)["label"] == "pos"


def test_cli_batch(tmp_path, capsys):
    src = tmp_path / "in.csv"
    src.write_text("id,comment\n1,bohat acha\n2,bohat bura\n", encoding="utf-8")
    out = tmp_path / "out.csv"
    main(["batch", str(src), "-c", "comment", "-o", str(out)])
    rows = list(csv.DictReader(open(out, encoding="utf-8")))
    assert [r["sentiment"] for r in rows] == ["pos", "neg"]


def test_cli_train_then_predict(tmp_path, capsys):
    data = tmp_path / "d.csv"
    data.write_text("review,stars\nzabardast cheez,good\nkamaal hai,good\nbakwaas hai,bad\nfazool cheez,bad\n",
                    encoding="utf-8")
    model = tmp_path / "m.json"
    main(["train", str(data), "--text-col", "review", "--label-col", "stars", "-o", str(model)])
    capsys.readouterr()
    main(["predict", "-m", str(model), "kamaal"])
    assert capsys.readouterr().out.startswith("good")


# ---------- server ----------

def test_server_api():
    from http.server import ThreadingHTTPServer
    from roman_sentiment.model import default_model
    from roman_sentiment.server import make_handler

    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(default_model()))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        req = urllib.request.Request(base + "/api/predict", data=json.dumps({"texts": ["bohat acha", "bohat bura"]}).encode(),
                                     headers={"Content-Type": "application/json"})
        res = json.loads(urllib.request.urlopen(req).read())
        assert [r["label"] for r in res["results"]] == ["pos", "neg"]
        page = urllib.request.urlopen(base + "/").read().decode()
        assert "Roman Urdu Sentiment" in page
    finally:
        srv.shutdown()
