# roman-urdu-sentiment

![tests](https://github.com/mirmueezakhtar/roman-urdu-sentiment/actions/workflows/tests.yml/badge.svg)

Sentiment analysis (positive / negative) for **Roman Urdu**: the "khana bohat acha tha" kind of text that Pakistani reviews, comments and WhatsApp messages are full of.

You can use it as a Python library, as a command line tool, on a whole CSV file, or as a small web app with a JSON API. There are no dependencies and no downloads. The model is a Naive Bayes I wrote from scratch, and it trains on the bundled data in a few milliseconds.

![screenshot](docs/screenshot.png)

Most sentiment tools only work on English or Urdu script. Roman Urdu has no fixed spelling (`bohat` / `bohot` / `bahut` / `bht`), mixes English in, and says "not" in a different place, so English models do badly on it. I built this for my NLP course and then made it usable.

## Install

```bash
pip install git+https://github.com/mirmueezakhtar/roman-urdu-sentiment.git
```

Python 3.10+.

## Use it from Python

```python
from roman_sentiment import predict, analyze

predict("khana bohot accha nhi tha")       # 'neg'
predict("rider bohat tameez wala tha")     # 'pos'

analyze("delivery late thi lekin taste zabardast tha")
# {'label': 'pos', 'confidence': 0.9997, 'probabilities': {...},
#  'word_scores': [('delivery', 0.48), ('late', -1.13), ('zabardast', 2.36), ...], ...}
```

## Command line

```bash
$ roman-sentiment predict -e "khana bohot accha nhi tha" "seller ne bohat jaldi reply kiya"
neg    90%  khana bohot accha nhi tha
           - LEX_NEG (-2.71)
           - NOT_acha (-1.42)
           + bohat (+0.88)
           + khana (+0.42)
pos   100%  seller ne bohat jaldi reply kiya
           + LEX_POS (+2.79)
           + jaldi (+1.58)
           + bohat (+0.88)
           + reply (+0.66)
           - kiya (-0.32)
           - seller (-0.03)
```

`-e` shows which words decided the result. `LEX_POS` / `LEX_NEG` is the word-list signal (explained below).

**A whole CSV** (for example comments exported from a Facebook page or Daraz reviews). This adds `sentiment` and `confidence` columns:

```bash
$ roman-sentiment batch examples/comments.csv --column comment -o result.csv
wrote 4 rows to result.csv (neg: 2, pos: 2)
```

```
id,comment,sentiment,confidence
1,bohot acha seller hai jaldi bheja,pos,1.000
2,product toota hua mila paisay wapis karo,neg,0.948
3,"theek hai, lekin price thoda zyada hai",pos,0.798
4,worst service kabhi order nahi karna,neg,0.999
```

You can also pipe text in, one sentence per line: `cat comments.txt | roman-sentiment predict`.

## Web app and API

```bash
roman-sentiment serve --port 8000
```

Open http://127.0.0.1:8000 for the page in the screenshot. The same server has an API:

```bash
curl -s localhost:8000/api/predict -d '{"text": "bohat bakwas service"}'
# {"text": "bohat bakwas service", "label": "neg", "confidence": 0.83, ...}

curl -s localhost:8000/api/predict -d '{"texts": ["bohat acha", "bohat bura"]}'
# {"results": [{"label": "pos", ...}, {"label": "neg", ...}]}
```

It uses only the standard library `http.server`, so it's fine for a demo, a class project or an internal tool. If you put it on the internet, run it behind nginx or similar.

## Train it on your own data

Any CSV with a text column and a label column works, and labels don't have to be `pos`/`neg`:

```bash
roman-sentiment eval  --data my_reviews.csv --mistakes          # check accuracy first
roman-sentiment train my_reviews.csv --text-col review --label-col stars -o my_model.json
roman-sentiment predict -m my_model.json "kamaal ki cheez hai"
roman-sentiment serve   -m my_model.json
```

## How good is it?

On the bundled 305 labeled sentences (food, delivery, rides, phones, banks, internet, university, hotels, clothes), with 5-fold cross validation:

```
$ roman-sentiment eval
accuracy: 89.8%

label    precision  recall    f1
neg           0.90    0.90  0.90
pos           0.89    0.90  0.90
```

How I got there (same 5-fold test each time):

| version | accuracy |
|---|---|
| plain Naive Bayes, 134 sentences | 77% |
| + more data (305 sentences) | 76% |
| + bigrams | 76% |
| + positive/negative word lists | 88.5% |
| + better negation (`nahi` goes to the word before it) | **89.8%** |

More data on its own didn't help, because most words still only appeared once or twice. The word lists helped the most.

Be careful with the number. The sentences are short and I wrote them myself, so real comments (long, sarcastic, mixed topics) will score lower. Sarcasm ("wah kya service hai, 3 ghante baad aaya") fools it completely.

## How it works

**1. Normalize spelling.** There's a map of common variants: `bohot/bahut/bht → bohat`, `accha/achha → acha`, `nhi/nai/nahin → nahi`, and so on. Stretched words are squeezed (`boooohat → bohat`). This is in `text.py` (`SPELLINGS`) and is the easiest place to improve things.

**2. Negation.** `khana acha nahi tha` should not count as "acha". `nahi` is attached to the word before it, so this becomes `NOT_acha`. If `nahi`/`not` is the first word, it goes to the next word instead (`not recommended → NOT_recommended`).

**3. "Lekin" / "magar".** The part after "but" usually decides the feeling ("late thi **lekin** taste zabardast tha"), so those words are counted twice.

**4. Word lists.** There are about 150 hand-picked positive and negative words. Each one also adds a shared `LEX_POS` / `LEX_NEG` token, and the model learns how much to trust it. This way a word that showed up once in training, like "fraud", still counts.

**5. Naive Bayes.** For each label:

```
score(label) = log P(label) + sum over words of log P(word | label)
P(word | label) = (count(word, label) + 1) / (total words in label + vocabulary size)
```

The `+1` (Laplace smoothing) stops a word from making the whole probability 0 just because it never appeared with that label. Logs are used because multiplying many small numbers underflows to 0. The scores are turned back into probabilities with softmax for the confidence.

**6. Evaluation.** 5-fold cross validation: every sentence is tested once by a model that never saw it. With a small dataset a single train/test split is too random. On my first version one unlucky split gave 31%.

## Project layout

```
src/roman_sentiment/
    text.py          spelling map, negation, tokenizer, word lists
    model.py         Naive Bayes, save/load, cross validation
    cli.py           predict / batch / eval / train / serve
    server.py        web server + JSON API
    static/          the web page
    data/reviews.csv labeled training data
tests/               pytest
examples/            sample CSV for the batch command
```

## Tests

```bash
pip install -e . pytest
pytest
```

## Things I want to add

- [ ] A neutral class ("theek hai", "normal tha")
- [ ] More data from real public reviews
- [ ] Compare against sklearn + TF-IDF and a small fine-tuned model
- [ ] Use emoji as features (right now they are ignored)

## Contributing

The easiest way to help is to add rows to `src/roman_sentiment/data/reviews.csv` or spelling variants to `SPELLINGS` in `text.py`. Run `roman-sentiment eval` before and after, and open a PR if the number goes up.

## License

MIT
