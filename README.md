# roman-urdu-sentiment

Sentiment analysis (positive / negative) for **Roman Urdu** reviews, using a Naive Bayes classifier written from scratch in Python.

Most sentiment tutorials are for English. Pakistani reviews on Daraz, foodpanda, etc. are mostly in Roman Urdu ("khana acha tha", "delivery late thi"), so I wanted to see how far a simple model gets on that. I didn't use sklearn so I could see every step of the math.

## What's inside

```
nb.py              classifier + evaluation
data/reviews.csv   134 short reviews I wrote and labeled myself (68 pos, 66 neg)
```

No libraries needed, just Python 3.

## Run it

Evaluate with 5-fold cross validation:

```bash
python nb.py
```

Predict one sentence:

```bash
python nb.py "khana acha nahi tha"
# 'khana acha nahi tha' -> neg (74%)
# tokens: ['khana', 'NOT_acha']
```

## Results

```
sentences: 134  folds: 5
accuracy per fold: 74%  74%  78%  74%  85%
overall accuracy: 76.87%
precision (pos): 0.72   recall (pos): 0.90

most positive words: acha, achi, zabardast, fast, karunga, mazay, pasand, hal
most negative words: kharab, bekaar, bura, NOT_aaya, NOT_karunga, late, zaya, abhi
```

About 77%. That's okay for 134 sentences, but the model is clearly biased toward "pos" (recall 0.90 but precision 0.72). A lot of the negative mistakes are sentences like "staff rude tha" or "app bohat slow hai", where the negative word ("rude", "slow") only shows up once or twice in the data.

## How it works

**1. Tokenizing**
- lowercase, keep only letters
- remove common Roman Urdu stopwords (`hai`, `tha`, `ka`, `ki`, `mein`, `aur` ...)
- **negation handling**: `nahi` is attached to the word next to it, so "acha nahi" becomes `NOT_acha`. Without this, "acha nahi tha" was predicted positive because of "acha".

**2. Training**: count how many times each word appears in positive and in negative reviews.

**3. Predicting**: for each class:

```
score(class) = log P(class) + sum of log P(word | class)

P(word | class) = (count(word, class) + 1) / (total words in class + vocab size)
```

The `+1` is Laplace smoothing. Without it, a word that never appeared in the positive reviews would make P = 0 and kill the whole score. Logs are used because multiplying lots of small probabilities underflows to 0.

**4. Evaluation**: 5-fold cross validation. The data is split into 5 parts, and each part is used once as the test set while the model trains on the other 4. With a dataset this small, one random train/test split gave numbers that changed a lot depending on the split. My first try got 31% on one bad split.

## Problems / what I learned

- Roman Urdu spelling isn't fixed: `acha` / `achha` / `accha` are all the same word but count as different tokens. Normalizing spellings would probably help more than anything else.
- Small dataset = most words are seen only once or twice.
- Naive Bayes doesn't understand "lekin" (but). "late thi lekin taste zabardast tha" works only by luck.

## Ideas for later

- [ ] spelling normalization map (achha → acha, bohot → bohat)
- [ ] bigrams ("bohat acha", "time par")
- [ ] compare with sklearn `MultinomialNB` + TF-IDF to check my numbers
- [ ] get a real dataset (there's a Roman Urdu dataset on UCI)
