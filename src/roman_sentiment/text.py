"""Cleaning and tokenizing Roman Urdu.

The hard part of Roman Urdu is that there's no fixed spelling: "bohat",
"bohot", "bahut" and "bht" are all the same word. So the first step maps
common variants to one spelling.
"""

import re

# variant -> standard spelling. Not complete, add more as you find them.
SPELLINGS = {
    # very / a lot
    "bohot": "bohat", "bahut": "bohat", "bht": "bohat", "boht": "bohat", "buht": "bohat",
    # good
    "achha": "acha", "accha": "acha", "acha": "acha", "acchha": "acha", "achaa": "acha",
    "achhi": "achi", "acchi": "achi", "achay": "achi", "achhay": "achi", "achey": "achi", "achy": "achi",
    # not
    "nahin": "nahi", "nhi": "nahi", "nai": "nahi", "ni": "nahi", "nahe": "nahi", "nae": "nahi",
    "mat": "nahi", "na": "nahi", "not": "nahi", "never": "nahi", "dont": "nahi",
    # bad / useless
    "bekar": "bekaar", "bakwas": "bakwaas", "kharaab": "kharab", "khrab": "kharab",
    "ghatya": "ghatiya", "bura": "bura", "buri": "bura", "buray": "bura",
    # great
    "zbrdst": "zabardast", "zabrdast": "zabardast", "zaberdast": "zabardast",
    "kamal": "kamaal", "lajawaab": "lajawab", "behtreen": "behtareen", "bohtreen": "behtareen",
    # misc
    "thik": "theek", "thk": "theek", "tik": "theek",
    "mjhe": "mujhe", "muje": "mujhe", "mujhy": "mujhe",
    "pasnd": "pasand", "psnd": "pasand",
    "shukria": "shukriya", "shukriyaa": "shukriya", "thanks": "shukriya", "thx": "shukriya",
    "dobarah": "dobara", "dubara": "dobara",
    "mehenga": "mehnga", "mehanga": "mehnga", "mehngi": "mehnga",
    "ha": "hai", "hy": "hai", "he": "hai", "hain": "hai", "hn": "hai",
    "tha": "tha", "thy": "tha", "thi": "tha", "the": "tha",
    "k": "ke", "ki": "ke", "ka": "ke", "kay": "ke",
    "or": "aur", "r": "aur",
}

# filler words that carry no sentiment. "nahi" and "lekin" are NOT here on purpose.
STOPWORDS = {
    "hai", "tha", "ke", "ko", "se", "mein", "main", "me", "aur", "bhi", "is", "us",
    "ye", "yeh", "wo", "woh", "par", "pe", "ne", "hi", "kar", "kuch", "sab", "ab",
    "jo", "jaisa", "liye", "ho", "gaya", "gayi", "gaye", "raha", "rahi", "hua", "hui",
    "the", "a", "an", "is", "it", "was", "and", "of", "to",
}

# Small hand-made word lists. The model still learns its own weights, these
# just add one shared "positive word" / "negative word" token so that a rare
# word like "fraud" isn't a stranger even if it showed up once in training.
POSITIVE_WORDS = set("""
acha achi zabardast kamaal lajawab behtareen mazedar mazay mazah pasand khush
shukriya fast jaldi saaf fresh garam aaram asaan sasta wasool perfect original
mazboot naram madadgar helpful tameez sukoon recommend recommended excellent
amazing great good best love awesome nice satisfied faida smooth bright clear
theek sahi umeed behtar zaroor
""".split())
NEGATIVE_WORDS = set("""
bura kharab bekaar bakwaas ghatiya fazool zaya ganda gandi badboo thanda baasi
kachi sakht late slow rude batameezi fraud fake scam dhoka toota phat phati
mehnga zyada kam chota boring crash hang error band down masla shikayat
pachta naraz bad poor worst waste refund cancel galat dhundla halki khurdura
keeray garmi bhook gir udhar utar inkaar bhaga khatarnak
""".split())

NEGATION = "nahi"
# "delivery late thi LEKIN taste zabardast tha" - what comes after "but"
# usually decides the overall feeling, so those words get counted twice.
CONTRAST = {"lekin", "magar", "but", "balke"}


def normalize(text):
    text = text.lower()
    # people stretch words for emphasis: "boooohat achaaaa" -> "bohat acha"
    text = re.sub(r"([a-z])\1{2,}", r"\1", text)
    words = re.findall(r"[a-z]+", text)
    return [SPELLINGS.get(w, w) for w in words]


def tokenize(text, bigrams=True):
    words = [w for w in normalize(text) if w not in STOPWORDS]

    # negation: "acha nahi" -> NOT_acha. In Roman Urdu "nahi" usually comes
    # right after the word it negates, so that's tried first. If it's the
    # first word ("nahi pasand aaya", "not recommended") it goes forward.
    tokens = []
    for w in words:
        if w != NEGATION:
            tokens.append(w)
        elif tokens and not tokens[-1].startswith("NOT_"):
            tokens[-1] = "NOT_" + tokens[-1]
        else:
            tokens.append("__NEG_NEXT__")
    fixed = []
    for w in tokens:
        if fixed and fixed[-1] == "__NEG_NEXT__":
            fixed[-1] = "NOT_" + w
        else:
            fixed.append(w)
    tokens = [w for w in fixed if w != "__NEG_NEXT__"]

    # contrast: drop "lekin" and count everything after it twice
    extra = []
    for i, w in enumerate(tokens):
        if w in CONTRAST:
            extra = tokens[i + 1:]
            tokens = tokens[:i] + tokens[i + 1:]
            break

    out = tokens + extra

    # lexicon signal (a negated positive word counts as negative and vice versa)
    for w in tokens + extra:
        neg = w.startswith("NOT_")
        base = w[4:] if neg else w
        if base in POSITIVE_WORDS:
            out.append("LEX_NEG" if neg else "LEX_POS")
        elif base in NEGATIVE_WORDS:
            out.append("LEX_POS" if neg else "LEX_NEG")
    if bigrams:
        out += [f"{a}_{b}" for a, b in zip(tokens, tokens[1:])]
    return out
