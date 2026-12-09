"""Custom vocabulary ("hotwords") for token-level speech models: SentencePiece-BPE encoding + a phrase tree.

The tree is the context graph used for contextual biasing of transducer models (icefall / NeMo phrase boosting):
a trie of the phrases' token sequences with Aho-Corasick failure links, so decoding can follow several partial
matches at once. Decoders ask `bonus(state, token)` for the extra score of a token and `step(state, token)` for
the next state. How the bonus is used (and how false insertions are prevented) is decided by the decoder.
"""
import re


class BPETokenizer:
    """SentencePiece BPE encoder in pure Python (no sentencepiece package needed).
    pieces: the model's vocabulary in id order; scores: SentencePiece scores (BPE: -merge_rank)."""

    def __init__(self, pieces, scores):
        self.pieces = pieces
        self.id = {p: i for i, p in enumerate(pieces)}
        self.score = {p: s for p, s in zip(pieces, scores)}

    @classmethod
    def from_vocab_file(cls, path):
        pieces, scores = [], []
        for line in open(path, encoding="utf-8"):
            p, _, s = line.rstrip("\n").partition("\t")
            pieces.append(p)
            scores.append(float(s or 0))
        return cls(pieces, scores)

    def encode_word(self, word):
        """One word (no spaces) -> token ids, with the word-start marker ▁. None if a character is unknown."""
        sym = ["▁"] + list(word)
        # attach the marker to the first character like SentencePiece does (▁ is a separate symbol before merges)
        while len(sym) > 1:
            best, bi = None, -1
            for i in range(len(sym) - 1):
                s = self.score.get(sym[i] + sym[i + 1])
                if s is not None and (best is None or s > best):
                    best, bi = s, i
            if bi < 0:
                break
            sym[bi:bi + 2] = [sym[bi] + sym[bi + 1]]
        if any(s not in self.id for s in sym):
            return None
        return [self.id[s] for s in sym]

    def encode(self, text):
        out = []
        for w in text.split():
            ids = self.encode_word(w)
            if ids is None:
                return None
            out += ids
        return out


DIGITS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]


def spoken_forms(phrase):
    """'MT5' -> ['MT5', 'MT 5', 'MT five', 'MT-five']: how a model may write letters followed by digits."""
    p = re.sub(r"\s+", " ", phrase.strip())
    out = [p]
    m = re.fullmatch(r"([A-Za-z]+)[\s-]?(\d)", p)
    if m:
        out += [f"{m.group(1)} {m.group(2)}", f"{m.group(1)} {DIGITS[int(m.group(2))]}",
                f"{m.group(1)}-{DIGITS[int(m.group(2))]}"]
    return out


def phrase_variants(phrase):
    """Spellings a model may produce for one custom word: spoken forms x (as typed, lower, Capitalised, UPPER).
    (Casing variants matter: the model's sub-word pieces differ by case, e.g. 'REDIS' vs 'Redis'.)"""
    out = []
    for f in spoken_forms(phrase):
        for v in (f, f.lower(), f[:1].upper() + f[1:], f.upper()):
            if v and v not in out:
                out.append(v)
    return out


def special_casing(word):
    """True for words whose spelling carries information (PostgreSQL, MT5, API, WebSocket), not for ordinary
    words typed with a capital (Deposit, Margin)."""
    return word != word.lower() and word != word[:1].upper() + word[1:].lower()


def parse_custom_words(text):
    """'MT5, MetaTrader; PostgreSQL\nRedis' -> ['MT5', 'MetaTrader', 'PostgreSQL', 'Redis']"""
    return [w.strip() for w in re.split(r"[,;\n]", text or "") if w.strip()]


class ContextGraph:
    def __init__(self, token_seqs, token_bonus=1.5):
        self.token_bonus = token_bonus
        self.children = [{}]          # node -> {token: child}
        self.fail = [0]
        self.depth = [0]
        self.end = [False]
        for seq in token_seqs:
            n = 0
            for t in seq:
                if t not in self.children[n]:
                    self.children.append({})
                    self.fail.append(0)
                    self.depth.append(self.depth[n] + 1)
                    self.end.append(False)
                    self.children[n][t] = len(self.children) - 1
                n = self.children[n][t]
            self.end[n] = True
        # Aho-Corasick failure links (breadth first)
        queue = list(self.children[0].values())
        while queue:
            n = queue.pop(0)
            for t, c in self.children[n].items():
                f = self.fail[n]
                while f and t not in self.children[f]:
                    f = self.fail[f]
                self.fail[c] = self.children[f].get(t, 0) if self.children[f].get(t, 0) != c else 0
                queue.append(c)

    @property
    def empty(self):
        return len(self.children) == 1

    def step(self, state, token):
        n = state
        while n and token not in self.children[n]:
            n = self.fail[n]
        return self.children[n].get(token, 0)

    def bonus_tokens(self, state):
        """{token: bonus} for every token that extends a phrase from this state (incl. via failure links and root)."""
        out, n = {}, state
        while True:
            for t in self.children[n]:
                out.setdefault(t, self.token_bonus)
            if n == 0:
                break
            n = self.fail[n]
        return out

    def in_phrase(self, state):
        return state != 0 and not self.end[state]


def apply_spelling(text, words):
    """Write custom words the way the user typed them, when the output already contains them in another form:
    'REDIS' -> 'Redis', 'MT five' / 'MT-five' -> 'MT5'. Only for words with special spelling (see special_casing,
    or containing digits); ordinary words keep the model's casing. Nothing is added or removed."""
    if not words or not text:
        return text
    for w in words:
        if not (special_casing(w) or re.search(r"\d", w)):
            if len(w) > 1 and w != w.upper():         # 'REDIS' (from the upper-case variant) -> 'Redis'
                text = re.sub(r"(?<![\w-])" + re.escape(w.upper()) + r"(?![\w-])", w, text)
            continue
        for form in spoken_forms(w):
            parts = [re.escape(x) for x in re.split(r"[\s-]+", form)]
            pat = r"(?<![\w-])" + r"[\s-]*".join(parts) + r"(?![\w-])"
            text = re.sub(pat, w, text, flags=re.IGNORECASE)
    return text


def build_graph(words, tokenizer, token_bonus=1.5):
    seqs, used = [], []
    for w in words:
        added = False
        for v in phrase_variants(w):
            ids = tokenizer.encode(v)
            if ids:
                seqs.append(ids)
                added = True
        if added:
            used.append(w)
    return ContextGraph(seqs, token_bonus), used
