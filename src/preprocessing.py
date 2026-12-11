"""Text cleaning, normalization, tokenization, negation-aware stopword filtering, and lemmatization."""

from __future__ import annotations

import html
import re
from typing import Iterable, List, Optional, Set

import nltk
from nltk.stem import WordNetLemmatizer


# Negation cues must be preserved for sentiment analysis ("not good" != "good")
NEGATION_WORDS: Set[str] = {
    "no",
    "not",
    "nor",
    "never",
    "neither",
    "none",
    "nothing",
    "nowhere",
    "hardly",
    "barely",
    "scarcely",
    "without",
    "cannot",
    "cant",
    "can't",
    "dont",
    "don't",
    "didnt",
    "didn't",
    "doesnt",
    "doesn't",
    "wont",
    "won't",
    "wouldnt",
    "wouldn't",
    "couldnt",
    "couldn't",
    "shouldnt",
    "shouldn't",
    "isnt",
    "isn't",
    "arent",
    "aren't",
    "wasnt",
    "wasn't",
    "werent",
    "weren't",
    "havent",
    "haven't",
    "hasnt",
    "hasn't",
    "hadnt",
    "hadn't",
}

# Lightweight fallback English stopwords if NLTK corpus is unavailable offline
FALLBACK_STOPWORDS: Set[str] = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "as", "at", "be", "because", "been", "before", "being", "below",
    "between", "both", "but", "by", "could", "did", "do", "does", "doing", "down",
    "during", "each", "few", "for", "from", "further", "had", "has", "have",
    "having", "he", "her", "here", "hers", "herself", "him", "himself", "his",
    "how", "i", "if", "in", "into", "is", "it", "its", "itself", "just", "me",
    "more", "most", "my", "myself", "of", "off", "on", "once", "only", "or",
    "other", "our", "ours", "ourselves", "out", "over", "own", "s", "same", "she",
    "should", "so", "some", "such", "t", "than", "that", "the", "their", "theirs",
    "them", "themselves", "then", "there", "these", "they", "this", "those",
    "through", "to", "too", "under", "until", "up", "very", "was", "we", "were",
    "what", "when", "where", "which", "while", "who", "whom", "why", "will",
    "with", "you", "your", "yours", "yourself", "yourselves",
}

TOPIC_EXTRA_STOPWORDS: Set[str] = {
    "br", "amazon", "product", "item", "buy", "bought", "purchase", "purchased",
    "order", "ordered", "would", "could", "also", "really", "get", "got", "one",
    "two", "even", "much", "well", "good", "great", "like", "love", "use", "used",
    "make", "made", "just", "still", "thing", "way", "know", "think", "say",
    "said", "time", "tried", "try", "give", "find", "found",
}

_HTML_TAG_RE = re.compile(r"<.*?>")
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_POS_EMOTICON_RE = re.compile(r"(:\)|:-\)|:D|:-D|\^\^|❤️|👍|😊|😍|😁|⭐)")
_NEG_EMOTICON_RE = re.compile(r"(:\(|:-\(|:'\(|D:|👎|😞|😠|😡|💔|😢)")
_NON_ALPHA_RE = re.compile(r"[^a-zA-Z0-9\s'_]")
_WHITESPACE_RE = re.compile(r"\s+")
_TOKEN_RE = re.compile(r"[a-zA-Z_]+(?:'[a-zA-Z_]+)?")


def ensure_nltk_resources(download_if_missing: bool = False) -> None:
    """Verify required NLTK corpora exist, optionally downloading them."""
    resources = [
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet"),
        ("corpora/omw-1.4", "omw-1.4"),
        ("tokenizers/punkt_tab", "punkt_tab"),
    ]
    for path, pkg in resources:
        try:
            nltk.data.find(path)
        except (LookupError, OSError):
            if download_if_missing:
                try:
                    nltk.download(pkg, quiet=True)
                except Exception:
                    pass


def get_stopwords(preserve_negations: bool = True) -> Set[str]:
    """Return English stopwords, retaining negation words when requested."""
    try:
        from nltk.corpus import stopwords

        sw = set(stopwords.words("english"))
    except (LookupError, OSError):
        sw = set(FALLBACK_STOPWORDS)

    if preserve_negations:
        sw = sw - NEGATION_WORDS
    return sw


class TextPreprocessor:
    """Configurable NLP text preprocessor with cleaning, tokenization, and lemmatization."""

    def __init__(
        self,
        preserve_negations: bool = True,
        handle_emoticons: bool = True,
        use_lemmatizer: bool = True,
        min_token_len: int = 2,
    ) -> None:
        self.preserve_negations = preserve_negations
        self.handle_emoticons = handle_emoticons
        self.use_lemmatizer = use_lemmatizer
        self.min_token_len = min_token_len
        self.stopwords = get_stopwords(preserve_negations=preserve_negations)
        self._lemmatizer: Optional[WordNetLemmatizer] = None
        self._lemma_cache: dict[str, str] = {}
        if use_lemmatizer:
            try:
                nltk.data.find("corpora/wordnet")
                lem = WordNetLemmatizer()
                lem.lemmatize("reviews")
                self._lemmatizer = lem
            except (LookupError, OSError):
                self._lemmatizer = None

    def _lemmatize(self, token: str) -> str:
        if self._lemmatizer is None:
            return token
        cached = self._lemma_cache.get(token)
        if cached is not None:
            return cached
        res = self._lemmatizer.lemmatize(token)
        if len(self._lemma_cache) < 100000:
            self._lemma_cache[token] = res
        return res

    def clean_text(self, text: object) -> str:
        """Clean raw review text while preserving negation cues and basic readability."""
        if text is None:
            return ""
        s = html.unescape(str(text))
        if self.handle_emoticons:
            s = _POS_EMOTICON_RE.sub(" positive_emoji ", s)
            s = _NEG_EMOTICON_RE.sub(" negative_emoji ", s)
        s = _HTML_TAG_RE.sub(" ", s)
        s = _URL_RE.sub(" ", s)
        s = s.lower()
        s = _NON_ALPHA_RE.sub(" ", s)
        s = _WHITESPACE_RE.sub(" ", s).strip()
        return s

    def tokenize(self, cleaned_text: str) -> List[str]:
        """Tokenize cleaned text into alphabetic/contraction tokens."""
        return _TOKEN_RE.findall(cleaned_text)

    def normalize_tokens(
        self,
        tokens: Iterable[str],
        extra_stopwords: Optional[Set[str]] = None,
    ) -> List[str]:
        """Remove stopwords (except negations) and optionally lemmatize tokens."""
        blocked = self.stopwords if not extra_stopwords else (self.stopwords | extra_stopwords)
        out: List[str] = []
        for tok in tokens:
            if len(tok) < self.min_token_len:
                continue
            if tok in blocked:
                continue
            if self._lemmatizer is not None:
                tok = self._lemmatize(tok)
            if tok not in blocked and len(tok) >= self.min_token_len:
                out.append(tok)
        return out

    def preprocess(
        self,
        text: object,
        remove_stopwords: bool = True,
        extra_stopwords: Optional[Set[str]] = None,
    ) -> str:
        """Run full cleaning -> tokenization -> stopword filtering -> lemmatization."""
        cleaned = self.clean_text(text)
        if not remove_stopwords and self._lemmatizer is None:
            return cleaned
        tokens = self.tokenize(cleaned)
        if remove_stopwords:
            tokens = self.normalize_tokens(tokens, extra_stopwords=extra_stopwords)
        elif self._lemmatizer is not None:
            tokens = [self._lemmatize(t) for t in tokens if len(t) >= self.min_token_len]
        return " ".join(tokens)

    def preprocess_batch(
        self,
        texts: Iterable[object],
        remove_stopwords: bool = True,
        extra_stopwords: Optional[Set[str]] = None,
    ) -> List[str]:
        """Preprocess a sequence of texts efficiently."""
        return [
            self.preprocess(t, remove_stopwords=remove_stopwords, extra_stopwords=extra_stopwords)
            for t in texts
        ]


_DEFAULT_CLEANER: Optional[TextPreprocessor] = None


def clean_text(text: object) -> str:
    """Module-level convenience function matching the Phase 1 baseline cleaning signature."""
    global _DEFAULT_CLEANER
    if _DEFAULT_CLEANER is None:
        _DEFAULT_CLEANER = TextPreprocessor(handle_emoticons=False, use_lemmatizer=False)
    return _DEFAULT_CLEANER.clean_text(text)
