"""Minimal pure-Python CLIP BPE tokenizer (matches openai CLIP SimpleTokenizer)."""
import gzip, html, json, os, re, unicodedata

try:
    import ftfy
    def basic_clean(text):
        return ftfy.fix_text(text)
except Exception:
    def basic_clean(text):
        return html.unescape(html.unescape(text)).strip()


def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("\xa1"), ord("\xac") + 1)) + list(range(ord("\xae"), ord("\xff") + 1))
    cs = bs[:]
    n = 0
    for b in range(2 ** 8):
        if b not in bs:
            bs.append(b); cs.append(2 ** 8 + n); n += 1
    return dict(zip(bs, [chr(n) for n in cs]))


def get_pairs(word):
    pairs = set()
    prev = word[0]
    for ch in word[1:]:
        pairs.add((prev, ch)); prev = ch
    return pairs


class SimpleTokenizer:
    def __init__(self, bpe_ranks, encoder, bpe_merge, cache=None):
        self.byte_encoder = bytes_to_unicode()
        self.byte_decoder = {v: k for k, v in self.byte_encoder.items()}
        merges = bpe_merge.split("\n")
        merges = [tuple(merge.split()) for merge in merges]
        self.bpe_ranks = dict(zip(merges, range(len(merges))))
        self.cache = cache or {}
        self.encoder = encoder
        # Python's re does not support \p{L}; use a compatible unicode pattern
        # (letters via [^\W\d_], single digits via \d, other non-space symbols).
        self.pat = re.compile(r"""<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[^\W\d_]+|\d|[^\s\w]+""", re.IGNORECASE)
        self.sot = "<|startoftext|>"
        self.eot = "<|endoftext|>"
        self.sot_token = encoder[self.sot]
        self.eot_token = encoder[self.eot]

    @classmethod
    def from_files(cls, folder):
        with open(os.path.join(folder, "vocab.json"), encoding="utf-8") as f:
            encoder = json.load(f)
        with open(os.path.join(folder, "merges.txt"), encoding="utf-8") as f:
            bpe_merge = f.read()
        return cls(None, encoder, bpe_merge)

    def bpe(self, token):
        if token in self.cache:
            return self.cache[token]
        # CLIP's original regex uses \p{L}/\p{N}; fall back to a compatible split
        word = tuple(token[:-1]) + (token[-1] + "</w>",)
        pairs = get_pairs(word)
        if not pairs:
            return token + "</w>"
        while True:
            bigram = min(pairs, key=lambda pair: self.bpe_ranks.get(pair, float("inf")))
            if bigram not in self.bpe_ranks:
                break
            first, second = bigram
            new_word = []
            i = 0
            while i < len(word):
                try:
                    j = word.index(first, i)
                except ValueError:
                    new_word.extend(word[i:]); break
                new_word.extend(word[i:j]); i = j
                if word[i] == first and i < len(word) - 1 and word[i + 1] == second:
                    new_word.append(first + second); i += 2
                else:
                    new_word.append(word[i]); i += 1
            word = tuple(new_word)
            if len(word) == 1:
                break
            else:
                pairs = get_pairs(word)
        word = " ".join(word)
        self.cache[token] = word
        return word

    def encode(self, text):
        bpe_tokens = []
        text = unicodedata.normalize("NFC", basic_clean(text)).lower()
        text = re.sub(r"\s+", " ", text).strip()
        for token in self.pat.findall(text):
            token = "".join(self.byte_encoder[b] for b in token.encode("utf-8"))
            bpe_tokens.extend(self.encoder[bpe_token] for bpe_token in self.bpe(token).split(" "))
        return [self.sot_token] + bpe_tokens + [self.eot_token]

    def encode_padded(self, texts, context_length=77):
        ids = []
        for t in texts:
            toks = self.encode(t)[:context_length]
            toks += [0] * (context_length - len(toks))
            ids.append(toks)
        return ids
