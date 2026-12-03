# text cleaning shared by clean_corpus.py, the kaggle notebooks and the analysis.
# human and ai text go through the same functions, so both are cleaned the same way.

import re
import unicodedata

MAX_WORDS = 450        # continuations are at most this long
MIN_HUMAN_WORDS = 400  # human continuations are at least this long
MIN_AI_WORDS = 300     # shorter ai continuations are not used


def nfc(text):
    # the same devanagari word can be stored with different code points, nfc makes them identical
    return unicodedata.normalize("NFC", text)


def squash(text):
    # all whitespace (newlines, tabs, double spaces) becomes one space
    return re.sub(r"\s+", " ", text).strip()


def n_words(text):
    return len(text.split())


def script_share(text, lang):
    # share of the letters that are in the right script: devanagari for hindi, latin for english
    dev = len(re.findall(r"[\u0900-\u097F]", text))
    lat = len(re.findall(r"[A-Za-z]", text))
    if dev + lat == 0:
        return 0.0
    if lang == "hi":
        return dev / (dev + lat)
    return lat / (dev + lat)


# ---------------------------------------------------------------- junk removal

# website junk in cc-news, removed wherever it appears
BOILERPLATE = [
    r"Get [\w ]{0,40}updates directly to your inbox \+ Subscribe Thank you for subscribing! "
    r"Could not subscribe, try again later Invalid Email",
    r"Advertisement Continue reading the main story",
    r"Continue reading the main story",
    r"Click here to read the full text on the original website\.?",
    r"Click here to [\w ]{1,30}",
    r"Follow us on (?:twitter|Twitter|facebook|Facebook|instagram|Instagram)[^.]{0,40}",
    r"Also,? [Ll]ike us on [Ff]acebook",
    r"Share this:(?: (?:Facebook|Twitter|WhatsApp|Google\+?|LinkedIn|Email|Print|Reddit|"
    r"Pinterest|Tumblr|Telegram|Skype|Pocket|More))+",
    r"This (?:post|article|story) (?:was|is) syndicated from [^.]*\.",
    r"\((?:Reporting|Writing|Additional reporting|Editing|Compiled)[^)]{0,200}\)",
    r"The video will start in \d+ Cancel",
    r"Sign up (?:for|to) [^.]{0,80}(?:newsletter|here)[^.]{0,40}\.?",
]

# english sentences with these words are website furniture and are removed whole
JUNK_SENTENCE = (r"(?i)\b(?:subscribe to|subscribe today|subscribing|sign up|signup|newsletter|"
                 r"click here|follow us on|privacy notice|privacy policy|invalid email|"
                 r"please re-enter|you agree to receive|continue reading|share this|"
                 r"terms of (?:use|service)|all rights reserved|copyright ©|©)")

URL = r"(?:https?://|www\.)\S+|pic\.twitter\.com/\S+|\b\S+\.(?:com|org|net|in)/\S*"

# chapter headings in gutenberg books: "CHAPTER VIII. EXPLORING", "CHAPTER THE TWENTY-FOURTH".
# only upper case (or "Chapter" + roman numeral), so "Chapter 11 bankruptcy" in news stays.
CHAPTER = (r"\b(?:CHAPTER|BOOK|PART)\b(?:[ —–\-]+[A-Z0-9][A-Z0-9’'\-,.]*(?=[ —–\-]|$))*"
           r"|\bChapter [IVXLC]+\b\.?")


def clean_text(text, lang):
    # removes things that are not part of the writing. returns the text as one line.
    text = squash(nfc(text))
    for pattern in BOILERPLATE:
        text = re.sub(pattern, " ", text)
    text = re.sub(URL, " ", text)
    text = re.sub(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b", " ", text)                        # emails
    text = re.sub(r"\[\s*(?:\d+|[a-z]|citation needed|उद्धरण आवश्यक)\s*\]", "", text)  # [2]
    text = re.sub(r"\[(?:Illustration|Footnote|Sidenote)[^\]]{0,300}\]", " ", text)
    text = re.sub(CHAPTER, " ", text)
    text = re.sub(r"\S+\.(?:jpg|jpeg|png|gif)\b(?: \(\d+K\))?", " ", text, flags=re.I)  # p162.jpg (89K)
    text = re.sub(r"(?<=[.!?”\"’] )[Aa]dvertisement(?= [A-Z“\"‘])", " ", text)       # lone "Advertisement"
    text = re.sub(r"\(\s*[;,:]\s*", "(", text)               # "(; born 1985)" -> "(born 1985)"
    text = re.sub(r"\(\s*(?:[;,:]\s*)*\)", "", text)          # empty brackets left by wikipedia
    text = re.sub(r"\s+([,.;:!?।])", r"\1", text)             # "word ." -> "word."
    text = squash(text)
    if lang == "en":
        sentences = split_sentences(text, lang)
        text = " ".join(s for s in sentences if not re.search(JUNK_SENTENCE, s))
    return text


def junk_reasons(text, lang):
    # reasons to drop a whole text because it is mostly not prose. empty list = keep it.
    reasons = []
    if len(re.findall(r"\|-|\|\||style=\"|scope=\"|bgcolor=|\{\{|\}\}", text)) >= 2:
        reasons.append("wiki_markup")
    if len(re.findall(r"\bCHAPTER\b|\bChapter [IVXLC]+\b", text)) >= 3:
        reasons.append("table_of_contents")
    months = "January|February|March|April|May|June|July|August|September|October|November|December"
    if re.search(r"\(@\w+\) (?:" + months + r") \d{1,2}, \d{4}", text) or "pic.twitter.com" in text:
        reasons.append("embedded_tweets")
    if len(re.findall(URL, text)) > 3:
        reasons.append("many_urls")
    if "Related: " in text:   # "Related: <headline of another article>" in the middle of news
        reasons.append("related_links")
    words = text.split()
    if words:
        real = sum(bool(re.search(r"[A-Za-z\u0900-\u097F]", w)) for w in words)
        if real / len(words) < 0.8:
            reasons.append("few_real_words")
    if script_share(text, lang) < (0.7 if lang == "hi" else 0.9):
        reasons.append("wrong_script")
    return reasons


# ---------------------------------------------------------------- sentences

ABBREVIATIONS = {
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "mt", "ft", "no", "nos", "vol", "vols",
    "vs", "v", "etc", "e.g", "i.e", "cf", "al", "approx", "inc", "ltd", "co", "corp", "bros",
    "gov", "govt", "sen", "rep", "gen", "col", "lt", "capt", "sgt", "cmdr", "adm", "maj",
    "rev", "hon", "pres", "supt", "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep",
    "sept", "oct", "nov", "dec", "fig", "figs", "p", "pp", "ed", "eds", "est", "dept", "univ",
    "u.s", "u.k", "u.n", "u.s.a", "d.c", "a.m", "p.m", "ph.d", "b.a", "m.a", "b.sc", "m.sc",
    "messrs", "mme", "mlle", "esq", "op", "ch", "art", "sec", "ave", "blvd", "rd",
    "डॉ", "प्रो", "श्री", "सं", "ई", "पू", "ई.पू", "स्व", "पं", "मो", "कु",
}
# short hindi words that really can end a sentence, so they are not initials
HINDI_SHORT_WORDS = {"है", "हैं", "थी", "थे", "था", "हो", "दी", "ली", "की", "को", "से", "ने",
                     "में", "भी", "ही", "तो", "जी"}


def ends_with_abbreviation(sentence):
    words = sentence.split()
    if not words or not words[-1].endswith("."):
        return False
    word = words[-1].lstrip("(\"'“‘[")[:-1]
    if word.lower() in ABBREVIATIONS:
        return True
    if re.fullmatch(r"[A-Z]", word):                      # middle initial: John F. Kennedy
        return True
    if re.fullmatch(r"(?:[A-Za-z]\.)+[A-Za-z]", word):    # U.S.A, e.g
        return True
    # devanagari initials: ए. के. सिंह
    if re.fullmatch(r"[\u0905-\u0939][\u093C\u093E-\u094C]?", word) and word not in HINDI_SHORT_WORDS:
        return True
    return False


def split_sentences(text, lang="en"):
    # split after . ! ? । ॥ (also when a quote or bracket follows), then glue pieces back
    # together when the split was after an abbreviation or the next piece starts in lower case
    pieces = re.split(r"(?<=[.!?।॥])\s+|(?<=[.!?।॥][\"'”’)\]])\s+", squash(text))
    sentences = []
    for piece in pieces:
        if not piece:
            continue
        starts_lower = re.match(r"[\"'“‘(]*[a-z0-9]", piece) is not None
        if sentences and (ends_with_abbreviation(sentences[-1]) or starts_lower):
            sentences[-1] += " " + piece
        else:
            sentences.append(piece)
    return sentences


def ends_sentence(sentence):
    return re.search(r"""[.!?।॥]["'”’)\]*_]*$""", sentence) is not None


def trim(text, lang="en", limit=MAX_WORDS):
    # whole sentences only, at most `limit` words. a cut-off last sentence is dropped.
    kept, count = [], 0
    for s in split_sentences(text, lang):
        count += n_words(s)
        if not ends_sentence(s) or count > limit:
            break
        kept.append(s)
    return " ".join(kept)


def make_passage(title, text, lang):
    # prompt = title + first two sentences, continuation = next sentences up to 450 words.
    # returns None if the text is too short.
    sentences = split_sentences(text, lang)
    if len(sentences) < 6:
        return None
    title = squash(title)
    prompt = sentences[0] + " " + sentences[1]
    if title:
        prompt = title + "\n" + prompt
    cont, count = [], 0
    for s in sentences[2:]:
        if count + n_words(s) > MAX_WORDS:
            break
        cont.append(s)
        count += n_words(s)
    if count < MIN_HUMAN_WORDS:
        return None
    return prompt, " ".join(cont)


# ---------------------------------------------------------------- ai output

# lines where an article's end matter starts (a base model may keep writing past the article)
END_MATTER = (r"^\s*(?:References|See also|External links|Notes|Further reading|Bibliography|"
              r"Sources|Related (?:articles|stories)|सन्दर्भ|संदर्भ|बाहरी कड़ियाँ|इन्हें भी देखें)\s*:?\s*$")
# first lines like "Here is the continuation:" from instruction-tuned models
PREAMBLE = (r"(?i)^(?:(?:sure|okay|ok|certainly|of course|here(?:'s| is| are)?)\b.*"
            r"|.*\bcontinu\w*\b.*:|यहाँ.*|यह रहा.*|.*आगे.*:|.*जारी.*:)$")
# last lines like "(Word count: 452)"
TRAILER = r"(?im)^\s*(?:\(?word count|\(?approx\w*\.? \d+ words|\(?शब्द संख्या|\(?लगभग \d+ शब्द).*$"


def clean_generation(raw, lang, chat):
    # turns raw model output into a continuation that can be compared with the human ones
    text = nfc(raw).replace("\r", "")
    end = re.search(END_MATTER, text, flags=re.M)
    if end:
        text = text[:end.start()]
    if chat:
        lines = text.strip().split("\n")
        while lines and (not lines[0].strip() or
                         (re.match(PREAMBLE, lines[0].strip()) and n_words(lines[0]) <= 30)):
            lines.pop(0)
        text = "\n".join(lines)
        text = re.sub(TRAILER, "", text)
        text = re.sub(r"(?m)^\s*#+\s.*$", "", text)                     # markdown headings
        text = re.sub(r"(?m)^\s*(?:-{3,}|\*{3,}|_{3,})\s*$", "", text)  # --- lines
        text = re.sub(r"(?m)^\s*(?:[-*•]|\d+\.)\s+", "", text)          # list markers
        text = text.replace("**", "").replace("__", "")                 # bold
    return trim(clean_text(text, lang), lang)


def ngrams(words, n):
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


def filter_reasons(cont, lang, prompt, human_cont, min_words=MIN_AI_WORDS):
    # why an ai continuation should not be used. empty list = keep it.
    reasons = []
    words = cont.split()
    if len(words) < min_words:
        reasons.append("too_short")
        if not words:
            return reasons
    if script_share(cont, lang) < (0.8 if lang == "hi" else 0.95):
        reasons.append("wrong_language")
    if ngrams(words, 12) & ngrams(prompt.split(), 12):              # repeats the prompt
        reasons.append("copies_prompt")
    cont8 = ngrams(words, 8)
    if cont8 and len(cont8 & ngrams(human_cont.split(), 8)) / len(cont8) >= 0.1:  # memorised
        reasons.append("copies_original")
    fours = [tuple(words[i:i + 4]) for i in range(len(words) - 3)]
    if fours and len(set(fours)) / len(fours) < 0.7:                 # stuck in a loop
        reasons.append("repetitive")
    for r in junk_reasons(cont, lang):
        if r != "wrong_script":
            reasons.append(r)
    return reasons
