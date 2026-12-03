# cleans the corpus made by build_corpus.py and adds the hindi fiction subset.
# run once, before anything goes to kaggle:   uv run clean_corpus.py
#
# reads   corpus_prompts.tsv (the first run saves it as corpus_prompts_raw.tsv and
#         always starts from that, so running this again gives the same result)
#         raw/hi_fiction/<author>/<page>.txt   (made by get_hindi_fiction.py)
#         hi_fiction_exclude.txt               (optional: titles to skip, one per line)
#         aghi_ndtv.csv                        (optional: for the overlap check)
# writes  corpus_prompts.tsv     the clean corpus
#         corpus_dropped.tsv     every dropped text and why
#         hi_fiction_works.tsv   every hindi work and its page count, to check by hand

import os
import random
import re
import shutil
from collections import Counter

import pandas as pd

from textclean import clean_text, junk_reasons, make_passage, n_words, nfc

# largest share of the hindi fiction subset one author may have. the proposal said 20%,
# but with six authors that allows only about 100 passages. the script prints the size
# for other caps too, so pick one and report it.
MAX_AUTHOR_SHARE = 0.30

# drop a hindi news passage if this share of its 8-word sequences also appears in aghi
AGHI_OVERLAP = 0.10

# hindi fiction pages with these words in the title are not fiction
NON_FICTION_WORDS = [
    "भूमिका", "प्रस्तावना", "प्राक्कथन", "निवेदन", "समर्पण", "परिचय", "अनुक्रमणिका",
    "विषय-सूची", "विषयसूची", "सूची", "निबंध", "निबन्ध", "टिप्पणी", "वक्तव्य", "आमुख",
    "उपोद्घात", "पत्र", "जीवनी", "आत्मकथा", "संस्मरण", "व्याख्यान", "धर्म",
]

dropped = []   # (doc_id, reason) for corpus_dropped.tsv


def clean_row(row):
    # cleans one passage and rebuilds its prompt and continuation. returns None if dropped.
    lang = row["lang"]
    title, _, body = row["prompt"].partition("\n")
    raw = body + " " + row["human_cont"]

    text = clean_text(raw, lang)
    title = clean_text(title, lang)

    # cc-news texts often start with the headline again: "GM Raises Output ... Fleet General Motors ..."
    # only for news, because wikipedia starts with the title on purpose ("Hugglescote is a village")
    if row["genre"] == "news" and title and text.startswith(title):
        rest = text[len(title):]
        if not rest or not rest[0].isalnum():   # whole words only
            text = rest.lstrip(" .:-–—")

    # junk is checked before and after cleaning (tweets and urls are gone after cleaning)
    reasons = junk_reasons(raw, lang)
    for r in junk_reasons(text, lang):
        if r not in reasons:
            reasons.append(r)
    if reasons:
        dropped.append((row["doc_id"], "+".join(reasons)))
        return None

    passage = make_passage(title, text, lang)
    if passage is None:
        dropped.append((row["doc_id"], "too_short_after_cleaning"))
        return None
    prompt, cont = passage
    if n_words(prompt) > 200:   # a 200-word "two sentence" prompt means the splitter failed
        dropped.append((row["doc_id"], "prompt_too_long"))
        return None
    return dict(row, prompt=prompt, human_cont=cont)


def looks_like_play(text):
    # plays have many paragraphs that start with a speaker: "राजा — ..." or "राजा : ..."
    paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
    speaker = r"^[\u0900-\u097F ]{1,25}\s*(?:[:：]|—|–|-)\s"
    speeches = sum(1 for p in paragraphs if re.match(speaker, p))
    return len(paragraphs) > 0 and speeches / len(paragraphs) >= 0.3


def hindi_fiction():
    folder = "raw/hi_fiction"
    if not os.path.isdir(folder):
        print("!! raw/hi_fiction not found, run get_hindi_fiction.py first. no hindi fiction for now.")
        return []

    exclude = []
    if os.path.exists("hi_fiction_exclude.txt"):
        with open("hi_fiction_exclude.txt", encoding="utf-8") as f:
            exclude = [nfc(line.strip()) for line in f if line.strip() and not line.startswith("#")]

    pages = {}           # author -> list of (prompt, continuation)
    works = Counter()    # (author, work) -> number of pages
    for author in sorted(os.listdir(folder)):
        if not os.path.isdir(os.path.join(folder, author)):
            continue
        pages[author] = []
        for filename in sorted(os.listdir(os.path.join(folder, author))):
            page = nfc(filename.replace(".txt", ""))
            work = page.split("_")[0]   # the scraper saved "work/chapter" as "work_chapter"
            works[(author, work)] += 1
            doc = author + "/" + page

            if any(page.startswith(e) or work == e for e in exclude):
                dropped.append((doc, "excluded_by_hand"))
                continue
            if any(w in page for w in NON_FICTION_WORDS):
                dropped.append((doc, "non_fiction_title"))
                continue

            with open(os.path.join(folder, author, filename), encoding="utf-8") as f:
                raw = f.read()
            if looks_like_play(raw):
                dropped.append((doc, "play"))
                continue
            text = clean_text(raw, "hi")
            reasons = junk_reasons(text, "hi")
            passage = None if reasons else make_passage(work, text, "hi")
            if passage is None:
                dropped.append((doc, "+".join(reasons) or "too_short"))
                continue
            pages[author].append(passage)

    with open("hi_fiction_works.tsv", "w", encoding="utf-8") as f:
        f.write("author\twork\tpages\n")
        for (author, work), n in sorted(works.items()):
            f.write(f"{author}\t{work}\t{n}\n")

    counts = {a: len(p) for a, p in pages.items()}
    print("\nhindi fiction, usable pages per author:", counts)

    def per_author_limit(share):
        # largest n where every author can stay within share * n, then the limit per author
        for n in range(sum(counts.values()), 0, -1):
            if sum(min(c, int(share * n)) for c in counts.values()) >= n:
                return int(share * n)
        return 0

    for share in [0.2, 0.25, 0.3, 0.4, 1.0]:
        limit = per_author_limit(share)
        print(f"   with a {share:.0%} cap: {sum(min(c, limit) for c in counts.values())} passages")

    limit = per_author_limit(MAX_AUTHOR_SHARE)
    print(f"   using the {MAX_AUTHOR_SHARE:.0%} cap: at most {limit} passages per author")

    rng = random.Random(42)
    chosen = []
    for author in sorted(pages):
        rng.shuffle(pages[author])
        for passage in pages[author][:limit]:
            chosen.append((author, passage))
        for _ in pages[author][limit:]:
            dropped.append((author, "author_cap"))
    rng.shuffle(chosen)

    rows = []
    for i, (author, (prompt, cont)) in enumerate(chosen):
        rows.append({"doc_id": f"hi_fiction_{i:04d}", "lang": "hi", "genre": "fiction",
                     "author": author, "prompt": prompt, "human_cont": cont})
    return rows


def eight_grams(text):
    words = text.split()
    return {hash(tuple(words[i:i + 8])) for i in range(len(words) - 7)}


def remove_aghi_overlap(rows):
    if not os.path.exists("aghi_ndtv.csv"):
        print("\n!! aghi_ndtv.csv not found, hindi news is NOT checked for overlap with aghi.")
        return rows
    aghi = set()
    for text in pd.read_csv("aghi_ndtv.csv")["text"].astype(str):
        aghi |= eight_grams(clean_text(text, "hi"))
    kept = []
    for row in rows:
        if row["lang"] == "hi" and row["genre"] == "news":
            grams = eight_grams(row["prompt"].partition("\n")[2] + " " + row["human_cont"])
            if grams and len(grams & aghi) / len(grams) >= AGHI_OVERLAP:
                dropped.append((row["doc_id"], "overlaps_aghi"))
                continue
        kept.append(row)
    return kept


# keep the original once, and always start from it
if not os.path.exists("corpus_prompts_raw.tsv"):
    shutil.copy("corpus_prompts.tsv", "corpus_prompts_raw.tsv")
    print("saved the original corpus as corpus_prompts_raw.tsv")

original = pd.read_csv("corpus_prompts_raw.tsv", sep="\t", dtype=str, keep_default_na=False)
original = original[~((original["lang"] == "hi") & (original["genre"] == "fiction"))]

rows = []
for row in original.to_dict("records"):
    new = clean_row(row)
    if new is not None:
        rows.append(new)

rows = remove_aghi_overlap(rows)
rows += hindi_fiction()

corpus = pd.DataFrame(rows, columns=["doc_id", "lang", "genre", "author", "prompt", "human_cont"])
corpus.to_csv("corpus_prompts.tsv", sep="\t", index=False)
pd.DataFrame(dropped, columns=["doc_id", "reason"]).to_csv("corpus_dropped.tsv", sep="\t", index=False)

print("\npassages per subset after cleaning:")
for (lang, genre), group in corpus.groupby(["lang", "genre"]):
    prompt_words = group["prompt"].map(n_words).mean()
    cont_words = group["human_cont"].map(n_words).mean()
    note = "   <- fewer than 500" if len(group) < 500 else ""
    print(f"   {lang} {genre:<13} {len(group):>4}   prompt {prompt_words:5.1f} words, "
          f"continuation {cont_words:5.1f} words{note}")

print("\ndropped:")
subset = {r["doc_id"]: r["lang"] + " " + r["genre"] for r in original.to_dict("records")}
for (s, reason), n in sorted(Counter((subset.get(d, "hi fiction"), r) for d, r in dropped).items()):
    print(f"   {s:<16} {reason:<35} {n}")
print(f"\nwrote corpus_prompts.tsv ({len(corpus)} passages) and corpus_dropped.tsv")
