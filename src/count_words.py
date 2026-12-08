"""論文の語数の概算（Marketing Letters の 5,000 語は要旨・参考文献を含む）。
本文：paper/sections/00〜06 の .tex からコメントを除き、インライン数式 $...$ は 1 語、別行の数式・図の中身・表の中身は語と数えない
（キャプションは数える）、\\cite は 2 語（著者 年）、ほかのコマンド名は 0 語、マクロの値（numbers.tex）は 1 語として数える。
参考文献：本文で引いた鍵ごとに refs.bib の著者・題・誌名・巻号の語数を数える。
近似であり、投稿の前に PDF の文字で確かめる。使い方：.venv/bin/python src/count_words.py"""
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SECS = ["00_front", "01_introduction", "02_model_identification", "03_simulation", "04_empirical", "05_discussion", "06_declarations"]


def strip(t):
    t = re.sub(r"(?<!\\)%.*", "", t)
    t = re.sub(r"\\begin\{(equation|align|gather|multline|displaymath)\*?\}.*?\\end\{\1\*?\}", " ", t, flags=re.S)
    t = re.sub(r"\\\[.*?\\\]", " ", t, flags=re.S)
    t = re.sub(r"\\begin\{tabular\}.*?\\end\{tabular\}", " ", t, flags=re.S)
    t = re.sub(r"\\IfFileExists\{[^}]*\}\{.*?\}\{.*?\}\}\}", " ", t, flags=re.S)
    t = re.sub(r"\$[^$]+\$", " M ", t)
    t = re.sub(r"\\cite[pt]?\*?(\[[^]]*\])?\{([^}]*)\}", lambda m: " A Y " * len(m.group(2).split(",")), t)
    t = re.sub(r"\\(ref|label|eqref|includegraphics|input|newcommand|providecommand)(\[[^]]*\])?\{[^}]*\}", " ", t)
    t = re.sub(r"\\[A-Za-z]+\*?", " ", t)
    t = re.sub(r"[{}\\&~]", " ", t)
    return [w for w in t.split() if re.search(r"[A-Za-z0-9]", w)]


def cited_keys(txt):
    ks = set()
    for m in re.finditer(r"\\cite[pt]?\*?(?:\[[^]]*\])?\{([^}]*)\}", txt):
        ks |= {k.strip() for k in m.group(1).split(",")}
    return ks


def bib_words(keys):
    bib = open(os.path.join(ROOT, "paper/refs.bib")).read()
    n = 0
    for k in keys:
        m = re.search(r"@\w+\{" + re.escape(k) + r",(.*?)\n\}", bib, flags=re.S)
        if not m:
            continue
        for f in ("author", "title", "journal", "booktitle", "volume", "number", "pages", "year", "publisher", "doi"):
            g = re.search(rf"\b{f}\s*=\s*[{{\"](.*?)[}}\"],?\s*\n", m.group(1), flags=re.S)
            if g:
                n += len(re.sub(r"[{}]", "", g.group(1)).replace(" and ", " ").split())
    return n


def main():
    tot = 0; allt = ""
    for s in SECS:
        t = open(os.path.join(ROOT, "paper/sections", s + ".tex")).read(); allt += t
        n = len(strip(t)); tot += n
        print(f"{s:28s}{n:6d}")
    keys = cited_keys(allt); b = bib_words(keys)
    print(f"{'本文の計':28s}{tot:6d}\n{'参考文献（' + str(len(keys)) + ' 件）':26s}{b:6d}\n{'合計':28s}{tot + b:6d}")


if __name__ == "__main__":
    main()
