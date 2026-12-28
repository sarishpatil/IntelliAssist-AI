"""Compare meaning search with keyword search on the sample handbook.

Run from the project folder:  python tests/evaluate_search.py
A question counts as "found" when a returned passage contains the answer text.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import core  # noqa: E402

DOC = ROOT / "sample_docs" / "library_handbook.docx"
METHODS = ["Semantic (BERT)", "Keyword (TF-IDF)"]

# (question, text that the right passage contains)
SAME_WORDS = [
    ("What is the fine per book per day?", "Rs. 2 per book per day"),
    ("How many books can undergraduate students borrow?", "up to 3 books at a time"),
    ("When is the library open on Saturdays?", "9 AM to 1 PM on Saturdays"),
    ("How can a book be renewed?", "can be renewed once"),
    ("How much does printing a colour page cost?", "Rs. 10 per colour page"),
    ("How many seats does the reading room have?", "120 seats"),
]
OTHER_WORDS = [
    ("What is the penalty for bringing something back overdue?", "Rs. 2 per book per day"),
    ("I misplaced my identity card, what now?", "If the card goes missing"),
    ("Can I eat lunch while studying?", "meals and snacks are not allowed"),
    ("Where can my team meet to work on a project?", "group study rooms"),
    ("How late can I stay before finals?", "until 11 PM"),
    ("Can I read journal articles from my hostel?", "opened from home"),
]


def evaluate(index, show=False):
    scores = {}
    for name, questions in [("same words", SAME_WORDS), ("other words", OTHER_WORDS)]:
        for method in METHODS:
            top1 = top4 = 0
            for question, expected in questions:
                found = [expected in d.page_content for d in index.search(question, method)]
                top1 += bool(found and found[0])
                top4 += any(found)
                if show and not (found and found[0]):
                    print(f"  not first: {method}: {question} (in top 4: {any(found)})")
            scores[name, method] = (top1, top4, len(questions))
    return scores


if __name__ == "__main__":
    from langchain_huggingface import HuggingFaceEmbeddings

    chunks = core.split(core.load_file(DOC.name, DOC.read_bytes()))
    index = core.Index(chunks, HuggingFaceEmbeddings(model_name=core.EMBEDDING_MODEL))
    print(f"{DOC.name}: {len(chunks)} passages")
    for (name, method), (top1, top4, total) in evaluate(index, show=True).items():
        print(f"{name:12} {method:17} first result {top1}/{total}   top four {top4}/{total}")
