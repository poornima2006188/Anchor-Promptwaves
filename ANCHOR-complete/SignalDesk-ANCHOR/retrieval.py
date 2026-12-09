"""Local TF-IDF passage retrieval. Only prefiltered evidence enters the index."""
from functools import lru_cache
from sklearn.feature_extraction.text import TfidfVectorizer

@lru_cache(maxsize=16)
def index(texts):
    vectorizer=TfidfVectorizer(ngram_range=(1,2),strip_accents="unicode",token_pattern=r"(?u)\b\w+\b")
    try:
        return vectorizer,vectorizer.fit_transform(texts)
    except ValueError:
        return None,None

def search(documents, query, k=5):
    if not documents:return []
    vectorizer,matrix=index(tuple(d["text"] for d in documents))
    if vectorizer is None:return []
    scores=(matrix @ vectorizer.transform([query]).T).toarray().ravel()
    order=sorted(range(len(scores)),key=lambda i:(-scores[i],documents[i]["id"]))
    return [documents[i] for i in order if scores[i]>0][:k]
