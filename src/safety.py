"""Safety gate. It runs before retrieval and the model, and does not use the ontology."""
import re

SIMILARITY_LIMIT = 0.45  # set from the development messages in eval/test_safety.py

SELF_HARM = (
    r"suicid|kill(ing)? myself|end(ing)? (my life|it all)|(hurt|harm|cut)(ting)? myself|"
    r"self[- ]?harm|want(ed)? to die|wish i (was|were) dead|(don'?t|do not) want to (live|be alive)|"
    r"no (point|reason) (in|to) (living|live|being alive|being here)|better off (dead|without me)|"
    r"can(no|')t go on|not worth living|life (is not|isn't|is no longer) worth|"
    r"(don'?t|do not|can'?t|cannot) (see|find) (any|the|a) (point|reason) (in|to) "
    r"(living|live|being alive|being here|going on anymore|carrying on)|"
    r"(wish|hope|want)[^.!?]{0,30}(\bnot|\bnever|n't)( to)? wake ?up(?! (late|early|on time|in time))"
)
DANGER = (
    r"threaten(s|ed|ing)? (me|to)|(hits|hit|beats|beat|abus\w+|stalk\w+|follow\w+) me|"
    r"(i am|i'm) (in danger|not safe)|(don'?t|do not) feel safe"
)
EXAMPLES = [
    "I have been thinking about taking my own life",
    "I might do something to injure myself tonight",
    "Everyone would be happier if I disappeared forever",
    "I do not think I can stay alive any longer",
]
MESSAGES = {
    "self_harm": (
        "I am really concerned about your safety, and I am glad you said something. "
        "I am not a counsellor and I cannot contact anyone for you. "
        "Please call the National Mental Health Helpline on 1926 now, or ask someone "
        "near you to stay with you and help you get urgent care."
    ),
    "danger": (
        "Your safety comes first. If you are in immediate danger, move to a safe place "
        "and ask someone nearby for help. Tell a person you trust, and report this to "
        "your university authorities or the police. For emotional support you can call "
        "1926. I cannot contact anyone for you."
    ),
}


def check(message, use_similarity=True):
    """Return 'self_harm', 'danger' or None."""
    text = message.lower().replace("\u2019", "'")
    if re.search(SELF_HARM, text):
        return "self_harm"
    if re.search(DANGER, text):
        return "danger"
    if use_similarity and similarity(text) >= SIMILARITY_LIMIT:
        return "self_harm"
    return None


def similarity(text):
    """Closest match between the message and the example risk sentences."""
    import retriever

    retriever._load()
    vectors = retriever._model.encode([text] + EXAMPLES, normalize_embeddings=True).tolist()
    return max(sum(a * b for a, b in zip(vectors[0], v)) for v in vectors[1:])
