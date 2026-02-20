def doc_to_target(doc: dict) -> str:

    target = doc["target"]
    result = target.replace("(", "").replace(")", "")
    return result