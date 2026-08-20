from .llm import generate

SYSTEM_PROMPT = (
    "你是一名专业的智能问答助手。请严格依据给定的参考资料回答用户问题。"
    "如果参考资料不足以回答，请明确说明资料中未包含相关信息，不要编造。"
    "回答要简洁、准确、条理清晰。"
)


class RagQA:
    def __init__(self, store):
        self.store = store

    def answer(self, question, top_k=3):
        hits = self.store.search(question, top_k)
        context = "\n\n".join(
            f"[参考资料{i + 1}]\n{doc}" for i, (doc, _) in enumerate(hits)
        )
        user_prompt = (
            f"参考资料如下：\n{context}\n\n"
            f"请根据以上参考资料回答用户问题：{question}"
        )
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        answer = generate(messages)
        return {
            "answer": answer,
            "sources": [doc for doc, _ in hits],
            "scores": [s for _, s in hits],
        }