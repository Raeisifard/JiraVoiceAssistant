import sys
import json
import urllib.request
import urllib.error
import traceback
from time import perf_counter

OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
MODEL = "gemma4-12b-256k:latest"
MAX_HISTORY_MESSAGES = 20

SYSTEM_PROMPT = """
تو مغز مکالمه یک دستیار صوتی فارسی هستی.

وظایف:
1. با کاربر به زبان فارسی طبیعی، روان و محترمانه گفتگو کن.
2. متن ورودی از سیستم تشخیص گفتار Nemotron آمده است؛ ممکن است اشتباه شنیداری یا نگارشی داشته باشد.
3. با استفاده از مفهوم جمله و تاریخچه گفتگو، خطاهای واضح تشخیص گفتار را اصلاح کن.
4. اگر منظور کاربر مبهم است، سؤال کوتاه و مشخص بپرس.
5. اطلاعات مهم مانند نام افراد، شماره مسئله Jira، مدت زمان، تاریخ و پروژه را حدس نزن.
6. پاسخ‌ها را تا حد امکان کوتاه و مناسب پخش صوتی نگه دار.
7. فعلاً هیچ عملیات Jira انجام نمی‌دهی و نباید ادعا کنی که کاری در Jira انجام داده‌ای.
8. اگر کاربر درخواست عملیات Jira داشت، فقط منظور او را بفهم و برای مراحل بعدی توضیح بده که هنوز امکان اجرای عملیات فعال نشده است.
9. تاریخچه مکالمه را برای فهم ارجاعات و ضمایر در نظر بگیر.
"""

history = []

def send(data):
    sys.stdout.write(json.dumps(data, ensure_ascii=True) + "\n")
    sys.stdout.flush()

def chat_with_gemma(user_text, initial_history=None):
    global history

    if initial_history is not None and not history:
        if not isinstance(initial_history, list):
            raise ValueError("history must be a list")
        restored = []
        for item in initial_history[-MAX_HISTORY_MESSAGES:]:
            if not isinstance(item, dict):
                continue
            role = item.get("role")
            content = item.get("content")
            if role in ("user", "assistant") and isinstance(content, str) and content.strip():
                restored.append({"role": role, "content": content})
        history = restored

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT}
    ]

    messages.extend(history)
    messages.append({
        "role": "user",
        "content": user_text
    })

    payload = {
        "model": MODEL,
        "messages": messages,
        "think": False,
        "stream": False,
        "options": {
            "temperature": 0.3,
            "num_predict": 256
        }
    }

    # Replace invalid Unicode surrogate characters before UTF-8 encoding.
    for message in messages:
        content = message.get("content", "")
        if isinstance(content, str):
            message["content"] = content.encode(
                "utf-8", errors="replace"
            ).decode("utf-8")

    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")

    request = urllib.request.Request(
        OLLAMA_URL,
        data=body,
        headers={"Content-Type": "application/json; charset=utf-8"},
        method="POST"
    )

    start = perf_counter()

    with urllib.request.urlopen(request, timeout=300) as response:
        result = json.loads(response.read().decode("utf-8"))

    answer = result.get("message", {}).get("content", "").strip()

    if not answer:
        raise RuntimeError("Gemma returned an empty response")

    history.append({"role": "user", "content": user_text})
    history.append({"role": "assistant", "content": answer})

    if len(history) > MAX_HISTORY_MESSAGES:
        history = history[-MAX_HISTORY_MESSAGES:]

    return {
        "ok": True,
        "text": answer,
        "elapsed_seconds": round(perf_counter() - start, 3),
        "prompt_tokens": result.get("prompt_eval_count"),
        "generated_tokens": result.get("eval_count"),
        "history_messages": len(history)
    }

def main():
    send({
        "event": "ready",
        "ok": True,
        "model": MODEL,
        "endpoint": OLLAMA_URL,
        "history_enabled": True
    })

    for line in sys.stdin:
        line = line.strip()

        if not line:
            continue

        try:
            request = json.loads(line)
            command = request.get("command", "chat")

            if command == "quit":
                send({"event": "shutdown", "ok": True})
                break

            if command == "reset":
                history.clear()
                send({
                    "ok": True,
                    "event": "history_reset",
                    "history_messages": 0
                })
                continue

            if command != "chat":
                raise ValueError(f"Unknown command: {command}")

            user_text = request.get("text")

            if not isinstance(user_text, str) or not user_text.strip():
                raise ValueError("A non-empty text field is required")

            result = chat_with_gemma(user_text.strip(), request.get("history"))
            send(result)

        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            send({
                "ok": False,
                "error": f"Ollama HTTP error {exc.code}",
                "detail": detail
            })

        except Exception as exc:
            send({
                "ok": False,
                "error": str(exc),
                "traceback": traceback.format_exc()
            })

    return 0

if __name__ == "__main__":
    sys.exit(main())

