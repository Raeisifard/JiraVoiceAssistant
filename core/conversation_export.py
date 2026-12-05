import json


def serialize_conversation(store, conversation_id, format_name="json"):
    """Serialize a conversation as UTF-8-friendly JSON or readable Persian text."""
    conversation = store.get_conversation(conversation_id)
    if conversation is None:
        raise KeyError(f"Conversation not found: {conversation_id}")
    messages = store.get_messages(conversation_id)
    if format_name == "json":
        return json.dumps({"conversation": conversation, "messages": messages}, ensure_ascii=False, indent=2)
    if format_name == "txt":
        lines = [
            f"عنوان: {conversation['title']}", f"شناسه: {conversation['id']}",
            f"ایجاد: {conversation['created_at']}", f"آخرین تغییر: {conversation['updated_at']}",
            f"تعداد پیام‌ها: {conversation['message_count']}", "", "=" * 72, "",
        ]
        labels = {"user": "شما", "assistant": "دستیار"}
        for message in messages:
            role = labels.get(message["role"], message["role"])
            lines.extend([f"{role}  |  {message['created_at']}", message["content"], "", "-" * 72, ""])
        return "\\n".join(lines)
    raise ValueError("Unsupported export format. Use 'txt' or 'json'.")
