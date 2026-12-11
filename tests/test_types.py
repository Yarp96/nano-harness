from nano_harness.messages import (
    Message,
    Response,
    RunResult,
    TextPart,
    ToolCall,
    ToolResult,
    Usage,
)


def test_message_text_single():
    msg = Message(role="assistant", parts=[TextPart("hello")])
    assert msg.text == "hello"


def test_message_text_multiple():
    msg = Message(role="assistant", parts=[TextPart("a"), TextPart("b")])
    assert msg.text == "ab"


def test_message_text_mixed_parts():
    msg = Message(
        role="assistant",
        parts=[TextPart("hi"), ToolCall(id="1", name="f", arguments={})],
    )
    assert msg.text == "hi"


def test_message_text_empty():
    msg = Message(role="user", parts=[])
    assert msg.text == ""


def test_response_text():
    resp = Response(message=Message(role="assistant", parts=[TextPart("ok")]))
    assert resp.text == "ok"


def test_run_result_text():
    result = RunResult(message=Message(role="assistant", parts=[TextPart("done")]))
    assert result.text == "done"


def test_usage_add():
    a = Usage(input_tokens=10, output_tokens=20, cache_read_tokens=5)
    b = Usage(input_tokens=3, output_tokens=7, cache_write_tokens=2)
    c = a + b
    assert c.input_tokens == 13
    assert c.output_tokens == 27
    assert c.cache_read_tokens == 5
    assert c.cache_write_tokens == 2


def test_usage_defaults():
    u = Usage()
    assert u.input_tokens == 0
    assert u.output_tokens == 0
    assert u.cache_read_tokens == 0
    assert u.cache_write_tokens == 0


def test_tool_result_default_not_error():
    tr = ToolResult(call_id="1", name="f", content="ok")
    assert tr.is_error is False


def test_tool_result_error():
    tr = ToolResult(call_id="1", name="f", content="boom", is_error=True)
    assert tr.is_error is True


def test_provider_data_default_none():
    assert TextPart("x").provider_data is None
    assert ToolCall(id="1", name="f", arguments={}).provider_data is None
    assert ToolResult(call_id="1", name="f", content="x").provider_data is None


# --- dump_messages / load_messages ---


def test_dump_load_roundtrip_all_part_types():
    import json

    from nano_harness.messages import (
        ImagePart,
        Message,
        ReasoningPart,
        TextPart,
        ToolCall,
        ToolResult,
        dump_messages,
        load_messages,
    )

    history = [
        Message(role="user", parts=[TextPart("hi"), ImagePart(data=b"\x89PNG")]),
        Message(
            role="assistant",
            parts=[
                ReasoningPart(
                    text="thinking",
                    provider_data={"provider": "google", "thought_signature": b"\x01"},
                ),
                ToolCall(id="c1", name="f", arguments={"x": [1, 2]}),
            ],
        ),
        Message(
            role="user",
            parts=[ToolResult(call_id="c1", name="f", content="ok", is_error=True)],
        ),
    ]
    data = json.loads(json.dumps(dump_messages(history)))  # must be JSON-safe
    assert data[0]["parts"][1]["data"] == {"$bytes": "iVBORw=="}
    assert load_messages(data) == history


# --- RunResult.tool_calls / tool_results, transcript() ---


def _tool_history():
    from nano_harness.messages import Message, TextPart, ToolCall, ToolResult

    return [
        Message(role="user", parts=[TextPart("where is A-1003?")]),
        Message(
            role="assistant",
            parts=[ToolCall(id="c1", name="lookup", arguments={"order": "A-1003"})],
        ),
        Message(
            role="user",
            parts=[ToolResult(call_id="c1", name="lookup", content="in transit")],
        ),
        Message(
            role="assistant",
            parts=[ToolCall(id="c2", name="refund", arguments={"order": "A-1003"})],
        ),
        Message(
            role="user",
            parts=[
                ToolResult(call_id="c2", name="refund", content="no", is_error=True)
            ],
        ),
        Message(role="assistant", parts=[TextPart("It's in transit.")]),
    ]


def test_run_result_tool_calls_and_results():
    from nano_harness.messages import Message, RunResult

    history = _tool_history()
    r = RunResult(message=Message(role="assistant"), history=history)
    assert [c.name for c in r.tool_calls] == ["lookup", "refund"]
    assert [(t.name, t.is_error) for t in r.tool_results] == [
        ("lookup", False),
        ("refund", True),
    ]


def test_transcript():
    from nano_harness.messages import transcript

    assert transcript(_tool_history()) == (
        "user: where is A-1003?\n"
        "assistant → lookup(order='A-1003')\n"
        "tool lookup: in transit\n"
        "assistant → refund(order='A-1003')\n"
        "tool refund (error): no\n"
        "assistant: It's in transit."
    )
    assert transcript(_tool_history(), limit=12).splitlines()[0] == "user: where…"
