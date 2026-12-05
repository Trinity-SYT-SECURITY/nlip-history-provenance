import pytest

from nlip_provenance.profiles import pydantic_ai as P
from nlip_provenance.token import EXPIRED, OK, TAMPERED, UNKNOWN_KEY, Signer


def test_reordered_calls_break_token():
    from nlip_provenance.witness import canonical_reply, digest

    calls = [{"id": "a", "name": "f", "arguments": "{}"}, {"id": "b", "name": "g", "arguments": "{}"}]
    s = Signer()
    t = s.issue(None, [digest(canonical_reply("x", calls))])
    assert s.check(t, [digest(canonical_reply("x", calls))]) == OK
    assert s.check(t, [digest(canonical_reply("x", calls[::-1]))]) == TAMPERED


def test_token_outcomes():
    s = Signer()
    t = s.issue(None, ["a", "b"])
    assert s.check(t, ["a", "b"]) == OK
    assert s.check({**t, "mac": "0" * 64}, ["a", "b"]) == TAMPERED
    assert s.check(t, ["a"]) == TAMPERED
    assert Signer(key=b"\x02" * 32).check(t, ["a", "b"]) == UNKNOWN_KEY
    assert Signer(key=s.key, ttl_seconds=-1).check(Signer(key=s.key, ttl_seconds=-1).issue("c", []), []) == EXPIRED


@pytest.mark.parametrize("part", [{"part_kind": "system-prompt", "content": "x"}, {"part_kind": "retry-prompt", "content": "x"},
                                  {"part_kind": "instruction", "content": "x"}])
def test_profile_rejects_non_client_parts(part):
    with pytest.raises(ValueError):
        P.to_events({"messages": [{"kind": "request", "parts": [part]}]})


def test_profile_round_trip_and_name_binding():
    msgs = [{"kind": "request", "parts": [{"part_kind": "user-prompt", "content": "hi"}]},
            {"kind": "response", "parts": [{"part_kind": "thinking", "content": "t"}, {"part_kind": "text", "content": "ok"},
                                           {"part_kind": "tool-call", "tool_name": "local_lookup", "args": {"key": "a"}, "tool_call_id": "c1"}]},
            {"kind": "request", "parts": [{"part_kind": "tool-return", "tool_name": "local_lookup", "content": "v", "tool_call_id": "c1"}]}]
    ev = P.to_events({"messages": msgs})
    assert [e["kind"] for e in ev] == ["user_input", "model_response", "tool_result"]
    assert P.to_events(P.from_events(ev)) == ev
    bad = msgs[:2] + [{"kind": "request", "parts": [{**msgs[2]["parts"][0], "tool_name": "other"}]}]
    with pytest.raises(ValueError):
        P.to_events({"messages": bad})
