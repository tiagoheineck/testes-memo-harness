"""Testes offline das seis variantes com executivo e MEMORY falsos (não precisam de GPU)."""
import asyncio
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memo_exp.clients import CallLog, CallRecord, ContextOverflow  # noqa: E402
from memo_exp.official import OfficialPrompts  # noqa: E402
from memo_exp.protocols import Ctx, QuestionFailed, behaviour_metrics, run_variant  # noqa: E402

PROTO = {
    "closed_book": {"final_temperature": 0.3},
    "single_turn": {"lm_temperature": 1.1, "sm_temperature": 0.7, "final_temperature": 0.3},
    "unstructured": {"max_turns": 3, "lm_temperature": 1.1, "sm_temperature": 0.7, "loop_temperature": 1.0,
                     "final_temperature": 0.3},
    "structured": {"max_entity_turns": 3, "max_answer_turns": 3, "dead_end_threshold": 2,
                   "lm_grounding_temperature": 0.4, "sm_grounding_temperature": 0.1, "lm_entity_temperature": 0.4,
                   "sm_entity_temperature": 0.1, "lm_answer_temperature": 1.0, "sm_answer_temperature": 0.3,
                   "lm_final_temperature": 0.3},
}

PROMPTS = OfficialPrompts(
    lm_to_sm_v1=lambda q: f"V1::{q}",
    naive_loop=lambda q, h: f"LOOP::{q}::{len(h)}",
    grounding=lambda q: f"GROUND::{q}",
    entity_pinning=lambda **k: f"ENTITY::{k['question']}::{len(k['conversation_history'])}",
    answer_seeking=lambda **k: f"ANSWER::{k['question']}::{k['confirmed_entity']}",
    final_answer=lambda responses, q, **k: f"FINAL::{q}::{len(responses)}",
    sm_prompt=lambda q: f"SM::{q}",
)


class FakeLM:
    def __init__(self, broken_phases=(), overflow_phase=None):
        self.calls = []
        self.broken = set(broken_phases)
        self.overflow_phase = overflow_phase
        self.loop_n = 0
        self.entity_n = 0
        self.answer_n = 0

    async def __call__(self, prompt, *, phase, temperature, log, seed=None, json_mode=False, max_tokens=None):
        self.calls.append((phase, prompt))
        if phase == self.overflow_phase:
            log.add(CallRecord("lm", phase, 99999, 0, 0.0, False, "context_overflow"))
            raise ContextOverflow(phase)
        log.add(CallRecord("lm", phase, 100, 20, 0.01, True))
        if phase in self.broken:
            return "not json at all"
        if phase == "round0":
            return json.dumps({"requires_memory_bank": True, "sub_questions": ["who is X?", "when did X sign?"],
                               "final_answer": "guess"})
        if phase == "loop":
            self.loop_n += 1
            more = self.loop_n < 2
            return json.dumps({"requires_more_info": more, "sub_questions": ["follow up?"] if more else []})
        if phase == "grounding":
            return "```json\n" + json.dumps({"grounding_questions": ["clue one?", "clue two?"]}) + "\n```"
        if phase == "entity":
            self.entity_n += 1
            if self.entity_n == 1:
                return json.dumps({"candidate_entities": [{"name": "Maradona", "rank": 1}], "decision": "ask",
                                   "sub_questions": [{"question": "Is it Maradona?", "targets_candidate": "Maradona"}]})
            return json.dumps({"entity_confirmed": True, "confirmed_entity": "Maradona", "known_facts": ["f1"]})
        if phase == "answer":
            self.answer_n += 1
            if self.answer_n == 1:
                return json.dumps({"decision": "ask", "sub_questions": ["When was Maradona signed?"]})
            return json.dumps({"decision": "answer"})
        if phase == "final":
            return json.dumps({"final_answer": "June 1982", "justification": "memory said June 1982"})
        raise AssertionError(phase)


class FakeSM:
    async def __call__(self, prompt, *, phase, temperature, log, seed=None, json_mode=False, max_tokens=None):
        log.add(CallRecord("sm", phase, 30, 15, 0.005, True))
        if "follow up" in prompt:
            return "I don't know"
        return json.dumps({"answer": "June 1982", "reasoning": "trained"})


def make_ctx(lm=None):
    return Ctx(lm=lm or FakeLM(), sm=FakeSM(), prompts=PROMPTS, proto=PROTO, log=CallLog(), seed_base=1)


ROW = {"question_no": "2hop__1", "question": "When was the person signed?", "groundtruth": ["June 1982"]}


def run(variant, ctx):
    return asyncio.run(run_variant(variant, ctx, ROW))


def phases(ctx):
    return [p for p, _ in ctx.lm.calls]


def test_closed_book_never_calls_memory():
    ctx = make_ctx()
    out = run("P_null", ctx)
    assert out["model_final_response"] == "June 1982"
    assert phases(ctx) == ["final"]
    assert ctx.log.summary()["sm_calls"] == 0


def test_single_turn():
    ctx = make_ctx()
    out = run("P0", ctx)
    assert phases(ctx) == ["round0", "final"]
    assert ctx.log.summary()["sm_calls"] == 2
    assert out["used_memory"] is True


def test_unstructured_loops_until_enough():
    ctx = make_ctx()
    out = run("P1", ctx)
    assert phases(ctx) == ["round0", "loop", "loop", "final"]
    assert out["num_turns"] == 2
    # a resposta "I don't know" do follow-up é filtrada antes da síntese
    assert ctx.lm.calls[-1][1] == "FINAL::When was the person signed?::2"


def test_p2_skips_entity_pinning():
    ctx = make_ctx()
    run("P2", ctx)
    assert "entity" not in phases(ctx)
    assert phases(ctx)[0] == "grounding" and phases(ctx)[-1] == "final"
    assert "answer" in phases(ctx)


def test_p3_skips_grounding_and_starts_with_empty_history():
    ctx = make_ctx()
    run("P3", ctx)
    assert "grounding" not in phases(ctx)
    first_entity = next(p for ph, p in ctx.lm.calls if ph == "entity")
    assert first_entity.endswith("::0")
    assert "answer" in phases(ctx)


def test_p4_full_protocol_order():
    ctx = make_ctx()
    out = run("P4", ctx)
    seq = phases(ctx)
    assert seq[0] == "grounding"
    assert seq.index("entity") < seq.index("answer") < seq.index("final")
    assert out["trajectory"]["confirmed_entity"] == "Maradona"


def test_grounding_parse_failure_triggers_retry_signal():
    ctx = make_ctx(FakeLM(broken_phases={"grounding"}))
    with pytest.raises(QuestionFailed):
        run("P4", ctx)


def test_entity_parse_failure_is_tolerated_like_official_code():
    ctx = make_ctx(FakeLM(broken_phases={"entity"}))
    out = run("P4", ctx)  # todas as rodadas de entidade falham: sem candidato -> síntese direta
    assert out["entity_identified"] is False
    assert ctx.lm_parse_failures == PROTO["structured"]["max_entity_turns"]


def test_context_overflow_propagates():
    ctx = make_ctx(FakeLM(overflow_phase="final"))
    with pytest.raises(ContextOverflow):
        run("P1", ctx)


def test_behaviour_metrics():
    asked = [{"question": "who is X?", "answer": "Maradona"}, {"question": "Who is X?", "answer": "I don't know"},
             {"question": "when signed?", "answer": "June 1982"}]
    m = behaviour_metrics(asked, "June 1982", "")
    assert m["n_subquestions"] == 3
    assert abs(m["redundant_rate"] - 1 / 3) < 1e-9
    assert abs(m["idk_rate"] - 1 / 3) < 1e-9
    assert m["used_memory_rate"] == 0.5
