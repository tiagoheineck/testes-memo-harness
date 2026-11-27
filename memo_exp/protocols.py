"""Variantes do protocolo de consulta ao MEMORY.

P_null  sem MEMORY (closed-book): o executivo responde só com o prompt de síntese final.
P0      consulta única            = single_turn_baseline oficial.
P1      multi-turno livre         = unstructured_multi_turn_baseline oficial.
P2      grounding + busca         = structured_multi_turn oficial com --skip_entity_pinning.
P3      entidades + busca         = structured_multi_turn sem a rodada de grounding (nova).
P4      protocolo completo        = structured_multi_turn oficial.

O fluxo de P0, P1, P2 e P4 segue linha a linha os scripts oficiais
(evaluation_pipeline/*/eval_msq_*.py). Diferenças deliberadas, iguais em todas as variantes:
  * o JSON do executivo é lido com extract_json tolerante e, opcionalmente, com decodificação guiada;
  * cada chamada respeita o orçamento de contexto e é registrada (tokens, latência);
  * falhas não somem da amostra: viram registro com status e contam como erro na análise.
"""
from __future__ import annotations

import asyncio
import hashlib
import re
from dataclasses import dataclass, field
from typing import Any

from .clients import CallLog, Chat, ContextOverflow, ParseError, extract_json
from .official import OfficialPrompts

VARIANTS = ("P_null", "P0", "P1", "P2", "P3", "P4")
IDK = "i don't know"


class QuestionFailed(Exception):
    """Falha que, no código oficial, levaria a nova tentativa da pergunta."""


@dataclass
class Ctx:
    lm: Chat
    sm: Chat
    prompts: OfficialPrompts
    proto: dict
    log: CallLog
    seed_base: int
    json_mode: bool = True
    sm_semaphore: asyncio.Semaphore | None = None
    sm_max_new_tokens: int = 512
    _counter: int = 0
    asked: list[dict] = field(default_factory=list)   # todas as subperguntas feitas ao MEMORY
    lm_parse_failures: int = 0

    def next_seed(self) -> int:
        self._counter += 1
        return (self.seed_base * 1_000_003 + self._counter) % (2**31 - 1)

    async def lm_json(self, prompt: str, phase: str, temperature: float) -> dict:
        text = await self.lm(prompt, phase=phase, temperature=temperature, log=self.log,
                             seed=self.next_seed(), json_mode=self.json_mode)
        try:
            return extract_json(text)
        except ParseError:
            self.lm_parse_failures += 1
            raise

    async def ask_memory(self, questions: list[str], phase: str, temperature: float) -> list[dict]:
        sem = self.sm_semaphore or asyncio.Semaphore(16)

        async def one(q: str) -> dict:
            async with sem:
                try:
                    ans = await self.sm(self.prompts.sm_prompt(q), phase=phase, temperature=temperature,
                                        log=self.log, seed=self.next_seed(), max_tokens=self.sm_max_new_tokens)
                except Exception:  # noqa: BLE001 — mesmo tratamento do código oficial
                    ans = "I don't know"
            self.asked.append({"phase": phase, "question": q, "answer": ans})
            return {"question": q, "answer": ans}

        return list(await asyncio.gather(*(one(q) for q in questions)))


def seed_for(base_seed: int, question_no: Any, variant: str, repeat: int, attempt: int) -> int:
    h = hashlib.sha256(f"{base_seed}|{question_no}|{variant}|{repeat}|{attempt}".encode()).hexdigest()
    return int(h[:8], 16)


def _filter_idk(responses: list[dict]) -> list[dict]:
    return [r for r in responses if IDK not in str(r["answer"]).lower()]


def _as_text(x: Any) -> str:
    if x is None:
        return ""
    return x if isinstance(x, str) else str(x)


async def _final(ctx: Ctx, question: str, responses: list[dict], temperature: float,
                 facts: list | None = None, entities: list | None = None) -> tuple[str, str]:
    if facts is None and entities is None:
        prompt = ctx.prompts.final_answer(responses, question)
    else:
        prompt = ctx.prompts.final_answer(responses, question, accumulated_known_facts=facts or [],
                                          accumulated_known_entities=entities or [])
    try:
        content = await ctx.lm_json(prompt, "final", temperature)
        return _as_text(content["final_answer"]), _as_text(content.get("justification", ""))
    except (ParseError, KeyError) as e:
        raise QuestionFailed(f"síntese final: {e}") from e


# ---------------------------------------------------------------------------
# P_null
# ---------------------------------------------------------------------------
async def run_closed_book(ctx: Ctx, row: dict) -> dict:
    t = ctx.proto["closed_book"]
    answer, just = await _final(ctx, row["question"], [], t["final_temperature"])
    return {"model_final_response": answer, "model_final_response_justification": just, "trajectory": []}


# ---------------------------------------------------------------------------
# P0 — consulta única
# ---------------------------------------------------------------------------
async def run_single_turn(ctx: Ctx, row: dict) -> dict:
    t = ctx.proto["single_turn"]
    q = row["question"]
    try:
        content = await ctx.lm_json(ctx.prompts.lm_to_sm_v1(q), "round0", t["lm_temperature"])
    except ParseError as e:
        raise QuestionFailed(f"rodada 0: {e}") from e
    if not content.get("requires_memory_bank", False):
        return {"model_final_response": _as_text(content.get("final_answer", "")),
                "model_final_response_justification": "N/A", "used_memory": False, "trajectory": []}
    subs = [_as_text(s) for s in content.get("sub_questions", []) or []]
    sm = await ctx.ask_memory(subs, "round0", t["sm_temperature"])
    kept = [r for r in sm if r["answer"] != "I don't know" and "I don't know" not in r["answer"]]
    answer, just = await _final(ctx, q, kept, t["final_temperature"])
    return {"model_final_response": answer, "model_final_response_justification": just,
            "used_memory": True, "trajectory": [{"round": 0, "sub_questions": subs, "sm_responses": sm}]}


# ---------------------------------------------------------------------------
# P1 — multi-turno não estruturado
# ---------------------------------------------------------------------------
async def run_unstructured(ctx: Ctx, row: dict) -> dict:
    t = ctx.proto["unstructured"]
    q = row["question"]
    history: list[dict] = []
    flat: list[dict] = []
    try:
        content = await ctx.lm_json(ctx.prompts.lm_to_sm_v1(q), "round0", t["lm_temperature"])
    except ParseError as e:
        raise QuestionFailed(f"rodada 0: {e}") from e
    if not content.get("requires_memory_bank", False):
        return {"model_final_response": _as_text(content.get("final_answer", "")),
                "model_final_response_justification": "N/A", "used_memory": False, "trajectory": [], "num_turns": 0}
    subs = [_as_text(s) for s in content.get("sub_questions", []) or []]
    sm = await ctx.ask_memory(subs, "round0", t["sm_temperature"])
    history.append({"round": 0, "sm_responses": sm})
    flat.extend(sm)

    loop_history = []
    max_turns = t["max_turns"]
    for turn in range(max_turns):
        try:
            lc = await ctx.lm_json(ctx.prompts.naive_loop(q, history), "loop", t["loop_temperature"])
        except ParseError:
            break  # o código oficial sai do laço em qualquer exceção
        meta = {"turn": turn + 1, "requires_more_info": lc.get("requires_more_info", False),
                "summary_of_known": lc.get("summary_of_known", ""), "still_unknown": lc.get("still_unknown", "")}
        if not lc.get("requires_more_info", False) or turn == max_turns - 1:
            meta["requires_more_info"] = False
            loop_history.append(meta)
            break
        subs = [_as_text(s) for s in lc.get("sub_questions", []) or []]
        if not subs:
            meta["requires_more_info"] = False
            loop_history.append(meta)
            break
        sm = await ctx.ask_memory(subs, "loop", t["sm_temperature"])
        history.append({"round": turn + 1, "sm_responses": sm})
        flat.extend(sm)
        meta.update(sub_questions=subs, sm_responses=sm)
        loop_history.append(meta)

    answer, just = await _final(ctx, q, _filter_idk(flat), t["final_temperature"])
    return {"model_final_response": answer, "model_final_response_justification": just, "used_memory": True,
            "trajectory": history, "loop_history": loop_history, "num_turns": len(loop_history)}


# ---------------------------------------------------------------------------
# P2, P3, P4 — protocolo estruturado com etapas removíveis
# ---------------------------------------------------------------------------
def _idk_streaks(history: list[dict]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for entry in history:
        if entry.get("phase") != "entity_pinning":
            continue
        amap = {r["question"]: r["answer"] for r in entry.get("sm_responses", [])}
        for sq in entry.get("sub_questions_raw", []):
            target = sq.get("targets_candidate") if isinstance(sq, dict) else None
            if target and IDK in str(amap.get(sq.get("question", ""), "")).lower():
                counts[target] = counts.get(target, 0) + 1
    return counts


def _best_candidate(cands: list) -> str | None:
    if not cands:
        return None
    ranked = sorted([c for c in cands if isinstance(c, dict)], key=lambda c: c.get("rank", 999))
    return ranked[0].get("name") if ranked else None


def _sub_questions(raw: list) -> tuple[list[dict], list[str]]:
    items = []
    for x in raw or []:
        if isinstance(x, str):
            items.append({"question": x})
        elif isinstance(x, dict) and x.get("question"):
            items.append(x)
    return items, [_as_text(i["question"]) for i in items]


async def run_structured(ctx: Ctx, row: dict, *, skip_grounding: bool, skip_entity: bool) -> dict:
    t = ctx.proto["structured"]
    q = row["question"]
    history: list[dict] = []
    flat: list[dict] = []
    facts: list = []
    traj: dict[str, Any] = {"skip_grounding": skip_grounding, "skip_entity": skip_entity}

    # ---- etapa 1: grounding -------------------------------------------------
    if not skip_grounding:
        try:
            gc = await ctx.lm_json(ctx.prompts.grounding(q), "grounding", t["lm_grounding_temperature"])
            raw = gc["grounding_questions"]
        except (ParseError, KeyError) as e:
            raise QuestionFailed(f"grounding: {e}") from e
        items, subs = _sub_questions(raw)
        sm = await ctx.ask_memory(subs, "grounding", t["sm_grounding_temperature"])
        history.append({"round": 0, "phase": "grounding", "sm_responses": sm})
        flat.extend(sm)
        traj["grounding"] = {"sub_questions": subs, "sm_responses": sm}

    # ---- etapa 2: identificação de entidades -------------------------------
    cands: list = []
    confirmed: str | None = None
    was_confirmed = False
    ent_hist: list[dict] = []
    n_entity = 0 if skip_entity else t["max_entity_turns"]
    broke = False
    for turn in range(n_entity):
        prompt = ctx.prompts.entity_pinning(
            question=q, conversation_history=history, turns_remaining=n_entity - turn - 1,
            dead_end_threshold=t["dead_end_threshold"], accumulated_known_facts=facts,
            candidate_entities=cands, is_first_turn=(turn == 0), candidate_idk_streaks=_idk_streaks(history),
        )
        try:
            ec = await ctx.lm_json(prompt, "entity", t["lm_entity_temperature"])
        except ParseError as e:
            history.append({"round": len(history), "phase": "entity_pinning", "sm_responses": [],
                            "raw_lm_response": str(e)[:300]})
            continue
        facts = ec.get("known_facts", facts)
        cands = ec.get("candidate_entities", cands) or []
        decision = ec.get("decision", "exhaust")
        meta = {"turn": turn + 1, "decision": decision, "entity_confirmed": ec.get("entity_confirmed", False),
                "confirmed_entity": ec.get("confirmed_entity"), "candidate_entities": cands}
        if ec.get("entity_confirmed") and ec.get("confirmed_entity"):
            confirmed, was_confirmed = _as_text(ec["confirmed_entity"]), True
            ent_hist.append(meta)
            broke = True
            break
        items, subs = _sub_questions(ec.get("sub_questions", []))
        if decision == "exhaust" or not subs:
            confirmed, was_confirmed = _best_candidate(cands), False
            meta["decision"] = "exhaust"
            ent_hist.append(meta)
            broke = True
            break
        sm = await ctx.ask_memory(subs, "entity", t["sm_entity_temperature"])
        history.append({"round": len(history), "phase": "entity_pinning", "sm_responses": sm, "sub_questions_raw": items})
        flat.extend(sm)
        meta.update(sub_questions=subs, sm_responses=sm)
        ent_hist.append(meta)
    if not broke:
        confirmed, was_confirmed = _best_candidate(cands), False
    traj["entity_phase"] = ent_hist
    traj["confirmed_entity"] = confirmed

    if confirmed is None and not skip_entity:
        # caminho "sem candidatos" do código oficial: pula a busca de respostas
        answer, just = await _final(ctx, q, _filter_idk(flat), t["lm_final_temperature"], facts, [])
        traj["answer_phase"] = []
        return {"model_final_response": answer, "model_final_response_justification": just,
                "trajectory": traj, "entity_identified": False}

    # ---- etapa 3: busca de respostas ---------------------------------------
    ans_hist: list[dict] = []
    n_answer = t["max_answer_turns"]
    for turn in range(n_answer):
        prompt = ctx.prompts.answer_seeking(
            question=q, conversation_history=history, turns_remaining=n_answer - turn - 1,
            dead_end_threshold=t["dead_end_threshold"], accumulated_known_facts=facts,
            confirmed_entity=confirmed, entity_was_confirmed=was_confirmed, candidate_entities=cands,
        )
        try:
            ac = await ctx.lm_json(prompt, "answer", t["lm_answer_temperature"])
        except ParseError as e:
            history.append({"round": len(history), "phase": "answer_seeking", "sm_responses": [],
                            "raw_lm_response": str(e)[:300]})
            continue
        facts = ac.get("known_facts", facts)
        decision = ac.get("decision", "answer")
        pivot = ac.get("entity_pivot")
        if pivot and pivot != confirmed:
            confirmed, was_confirmed = _as_text(pivot), False
        meta = {"turn": turn + 1, "decision": decision, "confirmed_entity": confirmed, "entity_pivot": pivot}
        if decision == "answer":
            ans_hist.append(meta)
            break
        items, subs = _sub_questions(ac.get("sub_questions", []))
        if not subs:
            meta["decision"] = "answer"
            ans_hist.append(meta)
            break
        sm = await ctx.ask_memory(subs, "answer", t["sm_answer_temperature"])
        history.append({"round": len(history), "phase": "answer_seeking", "sm_responses": sm})
        flat.extend(sm)
        meta.update(sub_questions=subs, sm_responses=sm)
        ans_hist.append(meta)
    traj["answer_phase"] = ans_hist

    answer, just = await _final(ctx, q, _filter_idk(flat), t["lm_final_temperature"], facts,
                                [confirmed] if confirmed else [])
    return {"model_final_response": answer, "model_final_response_justification": just,
            "trajectory": traj, "entity_identified": True}


async def run_variant(variant: str, ctx: Ctx, row: dict) -> dict:
    if variant == "P_null":
        return await run_closed_book(ctx, row)
    if variant == "P0":
        return await run_single_turn(ctx, row)
    if variant == "P1":
        return await run_unstructured(ctx, row)
    if variant == "P2":
        return await run_structured(ctx, row, skip_grounding=False, skip_entity=True)
    if variant == "P3":
        return await run_structured(ctx, row, skip_grounding=True, skip_entity=False)
    if variant == "P4":
        return await run_structured(ctx, row, skip_grounding=False, skip_entity=False)
    raise ValueError(f"Variante desconhecida: {variant}")


# ---------------------------------------------------------------------------
# Métricas de comportamento
# ---------------------------------------------------------------------------
def _tokens(s: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", s.lower()))


def behaviour_metrics(asked: list[dict], final_answer: str, justification: str) -> dict:
    qs = [a["question"] for a in asked]
    n = len(qs)
    redundant = 0
    seen: list[set[str]] = []
    for q in qs:
        tq = _tokens(q)
        if any(tq and len(tq & s) / max(1, len(tq | s)) >= 0.8 for s in seen):
            redundant += 1
        seen.append(tq)
    idk = sum(1 for a in asked if IDK in str(a["answer"]).lower())
    known = [a for a in asked if IDK not in str(a["answer"]).lower()]
    final_tokens = _tokens(f"{final_answer} {justification}")
    used = 0
    for a in known:
        at = _tokens(str(a["answer"])) - {"answer", "reasoning", "the", "a", "of", "and", "is", "in", "to"}
        if at and len(at & final_tokens) / len(at) >= 0.3:
            used += 1
    return {
        "n_subquestions": n,
        "redundant_rate": redundant / n if n else 0.0,
        "idk_rate": idk / n if n else 0.0,
        "used_memory_rate": used / len(known) if known else 0.0,
    }
