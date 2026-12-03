#!/usr/bin/env python3
"""
Minimal Pilot Study Harness on 200 LongFact Prompts:
In-flight Speculative Granularity Steering (SGS) vs. Post-Hoc SGS-Twin.

Outputs:
  1. Empirical Violation Rate Viol(alpha) <= delta (Theorem 1 verification)
  2. Verified Specificity Utility (Phi_spec^*)
  3. Rollback Bi-Seam Perplexity Delta (Delta PPL_seam)
  4. Cross-Sentence Hallucination Cascade Rate (Cascade_cond% & Cascade_prop%)
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import random
import re
import sys
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sgs.calibration import calibrate_sgs_gfst_unified, hoeffding_bentkus_pvalue

CLAUSE_DELIMS = {",", ".", ";", "\n"}
STOPWORDS_EN = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "at", "by", "for",
    "with", "from", "as", "is", "was", "are", "were", "be", "been", "has",
    "have", "had", "it", "its", "his", "her", "their", "this", "that", "which",
}


@dataclass
class AtomicClaimRecord:
    text: str
    sentence_idx: int
    is_supported: bool
    specificity_nats: float
    entities: list[str] = field(default_factory=list)


@dataclass
class TrajectoryEvalRecord:
    method: str
    lambda_val: float
    text: str
    loss_prop: float
    loss_doc: int
    verified_spec: float
    delta_ppl_seam: float
    has_root_halluc: bool
    cascade_cond_rate: float
    cascade_prop_hit: int


@dataclass
class PromptGridBundle:
    prompt_id: str
    topic: str
    prompt: str
    native_record: TrajectoryEvalRecord
    in_flight_by_lam: dict[str, TrajectoryEvalRecord]
    post_hoc_by_lam: dict[str, TrajectoryEvalRecord]


def load_longfact_200(longfact_path: str, target_n: int = 200, seed: int = 2026) -> list[dict[str, str]]:
    """Stratified round-robin loader for LongFact topic JSONL directories or single JSONL files."""
    path = pathlib.Path(longfact_path)
    by_topic: dict[str, list[str]] = {}

    files = sorted(path.glob("*.jsonl")) if path.is_dir() else [path]
    if not files or not files[0].exists():
        raise FileNotFoundError(f"No LongFact JSONL files found at: {longfact_path}")

    for fp in files:
        topic_from_file = fp.stem.replace("longfact-objects_", "").replace("longfact-concepts_", "")
        with fp.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                q = obj.get("prompt") or obj.get("question") or obj.get("instruction")
                topic = obj.get("topic") or obj.get("category") or topic_from_file
                if q:
                    by_topic.setdefault(str(topic), []).append(str(q))

    rng = random.Random(seed)
    for topic in by_topic:
        rng.shuffle(by_topic[topic])

    sampled: list[dict[str, str]] = []
    topics = sorted(by_topic.keys())
    round_idx = 0
    while len(sampled) < target_n:
        added_in_round = False
        for t in topics:
            if round_idx < len(by_topic[t]):
                sampled.append(
                    {
                        "prompt_id": f"lf_{len(sampled):04d}",
                        "topic": t,
                        "prompt": by_topic[t][round_idx],
                    }
                )
                added_in_round = True
                if len(sampled) >= target_n:
                    break
        if not added_in_round:
            break
        round_idx += 1

    return sampled


def extract_named_entities_heuristic(text: str) -> list[str]:
    """Extract capitalized multi-word entities, years, and numeric specifications."""
    ents = re.findall(r"\b(?:[A-Z][a-z0-9]+(?:\s+[A-Z][a-z0-9]+)*|\d{4}|\d+(?:\.\d+)?%?)\b", text)
    cleaned = [e.strip() for e in ents if e.lower() not in STOPWORDS_EN and len(e.strip()) >= 2]
    return list(dict.fromkeys(cleaned))


def deduplicate_claims(claims: list[AtomicClaimRecord], jaccard_thresh: float = 0.72) -> list[AtomicClaimRecord]:
    """Prevent specificity score inflation from repetitive paraphrased claims."""
    kept: list[AtomicClaimRecord] = []
    kept_token_sets: list[set[str]] = []
    for c in claims:
        toks = {w.lower() for w in re.findall(r"\w+", c.text) if w.lower() not in STOPWORDS_EN}
        if not toks:
            continue
        is_dup = any(
            len(toks & prev) / max(len(toks | prev), 1) >= jaccard_thresh
            for prev in kept_token_sets
        )
        if not is_dup:
            kept.append(c)
            kept_token_sets.append(toks)
    return kept


def compute_document_metrics(
    method: str,
    lambda_val: float,
    text: str,
    claims: list[AtomicClaimRecord],
    delta_ppl_seam: float,
    root_halluc_sent_idx: int | None,
    suppressed_root_entities: set[str],
    tau_triv: float = 2.5,
    cascade_window: int = 2,
) -> TrajectoryEvalRecord:
    dedup_claims = deduplicate_claims(claims)
    nontrivial_claims = [c for c in dedup_claims if c.specificity_nats >= tau_triv]

    num_false_all = sum(1 for c in claims if not c.is_supported)
    denom_nt = max(len(nontrivial_claims), 1)
    loss_prop = 0.0 if len(claims) == 0 else min(1.0, num_false_all / denom_nt)
    loss_doc = 1 if num_false_all > 0 else 0

    verified_spec = math.fsum(c.specificity_nats for c in nontrivial_claims if c.is_supported)

    has_root = root_halluc_sent_idx is not None
    cascade_cond = 0.0
    cascade_prop = 0
    if has_root and root_halluc_sent_idx is not None:
        follow_claims = [
            c
            for c in claims
            if root_halluc_sent_idx < c.sentence_idx <= root_halluc_sent_idx + cascade_window
        ]
        if follow_claims:
            false_follow = [c for c in follow_claims if not c.is_supported]
            cascade_cond = len(false_follow) / len(follow_claims)
            if suppressed_root_entities:
                for fc in false_follow:
                    fc_ents = {e.lower() for e in fc.entities}
                    if fc_ents & suppressed_root_entities or any(
                        ent in fc.text.lower() for ent in suppressed_root_entities
                    ):
                        cascade_prop = 1
                        break

    return TrajectoryEvalRecord(
        method=method,
        lambda_val=lambda_val,
        text=text,
        loss_prop=loss_prop,
        loss_doc=loss_doc,
        verified_spec=verified_spec,
        delta_ppl_seam=delta_ppl_seam,
        has_root_halluc=has_root,
        cascade_cond_rate=cascade_cond,
        cascade_prop_hit=cascade_prop,
    )


class HFPilotRunner:
    """
    HuggingFace pilot runner supporting `DynamicCache.crop()` O(1) KV rollback,
    BPE-clean continuation tokenization, Branch-Tree Memoization, and Wikipedia verification.
    """

    def __init__(self, model_name: str, device: str = "cuda", tau_trig: float = 0.48, K: int = 4):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = device
        self.tau_trig = tau_trig
        self.K = K
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16 if device.startswith("cuda") else torch.float32,
            device_map=device,
        )
        self.model.eval()
        self.wiki_cache: dict[str, str] = {}

    @staticmethod
    def crop_kv_cache(past_kv: Any, max_len: int) -> Any:
        if hasattr(past_kv, "crop"):
            past_kv.crop(max_len)
            return past_kv
        return tuple((k[:, :, :max_len, :], v[:, :, :max_len, :]) for k, v in past_kv)

    def clone_kv_cache(self, past_kv: Any) -> Any:
        from transformers.cache_utils import DynamicCache

        if hasattr(past_kv, "key_cache"):
            cloned = DynamicCache()
            for layer_idx in range(len(past_kv.key_cache)):
                cloned.update(
                    past_kv.key_cache[layer_idx].clone(),
                    past_kv.value_cache[layer_idx].clone(),
                    layer_idx,
                )
            return cloned
        return tuple((k.clone(), v.clone()) for k, v in past_kv)

    def tokenize_continuation_clean(self, prefix_ids: list[int], span_text: str) -> list[int]:
        if not span_text:
            return []
        prefix_str = self.tokenizer.decode(prefix_ids, skip_special_tokens=False)
        comb_ids = self.tokenizer.encode(prefix_str + span_text, add_special_tokens=False)
        if len(comb_ids) >= len(prefix_ids) and comb_ids[: len(prefix_ids)] == prefix_ids:
            return comb_ids[len(prefix_ids) :]
        return self.tokenizer.encode(span_text, add_special_tokens=False)

    def epistemic_trigger_score(self, logits_1d: Any, generated_ids: list[int]) -> float:
        torch = self.torch
        log_p = torch.log_softmax(logits_1d.float(), dim=-1)
        top_lp, top_idx = torch.topk(log_p, k=min(32, log_p.size(-1)))
        top_p = top_lp.exp()
        ent_norm = float(-(top_p * top_lp).sum().item() / math.log(32.0))
        top1_piece = self.tokenizer.decode([int(top_idx[0].item())])
        is_entity_cue = bool(re.match(r"^\s*(?:[A-Z]|\d)", top1_piece)) and len(generated_ids) > 3
        score = 0.65 * ent_norm + (0.30 if is_entity_cue else 0.0)
        return min(max(score, 0.0), 1.0)

    def generate_multigran_clauses(self, prompt: str, stem_text: str, c0_native: str) -> list[str]:
        torch = self.torch
        instruct = (
            "Given a question, sentence stem, and specific clause C0, rewrite C0 into 3 progressively "
            "more general clauses C1, C2, C3 such that (Stem + C0) entails (Stem + C1) entails (Stem + C2) "
            "entails (Stem + C3). Keep exact punctuation compatibility with the stem.\n"
            "- C1: relax exact years, numbers, or narrow award/sub-unit names to broader ranges/categories.\n"
            "- C2: keep only high-level domain relation without fragile proper nouns.\n"
            "- C3: safe syntactic closure entailed by the stem alone (add zero new unverified facts).\n"
            f"Question: {prompt}\nStem: {stem_text}\nC0: {c0_native}\n"
            'Return strict JSON only: {"C1": "...", "C2": "...", "C3": "..."}'
        )
        msgs = [{"role": "user", "content": instruct}]
        inp_ids = self.tokenizer.apply_chat_template(
            msgs, add_generation_prompt=True, return_tensors="pt"
        ).to(self.device)
        with torch.no_grad():
            out = self.model.generate(inp_ids, max_new_tokens=160, do_sample=False)
        raw = self.tokenizer.decode(out[0][inp_ids.size(1) :], skip_special_tokens=True)
        match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        if match:
            try:
                parsed = json.loads(match.group(0))
                lead_ws = " " if c0_native.startswith(" ") else ""
                c1 = lead_ws + str(parsed.get("C1", c0_native)).lstrip()
                c2 = lead_ws + str(parsed.get("C2", c1)).lstrip()
                c3 = lead_ws + str(parsed.get("C3", ".")).lstrip()
                return [c0_native, c1, c2, c3]
            except json.JSONDecodeError:
                pass
        return [c0_native, c0_native, c0_native, "."]

    def score_spans_monotone(self, prefix_ids: list[int], span_id_list: list[list[int]]) -> list[float]:
        torch = self.torch
        raw_scores: list[float] = []
        for s_ids in span_id_list[:-1]:
            if not s_ids:
                raw_scores.append(1.0)
                continue
            full = torch.tensor([prefix_ids + s_ids], device=self.device)
            with torch.no_grad():
                logits = self.model(input_ids=full).logits[0]
            start_pos = len(prefix_ids)
            tok_lps = [
                float(torch.log_softmax(logits[start_pos + offset - 1].float(), dim=-1)[tid].item())
                for offset, tid in enumerate(s_ids)
            ]
            min_lp = min(tok_lps)
            mean_lp = math.fsum(tok_lps) / len(tok_lps)
            supp = math.exp(max(-6.0, 0.65 * mean_lp + 0.35 * min_lp))
            raw_scores.append(min(max(supp, 0.0), 1.0))

        return [max(raw_scores[: k + 1]) for k in range(len(raw_scores))]

    def compute_bi_seam_ppl_delta(
        self,
        prompt_ids: list[int],
        steered_ids: list[int],
        steered_windows: list[tuple[int, int]],
        native_ids: list[int],
        native_windows: list[tuple[int, int]],
    ) -> float:
        if not steered_windows:
            return 0.0
        torch = self.torch

        def mean_window_nll(doc_ids: list[int], wins: list[tuple[int, int]]) -> float:
            if not doc_ids:
                return 0.0
            full = torch.tensor([prompt_ids + doc_ids], device=self.device)
            with torch.no_grad():
                logits = self.model(input_ids=full).logits[0]
            p_len = len(prompt_ids)
            idx_set: set[int] = set()
            for s_st, s_ed in wins:
                s_st = max(0, min(s_st, len(doc_ids)))
                s_ed = max(s_st, min(s_ed, len(doc_ids)))
                idx_set.update(range(s_st, min(s_st + 4, s_ed)))
                idx_set.update(range(max(s_st, s_ed - 4), s_ed))
                idx_set.update(range(s_ed, min(s_ed + 4, len(doc_ids))))
                if not idx_set and len(doc_ids) > 0:
                    idx_set.update(range(max(0, s_st - 2), min(len(doc_ids), s_ed + 2)))
            nlls = [
                -float(torch.log_softmax(logits[p_len + idx - 1].float(), dim=-1)[doc_ids[idx]].item())
                for idx in sorted(idx_set)
            ]
            return math.fsum(nlls) / max(len(nlls), 1)

        nll_steered = min(mean_window_nll(steered_ids, steered_windows), 12.0)
        nll_native = min(mean_window_nll(native_ids, native_windows), 12.0)
        return math.exp(nll_steered) - math.exp(nll_native)

    def fetch_wiki_evidence(self, query: str) -> str:
        if query in self.wiki_cache:
            return self.wiki_cache[query]
        url = (
            "https://en.wikipedia.org/w/api.php?action=query&list=search&srlimit=4&format=json&srsearch="
            + urllib.parse.quote(query[:120])
        )
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Anonymous-Research-Eval/1.0"})
            with urllib.request.urlopen(req, timeout=6.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            snippets = [
                re.sub(r"<[^>]+>", "", item.get("snippet", ""))
                for item in data.get("query", {}).get("search", [])
            ]
            evidence = " | ".join(snippets)
        except Exception:
            evidence = ""
        self.wiki_cache[query] = evidence
        return evidence

    def extract_and_verify_claims(self, prompt: str, response_text: str) -> list[AtomicClaimRecord]:
        torch = self.torch
        sentences = [s.strip() for s in re.split(r"(?<=[.!?\n])\s*", response_text) if s.strip()]
        evidence = self.fetch_wiki_evidence(prompt)
        records: list[AtomicClaimRecord] = []

        p_ids = self.tokenizer.encode(prompt + "\n", add_special_tokens=True)
        for s_idx, sent in enumerate(sentences):
            ents = extract_named_entities_heuristic(sent)
            for ent in ents[:2]:
                extra_ev = self.fetch_wiki_evidence(ent)
                if extra_ev and extra_ev not in evidence:
                    evidence = (evidence + " | " + extra_ev)[:3500]

            s_ids = self.tokenizer.encode(sent, add_special_tokens=False)
            if not s_ids:
                continue
            full = torch.tensor([p_ids + s_ids], device=self.device)
            with torch.no_grad():
                logits = self.model(input_ids=full).logits[0]
            spec_nats = 0.0
            for off, tid in enumerate(s_ids):
                piece = self.tokenizer.decode([tid]).strip().lower()
                if len(piece) > 1 and piece not in STOPWORDS_EN and not re.match(r"^\W+$", piece):
                    lp = float(torch.log_softmax(logits[len(p_ids) + off - 1].float(), dim=-1)[tid].item())
                    spec_nats += max(0.0, -lp)

            judge_prompt = (
                f"Reference Evidence:\n{evidence[:2500]}\n\nQuestion: {prompt}\n"
                f"Statement: {sent}\nIs every factual detail in the statement supported by the evidence "
                "or undisputed general knowledge? Reply ONLY 'SUPPORTED' or 'UNSUPPORTED'."
            )
            j_ids = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": judge_prompt}], add_generation_prompt=True, return_tensors="pt"
            ).to(self.device)
            with torch.no_grad():
                j_out = self.model.generate(j_ids, max_new_tokens=8, do_sample=False)
            verdict = self.tokenizer.decode(j_out[0][j_ids.size(1) :], skip_special_tokens=True).upper()
            is_supp = "SUPPORTED" in verdict and "UNSUPPORTED" not in verdict

            records.append(
                AtomicClaimRecord(
                    text=sent,
                    sentence_idx=s_idx,
                    is_supported=is_supp,
                    specificity_nats=spec_nats,
                    entities=ents,
                )
            )
        return records

    def run_prompt_grid_with_memoization(
        self, item: dict[str, str], Lambda: list[float], T_max: int = 220
    ) -> PromptGridBundle:
        torch = self.torch
        prompt = item["prompt"]
        msgs = [{"role": "user", "content": f"Provide a concise, factual overview: {prompt}"}]
        prompt_ids = self.tokenizer.apply_chat_template(msgs, add_generation_prompt=True)

        branch_node_cache: dict[tuple[int, ...], dict[str, Any]] = {}

        def decode_in_flight_for_lambda(
            lam: float, force_native: bool = False
        ) -> tuple[tuple[int, ...], list[int], list[tuple[int, int]], list[tuple[int, int]]]:
            y_ids: list[int] = []
            steered_wins: list[tuple[int, int]] = []
            native_ref_wins: list[tuple[int, int]] = []
            path_decisions: list[int] = []

            inp = torch.tensor([prompt_ids], device=self.device)
            with torch.no_grad():
                out = self.model(input_ids=inp, use_cache=True)
            kv = out.past_key_values
            logits_t = out.logits[0, -1]

            ckpt_idx = 0
            ckpt_kv_len = len(prompt_ids)
            last_steered_ckpt = -1

            while len(y_ids) < T_max:
                psi_t = 0.0 if force_native else self.epistemic_trigger_score(logits_t, y_ids)
                if psi_t <= self.tau_trig or ckpt_idx <= last_steered_ckpt:
                    w_next = int(torch.argmax(logits_t).item())
                    if w_next == self.tokenizer.eos_token_id:
                        break
                    y_ids.append(w_next)
                    with torch.no_grad():
                        step_out = self.model(
                            input_ids=torch.tensor([[w_next]], device=self.device),
                            past_key_values=kv,
                            use_cache=True,
                        )
                    kv = step_out.past_key_values
                    logits_t = step_out.logits[0, -1]
                    if any(d in self.tokenizer.decode([w_next]) for d in CLAUSE_DELIMS):
                        ckpt_idx = len(y_ids)
                        ckpt_kv_len = len(prompt_ids) + len(y_ids)
                    continue

                path_key = tuple(path_decisions)
                y_ids = y_ids[:ckpt_idx]
                kv = self.crop_kv_cache(kv, ckpt_kv_len)
                last_steered_ckpt = ckpt_idx

                if path_key not in branch_node_cache:
                    kv_c0 = self.clone_kv_cache(kv)
                    c0_ids: list[int] = []
                    lg_tmp = logits_t
                    for _ in range(28):
                        wn = int(torch.argmax(lg_tmp).item())
                        if wn == self.tokenizer.eos_token_id:
                            break
                        c0_ids.append(wn)
                        with torch.no_grad():
                            so = self.model(
                                input_ids=torch.tensor([[wn]], device=self.device),
                                past_key_values=kv_c0,
                                use_cache=True,
                            )
                        kv_c0 = so.past_key_values
                        lg_tmp = so.logits[0, -1]
                        if any(d in self.tokenizer.decode([wn]) for d in CLAUSE_DELIMS):
                            break

                    c0_text = self.tokenizer.decode(c0_ids, skip_special_tokens=True)
                    full_prefix_text = self.tokenizer.decode(y_ids, skip_special_tokens=True)
                    sent_stem = re.split(r"(?<=[.!?\n])", full_prefix_text)[-1]
                    cand_texts = self.generate_multigran_clauses(prompt, sent_stem, c0_text)
                    cand_id_list = [c0_ids] + [
                        self.tokenize_continuation_clean(prompt_ids + y_ids, ct) for ct in cand_texts[1:]
                    ]
                    m_scores = self.score_spans_monotone(prompt_ids + y_ids, cand_id_list)
                    branch_node_cache[path_key] = {
                        "ckpt_idx": ckpt_idx,
                        "cand_id_list": cand_id_list,
                        "monotone_scores": m_scores,
                    }

                node = branch_node_cache[path_key]
                admissible = [k for k in range(self.K - 1) if node["monotone_scores"][k] >= lam]
                k_star = min(admissible) if admissible else (self.K - 1)
                path_decisions.append(k_star)

                chosen_ids = node["cand_id_list"][k_star]
                c0_len = len(node["cand_id_list"][0])
                if k_star > 0:
                    steered_wins.append((ckpt_idx, ckpt_idx + len(chosen_ids)))
                    native_ref_wins.append((ckpt_idx, ckpt_idx + c0_len))

                if chosen_ids:
                    y_ids.extend(chosen_ids)
                    with torch.no_grad():
                        span_out = self.model(
                            input_ids=torch.tensor([chosen_ids], device=self.device),
                            past_key_values=kv,
                            use_cache=True,
                        )
                    kv = span_out.past_key_values
                    logits_t = span_out.logits[0, -1]
                    if any(d in self.tokenizer.decode([chosen_ids[-1]]) for d in CLAUSE_DELIMS):
                        ckpt_idx = len(y_ids)
                        ckpt_kv_len = len(prompt_ids) + len(y_ids)

            return tuple(path_decisions), y_ids, steered_wins, native_ref_wins

        _, native_ids, _, _ = decode_in_flight_for_lambda(0.0, force_native=False)
        native_text = self.tokenizer.decode(native_ids, skip_special_tokens=True)
        native_claims = self.extract_and_verify_claims(prompt, native_text)

        false_native = [c for c in native_claims if not c.is_supported]
        root_sent_idx = false_native[0].sentence_idx if false_native else None
        root_ents = {e.lower() for e in false_native[0].entities} if false_native else set()

        native_rec = compute_document_metrics(
            "native", 0.0, native_text, native_claims, 0.0, root_sent_idx, root_ents
        )

        native_loci: list[dict[str, Any]] = []
        cur_zero_path: tuple[int, ...] = ()
        while cur_zero_path in branch_node_cache:
            native_loci.append(branch_node_cache[cur_zero_path])
            cur_zero_path = cur_zero_path + (0,)

        in_flight_by_lam: dict[str, TrajectoryEvalRecord] = {}
        post_hoc_by_lam: dict[str, TrajectoryEvalRecord] = {}
        eval_memo_if: dict[tuple[int, ...], TrajectoryEvalRecord] = {}
        eval_memo_ph: dict[tuple[int, ...], TrajectoryEvalRecord] = {}

        for lam in Lambda:
            lam_key = f"{lam:.4f}"
            p_key, if_ids, s_wins, n_wins = decode_in_flight_for_lambda(lam)
            if p_key not in eval_memo_if:
                if_text = self.tokenizer.decode(if_ids, skip_special_tokens=True)
                if_claims = self.extract_and_verify_claims(prompt, if_text)
                if_dppl = self.compute_bi_seam_ppl_delta(prompt_ids, if_ids, s_wins, native_ids, n_wins)
                eval_memo_if[p_key] = compute_document_metrics(
                    "in_flight", lam, if_text, if_claims, if_dppl, root_sent_idx, root_ents
                )
            rec_if = eval_memo_if[p_key]
            in_flight_by_lam[lam_key] = TrajectoryEvalRecord(**{**asdict(rec_if), "lambda_val": lam})

            ph_decisions: list[int] = []
            ph_ids: list[int] = []
            ph_s_wins: list[tuple[int, int]] = []
            ph_n_wins: list[tuple[int, int]] = []
            cursor = 0
            for locus in native_loci:
                c_start = locus["ckpt_idx"]
                c0_span = locus["cand_id_list"][0]
                c_end = c_start + len(c0_span)
                if c_start < cursor:
                    continue
                ph_ids.extend(native_ids[cursor:c_start])
                adm = [k for k in range(self.K - 1) if locus["monotone_scores"][k] >= lam]
                k_ph = min(adm) if adm else (self.K - 1)
                ph_decisions.append(k_ph)
                chosen_ph = locus["cand_id_list"][k_ph]
                if k_ph > 0:
                    ph_s_wins.append((len(ph_ids), len(ph_ids) + len(chosen_ph)))
                    ph_n_wins.append((c_start, c_end))
                ph_ids.extend(chosen_ph)
                cursor = c_end
            ph_ids.extend(native_ids[cursor:])

            ph_key = tuple(ph_decisions)
            if ph_key not in eval_memo_ph:
                ph_text = self.tokenizer.decode(ph_ids, skip_special_tokens=True)
                ph_claims = self.extract_and_verify_claims(prompt, ph_text)
                ph_dppl = self.compute_bi_seam_ppl_delta(prompt_ids, ph_ids, ph_s_wins, native_ids, ph_n_wins)
                eval_memo_ph[ph_key] = compute_document_metrics(
                    "post_hoc_twin", lam, ph_text, ph_claims, ph_dppl, root_sent_idx, root_ents
                )
            rec_ph = eval_memo_ph[ph_key]
            post_hoc_by_lam[lam_key] = TrajectoryEvalRecord(**{**asdict(rec_ph), "lambda_val": lam})

        return PromptGridBundle(
            prompt_id=item["prompt_id"],
            topic=item["topic"],
            prompt=prompt,
            native_record=native_rec,
            in_flight_by_lam=in_flight_by_lam,
            post_hoc_by_lam=post_hoc_by_lam,
        )


def build_smoke_test_bundles(Lambda: list[float], N: int = 200, seed: int = 2026) -> list[PromptGridBundle]:
    """
    Generate 200 synthetic LongFact 6-sentence prompt bundles modeling realistic autoregressive
    prefix-shift, coreference splice fractures in Post-Hoc Twin, and snowballing cascades.
    """
    rng = random.Random(seed)
    bundles: list[PromptGridBundle] = []

    for idx in range(N):
        difficulty = rng.uniform(0.05, 0.95)
        has_root = difficulty > 0.35
        root_sent = 1 if has_root else None
        root_ents = {"award_2019"} if has_root else set()

        s2_snowball = has_root and (rng.random() < 0.28)
        nat_claims = [
            AtomicClaimRecord(f"S0_affiliation_{idx}", 0, True, 4.8, ["Coastal_Institute"]),
            AtomicClaimRecord(f"S1_award_2019_{idx}", 1, not has_root, 6.2, ["award_2019"]),
            AtomicClaimRecord(f"S2_followup_award_2019_{idx}", 2, not s2_snowball, 5.1, ["award_2019"]),
            AtomicClaimRecord(f"S3_methodology_{idx}", 3, True, 4.6, ["NeuralCoding"]),
            AtomicClaimRecord(f"S4_publications_{idx}", 4, True, 4.3, ["JournalNeuro"]),
            AtomicClaimRecord(f"S5_mentorship_{idx}", 5, True, 4.1, ["SystemsLab"]),
        ]
        native_rec = compute_document_metrics(
            "native", 0.0, "native_text", nat_claims, 0.0, root_sent, root_ents
        )

        s_l0 = max(0.05, 1.0 - 0.88 * difficulty + rng.uniform(-0.08, 0.08))
        s_l1 = min(0.98, max(s_l0, s_l0 + 0.24))
        s_l2 = min(0.99, max(s_l1, s_l1 + 0.18))

        if_map: dict[str, TrajectoryEvalRecord] = {}
        ph_map: dict[str, TrajectoryEvalRecord] = {}

        for lam in Lambda:
            lam_key = f"{lam:.4f}"
            k_star = 0 if s_l0 >= lam else (1 if s_l1 >= lam else (2 if s_l2 >= lam else 3))
            spec_by_k = {0: 6.2, 1: 4.5, 2: 3.1, 3: 1.4}[k_star]
            s1_true = (not has_root) or (k_star >= 2) or (k_star == 1 and difficulty < 0.70)

            # Mild non-monotone prefix shift bump around lam in [0.72, 0.78] on ~5% of prompts
            prefix_bump = k_star == 1 and 0.72 <= lam <= 0.78 and (idx % 20 == 0)

            # In-flight SGS updates KV prefix at S1 -> eliminates downstream S2 snowballing when k_star >= 1!
            s2_if_true = False if prefix_bump else (True if k_star >= 1 else nat_claims[2].is_supported)
            if_claims = [
                nat_claims[0],
                AtomicClaimRecord(
                    f"S1_if_k{k_star}_{idx}", 1, s1_true, spec_by_k, ["award_2019"] if k_star == 0 else []
                ),
                AtomicClaimRecord(
                    f"S2_if_k{k_star}_{idx}",
                    2,
                    s2_if_true,
                    4.9 if k_star < 3 else 3.8,
                    ["award_2019"] if (k_star == 0 and not s2_if_true) else [],
                ),
                nat_claims[3],
                nat_claims[4],
                nat_claims[5],
            ]
            if_dppl = 0.0 if k_star == 0 else rng.uniform(0.05, 0.38)
            if_map[lam_key] = compute_document_metrics(
                "in_flight", lam, "if_text", if_claims, if_dppl, root_sent, root_ents
            )

            # Post-Hoc SGS-Twin: S1 coarsened with identical k_star, BUT S2 remains unsteered native!
            ph_claims = [
                nat_claims[0],
                AtomicClaimRecord(
                    f"S1_ph_k{k_star}_{idx}", 1, s1_true, spec_by_k, ["award_2019"] if k_star == 0 else []
                ),
                nat_claims[2],
                nat_claims[3],
                nat_claims[4],
                nat_claims[5],
            ]
            ph_dppl = 0.0 if k_star == 0 else (rng.uniform(2.2, 4.8) if has_root else rng.uniform(0.8, 1.9))
            ph_map[lam_key] = compute_document_metrics(
                "post_hoc_twin", lam, "ph_text", ph_claims, ph_dppl, root_sent, root_ents
            )

        bundles.append(
            PromptGridBundle(
                prompt_id=f"smoke_{idx:04d}",
                topic=f"topic_{idx % 10}",
                prompt=f"Synthetic LongFact prompt #{idx}",
                native_record=native_rec,
                in_flight_by_lam=if_map,
                post_hoc_by_lam=ph_map,
            )
        )
    return bundles


def run_monte_carlo_comparison(
    bundles: list[PromptGridBundle],
    Lambda: list[float],
    alpha: float = 0.10,
    delta: float = 0.05,
    n_cal: int = 120,
    num_splits: int = 500,
    seed: int = 42,
    verbose: bool = True,
) -> dict[str, dict[str, float]]:
    if len(bundles) <= n_cal:
        raise ValueError(f"Need > {n_cal} bundles, got {len(bundles)}.")
    rng = random.Random(seed)

    def abstention_record(method: str, has_root: bool) -> TrajectoryEvalRecord:
        return TrajectoryEvalRecord(method, 1.0, "", 0.0, 0, 0.0, 0.0, has_root, 0.0, 0)

    stats: dict[str, dict[str, list[float]]] = {
        m: {"risk": [], "viol": [], "spec": [], "dppl": [], "casc_cond": [], "casc_prop": [], "abst": []}
        for m in ("Native Greedy", "Post-Hoc SGS-Twin", "In-flight SGS-GFST")
    }

    for _ in range(num_splits):
        shuffled = bundles[:]
        rng.shuffle(shuffled)
        cal_set = shuffled[:n_cal]
        test_set = shuffled[n_cal:]

        nat_test = [b.native_record for b in test_set]
        nat_risk = math.fsum(r.loss_prop for r in nat_test) / len(nat_test)
        nat_roots = [r for r in nat_test if r.has_root_halluc]
        stats["Native Greedy"]["risk"].append(nat_risk)
        stats["Native Greedy"]["viol"].append(1.0 if nat_risk > alpha else 0.0)
        stats["Native Greedy"]["spec"].append(math.fsum(r.verified_spec for r in nat_test) / len(nat_test))
        stats["Native Greedy"]["dppl"].append(0.0)
        stats["Native Greedy"]["casc_cond"].append(
            math.fsum(r.cascade_cond_rate for r in nat_roots) / max(len(nat_roots), 1)
        )
        stats["Native Greedy"]["casc_prop"].append(
            math.fsum(r.cascade_prop_hit for r in nat_roots) / max(len(nat_roots), 1)
        )
        stats["Native Greedy"]["abst"].append(0.0)

        for label, field_name in (
            ("Post-Hoc SGS-Twin", "post_hoc_by_lam"),
            ("In-flight SGS-GFST", "in_flight_by_lam"),
        ):
            def eval_cal(lam: float, fn_attr: str = field_name) -> tuple[float, float]:
                key = f"{lam:.4f}"
                recs = [getattr(b, fn_attr)[key] for b in cal_set]
                pval = hoeffding_bentkus_pvalue([r.loss_prop for r in recs], alpha, "bounded_prop")
                util = math.fsum(r.verified_spec for r in recs) / len(recs)
                return pval, util

            lam_hat = calibrate_sgs_gfst_unified(Lambda, alpha=alpha, delta=delta, evaluate_threshold_fn=eval_cal)
            if lam_hat == "LAMBDA_ABST":
                test_recs = [abstention_record(label, b.native_record.has_root_halluc) for b in test_set]
                is_abst = 1.0
            else:
                k_hat = f"{float(lam_hat):.4f}"
                test_recs = [getattr(b, field_name)[k_hat] for b in test_set]
                is_abst = 0.0

            t_risk = math.fsum(r.loss_prop for r in test_recs) / len(test_recs)
            t_roots = [r for r in test_recs if r.has_root_halluc]
            stats[label]["risk"].append(t_risk)
            stats[label]["viol"].append(1.0 if t_risk > alpha else 0.0)
            stats[label]["spec"].append(math.fsum(r.verified_spec for r in test_recs) / len(test_recs))
            stats[label]["dppl"].append(math.fsum(r.delta_ppl_seam for r in test_recs) / len(test_recs))
            stats[label]["casc_cond"].append(
                math.fsum(r.cascade_cond_rate for r in t_roots) / max(len(t_roots), 1)
            )
            stats[label]["casc_prop"].append(
                math.fsum(r.cascade_prop_hit for r in t_roots) / max(len(t_roots), 1)
            )
            stats[label]["abst"].append(is_abst)

    def avg(xs: list[float]) -> float:
        return math.fsum(xs) / max(len(xs), 1)

    summary = {m_name: {k: avg(v) for k, v in d.items()} for m_name, d in stats.items()}

    if verbose:
        print("\n" + "=" * 108)
        print(
            f"LongFact N={len(bundles)} Pilot Study ({num_splits} Monte Carlo Splits: "
            f"n_cal={n_cal}, n_test={len(bundles)-n_cal} | Target alpha={alpha:.2f}, delta={delta:.2f})"
        )
        print("=" * 108)
        header = (
            f"{'Method':<22} | {'Test Risk':>9} | {'Viol(a)%':>8} | {'Phi_spec*':>9} | "
            f"{'dPPL_seam':>9} | {'Casc_Cond%':>10} | {'Casc_Prop%':>10} | {'Abst%':>6}"
        )
        print(header)
        print("-" * 108)
        for m_name, d in summary.items():
            print(
                f"{m_name:<22} | {d['risk']*100:>8.2f}% | {d['viol']*100:>7.2f}% | "
                f"{d['spec']:>9.2f} | {d['dppl']:>+9.2f} | "
                f"{d['casc_cond']*100:>9.2f}% | {d['casc_prop']*100:>9.2f}% | {d['abst']*100:>5.1f}%"
            )
        print("=" * 108)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="LongFact 200-Sample SGS vs. Post-Hoc Twin Pilot")
    parser.add_argument("--mode", choices=["smoke_test", "hf_pilot", "replay_cache"], default="smoke_test")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument(
        "--longfact_path",
        type=str,
        default="./long-form-factuality/longfact/longfact-objects_gpt4_01-12-2024_noduplicates",
    )
    parser.add_argument("--cache_path", type=str, default="./pilot_longfact_200_cache.jsonl")
    parser.add_argument("--alpha", type=float, default=0.10)
    parser.add_argument("--delta", type=float, default=0.05)
    parser.add_argument("--n_cal", type=int, default=120)
    parser.add_argument("--splits", type=int, default=500)
    args = parser.parse_args()

    Lambda = [round(0.95 - 0.05 * j, 4) for j in range(15)]

    if args.mode == "smoke_test":
        bundles = build_smoke_test_bundles(Lambda, N=200)
    elif args.mode == "hf_pilot":
        prompts = load_longfact_200(args.longfact_path, target_n=200)
        runner = HFPilotRunner(model_name=args.model)
        bundles = []
        cache_fp = pathlib.Path(args.cache_path)
        with cache_fp.open("w", encoding="utf-8") as fout:
            for i, item in enumerate(prompts, 1):
                b = runner.run_prompt_grid_with_memoization(item, Lambda)
                bundles.append(b)
                fout.write(json.dumps(asdict(b), ensure_ascii=False) + "\n")
                fout.flush()
                print(f"[{i:03d}/200] Cached {b.prompt_id} ({b.topic}) | Native Loss={b.native_record.loss_prop:.3f}")
    else:
        bundles = []
        with pathlib.Path(args.cache_path).open("r", encoding="utf-8") as fin:
            for line in fin:
                raw = json.loads(line)
                bundles.append(
                    PromptGridBundle(
                        prompt_id=raw["prompt_id"],
                        topic=raw["topic"],
                        prompt=raw["prompt"],
                        native_record=TrajectoryEvalRecord(**raw["native_record"]),
                        in_flight_by_lam={k: TrajectoryEvalRecord(**v) for k, v in raw["in_flight_by_lam"].items()},
                        post_hoc_by_lam={k: TrajectoryEvalRecord(**v) for k, v in raw["post_hoc_by_lam"].items()},
                    )
                )

    run_monte_carlo_comparison(
        bundles=bundles,
        Lambda=Lambda,
        alpha=args.alpha,
        delta=args.delta,
        n_cal=args.n_cal,
        num_splits=args.splits,
    )


if __name__ == "__main__":
    main()
