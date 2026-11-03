"""The LLM judge, driven against a scripted backend.

The behaviour worth pinning is not that a well-formed reply parses --- it is
that **every** malformed one abstains. A judge that guessed would manufacture a
`JUDGE_FALSE_POSITIVE` or erase one, and that cell is what RQ3 reports.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from linalg_rag.models.llm_judge import (
    DEFAULT_RUBRIC_PATH,
    DraftRubricError,
    RubricJudge,
    load_rubric,
)
from linalg_rag.protocols import (
    ChatMessage,
    GenerationParams,
    LLMResponse,
    TokenUsage,
    ToolSpec,
    Validator,
)
from linalg_rag.types import (
    Chunk,
    ComponentProvenance,
    ContentRef,
    EvaluationItem,
    Solution,
    SolutionStep,
    VerifiabilityStratum,
)

REPO = Path(__file__).resolve().parent.parent


class _ScriptedBackend:
    """Returns one canned completion. Implements ``LLMBackend``."""

    def __init__(self, text: str, finish_reason: str | None = "stop") -> None:
        self.text = text
        self.finish_reason = finish_reason
        self.model_id = "scripted-judge-model"
        self.model_version: str | None = "build-1"
        self.context_window_tokens: int | None = None
        self.supports_tool_calls = False
        self.sent: list[ChatMessage] = []

    def generate(
        self,
        messages: Sequence[ChatMessage],
        params: GenerationParams,
        *,
        tools: Sequence[ToolSpec] | None = None,
    ) -> LLMResponse:
        self.sent = list(messages)
        return LLMResponse(
            text=self.text,
            finish_reason=self.finish_reason,
            usage=TokenUsage(prompt_tokens=11, completion_tokens=5),
            latency_ms=42.0,
            provenance=ComponentProvenance(
                component="llm_backend",
                implementation="test._ScriptedBackend",
                config_hash="0" * 64,
                model_id=self.model_id,
                model_version=self.model_version,
            ),
        )


def _item() -> EvaluationItem:
    return EvaluationItem(
        item_id="i1",
        topic="t",
        stratum=VerifiabilityStratum.NOT,
        problem_ref=ContentRef(relative_path="items.yaml", key="i1"),
    )


def _solution(n_steps: int = 2) -> Solution:
    return Solution(
        solution_id="s1",
        item_id="i1",
        steps=tuple(
            SolutionStep(step_index=i, statement=f"step {i}", is_final=i == n_steps - 1)
            for i in range(n_steps)
        ),
        provenance=ComponentProvenance(
            component="agent", implementation="test", config_hash="0" * 64
        ),
    )


def _chunk(text: str) -> Chunk:
    return Chunk(
        chunk_id="c1",
        document_id="d1",
        text=text,
        ordinal=0,
        char_start=0,
        char_end=len(text),
        strategy="fixed_size",
        provenance=ComponentProvenance(
            component="chunker", implementation="test", config_hash="0" * 64
        ),
    )


def _judge(reply: str, finish_reason: str | None = "stop") -> tuple[RubricJudge, _ScriptedBackend]:
    backend = _ScriptedBackend(reply, finish_reason)
    judge = RubricJudge(
        backend=backend,
        rubric_path=REPO / DEFAULT_RUBRIC_PATH,
        allow_draft_rubric=True,
    )
    return judge, backend


def _well_formed(sound: Any = True, n_steps: int = 2) -> str:
    return json.dumps(
        {
            "steps": [
                {"step_index": i, "is_sound": sound, "confidence": 0.8, "rationale": "because"}
                for i in range(n_steps)
            ],
            "overall_is_sound": sound,
            "rationale": "overall",
        }
    )


class TestTheRubricIsAnArtefact:
    def test_the_shipped_rubric_loads(self) -> None:
        rubric = load_rubric(REPO / DEFAULT_RUBRIC_PATH, allow_draft=True)
        assert rubric.criteria and rubric.scope

    def test_a_draft_rubric_is_refused_without_the_opt_in(self) -> None:
        """A provisional instrument must not be selectable by accident (D46)."""
        with pytest.raises(DraftRubricError, match="provenance"):
            load_rubric(REPO / DEFAULT_RUBRIC_PATH)

    def test_the_shipped_rubric_is_still_a_draft(self) -> None:
        """Flip this when D24's agreement study exists, not before."""
        assert load_rubric(REPO / DEFAULT_RUBRIC_PATH, allow_draft=True).is_draft

    def test_the_version_reaches_the_report(self) -> None:
        """Two runs scored under different wordings are different measurements."""
        judge, _ = _judge(_well_formed())
        report = judge.validate(_item(), _solution())
        assert (
            report.provenance.parameters["rubric_version"]
            == load_rubric(REPO / DEFAULT_RUBRIC_PATH, allow_draft=True).version
        )


class TestItSatisfiesTheProtocol:
    def test_it_is_a_validator(self) -> None:
        judge, _ = _judge(_well_formed())
        assert isinstance(judge, Validator)

    def test_the_report_is_tagged_as_judged_not_certified(self) -> None:
        judge, _ = _judge(_well_formed())
        report = judge.validate(_item(), _solution())
        assert report.instrument.value == "llm_judge"

    def test_the_model_that_answered_is_recorded(self) -> None:
        judge, _ = _judge(_well_formed())
        report = judge.validate(_item(), _solution())
        assert report.provenance.model_id == "scripted-judge-model"
        assert report.provenance.model_version == "build-1"


class TestThePrompt:
    def test_the_problem_statement_is_shown_when_supplied(self) -> None:
        judge, backend = _judge(_well_formed())
        judge.validate(_item(), _solution(), problem="Data la matrice A...")
        assert "Data la matrice A..." in backend.sent[1].content

    def test_a_missing_statement_is_declared_rather_than_hidden(self) -> None:
        """A judge without the question is a weaker instrument, and says so."""
        judge, backend = _judge(_well_formed())
        judge.validate(_item(), _solution())
        assert "not supplied" in backend.sent[1].content

    def test_every_step_index_is_named(self) -> None:
        judge, backend = _judge(_well_formed(n_steps=3))
        judge.validate(_item(), _solution(3))
        assert "0, 1, 2" in backend.sent[1].content


class TestAWellFormedReply:
    @pytest.mark.parametrize("verdict", [True, False, None], ids=["sound", "unsound", "declined"])
    def test_each_verdict_survives_the_round_trip(self, verdict: Any) -> None:
        judge, _ = _judge(_well_formed(verdict))
        report = judge.validate(_item(), _solution())
        assert report.overall_is_sound is verdict
        assert [j.is_sound for j in report.step_judgements] == [verdict, verdict]

    def test_one_judgement_per_step(self) -> None:
        judge, _ = _judge(_well_formed(n_steps=3))
        report = judge.validate(_item(), _solution(3))
        assert [j.step_index for j in report.step_judgements] == [0, 1, 2]

    def test_a_fenced_reply_is_read(self) -> None:
        """Wrapping JSON in a fence is a formatting habit, not a wrong answer."""
        judge, _ = _judge(f"```json\n{_well_formed()}\n```")
        assert judge.validate(_item(), _solution()).overall_is_sound is True


class TestEveryMalformedReplyAbstains:
    """The whole point: a judge that guessed would manufacture RQ3's headline cell."""

    @pytest.mark.parametrize(
        "reply",
        [
            "not json at all",
            "[1, 2, 3]",
            json.dumps({"steps": "not a list"}),
            json.dumps({"steps": [{"step_index": "zero", "is_sound": True}]}),
            json.dumps({"steps": [{"step_index": -1, "is_sound": True}]}),
            json.dumps({"steps": [{"step_index": 0, "is_sound": "yes"}]}),
            json.dumps({"steps": [{"step_index": 0, "is_sound": True, "confidence": 2.0}]}),
            json.dumps(
                {
                    "steps": [
                        {"step_index": 0, "is_sound": True},
                        {"step_index": 0, "is_sound": False},
                    ]
                }
            ),
            json.dumps({"steps": [{"step_index": 0, "is_sound": True}]}),
            json.dumps(
                {
                    "steps": [
                        {"step_index": 0, "is_sound": True},
                        {"step_index": 5, "is_sound": True},
                    ]
                }
            ),
            json.dumps({"steps": [], "overall_is_sound": True}),
        ],
        ids=[
            "not-json",
            "json-but-not-an-object",
            "steps-not-a-list",
            "non-integer-index",
            "negative-index",
            "non-boolean-verdict",
            "confidence-out-of-range",
            "two-judgements-for-one-step",
            "a-step-missing",
            "a-step-nobody-asked-about",
            "no-steps-at-all",
        ],
    )
    def test_it_abstains_and_names_the_reason(self, reply: str) -> None:
        judge, _ = _judge(reply)
        report = judge.validate(_item(), _solution())
        assert report.overall_is_sound is None
        assert all(j.is_sound is None for j in report.step_judgements)
        assert report.rationale is not None and report.rationale.startswith("judge abstained:")

    def test_an_abstention_still_carries_one_judgement_per_step(self) -> None:
        """Consumers index judgements by step; a short report would silently drop steps."""
        judge, _ = _judge("not json at all")
        report = judge.validate(_item(), _solution(3))
        assert [j.step_index for j in report.step_judgements] == [0, 1, 2]

    def test_a_duplicated_index_never_reaches_the_report_model(self) -> None:
        """`ValidationReport` raises on duplicates; a malformed reply is not a crash.

        It is a measurement outcome, so it is caught before construction and
        recorded as an abstention.
        """
        reply = json.dumps(
            {"steps": [{"step_index": 0, "is_sound": True}, {"step_index": 0, "is_sound": True}]}
        )
        judge, _ = _judge(reply)
        report = judge.validate(_item(), _solution())
        assert len({j.step_index for j in report.step_judgements}) == len(report.step_judgements)


class TestTheDefectsFoundInReview:
    """One test per bug this file's subject actually had."""

    def test_a_truncated_reply_is_not_filed_as_nonsense(self) -> None:
        """`finish_reason=length` means we did not give the model room.

        Filing it as a malformed reply inflates the abstention rate for a reason
        that looks like the model's reluctance and is in fact our own budget.
        """
        judge, _ = _judge(_well_formed()[:40], finish_reason="length")
        report = judge.validate(_item(), _solution())
        assert report.overall_is_sound is None
        assert "truncated" in (report.rationale or "")

    def test_a_boolean_confidence_is_refused(self) -> None:
        """`isinstance(True, int)` is True, so this once scored 1.0."""
        reply = json.dumps(
            {
                "steps": [{"step_index": 0, "is_sound": True, "confidence": True}],
                "overall_is_sound": True,
            }
        )
        judge, _ = _judge(reply)
        report = judge.validate(_item(), _solution(1))
        assert report.overall_is_sound is None

    def test_the_config_hash_follows_the_rubric_not_its_path(self, tmp_path: Path) -> None:
        """The same instrument reached by two paths is one configuration."""
        copy = tmp_path / "same_rubric.yaml"
        copy.write_bytes((REPO / DEFAULT_RUBRIC_PATH).read_bytes())
        here, _ = _judge(_well_formed())
        there = RubricJudge(
            backend=_ScriptedBackend(_well_formed()),
            rubric_path=copy,
            allow_draft_rubric=True,
        )
        assert here._params["rubric_sha256"] == there._params["rubric_sha256"]

    def test_what_the_judgement_cost_is_recorded(self) -> None:
        """RQ2 asks what a configuration costs; the report used to drop this."""
        judge, _ = _judge(_well_formed())
        report = judge.validate(_item(), _solution())
        assert report.usage.completion_tokens == 5
        assert report.latency_ms == 42.0

    def test_an_abstention_records_its_cost_too(self) -> None:
        """A judgement that decided nothing still spent tokens."""
        judge, _ = _judge("not json")
        report = judge.validate(_item(), _solution())
        assert report.usage.prompt_tokens == 11

    def test_truncated_evidence_says_so(self) -> None:
        """A chunk cut mid-sentence and shown as whole invites a wrong verdict."""
        chunk = _chunk("x" * 500)
        judge, backend = _judge(_well_formed())
        judge.max_evidence_chars = 100
        judge.validate(_item(), _solution(), evidence=[chunk])
        assert "truncated" in backend.sent[1].content

    def test_evidence_past_the_budget_is_named_not_dropped(self) -> None:
        judge, backend = _judge(_well_formed())
        judge.max_evidence_chars = 10
        judge.validate(_item(), _solution(), evidence=[_chunk("y" * 50), _chunk("z" * 50)])
        assert "omitted: evidence budget exhausted" in backend.sent[1].content


class TestItIsReachableFromAConfig:
    """The path a run actually takes: YAML kind -> instance, with the backend.

    Nothing tested this before. The judge worked and the registry worked, and
    whether the two met was established by reading rather than by running.
    """

    def test_the_registry_builds_the_judge_and_injects_the_backend(self) -> None:
        from linalg_rag.config import ComponentConfig
        from linalg_rag.models.registry import build_component

        backend = _ScriptedBackend(_well_formed())
        judge = build_component(
            "validator",
            ComponentConfig(
                kind="rubric",
                params={
                    "rubric_path": str(REPO / DEFAULT_RUBRIC_PATH),
                    "allow_draft_rubric": True,
                },
            ),
            backend=backend,
        )
        assert isinstance(judge, RubricJudge)
        assert judge.validate(_item(), _solution()).overall_is_sound is True

    def test_a_judge_configured_without_a_backend_is_refused_at_build_time(self) -> None:
        """Not per item, later, in the middle of a run."""
        from linalg_rag.config import ComponentConfig
        from linalg_rag.models.registry import UnknownComponentError, build_component

        with pytest.raises(UnknownComponentError, match="llm_backend"):
            build_component(
                "validator",
                ComponentConfig(kind="rubric", params={"allow_draft_rubric": True}),
            )

    def test_the_backend_is_reachable_by_its_kind(self) -> None:
        from linalg_rag.config import ComponentConfig
        from linalg_rag.models.registry import build_component

        built = build_component(
            "llm_backend",
            ComponentConfig(
                kind="chat_completions",
                params={"base_url": "http://localhost:8080/v1", "model_id": "m"},
            ),
        )
        assert built is not None and built.model_id == "m"


class TestASolutionWithNoSteps:
    def test_it_is_never_reported_as_sound(self) -> None:
        """The judge was asked to judge nothing and answered yes.

        A generator that produced no steps then scored as one that produced
        sound work, and no step-level measurement could contradict it --- there
        were no steps to measure.
        """
        judge, _ = _judge(json.dumps({"steps": [], "overall_is_sound": True}))
        report = judge.validate(_item(), _solution(0))
        assert report.overall_is_sound is None
        assert "nothing to judge" in (report.rationale or "")

    def test_the_model_is_not_even_asked(self) -> None:
        """There is nothing to send, and a call would bill for it."""
        judge, backend = _judge(json.dumps({"steps": [], "overall_is_sound": True}))
        judge.validate(_item(), _solution(0))
        assert backend.sent == []

    def test_the_record_does_not_claim_a_model_answered(self) -> None:
        judge, _ = _judge(json.dumps({"steps": [], "overall_is_sound": True}))
        report = judge.validate(_item(), _solution(0))
        assert report.provenance.model_id is None
        assert report.latency_ms is None


class TestTheRq3ConfigItselfBuilds:
    """The versioned config, not a synthetic one.

    `temperature: 0.0` sat under `llm_backend` while `ChatCompletionsBackend`
    takes no such parameter, so the stanza would have failed at construction ---
    on the machine running the experiment, after the corpus had loaded. A config
    that names components is only as good as the components it can build.
    """

    CONFIG = REPO / "experiments/rq3_verification/config.yaml"

    def _raw(self) -> dict[str, Any]:
        import yaml

        loaded = yaml.safe_load(self.CONFIG.read_text(encoding="utf-8"))
        assert isinstance(loaded, dict)
        return loaded

    def test_the_backend_stanza_builds(self) -> None:
        from linalg_rag.config import ComponentConfig
        from linalg_rag.models.registry import build_component

        backend = build_component("llm_backend", ComponentConfig(**self._raw()["llm_backend"]))
        assert backend is not None
        # The name of a variable, never a key: this file is versioned.
        assert backend.api_key_env and not backend.api_key_env.startswith("nvapi")

    def test_the_validator_stanza_builds_on_that_backend(self) -> None:
        from linalg_rag.config import ComponentConfig
        from linalg_rag.models.registry import build_component

        raw = self._raw()
        backend = build_component("llm_backend", ComponentConfig(**raw["llm_backend"]))
        judge = build_component("validator", ComponentConfig(**raw["validator"]), backend=backend)
        assert isinstance(judge, RubricJudge)
        assert judge.backend is backend

    def test_no_key_is_written_into_the_versioned_config(self) -> None:
        """The one mistake in this file that could not be undone by editing it."""
        text = self.CONFIG.read_text(encoding="utf-8")
        assert "nvapi-" not in text


class TestJsonMode:
    """`response_format` asks the endpoint to constrain the reply to an object.

    Verified against the live endpoint before being offered here: it is accepted
    and honoured. It stays OFF by default anyway --- an endpoint that ignored an
    unknown field would leave a run believing in a guarantee it never had, and
    turning it on changes what the model is answering under.
    """

    def test_it_is_off_by_default(self) -> None:
        judge, _ = _judge(_well_formed())
        assert judge._generation.extra == {}
        assert judge._params["json_mode"] is False

    def test_enabling_it_asks_the_endpoint_for_an_object(self) -> None:
        judge = RubricJudge(
            backend=_ScriptedBackend(_well_formed()),
            rubric_path=REPO / DEFAULT_RUBRIC_PATH,
            allow_draft_rubric=True,
            json_mode=True,
        )
        assert judge._generation.extra == {"response_format": {"type": "json_object"}}

    def test_it_reaches_the_wire_through_extra(self) -> None:
        """`GenerationParams.extra` is the seam; nothing new was added to it."""
        from linalg_rag.models.chat_backend import ChatCompletionsBackend

        sent: dict[str, Any] = {}

        def transport(url: str, headers: Any, body: bytes, timeout_s: float) -> Any:
            sent.update(json.loads(body.decode("utf-8")))
            return {"choices": [{"message": {"content": _well_formed()}}]}

        backend = ChatCompletionsBackend(base_url="http://x/v1", model_id="m", transport=transport)
        judge = RubricJudge(
            backend=backend,
            rubric_path=REPO / DEFAULT_RUBRIC_PATH,
            allow_draft_rubric=True,
            json_mode=True,
        )
        judge.validate(_item(), _solution())
        assert sent["response_format"] == {"type": "json_object"}

    def test_it_changes_the_config_hash(self) -> None:
        """Turning it on is a different instrument, so it is a different run."""
        from linalg_rag.config import canonical_hash

        off, _ = _judge(_well_formed())
        on = RubricJudge(
            backend=_ScriptedBackend(_well_formed()),
            rubric_path=REPO / DEFAULT_RUBRIC_PATH,
            allow_draft_rubric=True,
            json_mode=True,
        )
        assert canonical_hash(off._params) != canonical_hash(on._params)


class TestJudgeWithoutAnItem:
    """`judge` is `validate` for a solution that belongs to no evaluation set.

    The web app judges problems a student types, which carry no curated stratum,
    and `EvaluationItem` cannot be built without one. The entry point exists so
    that no caller has to invent a stratum to reach the judge --- and it must be
    the same instrument, not a second one.
    """

    @pytest.mark.parametrize(
        "reply, finish_reason",
        [
            (_well_formed(True), "stop"),
            (_well_formed(False), "stop"),
            ("not json", "stop"),
            (_well_formed(True), "length"),
        ],
    )
    def test_it_returns_what_validate_returns(self, reply: str, finish_reason: str) -> None:
        by_item, sent_by_item = _judge(reply, finish_reason)
        by_id, sent_by_id = _judge(reply, finish_reason)
        via_validate = by_item.validate(_item(), _solution(), problem="p")
        via_judge = by_id.judge("i1", _solution(), problem="p")
        assert via_judge == via_validate
        assert sent_by_id.sent == sent_by_item.sent

    def test_an_empty_solution_still_abstains_without_asking(self) -> None:
        judge, backend = _judge(_well_formed(True))
        report = judge.judge("free-input", _solution(0))
        assert report.overall_is_sound is None
        assert report.item_id == "free-input"
        assert backend.sent == []


class TestTheRefusedReplyIsKept:
    """An abstention keeps the text it was refused on, and only an abstention.

    Without it nobody can tell whether the model broke the format or the parser
    was too strict: the September 2026 runs abstained on 7 to 17% of the items
    with "a `steps` entry is not an object" and kept no reply to look at.
    """

    def test_a_step_entry_that_is_not_an_object_keeps_the_reply(self) -> None:
        reply = json.dumps({"steps": ["sound", "sound"], "overall_is_sound": True})
        judge, _ = _judge(reply)
        report = judge.validate(_item(), _solution(), problem="p")
        assert report.overall_is_sound is None
        assert "were not objects" in (report.rationale or "")
        assert report.raw_reply == reply

    def test_a_reply_that_is_not_json_keeps_the_reply(self) -> None:
        judge, _ = _judge("not json")
        assert judge.validate(_item(), _solution(), problem="p").raw_reply == "not json"

    def test_a_truncated_reply_keeps_the_reply(self) -> None:
        reply = _well_formed(True)
        judge, _ = _judge(reply, "length")
        assert judge.validate(_item(), _solution(), problem="p").raw_reply == reply

    def test_a_reply_that_was_read_keeps_nothing(self) -> None:
        judge, _ = _judge(_well_formed(True))
        report = judge.validate(_item(), _solution(), problem="p")
        assert report.overall_is_sound is True
        assert report.raw_reply is None

    def test_no_reply_no_text(self) -> None:
        judge, _ = _judge(_well_formed(True))
        assert judge.judge("free-input", _solution(0)).raw_reply is None


def _with_tail(sound: bool = True, n_steps: int = 2) -> str:
    """Nemotron's reply as the D133 diagnosis found it, 20 times out of 20: one
    judgement per step, then an echo of the top-level keys inside the list."""
    body = json.loads(_well_formed(sound, n_steps))
    body["steps"] += ["overall_is_sound", sound, "rationale"]
    return json.dumps(body)


class TestStrayEntriesBesideTheJudgements:
    """D136. Bare values in the `steps` list hold no judgement and are set aside;
    the reply is read only if the judgements that are there cover every step."""

    def test_the_echoed_keys_are_set_aside_and_the_reply_is_read(self) -> None:
        reply = _with_tail(True)
        judge, _ = _judge(reply)
        report = judge.validate(_item(), _solution(), problem="p")
        assert report.overall_is_sound is True
        assert [j.is_sound for j in report.step_judgements] == [True, True]
        assert report.raw_reply == reply  # read after a repair: kept to be audited

    def test_an_unsound_verdict_survives_the_tail(self) -> None:
        judge, _ = _judge(_with_tail(False))
        assert judge.validate(_item(), _solution(), problem="p").overall_is_sound is False

    def test_a_tail_with_a_step_missing_still_abstains(self) -> None:
        body = json.loads(_with_tail(True))
        body["steps"] = body["steps"][1:]  # step 0 gone
        judge, _ = _judge(json.dumps(body))
        report = judge.validate(_item(), _solution(), problem="p")
        assert report.overall_is_sound is None
        assert "were not objects" in (report.rationale or "")

    def test_a_list_among_the_steps_still_abstains(self) -> None:
        body = json.loads(_well_formed(True))
        body["steps"].append([0, True])
        judge, _ = _judge(json.dumps(body))
        assert judge.validate(_item(), _solution(), problem="p").overall_is_sound is None

    def test_a_clean_reply_keeps_no_text(self) -> None:
        judge, _ = _judge(_well_formed(True))
        assert judge.validate(_item(), _solution(), problem="p").raw_reply is None
