import json
import unittest
from types import SimpleNamespace

import torch
from fastapi.testclient import TestClient

from nanovllm.serving.internal_api import (
    build_layout_from_engine,
    create_internal_app,
)
from nanovllm.serving.kv_transfer_config import STORE_CONNECTOR, KVTransferConfig


class FakeEngine:
    def __init__(self):
        self.model_runner = SimpleNamespace(
            kv_cache=torch.empty(2, 2, 4, 4, 2, 3),
            model=None,
        )
        self.prefill_calls = []

    def prefill_with_prefix(self, prompt, sampling_params, prefix=None):
        self.prefill_calls.append(
            {
                "prompt": list(prompt),
                "sampling": sampling_params,
                "prefix": prefix,
            }
        )
        return {
            "token_ids": list(prompt) + [20],
            "num_prompt_tokens": len(prompt),
            "finished": False,
        }


class FakeRouter:
    def __init__(self):
        self.engine = FakeEngine()
        self.config = SimpleNamespace(max_model_len=4096)
        self.tokenizer = None
        self.generated = []
        self.prefilled = []
        self.aborted = []

    async def generate(
        self,
        prompt,
        sampling_params,
        request_id=None,
        stop=None,
        kv_transfer_params=None,
    ):
        self.generated.append(
            {
                "prompt": list(prompt),
                "sampling": sampling_params,
                "request_id": request_id,
                "stop": stop,
                "kv_transfer_params": kv_transfer_params,
            }
        )
        yield {
            "request_id": request_id,
            "token_ids": [10],
            "text": "A",
            "delta_text": "A",
            "finished": False,
            "finish_reason": None,
            "num_prompt_tokens": 3,
            "num_generated_tokens": 1,
        }
        yield {
            "request_id": request_id,
            "token_ids": [10, 11],
            "text": "AB",
            "delta_text": "B",
            "finished": True,
            "finish_reason": "stop",
            "num_prompt_tokens": 3,
            "num_generated_tokens": 2,
            "kv_transfer_params": kv_transfer_params,
        }

    async def add_prefilled(self, prefill_result, request_id, stop=None):
        self.prefilled.append(
            {
                "result": prefill_result,
                "request_id": request_id,
                "stop": stop,
            }
        )
        return 0, [20]

    async def stream(self, request_id):
        yield {
            "request_id": request_id,
            "token_ids": [20, 21],
            "text": "P",
            "delta_text": "P",
            "finished": True,
            "finish_reason": "length",
            "num_prompt_tokens": 3,
            "num_generated_tokens": 1,
        }

    async def abort(self, request_id):
        self.aborted.append(request_id)


class PlainRouter:
    """Router shaped like the existing AsyncLLMEngine (no kv_transfer_params)."""

    def __init__(self):
        self.engine = FakeEngine()
        self.prompts = []

    async def generate(self, prompt, sampling_params, request_id=None, stop=None):
        self.prompts.append(list(prompt))
        yield {
            "request_id": request_id,
            "token_ids": [7],
            "text": "Z",
            "delta_text": "Z",
            "finished": True,
            "finish_reason": "length",
            "num_prompt_tokens": len(prompt),
            "num_generated_tokens": 1,
        }


class FakeLinearAttention:
    def __init__(self, slots=3):
        self.conv_state = torch.zeros(slots, 5, 2)
        self.recurrent_state = torch.zeros(slots, 2, 3, 2)


class FakeLayer:
    layer_type = "linear_attention"

    def __init__(self):
        self.linear_attn = FakeLinearAttention()


class FakeLanguageModel:
    def __init__(self):
        self.layers = [FakeLayer()]


class FakeModel:
    def __init__(self):
        self.model = SimpleNamespace(language_model=FakeLanguageModel())


def kv_config():
    return KVTransferConfig.from_dict(
        {
            "kv_connector": STORE_CONNECTOR,
            "kv_role": "kv_producer",
            "kv_connector_extra_config": {
                "pool": {"enabled": True},
                "prefix": {"lookahead_tokens": 8},
            },
        }
    )


class InternalApiTests(unittest.TestCase):
    def make_app(self, engine_router=None, role="P"):
        router = engine_router or FakeRouter()
        layout = build_layout_from_engine(router.engine, "test-scope")
        app = create_internal_app(
            router,
            model="fake-model",
            role=role,
            layout=layout,
            kv_config=kv_config(),
            worker_id="worker-0",
        )
        return app, router, layout

    def test_health(self):
        app, _, _ = self.make_app()
        response = TestClient(app).get("/internal/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(), {"status": "ok", "ready": True, "role": "P"}
        )

    def test_info_reports_layout(self):
        app, _, layout = self.make_app()
        response = TestClient(app).get("/internal/info")
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["status"], "ok")
        self.assertTrue(body["ready"])
        self.assertEqual(body["role"], "P")
        self.assertEqual(body["model"], "fake-model")
        self.assertEqual(body["max_model_len"], 4096)
        self.assertEqual(body["kv_scope"], "test-scope")
        self.assertEqual(body["kv_block_size"], 4)
        self.assertFalse(body["kv_has_state"])
        self.assertEqual(body["kv_fingerprint"], layout.fingerprint)
        self.assertEqual(body["kv_planes"], layout.num_planes)
        self.assertEqual(body["kv_plane_bytes"], 4 * 2 * 3 * 4)
        self.assertEqual(body["kv_lookahead_tokens"], 8)
        self.assertEqual(
            body["kv_capabilities"], {"pool": True, "transfer_engine": True}
        )

    def test_info_reports_state_when_present(self):
        router = FakeRouter()
        router.engine.model_runner.model = FakeModel()
        app, _, layout = self.make_app(router)
        body = TestClient(app).get("/internal/info").json()
        self.assertEqual(layout.num_state_slots, 3)
        self.assertTrue(body["kv_has_state"])

    def test_build_layout_accepts_async_engine_wrapper(self):
        router = FakeRouter()
        wrapper = SimpleNamespace(engine=router.engine)
        layout = build_layout_from_engine(wrapper, "test-scope")
        self.assertEqual(layout.scope, "test-scope")

    def test_build_layout_requires_kv_cache(self):
        engine = SimpleNamespace(model_runner=SimpleNamespace(kv_cache=None))
        with self.assertRaisesRegex(ValueError, "kv_cache"):
            build_layout_from_engine(engine, "test-scope")

    def test_generate_non_stream(self):
        app, router, _ = self.make_app()
        response = TestClient(app).post(
            "/internal/generate",
            json={
                "request_id": "req-1",
                "token_ids": [1, 2, 3],
                "sampling": {"max_tokens": 4, "stop": ["END"]},
                "stream": False,
            },
        )
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["request_id"], "req-1")
        self.assertEqual(body["text"], "AB")
        self.assertEqual(body["delta_text"], "B")
        self.assertEqual(body["token_ids"], [10, 11])
        self.assertTrue(body["finished"])
        self.assertEqual(body["finish_reason"], "stop")
        self.assertEqual(
            body["usage"],
            {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
        )
        self.assertEqual(router.generated[0]["prompt"], [1, 2, 3])
        self.assertEqual(router.generated[0]["stop"], ["END"])
        self.assertIsNone(router.generated[0]["kv_transfer_params"])

    def test_generate_stream(self):
        app, _, _ = self.make_app()
        with TestClient(app).stream(
            "POST",
            "/internal/generate",
            json={
                "request_id": "req-2",
                "token_ids": [1, 2, 3],
                "sampling": {"max_tokens": 4},
                "stream": True,
            },
        ) as response:
            self.assertEqual(response.status_code, 200)
            self.assertTrue(
                response.headers["content-type"].startswith("text/event-stream")
            )
            lines = [
                line for line in response.iter_lines() if line.startswith("data: ")
            ]
        self.assertEqual(lines[-1], "data: [DONE]")
        payloads = [json.loads(line[len("data: ") :]) for line in lines[:-1]]
        self.assertEqual([item["delta_text"] for item in payloads], ["A", "B"])
        self.assertTrue(payloads[-1]["finished"])
        self.assertEqual(payloads[-1]["finish_reason"], "stop")
        self.assertEqual(payloads[0]["usage"]["prompt_tokens"], 3)
        self.assertNotIn("[DONE]", json.dumps(payloads))

    def test_abort_forwards_request_id(self):
        app, router, _ = self.make_app()
        response = TestClient(app).post(
            "/internal/abort", json={"request_id": "req-3"}
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"request_id": "req-3"})
        self.assertEqual(router.aborted, ["req-3"])

    def test_prefix_match_uses_prefill_path(self):
        app, router, _ = self.make_app()
        response = TestClient(app).post(
            "/internal/generate",
            json={
                "request_id": "req-4",
                "token_ids": [1, 2, 3],
                "sampling": {"max_tokens": 4},
                "prefix_match": {
                    "resume_position": 512,
                    "num_blocks": 2,
                    "num_tokens": 512,
                    "block_hashes": ["hash-a", "hash-b"],
                    "state_key": "nano:state:v1:test:hash-b",
                    "reason": "hit",
                },
                "stream": False,
            },
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(router.generated, [])
        self.assertEqual(len(router.engine.prefill_calls), 1)
        call = router.engine.prefill_calls[0]
        self.assertEqual(call["prompt"], [1, 2, 3])
        self.assertEqual(
            call["prefix"],
            {
                "num_blocks": 2,
                "num_tokens": 512,
                "state_key": "nano:state:v1:test:hash-b",
                "block_hashes": ["hash-a", "hash-b"],
            },
        )
        self.assertEqual(router.prefilled[0]["request_id"], "req-4")
        body = response.json()
        self.assertEqual(body["text"], "P")
        self.assertEqual(body["finish_reason"], "length")
        self.assertEqual(body["usage"]["completion_tokens"], 1)

    def test_generate_without_kv_transfer_kwarg(self):
        router = PlainRouter()
        layout = build_layout_from_engine(router.engine, "test-scope")
        app = create_internal_app(
            router,
            model="fake-model",
            role="regular",
            layout=layout,
            kv_config=None,
        )
        response = TestClient(app).post(
            "/internal/generate",
            json={"request_id": "req-5", "token_ids": [1, 2]},
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["text"], "Z")
        self.assertEqual(router.prompts, [[1, 2]])

    def test_invalid_request_returns_422(self):
        app, _, _ = self.make_app()
        client = TestClient(app)
        missing_tokens = client.post(
            "/internal/generate",
            json={"request_id": "bad-1", "sampling": {"max_tokens": 4}},
        )
        self.assertEqual(missing_tokens.status_code, 422)
        empty_tokens = client.post(
            "/internal/generate",
            json={"request_id": "bad-2", "token_ids": []},
        )
        self.assertEqual(empty_tokens.status_code, 422)
        zero_tokens = client.post(
            "/internal/generate",
            json={
                "request_id": "bad-3",
                "token_ids": [1],
                "sampling": {"max_tokens": 0},
            },
        )
        self.assertEqual(zero_tokens.status_code, 422)
        unknown_field = client.post(
            "/internal/generate",
            json={"request_id": "bad-4", "token_ids": [1], "sampling": {"bogus": 1}},
        )
        self.assertEqual(unknown_field.status_code, 422)


if __name__ == "__main__":
    unittest.main()
