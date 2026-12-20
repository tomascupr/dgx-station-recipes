"""Offline tests. Run python3 -IB verify/test_cached_tools.py from the recipe root."""
import io
import json
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cached_tools as bench


def connection(data, status=200):
    response = io.BytesIO(data)
    response.status = status
    conn = Mock()
    conn.getresponse.return_value = response
    return conn


def counters(accepted=(), **values):
    text = "".join(f'vllm:{key}{{engine="0"}} {value}\n' for key, value in values.items())
    text += "".join(f'vllm:spec_decode_num_accepted_tokens_per_pos_total{{engine="0",position="{i}"}} {n}\n'
                    for i, n in enumerate(accepted))
    return connection(text.encode())


class CachedToolsTest(unittest.TestCase):
    def test_histories_and_serialization(self):
        source = (bench.DATA / "coding_source.py").read_text()
        coding = (bench.DATA / "fixed_prompt.txt").read_text()
        self.assertEqual(len(bench.TOOLS), 25)
        for case, (reads, _) in bench.CASES.items():
            history = bench.history(case)
            self.assertEqual(len(history), 2 + 2 * reads)
            for i, (assistant, result) in enumerate(zip(history[2::2], history[3::2]), 1):
                call, = assistant["tool_calls"]
                self.assertEqual(call["id"], result["tool_call_id"])
                self.assertEqual(assistant["reasoning"], f"Check module {i}.")
                path = json.loads(call["function"]["arguments"])["path"]
                start = i * 4193 % len(source)
                expected = (source * 2)[start:start + 4200]
                if case == "comparison":
                    expected = "".join(f"def check_{j}(value, limit):\n    return value < limit\n" for j in range(75))
                self.assertEqual(result["content"], f"# {path}\n{expected}")
            for trial in (0, 1, 24):
                encoded, seed = bench.payload("model", case, history, "salt", trial)
                body = dict(model="model", stream=True, stream_options={"include_usage": True}, messages=history.copy())
                if case.endswith("code"):
                    prompt = "Stop reading files. Write the code directly without tool calls.\n" + coding
                    body.update(tools=bench.TOOLS, tool_choice="auto", cache_salt="salt", reasoning_effort="high",
                                seed=130200 + trial if trial else 0, max_tokens=2048 if trial else 64)
                else:
                    prompt = ("Checkpoint %04d. Stop reading files. Confirm receipt of the source. "
                              "Reply with only READY and no other text. Do not call tools." % trial)
                    body.update(max_tokens=512, tools=bench.TOOLS, tool_choice="auto", reasoning_effort="high",
                                cache_salt="salt")
                body["messages"].append(dict(role="user", content=prompt))
                self.assertEqual(seed, body.get("seed"))
                self.assertTrue(encoded == json.dumps(body).encode(), f"{case} trial {trial} payload changed")

    def sample(self, case="warm", trial=1, content="READY", finish="stop", out=4, **overrides):
        prompt = bench.CASES[case][1]
        stats = dict(num_requests_running=0, num_requests_waiting=0, request_success_total=1,
                     prompt_tokens_total=prompt, generation_tokens_total=out, prefix_cache_hits_total=prompt - 96,
                     spec_decode_num_drafts_total=1, spec_decode_num_accepted_tokens_total=3,
                     spec_decode_num_draft_tokens_total=5, time_to_first_token_seconds_sum=0.15)
        stats.update(overrides)
        packets = [{"choices": [{"delta": {"role": "assistant"}}]},
                   {"choices": [{"delta": {"reasoning": "not for output"}}]},
                   {"choices": [{"delta": {"content": content}, "finish_reason": finish}]},
                   {"usage": {"prompt_tokens": prompt, "completion_tokens": out}, "choices": []}]
        stream = connection(b"".join(b"data: " + json.dumps(p).encode() + b"\n\n" for p in packets)
                            + b"data: [DONE]\n\n")
        sockets = [counters([0] * 5, **dict.fromkeys(stats, 0)), stream, counters([1, 1, 1, 0, 0], **stats)]
        with patch.object(bench.http.client, "HTTPConnection", side_effect=sockets) as connect, \
                patch.object(bench.time, "monotonic", side_effect=[0, 1, 1.25, 3.25]):
            row = bench.measure(9876, {}, b"payload", case, trial)
        self.assertTrue(all(c.args == ("127.0.0.1", 9876) for c in connect.call_args_list))
        stream.request.assert_called_once_with("POST", "/v1/chat/completions", b"payload", {})
        self.assertTrue(all(conn.close.called for conn in sockets))
        self.assertNotIn("not for output", json.dumps(row))
        return row

    def test_metrics_and_selection(self):
        row = self.sample()
        self.assertTrue(row["eligible"] and row["correct"])
        self.assertEqual((row["ttft_ms"], row["server_ttft_ms"], row["tokens_per_step"]), (250, 150, 4))
        self.assertEqual((row["draft_tokens"], row["accepted_by_position"]), (5, [1, 1, 1, 0, 0]))
        self.assertFalse(self.sample(trial=0)["eligible"])
        self.assertFalse(self.sample(prefix_cache_hits_total=0)["eligible"])
        wrong = self.sample(content="private reply")
        self.assertFalse(wrong["eligible"] or wrong["correct"])
        self.assertNotIn("private reply", json.dumps(wrong))
        for counters_delta in ({"num_requests_waiting": 1}, {"request_success_total": 2},
                               {"generation_tokens_total": 7}, {"prompt_tokens_total": 123}):
            dirty = self.sample(**counters_delta)
            self.assertFalse(dirty["eligible"] or dirty["clean"])
            self.assertNotIn("server_ttft_ms", dirty)
        for case in ("code", "large-code"):
            code = self.sample(case, finish="length", out=2048)
            self.assertTrue(code["eligible"])
            self.assertEqual(code["decode_tps"], 1023.5)
            self.assertFalse(self.sample(case, finish="length", out=2047)["eligible"])
            self.assertFalse(self.sample(case, finish="stop", out=2048)["eligible"])

    def test_idle_limit_and_http_error(self):
        with self.assertRaisesRegex(bench.BenchmarkError, "Incomplete"):
            self.sample(finish=None)
        with patch.object(bench, "metrics", return_value={"num_requests_running": 1}), \
                patch.object(bench.time, "monotonic", side_effect=[0, 61]):
            with self.assertRaisesRegex(bench.BenchmarkError, "busy"):
                bench.wait_idle(9876)
        with patch.object(bench, "wait_idle", return_value={}), \
                patch.object(bench.http.client, "HTTPConnection", return_value=connection(b"private reply", 401)):
            with self.assertRaisesRegex(bench.BenchmarkError, "^completion HTTP 401$"):
                bench.measure(9876, {}, b"body", "warm", 1)

    def test_cli_retries_same_seed_without_printing_credentials(self):
        out, err = io.StringIO(), io.StringIO()
        replies = [dict(clean=True, eligible=False), dict(clean=False, eligible=False), dict(clean=True, eligible=True)]
        with patch.dict(bench.os.environ, {"DS41_HOME": "folder", "DS41_PORT": "9876", "DS41_SERVED": "example"},
                        clear=True), patch.object(Path, "read_text", autospec=True, return_value="example value") as read, \
                patch.object(bench, "history", return_value=[]), patch.object(bench, "measure", side_effect=replies) as run, \
                redirect_stdout(out), redirect_stderr(err):
            bench.main(["--cases", "code", "--rounds", "1"])
        self.assertEqual(read.call_args_list[0].args[0], Path("folder/api-key"))
        self.assertEqual([json.loads(line)["seed"] for line in out.getvalue().splitlines()], [0, 130201, 130201])
        self.assertEqual(run.call_args_list[1].args[2], run.call_args_list[2].args[2])
        self.assertEqual(run.call_args.args[0], 9876)
        self.assertEqual(json.loads(run.call_args.args[2])["model"], "example")
        self.assertNotIn("example value", out.getvalue() + err.getvalue())

    def test_abort_after_two_overlaps(self):
        out, err = io.StringIO(), io.StringIO()
        with patch.dict(bench.os.environ, {"DS41_API_KEY_FILE": "keyfile"}, clear=True), \
                patch.object(Path, "read_text", autospec=True, return_value="example value") as read, \
                patch.object(bench, "history", return_value=[]), \
                patch.object(bench, "measure", return_value=dict(clean=False, eligible=False)) as run, \
                redirect_stdout(out), redirect_stderr(err), self.assertRaises(SystemExit) as exit_code:
            bench.main([])
        read.assert_called_once_with(Path("keyfile"))
        self.assertEqual((exit_code.exception.code, run.call_count), (1, 2))
        self.assertIn("overlapping", err.getvalue())
        self.assertNotIn("example value", out.getvalue() + err.getvalue())


if __name__ == "__main__":
    unittest.main()
