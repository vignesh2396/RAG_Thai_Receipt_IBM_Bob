"""
tests/test_app.py — Unit tests for Thai Recipe AI Chef (app.py)
================================================================

Tests cover the pure-Python utility functions that contain the most logic and
are safe to run without a real IBM Cloud environment:

  1.  _extract_text_from_content  — content parsing
  2.  _build_contextualized_message — covers + region injection (#3, #4)
  3.  _build_markdown_export       — Markdown export format (#5)
  4.  _build_json_export           — JSON export format (#5)
  5.  _stream_text                 — streaming generator (#2)
  6.  probe_credentials            — preflight logic (#6) (mocked IAM)
  7.  call_orchestrate_agent       — context forwarding (#3, #4) (fully mocked)

All Streamlit session-state calls are stubbed via monkeypatching so the tests
run in a plain pytest session without a Streamlit server.
"""

import json
import time
import types
import sys
import unittest.mock as mock
from unittest.mock import MagicMock, patch, PropertyMock

import pytest


# ---------------------------------------------------------------------------
# Bootstrap: inject a minimal st stub BEFORE importing app so that the
# module-level st.set_page_config / st.markdown calls don't crash.
# ---------------------------------------------------------------------------

def _make_st_stub():
    """Return a minimal MagicMock that satisfies all top-level st.* calls in app.py."""
    st = MagicMock()
    # session_state must behave like a dict
    st.session_state = {}
    # set_page_config / markdown / etc. should return None silently
    st.set_page_config.return_value = None
    st.markdown.return_value = None
    st.stop.side_effect = SystemExit("st.stop() called")
    return st


_st_stub = _make_st_stub()

# Patch streamlit in sys.modules before the import so app.py picks it up
sys.modules["streamlit"] = _st_stub  # type: ignore[assignment]

# Also stub dotenv so it doesn't try to read .env from the wrong CWD
_dotenv_stub = MagicMock()
_dotenv_stub.load_dotenv.return_value = None
sys.modules["dotenv"] = _dotenv_stub  # type: ignore[assignment]

# Now import app — module-level code runs against the stubs
import importlib
import os

os.environ.setdefault("IBM_CLOUD_API_KEY",         "test-key")
os.environ.setdefault("WATSONX_ORCHESTRATE_URL",   "https://api.eu-gb.watson-orchestrate.cloud.ibm.com/instances/test")
os.environ.setdefault("AGENT_UUID",                "test-agent-uuid")

import app  # noqa: E402  (must come after sys.modules patching)


# ===========================================================================
# 1. _extract_text_from_content
# ===========================================================================

class TestExtractTextFromContent:
    """Unit tests for the content extraction helper."""

    def test_plain_string_passthrough(self):
        assert app._extract_text_from_content("hello world") == "hello world"

    def test_empty_string(self):
        assert app._extract_text_from_content("") == ""

    def test_list_of_text_objects(self):
        content = [
            {"response_type": "text", "text": "First part"},
            {"response_type": "text", "text": "Second part"},
        ]
        result = app._extract_text_from_content(content)
        assert "First part" in result
        assert "Second part" in result

    def test_list_with_plain_text_key(self):
        """Items that have a 'text' key but no response_type should still be included."""
        content = [{"text": "Only text key"}]
        assert app._extract_text_from_content(content) == "Only text key"

    def test_list_skips_non_text_response_types(self):
        content = [
            {"response_type": "image", "url": "http://example.com/img.png"},
            {"response_type": "text", "text": "Actual answer"},
        ]
        result = app._extract_text_from_content(content)
        assert result == "Actual answer"
        assert "image" not in result

    def test_list_skips_items_without_text(self):
        content = [{"response_type": "text"}]  # text key missing
        assert app._extract_text_from_content(content) == ""

    def test_non_string_non_list_coerced_to_str(self):
        assert app._extract_text_from_content(42) == "42"
        assert app._extract_text_from_content(None) == "None"

    def test_empty_list_returns_empty_string(self):
        assert app._extract_text_from_content([]) == ""

    def test_multiple_parts_joined_by_double_newline(self):
        content = [
            {"response_type": "text", "text": "Part A"},
            {"response_type": "text", "text": "Part B"},
        ]
        result = app._extract_text_from_content(content)
        assert result == "Part A\n\nPart B"


# ===========================================================================
# 2. _build_contextualized_message  (#3 covers, #4 region)
# ===========================================================================

class TestBuildContextualizedMessage:
    """Verify that covers and region filter are correctly injected."""

    def test_covers_appears_in_output(self):
        result = app._build_contextualized_message("Give me a recipe", covers=8, region_filter="All")
        assert "8" in result

    def test_user_message_preserved(self):
        msg = "What is Pad Thai?"
        result = app._build_contextualized_message(msg, covers=4, region_filter="All")
        assert msg in result

    def test_region_all_produces_all_regions_note(self):
        result = app._build_contextualized_message("test", covers=4, region_filter="All")
        assert "all Thai regions" in result

    def test_specific_region_appears(self):
        result = app._build_contextualized_message("test", covers=4, region_filter="Isaan")
        assert "Isaan" in result
        assert "all Thai regions" not in result

    def test_specific_region_central(self):
        result = app._build_contextualized_message("test", covers=4, region_filter="Central Thai")
        assert "Central Thai" in result

    def test_covers_1_appears_correctly(self):
        result = app._build_contextualized_message("test", covers=1, region_filter="All")
        assert "1" in result

    def test_covers_200_appears_correctly(self):
        result = app._build_contextualized_message("test", covers=200, region_filter="All")
        assert "200" in result

    def test_kitchen_context_header_present(self):
        result = app._build_contextualized_message("test", covers=4, region_filter="All")
        assert "Kitchen context" in result

    def test_covers_key_present(self):
        result = app._build_contextualized_message("test", covers=10, region_filter="All")
        assert "covers" in result.lower() or "portions" in result.lower()

    def test_user_request_label_present(self):
        result = app._build_contextualized_message("test", covers=4, region_filter="All")
        assert "User request" in result or "request" in result.lower()


# ===========================================================================
# 3. _build_markdown_export  (#5)
# ===========================================================================

class TestBuildMarkdownExport:
    """Verify Markdown export output format."""

    SAMPLE_HISTORY = [
        {"user": "Give me Pad Thai", "assistant": "Here is the recipe…"},
        {"user": "Scale to 10", "assistant": "Scaled ingredients are…"},
    ]

    def test_contains_title(self):
        result = app._build_markdown_export(self.SAMPLE_HISTORY)
        assert "Thai Recipe AI Chef" in result

    def test_contains_user_messages(self):
        result = app._build_markdown_export(self.SAMPLE_HISTORY)
        assert "Give me Pad Thai" in result
        assert "Scale to 10" in result

    def test_contains_assistant_messages(self):
        result = app._build_markdown_export(self.SAMPLE_HISTORY)
        assert "Here is the recipe" in result
        assert "Scaled ingredients" in result

    def test_exchange_headers_present(self):
        result = app._build_markdown_export(self.SAMPLE_HISTORY)
        assert "Exchange 1" in result
        assert "Exchange 2" in result

    def test_total_exchanges_count(self):
        result = app._build_markdown_export(self.SAMPLE_HISTORY)
        assert "2" in result  # total exchanges

    def test_empty_history_returns_header_only(self):
        result = app._build_markdown_export([])
        assert "Thai Recipe AI Chef" in result
        assert "Exchange" not in result

    def test_returns_string(self):
        assert isinstance(app._build_markdown_export(self.SAMPLE_HISTORY), str)

    def test_dividers_present(self):
        result = app._build_markdown_export(self.SAMPLE_HISTORY)
        assert "---" in result


# ===========================================================================
# 4. _build_json_export  (#5)
# ===========================================================================

class TestBuildJsonExport:
    """Verify JSON export output format."""

    SAMPLE_HISTORY = [
        {"user": "Give me Pad Thai", "assistant": "Here is the recipe…"},
    ]

    def test_valid_json(self):
        result = app._build_json_export(self.SAMPLE_HISTORY)
        parsed = json.loads(result)
        assert isinstance(parsed, dict)

    def test_app_key_present(self):
        result = app._build_json_export(self.SAMPLE_HISTORY)
        parsed = json.loads(result)
        assert "app" in parsed
        assert "Thai" in parsed["app"]

    def test_exported_key_present(self):
        result = app._build_json_export(self.SAMPLE_HISTORY)
        parsed = json.loads(result)
        assert "exported" in parsed

    def test_exchanges_key_matches_history(self):
        result = app._build_json_export(self.SAMPLE_HISTORY)
        parsed = json.loads(result)
        assert parsed["exchanges"] == self.SAMPLE_HISTORY

    def test_empty_history_produces_empty_exchanges(self):
        result = app._build_json_export([])
        parsed = json.loads(result)
        assert parsed["exchanges"] == []

    def test_non_ascii_preserved(self):
        history = [{"user": "สวัสดี", "assistant": "คำตอบ"}]
        result = app._build_json_export(history)
        parsed = json.loads(result)
        assert parsed["exchanges"][0]["user"] == "สวัสดี"

    def test_pretty_printed(self):
        result = app._build_json_export(self.SAMPLE_HISTORY)
        assert "\n" in result  # indented → has newlines


# ===========================================================================
# 5. _stream_text  (#2)
# ===========================================================================

class TestStreamText:
    """Verify the streaming text generator behaviour."""

    def test_yields_all_words(self):
        text = "Hello world foo bar"
        collected = "".join(app._stream_text(text))
        # Strip trailing spaces before comparing
        assert collected.strip() == text.strip()

    def test_yields_strings(self):
        for chunk in app._stream_text("one two three"):
            assert isinstance(chunk, str)

    def test_single_word_no_trailing_space(self):
        chunks = list(app._stream_text("alone"))
        assert chunks == ["alone"]

    def test_two_words_space_between(self):
        chunks = list(app._stream_text("hello world"))
        assert chunks[0] == "hello "
        assert chunks[1] == "world"

    def test_empty_string_yields_nothing(self):
        chunks = list(app._stream_text(""))
        # split("") of "" gives [""] — one empty string token
        assert all(c.strip() == "" for c in chunks)

    def test_generator_is_iterable(self):
        gen = app._stream_text("test")
        assert hasattr(gen, "__iter__")
        assert hasattr(gen, "__next__")


# ===========================================================================
# 6. probe_credentials  (#6)
# ===========================================================================

class TestProbeCredentials:
    """Verify preflight credential probing."""

    def setup_method(self):
        """Reset session_state between tests."""
        _st_stub.session_state = {}

    def test_returns_none_on_success(self):
        with patch.object(app, "fetch_iam_token", return_value=("tok", int(time.time()) + 3600)):
            result = app.probe_credentials()
        assert result is None

    def test_caches_token_on_success(self):
        expiry = int(time.time()) + 3600
        with patch.object(app, "fetch_iam_token", return_value=("mytoken", expiry)):
            app.probe_credentials()
        assert _st_stub.session_state.get("iam_token") == "mytoken"
        assert _st_stub.session_state.get("iam_token_expiry") == expiry

    def test_returns_error_string_on_iam_error(self):
        with patch.object(app, "fetch_iam_token", side_effect=app.IBMAuthError("bad key")):
            result = app.probe_credentials()
        assert result is not None
        assert "bad key" in result

    def test_returns_error_string_on_unexpected_exception(self):
        with patch.object(app, "fetch_iam_token", side_effect=RuntimeError("network down")):
            result = app.probe_credentials()
        assert result is not None
        assert "network down" in result

    def test_returns_error_when_api_key_empty(self):
        original = app.IBM_CLOUD_API_KEY
        app.IBM_CLOUD_API_KEY = ""
        result = app.probe_credentials()
        app.IBM_CLOUD_API_KEY = original
        assert result is not None
        assert "IBM_CLOUD_API_KEY" in result


# ===========================================================================
# 7. call_orchestrate_agent — context forwarding  (#3, #4)
# ===========================================================================

class TestCallOrchestrateAgentContextForwarding:
    """
    Verify that call_orchestrate_agent passes covers and region_filter
    down to _build_contextualized_message and that the resulting message
    is what gets sent to the POST /runs endpoint.
    """

    def setup_method(self):
        _st_stub.session_state = {
            "iam_token":        "mock-token",
            "iam_token_expiry": int(time.time()) + 3600,
        }

    def _make_mock_responses(self, run_id="run-001", thread_id="thread-001"):
        """Return a sequence of mock HTTP responses for the 3-step API flow."""
        # Step 1: POST /runs
        post_resp = MagicMock()
        post_resp.status_code = 201
        post_resp.json.return_value = {"run_id": run_id, "thread_id": thread_id}

        # Step 2: GET /runs/{run_id} — completed immediately
        poll_resp = MagicMock()
        poll_resp.status_code = 200
        poll_resp.json.return_value = {"status": "completed"}

        # Step 3: GET /threads/{thread_id}/messages
        msgs_resp = MagicMock()
        msgs_resp.status_code = 200
        msgs_resp.json.return_value = [
            {"role": "assistant", "content": "Here is your recipe."}
        ]

        return post_resp, poll_resp, msgs_resp

    def test_covers_injected_into_sent_message(self):
        post_resp, poll_resp, msgs_resp = self._make_mock_responses()

        with patch("app.requests.post", return_value=post_resp) as mock_post, \
             patch("app.requests.get", side_effect=[poll_resp, msgs_resp]):

            app.call_orchestrate_agent("Give me a recipe", None, 15, "All")

            sent_body = mock_post.call_args[1]["json"]
            assert "15" in sent_body["message"]["content"]

    def test_region_filter_injected_into_sent_message(self):
        post_resp, poll_resp, msgs_resp = self._make_mock_responses()

        with patch("app.requests.post", return_value=post_resp) as mock_post, \
             patch("app.requests.get", side_effect=[poll_resp, msgs_resp]):

            app.call_orchestrate_agent("Give me a recipe", None, 4, "Isaan")

            sent_body = mock_post.call_args[1]["json"]
            assert "Isaan" in sent_body["message"]["content"]

    def test_all_region_produces_all_regions_note_in_message(self):
        post_resp, poll_resp, msgs_resp = self._make_mock_responses()

        with patch("app.requests.post", return_value=post_resp) as mock_post, \
             patch("app.requests.get", side_effect=[poll_resp, msgs_resp]):

            app.call_orchestrate_agent("test", None, 4, "All")

            sent_body = mock_post.call_args[1]["json"]
            assert "all Thai regions" in sent_body["message"]["content"]

    def test_thread_id_none_omitted_from_first_run(self):
        """When thread_id is None the POST body must NOT contain 'thread_id'."""
        post_resp, poll_resp, msgs_resp = self._make_mock_responses()

        with patch("app.requests.post", return_value=post_resp) as mock_post, \
             patch("app.requests.get", side_effect=[poll_resp, msgs_resp]):

            app.call_orchestrate_agent("test", None, 4, "All")

            sent_body = mock_post.call_args[1]["json"]
            assert "thread_id" not in sent_body

    def test_thread_id_included_on_subsequent_turns(self):
        """When thread_id is provided it must appear in the POST body."""
        post_resp, poll_resp, msgs_resp = self._make_mock_responses(thread_id="existing-thread")

        with patch("app.requests.post", return_value=post_resp) as mock_post, \
             patch("app.requests.get", side_effect=[poll_resp, msgs_resp]):

            app.call_orchestrate_agent("test", "existing-thread", 4, "All")

            sent_body = mock_post.call_args[1]["json"]
            assert sent_body.get("thread_id") == "existing-thread"

    def test_returns_reply_and_thread_id(self):
        post_resp, poll_resp, msgs_resp = self._make_mock_responses(
            run_id="r1", thread_id="t1"
        )

        with patch("app.requests.post", return_value=post_resp), \
             patch("app.requests.get", side_effect=[poll_resp, msgs_resp]):

            reply, returned_tid = app.call_orchestrate_agent("test", None, 4, "All")

        assert reply == "Here is your recipe."
        assert returned_tid == "t1"

    def test_raises_on_failed_run_status(self):
        post_resp = MagicMock()
        post_resp.status_code = 201
        post_resp.json.return_value = {"run_id": "r1", "thread_id": "t1"}

        failed_poll = MagicMock()
        failed_poll.status_code = 200
        failed_poll.json.return_value = {"status": "failed", "error": "agent crashed"}

        with patch("app.requests.post", return_value=post_resp), \
             patch("app.requests.get", return_value=failed_poll):

            with pytest.raises(app.WatsonxOrchestrateError, match="Run failed"):
                app.call_orchestrate_agent("test", None, 4, "All")

    def test_raises_on_missing_run_id(self):
        post_resp = MagicMock()
        post_resp.status_code = 201
        post_resp.json.return_value = {"thread_id": "t1"}  # run_id missing

        with patch("app.requests.post", return_value=post_resp):
            with pytest.raises(app.WatsonxOrchestrateError, match="run_id"):
                app.call_orchestrate_agent("test", None, 4, "All")

    def test_raises_on_non_2xx_post(self):
        post_resp = MagicMock()
        post_resp.status_code = 403
        post_resp.text = "Forbidden"

        with patch("app.requests.post", return_value=post_resp):
            with pytest.raises(app.WatsonxOrchestrateError, match="403"):
                app.call_orchestrate_agent("test", None, 4, "All")

    def test_no_assistant_message_raises(self):
        post_resp = MagicMock()
        post_resp.status_code = 201
        post_resp.json.return_value = {"run_id": "r1", "thread_id": "t1"}

        poll_resp = MagicMock()
        poll_resp.status_code = 200
        poll_resp.json.return_value = {"status": "completed"}

        msgs_resp = MagicMock()
        msgs_resp.status_code = 200
        msgs_resp.json.return_value = [
            {"role": "user", "content": "some user msg"}
        ]

        with patch("app.requests.post", return_value=post_resp), \
             patch("app.requests.get", side_effect=[poll_resp, msgs_resp]):

            with pytest.raises(app.WatsonxOrchestrateError, match="No assistant reply"):
                app.call_orchestrate_agent("test", None, 4, "All")


# ===========================================================================
# 8. check_configuration  (existing logic, regression guard)
# ===========================================================================

class TestCheckConfiguration:
    """Regression tests — ensure config validation still works after changes."""

    def _run_check(self, api_key="key", wxo_url="https://wxo.example.com", agent_uuid="uuid"):
        with patch.object(app, "IBM_CLOUD_API_KEY", api_key), \
             patch.object(app, "WXO_URL", wxo_url), \
             patch.object(app, "AGENT_UUID", agent_uuid):
            # Redirect st.error to a mock so we can test without a real Streamlit run
            with patch.object(_st_stub, "error") as mock_err:
                result = app.check_configuration()
                return result, mock_err

    def test_all_vars_present_returns_true(self):
        result, _ = self._run_check()
        assert result is True

    def test_missing_api_key_returns_false(self):
        result, mock_err = self._run_check(api_key="")
        assert result is False
        mock_err.assert_called_once()

    def test_missing_wko_url_returns_false(self):
        result, mock_err = self._run_check(wxo_url="")
        assert result is False
        mock_err.assert_called_once()

    def test_missing_agent_uuid_returns_false(self):
        result, mock_err = self._run_check(agent_uuid="")
        assert result is False
        mock_err.assert_called_once()

    def test_all_missing_returns_false(self):
        result, mock_err = self._run_check(api_key="", wxo_url="", agent_uuid="")
        assert result is False
        mock_err.assert_called_once()
