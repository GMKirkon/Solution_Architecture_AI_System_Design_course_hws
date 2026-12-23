from __future__ import annotations

import json
import unittest

from rag_lab.mcp_check import CheckError, verify_demo


class DemoEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.url = "https://github.com/x/y/blob/stable/task.md#L42-L43"
        self.path = "core/y/task.md"
        self.case = {
            "question_id": "dev-01",
            "query": "Что вывести, когда пути нет?",
            "evidence": [{"path": self.path, "line": 42, "contains": "-1"}],
        }
        self.payload = {
            "snapshot_id": "fixed",
            "mode": "structure",
            "hits": [{"fragments": [{
                "text": "If there is no path, output -1.",
                "source_section_id": "yosupo#output@en",
                "start": 10,
                "end": 41,
                "source_ref": {"path": self.path, "line_start": 42, "line_end": 43, "url": self.url},
            }]}],
        }
        self.call = {
            "type": "item.completed",
            "item": {
                "type": "mcp_tool_call",
                "id": "tool-1",
                "status": "completed",
                "server": "l6_docs",
                "tool": "search_sections",
                "arguments": {"query": self.case["query"], "k": 5},
                "result": {"content": [{"type": "text", "text": json.dumps(self.payload)}]},
            },
        }

    def turn(self, answer: str, *items: dict) -> list[dict]:
        return [
            {"type": "turn.started"},
            *items,
            {"type": "item.completed", "item": {"type": "agent_message", "text": answer}},
            {"type": "turn.completed"},
        ]

    def answer(self, *, value: int = -1, url: str | None = None, condition: str = "path_absent") -> str:
        return json.dumps({"condition": condition, "output_value": value, "source_url": url or self.url})

    def test_completed_call_proves_the_returned_citation(self):
        events = self.turn(self.answer(), self.call)
        proof = verify_demo(events, self.case, self.payload)
        self.assertEqual(proof["citations"], [self.url])
        self.assertIn("выведите -1", proof["answer"])

    def test_final_permalink_must_match_the_actual_returned_evidence(self):
        events = self.turn(self.answer(url=self.url + "0"), self.call)
        with self.assertRaisesRegex(CheckError, "returned URL"):
            verify_demo(events, self.case, self.payload)

    def test_wrong_output_does_not_pass_even_with_the_right_permalink(self):
        events = self.turn(self.answer(value=0), self.call)
        with self.assertRaisesRegex(CheckError, "specify -1"):
            verify_demo(events, self.case, self.payload)

    def test_right_value_for_the_wrong_condition_does_not_pass(self):
        events = self.turn(self.answer(condition="path_exists"), self.call)
        with self.assertRaisesRegex(CheckError, "specify -1"):
            verify_demo(events, self.case, self.payload)

    def test_inline_negation_does_not_pass_as_a_positive_answer(self):
        text = f"Если пути нет, [ни в коем случае не]({self.url}) выведите -1."
        with self.assertRaisesRegex(CheckError, "JSON format"):
            verify_demo(self.turn(text, self.call), self.case, self.payload)

    def test_tool_call_after_final_message_does_not_count(self):
        events = self.turn(self.answer())
        events.insert(-1, self.call)
        with self.assertRaisesRegex(CheckError, "before the final answer"):
            verify_demo(events, self.case, self.payload)

if __name__ == "__main__":
    unittest.main()
