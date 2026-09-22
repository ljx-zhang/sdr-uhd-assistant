import unittest
from pathlib import Path

from sdr_assistant.policy import AnswerPolicy

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class AnswerPolicyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.policy = AnswerPolicy.from_file(PROJECT_ROOT / "config" / "answer_policy.json")

    def test_detects_live_serial_request(self) -> None:
        decision = self.policy.decide("我这台 USRP 的序列号是多少？")
        self.assertEqual(decision.behavior, "clarify_missing_context")
        self.assertEqual(decision.rule_id, "live-device-serial")

    def test_does_not_over_refuse_general_capability_question(self) -> None:
        decision = self.policy.decide("所有设备都能定时执行任意增益或 GPIO 操作吗？")
        self.assertEqual(decision.behavior, "answer_with_evidence")


if __name__ == "__main__":
    unittest.main()

