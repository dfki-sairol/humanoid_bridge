"""Validate the Python client's X2 error filtering without starting a ROS node."""
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aimdk_msgs.msg import JointState, JointStateArray
from robot_bridge_py.robot_client import RobotClient


class JointWarningTest(unittest.TestCase):
    def setUp(self):
        self.client = object.__new__(RobotClient)
        self.client.node = Mock()
        self.message = JointStateArray(joints=[JointState(name="test_joint")])

    def valid(self):
        return self.client._check_joint_state_message_x2(self.message, 1, 1, "leg")

    def test_only_vendor_approved_codes_are_accepted(self):
        for code in (0, 0xF100, 0xF101, 0x7310):
            with self.subTest(code=hex(code)):
                self.message.joints[0].error_code = code
                self.assertTrue(self.valid())
        for code in (1, 0x7001, 0xF0FF, 0xF102, 0x730F, 0x7311, 0xFFFF):
            with self.subTest(code=hex(code)):
                self.message.joints[0].error_code = code
                self.assertFalse(self.valid())

    def test_warnings_do_not_mask_invalid_values_or_group_faults(self):
        for code in (0xF100, 0xF101, 0x7310):
            self.message.joints[0].error_code = code
            for field in ("position", "velocity", "effort"):
                for value in (float("nan"), float("inf"), 1e39):
                    with self.subTest(code=hex(code), field=field, value=value):
                        setattr(self.message.joints[0], field, value)
                        self.assertFalse(self.valid())
                setattr(self.message.joints[0], field, 0.0)
            for state in (1, 2, 3, 4):
                self.message.state.value = state
                self.assertFalse(self.valid())
            self.message.state.value = 0

    def test_warning_does_not_mask_another_joint_error(self):
        self.message.joints = [JointState(error_code=0xF100), JointState(error_code=0x7001)]
        self.assertFalse(self.client._check_joint_state_message_x2(self.message, 2, 2, "head"))


if __name__ == "__main__":
    unittest.main()
