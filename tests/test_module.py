import subprocess
import sys
import unittest

class TestModuleInvocation(unittest.TestCase):
    def test_module_help(self) -> None:
        result = subprocess.run(
            [sys.executable, "-m", "atari_charset_trainer", "--help"],
            capture_output=True,
            text=True
        )
        self.assertEqual(result.returncode, 0)
        self.assertIn("Atari ANTIC 4/5 Charset Trainer", result.stdout)

if __name__ == "__main__":
    unittest.main()
