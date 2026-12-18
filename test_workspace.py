"""Check the navigation and all three analyses on the included demo."""
from pathlib import Path
import unittest
from streamlit.testing.v1 import AppTest


class WorkspaceTest(unittest.TestCase):
    def test_demo(self):
        app = AppTest.from_file(str(Path(__file__).with_name("app.py")), default_timeout=60).run()
        pages = ["History & objective", "Policy risk", "Root causes", "Learn an order policy", "Methods"]

        def check():
            self.assertFalse(list(app.exception))
            self.assertFalse(list(app.error))
            self.assertEqual(app.radio(key="section").options, pages)

        check()
        for page, action, result in [
            ("Policy risk", "Compare policies", "risk_result"),
            ("Root causes", "Explain the gap", "cause_result"),
            ("Learn an order policy", "Train and evaluate", "rl_result"),
        ]:
            app.radio(key="section").set_value(page).run()
            check()
            next(b for b in app.button if b.label == action).click().run()
            check()
            self.assertIsNotNone(app.session_state[result][1])
        app.radio(key="section").set_value("Methods").run()
        check()
        self.assertTrue(any("Training batches" in text.value or "REINFORCE" in text.value for text in app.markdown))
        app.radio(key="section").set_value(pages[0]).run()
        check()


if __name__ == "__main__":
    unittest.main()
