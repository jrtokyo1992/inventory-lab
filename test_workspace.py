"""Check the navigation and all three analyses on the included demo."""
from pathlib import Path
import unittest
from streamlit.testing.v1 import AppTest


class WorkspaceTest(unittest.TestCase):
    def test_demo(self):
        app = AppTest.from_file(str(Path(__file__).with_name("app.py")), default_timeout=60).run()
        pages = ["History & objective", "Policy risk", "Root causes", "Learn an order policy", "How to use", "Methods"]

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



class GuideTest(unittest.TestCase):
    def setUp(self):
        self.app = AppTest.from_file(str(Path(__file__).with_name('app.py')), default_timeout=60).run()
        self.click('How to use this app')
        self.assertEqual(self.app.title[0].value, 'How to use')

    def click(self, label):
        next(b for b in self.app.button if b.label == label).click().run()
        self.assertFalse(list(self.app.exception) or list(self.app.error))

    def test_task_links_and_inline_help(self):
        app = self.app
        for page, action in [('History & objective', 'Apply history and settings'),
                             ('Policy risk', 'Compare policies'),
                             ('Root causes', 'Explain the gap'),
                             ('Learn an order policy', 'Train and evaluate'),
                             ('Methods', None)]:
            self.click('Open ' + page)
            self.assertEqual(app.radio(key='section').value, page)
            if action:
                self.assertIn(action, [b.label for b in app.button])
                steps = next(e for e in app.expander if e.label == 'Step-by-step instructions')
                self.assertTrue(any(action in text.value for text in steps.markdown))
            app.radio(key='section').set_value('How to use').run()
        self.assertEqual(app.session_state['project']['version'], 0)

    def test_walkthrough_and_return(self):
        app = self.app
        self.click('Try the example in Policy risk')
        self.click('Compare policies')
        app.selectbox(key='risk_metric').set_value('Stockout frequency').run()
        app.radio(key='risk_chart').set_value('By window').run()
        app.selectbox(key='risk_window').set_value(5).run()
        trajectory = app.dataframe[-1].value
        self.assertEqual(len(trajectory), 28)
        self.assertEqual((trajectory.lost > 1e-9).sum(), 10)
        app.radio(key='section').set_value('How to use').run()
        self.click('Open Policy risk')
        self.assertEqual(app.selectbox(key='risk_window').value, 5)
        self.assertTrue(trajectory.equals(app.dataframe[-1].value))
        app.radio(key='risk_chart').set_value('Histogram').run()
        self.assertFalse(list(app.exception) or list(app.error))


class PolicyRiskTest(unittest.TestCase):
    def test_shared_bins_and_edges(self):
        import pandas as pd
        from workspace import risk_bins
        scores = pd.DataFrame(dict(policy=['A']*4+['B']*4, run=[1,2,3,4]*2,
                                   stockout_rate=[0,.25,.5,1,.5,.5,.5,.5]))
        table = risk_bins(scores, 'stockout_rate', 2)
        self.assertEqual(table['count'].tolist(), [2,2,0,4])
        self.assertEqual(table.windows.tolist(), ['1, 2','3, 4','','1, 2, 3, 4'])
        self.assertEqual(table.groupby('policy').share.sum().tolist(), [1.,1.])
        same = risk_bins(scores.assign(stockout_rate=0.), 'stockout_rate', 10)
        self.assertEqual(same['count'].tolist(), [4,4])
        self.assertEqual(same.interval.tolist(), ['0%', '0%'])

    def test_six_policies(self):
        from workspace import risk_bins, RISK_METRICS
        app = AppTest.from_file(str(Path(__file__).with_name("app.py")), default_timeout=90).run()
        app.radio(key='section').set_value('Policy risk').run()
        app.number_input(key='count').set_value(6).run()
        self.assertEqual(len([box for box in app.selectbox if box.label=='Forecast model']),6)
        app.number_input(key='p5_lags').set_value(12).run()
        app.number_input(key='count').set_value(1).run()
        app.number_input(key='count').set_value(6).run()
        self.assertEqual(app.number_input(key='p5_lags').value,12)
        next(b for b in app.button if b.label=='Compare policies').click().run()
        self.assertFalse(list(app.exception) or list(app.error))
        scores, paths = app.session_state['risk_result'][1]
        self.assertEqual((len(scores),len(paths)),(36,36*28))
        self.assertEqual(scores.groupby('run').start.nunique().max(),1)
        for field in RISK_METRICS.values():
            table = risk_bins(scores, field, 5)
            self.assertEqual(table.groupby('policy')['count'].sum().tolist(),[6]*6)
        app.selectbox(key='risk_metric').set_value('Stockout frequency').run()
        app.slider(key='risk_bins').set_value(7).run()
        app.radio(key='risk_chart').set_value('By window').run()
        app.selectbox(key='risk_window').set_value(4).run()
        app.selectbox(key='risk_policy').set_value(scores.policy.iloc[5]).run()
        self.assertFalse(list(app.exception) or list(app.error))
        path = app.dataframe[-1].value
        self.assertEqual(path.run.unique().tolist(), [4])
        self.assertEqual(path.policy.unique().tolist(), [scores.policy.iloc[5]])
        app.radio(key='risk_chart').set_value('Histogram').run()
        self.assertEqual(app.slider(key='risk_bins').value,7)
        app.radio(key='section').set_value('Methods').run()
        app.radio(key='section').set_value('Policy risk').run()
        self.assertEqual(app.number_input(key='p5_lags').value,12)
        self.assertEqual(app.selectbox(key='risk_window').value,4)
        self.assertTrue(app.session_state['risk_result'][1][0].equals(scores))
        self.assertFalse(list(app.exception) or list(app.error))

    def test_one_policy_one_window(self):
        app = AppTest.from_file(str(Path(__file__).with_name("app.py")), default_timeout=30).run()
        app.radio(key='section').set_value('Policy risk').run()
        app.number_input(key='count').set_value(1).run()
        next(w for w in app.number_input if w.label=='Most recent complete windows').set_value(1).run()
        next(b for b in app.button if b.label=='Compare policies').click().run()
        self.assertTrue(any('One test window' in x.value for x in app.info))
        self.assertEqual(len(app.session_state['risk_result'][1][0]),1)
        app.radio(key='risk_chart').set_value('By window').run()
        self.assertFalse(list(app.exception) or list(app.error))


if __name__ == "__main__":
    unittest.main()
