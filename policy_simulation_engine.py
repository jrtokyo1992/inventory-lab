"""Forecasting models and example demand for the shared inventory workflow."""
import numpy as np
import pandas as pd

MODEL_OPTIONS = ("Moving average", "Ridge", "Random forest", "Gradient boosting", "MLP")

class DemandForecaster:
    def __init__(self, model, window, seed=42):
        if model not in MODEL_OPTIONS:
            raise ValueError(f"Unknown forecasting model: {model}")
        self.model_name, self.window, self.seed = model, int(window), seed
        self.fitted = None

    def fit(self, history):
        a = np.asarray(history, float)
        if len(a) < self.window + 2:
            raise ValueError("Not enough training data relative to context window.")
        self.fallback = float(a.mean())
        if self.model_name == "Moving average":
            return self
        from sklearn.linear_model import Ridge
        from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
        from sklearn.neural_network import MLPRegressor
        X = np.array([a[i-self.window:i] for i in range(self.window,len(a))])
        y = a[self.window:]
        if self.model_name == "Ridge":
            self.fitted = Ridge(alpha=10.0)
        elif self.model_name == "Random forest":
            self.fitted = RandomForestRegressor(n_estimators=80, min_samples_leaf=3, max_features=.8, random_state=self.seed, n_jobs=1)
        elif self.model_name == "Gradient boosting":
            self.fitted = HistGradientBoostingRegressor(max_iter=100, max_leaf_nodes=15, min_samples_leaf=5, random_state=self.seed)
        elif self.model_name == "MLP":
            self.scale = max(1.,float(np.mean(a)))
            X=X/self.scale; y=y/self.scale
            self.fitted = MLPRegressor(hidden_layer_sizes=(32,16), max_iter=400, early_stopping=len(X)>=35, random_state=self.seed)
        self.fitted.fit(X,y)
        return self

    def predict_next(self, history):
        h=np.asarray(history[-self.window:],float)
        if len(h)!=self.window:
            raise ValueError("Forecast history shorter than context window")
        if self.model_name == "Moving average":
            return float(h.mean())
        if self.model_name == "MLP":
            value=float(self.fitted.predict((h/self.scale)[None,:])[0])*self.scale
        else:
            value=float(self.fitted.predict(h[None,:])[0])
        return max(0.,value)

    def forecast(self, history, steps):
        """Recursive one-step predictions; no true future observations are passed."""
        buf=list(np.asarray(history,float))
        preds=[]
        for _ in range(int(steps)):
            p=self.predict_next(buf)
            preds.append(p)
            buf.append(p)
        return np.asarray(preds,float)


def demo_demand(periods=480, seed=2026):
    rng=np.random.default_rng(seed)
    t=np.arange(periods)
    mean=19+4*np.sin(t*2*np.pi/7)+2.5*np.sin(t*2*np.pi/46)+.008*t
    return pd.DataFrame({'period':t,'demand':rng.poisson(np.maximum(1,mean))})
