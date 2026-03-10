# import libraries
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.dummy import DummyRegressor

class Student:
    """
    Predict next-H-day cumulative log return using Random Forest.
    Optimized for speed while keeping leakage-safe features.
    """

    def __init__(self, config: dict | None = None, random_state: int = 42):
        # Set random seed for reproducibility
        self.random_state = random_state

        # Number of lag features to use
        self.n_lags = 5  

        # Rolling window sizes for mean and std features
        self.window_sizes = [3, 5, 10, 20]  

        # Placeholder for the trained model
        self.model_ = None

        # List of feature column names
        self.feature_cols_ = []

        # Flag to indicate if model has been trained
        self.fitted_ = False

        # Allow user to override default config parameters
        if isinstance(config, dict):
            for k, v in config.items():
                if hasattr(self, k):
                    setattr(self, k, v)

    @staticmethod
    def _finite_mean(y: pd.Series) -> float:
        """Return finite mean of a series, or 0 if all values are invalid."""
        yv = pd.Series(y).astype(float).replace([np.inf, -np.inf], np.nan).dropna()
        if len(yv) == 0:
            return 0.0
        m = float(yv.mean())
        return m if np.isfinite(m) else 0.0

    @staticmethod
    def _log_returns(series: pd.Series) -> pd.Series:
        """Compute daily log returns from a price series."""
        return np.log(series / series.shift(1))

    def _make_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Create lag + rolling mean/std features.
        Ensures no leakage by only using past data.
        """
        df = X.copy()

        # Use 'Close' column if available, else fallback to first column
        if 'Close' not in df.columns:
            df['Close'] = df.iloc[:, 0]

        # Compute daily log returns
        lr = self._log_returns(df['Close'])

        feats = {}

        # Create lag features (previous days' returns)
        for lag in range(1, self.n_lags + 1):
            feats[f'lag_{lag}'] = lr.shift(lag)

        # Create rolling mean and std features
        for w in self.window_sizes:
            roll = lr.rolling(w, min_periods=w)
            feats[f'rolling_mean_{w}'] = roll.mean()
            feats[f'rolling_std_{w}'] = roll.std(ddof=0)  # faster than default ddof=1

        # Convert all features to a DataFrame
        F = pd.DataFrame(feats, index=df.index)

        # Drop rows with NaN values caused by lag/rolling operations
        F = F.dropna()
        return F

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series, meta: dict | None = None):
        """Train the Random Forest model on provided training data."""
        # Generate features for training
        F = self._make_features(X_train)
        y = y_train.reindex(F.index)  # align target with feature rows

        # If features are empty or all targets are NaN, fallback to dummy model
        if F.empty or y.isna().all():
            mean_y = self._finite_mean(y_train)
            self.model_ = DummyRegressor(strategy="constant", constant=mean_y)
            self.model_.fit([[0.0]], [0.0])
            self.feature_cols_ = []
            self.fitted_ = True
            return self

        # Train Random Forest with tuned hyperparameters
        self.model_ = RandomForestRegressor(
            n_estimators=200,       # tuned value
            max_depth=3,            # tuned value
            min_samples_split=5,    # prevent overfitting
            random_state=self.random_state,
            n_jobs=-1               # use all CPU cores
        )
        self.model_.fit(F, y)

        # Store the feature names and mark model as trained
        self.feature_cols_ = F.columns
        self.fitted_ = True
        return self

    def predict(self, X: pd.DataFrame, meta: dict | None = None) -> pd.Series:
        """Predict next-H-day log returns for new data."""
        F = self._make_features(X)

        # If model isn't trained or features are empty, return zeros
        if not self.fitted_ or F.empty:
            return pd.Series(0.0, index=X.index, name='y_pred')

        # Predict using trained model
        y_hat = self.model_.predict(F[self.feature_cols_])

        # Return predictions aligned with the feature DataFrame
        return pd.Series(y_hat, index=F.index, name='y_pred')
