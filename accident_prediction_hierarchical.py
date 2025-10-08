"""
Hierarchical Probabilistic Ensemble with Fuzzy Logic + Tree Models
Combines Bayesian Model Averaging with Hierarchical Stacking
"""

import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import pandas as pd
import numpy as np
import warnings
from sklearn.model_selection import train_test_split, KFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.linear_model import Ridge, BayesianRidge
from sklearn.neural_network import MLPRegressor
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostRegressor
from scipy.special import softmax
from scipy.stats import norm
import json
import os
from datetime import datetime
from tqdm import tqdm
from colorama import init, Fore, Style
import logging

warnings.filterwarnings('ignore')
init(autoreset=True)

# Setup logging
os.makedirs('logs', exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/hierarchical_probabilistic.log'),
        logging.StreamHandler()
    ]
)

class HierarchicalProbabilisticEnsemble:
    def __init__(self):
        self.results = {}
        self.encoders = {}
        self.base_models = {}
        self.meta_model = None
        self.hierarchical_weights = {}

    def load_data(self):
        print(Fore.CYAN + "="*80)
        print(Fore.CYAN + Style.BRIGHT + "HIERARCHICAL PROBABILISTIC ENSEMBLE")
        print(Fore.CYAN + "="*80)
        logging.info("Loading datasets")

        print(f"\n{Fore.YELLOW}Loading datasets...")
        self.train_df = pd.read_csv('train.csv')
        self.test_df = pd.read_csv('test.csv')

        self.X_train_raw = self.train_df.drop(['id', 'accident_risk'], axis=1)
        self.y_train = self.train_df['accident_risk'].values
        self.X_test_raw = self.test_df.drop(['id'], axis=1)
        self.test_ids = self.test_df['id']

        print(f"{Fore.GREEN}✓ Train: {self.X_train_raw.shape}, Test: {self.X_test_raw.shape}")
        logging.info(f"Data loaded - Train: {self.X_train_raw.shape}, Test: {self.X_test_raw.shape}")

        return self

    def engineer_features(self):
        """Create all 24 features from baseline"""
        print(f"\n{Fore.CYAN}{'='*80}")
        print(f"{Fore.CYAN}{Style.BRIGHT}FEATURE ENGINEERING (24 FEATURES)")
        print(f"{Fore.CYAN}{'='*80}")
        logging.info("Creating features")

        X_train = self.X_train_raw.copy()
        X_test = self.X_test_raw.copy()

        print(f"\n{Fore.YELLOW}Creating features...")
        for df in tqdm([X_train, X_test], desc="Processing datasets", colour='yellow'):
            # Original engineered features
            df['accident_density'] = df['num_reported_accidents'] / (df['num_lanes'] + 1)
            df['road_complexity'] = df['curvature'] * df['speed_limit'] / (df['num_lanes'] + 1)
            df['speed_curve'] = df['speed_limit'] * df['curvature']
            df['high_risk_weather'] = df['weather'].isin(['foggy', 'snowy', 'rainy']).astype(int)
            df['is_night'] = (df['time_of_day'] == 'night').astype(int)

            # Additional features
            df['speed_squared'] = df['speed_limit'] ** 2
            df['curvature_squared'] = df['curvature'] ** 2
            df['accidents_squared'] = df['num_reported_accidents'] ** 2
            df['log_speed'] = np.log1p(df['speed_limit'])
            df['log_accidents'] = np.log1p(df['num_reported_accidents'])
            df['speed_per_lane'] = df['speed_limit'] / (df['num_lanes'] + 0.1)
            df['curve_per_lane'] = df['curvature'] / (df['num_lanes'] + 0.1)

            # Type-1 Fuzzy risk
            speed = df['speed_limit'].values
            curve = df['curvature'].values
            accidents = df['num_reported_accidents'].values

            fuzzy_risk = np.full(len(df), 0.5)
            fuzzy_risk[(speed < 40) & (curve < 0.3) & (accidents < 3)] = 0.2
            fuzzy_risk[(speed > 60) & (curve > 0.7)] = 0.85
            fuzzy_risk[(accidents > 7)] = 0.9
            fuzzy_risk[(speed > 60) & (accidents > 2)] = 0.75
            fuzzy_risk[(speed >= 40) & (speed <= 60) & (curve >= 0.3) & (curve <= 0.7)] = 0.5
            fuzzy_risk[(speed < 40) & (accidents > 5)] = 0.65
            fuzzy_risk[(curve > 0.7) & (accidents > 5)] = 0.95
            fuzzy_risk[(speed > 70)] = np.maximum(fuzzy_risk[(speed > 70)], 0.75)
            df['fuzzy_risk'] = fuzzy_risk

        # Encode categoricals
        categorical_cols = X_train.select_dtypes(include=['object', 'bool']).columns.tolist()

        print(f"\n{Fore.YELLOW}Encoding categorical features...")
        for col in tqdm(categorical_cols, desc="Encoding", colour='blue'):
            le = LabelEncoder()
            X_train[col] = le.fit_transform(X_train[col].astype(str))
            X_test[col] = le.transform(X_test[col].astype(str))
            self.encoders[col] = le

        self.X_train_full = X_train
        self.X_test_full = X_test

        print(f"\n{Fore.GREEN}✓ Created {len(X_train.columns)} features")
        logging.info(f"Features created: {len(X_train.columns)}")

        return self

    def create_hierarchical_layers(self):
        """
        Create hierarchical structure:
        Layer 1: Base tree models with uncertainty estimates
        Layer 2: Probabilistic meta-learner
        Layer 3: Bayesian model averaging
        """
        print(f"\n{Fore.CYAN}{'='*80}")
        print(f"{Fore.CYAN}{Style.BRIGHT}HIERARCHICAL PROBABILISTIC TRAINING")
        print(f"{Fore.CYAN}{'='*80}")
        logging.info("Training hierarchical layers")

        # Split data
        X_train, X_val, y_train, y_val = train_test_split(
            self.X_train_full, self.y_train, test_size=0.2, random_state=42
        )

        # ============================================================
        # LAYER 1: Base Models with Out-of-Fold Predictions
        # ============================================================
        print(f"\n{Fore.YELLOW}{'='*80}")
        print(f"{Fore.YELLOW}LAYER 1: BASE MODELS (Out-of-Fold)")
        print(f"{Fore.YELLOW}{'='*80}")

        n_folds = 5
        kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)

        # Prepare OOF arrays
        oof_xgb = np.zeros(len(X_train))
        oof_lgb = np.zeros(len(X_train))
        oof_cat = np.zeros(len(X_train))
        oof_fuzzy_cat = np.zeros(len(X_train))

        # Store models from each fold
        xgb_models = []
        lgb_models = []
        cat_models = []
        fuzzy_cat_models = []

        print(f"\n{Fore.YELLOW}Training with 5-fold cross-validation...")
        for fold, (train_idx, val_idx) in enumerate(tqdm(kf.split(X_train), total=n_folds, desc="CV Folds", colour='magenta')):
            X_tr, X_vl = X_train.iloc[train_idx], X_train.iloc[val_idx]
            y_tr, y_vl = y_train[train_idx], y_train[val_idx]

            # XGBoost
            xgb_model = xgb.XGBRegressor(n_estimators=500, max_depth=6, learning_rate=0.05,
                                         subsample=0.8, colsample_bytree=0.8, random_state=42)
            xgb_model.fit(X_tr, y_tr, eval_set=[(X_vl, y_vl)], verbose=False)
            oof_xgb[val_idx] = xgb_model.predict(X_vl)
            xgb_models.append(xgb_model)

            # LightGBM
            lgb_model = lgb.LGBMRegressor(n_estimators=500, max_depth=6, learning_rate=0.05,
                                          subsample=0.8, colsample_bytree=0.8, random_state=42, verbose=-1)
            lgb_model.fit(X_tr, y_tr, eval_set=[(X_vl, y_vl)],
                         callbacks=[lgb.early_stopping(50, verbose=False)])
            oof_lgb[val_idx] = lgb_model.predict(X_vl)
            lgb_models.append(lgb_model)

            # CatBoost
            cat_model = CatBoostRegressor(iterations=500, depth=6, learning_rate=0.05,
                                          random_seed=42, verbose=0)
            cat_model.fit(X_tr, y_tr, eval_set=(X_vl, y_vl))
            oof_cat[val_idx] = cat_model.predict(X_vl)
            cat_models.append(cat_model)

            # Fuzzy-weighted CatBoost
            fuzzy_weights = 1.0 + 2.0 * X_tr['fuzzy_risk'].values
            fuzzy_cat_model = CatBoostRegressor(iterations=500, depth=6, learning_rate=0.05,
                                                random_seed=42, verbose=0)
            fuzzy_cat_model.fit(X_tr, y_tr, sample_weight=fuzzy_weights, eval_set=(X_vl, y_vl))
            oof_fuzzy_cat[val_idx] = fuzzy_cat_model.predict(X_vl)
            fuzzy_cat_models.append(fuzzy_cat_model)

        # Store fold models
        self.base_models = {
            'xgb': xgb_models,
            'lgb': lgb_models,
            'cat': cat_models,
            'fuzzy_cat': fuzzy_cat_models
        }

        # Calculate Layer 1 performance
        oof_rmse_xgb = np.sqrt(mean_squared_error(y_train, oof_xgb))
        oof_rmse_lgb = np.sqrt(mean_squared_error(y_train, oof_lgb))
        oof_rmse_cat = np.sqrt(mean_squared_error(y_train, oof_cat))
        oof_rmse_fuzzy = np.sqrt(mean_squared_error(y_train, oof_fuzzy_cat))

        print(f"\n{Fore.GREEN}✓ Layer 1 OOF Performance:")
        print(f"{Fore.GREEN}  XGBoost: RMSE={oof_rmse_xgb:.6f}")
        print(f"{Fore.GREEN}  LightGBM: RMSE={oof_rmse_lgb:.6f}")
        print(f"{Fore.GREEN}  CatBoost: RMSE={oof_rmse_cat:.6f}")
        print(f"{Fore.GREEN}  Fuzzy-CatBoost: RMSE={oof_rmse_fuzzy:.6f}")

        # ============================================================
        # LAYER 2: Probabilistic Meta-Learner
        # ============================================================
        print(f"\n{Fore.YELLOW}{'='*80}")
        print(f"{Fore.YELLOW}LAYER 2: PROBABILISTIC META-LEARNER")
        print(f"{Fore.YELLOW}{'='*80}")

        # Create meta-features (OOF predictions)
        meta_features_train = np.column_stack([oof_xgb, oof_lgb, oof_cat, oof_fuzzy_cat])

        # Train Bayesian Ridge meta-model
        print(f"\n{Fore.YELLOW}Training Bayesian Ridge meta-learner...")
        self.meta_model = BayesianRidge(
            n_iter=300,
            tol=1e-3,
            alpha_1=1e-6,
            alpha_2=1e-6,
            lambda_1=1e-6,
            lambda_2=1e-6,
            compute_score=True
        )
        self.meta_model.fit(meta_features_train, y_train)

        # Get meta predictions
        meta_pred_train = self.meta_model.predict(meta_features_train)
        meta_rmse = np.sqrt(mean_squared_error(y_train, meta_pred_train))
        meta_r2 = r2_score(y_train, meta_pred_train)

        print(f"{Fore.GREEN}✓ Layer 2 Meta-Learner: RMSE={meta_rmse:.6f}, R²={meta_r2:.6f}")

        # ============================================================
        # LAYER 3: Bayesian Model Averaging with Uncertainty
        # ============================================================
        print(f"\n{Fore.YELLOW}{'='*80}")
        print(f"{Fore.YELLOW}LAYER 3: BAYESIAN MODEL AVERAGING")
        print(f"{Fore.YELLOW}{'='*80}")

        # Calculate prediction uncertainties (residual variance)
        uncertainties = {
            'xgb': np.var(y_train - oof_xgb),
            'lgb': np.var(y_train - oof_lgb),
            'cat': np.var(y_train - oof_cat),
            'fuzzy_cat': np.var(y_train - oof_fuzzy_cat)
        }

        # Bayesian weights (inverse variance weighting)
        precision = {k: 1.0 / (v + 1e-8) for k, v in uncertainties.items()}
        total_precision = sum(precision.values())
        bayesian_weights = {k: v / total_precision for k, v in precision.items()}

        print(f"\n{Fore.GREEN}✓ Bayesian Weights (uncertainty-based):")
        for model, weight in bayesian_weights.items():
            print(f"{Fore.GREEN}  {model}: {weight:.4f} (uncertainty: {uncertainties[model]:.6f})")

        self.hierarchical_weights = bayesian_weights

        # ============================================================
        # VALIDATION: Test on held-out validation set
        # ============================================================
        print(f"\n{Fore.YELLOW}{'='*80}")
        print(f"{Fore.YELLOW}VALIDATION PERFORMANCE")
        print(f"{Fore.YELLOW}{'='*80}")

        # Get validation predictions from all folds (average)
        val_pred_xgb = np.mean([m.predict(X_val) for m in xgb_models], axis=0)
        val_pred_lgb = np.mean([m.predict(X_val) for m in lgb_models], axis=0)
        val_pred_cat = np.mean([m.predict(X_val) for m in cat_models], axis=0)
        val_pred_fuzzy = np.mean([m.predict(X_val) for m in fuzzy_cat_models], axis=0)

        # Layer 2 meta prediction
        meta_features_val = np.column_stack([val_pred_xgb, val_pred_lgb, val_pred_cat, val_pred_fuzzy])
        val_meta_pred = self.meta_model.predict(meta_features_val)

        # Layer 3 Bayesian ensemble
        val_bayesian_pred = (bayesian_weights['xgb'] * val_pred_xgb +
                            bayesian_weights['lgb'] * val_pred_lgb +
                            bayesian_weights['cat'] * val_pred_cat +
                            bayesian_weights['fuzzy_cat'] * val_pred_fuzzy)

        # Hierarchical combination (meta + bayesian)
        val_hierarchical_pred = 0.6 * val_meta_pred + 0.4 * val_bayesian_pred

        # Calculate metrics
        val_rmse = np.sqrt(mean_squared_error(y_val, val_hierarchical_pred))
        val_r2 = r2_score(y_val, val_hierarchical_pred)
        val_mae = mean_absolute_error(y_val, val_hierarchical_pred)

        print(f"\n{Fore.GREEN + Style.BRIGHT}{'='*80}")
        print(f"{Fore.GREEN + Style.BRIGHT}✓ HIERARCHICAL ENSEMBLE PERFORMANCE")
        print(f"{Fore.GREEN + Style.BRIGHT}{'='*80}")
        print(f"{Fore.GREEN}  Validation RMSE: {val_rmse:.6f}")
        print(f"{Fore.GREEN}  Validation R²:   {val_r2:.6f} ({val_r2*100:.2f}%)")
        print(f"{Fore.GREEN}  Validation MAE:  {val_mae:.6f}")

        logging.info(f"Hierarchical Ensemble - RMSE: {val_rmse:.6f}, R²: {val_r2:.6f}, MAE: {val_mae:.6f}")

        self.results = {
            'layer1_oof': {
                'xgb': oof_rmse_xgb,
                'lgb': oof_rmse_lgb,
                'cat': oof_rmse_cat,
                'fuzzy_cat': oof_rmse_fuzzy
            },
            'layer2_meta': {'rmse': meta_rmse, 'r2': meta_r2},
            'layer3_bayesian_weights': bayesian_weights,
            'hierarchical_ensemble': {'val_rmse': val_rmse, 'val_r2': val_r2, 'val_mae': val_mae}
        }

        return self

    def generate_predictions(self):
        """Generate hierarchical predictions for test set"""
        print(f"\n{Fore.CYAN}{'='*80}")
        print(f"{Fore.CYAN}{Style.BRIGHT}GENERATING HIERARCHICAL PREDICTIONS")
        print(f"{Fore.CYAN}{'='*80}")
        logging.info("Generating predictions")

        print(f"\n{Fore.YELLOW}Making predictions...")

        # Layer 1: Average predictions from all folds
        test_pred_xgb = np.mean([m.predict(self.X_test_full) for m in self.base_models['xgb']], axis=0)
        test_pred_lgb = np.mean([m.predict(self.X_test_full) for m in self.base_models['lgb']], axis=0)
        test_pred_cat = np.mean([m.predict(self.X_test_full) for m in self.base_models['cat']], axis=0)
        test_pred_fuzzy = np.mean([m.predict(self.X_test_full) for m in self.base_models['fuzzy_cat']], axis=0)

        # Layer 2: Meta predictions
        meta_features_test = np.column_stack([test_pred_xgb, test_pred_lgb, test_pred_cat, test_pred_fuzzy])
        test_meta_pred = self.meta_model.predict(meta_features_test)

        # Layer 3: Bayesian ensemble
        test_bayesian_pred = (self.hierarchical_weights['xgb'] * test_pred_xgb +
                             self.hierarchical_weights['lgb'] * test_pred_lgb +
                             self.hierarchical_weights['cat'] * test_pred_cat +
                             self.hierarchical_weights['fuzzy_cat'] * test_pred_fuzzy)

        # Final hierarchical prediction (60% meta + 40% bayesian)
        test_hierarchical_pred = 0.6 * test_meta_pred + 0.4 * test_bayesian_pred
        test_hierarchical_pred = np.clip(test_hierarchical_pred, 0, 1)

        submission = pd.DataFrame({
            'id': self.test_ids,
            'accident_risk': test_hierarchical_pred
        })

        submission.to_csv('submission_hierarchical.csv', index=False)

        print(f"\n{Fore.GREEN + Style.BRIGHT}✓ Submission saved: submission_hierarchical.csv")
        print(f"{Fore.GREEN}  Samples: {len(submission)}")
        print(f"{Fore.GREEN}  Range: [{test_hierarchical_pred.min():.4f}, {test_hierarchical_pred.max():.4f}]")
        print(f"{Fore.GREEN}  Mean: {test_hierarchical_pred.mean():.4f}")
        print(f"{Fore.GREEN}  Std: {test_hierarchical_pred.std():.4f}")

        logging.info(f"Predictions saved - {len(submission)} samples")

        return self

    def save_results(self):
        """Save results"""
        print(f"\n{Fore.YELLOW}Saving results...")

        summary = {
            'method': 'Hierarchical Probabilistic Ensemble',
            'layers': {
                'layer1': 'Out-of-fold base models (XGB, LGB, CAT, Fuzzy-CAT)',
                'layer2': 'Bayesian Ridge meta-learner',
                'layer3': 'Bayesian Model Averaging'
            },
            'performance': self.results,
            'timestamp': datetime.now().isoformat()
        }

        os.makedirs('results', exist_ok=True)
        with open('results/hierarchical_results.json', 'w') as f:
            json.dump(summary, f, indent=4)

        print(f"{Fore.GREEN}✓ Results saved: results/hierarchical_results.json")
        logging.info("Results saved")

        return self

    def compare_with_baseline(self):
        """Compare with baseline"""
        print(f"\n{Fore.CYAN}{'='*80}")
        print(f"{Fore.CYAN}{Style.BRIGHT}COMPARISON WITH BASELINE")
        print(f"{Fore.CYAN}{'='*80}")

        try:
            with open('results/results_summary.json', 'r') as f:
                baseline = json.load(f)

            baseline_rmse = baseline['model_performance']['ensemble']['val_rmse']
            baseline_r2 = baseline['model_performance']['ensemble']['val_r2']

            hierarchical_rmse = self.results['hierarchical_ensemble']['val_rmse']
            hierarchical_r2 = self.results['hierarchical_ensemble']['val_r2']

            rmse_improvement = ((baseline_rmse - hierarchical_rmse) / baseline_rmse) * 100
            r2_improvement = ((hierarchical_r2 - baseline_r2) / baseline_r2) * 100

            print(f"\n{Fore.YELLOW}Baseline Ensemble:")
            print(f"{Fore.YELLOW}  RMSE: {baseline_rmse:.6f}")
            print(f"{Fore.YELLOW}  R²:   {baseline_r2:.6f} ({baseline_r2*100:.2f}%)")

            print(f"\n{Fore.GREEN}Hierarchical Probabilistic:")
            print(f"{Fore.GREEN}  RMSE: {hierarchical_rmse:.6f}")
            print(f"{Fore.GREEN}  R²:   {hierarchical_r2:.6f} ({hierarchical_r2*100:.2f}%)")

            print(f"\n{Fore.CYAN}Improvement:")
            if rmse_improvement > 0:
                print(f"{Fore.GREEN + Style.BRIGHT}  RMSE: {rmse_improvement:+.3f}% better")
            else:
                print(f"{Fore.RED}  RMSE: {rmse_improvement:+.3f}%")

            if r2_improvement > 0:
                print(f"{Fore.GREEN + Style.BRIGHT}  R²:   {r2_improvement:+.3f}% better")
            else:
                print(f"{Fore.RED}  R²:   {r2_improvement:+.3f}%")

            logging.info(f"Comparison - Baseline: {baseline_rmse:.6f}, Hierarchical: {hierarchical_rmse:.6f}, Improvement: {rmse_improvement:+.3f}%")

        except Exception as e:
            print(f"{Fore.YELLOW}⚠ Could not compare with baseline: {e}")

        return self


def main():
    print(f"\n{Fore.MAGENTA + Style.BRIGHT}{'='*80}")
    print(f"{Fore.MAGENTA + Style.BRIGHT}🚀 HIERARCHICAL PROBABILISTIC ENSEMBLE 🚀")
    print(f"{Fore.MAGENTA + Style.BRIGHT}{'='*80}\n")
    logging.info("="*80)
    logging.info("HIERARCHICAL PROBABILISTIC ENSEMBLE STARTED")
    logging.info("="*80)

    model = HierarchicalProbabilisticEnsemble()

    try:
        model.load_data() \
             .engineer_features() \
             .create_hierarchical_layers() \
             .generate_predictions() \
             .save_results() \
             .compare_with_baseline()

        print(f"\n{Fore.GREEN + Style.BRIGHT}{'='*80}")
        print(f"{Fore.GREEN + Style.BRIGHT}✅ HIERARCHICAL ENSEMBLE COMPLETED!")
        print(f"{Fore.GREEN + Style.BRIGHT}{'='*80}")

        print(f"\n{Fore.CYAN}Architecture:")
        print(f"{Fore.CYAN}  Layer 1: Out-of-fold base models (XGB, LGB, CAT, Fuzzy-CAT)")
        print(f"{Fore.CYAN}  Layer 2: Bayesian Ridge meta-learner")
        print(f"{Fore.CYAN}  Layer 3: Bayesian Model Averaging (uncertainty-weighted)")

        print(f"\n{Fore.YELLOW}📁 Output Files:")
        print(f"{Fore.YELLOW}  • submission_hierarchical.csv")
        print(f"{Fore.YELLOW}  • results/hierarchical_results.json")
        print(f"{Fore.YELLOW}  • logs/hierarchical_probabilistic.log")

        logging.info("="*80)
        logging.info("HIERARCHICAL ENSEMBLE COMPLETED SUCCESSFULLY")
        logging.info("="*80)

    except Exception as e:
        print(f"\n{Fore.RED + Style.BRIGHT}❌ ERROR: {e}")
        logging.error(f"Training failed: {e}", exc_info=True)
        raise


if __name__ == "__main__":
    main()
