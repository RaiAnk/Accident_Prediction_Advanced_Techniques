"""
2-Layer Stacking Ensemble with Diverse Models
Layer 1: Tree models + Neural Network + Ridge (diverse error patterns)
Layer 2: Meta-learner combines out-of-fold predictions optimally
"""

import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import pandas as pd
import numpy as np
import warnings
from sklearn.model_selection import train_test_split, KFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostRegressor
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
        logging.FileHandler('logs/stacking_ensemble.log'),
        logging.StreamHandler()
    ]
)

class StackingEnsemble:
    def __init__(self):
        self.results = {}
        self.encoders = {}
        self.scaler = StandardScaler()
        self.layer1_models = {}
        self.meta_model = None

    def load_data(self):
        print(Fore.CYAN + "="*80)
        print(Fore.CYAN + Style.BRIGHT + "2-LAYER STACKING ENSEMBLE")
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
        """Create baseline 24 features"""
        print(f"\n{Fore.CYAN}{'='*80}")
        print(f"{Fore.CYAN}{Style.BRIGHT}FEATURE ENGINEERING (BASELINE 24 FEATURES)")
        print(f"{Fore.CYAN}{'='*80}")
        logging.info("Creating features")

        X_train = self.X_train_raw.copy()
        X_test = self.X_test_raw.copy()

        print(f"\n{Fore.YELLOW}Creating baseline features...")
        for df in tqdm([X_train, X_test], desc="Processing datasets", colour='yellow'):

            # Baseline features from best model
            df['accident_density'] = df['num_reported_accidents'] / (df['num_lanes'] + 1)
            df['road_complexity'] = df['curvature'] * df['speed_limit'] / (df['num_lanes'] + 1)
            df['speed_curve'] = df['speed_limit'] * df['curvature']
            df['high_risk_weather'] = df['weather'].isin(['foggy', 'snowy', 'rainy']).astype(int)
            df['is_night'] = (df['time_of_day'] == 'night').astype(int)

            df['speed_squared'] = df['speed_limit'] ** 2
            df['curvature_squared'] = df['curvature'] ** 2
            df['accidents_squared'] = df['num_reported_accidents'] ** 2
            df['log_speed'] = np.log1p(df['speed_limit'])
            df['log_accidents'] = np.log1p(df['num_reported_accidents'])
            df['speed_per_lane'] = df['speed_limit'] / (df['num_lanes'] + 0.1)
            df['curve_per_lane'] = df['curvature'] / (df['num_lanes'] + 0.1)

            # Fuzzy risk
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

        # Scale for neural network
        self.X_train_scaled = self.scaler.fit_transform(X_train)
        self.X_test_scaled = self.scaler.transform(X_test)

        print(f"\n{Fore.GREEN}✓ Features: {len(X_train.columns)}")
        logging.info(f"Features created: {len(X_train.columns)}")

        return self

    def train_layer1_models(self):
        """
        Layer 1: Train diverse models with out-of-fold predictions
        Diversity: Tree-based + Neural Network + Ridge
        """
        print(f"\n{Fore.CYAN}{'='*80}")
        print(f"{Fore.CYAN}{Style.BRIGHT}LAYER 1: DIVERSE BASE MODELS (OUT-OF-FOLD)")
        print(f"{Fore.CYAN}{'='*80}")
        logging.info("Training Layer 1 models with 5-fold CV")

        n_folds = 5
        kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)

        # Prepare out-of-fold arrays
        oof_xgb = np.zeros(len(self.X_train_full))
        oof_lgb = np.zeros(len(self.X_train_full))
        oof_cat = np.zeros(len(self.X_train_full))
        oof_fuzzy_cat = np.zeros(len(self.X_train_full))
        oof_mlp = np.zeros(len(self.X_train_full))
        oof_ridge = np.zeros(len(self.X_train_full))

        # Store models from each fold
        xgb_models = []
        lgb_models = []
        cat_models = []
        fuzzy_cat_models = []
        mlp_models = []
        ridge_models = []

        print(f"\n{Fore.YELLOW}Training 6 diverse models with 5-fold CV...")
        print(f"{Fore.CYAN}Models: XGBoost, LightGBM, CatBoost, Fuzzy-CatBoost, MLP, Ridge")

        for fold, (train_idx, val_idx) in enumerate(tqdm(kf.split(self.X_train_full), total=n_folds, desc="CV Folds", colour='magenta')):
            X_tr = self.X_train_full.iloc[train_idx]
            X_vl = self.X_train_full.iloc[val_idx]
            y_tr = self.y_train[train_idx]
            y_vl = self.y_train[val_idx]

            X_tr_scaled = self.X_train_scaled[train_idx]
            X_vl_scaled = self.X_train_scaled[val_idx]

            # 1. XGBoost
            xgb_model = xgb.XGBRegressor(
                n_estimators=500, max_depth=6, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8, random_state=42
            )
            xgb_model.fit(X_tr, y_tr, eval_set=[(X_vl, y_vl)], verbose=False)
            oof_xgb[val_idx] = xgb_model.predict(X_vl)
            xgb_models.append(xgb_model)

            # 2. LightGBM
            lgb_model = lgb.LGBMRegressor(
                n_estimators=500, max_depth=6, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8, random_state=42, verbose=-1
            )
            lgb_model.fit(X_tr, y_tr, eval_set=[(X_vl, y_vl)],
                         callbacks=[lgb.early_stopping(50, verbose=False)])
            oof_lgb[val_idx] = lgb_model.predict(X_vl)
            lgb_models.append(lgb_model)

            # 3. CatBoost
            cat_model = CatBoostRegressor(
                iterations=500, depth=6, learning_rate=0.05,
                random_seed=42, verbose=0
            )
            cat_model.fit(X_tr, y_tr, eval_set=(X_vl, y_vl))
            oof_cat[val_idx] = cat_model.predict(X_vl)
            cat_models.append(cat_model)

            # 4. Fuzzy-weighted CatBoost
            fuzzy_weights = 1.0 + 2.0 * X_tr['fuzzy_risk'].values
            fuzzy_cat_model = CatBoostRegressor(
                iterations=500, depth=6, learning_rate=0.05,
                random_seed=42, verbose=0
            )
            fuzzy_cat_model.fit(X_tr, y_tr, sample_weight=fuzzy_weights, eval_set=(X_vl, y_vl))
            oof_fuzzy_cat[val_idx] = fuzzy_cat_model.predict(X_vl)
            fuzzy_cat_models.append(fuzzy_cat_model)

            # 5. MLP Neural Network (Non-tree diversity) - FAST VERSION
            mlp_model = MLPRegressor(
                hidden_layer_sizes=(64, 32),  # Reduced from (128, 64, 32)
                activation='relu',
                solver='adam',
                alpha=0.01,  # Increased regularization
                learning_rate='adaptive',
                learning_rate_init=0.01,  # Higher initial LR
                max_iter=50,  # Reduced from 200
                early_stopping=True,
                validation_fraction=0.1,
                n_iter_no_change=5,  # Stop early if no improvement
                random_state=42,
                verbose=False
            )
            mlp_model.fit(X_tr_scaled, y_tr)
            mlp_pred = mlp_model.predict(X_vl_scaled)
            mlp_pred = np.clip(mlp_pred, 0, 1)  # Ensure valid range
            oof_mlp[val_idx] = mlp_pred
            mlp_models.append(mlp_model)

            # 6. Ridge Regression (Linear diversity)
            ridge_model = Ridge(alpha=10.0, random_state=42)
            ridge_model.fit(X_tr_scaled, y_tr)
            ridge_pred = ridge_model.predict(X_vl_scaled)
            ridge_pred = np.clip(ridge_pred, 0, 1)  # Ensure valid range
            oof_ridge[val_idx] = ridge_pred
            ridge_models.append(ridge_model)

        # Store fold models
        self.layer1_models = {
            'xgb': xgb_models,
            'lgb': lgb_models,
            'cat': cat_models,
            'fuzzy_cat': fuzzy_cat_models,
            'mlp': mlp_models,
            'ridge': ridge_models
        }

        # Calculate Layer 1 performance
        oof_rmse_xgb = np.sqrt(mean_squared_error(self.y_train, oof_xgb))
        oof_rmse_lgb = np.sqrt(mean_squared_error(self.y_train, oof_lgb))
        oof_rmse_cat = np.sqrt(mean_squared_error(self.y_train, oof_cat))
        oof_rmse_fuzzy = np.sqrt(mean_squared_error(self.y_train, oof_fuzzy_cat))
        oof_rmse_mlp = np.sqrt(mean_squared_error(self.y_train, oof_mlp))
        oof_rmse_ridge = np.sqrt(mean_squared_error(self.y_train, oof_ridge))

        print(f"\n{Fore.GREEN}✓ Layer 1 Out-of-Fold Performance:")
        print(f"{Fore.GREEN}  [Tree] XGBoost:        RMSE = {oof_rmse_xgb:.6f}")
        print(f"{Fore.GREEN}  [Tree] LightGBM:       RMSE = {oof_rmse_lgb:.6f}")
        print(f"{Fore.GREEN}  [Tree] CatBoost:       RMSE = {oof_rmse_cat:.6f}")
        print(f"{Fore.GREEN}  [Tree] Fuzzy-CatBoost: RMSE = {oof_rmse_fuzzy:.6f}")
        print(f"{Fore.CYAN}  [Neural] MLP:          RMSE = {oof_rmse_mlp:.6f}")
        print(f"{Fore.CYAN}  [Linear] Ridge:        RMSE = {oof_rmse_ridge:.6f}")

        logging.info(f"Layer 1 OOF - XGB: {oof_rmse_xgb:.6f}, LGB: {oof_rmse_lgb:.6f}, CAT: {oof_rmse_cat:.6f}, Fuzzy: {oof_rmse_fuzzy:.6f}, MLP: {oof_rmse_mlp:.6f}, Ridge: {oof_rmse_ridge:.6f}")

        # Store OOF predictions for Layer 2
        self.oof_predictions = np.column_stack([
            oof_xgb, oof_lgb, oof_cat, oof_fuzzy_cat, oof_mlp, oof_ridge
        ])

        self.results['layer1'] = {
            'xgb': oof_rmse_xgb,
            'lgb': oof_rmse_lgb,
            'cat': oof_rmse_cat,
            'fuzzy_cat': oof_rmse_fuzzy,
            'mlp': oof_rmse_mlp,
            'ridge': oof_rmse_ridge
        }

        return self

    def train_layer2_meta_model(self):
        """
        Layer 2: Meta-model learns optimal combination
        Uses OOF predictions from Layer 1 as features
        """
        print(f"\n{Fore.CYAN}{'='*80}")
        print(f"{Fore.CYAN}{Style.BRIGHT}LAYER 2: META-LEARNER (STACKING)")
        print(f"{Fore.CYAN}{'='*80}")
        logging.info("Training Layer 2 meta-model")

        # Split for final validation
        X_meta_train, X_meta_val, y_meta_train, y_meta_val = train_test_split(
            self.oof_predictions, self.y_train, test_size=0.2, random_state=42
        )

        print(f"\n{Fore.YELLOW}Training Ridge meta-learner on 6 base predictions...")
        print(f"{Fore.CYAN}Meta-features: [XGB, LGB, CAT, Fuzzy-CAT, MLP, Ridge]")

        # Ridge meta-model (conservative)
        self.meta_model = Ridge(alpha=1.0, random_state=42)
        self.meta_model.fit(X_meta_train, y_meta_train)

        # Validate
        meta_pred_val = self.meta_model.predict(X_meta_val)
        meta_pred_val = np.clip(meta_pred_val, 0, 1)

        meta_rmse = np.sqrt(mean_squared_error(y_meta_val, meta_pred_val))
        meta_r2 = r2_score(y_meta_val, meta_pred_val)
        meta_mae = mean_absolute_error(y_meta_val, meta_pred_val)

        # Get meta-model weights (coefficients)
        meta_weights = self.meta_model.coef_
        feature_names = ['XGBoost', 'LightGBM', 'CatBoost', 'Fuzzy-CatBoost', 'MLP', 'Ridge']

        print(f"\n{Fore.GREEN}✓ Layer 2 Meta-Model Weights (learned):")
        for name, weight in zip(feature_names, meta_weights):
            print(f"{Fore.GREEN}  {name:20s}: {weight:+.4f}")

        print(f"\n{Fore.GREEN + Style.BRIGHT}{'='*80}")
        print(f"{Fore.GREEN + Style.BRIGHT}✓ STACKED ENSEMBLE PERFORMANCE")
        print(f"{Fore.GREEN + Style.BRIGHT}{'='*80}")
        print(f"{Fore.GREEN}  Validation RMSE: {meta_rmse:.6f}")
        print(f"{Fore.GREEN}  Validation R²:   {meta_r2:.6f} ({meta_r2*100:.2f}%)")
        print(f"{Fore.GREEN}  Validation MAE:  {meta_mae:.6f}")

        logging.info(f"Stacked Ensemble - RMSE: {meta_rmse:.6f}, R²: {meta_r2:.6f}, MAE: {meta_mae:.6f}")

        self.results['stacked_ensemble'] = {
            'val_rmse': meta_rmse,
            'val_r2': meta_r2,
            'val_mae': meta_mae,
            'meta_weights': {name: float(w) for name, w in zip(feature_names, meta_weights)}
        }

        return self

    def generate_predictions(self):
        """Generate final stacked predictions"""
        print(f"\n{Fore.CYAN}{'='*80}")
        print(f"{Fore.CYAN}{Style.BRIGHT}GENERATING STACKED PREDICTIONS")
        print(f"{Fore.CYAN}{'='*80}")
        logging.info("Generating predictions")

        print(f"\n{Fore.YELLOW}Layer 1: Averaging fold predictions for each model...")

        # Get test predictions from all folds (average)
        test_pred_xgb = np.mean([m.predict(self.X_test_full) for m in self.layer1_models['xgb']], axis=0)
        test_pred_lgb = np.mean([m.predict(self.X_test_full) for m in self.layer1_models['lgb']], axis=0)
        test_pred_cat = np.mean([m.predict(self.X_test_full) for m in self.layer1_models['cat']], axis=0)
        test_pred_fuzzy = np.mean([m.predict(self.X_test_full) for m in self.layer1_models['fuzzy_cat']], axis=0)
        test_pred_mlp = np.mean([m.predict(self.X_test_scaled) for m in self.layer1_models['mlp']], axis=0)
        test_pred_ridge = np.mean([m.predict(self.X_test_scaled) for m in self.layer1_models['ridge']], axis=0)

        # Clip to valid range
        test_pred_mlp = np.clip(test_pred_mlp, 0, 1)
        test_pred_ridge = np.clip(test_pred_ridge, 0, 1)

        print(f"{Fore.YELLOW}Layer 2: Meta-model combining predictions...")

        # Stack predictions
        test_meta_features = np.column_stack([
            test_pred_xgb, test_pred_lgb, test_pred_cat,
            test_pred_fuzzy, test_pred_mlp, test_pred_ridge
        ])

        # Meta-model prediction
        stacked_pred = self.meta_model.predict(test_meta_features)
        stacked_pred = np.clip(stacked_pred, 0, 1)

        submission = pd.DataFrame({
            'id': self.test_ids,
            'accident_risk': stacked_pred
        })

        submission.to_csv('submission_stacking.csv', index=False)

        print(f"\n{Fore.GREEN + Style.BRIGHT}✓ Submission saved: submission_stacking.csv")
        print(f"{Fore.GREEN}  Samples: {len(submission)}")
        print(f"{Fore.GREEN}  Range: [{stacked_pred.min():.4f}, {stacked_pred.max():.4f}]")
        print(f"{Fore.GREEN}  Mean: {stacked_pred.mean():.4f}")
        print(f"{Fore.GREEN}  Std: {stacked_pred.std():.4f}")

        logging.info(f"Predictions saved - {len(submission)} samples")

        return self

    def save_results(self):
        """Save results"""
        print(f"\n{Fore.YELLOW}Saving results...")

        summary = {
            'method': '2-Layer Stacking Ensemble',
            'layer1_models': ['XGBoost', 'LightGBM', 'CatBoost', 'Fuzzy-CatBoost', 'MLP', 'Ridge'],
            'layer2_model': 'Ridge Regression',
            'performance': self.results,
            'timestamp': datetime.now().isoformat()
        }

        os.makedirs('results', exist_ok=True)
        with open('results/stacking_results.json', 'w') as f:
            json.dump(summary, f, indent=4)

        print(f"{Fore.GREEN}✓ Results saved: results/stacking_results.json")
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

            stacked_rmse = self.results['stacked_ensemble']['val_rmse']
            stacked_r2 = self.results['stacked_ensemble']['val_r2']

            rmse_improvement = ((baseline_rmse - stacked_rmse) / baseline_rmse) * 100
            r2_improvement = ((stacked_r2 - baseline_r2) / baseline_r2) * 100
            r2_absolute_gain = (stacked_r2 - baseline_r2) * 100

            print(f"\n{Fore.YELLOW}Baseline Weighted Ensemble:")
            print(f"{Fore.YELLOW}  RMSE: {baseline_rmse:.6f}")
            print(f"{Fore.YELLOW}  R²:   {baseline_r2:.6f} ({baseline_r2*100:.2f}%)")

            print(f"\n{Fore.GREEN}Stacked 2-Layer Ensemble:")
            print(f"{Fore.GREEN}  RMSE: {stacked_rmse:.6f}")
            print(f"{Fore.GREEN}  R²:   {stacked_r2:.6f} ({stacked_r2*100:.2f}%)")

            print(f"\n{Fore.CYAN}{'='*80}")
            print(f"{Fore.CYAN}IMPROVEMENT SUMMARY:")
            print(f"{Fore.CYAN}{'='*80}")

            if rmse_improvement > 0:
                print(f"{Fore.GREEN + Style.BRIGHT}  RMSE: {rmse_improvement:+.3f}% better")
            else:
                print(f"{Fore.RED}  RMSE: {rmse_improvement:+.3f}%")

            if r2_improvement > 0:
                print(f"{Fore.GREEN + Style.BRIGHT}  R²: {r2_improvement:+.3f}% better ({r2_absolute_gain:+.2f} pp)")
            else:
                print(f"{Fore.RED}  R²: {r2_improvement:+.3f}%")

            if rmse_improvement > 0 or r2_improvement > 0:
                print(f"\n{Fore.GREEN + Style.BRIGHT}✅ STACKING IMPROVED PERFORMANCE!")
            else:
                print(f"\n{Fore.YELLOW}⚠ No improvement. Baseline remains best.")

            logging.info(f"Comparison - Baseline: {baseline_rmse:.6f}, Stacked: {stacked_rmse:.6f}, Improvement: {rmse_improvement:+.3f}%")

        except Exception as e:
            print(f"{Fore.YELLOW}⚠ Could not compare with baseline: {e}")

        return self


def main():
    print(f"\n{Fore.MAGENTA + Style.BRIGHT}{'='*80}")
    print(f"{Fore.MAGENTA + Style.BRIGHT}🚀 2-LAYER STACKING ENSEMBLE WITH DIVERSE MODELS 🚀")
    print(f"{Fore.MAGENTA + Style.BRIGHT}{'='*80}\n")
    logging.info("="*80)
    logging.info("STACKING ENSEMBLE STARTED")
    logging.info("="*80)

    model = StackingEnsemble()

    try:
        model.load_data() \
             .engineer_features() \
             .train_layer1_models() \
             .train_layer2_meta_model() \
             .generate_predictions() \
             .save_results() \
             .compare_with_baseline()

        print(f"\n{Fore.GREEN + Style.BRIGHT}{'='*80}")
        print(f"{Fore.GREEN + Style.BRIGHT}✅ STACKING ENSEMBLE COMPLETED!")
        print(f"{Fore.GREEN + Style.BRIGHT}{'='*80}")

        print(f"\n{Fore.CYAN}Architecture:")
        print(f"{Fore.CYAN}  Layer 1 (6 diverse models):")
        print(f"{Fore.CYAN}    • XGBoost, LightGBM, CatBoost (tree-based)")
        print(f"{Fore.CYAN}    • Fuzzy-weighted CatBoost (domain knowledge)")
        print(f"{Fore.CYAN}    • MLP Neural Network (non-linear, non-tree)")
        print(f"{Fore.CYAN}    • Ridge Regression (linear baseline)")
        print(f"{Fore.CYAN}  Layer 2 (meta-learner):")
        print(f"{Fore.CYAN}    • Ridge Regression (learns optimal combination)")

        print(f"\n{Fore.YELLOW}📁 Output Files:")
        print(f"{Fore.YELLOW}  • submission_stacking.csv")
        print(f"{Fore.YELLOW}  • results/stacking_results.json")
        print(f"{Fore.YELLOW}  • logs/stacking_ensemble.log")

        logging.info("="*80)
        logging.info("STACKING ENSEMBLE COMPLETED SUCCESSFULLY")
        logging.info("="*80)

    except Exception as e:
        print(f"\n{Fore.RED + Style.BRIGHT}❌ ERROR: {e}")
        logging.error(f"Training failed: {e}", exc_info=True)
        raise


if __name__ == "__main__":
    main()
