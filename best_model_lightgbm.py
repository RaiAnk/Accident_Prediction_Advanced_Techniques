"""
BEST MODEL: LightGBM (AutoGluon Winner)
Based on AutoGluon AutoML results: 88.57% accuracy (RMSE: 0.056183)
"""

import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import pandas as pd
import numpy as np
import warnings
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import lightgbm as lgb
import json
import os
from datetime import datetime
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
        logging.FileHandler('logs/best_model_lightgbm.log'),
        logging.StreamHandler()
    ]
)

class BestLightGBMModel:
    def __init__(self):
        self.results = {}
        self.encoders = {}
        self.model = None

    def load_data(self):
        print(Fore.CYAN + "="*80)
        print(Fore.CYAN + Style.BRIGHT + "BEST MODEL: LightGBM (AutoGluon Winner)")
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
        """Create baseline 24 features that worked best"""
        print(f"\n{Fore.CYAN}{'='*80}")
        print(f"{Fore.CYAN}{Style.BRIGHT}FEATURE ENGINEERING (BASELINE 24 FEATURES)")
        print(f"{Fore.CYAN}{'='*80}")
        logging.info("Creating features")

        X_train = self.X_train_raw.copy()
        X_test = self.X_test_raw.copy()

        print(f"\n{Fore.YELLOW}Creating proven baseline features...")

        for df in [X_train, X_test]:
            # Baseline engineered features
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
        for col in categorical_cols:
            le = LabelEncoder()
            X_train[col] = le.fit_transform(X_train[col].astype(str))
            X_test[col] = le.transform(X_test[col].astype(str))
            self.encoders[col] = le

        self.X_train_full = X_train
        self.X_test_full = X_test

        print(f"\n{Fore.GREEN}✓ Features: {len(X_train.columns)}")
        logging.info(f"Features created: {len(X_train.columns)}")

        return self

    def train_lightgbm(self):
        """Train optimized LightGBM (AutoGluon's best configuration)"""
        print(f"\n{Fore.CYAN}{'='*80}")
        print(f"{Fore.CYAN}{Style.BRIGHT}TRAINING LIGHTGBM (AUTOGLUON-OPTIMIZED)")
        print(f"{Fore.CYAN}{'='*80}")
        logging.info("Training LightGBM")

        # Split for validation
        X_train, X_val, y_train, y_val = train_test_split(
            self.X_train_full, self.y_train, test_size=0.2, random_state=42
        )

        print(f"\n{Fore.YELLOW}LightGBM Configuration:")
        print(f"{Fore.CYAN}  • n_estimators: 3000 (with early stopping)")
        print(f"{Fore.CYAN}  • max_depth: -1 (unlimited, controlled by num_leaves)")
        print(f"{Fore.CYAN}  • num_leaves: 31 (default optimal)")
        print(f"{Fore.CYAN}  • learning_rate: 0.05")
        print(f"{Fore.CYAN}  • subsample: 0.8")
        print(f"{Fore.CYAN}  • colsample_bytree: 0.8")
        print(f"{Fore.CYAN}  • GPU: Enabled (device='gpu')")
        print(f"{Fore.CYAN}  • Early stopping: 100 rounds")

        print(f"\n{Fore.YELLOW}Training LightGBM with GPU acceleration...")

        # Create LightGBM model with GPU support
        self.model = lgb.LGBMRegressor(
            n_estimators=3000,
            max_depth=-1,
            num_leaves=31,
            learning_rate=0.05,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            min_child_samples=20,
            reg_alpha=0.1,
            reg_lambda=0.1,
            random_state=42,
            device='gpu',  # GPU acceleration
            gpu_platform_id=0,
            gpu_device_id=0,
            verbose=-1
        )

        # Train with early stopping
        self.model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(100, verbose=False)]
        )

        # Evaluate
        val_pred = self.model.predict(X_val)
        val_rmse = np.sqrt(mean_squared_error(y_val, val_pred))
        val_r2 = r2_score(y_val, val_pred)
        val_mae = mean_absolute_error(y_val, val_pred)

        print(f"\n{Fore.GREEN + Style.BRIGHT}{'='*80}")
        print(f"{Fore.GREEN + Style.BRIGHT}✓ LIGHTGBM PERFORMANCE")
        print(f"{Fore.GREEN + Style.BRIGHT}{'='*80}")
        print(f"{Fore.GREEN}  Validation RMSE: {val_rmse:.6f}")
        print(f"{Fore.GREEN}  Validation R²:   {val_r2:.6f} ({val_r2*100:.2f}%)")
        print(f"{Fore.GREEN}  Validation MAE:  {val_mae:.6f}")
        print(f"{Fore.GREEN}  Trees used: {self.model.best_iteration_}")

        logging.info(f"LightGBM - RMSE: {val_rmse:.6f}, R²: {val_r2:.6f}, MAE: {val_mae:.6f}")

        # Get feature importance
        feature_importance = pd.DataFrame({
            'feature': self.X_train_full.columns,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)

        print(f"\n{Fore.CYAN}Top 10 Most Important Features:")
        for idx, row in feature_importance.head(10).iterrows():
            print(f"{Fore.CYAN}  {row['feature']:25s}: {row['importance']:.0f}")

        self.results = {
            'val_rmse': val_rmse,
            'val_r2': val_r2,
            'val_mae': val_mae,
            'n_trees': int(self.model.best_iteration_),
            'feature_importance': feature_importance.to_dict()
        }

        return self

    def generate_predictions(self):
        """Generate final predictions"""
        print(f"\n{Fore.CYAN}{'='*80}")
        print(f"{Fore.CYAN}{Style.BRIGHT}GENERATING FINAL PREDICTIONS")
        print(f"{Fore.CYAN}{'='*80}")
        logging.info("Generating predictions")

        print(f"\n{Fore.YELLOW}Making predictions...")

        test_pred = self.model.predict(self.X_test_full)
        test_pred = np.clip(test_pred, 0, 1)

        submission = pd.DataFrame({
            'id': self.test_ids,
            'accident_risk': test_pred
        })

        submission.to_csv('submission.csv', index=False)

        print(f"\n{Fore.GREEN + Style.BRIGHT}✓ Submission saved: submission.csv")
        print(f"{Fore.GREEN}  Samples: {len(submission)}")
        print(f"{Fore.GREEN}  Range: [{test_pred.min():.4f}, {test_pred.max():.4f}]")
        print(f"{Fore.GREEN}  Mean: {test_pred.mean():.4f}")
        print(f"{Fore.GREEN}  Std: {test_pred.std():.4f}")

        logging.info(f"Predictions saved - {len(submission)} samples")

        return self

    def save_results(self):
        """Save results"""
        print(f"\n{Fore.YELLOW}Saving results...")

        summary = {
            'method': 'LightGBM (AutoGluon Winner)',
            'model': 'LightGBM',
            'features': 24,
            'gpu_enabled': True,
            'performance': self.results,
            'timestamp': datetime.now().isoformat()
        }

        os.makedirs('results', exist_ok=True)
        with open('results/best_lightgbm_results.json', 'w') as f:
            json.dump(summary, f, indent=4)

        print(f"{Fore.GREEN}✓ Results saved: results/best_lightgbm_results.json")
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

            lightgbm_rmse = self.results['val_rmse']
            lightgbm_r2 = self.results['val_r2']

            rmse_improvement = ((baseline_rmse - lightgbm_rmse) / baseline_rmse) * 100
            r2_improvement = ((lightgbm_r2 - baseline_r2) / baseline_r2) * 100
            r2_absolute_gain = (lightgbm_r2 - baseline_r2) * 100

            print(f"\n{Fore.YELLOW}Baseline Weighted Ensemble:")
            print(f"{Fore.YELLOW}  RMSE: {baseline_rmse:.6f}")
            print(f"{Fore.YELLOW}  R²:   {baseline_r2:.6f} ({baseline_r2*100:.2f}%)")

            print(f"\n{Fore.GREEN}LightGBM Single Model (GPU):")
            print(f"{Fore.GREEN}  RMSE: {lightgbm_rmse:.6f}")
            print(f"{Fore.GREEN}  R²:   {lightgbm_r2:.6f} ({lightgbm_r2*100:.2f}%)")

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
                print(f"\n{Fore.GREEN + Style.BRIGHT}✅ NEW BEST MODEL!")
                print(f"{Fore.GREEN}   Single LightGBM beats ensemble!")
            else:
                print(f"\n{Fore.YELLOW}⚠ Baseline ensemble still best")

            logging.info(f"Comparison - Baseline: {baseline_rmse:.6f}, LightGBM: {lightgbm_rmse:.6f}, Improvement: {rmse_improvement:+.3f}%")

        except Exception as e:
            print(f"{Fore.YELLOW}⚠ Could not compare with baseline: {e}")

        return self


def main():
    print(f"\n{Fore.MAGENTA + Style.BRIGHT}{'='*80}")
    print(f"{Fore.MAGENTA + Style.BRIGHT}🏆 BEST MODEL: LIGHTGBM (AUTOGLUON WINNER) 🏆")
    print(f"{Fore.MAGENTA + Style.BRIGHT}{'='*80}\n")
    logging.info("="*80)
    logging.info("BEST MODEL TRAINING STARTED")
    logging.info("="*80)

    model = BestLightGBMModel()

    try:
        model.load_data() \
             .engineer_features() \
             .train_lightgbm() \
             .generate_predictions() \
             .save_results() \
             .compare_with_baseline()

        print(f"\n{Fore.GREEN + Style.BRIGHT}{'='*80}")
        print(f"{Fore.GREEN + Style.BRIGHT}✅ BEST MODEL TRAINING COMPLETED!")
        print(f"{Fore.GREEN + Style.BRIGHT}{'='*80}")

        print(f"\n{Fore.CYAN}Model: LightGBM (Single Model)")
        print(f"{Fore.CYAN}  • Winner from AutoGluon AutoML search")
        print(f"{Fore.CYAN}  • GPU-accelerated training")
        print(f"{Fore.CYAN}  • 24 engineered features")
        print(f"{Fore.CYAN}  • Early stopping with 100 rounds patience")

        print(f"\n{Fore.YELLOW}📁 Output Files:")
        print(f"{Fore.YELLOW}  • submission.csv (FINAL SUBMISSION)")
        print(f"{Fore.YELLOW}  • results/best_lightgbm_results.json")
        print(f"{Fore.YELLOW}  • logs/best_model_lightgbm.log")

        logging.info("="*80)
        logging.info("BEST MODEL TRAINING COMPLETED SUCCESSFULLY")
        logging.info("="*80)

    except Exception as e:
        print(f"\n{Fore.RED + Style.BRIGHT}❌ ERROR: {e}")
        logging.error(f"Training failed: {e}", exc_info=True)
        raise


if __name__ == "__main__":
    main()
