"""
AutoML Approach using AutoGluon
Automatically searches for best models, hyperparameters, and ensembles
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
        logging.FileHandler('logs/autogluon_model.log'),
        logging.StreamHandler()
    ]
)

class AutoMLPredictor:
    def __init__(self):
        self.results = {}
        self.encoders = {}
        self.predictor = None

    def load_data(self):
        print(Fore.CYAN + "="*80)
        print(Fore.CYAN + Style.BRIGHT + "AUTOML WITH AUTOGLUON")
        print(Fore.CYAN + "="*80)
        logging.info("Loading datasets")

        print(f"\n{Fore.YELLOW}Loading datasets...")
        self.train_df = pd.read_csv('train.csv')
        self.test_df = pd.read_csv('test.csv')

        print(f"{Fore.GREEN}✓ Train: {self.train_df.shape}, Test: {self.test_df.shape}")
        logging.info(f"Data loaded - Train: {self.train_df.shape}, Test: {self.test_df.shape}")

        return self

    def engineer_features(self):
        """Create baseline features"""
        print(f"\n{Fore.CYAN}{'='*80}")
        print(f"{Fore.CYAN}{Style.BRIGHT}FEATURE ENGINEERING")
        print(f"{Fore.CYAN}{'='*80}")
        logging.info("Creating features")

        print(f"\n{Fore.YELLOW}Creating baseline features for AutoML...")

        train_df = self.train_df.copy()
        test_df = self.test_df.copy()

        # Remove id columns
        train_df = train_df.drop(['id'], axis=1)
        test_ids = test_df['id']
        test_df = test_df.drop(['id'], axis=1)

        for df in [train_df, test_df]:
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

        self.train_df_full = train_df
        self.test_df_full = test_df
        self.test_ids = test_ids

        print(f"{Fore.GREEN}✓ Features: {len(train_df.columns) - 1} (excluding target)")
        logging.info(f"Features created: {len(train_df.columns) - 1}")

        return self

    def train_autogluon(self):
        """Train AutoGluon AutoML"""
        print(f"\n{Fore.CYAN}{'='*80}")
        print(f"{Fore.CYAN}{Style.BRIGHT}TRAINING AUTOGLUON AUTOML")
        print(f"{Fore.CYAN}{'='*80}")
        logging.info("Training AutoGluon")

        # Check if autogluon is installed
        try:
            from autogluon.tabular import TabularPredictor
        except ImportError:
            print(f"\n{Fore.RED}❌ AutoGluon not installed!")
            print(f"{Fore.YELLOW}Installing AutoGluon...")
            import subprocess
            subprocess.check_call([sys.executable, '-m', 'pip', 'install', 'autogluon', '--quiet'])
            from autogluon.tabular import TabularPredictor
            print(f"{Fore.GREEN}✓ AutoGluon installed successfully")

        # Split for validation
        train_data, val_data = train_test_split(
            self.train_df_full, test_size=0.2, random_state=42
        )

        print(f"\n{Fore.YELLOW}AutoGluon Configuration:")
        print(f"{Fore.CYAN}  • Time limit: 10 minutes (600 seconds)")
        print(f"{Fore.CYAN}  • Presets: 'best_quality' (aggressive ensembling)")
        print(f"{Fore.CYAN}  • Metric: RMSE (root_mean_squared_error)")
        print(f"{Fore.CYAN}  • Models: XGBoost, LightGBM, CatBoost, NN, RF, XT, KNN, LR, Weighted Ensemble")

        print(f"\n{Fore.YELLOW}Starting AutoGluon training (this may take 10+ minutes)...")
        print(f"{Fore.YELLOW}AutoGluon will automatically:")
        print(f"{Fore.CYAN}  1. Try multiple model types")
        print(f"{Fore.CYAN}  2. Tune hyperparameters")
        print(f"{Fore.CYAN}  3. Create stacked ensembles")
        print(f"{Fore.CYAN}  4. Select best combination")

        # Train AutoGluon
        self.predictor = TabularPredictor(
            label='accident_risk',
            problem_type='regression',
            eval_metric='root_mean_squared_error',
            path='autogluon_models'
        ).fit(
            train_data=train_data,
            time_limit=600,  # 10 minutes
            presets='best_quality',  # Use best quality (more aggressive ensembling)
            verbosity=2
        )

        print(f"\n{Fore.GREEN}✓ AutoGluon training completed!")
        logging.info("AutoGluon training completed")

        # Evaluate
        print(f"\n{Fore.YELLOW}Evaluating on validation set...")
        y_val = val_data['accident_risk']
        val_pred = self.predictor.predict(val_data.drop(columns=['accident_risk']))

        val_rmse = np.sqrt(mean_squared_error(y_val, val_pred))
        val_r2 = r2_score(y_val, val_pred)
        val_mae = mean_absolute_error(y_val, val_pred)

        print(f"\n{Fore.GREEN + Style.BRIGHT}{'='*80}")
        print(f"{Fore.GREEN + Style.BRIGHT}✓ AUTOGLUON PERFORMANCE")
        print(f"{Fore.GREEN + Style.BRIGHT}{'='*80}")
        print(f"{Fore.GREEN}  Validation RMSE: {val_rmse:.6f}")
        print(f"{Fore.GREEN}  Validation R²:   {val_r2:.6f} ({val_r2*100:.2f}%)")
        print(f"{Fore.GREEN}  Validation MAE:  {val_mae:.6f}")

        logging.info(f"AutoGluon - RMSE: {val_rmse:.6f}, R²: {val_r2:.6f}, MAE: {val_mae:.6f}")

        # Get leaderboard
        print(f"\n{Fore.CYAN}AutoGluon Model Leaderboard:")
        leaderboard = self.predictor.leaderboard(val_data, silent=True)
        print(leaderboard.head(10).to_string())

        # Get best model name
        best_model_name = leaderboard.iloc[0]['model']

        self.results = {
            'val_rmse': val_rmse,
            'val_r2': val_r2,
            'val_mae': val_mae,
            'best_model': best_model_name,
            'leaderboard': leaderboard.head(10).to_dict()
        }

        return self

    def generate_predictions(self):
        """Generate final predictions"""
        print(f"\n{Fore.CYAN}{'='*80}")
        print(f"{Fore.CYAN}{Style.BRIGHT}GENERATING PREDICTIONS")
        print(f"{Fore.CYAN}{'='*80}")
        logging.info("Generating predictions")

        print(f"\n{Fore.YELLOW}Making predictions with AutoGluon best ensemble...")

        test_pred = self.predictor.predict(self.test_df_full)
        test_pred = np.clip(test_pred, 0, 1)

        submission = pd.DataFrame({
            'id': self.test_ids,
            'accident_risk': test_pred
        })

        submission.to_csv('submission_autogluon.csv', index=False)

        print(f"\n{Fore.GREEN + Style.BRIGHT}✓ Submission saved: submission_autogluon.csv")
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
            'method': 'AutoGluon AutoML',
            'time_limit': '600 seconds (10 minutes)',
            'presets': 'best_quality',
            'performance': self.results,
            'timestamp': datetime.now().isoformat()
        }

        os.makedirs('results', exist_ok=True)
        with open('results/autogluon_results.json', 'w') as f:
            json.dump(summary, f, indent=4)

        print(f"{Fore.GREEN}✓ Results saved: results/autogluon_results.json")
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

            automl_rmse = self.results['val_rmse']
            automl_r2 = self.results['val_r2']

            rmse_improvement = ((baseline_rmse - automl_rmse) / baseline_rmse) * 100
            r2_improvement = ((automl_r2 - baseline_r2) / baseline_r2) * 100
            r2_absolute_gain = (automl_r2 - baseline_r2) * 100

            print(f"\n{Fore.YELLOW}Baseline (Manual Ensemble):")
            print(f"{Fore.YELLOW}  RMSE: {baseline_rmse:.6f}")
            print(f"{Fore.YELLOW}  R²:   {baseline_r2:.6f} ({baseline_r2*100:.2f}%)")

            print(f"\n{Fore.GREEN}AutoGluon (AutoML):")
            print(f"{Fore.GREEN}  RMSE: {automl_rmse:.6f}")
            print(f"{Fore.GREEN}  R²:   {automl_r2:.6f} ({automl_r2*100:.2f}%)")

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
                print(f"\n{Fore.GREEN + Style.BRIGHT}✅ AUTOML IMPROVED PERFORMANCE!")
            else:
                print(f"\n{Fore.YELLOW}⚠ No improvement. Baseline remains best.")

            logging.info(f"Comparison - Baseline: {baseline_rmse:.6f}, AutoML: {automl_rmse:.6f}, Improvement: {rmse_improvement:+.3f}%")

        except Exception as e:
            print(f"{Fore.YELLOW}⚠ Could not compare with baseline: {e}")

        return self


def main():
    print(f"\n{Fore.MAGENTA + Style.BRIGHT}{'='*80}")
    print(f"{Fore.MAGENTA + Style.BRIGHT}🚀 AUTOGLUON AUTOML APPROACH 🚀")
    print(f"{Fore.MAGENTA + Style.BRIGHT}{'='*80}\n")
    logging.info("="*80)
    logging.info("AUTOGLUON AUTOML STARTED")
    logging.info("="*80)

    model = AutoMLPredictor()

    try:
        model.load_data() \
             .engineer_features() \
             .train_autogluon() \
             .generate_predictions() \
             .save_results() \
             .compare_with_baseline()

        print(f"\n{Fore.GREEN + Style.BRIGHT}{'='*80}")
        print(f"{Fore.GREEN + Style.BRIGHT}✅ AUTOGLUON AUTOML COMPLETED!")
        print(f"{Fore.GREEN + Style.BRIGHT}{'='*80}")

        print(f"\n{Fore.CYAN}AutoGluon automatically:")
        print(f"{Fore.CYAN}  ✓ Tested multiple model types (XGB, LGB, CAT, NN, RF, etc.)")
        print(f"{Fore.CYAN}  ✓ Tuned hyperparameters automatically")
        print(f"{Fore.CYAN}  ✓ Created stacked ensembles")
        print(f"{Fore.CYAN}  ✓ Selected optimal combination")

        print(f"\n{Fore.YELLOW}📁 Output Files:")
        print(f"{Fore.YELLOW}  • submission_autogluon.csv")
        print(f"{Fore.YELLOW}  • results/autogluon_results.json")
        print(f"{Fore.YELLOW}  • logs/autogluon_model.log")
        print(f"{Fore.YELLOW}  • autogluon_models/ (saved models)")

        logging.info("="*80)
        logging.info("AUTOGLUON AUTOML COMPLETED SUCCESSFULLY")
        logging.info("="*80)

    except Exception as e:
        print(f"\n{Fore.RED + Style.BRIGHT}❌ ERROR: {e}")
        logging.error(f"Training failed: {e}", exc_info=True)
        raise


if __name__ == "__main__":
    main()
