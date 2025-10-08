"""
Enhanced Road Accident Risk Prediction V2 with Advanced Rule-Based Features
Baseline Best Model (88.56%) + Physics + Domain Expert Features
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
        logging.FileHandler('logs/enhanced_v2_model.log'),
        logging.StreamHandler()
    ]
)

class EnhancedAccidentPredictorV2:
    def __init__(self):
        self.results = {}
        self.encoders = {}
        self.models = {}

    def load_data(self):
        print(Fore.CYAN + "="*80)
        print(Fore.CYAN + Style.BRIGHT + "ENHANCED V2: BASELINE + RULE-BASED FEATURES")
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
        """Create baseline + TOP 10 advanced rule-based features"""
        print(f"\n{Fore.CYAN}{'='*80}")
        print(f"{Fore.CYAN}{Style.BRIGHT}FEATURE ENGINEERING: BASELINE + TOP 10 RULE-BASED")
        print(f"{Fore.CYAN}{'='*80}")
        logging.info("Creating enhanced features")

        X_train = self.X_train_raw.copy()
        X_test = self.X_test_raw.copy()

        print(f"\n{Fore.YELLOW}Step 1: Creating baseline features...")
        for df in tqdm([X_train, X_test], desc="Baseline features", colour='yellow'):

            # ============================================================
            # BASELINE FEATURES (Original 24 from best model)
            # ============================================================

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

            # Type-1 Fuzzy risk (vectorized)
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

        print(f"{Fore.GREEN}✓ Baseline: 24 features created")

        print(f"\n{Fore.YELLOW}Step 2: Adding TOP 10 advanced rule-based features...")
        for df in tqdm([X_train, X_test], desc="Advanced features", colour='cyan'):

            # ============================================================
            # TOP 10 ADVANCED FEATURES (Ranked by Expected Impact)
            # ============================================================

            # 1. STOPPING DISTANCE (Physics-based, critical for accidents)
            weather_friction = df['weather'].map({
                'clear': 0.7, 'cloudy': 0.65, 'rainy': 0.4,
                'snowy': 0.2, 'foggy': 0.5
            }).fillna(0.6)
            df['stopping_distance'] = (df['speed_limit'] ** 2) / (2 * weather_friction * 10 + 1e-5)
            df['unsafe_stopping'] = (df['stopping_distance'] > 100).astype(int)

            # 2. VISIBILITY RISK SCORE (Weather × Time × Curvature)
            time_visibility = df['time_of_day'].map({
                'morning': 0.8, 'afternoon': 1.0, 'evening': 0.6,
                'night': 0.3, 'dawn': 0.5
            }).fillna(0.7)
            weather_severity = df['weather'].map({
                'clear': 0.1, 'cloudy': 0.2, 'rainy': 0.6,
                'foggy': 0.8, 'snowy': 0.9
            }).fillna(0.3)
            df['visibility_risk'] = (1.0 - time_visibility) * weather_severity * (1 + df['curvature'])

            # 3. WEATHER SEVERITY × SPEED (Exponential danger)
            df['weather_speed_danger'] = weather_severity * (df['speed_limit'] / 60) ** 1.5

            # 4. ACCIDENT BLACKSPOT FLAG (Known danger zones)
            df['accident_blackspot'] = (df['num_reported_accidents'] >= 8).astype(int)

            # 5. KINETIC ENERGY (Speed² - physics-based severity proxy)
            df['kinetic_energy'] = (df['speed_limit'] ** 2) / 2000

            # 6. TRIPLE DANGER (Speed × Weather × Time interaction)
            night_multiplier = (df['time_of_day'] == 'night').astype(float) * 0.5 + 1.0
            df['triple_danger'] = df['speed_limit'] * weather_severity * night_multiplier / 100

            # 7. SLIPPERY CURVE (Curve × Bad Weather)
            slippery_weather = df['weather'].isin(['rainy', 'snowy', 'foggy']).astype(int)
            df['slippery_curve'] = (df['curvature'] > 0.4) * slippery_weather * df['curvature']

            # 8. ROAD CAPACITY STRESS (Accidents per lane capacity)
            df['capacity_stress'] = df['num_reported_accidents'] / ((df['num_lanes'] + 1) * (df['speed_limit'] / 100 + 1))

            # 9. EXTREME VALUE FLAGS (Top 10% danger - speed/curve/accidents)
            df['extreme_speed'] = (df['speed_limit'] > 75).astype(int)
            df['extreme_curve'] = (df['curvature'] > 0.7).astype(int)
            df['extreme_accidents'] = (df['num_reported_accidents'] > 8).astype(int)
            df['extreme_combined'] = df['extreme_speed'] * df['extreme_curve']

            # 10. CONDITIONAL PROBABILITY ENCODING (High risk combinations)
            df['high_risk_combo'] = (
                ((df['speed_limit'] > 70) & (df['curvature'] > 0.5)).astype(float) * 0.85 +
                ((df['num_reported_accidents'] > 7) & (df['curvature'] > 0.4)).astype(float) * 0.90 +
                ((df['speed_limit'] > 65) & slippery_weather & (df['curvature'] > 0.3)).astype(float) * 0.88
            )

        print(f"{Fore.GREEN}✓ Advanced: 10+ new features created")

        # Encode categoricals
        categorical_cols = X_train.select_dtypes(include=['object', 'bool']).columns.tolist()

        print(f"\n{Fore.YELLOW}Step 3: Encoding categorical features...")
        for col in tqdm(categorical_cols, desc="Encoding", colour='blue'):
            le = LabelEncoder()
            X_train[col] = le.fit_transform(X_train[col].astype(str))
            X_test[col] = le.transform(X_test[col].astype(str))
            self.encoders[col] = le

        self.X_train_full = X_train
        self.X_test_full = X_test

        baseline_count = 24
        new_count = len(X_train.columns) - baseline_count

        print(f"\n{Fore.GREEN + Style.BRIGHT}✓ FEATURE ENGINEERING COMPLETE")
        print(f"{Fore.GREEN}  Total features: {len(X_train.columns)}")
        print(f"{Fore.GREEN}  Baseline: {baseline_count}")
        print(f"{Fore.GREEN}  New advanced: {new_count}")
        logging.info(f"Features created: {len(X_train.columns)} total ({baseline_count} baseline + {new_count} advanced)")

        return self

    def train_ensemble(self):
        """Train baseline ensemble (best weights) with enhanced features"""
        print(f"\n{Fore.CYAN}{'='*80}")
        print(f"{Fore.CYAN}{Style.BRIGHT}TRAINING ENHANCED ENSEMBLE")
        print(f"{Fore.CYAN}{'='*80}")
        logging.info("Training models")

        # Split for validation
        X_train, X_val, y_train, y_val = train_test_split(
            self.X_train_full, self.y_train, test_size=0.2, random_state=42
        )

        print(f"\n{Fore.YELLOW}Training base models...")

        # XGBoost
        print(f"\n{Fore.CYAN}[1/4] XGBoost...")
        self.xgb_model = xgb.XGBRegressor(
            n_estimators=500, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, random_state=42
        )
        self.xgb_model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        xgb_pred = self.xgb_model.predict(X_val)
        xgb_rmse = np.sqrt(mean_squared_error(y_val, xgb_pred))
        xgb_r2 = r2_score(y_val, xgb_pred)
        print(f"{Fore.GREEN}  RMSE: {xgb_rmse:.6f}, R²: {xgb_r2:.6f}")

        # LightGBM
        print(f"\n{Fore.CYAN}[2/4] LightGBM...")
        self.lgb_model = lgb.LGBMRegressor(
            n_estimators=500, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, random_state=42, verbose=-1
        )
        self.lgb_model.fit(X_train, y_train, eval_set=[(X_val, y_val)],
                          callbacks=[lgb.early_stopping(50, verbose=False)])
        lgb_pred = self.lgb_model.predict(X_val)
        lgb_rmse = np.sqrt(mean_squared_error(y_val, lgb_pred))
        lgb_r2 = r2_score(y_val, lgb_pred)
        print(f"{Fore.GREEN}  RMSE: {lgb_rmse:.6f}, R²: {lgb_r2:.6f}")

        # CatBoost
        print(f"\n{Fore.CYAN}[3/4] CatBoost...")
        self.cat_model = CatBoostRegressor(
            iterations=500, depth=6, learning_rate=0.05,
            random_seed=42, verbose=0
        )
        self.cat_model.fit(X_train, y_train, eval_set=(X_val, y_val))
        cat_pred = self.cat_model.predict(X_val)
        cat_rmse = np.sqrt(mean_squared_error(y_val, cat_pred))
        cat_r2 = r2_score(y_val, cat_pred)
        print(f"{Fore.GREEN}  RMSE: {cat_rmse:.6f}, R²: {cat_r2:.6f}")

        # Fuzzy-weighted CatBoost
        print(f"\n{Fore.CYAN}[4/4] Fuzzy-CatBoost...")
        fuzzy_weights = 1.0 + 2.0 * X_train['fuzzy_risk'].values
        self.fuzzy_cat_model = CatBoostRegressor(
            iterations=500, depth=6, learning_rate=0.05,
            random_seed=42, verbose=0
        )
        self.fuzzy_cat_model.fit(X_train, y_train, sample_weight=fuzzy_weights, eval_set=(X_val, y_val))
        fuzzy_pred = self.fuzzy_cat_model.predict(X_val)
        fuzzy_rmse = np.sqrt(mean_squared_error(y_val, fuzzy_pred))
        fuzzy_r2 = r2_score(y_val, fuzzy_pred)
        print(f"{Fore.GREEN}  RMSE: {fuzzy_rmse:.6f}, R²: {fuzzy_r2:.6f}")

        # Best ensemble weights from baseline (88.56%)
        self.ensemble_weights = {
            'fuzzy_catboost': 0.37,
            'lightgbm': 0.36,
            'xgboost': 0.23,
            'catboost': 0.04
        }

        print(f"\n{Fore.YELLOW}Creating weighted ensemble (baseline weights)...")
        print(f"{Fore.CYAN}  Fuzzy-CatBoost: 37%")
        print(f"{Fore.CYAN}  LightGBM: 36%")
        print(f"{Fore.CYAN}  XGBoost: 23%")
        print(f"{Fore.CYAN}  CatBoost: 4%")

        ensemble_pred = (self.ensemble_weights['fuzzy_catboost'] * fuzzy_pred +
                        self.ensemble_weights['lightgbm'] * lgb_pred +
                        self.ensemble_weights['xgboost'] * xgb_pred +
                        self.ensemble_weights['catboost'] * cat_pred)

        ensemble_rmse = np.sqrt(mean_squared_error(y_val, ensemble_pred))
        ensemble_r2 = r2_score(y_val, ensemble_pred)
        ensemble_mae = mean_absolute_error(y_val, ensemble_pred)

        print(f"\n{Fore.GREEN + Style.BRIGHT}{'='*80}")
        print(f"{Fore.GREEN + Style.BRIGHT}✓ ENHANCED ENSEMBLE PERFORMANCE")
        print(f"{Fore.GREEN + Style.BRIGHT}{'='*80}")
        print(f"{Fore.GREEN}  Validation RMSE: {ensemble_rmse:.6f}")
        print(f"{Fore.GREEN}  Validation R²:   {ensemble_r2:.6f} ({ensemble_r2*100:.2f}%)")
        print(f"{Fore.GREEN}  Validation MAE:  {ensemble_mae:.6f}")

        logging.info(f"Enhanced Ensemble - RMSE: {ensemble_rmse:.6f}, R²: {ensemble_r2:.6f}, MAE: {ensemble_mae:.6f}")

        self.results = {
            'xgb': {'val_rmse': xgb_rmse, 'val_r2': xgb_r2},
            'lgb': {'val_rmse': lgb_rmse, 'val_r2': lgb_r2},
            'cat': {'val_rmse': cat_rmse, 'val_r2': cat_r2},
            'fuzzy_cat': {'val_rmse': fuzzy_rmse, 'val_r2': fuzzy_r2},
            'ensemble': {'val_rmse': ensemble_rmse, 'val_r2': ensemble_r2, 'val_mae': ensemble_mae}
        }

        return self

    def generate_submission(self):
        """Generate final predictions"""
        print(f"\n{Fore.CYAN}{'='*80}")
        print(f"{Fore.CYAN}{Style.BRIGHT}GENERATING FINAL PREDICTIONS")
        print(f"{Fore.CYAN}{'='*80}")
        logging.info("Generating predictions")

        print(f"\n{Fore.YELLOW}Making predictions on test set...")

        pred_xgb = self.xgb_model.predict(self.X_test_full)
        pred_lgb = self.lgb_model.predict(self.X_test_full)
        pred_cat = self.cat_model.predict(self.X_test_full)
        pred_fuzzy = self.fuzzy_cat_model.predict(self.X_test_full)

        ensemble_pred = (self.ensemble_weights['fuzzy_catboost'] * pred_fuzzy +
                        self.ensemble_weights['lightgbm'] * pred_lgb +
                        self.ensemble_weights['xgboost'] * pred_xgb +
                        self.ensemble_weights['catboost'] * pred_cat)

        ensemble_pred = np.clip(ensemble_pred, 0, 1)

        submission = pd.DataFrame({
            'id': self.test_ids,
            'accident_risk': ensemble_pred
        })

        submission.to_csv('submission_enhanced_v2.csv', index=False)

        print(f"\n{Fore.GREEN + Style.BRIGHT}✓ Submission saved: submission_enhanced_v2.csv")
        print(f"{Fore.GREEN}  Samples: {len(submission)}")
        print(f"{Fore.GREEN}  Range: [{ensemble_pred.min():.4f}, {ensemble_pred.max():.4f}]")
        print(f"{Fore.GREEN}  Mean: {ensemble_pred.mean():.4f}")
        print(f"{Fore.GREEN}  Std: {ensemble_pred.std():.4f}")

        logging.info(f"Predictions saved - {len(submission)} samples")

        return self

    def save_results(self):
        """Save results"""
        print(f"\n{Fore.YELLOW}Saving results...")

        summary = {
            'method': 'Enhanced V2: Baseline + Top 10 Rule-Based Features',
            'new_features': [
                'stopping_distance', 'visibility_risk', 'weather_speed_danger',
                'accident_blackspot', 'kinetic_energy', 'triple_danger',
                'slippery_curve', 'capacity_stress', 'extreme_flags', 'high_risk_combo'
            ],
            'performance': self.results,
            'ensemble_weights': self.ensemble_weights,
            'timestamp': datetime.now().isoformat()
        }

        os.makedirs('results', exist_ok=True)
        with open('results/enhanced_v2_results.json', 'w') as f:
            json.dump(summary, f, indent=4)

        print(f"{Fore.GREEN}✓ Results saved: results/enhanced_v2_results.json")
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

            enhanced_rmse = self.results['ensemble']['val_rmse']
            enhanced_r2 = self.results['ensemble']['val_r2']

            rmse_improvement = ((baseline_rmse - enhanced_rmse) / baseline_rmse) * 100
            r2_improvement = ((enhanced_r2 - baseline_r2) / baseline_r2) * 100
            r2_absolute_gain = (enhanced_r2 - baseline_r2) * 100

            print(f"\n{Fore.YELLOW}Baseline (24 features):")
            print(f"{Fore.YELLOW}  RMSE: {baseline_rmse:.6f}")
            print(f"{Fore.YELLOW}  R²:   {baseline_r2:.6f} ({baseline_r2*100:.2f}%)")

            print(f"\n{Fore.GREEN}Enhanced V2 (34+ features):")
            print(f"{Fore.GREEN}  RMSE: {enhanced_rmse:.6f}")
            print(f"{Fore.GREEN}  R²:   {enhanced_r2:.6f} ({enhanced_r2*100:.2f}%)")

            print(f"\n{Fore.CYAN}{'='*80}")
            print(f"{Fore.CYAN}IMPROVEMENT SUMMARY:")
            print(f"{Fore.CYAN}{'='*80}")

            if rmse_improvement > 0:
                print(f"{Fore.GREEN + Style.BRIGHT}  RMSE: {rmse_improvement:+.3f}% better ({baseline_rmse:.6f} → {enhanced_rmse:.6f})")
            else:
                print(f"{Fore.RED}  RMSE: {rmse_improvement:+.3f}% ({baseline_rmse:.6f} → {enhanced_rmse:.6f})")

            if r2_improvement > 0:
                print(f"{Fore.GREEN + Style.BRIGHT}  R²: {r2_improvement:+.3f}% better ({baseline_r2*100:.2f}% → {enhanced_r2*100:.2f}%)")
                print(f"{Fore.GREEN + Style.BRIGHT}  Absolute gain: {r2_absolute_gain:+.2f} percentage points")
            else:
                print(f"{Fore.RED}  R²: {r2_improvement:+.3f}% ({baseline_r2*100:.2f}% → {enhanced_r2*100:.2f}%)")

            if rmse_improvement > 0 or r2_improvement > 0:
                print(f"\n{Fore.GREEN + Style.BRIGHT}✅ ENHANCEMENT SUCCESSFUL! New features improved performance.")
            else:
                print(f"\n{Fore.YELLOW}⚠ No improvement. Baseline remains best model.")

            logging.info(f"Comparison - Baseline RMSE: {baseline_rmse:.6f}, Enhanced: {enhanced_rmse:.6f}, Improvement: {rmse_improvement:+.3f}%")

        except Exception as e:
            print(f"{Fore.YELLOW}⚠ Could not compare with baseline: {e}")
            logging.warning(f"Baseline comparison failed: {e}")

        return self


def main():
    print(f"\n{Fore.MAGENTA + Style.BRIGHT}{'='*80}")
    print(f"{Fore.MAGENTA + Style.BRIGHT}🚀 ENHANCED V2: BASELINE + TOP 10 RULE-BASED FEATURES 🚀")
    print(f"{Fore.MAGENTA + Style.BRIGHT}{'='*80}\n")
    logging.info("="*80)
    logging.info("ENHANCED V2 MODEL TRAINING STARTED")
    logging.info("="*80)

    model = EnhancedAccidentPredictorV2()

    try:
        model.load_data() \
             .engineer_features() \
             .train_ensemble() \
             .generate_submission() \
             .save_results() \
             .compare_with_baseline()

        print(f"\n{Fore.GREEN + Style.BRIGHT}{'='*80}")
        print(f"{Fore.GREEN + Style.BRIGHT}✅ ENHANCED V2 MODEL TRAINING COMPLETED!")
        print(f"{Fore.GREEN + Style.BRIGHT}{'='*80}")

        print(f"\n{Fore.CYAN}Top 10 Advanced Features Added:")
        print(f"{Fore.CYAN}  1. Stopping Distance (physics-based)")
        print(f"{Fore.CYAN}  2. Visibility Risk Score (weather×time×curve)")
        print(f"{Fore.CYAN}  3. Weather-Speed Danger (exponential)")
        print(f"{Fore.CYAN}  4. Accident Blackspot Flag")
        print(f"{Fore.CYAN}  5. Kinetic Energy (speed²)")
        print(f"{Fore.CYAN}  6. Triple Danger Interaction")
        print(f"{Fore.CYAN}  7. Slippery Curve")
        print(f"{Fore.CYAN}  8. Road Capacity Stress")
        print(f"{Fore.CYAN}  9. Extreme Value Flags")
        print(f"{Fore.CYAN}  10. Conditional Probability Encodings")

        print(f"\n{Fore.YELLOW}📁 Output Files:")
        print(f"{Fore.YELLOW}  • submission_enhanced_v2.csv")
        print(f"{Fore.YELLOW}  • results/enhanced_v2_results.json")
        print(f"{Fore.YELLOW}  • logs/enhanced_v2_model.log")

        logging.info("="*80)
        logging.info("ENHANCED V2 MODEL TRAINING COMPLETED SUCCESSFULLY")
        logging.info("="*80)

    except Exception as e:
        print(f"\n{Fore.RED + Style.BRIGHT}❌ ERROR: {e}")
        logging.error(f"Training failed: {e}", exc_info=True)
        raise


if __name__ == "__main__":
    main()
