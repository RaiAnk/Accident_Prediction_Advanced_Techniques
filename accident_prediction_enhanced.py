"""
Enhanced Road Accident Risk Prediction Pipeline
Improvements: Advanced features, Stacking, Optimized hyperparameters
"""

# Fix encoding for Windows console
import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, KFold
from sklearn.preprocessing import LabelEncoder, StandardScaler, PolynomialFeatures
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostRegressor
import warnings
import json
import os
from datetime import datetime
import joblib

warnings.filterwarnings('ignore')

os.makedirs('images', exist_ok=True)
os.makedirs('models', exist_ok=True)
os.makedirs('results', exist_ok=True)

class EnhancedAccidentPredictor:
    def __init__(self):
        self.results = {}
        self.models = {}
        self.encoders = {}
        self.scaler = StandardScaler()

    def load_data(self):
        print("="*70)
        print("ENHANCED ROAD ACCIDENT RISK PREDICTION PIPELINE")
        print("="*70)
        print("\nLoading datasets...")
        self.train_df = pd.read_csv('train.csv')
        self.test_df = pd.read_csv('test.csv')

        print(f"Train shape: {self.train_df.shape}")
        print(f"Test shape: {self.test_df.shape}")

        self.X_train_raw = self.train_df.drop(['id', 'accident_risk'], axis=1)
        self.y_train = self.train_df['accident_risk']
        self.X_test_raw = self.test_df.drop(['id'], axis=1)
        self.test_ids = self.test_df['id']

        return self

    def advanced_feature_engineering(self):
        print("\n" + "="*70)
        print("ADVANCED FEATURE ENGINEERING")
        print("="*70)

        X_train = self.X_train_raw.copy()
        X_test = self.X_test_raw.copy()

        for df in [X_train, X_test]:
            # Original engineered features
            df['accident_density'] = df['num_reported_accidents'] / (df['num_lanes'] + 1)
            df['weather_lighting'] = df['weather'].astype(str) + '_' + df['lighting'].astype(str)
            df['is_night'] = (df['time_of_day'] == 'night').astype(int)
            df['is_rush_hour'] = ((df['time_of_day'] == 'morning') | (df['time_of_day'] == 'evening')).astype(int)
            df['road_complexity'] = df['curvature'] * df['speed_limit'] / (df['num_lanes'] + 1)
            df['high_risk_weather'] = df['weather'].isin(['foggy', 'snowy', 'rainy']).astype(int)
            df['special_day'] = ((df['holiday'] == True) | (df['school_season'] == True)).astype(int)
            df['speed_curve_risk'] = df['speed_limit'] * df['curvature']
            df['low_visibility'] = ((df['lighting'] == 'night') | (df['lighting'] == 'dim') |
                                    (df['weather'] == 'foggy')).astype(int)

            # NEW: Polynomial features (speed², curvature²)
            df['speed_squared'] = df['speed_limit'] ** 2
            df['curvature_squared'] = df['curvature'] ** 2
            df['lanes_squared'] = df['num_lanes'] ** 2

            # NEW: Advanced 3-way interactions
            df['speed_curve_lanes'] = df['speed_limit'] * df['curvature'] * df['num_lanes']
            df['accidents_speed_curve'] = df['num_reported_accidents'] * df['speed_limit'] * df['curvature']
            df['weather_time_speed'] = (df['high_risk_weather'] * df['is_night'] * df['speed_limit'])

            # NEW: Time-based aggregations
            time_risk_map = {'morning': 0.4, 'afternoon': 0.3, 'evening': 0.5, 'night': 0.6}
            df['time_risk_score'] = df['time_of_day'].map(time_risk_map)

            weather_risk_map = {'clear': 0.2, 'rainy': 0.5, 'foggy': 0.8, 'snowy': 0.7}
            df['weather_risk_score'] = df['weather'].map(weather_risk_map)

            lighting_risk_map = {'daylight': 0.2, 'dim': 0.5, 'night': 0.7}
            df['lighting_risk_score'] = df['lighting'].map(lighting_risk_map)

            # Combined risk score
            df['combined_risk_score'] = (df['time_risk_score'] * 0.3 +
                                         df['weather_risk_score'] * 0.4 +
                                         df['lighting_risk_score'] * 0.3)

            # NEW: Ratio features
            df['accidents_per_lane'] = df['num_reported_accidents'] / (df['num_lanes'] + 0.1)
            df['speed_per_curve'] = df['speed_limit'] / (df['curvature'] + 0.01)

            # NEW: Log transformations (handle skewness)
            df['log_speed'] = np.log1p(df['speed_limit'])
            df['log_accidents'] = np.log1p(df['num_reported_accidents'])

            # Binned features
            df['curvature_level'] = pd.cut(df['curvature'], bins=[0, 0.3, 0.6, 1.0],
                                           labels=['low', 'medium', 'high'])
            df['speed_category'] = pd.cut(df['speed_limit'], bins=[0, 30, 50, 100],
                                          labels=['slow', 'moderate', 'fast'])

        print(f"Original features: {self.X_train_raw.shape[1]}")
        print(f"Enhanced features: {X_train.shape[1]}")
        print(f"NEW features added: {X_train.shape[1] - self.X_train_raw.shape[1]}")

        self.X_train_fe = X_train
        self.X_test_fe = X_test

        return self

    def create_fuzzy_features(self):
        print("\nApplying Fuzzy Logic features...")

        def compute_fuzzy_risk(df):
            speed = df['speed_limit'].values
            curve = df['curvature'].values
            accidents = df['num_reported_accidents'].values

            fuzzy_risk = np.full(len(df), 0.5)

            # Enhanced fuzzy rules
            mask1 = (speed < 40) & (curve < 0.3) & (accidents < 3)
            fuzzy_risk[mask1] = 0.15

            mask2 = (speed > 60) & (curve > 0.7)
            fuzzy_risk[mask2] = 0.85

            mask3 = (accidents > 7)
            fuzzy_risk[mask3] = 0.95

            mask4 = (speed > 60) & (accidents > 2)
            fuzzy_risk[mask4] = 0.75

            mask5 = ((speed >= 30) & (speed <= 70) & (curve >= 0.2) & (curve <= 0.8))
            fuzzy_risk[mask5] = 0.45

            return fuzzy_risk

        self.X_train_fe['fuzzy_risk'] = compute_fuzzy_risk(self.X_train_fe)
        self.X_test_fe['fuzzy_risk'] = compute_fuzzy_risk(self.X_test_fe)

        print(f"✓ Fuzzy features added. Total features: {self.X_train_fe.shape[1]}")
        return self

    def encode_features(self):
        print("\n" + "="*70)
        print("ENCODING FEATURES")
        print("="*70)

        X_train = self.X_train_fe.copy()
        X_test = self.X_test_fe.copy()

        categorical_cols = X_train.select_dtypes(include=['object', 'bool', 'category']).columns.tolist()

        print(f"Encoding {len(categorical_cols)} categorical features...")

        for col in categorical_cols:
            le = LabelEncoder()
            X_train[col] = le.fit_transform(X_train[col].astype(str))
            X_test[col] = le.transform(X_test[col].astype(str))
            self.encoders[col] = le

        self.X_train_encoded = X_train
        self.X_test_encoded = X_test

        print(f"✓ Final shape: {X_train.shape}")
        return self

    def train_optimized_xgboost(self):
        print("\n" + "="*70)
        print("TRAINING OPTIMIZED XGBOOST")
        print("="*70)

        X_train, X_val, y_train, y_val = train_test_split(
            self.X_train_encoded, self.y_train, test_size=0.2, random_state=42
        )

        # OPTIMIZED hyperparameters
        params = {
            'objective': 'reg:squarederror',
            'eval_metric': 'rmse',
            'learning_rate': 0.03,  # Lower for better convergence
            'max_depth': 8,  # Increased from 6
            'min_child_weight': 1,  # Decreased for more flexibility
            'subsample': 0.85,
            'colsample_bytree': 0.85,
            'reg_alpha': 0.3,
            'reg_lambda': 1.5,
            'random_state': 42,
            'n_jobs': -1
        }

        dtrain = xgb.DMatrix(X_train, label=y_train)
        dval = xgb.DMatrix(X_val, label=y_val)

        print("Training with 3000 iterations...")
        model = xgb.train(
            params,
            dtrain,
            num_boost_round=3000,  # Increased from 2000
            evals=[(dtrain, 'train'), (dval, 'val')],
            early_stopping_rounds=100,  # More patience
            verbose_eval=200
        )

        y_pred_val = model.predict(dval)
        val_rmse = np.sqrt(mean_squared_error(y_val, y_pred_val))
        val_mae = mean_absolute_error(y_val, y_pred_val)
        val_r2 = r2_score(y_val, y_pred_val)

        print(f"\n✓ Optimized XGBoost:")
        print(f"  Val RMSE: {val_rmse:.6f}")
        print(f"  Val MAE: {val_mae:.6f}")
        print(f"  Val R²: {val_r2:.6f}")

        self.models['xgboost'] = model
        self.results['xgboost'] = {'val_rmse': val_rmse, 'val_mae': val_mae, 'val_r2': val_r2}

        return self

    def train_optimized_lightgbm(self):
        print("\n" + "="*70)
        print("TRAINING OPTIMIZED LIGHTGBM")
        print("="*70)

        X_train, X_val, y_train, y_val = train_test_split(
            self.X_train_encoded, self.y_train, test_size=0.2, random_state=42
        )

        # OPTIMIZED hyperparameters
        params = {
            'objective': 'regression',
            'metric': 'rmse',
            'learning_rate': 0.03,
            'num_leaves': 50,  # Increased from 31
            'max_depth': 10,  # Increased from 8
            'min_child_samples': 15,
            'subsample': 0.85,
            'colsample_bytree': 0.85,
            'reg_alpha': 0.3,
            'reg_lambda': 1.5,
            'random_state': 42,
            'n_jobs': -1,
            'verbose': -1
        }

        train_data = lgb.Dataset(X_train, label=y_train)
        val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)

        print("Training with 3000 iterations...")
        model = lgb.train(
            params,
            train_data,
            num_boost_round=3000,
            valid_sets=[train_data, val_data],
            valid_names=['train', 'val'],
            callbacks=[
                lgb.early_stopping(stopping_rounds=100),
                lgb.log_evaluation(period=200)
            ]
        )

        y_pred_val = model.predict(X_val)
        val_rmse = np.sqrt(mean_squared_error(y_val, y_pred_val))
        val_mae = mean_absolute_error(y_val, y_pred_val)
        val_r2 = r2_score(y_val, y_pred_val)

        print(f"\n✓ Optimized LightGBM:")
        print(f"  Val RMSE: {val_rmse:.6f}")
        print(f"  Val MAE: {val_mae:.6f}")
        print(f"  Val R²: {val_r2:.6f}")

        self.models['lightgbm'] = model
        self.results['lightgbm'] = {'val_rmse': val_rmse, 'val_mae': val_mae, 'val_r2': val_r2}

        return self

    def train_optimized_catboost(self):
        print("\n" + "="*70)
        print("TRAINING OPTIMIZED CATBOOST")
        print("="*70)

        X_train, X_val, y_train, y_val = train_test_split(
            self.X_train_encoded, self.y_train, test_size=0.2, random_state=42
        )

        # OPTIMIZED hyperparameters
        model = CatBoostRegressor(
            iterations=3000,  # Increased
            learning_rate=0.03,
            depth=8,  # Increased from 6
            l2_leaf_reg=2,  # Reduced for more flexibility
            random_seed=42,
            verbose=200,
            early_stopping_rounds=100,
            eval_metric='RMSE'
        )

        print("Training optimized CatBoost...")
        model.fit(
            X_train, y_train,
            eval_set=(X_val, y_val),
            verbose=200
        )

        y_pred_val = model.predict(X_val)
        val_rmse = np.sqrt(mean_squared_error(y_val, y_pred_val))
        val_mae = mean_absolute_error(y_val, y_pred_val)
        val_r2 = r2_score(y_val, y_pred_val)

        print(f"\n✓ Optimized CatBoost:")
        print(f"  Val RMSE: {val_rmse:.6f}")
        print(f"  Val MAE: {val_mae:.6f}")
        print(f"  Val R²: {val_r2:.6f}")

        self.models['catboost'] = model
        self.results['catboost'] = {'val_rmse': val_rmse, 'val_mae': val_mae, 'val_r2': val_r2}

        return self

    def create_stacking_ensemble(self):
        print("\n" + "="*70)
        print("CREATING STACKING META-LEARNER")
        print("="*70)

        # Split data for stacking
        X_train, X_val, y_train, y_val = train_test_split(
            self.X_train_encoded, self.y_train, test_size=0.2, random_state=42
        )

        # Further split training for base models
        X_base_train, X_meta_train, y_base_train, y_meta_train = train_test_split(
            X_train, y_train, test_size=0.3, random_state=42
        )

        print("Step 1: Training base models on subset...")

        # Train base models
        base_models = {}

        # XGBoost base
        dtrain = xgb.DMatrix(X_base_train, label=y_base_train)
        params = {'objective': 'reg:squarederror', 'learning_rate': 0.05, 'max_depth': 7,
                  'subsample': 0.8, 'colsample_bytree': 0.8, 'eval_metric': 'rmse'}
        base_models['xgb'] = xgb.train(params, dtrain, num_boost_round=500)

        # LightGBM base
        train_data = lgb.Dataset(X_base_train, label=y_base_train)
        params = {'objective': 'regression', 'learning_rate': 0.05, 'num_leaves': 40, 'verbose': -1}
        base_models['lgb'] = lgb.train(params, train_data, num_boost_round=500)

        # CatBoost base
        base_models['cat'] = CatBoostRegressor(iterations=500, learning_rate=0.05, depth=7, verbose=0)
        base_models['cat'].fit(X_base_train, y_base_train)

        print("Step 2: Generating meta-features...")

        # Generate meta-features for meta-training
        meta_train_features = np.column_stack([
            base_models['xgb'].predict(xgb.DMatrix(X_meta_train)),
            base_models['lgb'].predict(X_meta_train),
            base_models['cat'].predict(X_meta_train)
        ])

        # Meta-features for validation
        meta_val_features = np.column_stack([
            base_models['xgb'].predict(xgb.DMatrix(X_val)),
            base_models['lgb'].predict(X_val),
            base_models['cat'].predict(X_val)
        ])

        print("Step 3: Training meta-learner (Ridge Regression)...")

        # Train meta-learner
        meta_model = Ridge(alpha=1.0)
        meta_model.fit(meta_train_features, y_meta_train)

        # Predictions
        y_pred_val = meta_model.predict(meta_val_features)

        val_rmse = np.sqrt(mean_squared_error(y_val, y_pred_val))
        val_mae = mean_absolute_error(y_val, y_pred_val)
        val_r2 = r2_score(y_val, y_pred_val)

        print(f"\n✓ Stacking Meta-Learner:")
        print(f"  Val RMSE: {val_rmse:.6f}")
        print(f"  Val MAE: {val_mae:.6f}")
        print(f"  Val R²: {val_r2:.6f}")
        print(f"  Meta-model weights: {meta_model.coef_}")

        self.models['stacking_base'] = base_models
        self.models['stacking_meta'] = meta_model
        self.results['stacking'] = {'val_rmse': val_rmse, 'val_mae': val_mae, 'val_r2': val_r2}

        return self

    def compare_results(self):
        print("\n" + "="*70)
        print("FINAL PERFORMANCE COMPARISON")
        print("="*70)

        results_df = pd.DataFrame(self.results).T
        results_df = results_df.sort_values('val_rmse')

        print("\n" + results_df.to_string())

        # Find best model
        best_model = results_df['val_rmse'].idxmin()
        best_rmse = results_df.loc[best_model, 'val_rmse']
        best_r2 = results_df.loc[best_model, 'val_r2']

        print(f"\n🏆 BEST MODEL: {best_model.upper()}")
        print(f"   RMSE: {best_rmse:.6f}")
        print(f"   R²: {best_r2:.6f}")

        return self

    def generate_final_predictions(self):
        print("\n" + "="*70)
        print("GENERATING FINAL PREDICTIONS")
        print("="*70)

        # Use best performing model (likely stacking or optimized model)
        best_model_name = min(self.results.items(), key=lambda x: x[1]['val_rmse'])[0]

        print(f"Using {best_model_name.upper()} for final predictions...")

        if best_model_name == 'stacking':
            # Generate predictions using stacking
            base_predictions = np.column_stack([
                self.models['stacking_base']['xgb'].predict(xgb.DMatrix(self.X_test_encoded)),
                self.models['stacking_base']['lgb'].predict(self.X_test_encoded),
                self.models['stacking_base']['cat'].predict(self.X_test_encoded)
            ])
            predictions = self.models['stacking_meta'].predict(base_predictions)

        elif best_model_name == 'xgboost':
            dtest = xgb.DMatrix(self.X_test_encoded)
            predictions = self.models['xgboost'].predict(dtest)

        elif best_model_name == 'lightgbm':
            predictions = self.models['lightgbm'].predict(self.X_test_encoded)

        elif best_model_name == 'catboost':
            predictions = self.models['catboost'].predict(self.X_test_encoded)

        # Clip to valid range
        predictions = np.clip(predictions, 0, 1)

        # Create submission
        submission = pd.DataFrame({
            'id': self.test_ids,
            'accident_risk': predictions
        })

        submission.to_csv('submission_enhanced.csv', index=False)

        print(f"✓ Enhanced predictions saved to submission_enhanced.csv")
        print(f"  Total samples: {len(submission)}")
        print(f"  Prediction range: [{predictions.min():.4f}, {predictions.max():.4f}]")
        print(f"  Mean prediction: {predictions.mean():.4f}")

        # Save comparison
        comparison = {
            'best_model': best_model_name,
            'performance': self.results,
            'improvements': {
                'advanced_features': self.X_train_encoded.shape[1] - self.X_train_raw.shape[1],
                'polynomial_features': True,
                'stacking': True,
                'optimized_hyperparameters': True
            }
        }

        with open('results/enhanced_results.json', 'w') as f:
            json.dump(comparison, f, indent=4)

        return self

def main():
    predictor = EnhancedAccidentPredictor()

    predictor.load_data() \
             .advanced_feature_engineering() \
             .create_fuzzy_features() \
             .encode_features() \
             .train_optimized_xgboost() \
             .train_optimized_lightgbm() \
             .train_optimized_catboost() \
             .create_stacking_ensemble() \
             .compare_results() \
             .generate_final_predictions()

    print("\n" + "="*70)
    print("✅ ENHANCED PIPELINE COMPLETED!")
    print("="*70)
    print("\n📊 Key Improvements:")
    print("  ✓ Advanced polynomial features (speed², curvature²)")
    print("  ✓ 3-way interaction terms")
    print("  ✓ Time-based risk aggregations")
    print("  ✓ Optimized hyperparameters (depth 8, 3000 trees)")
    print("  ✓ Stacking meta-learner")
    print("\n📁 Output: submission_enhanced.csv")

if __name__ == "__main__":
    main()
