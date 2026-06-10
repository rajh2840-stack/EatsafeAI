import numpy as np
import pandas as pd
import logging
from typing import Dict, List, Tuple, Optional
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, accuracy_score, f1_score
import pickle
import os

logger = logging.getLogger(__name__)


class NutritionFeatureExtractor:
    def __init__(self):
        self.base_nutrients = [
            'calories', 'protein', 'total_fat', 'saturated_fat', 'trans_fat',
            'sodium', 'cholesterol', 'carbohydrates', 'fiber', 'sugar'
        ]
        self.ratio_features = ['fiber_protein_ratio', 'sugar_calorie_ratio', 'sodium_protein_ratio']

    def extract_features(self, nutrients: Dict[str, float]) -> np.ndarray:
        feature_vector = []
        # Add base nutrients
        for nutrient in self.base_nutrients:
            value = nutrients.get(nutrient, 0.0)
            if value is None: value = 0.0
            feature_vector.append(value)

        # Add calculated ratios
        fiber = nutrients.get('fiber', 0.0) or 0.0
        protein = nutrients.get('protein', 0.0) or 0.0
        sugar = nutrients.get('sugar', 0.0) or 0.0
        calories = nutrients.get('calories', 0.0) or 0.0
        sodium = nutrients.get('sodium', 0.0) or 0.0

        fiber_protein_ratio = (fiber / max(protein, 0.1))
        sugar_calorie_ratio = (sugar / max(calories, 1.0))
        sodium_protein_ratio = (sodium / max(protein, 0.1))

        feature_vector.extend([fiber_protein_ratio, sugar_calorie_ratio, sodium_protein_ratio])

        return np.array(feature_vector)

    def get_feature_names(self) -> List[str]:
        return self.base_nutrients + self.ratio_features


class HealthClassifier:
    def __init__(self):
        self.feature_extractor = NutritionFeatureExtractor()
        self.scaler = StandardScaler()
        self.model = None
        self.label_encoder = LabelEncoder()
        self.classes = ['Unhealthy', 'Moderate', 'Healthy']
        self.is_trained = False

    def create_synthetic_dataset(self, n_samples: int = 1000) -> Tuple[np.ndarray, np.ndarray]:
        np.random.seed(42)
        X = []
        y = []

        for _ in range(n_samples // 3):
            calories = np.random.randint(150, 400)
            protein = np.random.uniform(5, 25)
            total_fat = np.random.uniform(5, 25)
            sat_fat = np.random.uniform(2, 15)
            trans_fat = np.random.uniform(0, 2)
            sodium = np.random.uniform(500, 1500)
            cholesterol = np.random.uniform(20, 100)
            carbs = np.random.uniform(20, 50)
            fiber = np.random.uniform(2, 8)
            sugar = np.random.uniform(10, 30)

            # Calculate ratios
            fiber_protein_ratio = (fiber / max(protein, 0.1))
            sugar_calorie_ratio = (sugar / max(calories, 1))
            sodium_protein_ratio = (sodium / max(protein, 0.1))

            X.append([calories, protein, total_fat, sat_fat, trans_fat, sodium,
                     cholesterol, carbs, fiber, sugar,
                     fiber_protein_ratio, sugar_calorie_ratio, sodium_protein_ratio])

            if sugar > 20 or sodium > 1000 or sat_fat > 10:
                y.append('Unhealthy')
            elif sugar < 10 and sodium < 500 and sat_fat < 5 and fiber > 5:
                y.append('Healthy')
            else:
                y.append('Moderate')

        for _ in range(n_samples // 3, 2 * n_samples // 3):
            calories = np.random.randint(50, 150)
            protein = np.random.uniform(10, 30)
            total_fat = np.random.uniform(1, 10)
            sat_fat = np.random.uniform(0, 5)
            trans_fat = np.random.uniform(0, 0.5)
            sodium = np.random.uniform(100, 500)
            cholesterol = np.random.uniform(5, 50)
            carbs = np.random.uniform(5, 30)
            fiber = np.random.uniform(3, 12)
            sugar = np.random.uniform(1, 15)

            # Calculate ratios
            fiber_protein_ratio = (fiber / max(protein, 0.1))
            sugar_calorie_ratio = (sugar / max(calories, 1))
            sodium_protein_ratio = (sodium / max(protein, 0.1))

            X.append([calories, protein, total_fat, sat_fat, trans_fat, sodium,
                     cholesterol, carbs, fiber, sugar,
                     fiber_protein_ratio, sugar_calorie_ratio, sodium_protein_ratio])
            y.append('Healthy')

        for _ in range(2 * n_samples // 3, n_samples):
            calories = np.random.randint(200, 500)
            protein = np.random.uniform(2, 15)
            total_fat = np.random.uniform(10, 35)
            sat_fat = np.random.uniform(5, 20)
            trans_fat = np.random.uniform(0.5, 3)
            sodium = np.random.uniform(300, 1200)
            cholesterol = np.random.uniform(10, 80)
            carbs = np.random.uniform(25, 60)
            fiber = np.random.uniform(1, 5)
            sugar = np.random.uniform(5, 25)

            # Calculate ratios
            fiber_protein_ratio = (fiber / max(protein, 0.1))
            sugar_calorie_ratio = (sugar / max(calories, 1))
            sodium_protein_ratio = (sodium / max(protein, 0.1))

            X.append([calories, protein, total_fat, sat_fat, trans_fat, sodium,
                     cholesterol, carbs, fiber, sugar,
                     fiber_protein_ratio, sugar_calorie_ratio, sodium_protein_ratio])
            y.append('Moderate' if np.random.random() > 0.3 else 'Unhealthy')

        return np.array(X), np.array(y)

    def train(self, X: Optional[np.ndarray] = None, y: Optional[np.ndarray] = None) -> Dict:
        if X is None or y is None:
            logger.info("Creating synthetic dataset for training...")
            X, y = self.create_synthetic_dataset(n_samples=1500)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        self.model = GradientBoostingClassifier(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            random_state=42
        )
        self.model.fit(X_train_scaled, y_train)

        y_pred = self.model.predict(X_test_scaled)

        accuracy = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average='weighted')

        cv_scores = cross_val_score(self.model, X_train_scaled, y_train, cv=5)

        self.is_trained = True

        return {
            'accuracy': accuracy,
            'f1_score': f1,
            'cv_scores': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'classification_report': classification_report(y_test, y_pred)
        }

    def predict(self, nutrients: Dict[str, float]) -> Tuple[str, float, Dict[str, float]]:
        if not self.is_trained:
            self.train()

        features = self.feature_extractor.extract_features(nutrients)
        features_scaled = self.scaler.transform(features.reshape(1, -1))

        prediction = self.model.predict(features_scaled)[0]
        probabilities = self.model.predict_proba(features_scaled)[0]

        prob_dict = {
            cls: float(prob)
            for cls, prob in zip(self.model.classes_, probabilities)
        }

        return prediction, probabilities.max(), prob_dict

    def save_model(self, path: str):
        if not self.is_trained:
            self.train()
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'classes': self.classes
        }
        with open(path, 'wb') as f:
            pickle.dump(model_data, f)
        logger.info(f"Model saved to {path}")

    def load_model(self, path: str):
        with open(path, 'rb') as f:
            model_data = pickle.load(f)
        self.model = model_data['model']
        self.scaler = model_data['scaler']
        self.classes = model_data['classes']
        self.is_trained = True
        logger.info(f"Model loaded from {path}")
