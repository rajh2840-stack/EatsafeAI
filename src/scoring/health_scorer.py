import numpy as np
import logging
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class NutrientWeight:
    name: str
    weight: float
    is_negative: bool
    threshold: float
    max_value: float


class HealthScorer:
    def __init__(self):
        self.weights = {
            'sugar': NutrientWeight('Sugar', -15, True, 25, 50),
            'sodium': NutrientWeight('Sodium', -10, True, 500, 2000),
            'saturated_fat': NutrientWeight('Saturated Fat', -15, True, 5, 20),
            'trans_fat': NutrientWeight('Trans Fat', -20, True, 0, 5),
            'total_fat': NutrientWeight('Total Fat', -5, True, 20, 50),
            'cholesterol': NutrientWeight('Cholesterol', -8, True, 100, 300),
            'calories': NutrientWeight('Calories', -3, True, 200, 500),
            'protein': NutrientWeight('Protein', 12, False, 10, 30),
            'fiber': NutrientWeight('Fiber', 15, False, 3, 10),
            'vitamin_d': NutrientWeight('Vitamin D', 5, False, 2, 10),
            'calcium': NutrientWeight('Calcium', 5, False, 100, 500),
            'iron': NutrientWeight('Iron', 5, False, 4, 15),
            'potassium': NutrientWeight('Potassium', 5, False, 200, 1000),
            'carbohydrates': NutrientWeight('Carbohydrates', 2, False, 50, 150),
        }

    def calculate_base_score(self, nutrients: Dict[str, float]) -> float:
        score = 50.0

        for nutrient_key, nutrient_info in self.weights.items():
            value = nutrients.get(nutrient_key, 0.0)
            if value is None:
                value = 0.0

            if nutrient_info.is_negative:
                if value > nutrient_info.threshold:
                    excess = (value - nutrient_info.threshold) / nutrient_info.max_value
                    penalty = nutrient_info.weight * min(excess, 1.0)
                    score += penalty
                else:
                    score += nutrient_info.weight * 0.2
            else:
                if value >= nutrient_info.threshold:
                    contribution = nutrient_info.weight * min(value / nutrient_info.max_value, 1.0)
                    score += contribution
                else:
                    score += nutrient_info.weight * (value / nutrient_info.threshold) * 0.5

        return max(0.0, min(100.0, score))

    def get_score_breakdown(self, nutrients: Dict[str, float]) -> Dict[str, Dict]:
        breakdown = {}

        for nutrient_key, nutrient_info in self.weights.items():
            value = nutrients.get(nutrient_key, 0.0)
            if value is None:
                value = 0.0

            if nutrient_info.is_negative:
                if value > nutrient_info.threshold:
                    excess = (value - nutrient_info.threshold) / nutrient_info.max_value
                    contribution = nutrient_info.weight * min(excess, 1.0)
                else:
                    contribution = nutrient_info.weight * 0.2
            else:
                if value >= nutrient_info.threshold:
                    contribution = nutrient_info.weight * min(value / nutrient_info.max_value, 1.0)
                else:
                    contribution = nutrient_info.weight * (value / nutrient_info.threshold) * 0.5

            breakdown[nutrient_key] = {
                'value': value,
                'threshold': nutrient_info.threshold,
                'contribution': round(contribution, 2),
                'is_negative': nutrient_info.is_negative,
                'status': 'good' if (contribution > 0 and not nutrient_info.is_negative) or
                               (contribution > 0 and nutrient_info.is_negative and value < nutrient_info.threshold)
                               else 'concern' if nutrient_info.is_negative and value > nutrient_info.threshold
                               else 'moderate'
            }

        return breakdown

    def classify_health(self, score: float) -> str:
        if score >= 70:
            return "Healthy"
        elif score >= 40:
            return "Moderate"
        else:
            return "Unhealthy"

    def get_explanation(self, nutrients: Dict[str, float], score: float,
                        classification: str, breakdown: Dict) -> List[str]:
        explanations = []

        explanations.append(f"Overall Health Score: {score:.1f}/100 - Classified as {classification}")

        concerns = []
        positives = []

        for nutrient_key, details in breakdown.items():
            if details['status'] == 'concern':
                if nutrient_key == 'sugar':
                    concerns.append(f"High sugar content ({details['value']}g) exceeds recommended limit")
                elif nutrient_key == 'sodium':
                    concerns.append(f"High sodium content ({details['value']}mg) may contribute to health issues")
                elif nutrient_key == 'saturated_fat':
                    concerns.append(f"High saturated fat ({details['value']}g) should be limited")
                elif nutrient_key == 'trans_fat':
                    concerns.append(f"Contains trans fat ({details['value']}g) which is harmful to health")
                elif nutrient_key == 'total_fat':
                    concerns.append(f"High total fat content ({details['value']}g)")
                elif nutrient_key == 'cholesterol':
                    concerns.append(f"High cholesterol ({details['value']}mg)")
                elif nutrient_key == 'calories':
                    concerns.append(f"High calorie content ({details['value']})")
            elif details['status'] == 'good':
                if nutrient_key == 'protein':
                    positives.append(f"Good protein content ({details['value']}g)")
                elif nutrient_key == 'fiber':
                    positives.append(f"Good dietary fiber ({details['value']}g)")
                elif nutrient_key == 'vitamin_d':
                    positives.append(f"Contains Vitamin D ({details['value']}mcg)")
                elif nutrient_key == 'calcium':
                    positives.append(f"Good calcium source ({details['value']}mg)")
                elif nutrient_key == 'iron':
                    positives.append(f"Contains iron ({details['value']}mg)")
                elif nutrient_key == 'potassium':
                    positives.append(f"Contains potassium ({details['value']}mg)")

        if concerns:
            explanations.append("\nConcerns:")
            for concern in concerns[:3]:
                explanations.append(f"  - {concern}")

        if positives:
            explanations.append("\nPositives:")
            for positive in positives[:3]:
                explanations.append(f"  - {positive}")

        return explanations

    def calculate_health_score(self, nutrients: Dict[str, float]) -> Dict:
        base_score = self.calculate_base_score(nutrients)
        classification = self.classify_health(base_score)
        breakdown = self.get_score_breakdown(nutrients)
        explanation = self.get_explanation(nutrients, base_score, classification, breakdown)

        return {
            'health_score': round(base_score, 1),
            'classification': classification,
            'breakdown': breakdown,
            'explanation': explanation
        }


class RecommendationEngine:
    def __init__(self):
        self.alternatives = {
            'sugar': {
                'high': 'Consider products with no added sugar or sugar substitutes like stevia',
                'moderate': 'Look for products with reduced sugar content'
            },
            'sodium': {
                'high': 'Choose low-sodium or no-salt-added versions',
                'moderate': 'Consider products with reduced sodium levels'
            },
            'saturated_fat': {
                'high': 'Switch to products with unsaturated fats or plant-based alternatives',
                'moderate': 'Look for products with lower saturated fat content'
            },
            'trans_fat': {
                'high': 'Avoid products with partially hydrogenated oils',
                'moderate': 'Choose products with no trans fats listed'
            },
            'total_fat': {
                'high': 'Consider low-fat or fat-free alternatives',
                'moderate': 'Look for reduced-fat options'
            }
        }

        self.general_recommendations = {
            'Healthy': [
                "This product has a good nutritional profile",
                "Consider incorporating it into a balanced diet",
                "Pair with a variety of fruits and vegetables for optimal nutrition"
            ],
            'Moderate': [
                "This product can be consumed in moderation",
                "Be mindful of portion sizes",
                "Balance with healthier choices throughout the day"
            ],
            'Unhealthy': [
                "Consider limiting consumption of this product",
                "Look for healthier alternatives",
                "Check for similar products with better nutritional profiles"
            ]
        }

    def get_nutrient_recommendations(self, breakdown: Dict[str, Dict]) -> List[str]:
        recommendations = []

        for nutrient_key, details in breakdown.items():
            if details['status'] == 'concern' and nutrient_key in self.alternatives:
                level = 'high' if abs(details['contribution']) > 10 else 'moderate'
                rec = self.alternatives[nutrient_key][level]
                recommendations.append(rec)

        return recommendations[:5]

    def get_general_recommendations(self, classification: str) -> List[str]:
        return self.general_recommendations.get(classification, [])

    def generate_recommendations(self, classification: str, breakdown: Dict[str, Dict]) -> Dict:
        return {
            'nutrient_specific': self.get_nutrient_recommendations(breakdown),
            'general': self.get_general_recommendations(classification)
        }
