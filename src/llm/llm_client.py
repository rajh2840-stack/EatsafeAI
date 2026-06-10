import os
import logging
from typing import Dict, List, Optional
from openai import OpenAI

logger = logging.getLogger(__name__)


class LLMIntegration:
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.client = None
        if self.api_key:
            try:
                self.client = OpenAI(api_key=self.api_key)
            except Exception as e:
                logger.warning(f"Failed to initialize OpenAI client: {e}")

    def is_available(self) -> bool:
        return self.client is not None

    def generate_health_insight(self, product_name: str, nutrients: Dict,
                                health_score: float, classification: str) -> str:
        if not self.is_available():
            return self._fallback_insight(product_name, nutrients, health_score, classification)

        prompt = self._build_insight_prompt(product_name, nutrients, health_score, classification)

        try:
            response = self.client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": "You are a nutrition and health expert assistant."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=300,
                temperature=0.7
            )
            return response.choices[0].message.content
        except Exception as e:
            logger.error(f"LLM API error: {e}")
            return self._fallback_insight(product_name, nutrients, health_score, classification)

    def suggest_alternatives(self, product_name: str, classification: str,
                            concerns: List[str]) -> List[str]:
        if not self.is_available():
            return self._fallback_alternatives(classification)

        prompt = f"""Suggest 3 healthier alternatives to {product_name} that would address:
{chr(10).join(f'- {c}' for c in concerns)}

Classification: {classification}

Provide 3 specific alternative food categories or product types that would be healthier choices."""

        try:
            response = self.client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": "You are a nutrition expert helping people make healthier food choices."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=200,
                temperature=0.7
            )
            suggestions = response.choices[0].message.content
            return [s.strip() for s in suggestions.split('\n') if s.strip()]
        except Exception as e:
            logger.error(f"LLM API error: {e}")
            return self._fallback_alternatives(classification)

    def generate_dietary_advice(self, classification: str, nutrients: Dict,
                                daily_values: Dict) -> str:
        if not self.is_available():
            return self._fallback_dietary_advice(classification)

        prompt = f"""Provide brief dietary advice based on:
- Classification: {classification}
- Key nutrients: {nutrients}

Keep it concise, practical, and actionable. Max 3 sentences."""

        try:
            response = self.client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": "You are a certified nutritionist providing practical dietary guidance."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=150,
                temperature=0.7
            )
            return response.choices[0].message.content
        except Exception as e:
            logger.error(f"LLM API error: {e}")
            return self._fallback_dietary_advice(classification)

    def _build_insight_prompt(self, product_name: str, nutrients: Dict,
                             health_score: float, classification: str) -> str:
        return f"""Analyze this food product and provide a brief health insight:

Product: {product_name}
Health Score: {health_score}/100
Classification: {classification}

Nutritional Information:
{chr(10).join(f'- {k}: {v}' for k, v in nutrients.items())}

Provide a brief (2-3 sentences) human-readable health insight about this product."""

    def _fallback_insight(self, product_name: str, nutrients: Dict, health_score: float,
                         classification: str) -> str:
        # Professional rule-based insight generation
        name = product_name or "This product"
        
        # Analyze key nutrients for professional commentary
        sugar = nutrients.get('sugar', 0)
        sodium = nutrients.get('sodium', 0)
        fiber = nutrients.get('fiber', 0)
        protein = nutrients.get('protein', 0)
        
        positives = []
        if fiber > 3: positives.append("high dietary fiber")
        if protein > 10: positives.append("significant protein content")
        
        negatives = []
        if sugar > 15: negatives.append("elevated sugar levels")
        if sodium > 600: negatives.append("high sodium concentration")
        
        insight = f"**EatSafe AI Analysis for {name}:** "
        
        if classification == "Healthy":
            insight += f"This product demonstrates a superior nutritional profile with a health score of **{health_score}/100**. "
            if positives:
                insight += f"The {' and '.join(positives)} make it an excellent choice for a balanced diet. "
            insight += "It is highly recommended as a staple in a health-conscious lifestyle."
            
        elif classification == "Moderate":
            insight += f"Nutritional evaluation indicates a moderate health profile with a score of **{health_score}/100**. "
            if negatives and positives:
                insight += f"While it offers {positives[0] if positives else 'some nutrients'}, the {negatives[0]} suggests it should be consumed in moderation. "
            elif negatives:
                insight += f"The {negatives[0]} is a point of consideration for regular consumption. "
            insight += "Consider balancing this with nutrient-dense whole foods."
            
        else:
            insight += f"Comprehensive analysis identifies significant nutritional concerns, resulting in a health score of **{health_score}/100**. "
            if negatives:
                insight += f"The {' and '.join(negatives)} exceed recommended daily intake guidelines. "
            insight += "Reducing consumption or substituting with a whole-grain alternative is advised for optimal metabolic health."
            
        return insight

    def _fallback_alternatives(self, classification: str) -> List[str]:
        if classification == "Unhealthy":
            return [
                "Consider switching to whole grain alternatives",
                "Look for products with lower sodium and sugar content",
                "Try fresh fruits or vegetables as snacks instead"
            ]
        elif classification == "Moderate":
            return [
                "Compare nutrition labels when shopping",
                "Look for reduced-sugar or low-sodium versions",
                "Consider homemade alternatives with better ingredients"
            ]
        else:
            return [
                "Continue making healthy choices",
                "Maintain variety in your diet",
                "Pair with other nutritious foods"
            ]

    def _fallback_dietary_advice(self, classification: str) -> str:
        if classification == "Healthy":
            return "This product fits well into a healthy diet. Continue making similar choices and maintain a balanced approach to nutrition."
        elif classification == "Moderate":
            return "This product can be enjoyed occasionally. Balance it with plenty of vegetables, fruits, and whole grains throughout your day."
        else:
            return "Limit this product in your diet. Focus on whole foods like fruits, vegetables, lean proteins, and whole grains for better health."


class MockLLMIntegration:
    def is_available(self) -> bool:
        return False

    def generate_health_insight(self, product_name: str, nutrients: Dict,
                                health_score: float, classification: str) -> str:
        return f"{product_name} has a health score of {health_score} and is classified as {classification}."

    def suggest_alternatives(self, product_name: str, classification: str,
                            concerns: List[str]) -> List[str]:
        return ["Consider whole grain options", "Look for low-sodium alternatives", "Choose products with higher fiber content"]

    def generate_dietary_advice(self, classification: str, nutrients: Dict,
                                daily_values: Dict) -> str:
        return "Maintain a balanced diet with variety. Consider consulting a nutritionist for personalized advice."
