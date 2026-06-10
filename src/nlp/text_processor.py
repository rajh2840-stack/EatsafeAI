import re
import logging
from typing import List, Dict, Set, Tuple
from collections import Counter

logger = logging.getLogger(__name__)

try:
    import nltk
    from nltk.corpus import stopwords
    _nltk_available = True
    # Ensure necessary NLTK data is downloaded
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        nltk.download('punkt', quiet=True)
    try:
        nltk.data.find('corpora/stopwords')
    except LookupError:
        nltk.download('stopwords', quiet=True)
except Exception:
    _nltk_available = False
    logger.warning("NLTK not available, using basic tokenization")


class TextPreprocessor:
    def __init__(self):
        self.stopwords = set()
        if _nltk_available:
            try:
                self.stopwords = set(stopwords.words('english'))
            except Exception as e:
                logger.warning(f"Could not load stopwords: {e}")

    def clean_text(self, text: str) -> str:
        text = text.lower()
        text = re.sub(r'[^\w\s]', ' ', text)
        text = re.sub(r'\s+', ' ', text)
        return text.strip()

    def tokenize(self, text: str) -> List[str]:
        if _nltk_available:
            try:
                return nltk.word_tokenize(text)
            except Exception:
                pass
        return text.split()

    def remove_stopwords(self, tokens: List[str]) -> List[str]:
        if not self.stopwords:
            return [t for t in tokens if len(t) > 2]
        return [t for t in tokens if t not in self.stopwords and len(t) > 2]

    def preprocess(self, text: str) -> List[str]:
        cleaned = self.clean_text(text)
        tokens = self.tokenize(cleaned)
        return self.remove_stopwords(tokens)


class NGramAnalyzer:
    def __init__(self):
        self.preprocessor = TextPreprocessor()

    def get_unigrams(self, text: str) -> List[str]:
        tokens = self.preprocessor.preprocess(text)
        return tokens

    def get_bigrams(self, text: str) -> List[Tuple[str, str]]:
        tokens = self.preprocessor.preprocess(text)
        return [(tokens[i], tokens[i+1]) for i in range(len(tokens)-1)]

    def get_trigrams(self, text: str) -> List[Tuple[str, str, str]]:
        tokens = self.preprocessor.preprocess(text)
        return [(tokens[i], tokens[i+1], tokens[i+2]) for i in range(len(tokens)-2)]

    def extract_nutrient_phrases(self, text: str) -> Dict[str, List[str]]:
        phrases = {
            'unigrams': self.get_unigrams(text),
            'bigrams': [' '.join(bg) for bg in self.get_bigrams(text)],
            'trigrams': [' '.join(tg) for tg in self.get_trigrams(text)]
        }
        return phrases


class IngredientParser:
    def __init__(self):
        self.additive_patterns = [
            r'e\d+',
            r'ci\s*\d+',
            r'\d+\s*mg',
        ]
        self.harmful_ingredients = {
            'sodium nitrate', 'sodium nitrite', 'msg', 'monosodium glutamate',
            'high fructose corn syrup', 'aspartame', 'sucralose', 'saccharin',
            'bha', 'bht', 'tbhq', 'partially hydrogenated', 'artificial colors',
            'artificial flavors', 'artificial sweeteners', 'corn syrup',
            'sodium benzoate', 'potassium sorbate', 'sulfur dioxide',
        }
        self.healthy_ingredients = {
            'whole grain', 'whole wheat', 'organic', 'natural', 'real',
            'no artificial', 'non-gmo', 'gluten-free', 'low sodium',
            'low sugar', 'no added sugar', 'high fiber', 'high protein',
        }

    def parse_ingredients_list(self, text: str) -> List[str]:
        text_lower = text.lower()
        ingredients_section = re.search(
            r'ingredients[:\s]*(.*?)(?:\n|$|nutrition|contains)',
            text_lower,
            re.DOTALL
        )
        if ingredients_section:
            ingredient_text = ingredients_section.group(1)
            items = re.split(r'[,;](?:\s*and\s*)?', ingredient_text)
            return [item.strip() for item in items if item.strip()]
        return []

    def identify_harmful(self, ingredients: List[str]) -> List[str]:
        harmful = []
        for ing in ingredients:
            ing_lower = ing.lower()
            for harmful_pattern in self.harmful_ingredients:
                if harmful_pattern in ing_lower:
                    harmful.append(ing)
                    break
        return harmful

    def identify_healthy(self, ingredients: List[str]) -> List[str]:
        healthy = []
        for ing in ingredients:
            ing_lower = ing.lower()
            for healthy_pattern in self.healthy_ingredients:
                if healthy_pattern in ing_lower:
                    healthy.append(ing)
                    break
        return healthy

    def categorize_ingredients(self, text: str) -> Dict[str, List[str]]:
        ingredients = self.parse_ingredients_list(text)
        return {
            'all': ingredients,
            'harmful': self.identify_harmful(ingredients),
            'healthy': self.identify_healthy(ingredients)
        }


class NutritionAnalyzer:
    def __init__(self):
        self.nutrient_keywords = {
            'positive': ['protein', 'fiber', 'vitamins', 'minerals', 'antioxidants',
                        'omega', 'probiotic', 'whole grain', 'organic'],
            'negative': ['sugar', 'sodium', 'fat', 'cholesterol', 'calories',
                        'saturated', 'trans', 'additives', 'preservatives', 'artificial']
        }

    def analyze_nutrient_mentions(self, text: str) -> Dict[str, int]:
        text_lower = text.lower()
        tokens = text_lower.split()
        counts = Counter()

        for category, keywords in self.nutrient_keywords.items():
            for keyword in keywords:
                count = tokens.count(keyword)
                if count > 0:
                    counts[f'{category}_{keyword}'] = count

        return dict(counts)

    def get_nutrient_profile(self, nutrients: Dict[str, float], text: str) -> Dict:
        profile = {
            'nutrients': nutrients,
            'mentions': self.analyze_nutrient_mentions(text),
            'total_positive': 0,
            'total_negative': 0
        }

        positive_nutrients = {'protein', 'fiber', 'vitamin_d', 'calcium', 'iron', 'potassium'}
        negative_nutrients = {'sugar', 'sodium', 'saturated_fat', 'trans_fat', 'cholesterol', 'total_fat'}

        for nutrient, value in nutrients.items():
            if nutrient in positive_nutrients and value > 0:
                profile['total_positive'] += value
            elif nutrient in negative_nutrients and value > 0:
                profile['total_negative'] += value

        return profile
