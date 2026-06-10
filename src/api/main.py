import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from fastapi import FastAPI, File, UploadFile, HTTPException, Depends, Form, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel, Field
from typing import Optional, List, Dict
import logging
from datetime import datetime
import uuid
import shutil
import json

from src.cv.image_processor import ImagePreprocessor, ProductDetector
from src.ocr.text_extractor import OCREngine, NutritionExtractor
from src.nlp.text_processor import TextPreprocessor, NGramAnalyzer, IngredientParser, NutritionAnalyzer
from src.ml.classifier import HealthClassifier
from src.scoring.health_scorer import HealthScorer, RecommendationEngine
from src.llm.llm_client import LLMIntegration, MockLLMIntegration
from database.models import DatabaseManager, Scan

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="EatSafe AI API",
    description="AI-powered food health analysis API",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

security = HTTPBearer(auto_error=False)

db_manager = DatabaseManager()
image_preprocessor = ImagePreprocessor()
product_detector = ProductDetector()
ocr_engine = OCREngine(use_easyocr=True)
nutrition_extractor = NutritionExtractor()
text_preprocessor = TextPreprocessor()
ngram_analyzer = NGramAnalyzer()
ingredient_parser = IngredientParser()
nutrition_analyzer = NutritionAnalyzer()
health_classifier = HealthClassifier()
health_scorer = HealthScorer()
recommendation_engine = RecommendationEngine()
llm_integration = LLMIntegration()

# Load model if it exists
MODEL_PATH = "models/health_classifier.pkl"
if os.path.exists(MODEL_PATH):
    try:
        health_classifier.load_model(MODEL_PATH)
        logger.info("ML model loaded successfully")
    except Exception as e:
        logger.error(f"Failed to load ML model: {e}")

UPLOAD_DIR = "data/uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)


class HealthAnalysisResponse(BaseModel):
    scan_id: str
    product_name: str
    extracted_text: str
    nutrients: Dict[str, float]
    health_score: float
    classification: str
    score_breakdown: Dict
    explanation: List[str]
    recommendations: Dict
    llm_insight: Optional[str] = None
    concerns: List[str]
    timestamp: str


class ScanHistoryResponse(BaseModel):
    scans: List[Dict]


class HealthCheckResponse(BaseModel):
    status: str
    message: str
    version: str
    components: Dict[str, bool]


@app.get("/", response_model=HealthCheckResponse)
async def root():
    return HealthCheckResponse(
        status="healthy",
        message="EatSafe AI API is running",
        version="1.0.0",
        components={
            "ocr": True,
            "ml_model": health_classifier.is_trained,
            "llm": llm_integration.is_available(),
            "database": True
        }
    )


@app.post("/upload-image", status_code=status.HTTP_201_CREATED)
async def upload_image(file: UploadFile = File(...)):
    if file.content_type not in ["image/jpeg", "image/png", "image/jpg"]:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid file type. Only JPG and PNG are supported."
        )

    unique_filename = f"{uuid.uuid4()}_{file.filename}"
    file_path = os.path.join(UPLOAD_DIR, unique_filename)

    try:
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
    except Exception as e:
        logger.error(f"Failed to save uploaded file: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to save uploaded image"
        )

    return {
        "image_id": unique_filename,
        "path": file_path,
        "message": "Image uploaded successfully"
    }


@app.post("/analyze-product", response_model=HealthAnalysisResponse)
async def analyze_product(
    file: UploadFile = File(...),
    product_name: Optional[str] = Form(None),
    user_id: Optional[int] = Form(None),
    openai_api_key: Optional[str] = Form(None)
):
    if file.content_type not in ["image/jpeg", "image/png", "image/jpg"]:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid file type. Only JPG and PNG are supported."
        )

    unique_filename = f"{uuid.uuid4()}_{file.filename}"
    file_path = os.path.join(UPLOAD_DIR, unique_filename)

    try:
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
    except Exception as e:
        logger.error(f"Failed to save uploaded file: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to save uploaded image"
        )

    try:
        original_image = image_preprocessor.load_image(file_path)
        if original_image is None:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Failed to load image"
            )

        processed_image = image_preprocessor.preprocess(original_image)

        ocr_result = ocr_engine.extract(processed_image)
        extracted_text = ocr_result['text']

        nutrients = nutrition_extractor.extract_nutrients(extracted_text)
        serving_size = nutrition_extractor.extract_serving_size(extracted_text)
        ingredients = nutrition_extractor.extract_ingredients(extracted_text)

        ml_prediction, ml_confidence, ml_probabilities = health_classifier.predict(nutrients)

        scoring_result = health_scorer.calculate_health_score(nutrients)

        recommendations = recommendation_engine.generate_recommendations(
            scoring_result['classification'],
            scoring_result['breakdown']
        )

        llm_insight = None
        # Use dynamic LLM integration if API key provided, otherwise use default
        if openai_api_key:
            try:
                dynamic_llm = LLMIntegration(api_key=openai_api_key)
                if dynamic_llm.is_available():
                    llm_insight = dynamic_llm.generate_health_insight(
                        product_name or "Unknown Product",
                        nutrients,
                        scoring_result['health_score'],
                        scoring_result['classification']
                    )
                    logger.info("Generated AI insight with user-provided API key")
            except Exception as e:
                logger.warning(f"Dynamic LLM insight generation failed: {e}")
        
        # Fallback to default LLM integration or professional analysis
        if not llm_insight:
            try:
                llm_insight = llm_integration.generate_health_insight(
                    product_name or "Unknown Product",
                    nutrients,
                    scoring_result['health_score'],
                    scoring_result['classification']
                )
                logger.info("Generated insight with default LLM integration")
            except Exception as e:
                logger.warning(f"Default LLM insight generation failed: {e}")

        concerns = [
            f"{k}: {v['value']}g (threshold: {v['threshold']}g)"
            for k, v in scoring_result['breakdown'].items()
            if v['status'] == 'concern'
        ]

        scan_data = {
            'user_id': user_id,
            'image_path': file_path,
            'extracted_text': extracted_text,
            'health_score': scoring_result['health_score'],
            'classification': scoring_result['classification'],
            'explanation': json.dumps(scoring_result['explanation']),
            'recommendations': json.dumps(recommendations),
            'llm_insight': llm_insight
        }
        scan = db_manager.add_scan(scan_data)

        return HealthAnalysisResponse(
            scan_id=str(scan.id),
            product_name=product_name or "Analyzed Product",
            extracted_text=extracted_text,
            nutrients=nutrients,
            health_score=scoring_result['health_score'],
            classification=scoring_result['classification'],
            score_breakdown=scoring_result['breakdown'],
            explanation=scoring_result['explanation'],
            recommendations=recommendations,
            llm_insight=llm_insight,
            concerns=concerns[:5],
            timestamp=datetime.utcnow().isoformat()
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Analysis failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Analysis failed: {str(e)}"
        )


@app.get("/get-history", response_model=ScanHistoryResponse)
async def get_history(
    user_id: int,
    limit: int = 50
):
    try:
        scans = db_manager.get_user_scans(user_id, limit)
        scan_list = []
        for scan in scans:
            scan_list.append({
                'id': scan.id,
                'product_name': 'Scanned Product',
                'health_score': scan.health_score,
                'classification': scan.classification,
                'image_path': scan.image_path,
                'timestamp': scan.scan_timestamp.isoformat() if scan.scan_timestamp else None
            })
        return ScanHistoryResponse(scans=scan_list)
    except Exception as e:
        logger.error(f"Failed to get history: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve scan history"
        )


@app.get("/get-scan/{scan_id}")
async def get_scan(scan_id: int):
    try:
        scan = db_manager.get_scan(scan_id)
        if not scan:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Scan not found"
            )
        return {
            'id': scan.id,
            'product_name': 'Scanned Product',
            'health_score': scan.health_score,
            'classification': scan.classification,
            'extracted_text': scan.extracted_text,
            'explanation': json.loads(scan.explanation) if scan.explanation else [],
            'recommendations': json.loads(scan.recommendations) if scan.recommendations else {},
            'llm_insight': scan.llm_insight,
            'timestamp': scan.scan_timestamp.isoformat() if scan.scan_timestamp else None
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get scan: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve scan"
        )


@app.post("/train-model")
async def train_model():
    try:
        result = health_classifier.train()
        return {
            "status": "success",
            "message": "Model trained successfully",
            "metrics": result
        }
    except Exception as e:
        logger.error(f"Model training failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Model training failed: {str(e)}"
        )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
