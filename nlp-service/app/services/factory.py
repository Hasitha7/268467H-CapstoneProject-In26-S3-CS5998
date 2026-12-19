from dataclasses import dataclass

from app.config import Settings
from app.services.evaluation_service import EvaluationService
from app.services.matching_service import MatchingService, ScoreWeights
from app.services.preprocessing import TextPreprocessor
from app.services.semantic_service import SemanticService
from app.services.skill_extraction_service import SkillExtractionService
from app.services.skill_matching_service import SkillMatchingService
from app.services.tfidf_baseline_service import TfIdfBaselineService
from app.services.tfidf_service import TfIdfService


@dataclass
class NLPServices:
    semantic: SemanticService
    tfidf: TfIdfService
    tfidf_baseline: TfIdfBaselineService
    skill_extractor: SkillExtractionService
    skill_matcher: SkillMatchingService
    matcher: MatchingService
    evaluator: EvaluationService


def build_services(settings: Settings) -> NLPServices:
    preprocessor = TextPreprocessor()
    semantic = SemanticService(
        settings.model_name,
        device=settings.device,
        cache_dir=settings.model_cache_dir,
        preprocessor=preprocessor,
    )
    tfidf = TfIdfService(preprocessor)
    tfidf_baseline = TfIdfBaselineService(
        preprocessor,
        vectorizer_path=settings.tfidf_baseline_vectorizer_path,
        thresholds_path=settings.tfidf_baseline_thresholds_path,
    )
    skill_extractor = SkillExtractionService()
    skill_matcher = SkillMatchingService(skill_extractor)
    matcher = MatchingService(
        preprocessor=preprocessor,
        tfidf=tfidf,
        semantic=semantic,
        skill_extractor=skill_extractor,
        skill_matcher=skill_matcher,
        weights=ScoreWeights(
            tfidf=settings.tfidf_weight,
            semantic=settings.semantic_weight,
            skills=settings.skill_weight,
        ),
    )
    return NLPServices(
        semantic=semantic,
        tfidf=tfidf,
        tfidf_baseline=tfidf_baseline,
        skill_extractor=skill_extractor,
        skill_matcher=skill_matcher,
        matcher=matcher,
        evaluator=EvaluationService(),
    )
