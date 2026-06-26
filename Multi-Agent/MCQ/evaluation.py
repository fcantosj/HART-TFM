import asyncio
import atexit
import logging
import json
import os
import numpy as np

from typing import List, Optional
from langchain_ollama import ChatOllama, OllamaEmbeddings
from pydantic import BaseModel
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger(__name__)

from prompts.evaluation_prompt import get_prompt as get_evaluation_prompt


class DifficultyEval(BaseModel):
    difficulty_score: float
    evaluated_level: str
    cognitive_level_detected: str
    distractor_similarity: float = 0.0
    reasoning: str


class DifficultyBatch(BaseModel):
    evaluations: List[DifficultyEval]


class QuestionDifficultyScore(BaseModel):
    question: str
    cognitive_level: str = "unknown"
    level_match: Optional[bool] = None
    evaluated_level: str = "unknown"
    semantic_similarity: float = 0.0
    reason: Optional[str] = None
    final_difficulty: float


class QuestionEvaluator:
    """
    Evalúa la dificultad real de preguntas de trivia en tres modos:

    bloom:
        El LLM determina el nivel cognitivo real de cada pregunta según
        la taxonomía de Bloom y si coincide con el nivel pedido.

    semantic:
        Embeddings + cosine similarity entre la respuesta correcta y los
        distractores. Alta similitud = distractores plausibles = difícil.

    hybrid:
        bloom (50%) + similitud media distractores (50%)
    """

    BLOOM_BATCH_SIZE = 10

    # def __init__(self, model: str = "llama3.1:416b", language: str = "es"):
    def __init__(self, model: str = "phi4:14b", language: str = "es"):
    # def __init__(self, model: str = "qwen2.5", language: str = "es"):
        self.model = model
        self.base_url = "https://ollama.gsi.upm.es"
        self.temperature = 0.1
        self.language = language

        self.embeddings_model = OllamaEmbeddings(
            model="nomic-embed-text",
            base_url=self.base_url,
        )

        # Un único loop reutilizable para todas las evaluaciones síncronas
        self._loop = asyncio.new_event_loop()
        atexit.register(self.close)

    def close(self) -> None:
        if hasattr(self, "_loop") and self._loop and not self._loop.is_closed():
            self._loop.close()

    def _run_async(self, coro):
        # Este wrapper está pensado para ejecutarse desde scripts síncronos
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            raise RuntimeError(
                "QuestionEvaluator.evaluate() no puede llamarse desde un event loop ya activo. En ese caso usa directamente los métodos async."
            )

        if self._loop.is_closed():
            self._loop = asyncio.new_event_loop()

        asyncio.set_event_loop(self._loop)
        return self._loop.run_until_complete(coro)

    def _build_structured_llm(self):
        llm = ChatOllama(
            model=self.model,
            base_url=self.base_url,
            format="json",
            temperature=self.temperature,
        )
        return llm.with_structured_output(DifficultyBatch)

    def evaluate(
        self,
        artist_name: str,
        level: str,
        methodology_type: str,
        prompt_type: str,
        context: Optional[str] = None,
    ) -> List[QuestionDifficultyScore]:
        questions = self._load_questions(artist_name, level, methodology_type, prompt_type)
        if not questions:
            logger.error("No se encontraron preguntas para evaluar.")
            return []

        logger.info(
            f"Evaluando {len(questions)} preguntas — con prompt '{prompt_type}', "
            f"modo '{methodology_type}', nivel '{level}'"
        )

        scores = self._run_async(self._evaluate_baseline(questions, level))

        difficulties = [s.final_difficulty for s in scores]
        valid_matches = [s for s in scores if s.level_match is not None]
        matches = sum(1 for s in valid_matches if s.level_match)

        logger.info(
            f"Dificultad media: {np.mean(difficulties):.3f} | "
            f"% acertados: {round(100 * matches / len(valid_matches), 1) if valid_matches else 0.0}"
        )

        if methodology_type in ("bloom", "hybrid", "baseline"):
            matches = sum(1 for s in scores if s.level_match)
            logger.info(
                f"Preguntas que coinciden con nivel '{level}': "
                f"{matches}/{len(scores)} ({round(100 * matches / len(scores), 1)}%)"
            )

        return scores
    
    async def _evaluate_baseline(
        self, questions: List[dict], level: str
    ) -> List[QuestionDifficultyScore]:
        batches = [
            questions[i:i + self.BLOOM_BATCH_SIZE]
            for i in range(0, len(questions), self.BLOOM_BATCH_SIZE)
        ]
        tasks = [self._baseline_batch_async(batch, level) for batch in batches]
        results = await asyncio.gather(*tasks)

        scores = []
        for batch, evals in zip(batches, results):
            for q, ev in zip(batch, evals):
                scores.append(
                    QuestionDifficultyScore(
                        question=q["question"],
                        cognitive_level=ev.cognitive_level_detected,
                        level_match=(ev.evaluated_level == level),
                        evaluated_level=ev.evaluated_level,
                        final_difficulty=ev.difficulty_score,
                        semantic_similarity=ev.distractor_similarity,
                        reason=ev.reasoning,
                    )
                )
        return scores

    async def _baseline_batch_async(
        self, batch: List[dict], level: str
    ) -> List[DifficultyEval]:
        template = get_evaluation_prompt(self.language, "baseline")
        prompt = template.format(
            level=level,
            questions=json.dumps(batch, ensure_ascii=False, indent=2),
            batch_size=len(batch),
        )

        structured_llm = self._build_structured_llm()

        try:
            result: DifficultyBatch = await structured_llm.ainvoke(prompt)
            return result.evaluations
        except Exception as e:
            logger.error(f"Error en lote baseline: {e}")
            return [
                DifficultyEval(
                    cognitive_level_detected="unknown",
                    evaluated_level="unknown",
                    difficulty_score=0.5,
                    distractor_similarity=0.0,
                    reasoning="Error en evaluación",
                )
                for _ in batch
            ]

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save_results(
        self,
        artist_name: str,
        prompt_type: str,
        methodology_type: str,
        level: str,
        scores: List[QuestionDifficultyScore],
    ) -> None:
        cache_dir = os.path.join("data", "evaluation", prompt_type, methodology_type)
        os.makedirs(cache_dir, exist_ok=True)
        path = os.path.join(cache_dir, f"{prompt_type}-{methodology_type}-{level}.json")

        difficulties = [s.final_difficulty for s in scores]
        valid_matches = [s for s in scores if s.level_match is not None]
        matches = sum(1 for s in valid_matches if s.level_match)

        summary = {
            "artist": artist_name,
            "level": level,
            "methodology": methodology_type,
            "prompt_type": prompt_type,
            "mean_difficulty": round(float(np.mean(difficulties)), 3),
            "level_match_pct": round(100 * matches / len(valid_matches), 1) if valid_matches else 0.0,
            "total_questions": len(scores),
            "level_matches": matches,
        }

        output = {
            "summary": summary,
            "questions": [s.model_dump() for s in scores],
        }

        with open(path, "w", encoding="utf-8") as f:
            json.dump(output, f, ensure_ascii=False, indent=2)

        logger.info(f"Resultados guardados en {path} | {summary}")

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _load_questions(
        artist_name: str, level: str, methodology_type: str, prompt_type: str
    ) -> List[dict]:
        path = os.path.join(
            "data", "questions", prompt_type, methodology_type, f"{artist_name}-{level}.json"
        )
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except FileNotFoundError:
            logger.error(f"No se encontró el archivo: {path}")
            return []
        except json.JSONDecodeError as e:
            logger.error(f"Error al parsear JSON: {e}")
            return []

    @staticmethod
    def _bloom_to_difficulty_level(cognitive_level: str) -> str:
        mapping = {
            "remember": "easy",
            "understand": "medium",
            "apply": "medium",
            "analyze": "hard",
            "evaluate": "hard",
            "create": "hard",
        }
        return mapping.get(cognitive_level.lower(), "unknown")