import os
import logging
import json
import re
import time
from datetime import datetime
from typing import List, Dict, Optional, Any

# We import both search tools for the hybrid approach
from langchain_tavily import TavilySearch
# from langchain_community.utilities import SerpAPIWrapper

from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from .llm_provider import get_llm
from prompts.infoRetrieval_prompt import get_prompt as get_info_prompt

logger = logging.getLogger(__name__)


# The Pydantic model is robust and remains unchanged
class artistProfile(BaseModel):
    occupation: str = Field(description="The artist's main profession.")
    known_for: str = Field(description="A list of achievements, or milestones they are known for.")
    artworks: str = Field(description="A list of their most important artworks.")
    interesting_facts: str = Field(description="Curious facts, anecdotes, or little-known details about their personal life or hobbies.")
    

class InfoRetrievalService:
    def __init__(self, llm_instance, language: str = "es"):
        self.language = language

        # Initialize BOTH search tools with explicit key checks for robustness
        tavily_api_key = os.getenv("TAVILY_API_KEY")
        if not tavily_api_key:
            raise ValueError("TAVILY_API_KEY is required. Define it in your environment or .env file.")
        self.tavily_search = TavilySearch(
            max_results=3,
            search_depth='advanced',
            tavily_api_key=tavily_api_key
        )

        self.llm = llm_instance

        self.cache_dir = os.getenv("CACHE_DIR", "data/cache")
        if not os.path.exists(self.cache_dir):
            os.makedirs(self.cache_dir)

        logger.info("InfoRetrieval Service inicializado")

    def get_artist_info(self, artist_name: str) -> dict:
        """
        Performs a depth investigation: uses Tavily for depth.
        """
        cache_key = re.sub(r'[^\w\s]', '', artist_name).replace(' ', '_').lower()
        cache_file = os.path.join(self.cache_dir, f"{cache_key}.json")

        # Reduce cache to 1 hour for better recency
        if os.path.exists(cache_file):
            logger.info(f"Information for {artist_name} retrieved from cache.")
            with open(cache_file, "r", encoding="utf-8") as f:
                return json.load(f)

        logger.info(f"Starting new hybrid investigation for: {artist_name}")

        full_context_text = ""
        try:
            # --- MISSION 2: DEPTH with Tavily ---
            logger.info("Researching background context with Tavily...")
            biography_query = get_info_prompt(self.language, "biography_query").format(artist_name=artist_name)
            biographical_context = self.tavily_search.run(biography_query)

            # --- Combine both contexts with clear labels for the final LLM ---
            dossier_header = get_info_prompt(self.language, "dossier_header").format(artist_name=artist_name.upper())
            section1_note = get_info_prompt(self.language, "section1_note")

            full_context_text = (
                f"{dossier_header}\n\n"
                f"{section1_note}\n"
                f"--------------------------------------------------\n"
                f"{biographical_context}\n"
            )
        except Exception as e:
            logger.error(f"Error during hybrid investigation for {artist_name}: {e}")
            return {"error": "Failed during hybrid web search", "name": artist_name}

        if not full_context_text.strip():
            logger.error(f"The hybrid investigation returned no content for {artist_name}.")
            return {"error": "No content found after hybrid search", "name": artist_name}

        # --- Final Stage: LLM Editor-in-Chief ---
        parser = JsonOutputParser(pydantic_object=artistProfile)
        system_prompt = get_info_prompt(self.language, "info_retrieval", "system_prompt")
        user_prompt = get_info_prompt(self.language, "info_retrieval", "user_prompt")

        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("user", user_prompt)
        ])
        chain = prompt | self.llm | parser

        try:
            extracted_data = chain.invoke({
                "artist_name": artist_name,
                "full_context_text": full_context_text,
                "format_instructions": parser.get_format_instructions()
            })
        except Exception as e:
            logger.error(f"Error extracting information with LLM for {artist_name}: {e}")
            return {"error": "Failed during data extraction", "name": artist_name}
        

        # --- Normalización robusta ---
        if isinstance(extracted_data, list) and len(extracted_data) > 0:
            extracted_data = extracted_data[0]

        if hasattr(extracted_data, "dict"):
            extracted_data = extracted_data.dict()

        if not isinstance(extracted_data, dict):
            logger.error("LLM did not return a valid JSON object.")
            return {"error": "Invalid structured output", "name": artist_name}


        info = {
            "name": artist_name,
            "search_time": datetime.now().isoformat(),
            "basic_info": extracted_data,
            # "recent_news": [{"title": extracted_data.get("recent_news_summary"), "source": "LLM Summary"}],
            "interesting_facts": extracted_data.get("interesting_facts"),
            "raw_text": full_context_text
        }

        with open(cache_file, "w", encoding="utf-8") as f:
            json.dump(info, f, ensure_ascii=False, indent=2)

        logger.info(f"Information for {artist_name} successfully compiled using the final hybrid approach.")
        return info
