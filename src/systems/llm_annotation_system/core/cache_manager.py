"""
Cache Manager - Manages the response cache
"""

import json
import hashlib
from typing import Dict, Any, Optional
from pathlib import Path
from loguru import logger

CACHE_DIR = rf"C:\Users\gabri\Documents\GitHub\llm-annotation\data\.cache"

class CacheManager:
    """
    Manages the LLM response cache
    Responsibilities: save, load, check the cache
    """
    
    def __init__(self, cache_dir: str = CACHE_DIR, enabled: bool = True):
        self.cache_dir = Path(cache_dir)
        self.cache_dir = self.cache_dir.joinpath("manager")
        self.cache_dir.mkdir(exist_ok=True, parents=True)
        self.cache_file = self.cache_dir / "response_cache.json"
        self.enabled = enabled
    
        if not self.enabled:
            self.cache = {}
            logger.warning("Cache DESATIVADO explicitamente")
            return
    
        self.cache = self._load()
        logger.debug(f"Cache inicializado: {self.cache_file}")
    
    def _load(self) -> Dict[str, Any]:
        """Loads the cache from disk"""
        if self.cache_file.exists():
            try:
                with open(self.cache_file, 'r', encoding='utf-8') as f:
                    cache = json.load(f)
                logger.info(f"Cache carregado: {len(cache)} entradas")
                return cache
            except Exception as e:
                logger.warning(f"Erro ao carregar cache: {e}")
                return {}
        return {}
    
    def save(self):
        """Saves the cache to disk"""
        if not self.enabled:
            return
        
        try:
            with open(self.cache_file, 'w', encoding='utf-8') as f:
                json.dump(self.cache, f, indent=2, ensure_ascii=False)
            logger.debug(f"Cache salvo: {len(self.cache)} entradas")
        except Exception as e:
            logger.error(f"Erro ao salvar cache: {e}")
    
    def get_key(self, model: str, text: str, params: Dict) -> str:
        """
        Generates a unique cache key
        
        Args:
            model: Model name
            text: Text
            params: Parameters
            
        Returns:
            MD5 key
        """
        content = f"{model}|{text}|{json.dumps(params, sort_keys=True)}"
        return hashlib.md5(content.encode()).hexdigest()
    
    def get(self, key: str) -> Optional[str]:
        """
        Looks up a response in the cache
        
        Args:
            key: Cache key
            
        Returns:
            Cached response or None
        """
        if not self.enabled:
            return None
        
        return self.cache.get(key)
    
    def set(self, key: str, value: str):
        """
        Adds a response to the cache
        
        Args:
            key: Cache key
            value: Response
        """
        if not self.enabled:
            return
        
        self.cache[key] = value
        
        # Auto-save every 10 entries
        if len(self.cache) % 10 == 0:
            self.save()
    
    def clear(self):
        """Clears the cache"""
        self.cache = {}
        if self.cache_file.exists():
            self.cache_file.unlink()
        logger.info("Cache limpo")
    
    def stats(self) -> Dict[str, int]:
        """
        Returns cache statistics
        
        Returns:
            Dictionary with statistics
        """
        return {
            "total_entries": len(self.cache),
            "cache_size_mb": self.cache_file.stat().st_size / (1024 * 1024) if self.cache_file.exists() else 0
        }


class LangChainCacheManager:
    """
    Manages the native LangChain cache (SQLite)
    """
    
    def __init__(self, cache_dir: str = CACHE_DIR, enabled: bool = True):
        """
        Args:
            cache_dir: Cache directory
            enabled: If True, enables the cache
        """
        self.cache_dir = Path(cache_dir)
        self.cache_dir = self.cache_dir.joinpath("langchain")
        self.cache_dir.mkdir(exist_ok=True, parents=True)
        self.enabled = enabled
        
        self._setup()
    
    def _setup(self):
        from langchain_core.globals import set_llm_cache

        if not self.enabled:
            # 🔥 THIS IS WHAT WAS MISSING
            set_llm_cache(None)
            logger.warning("Cache LangChain DESATIVADO explicitamente")
            return

        try:
            from langchain_community.cache import SQLiteCache

            cache_file = self.cache_dir / "langchain_cache.db"
            set_llm_cache(SQLiteCache(database_path=str(cache_file)))
            logger.info(f"Cache LangChain ativado: {cache_file}")

        except ImportError:
            logger.warning("langchain.cache não disponível - cache desativado")
            
    def stats(self) -> Dict[str, Any]:
        """Returns LangChain cache statistics"""
        from langchain_core.globals import get_llm_cache
        cache = get_llm_cache()
        if cache is None:
            return {"enabled": False}
        
        # Assuming SQLiteCache has a stats() method - this may vary
        if hasattr(cache, "stats"):
            return cache.stats()
        
        return {"enabled": True, "info": "Stats não disponíveis para este tipo de cache"}
