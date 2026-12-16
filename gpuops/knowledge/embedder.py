from abc import ABC, abstractmethod


class Embedder(ABC):
    dimension: int  # the size of every vector; the vector store is created with it

    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]:
        """One vector per text, in order, each of size dimension. Raises ValueError for a blank text."""
