from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any

from nano_harness.providers.base import (
    BaseProvider,
    Provider,
    error_from_status,
    status_of,
)

__all__ = [
    "BaseProvider",
    "Provider",
    "aclose",
    "clear",
    "error_from_status",
    "register",
    "resolve",
    "status_of",
]

_registry: dict[str, Callable[..., Provider]] = {}
_instances: dict[str, Provider] = {}


def register(prefix: str, factory: Callable[..., Provider]) -> None:
    """Register a provider factory under a prefix (e.g. 'anthropic')."""
    _registry[prefix] = factory


def resolve(model_string: str, **kwargs: Any) -> tuple[Provider, str]:
    """Resolve 'provider:model' into (Provider instance, model name).

    Provider instances are created lazily and cached. Passing kwargs creates a
    fresh, uncached instance with those client options.
    """
    if ":" not in model_string:
        raise ValueError(
            f"Model string must be 'provider:model', got '{model_string}'"
        )

    prefix, model = model_string.split(":", 1)

    if prefix not in _registry:
        raise KeyError(f"No provider registered for '{prefix}'")

    if kwargs:
        return _registry[prefix](**kwargs), model

    if prefix not in _instances:
        _instances[prefix] = _registry[prefix]()

    return _instances[prefix], model


async def aclose() -> None:
    """Close the SDK clients of cached provider instances and drop them."""
    for instance in list(_instances.values()):
        close = getattr(instance, "aclose", None)
        if close is not None:
            await close()
    _instances.clear()


def clear() -> None:
    """Reset registry to built-ins and drop cached instances. For testing."""
    _registry.clear()
    _instances.clear()
    _register_builtins()


# --- Helpers ---


def _lazy(module: str, cls: str) -> Callable[..., Provider]:
    """Factory that imports the adapter (and its SDK) only when first used."""

    def factory(**kwargs: Any) -> Provider:
        try:
            mod = importlib.import_module(f"nano_harness.providers.{module}")
        except ModuleNotFoundError as exc:
            raise ImportError(
                f"The {module} provider needs its SDK ({exc.name} is missing): "
                f'install "nano-harness[{module}]"'
            ) from exc
        return getattr(mod, cls)(**kwargs)

    return factory


def _register_builtins() -> None:
    register("anthropic", _lazy("anthropic", "AnthropicProvider"))
    register("openai", _lazy("openai", "OpenAIProvider"))
    register("google", _lazy("google", "GoogleProvider"))


_register_builtins()
