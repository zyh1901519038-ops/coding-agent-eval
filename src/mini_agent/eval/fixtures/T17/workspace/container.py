"""Tiny dependency-injection container."""

from inspect import signature


class ContainerError(RuntimeError):
    """Dependency resolution failed."""


class Container:
    def __init__(self):
        self._factories = {}
        self._singletons = {}

    def register(self, name, factory, singleton=False):
        self._factories[name] = (factory, singleton)

    def resolve(self, name):
        if name in self._singletons:
            return self._singletons[name]
        if name not in self._factories:
            raise KeyError(name)
        factory, _singleton = self._factories[name]
        dependencies = {
            parameter: self.resolve(parameter) for parameter in signature(factory).parameters
        }
        instance = factory(**dependencies)
        self._singletons[name] = self._factories[name]
        return instance
