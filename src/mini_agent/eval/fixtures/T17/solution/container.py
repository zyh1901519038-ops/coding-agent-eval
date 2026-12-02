"""Tiny dependency-injection container."""

from inspect import Parameter, signature


class ContainerError(RuntimeError):
    """Dependency resolution failed."""


class Container:
    def __init__(self):
        self._factories = {}
        self._singletons = {}

    def register(self, name, factory, singleton=False):
        self._factories[name] = (factory, singleton)

    def resolve(self, name, _stack=()):
        if name in _stack:
            chain = " -> ".join((*_stack, name))
            raise ContainerError(f"circular dependency: {chain}")
        if name in self._singletons:
            return self._singletons[name]
        if name not in self._factories:
            raise ContainerError(f"unknown dependency: {name}")
        factory, singleton = self._factories[name]
        dependencies = {}
        for parameter in signature(factory).parameters.values():
            if parameter.default is not Parameter.empty:
                continue
            dependencies[parameter.name] = self.resolve(
                parameter.name, (*_stack, name)
            )
        instance = factory(**dependencies)
        if singleton:
            self._singletons[name] = instance
        return instance
