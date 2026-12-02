import pytest
from container import Container, ContainerError
from services import make_database, make_repository, make_service


def test_singleton_is_cached_once():
    container = Container()
    container.register("database", make_database, singleton=True)
    first = container.resolve("database")
    second = container.resolve("database")
    assert first is second


def test_transient_services_are_fresh():
    container = Container()
    container.register("database", make_database, singleton=False)
    first = container.resolve("database")
    second = container.resolve("database")
    assert first is not second


def test_cycle_raises_container_error():
    container = Container()
    container.register("a", lambda b: b)
    container.register("b", lambda a: a)
    with pytest.raises(ContainerError):
        container.resolve("a")


def test_unknown_dependency_raises_container_error():
    container = Container()
    with pytest.raises(ContainerError):
        container.resolve("missing")


def test_dependency_graph_wires_singletons():
    container = Container()
    container.register("database", make_database, singleton=True)
    container.register("repository", make_repository)
    container.register("service", make_service)
    database = container.resolve("database")
    service = container.resolve("service")
    assert service.repository.database is database
